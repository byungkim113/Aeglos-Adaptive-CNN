// cnn_core: layer-sequential int8 CNN engine with fused ReLU/requant/2x2-maxpool and a cascade of up to 4
// confidence-gated exits (a head after any layer listed in cfg_exit; the last head always answers).
//
// Compute array: PO output-channel lanes x 8 input channels (PO=16: 128 MAC/cycle; lanes 0-7 on DSP48, lanes 8-15 in
// LUT fabric), one 3x3 tap per cycle. The PO/8 halves of an output group share 8 requant units (one half per cycle).
// Loop nest per layer (outer->inner): py, px, ocg, q(pool quad), icg, tap.  Bit-exact with train/golden.py.
//
// Buffers: IN (2 banks x 1024 x 24b, RGB), A and B (2048 x 64b, 8 ch/word, word = pixel*CG + cg).
`default_nettype none
module cnn_core #(
    parameter MEMDIR = "rtl/gen/"
) (
    input  wire        clk,
    input  wire        rst,
    // image write port (SPI side)
    input  wire        img_we,
    input  wire        img_bank,
    input  wire [9:0]  img_addr,
    input  wire [23:0] img_data,
    input  wire        img_commit,     // pulse: bank img_bank holds a complete frame
    input  wire        img_rx,         // a frame that will be accepted is arriving (high until its img_commit)
    output reg  [1:0]  bank_full,
    // control / result
    input  wire [127:0] thr,             // per-head margin thresholds, head h at [32h+:32] (signed). Slot 3: load governor,
                                         // on when bit 96 = 0 (the disabled value 0x7FFFFFFF keeps it off)
    output wire        busy,
    output reg  [7:0]  res_seq,
    output reg  [1:0]  res_cls,
    output reg  [2:0]  res_exit,       // 1..NH = exit taken; NH+1 = final head retried on the mirrored image
    output reg  [31:0] res_cycles,
    output reg  signed [31:0] res_margin,
    output reg  [511:0] res_z           // logits of head h at [128h+:128] = {z3,z2,z1,z0} (heads evaluated this frame)
);
`include "cnn_cfg.vh"

    // ------------------------------------------------------------------ memories
    reg [23:0] in_mem [0:2047];
    reg [63:0] a_mem  [0:2047];
    reg [63:0] b_mem  [0:2047];
    localparam NP = PO / 8;
    (* rom_style = "block" *)       reg [64*PO-1:0] w_rom [0:WDEPTH-1];
`ifdef YOSYS
    reg [48*PO-1:0] q_rom [0:QDEPTH-1];
    reg [7:0]   hw_rom [0:HWDEPTH-1];
`else
    (* rom_style = "distributed" *) reg [48*PO-1:0] q_rom [0:QDEPTH-1];
    (* rom_style = "block" *)       reg [7:0]   hw_rom [0:HWDEPTH-1];   // head weights, synchronous read
`endif
    initial begin
        $readmemh({MEMDIR, "w.mem"}, w_rom);
        $readmemh({MEMDIR, "q.mem"}, q_rom);
        $readmemh({MEMDIR, "hw.mem"}, hw_rom);
    end

    always @(posedge clk) if (img_we) in_mem[{img_bank, img_addr}] <= img_data;

    // ------------------------------------------------------------------ sequencer state
    localparam S_IDLE = 3'd0, S_LAYER = 3'd1, S_HEAD = 3'd2, S_FIN = 3'd3;
    reg [2:0]  st;
    reg [2:0]  layer;
    reg        rd_bank;
    reg        flip;                   // retry pass: layer 1 reads the input image mirrored left-right
    reg [127:0] zsave;                 // final-head logits of the first pass, {z3,z2,z1,z0}
    reg [31:0] cycles;
    reg        eng_start;
    wire       eng_done;
    reg        head_start;
    reg [1:0]  head_sel;
    wire       head_done;
    wire [1:0] head_cls;
    wire signed [31:0] head_margin;
    assign busy = (st != S_IDLE);

    // ------------------------------------------------------------------ layer config (registered per layer)
    reg [6:0] c_hw; reg [2:0] c_lg_hw; reg [3:0] c_cig; reg [1:0] c_lg_cig; reg [3:0] c_cog; reg [1:0] c_lg_cog;
    reg [3:0] c_cogp; reg c_pool; reg [10:0] c_wbase; reg [5:0] c_qbase; reg [5:0] c_S; reg [1:0] c_src, c_dst;
    reg [7:0] c_cig9; reg signed [41:0] c_rnd;
    always @(posedge clk) begin
        c_hw <= cfg_hw(layer); c_lg_hw <= cfg_lg_hw(layer); c_cig <= cfg_cig(layer); c_lg_cig <= cfg_lg_cig(layer);
        c_cog <= cfg_cog(layer); c_lg_cog <= cfg_lg_cog(layer); c_cogp <= cfg_cogp(layer); c_pool <= cfg_pool(layer); c_wbase <= cfg_wbase(layer);
        c_qbase <= cfg_qbase(layer); c_S <= cfg_S(layer); c_src <= cfg_src(layer); c_dst <= cfg_dst(layer);
        c_cig9 <= cfg_cig(layer) * 4'd9; c_rnd <= 42'sd1 <<< (cfg_S(layer) - 1);
    end

    // ------------------------------------------------------------------ S0: loop counters / address generation
    reg        run;
    reg [5:0]  py, px;
    reg [2:0]  ocg;
    reg [1:0]  q;
    reg [2:0]  icg;
    reg [1:0]  ky, kx;
    reg [3:0]  tap;
    reg [5:0]  drain;
    reg [10:0] w_ptr, w_obase;   // (ocg*cig + icg)*9 + tap, stepped in loop order (no multiplier on the address path)
    wire [5:0] ho = c_pool ? (c_hw[5:0] >> 1) : c_hw[5:0];
    wire [1:0] qn = c_pool ? 2'd3 : 2'd0;
    wire last_tap = (tap == 4'd8);
    wire last_icg = (icg == c_cig - 1);
    wire last_q   = (q == qn);
    wire last_ocg = (ocg == c_cogp - 1);
    wire last_px  = (px == ho - 1);
    wire last_py  = (py == ho - 1);

    wire [6:0] yy = c_pool ? {py, q[1]} : {1'b0, py};
    wire [6:0] xx = c_pool ? {px, q[0]} : {1'b0, px};
    wire signed [7:0] iy = $signed({1'b0, yy}) + $signed({6'b0, ky}) - 8'sd1;
    wire signed [7:0] ix = $signed({1'b0, xx}) + $signed({6'b0, kx}) - 8'sd1;
    wire pad = (iy < 0) || (ix < 0) || (iy >= $signed({1'b0, c_hw})) || (ix >= $signed({1'b0, c_hw}));
    // mirrored read for the retry pass (layer 1 only; zero padding is symmetric, so pad is unchanged)
    wire signed [7:0] ixm = (flip && layer == 3'd0) ? ($signed({1'b0, c_hw}) - 8'sd1 - ix) : ix;
    wire [10:0] pix_in  = (iy[5:0] << c_lg_hw) | ixm[5:0];
    wire [10:0] a_raddr = (pix_in << c_lg_cig) | icg;
    wire [10:0] w_raddr = c_wbase + w_ptr;
    wire [10:0] pix_out = (py << (c_lg_hw - c_pool)) | px;
    wire [5:0]  q_idx   = c_qbase + ocg;

    // control word carried down the pipeline
    // {valid[25], pad[24], first[23], last[22], qfirst[21], qlast[20], pix_out[19:9], ocg[8:6], qidx[5:0]}
    localparam CW = 26;
    wire [CW-1:0] ctl0 = {run, pad, (icg == 0 && tap == 0), (last_icg && last_tap), (q == 0), last_q, pix_out, ocg, q_idx};

    always @(posedge clk) begin
        if (rst) begin
            run <= 1'b0; drain <= 0;
        end else if (eng_start) begin
            run <= 1'b1; py <= 0; px <= 0; ocg <= 0; q <= 0; icg <= 0; ky <= 0; kx <= 0; tap <= 0;
            drain <= 6'd48; w_ptr <= 0; w_obase <= 0;
        end else if (run) begin
            tap <= tap + 1'b1; w_ptr <= w_ptr + 1'b1;
            if (last_tap && last_icg) begin
                if (!last_q)        w_ptr <= w_obase;                                   // same weights, next quad
                else if (last_ocg) begin w_ptr <= 0; w_obase <= 0; end                  // next pixel
                else begin w_ptr <= w_obase + c_cig9; w_obase <= w_obase + c_cig9; end  // next output group
            end
            if (kx == 2) begin kx <= 0; ky <= ky + 1'b1; end else kx <= kx + 1'b1;
            if (last_tap) begin
                tap <= 0; ky <= 0; kx <= 0;
                icg <= icg + 1'b1;
                if (last_icg) begin
                    icg <= 0;
                    q <= q + 1'b1;
                    if (last_q) begin
                        q <= 0;
                        ocg <= ocg + 1'b1;
                        if (last_ocg) begin
                            ocg <= 0;
                            px <= px + 1'b1;
                            if (last_px) begin
                                px <= 0;
                                py <= py + 1'b1;
                                if (last_py) run <= 1'b0;
                            end
                        end
                    end
                end
            end
        end else if (drain != 0) begin
            drain <= drain - 1'b1;
        end
    end
    reg run_d, drain_nz_d;
    always @(posedge clk) begin run_d <= run; drain_nz_d <= (drain != 0); end
    assign eng_done = !run && drain == 1;

    // ------------------------------------------------------------------ S1: registered addresses
    reg [10:0] a_raddr1, w_raddr1;
    reg [CW-1:0] ctl1, ctl2, ctl3, ctl4, ctl5, ctl6, ctl7, ctl8, ctl9;
    // head read port
    reg        h_rd;
    reg [10:0] h_raddr;
    reg [1:0]  h_src;
    always @(posedge clk) begin
        a_raddr1 <= a_raddr;
        w_raddr1 <= w_raddr;
        ctl1 <= rst ? {CW{1'b0}} : ctl0;
        ctl2 <= rst ? {CW{1'b0}} : ctl1;
        ctl3 <= rst ? {CW{1'b0}} : ctl2;
        ctl4 <= rst ? {CW{1'b0}} : ctl3;
        ctl5 <= rst ? {CW{1'b0}} : ctl4;
        ctl6 <= rst ? {CW{1'b0}} : ctl5;
        ctl7 <= rst ? {CW{1'b0}} : ctl6;
        ctl8 <= rst ? {CW{1'b0}} : ctl7;
        ctl9 <= rst ? {CW{1'b0}} : ctl8;
    end

    // ------------------------------------------------------------------ S2: memory read, S2b: BRAM output registers
    wire [10:0] a_rd_addr = run_d || ctl1[CW-1] ? a_raddr1 : h_raddr;
    reg  [23:0] in_q0, in_q;
    reg  [63:0] a_q0, b_q0, a_q, b_q;
    reg  [64*PO-1:0] w_q0, w_q;
    reg  [1:0]  rsrc;                     // operand source, registered (stable for a whole layer / head)
    always @(posedge clk) begin
        in_q0 <= in_mem[{rd_bank, a_rd_addr[9:0]}];
        a_q0  <= a_mem[a_rd_addr];
        b_q0  <= b_mem[a_rd_addr];
        w_q0  <= w_rom[w_raddr1];
        in_q <= in_q0; a_q <= a_q0; b_q <= b_q0; w_q <= w_q0;
        rsrc <= (st == S_HEAD) ? h_src : c_src;
    end
    wire [63:0] act2 = (rsrc == 2'd0) ? {40'd0, in_q} : (rsrc == 2'd1) ? a_q : b_q;

    // ------------------------------------------------------------------ S3: operand registers (masked)
    reg [63:0]  act3;
    reg [64*PO-1:0] w3;
    always @(posedge clk) begin
        act3 <= ctl3[CW-2] ? 64'd0 : act2;   // pad -> zero
        w3   <= w_q;
    end


    // ------------------------------------------------------------------ S4..S9: 2-stage multiply + adder tree per lane
    wire signed [31:0] lane_sum [0:PO-1];
    genvar o, i;
    generate
        for (o = 0; o < PO; o = o + 1) begin : lane
            wire signed [16:0] p4 [0:7];
            reg signed [17:0] s5 [0:3];
            reg signed [18:0] s6 [0:1];
            reg signed [19:0] s7;
            for (i = 0; i < 8; i = i + 1) begin : mul
                if (o < 8) begin : dsp          // lanes 0-7: DSP48E1 (MREG + PREG)
                    mul_dsp u (.clk(clk), .a(act3[8*i +: 8]), .w(w3[64*o + 8*i +: 8]), .p(p4[i]));
                end else begin : fab            // lanes 8-15: LUT fabric (+1 register, retimed into the multiplier)
                    mul_fab u (.clk(clk), .a(act3[8*i +: 8]), .w(w3[64*o + 8*i +: 8]), .p(p4[i]));
                end
            end
            always @(posedge clk) begin
                s5[0] <= p4[0] + p4[1]; s5[1] <= p4[2] + p4[3]; s5[2] <= p4[4] + p4[5]; s5[3] <= p4[6] + p4[7];
                s6[0] <= s5[0] + s5[1]; s6[1] <= s5[2] + s5[3];
                s7    <= s6[0] + s6[1];
            end
            assign lane_sum[o] = {{12{s7[19]}}, s7};
        end
    endgenerate

    // ------------------------------------------------------------------ S8: accumulate; R*: requant + pool + write
    // ctl9 aligns with s7 (S0->ctl1, read S2, BRAM out-reg S3, operands S4, products S5-S6, tree S7-S9).
    wire c7_valid = ctl9[25], c7_first = ctl9[23], c7_last = ctl9[22];
    reg  signed [31:0] acc [0:PO-1];
    reg  signed [31:0] big [0:PO-1];      // completed sums of one output group, drained one half per cycle
    reg  [48*PO-1:0] qbig;                // its requant words (synchronous ROM read, enabled on 'last')
    reg  [CW-1:0] bctl;
    reg  [1:0] hleft;                     // halves still to drain
    reg  signed [31:0] r0_acc [0:7];
    reg  [383:0] qw;
    reg  [CW-1:0] r0_ctl;
    reg  r0_v, r0_h;
    integer k;
    // big/qbig are drained 8 lanes per cycle by shifting (no wide mux); reset only touches the control (hleft, r0_v)
    wire grp_done = c7_valid && c7_last;
    always @(posedge clk) begin
        r0_v <= !rst && !grp_done && (hleft != 0);
        if (rst) hleft <= 0;
        else if (grp_done) hleft <= NP;
        else if (hleft != 0) hleft <= hleft - 1'b1;
        if (grp_done) begin
            for (k = 0; k < PO; k = k + 1) big[k] <= (c7_first ? 32'sd0 : acc[k]) + lane_sum[k];
            qbig <= q_rom[ctl9[5:0]]; bctl <= ctl9;
        end else if (hleft != 0) begin
            for (k = 0; k < 8; k = k + 1) r0_acc[k] <= big[k];
            for (k = 0; k < PO - 8; k = k + 1) big[k] <= big[k + 8];
            qw <= qbig[383:0]; qbig <= qbig >> 384;
            r0_h <= (hleft != NP); r0_ctl <= bctl;
        end
        if (c7_valid)
            for (k = 0; k < PO; k = k + 1) acc[k] <= (c7_first ? 32'sd0 : acc[k]) + lane_sum[k];
    end

    // R1: + bias, fetch M
    reg  signed [32:0] r1_t [0:7];
    reg  [15:0] r1_m [0:7];
    reg  r1_v, r1_h; reg [CW-1:0] r1_ctl;
    // R2: saturate to 25 bits
    reg  signed [24:0] r2_t [0:7];
    reg  [15:0] r2_m [0:7];
    reg  r2_v, r2_h; reg [CW-1:0] r2_ctl;
    // R3: multiply
    reg  signed [41:0] r3_p [0:7];
    reg  r3_v, r3_h; reg [CW-1:0] r3_ctl;
    // R4: round + shift
    reg  signed [41:0] r4_s [0:7];
    reg  r4_v, r4_h; reg [CW-1:0] r4_ctl;
    // RC: clamp to uint8; R5: pool (running max) + write
    reg  [7:0] rc [0:7];
    reg  rc_v, rc_h; reg [CW-1:0] rc_ctl;
    reg  [7:0] mx [0:15];                 // pool max per half: index {half, lane}
    reg  r5_v, r5_h; reg [CW-1:0] r5_ctl;
    always @(posedge clk) begin
        r1_v <= r0_v && !rst; r1_ctl <= r0_ctl; r1_h <= r0_h;     // valid flags cleared on reset
        r2_v <= r1_v && !rst; r2_ctl <= r1_ctl; r2_h <= r1_h;
        r3_v <= r2_v && !rst; r3_ctl <= r2_ctl; r3_h <= r2_h;
        r4_v <= r3_v && !rst; r4_ctl <= r3_ctl; r4_h <= r3_h;
        rc_v <= r4_v && !rst; rc_ctl <= r4_ctl; rc_h <= r4_h;
        r5_v <= rc_v && rc_ctl[20] && !rst; r5_ctl <= rc_ctl; r5_h <= rc_h;
        for (k = 0; k < 8; k = k + 1) begin
            r1_t[k] <= r0_acc[k] + $signed(qw[48*k +: 32]);
            r1_m[k] <= qw[48*k + 32 +: 16];
            r2_t[k] <= (r1_t[k] > 33'sd16777215) ? 25'sd16777215 :
                       (r1_t[k] < -33'sd16777216) ? -25'sd16777216 : r1_t[k][24:0];
            r2_m[k] <= r1_m[k];
            r3_p[k] <= r2_t[k] * $signed({1'b0, r2_m[k]});
            r4_s[k] <= (r3_p[k] + c_rnd) >>> c_S;                        // c_rnd = 2^(S-1): round half up
            rc[k]   <= (r4_s[k] < 0) ? 8'd0 : (r4_s[k] > 255) ? 8'd255 : r4_s[k][7:0];
            if (rc_v && (rc_ctl[21] || rc[k] > mx[{rc_h, k[2:0]}]))
                mx[{rc_h, k[2:0]}] <= rc[k];
        end
    end
    wire [63:0] wr_word = {mx[{r5_h, 3'd7}], mx[{r5_h, 3'd6}], mx[{r5_h, 3'd5}], mx[{r5_h, 3'd4}],
                           mx[{r5_h, 3'd3}], mx[{r5_h, 3'd2}], mx[{r5_h, 3'd1}], mx[{r5_h, 3'd0}]};
    // output word = pixel * (Cout/8) + 8-channel group; group = ocg * NP + half
    wire [3:0]  wr_grp  = (NP == 2) ? {r5_ctl[8:6], r5_h} : {1'b0, r5_ctl[8:6]};
    wire [10:0] wr_addr = (r5_ctl[19:9] << c_lg_cog) | wr_grp;
    always @(posedge clk) begin
        if (r5_v && !rst && c_dst == 2'd1) a_mem[wr_addr] <= wr_word;
        if (r5_v && !rst && c_dst == 2'd2) b_mem[wr_addr] <= wr_word;
    end

    // ------------------------------------------------------------------ head unit: spatial-bin sums + FC + argmax/margin
    // The feature map (ho x ho pixels, cog words/pixel) is split into B x B bins (B = 1, 2, 4). Bins are processed one
    // at a time: sum the bin's pixels into g[0..C-1], then z += W_bin * g. Only C accumulators are needed for any B.
    localparam H_IDLE = 3'd0, H_SUM = 3'd1, H_FC = 3'd2, H_ARG = 3'd3, H_DONE = 3'd4, H_MRG = 3'd5, H_W = 3'd6;
    reg [2:0]  hs;
    reg [10:0] h_cnt, h_nw;            // word counter within the current bin / words per bin
    reg [1:0]  h_lgcg;                 // log2 channel groups (words per pixel)
    reg [2:0]  h_lgho;                 // log2 feature-map side
    reg [1:0]  h_lgb;                  // log2 bins per side
    reg [3:0]  h_bin;                  // current bin (by*B + bx)
    reg [11:0] h_wptr;                 // running head-weight address (weights stored in loop order)
    // Word address of word t of bin (by, bx): (by*bs + row)*ho*cog + bx*bs*cog + (t mod bs*cog), bs = bin side.
    // Walked incrementally: +1 along a bin row, +ho*cog at a row end, and bin bases stepped the same way.
    reg [10:0] h_rowlen_m1, h_stride, h_binw, h_bstride;   // bs*cog - 1, ho*cog, bs*cog, bs*ho*cog
    reg [3:0]  h_bmax;                                    // bins per side - 1
    reg [10:0] h_wr, h_rowst, h_binst, h_binrow;
    reg [3:0]  h_bx;
    reg signed [31:0] h_margin;
    wire [10:0] h_nb = (h_bx == h_bmax) ? h_binrow + h_bstride : h_binst + h_binw;   // next bin's first word
    reg        h_v1, h_v2;          // read pipeline valid (addr->q at +1, act2 valid at +1)
    reg [2:0]  h_cg1, h_cg2;
    wire [2:0] h_cgmask = (3'd1 << h_lgcg) - 3'd1;
    reg [17:0] g [0:63];               // GAP sums: up to 32x32 x 255 = 261,120 (18 bits)
    reg [8:0]  f_cnt;
    reg signed [31:0] z [0:3];
    reg signed [26:0] f_prod;
    reg        f_pv; reg [1:0] f_pk;
    reg        fr_v; reg [1:0] fr_k; reg signed [7:0] hw_q; reg [17:0] g_q;
    reg [1:0]  best_i;
    reg signed [31:0] best, second;
    reg [2:0]  a_cnt;
    reg        a_ph;                   // argmax: 0 = latch candidate z[a_cnt], 1 = compare it (no index mux + compare in one cycle)
    reg signed [31:0] zc;
    integer j;
    always @(posedge clk) begin
        h_v1 <= 1'b0; fr_v <= 1'b0;
        if (rst) begin
            hs <= H_IDLE;
        end else case (hs)
            H_IDLE: if (head_start) begin
                hs <= H_SUM; h_cnt <= 0; h_raddr <= 0; h_bin <= 0; h_wptr <= hcfg_wbase(head_sel);
                h_wr <= 0; h_rowst <= 0; h_binst <= 0; h_binrow <= 0; h_bx <= 0;
                h_rowlen_m1 <= (11'd1 << (hcfg_lgho(head_sel) - hcfg_lgb(head_sel) + hcfg_lgcg(head_sel))) - 11'd1;
                h_binw      <=  11'd1 << (hcfg_lgho(head_sel) - hcfg_lgb(head_sel) + hcfg_lgcg(head_sel));
                h_stride    <=  11'd1 << (hcfg_lgho(head_sel) + hcfg_lgcg(head_sel));
                h_bstride   <=  11'd1 << (2 * hcfg_lgho(head_sel) - hcfg_lgb(head_sel) + hcfg_lgcg(head_sel));
                h_bmax      <= (4'd1 << hcfg_lgb(head_sel)) - 4'd1;
                h_src <= hcfg_src(head_sel); h_lgcg <= hcfg_lgcg(head_sel);
                h_lgho <= hcfg_lgho(head_sel); h_lgb <= hcfg_lgb(head_sel);
                h_nw <= 11'd1 << (2 * (hcfg_lgho(head_sel) - hcfg_lgb(head_sel)) + hcfg_lgcg(head_sel));
                for (j = 0; j < 64; j = j + 1) g[j] <= 0;
                for (j = 0; j < 4; j = j + 1)              // retry pass: final head starts from the saved logits
                    z[j] <= head_bias(head_sel, j[1:0]) + (flip ? $signed(zsave[32*j +: 32]) : 32'sd0);
            end
            H_SUM: begin
                // issue reads; data returns 1 cycle later on act2 (registered read)
                if (h_cnt < h_nw) begin
                    if (h_wr == h_rowlen_m1) begin
                        h_wr <= 0; h_rowst <= h_rowst + h_stride; h_raddr <= h_rowst + h_stride;
                    end else begin
                        h_wr <= h_wr + 1'b1; h_raddr <= h_raddr + 1'b1;
                    end
                    h_v1 <= 1'b1; h_cg1 <= h_cnt[2:0] & h_cgmask;
                    h_cnt <= h_cnt + 1'b1;
                end else if (!h_v1 && !h_v2) begin
                    hs <= H_FC; f_cnt <= 0;
                end
            end
            H_FC: begin
                // 4 classes x C channels for this bin; C = 8 << lgcg
                if (f_cnt < (9'd32 << h_lgcg)) begin
                    hw_q <= hw_rom[h_wptr];
                    h_wptr <= h_wptr + 1'b1;
                    g_q  <= g[f_cnt[5:0] & ((6'd8 << h_lgcg) - 6'd1)];
                    fr_v <= 1'b1; fr_k <= f_cnt >> (h_lgcg + 3);
                    f_cnt <= f_cnt + 1'b1;
                end else if (!fr_v && !f_pv) begin
                    if (h_bin == (4'd1 << (2 * h_lgb)) - 4'd1) begin
                        hs <= H_ARG; a_cnt <= 1; a_ph <= 1'b0; best <= z[0]; best_i <= 0; second <= 32'sh80000000;
                    end else begin                          // next bin
                        h_bin <= h_bin + 1'b1; h_cnt <= 0; hs <= H_SUM;
                        h_raddr <= h_nb; h_rowst <= h_nb; h_binst <= h_nb; h_wr <= 0;
                        if (h_bx == h_bmax) begin h_bx <= 0; h_binrow <= h_nb; end else h_bx <= h_bx + 1'b1;
                        for (j = 0; j < 64; j = j + 1) g[j] <= 0;
                    end
                end
            end
            H_ARG: begin
                if (a_cnt < 4) begin
                    if (!a_ph) begin
                        zc <= z[a_cnt[1:0]]; a_ph <= 1'b1;
                    end else begin
                        if (zc > best) begin second <= best; best <= zc; best_i <= a_cnt[1:0]; end
                        else if (zc > second) second <= zc;
                        a_cnt <= a_cnt + 1'b1; a_ph <= 1'b0;
                    end
                end else hs <= H_MRG;
            end
            H_MRG: begin h_margin <= best - second; hs <= H_W; end   // registered margin, then compared (H_W)
            H_W:   hs <= H_DONE;
            H_DONE: begin
                hs <= H_IDLE;
                res_z[128*head_sel +: 128] <= {z[3], z[2], z[1], z[0]};
            end
            default: hs <= H_IDLE;
        endcase
        // pipelined parts (independent of state case above)
        h_v2 <= h_v1; h_cg2 <= h_cg1;
        if (h_v2) for (j = 0; j < 8; j = j + 1) g[{h_cg2, j[2:0]}] <= g[{h_cg2, j[2:0]}] + act2[8*j +: 8];
        f_pv <= fr_v; f_pk <= fr_k;
        f_prod <= hw_q * $signed({1'b0, g_q});
        for (j = 0; j < 4; j = j + 1)
            if (f_pv && f_pk == j) z[j] <= z[j] + f_prod;
    end
    // head reads: address h_raddr must be valid one cycle before data is used.
    // h_raddr is set to 0 at start; first word addressed while entering H_SUM.
    assign head_done   = (hs == H_DONE);
    assign head_cls    = best_i;
    assign head_margin = h_margin;

    // ------------------------------------------------------------------ sequencer
    wire [2:0] exit_here = cfg_exit(layer);
    reg [127:0] thr_f;                       // thresholds latched at frame start: a frame never sees a half-updated set
    wire signed [31:0] head_thr = thr_f[32*head_sel +: 32];
    reg h_lt, h_thr_off;                     // margin < threshold, threshold disabled: registered before H_DONE
    always @(posedge clk) begin h_lt <= head_margin < head_thr; h_thr_off <= (head_thr == 32'sh7FFFFFFF); end
    // Load governor. Quiet link: run full depth and take the second look. Frame arriving or waiting: allow the early
    // exits and skip the second look. A second look already under way is finished: a 25 MHz transfer lasts almost as long
    // as the second pass, so cancelling it did not help (train/governor_study.py).
    wire gov = (NH < 4) && !thr_f[96];
    reg p_any;
    always @(posedge clk) p_any <= bank_full[~rd_bank] || img_commit || img_rx;

    // GOV=4 is opt-in for this 16-lane design at 125 MHz with 25 MHz SPI.
    // A new payload needs at least 3072 * 40 clocks. If it hasn't started by
    // FULL - PAYLOAD, all six layers fit. At roughly regular spacing the next
    // two transfers can occupy both banks before retirement when the gap from
    // compute start to the next payload is less than half that difference.
    localparam [31:0] EARLY_CUTOFF = 143685 - 3072 * 40;
    localparam [31:0] CAP_CUTOFF = EARLY_CUTOFF / 2;
    wire four_level = (PO == 16) && (NL == 6) && (NH == 3) && (thr_f[127:96] == 32'd4);
    reg tight, urgent;
    always @(posedge clk) begin
        if (rst || st == S_IDLE) begin
            tight <= 1'b0; urgent <= 1'b0;
        end else begin
            if (cycles == CAP_CUTOFF) urgent <= p_any;
            if (cycles == EARLY_CUTOFF) tight <= p_any;
        end
    end
    // Recheck live pressure so an aborted transfer doesn't force an early answer.
    wire allow_early = !gov || (p_any && (!four_level || tight));
    wire cap_at_four = four_level && urgent && (head_sel == 1) && !h_thr_off;
    always @(posedge clk) begin
        eng_start <= 1'b0; head_start <= 1'b0;
        if (img_commit) bank_full[img_bank] <= 1'b1;
        if (rst) begin
            st <= S_IDLE; rd_bank <= 0; bank_full <= 2'b00; res_seq <= 0; layer <= 0; flip <= 1'b0;
            res_cls <= 0; res_exit <= 0; res_cycles <= 0; res_margin <= 0;
        end else begin
            if (st != S_IDLE) cycles <= cycles + 1'b1;
            case (st)
                S_IDLE: if (bank_full[rd_bank]) begin
                    layer <= 0; cycles <= 0; st <= S_LAYER; eng_start <= 1'b1; thr_f <= thr; flip <= 1'b0;
                end
                S_LAYER: if (eng_done) begin
                    // early heads are skipped on the retry pass; only the final head runs
                    if (exit_here[2] && !(flip && exit_here[1:0] != NH - 1)) begin
                        head_sel <= exit_here[1:0]; head_start <= 1'b1; st <= S_HEAD;
                    end else begin layer <= layer + 1'b1; eng_start <= 1'b1; end
                end
                S_HEAD: if (head_done) begin
                    if (head_sel != NH - 1 && (!allow_early || (h_lt && !cap_at_four))) begin
                        layer <= layer + 1'b1; eng_start <= 1'b1; st <= S_LAYER;
                    end else if (head_sel == NH - 1 && !flip && !h_thr_off && h_lt && !(gov && p_any)) begin
                        zsave <= {z[3], z[2], z[1], z[0]};      // not confident even at full depth: look again, mirrored
                        flip <= 1'b1; layer <= 0; eng_start <= 1'b1; st <= S_LAYER;
                    end else begin
                        res_cls <= head_cls; res_exit <= flip ? NH + 1 : head_sel + 1;
                        res_margin <= head_margin; res_cycles <= cycles + 1'b1;
                        res_seq <= res_seq + 1'b1; st <= S_IDLE;
                        bank_full[rd_bank] <= 1'b0; rd_bank <= ~rd_bank;   // input bank held until the frame is done
                    end
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule

// 8-bit unsigned activation x 8-bit signed weight, 2-cycle latency. Kept as modules so the DSP/fabric choice is an
// attribute Vivado always honours (on a register inside a generate loop it was not, with a 2-stage multiply).
(* use_dsp = "yes" *)
module mul_dsp (input wire clk, input wire [7:0] a, input wire [7:0] w, output reg signed [16:0] p);
    reg signed [16:0] m;
    always @(posedge clk) begin m <= $signed({1'b0, a}) * $signed(w); p <= m; end
endmodule

(* use_dsp = "no" *)
module mul_fab (input wire clk, input wire [7:0] a, input wire [7:0] w, output reg signed [16:0] p);
    reg signed [16:0] m;
`ifdef YOSYS
    integer b;
    reg signed [16:0] acc;
    always @(*) begin                       // Yosys: spell the multiplier out as shift-add
        acc = 17'sd0;
        for (b = 0; b < 8; b = b + 1) if (a[b]) acc = acc + ($signed({{9{w[7]}}, w}) <<< b);
    end
    always @(posedge clk) begin m <= acc; p <= m; end
`else
    always @(posedge clk) begin m <= $signed({1'b0, a}) * $signed(w); p <= m; end
`endif
endmodule
`default_nettype wire
