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
    output reg  [1:0]  bank_full,
    // control / result
    input  wire [127:0] thr,             // per-head margin thresholds, head h at [32h+:32] (signed)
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
    always @(posedge clk) begin
        c_hw <= cfg_hw(layer); c_lg_hw <= cfg_lg_hw(layer); c_cig <= cfg_cig(layer); c_lg_cig <= cfg_lg_cig(layer);
        c_cog <= cfg_cog(layer); c_lg_cog <= cfg_lg_cog(layer); c_cogp <= cfg_cogp(layer); c_pool <= cfg_pool(layer); c_wbase <= cfg_wbase(layer);
        c_qbase <= cfg_qbase(layer); c_S <= cfg_S(layer); c_src <= cfg_src(layer); c_dst <= cfg_dst(layer);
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
    wire [10:0] w_raddr = c_wbase + ((ocg * c_cig + icg) * 9) + tap;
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
            drain <= 6'd40;
        end else if (run) begin
            tap <= tap + 1'b1;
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
    reg [CW-1:0] ctl1, ctl2, ctl3, ctl4, ctl5, ctl6, ctl7;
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
    end

    // ------------------------------------------------------------------ S2: memory read (1-cycle registered)
    wire [10:0] a_rd_addr = run_d || ctl1[CW-1] ? a_raddr1 : h_raddr;
    reg  [23:0] in_q;
    reg  [63:0] a_q, b_q;
    reg  [64*PO-1:0] w_q;
    always @(posedge clk) begin
        in_q <= in_mem[{rd_bank, a_rd_addr[9:0]}];
        a_q  <= a_mem[a_rd_addr];
        b_q  <= b_mem[a_rd_addr];
        w_q  <= w_rom[w_raddr1];
    end
    wire [1:0]  rsrc = (st == S_HEAD) ? h_src : c_src;
    wire [63:0] act2 = (rsrc == 2'd0) ? {40'd0, in_q} : (rsrc == 2'd1) ? a_q : b_q;

    // ------------------------------------------------------------------ S3: operand registers (masked)
    reg [63:0]  act3;
    reg [64*PO-1:0] w3;
    always @(posedge clk) begin
        act3 <= ctl2[CW-2] ? 64'd0 : act2;   // pad -> zero
        w3   <= w_q;
    end

    // unsigned 8-bit x signed 8-bit product as a sum of shifted partial products (pure LUT/carry logic)
    function signed [16:0] mul_u8s8(input [7:0] a, input [7:0] w);
        reg signed [16:0] ws, acc;
        integer b;
        begin
            ws = {{9{w[7]}}, w};
            acc = 17'sd0;
            for (b = 0; b < 8; b = b + 1)
                if (a[b]) acc = acc + (ws <<< b);
            mul_u8s8 = acc;
        end
    endfunction

    // ------------------------------------------------------------------ S4..S7: multiply + adder tree per lane
    wire signed [31:0] lane_sum [0:PO-1];
    genvar o, i;
    generate
        for (o = 0; o < PO; o = o + 1) begin : lane
            wire signed [16:0] p4 [0:7];
            reg signed [17:0] s5 [0:3];
            reg signed [18:0] s6 [0:1];
            reg signed [19:0] s7;
            for (i = 0; i < 8; i = i + 1) begin : mul
                if (o < 8) begin : dsp          // lanes 0-7: DSP48E1
                    (* use_dsp = "yes" *) reg signed [16:0] pr;
                    always @(posedge clk) pr <= $signed({1'b0, act3[8*i +: 8]}) * $signed(w3[64*o + 8*i +: 8]);
                    assign p4[i] = pr;
                end else begin : fab            // lanes 8-15: LUT fabric
`ifdef YOSYS
                    reg signed [16:0] pr;       // Yosys ignores use_dsp: spell the multiplier out as shift-add
                    always @(posedge clk) pr <= mul_u8s8(act3[8*i +: 8], w3[64*o + 8*i +: 8]);
`else
                    (* use_dsp = "no" *) reg signed [16:0] pr;   // Vivado: compact LUT multiplier
                    always @(posedge clk) pr <= $signed({1'b0, act3[8*i +: 8]}) * $signed(w3[64*o + 8*i +: 8]);
`endif
                    assign p4[i] = pr;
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
    // ctl7 aligns with s7 (S0->ctl1 ... products at S4, tree S5-S7 => ctl7 at s7 output).
    wire c7_valid = ctl7[25], c7_first = ctl7[23], c7_last = ctl7[22];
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
    always @(posedge clk) begin
        r0_v <= 1'b0;
        if (rst) begin hleft <= 0; end
        else if (c7_valid && c7_last) begin
            for (k = 0; k < PO; k = k + 1) big[k] <= (c7_first ? 32'sd0 : acc[k]) + lane_sum[k];
            qbig <= q_rom[ctl7[5:0]]; bctl <= ctl7; hleft <= NP;
        end else if (hleft != 0) begin
            for (k = 0; k < 8; k = k + 1) r0_acc[k] <= big[8*(NP - hleft) + k];
            qw <= qbig[384*(NP - hleft) +: 384];
            r0_v <= 1'b1; r0_h <= (NP - hleft); r0_ctl <= bctl; hleft <= hleft - 1'b1;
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
    // R5: clamp + pool
    reg  [7:0] mx [0:15];                 // pool max per half: index {half, lane}
    reg  r5_v, r5_h; reg [CW-1:0] r5_ctl;
    wire signed [41:0] rnd = 42'sd1 <<< (c_S - 1);
    always @(posedge clk) begin
        r1_v <= r0_v && !rst; r1_ctl <= r0_ctl; r1_h <= r0_h;     // valid flags cleared on reset
        r2_v <= r1_v && !rst; r2_ctl <= r1_ctl; r2_h <= r1_h;
        r3_v <= r2_v && !rst; r3_ctl <= r2_ctl; r3_h <= r2_h;
        r4_v <= r3_v && !rst; r4_ctl <= r3_ctl; r4_h <= r3_h;
        r5_v <= r4_v && r4_ctl[20] && !rst; r5_ctl <= r4_ctl; r5_h <= r4_h;
        for (k = 0; k < 8; k = k + 1) begin
            r1_t[k] <= r0_acc[k] + $signed(qw[48*k +: 32]);
            r1_m[k] <= qw[48*k + 32 +: 16];
            r2_t[k] <= (r1_t[k] > 33'sd16777215) ? 25'sd16777215 :
                       (r1_t[k] < -33'sd16777216) ? -25'sd16777216 : r1_t[k][24:0];
            r2_m[k] <= r1_m[k];
            r3_p[k] <= r2_t[k] * $signed({1'b0, r2_m[k]});
            r4_s[k] <= (r3_p[k] + rnd) >>> c_S;
            if (r4_v) begin
                if (r4_ctl[21] || ((r4_s[k] < 0 ? 8'd0 : r4_s[k] > 255 ? 8'd255 : r4_s[k][7:0]) > mx[{r4_h, k[2:0]}]))
                    mx[{r4_h, k[2:0]}] <= (r4_s[k] < 0) ? 8'd0 : (r4_s[k] > 255) ? 8'd255 : r4_s[k][7:0];
            end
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
    localparam H_IDLE = 3'd0, H_SUM = 3'd1, H_FC = 3'd2, H_ARG = 3'd3, H_DONE = 3'd4;
    reg [2:0]  hs;
    reg [10:0] h_cnt, h_nw;            // word counter within the current bin / words per bin
    reg [1:0]  h_lgcg;                 // log2 channel groups (words per pixel)
    reg [2:0]  h_lgho;                 // log2 feature-map side
    reg [1:0]  h_lgb;                  // log2 bins per side
    reg [3:0]  h_bin;                  // current bin (by*B + bx)
    reg [11:0] h_wptr;                 // running head-weight address (weights stored in loop order)
    wire [2:0] h_lgs = h_lgho - h_lgb; // log2 bin side
    // word address of word t of bin b:  pix = ((by<<lgs) + row) * ho + (bx<<lgs) + col,  addr = pix*cog + cg
    function [10:0] haddr(input [3:0] b, input [10:0] t);
        reg [4:0] by, bx, row, col; reg [2:0] cg;
        begin
            cg  = t & ((11'd1 << h_lgcg) - 11'd1);
            col = (t >> h_lgcg) & ((11'd1 << h_lgs) - 11'd1);
            row = t >> (h_lgcg + h_lgs);
            by  = b >> h_lgb;  bx = b & ((4'd1 << h_lgb) - 4'd1);
            haddr = (((((by << h_lgs) + row) << h_lgho) | ((bx << h_lgs) + col)) << h_lgcg) | cg;
        end
    endfunction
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
    integer j;
    always @(posedge clk) begin
        h_v1 <= 1'b0; fr_v <= 1'b0;
        if (rst) begin
            hs <= H_IDLE;
        end else case (hs)
            H_IDLE: if (head_start) begin
                hs <= H_SUM; h_cnt <= 0; h_raddr <= 0; h_bin <= 0; h_wptr <= hcfg_wbase(head_sel);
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
                    h_raddr <= haddr(h_bin, h_cnt + 1'b1);
                    h_v1 <= 1'b1; h_cg1 <= h_cnt[2:0] & h_cgmask;
                    h_cnt <= h_cnt + 1'b1;
                end else if (!h_v1) begin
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
                        hs <= H_ARG; a_cnt <= 1; best <= z[0]; best_i <= 0; second <= 32'sh80000000;
                    end else begin                          // next bin
                        h_bin <= h_bin + 1'b1; h_cnt <= 0; hs <= H_SUM;
                        h_raddr <= haddr(h_bin + 1'b1, 11'd0);
                        for (j = 0; j < 64; j = j + 1) g[j] <= 0;
                    end
                end
            end
            H_ARG: begin
                if (a_cnt < 4) begin
                    if (z[a_cnt[1:0]] > best) begin second <= best; best <= z[a_cnt[1:0]]; best_i <= a_cnt[1:0]; end
                    else if (z[a_cnt[1:0]] > second) second <= z[a_cnt[1:0]];
                    a_cnt <= a_cnt + 1'b1;
                end else hs <= H_DONE;
            end
            H_DONE: begin
                hs <= H_IDLE;
                res_z[128*head_sel +: 128] <= {z[3], z[2], z[1], z[0]};
            end
            default: hs <= H_IDLE;
        endcase
        // pipelined parts (independent of state case above)
        h_v2 <= h_v1; h_cg2 <= h_cg1;
        if (h_v1) for (j = 0; j < 8; j = j + 1) g[{h_cg1, j[2:0]}] <= g[{h_cg1, j[2:0]}] + act2[8*j +: 8];
        f_pv <= fr_v; f_pk <= fr_k;
        f_prod <= hw_q * $signed({1'b0, g_q});
        if (f_pv) z[f_pk] <= z[f_pk] + f_prod;
    end
    // head reads: address h_raddr must be valid one cycle before data is used.
    // h_raddr is set to 0 at start; first word addressed while entering H_SUM.
    assign head_done   = (hs == H_DONE);
    assign head_cls    = best_i;
    assign head_margin = best - second;

    // ------------------------------------------------------------------ sequencer
    wire [2:0] exit_here = cfg_exit(layer);
    reg [127:0] thr_f;                       // thresholds latched at frame start: a frame never sees a half-updated set
    wire signed [31:0] head_thr = thr_f[32*head_sel +: 32];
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
                    if (head_sel != NH - 1 && head_margin < head_thr) begin
                        layer <= layer + 1'b1; eng_start <= 1'b1; st <= S_LAYER;
                    end else if (head_sel == NH - 1 && !flip && head_thr != 32'sh7FFFFFFF && head_margin < head_thr) begin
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
`default_nettype wire
