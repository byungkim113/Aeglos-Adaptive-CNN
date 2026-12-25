// ZERO7 top: 20 MHz -> CLK_MHZ (default 125 MHz) MMCM, SPI0 link to Raspberry Pi 5, CNN core, LEDs.
//
// SPI protocol (mode 0, MSB first, SCLK <= CLK_MHZ/5: 25 MHz at the default 125 MHz core clock). Every transaction returns the status frame on MISO:
//   byte 0: 0xA5   1: {bank_full[1:0], busy, overflow, 4'h0}   2: res_seq   3: {3'h0, res_exit[2:0], res_cls}  (exit 4 = retried on the mirrored image)
//   4..7: res_cycles (LE)   8..11: res_margin (LE)   12..15: thr (LE)
// Commands (byte 0 on MOSI):
//   0x01 IMG : 3072 bytes RGBRGB... row-major 32x32. Committed at CS rise if complete; dropped if bank busy.
//   0x03 THR : 4 bytes LE margin threshold for exit 1 (0x7FFFFFFF disables that exit); 0x04 = exit 2; 0x05 = final head: retry on the mirrored image if its margin is below this
//   0x06 GOV : 4 bytes LE, 0 = load governor on, 0x7FFFFFFF = off (default). When on, the early exits and the skipped second
//              look only apply while another frame is arriving or waiting. Value 4 enables the four-level
//              governor on the 16-lane build at 125/25 MHz. It can force exit 2 below threshold under pressure.
//   other    : status read only
// GPIO25 (rp_done) toggles each time a new result is available (Pi can wait on the edge instead of polling).
`default_nettype none
module zero7_top #(
    parameter MEMDIR = "rtl/gen/",
    parameter real CLKOUT_DIV = 8.0   // VCO 1000 MHz / 8 = 125 MHz core clock (10.0 -> 100 MHz)
) (
    input  wire clk,          // 20 MHz
    input  wire rp_gpio11,    // SPI0 SCLK
    input  wire rp_gpio8,     // SPI0 CE0
    input  wire rp_gpio10,    // SPI0 MOSI
    output wire rp_gpio9,     // SPI0 MISO
    output wire rp_gpio25,    // result toggle
    output wire led0,
    output wire led1,
    output wire led2
);
    wire clkc, locked;
`ifdef SIM
    assign clkc = clk;  // testbench drives the core clock directly
    assign locked = 1'b1;
`else
    wire fb, clk_unbuf;
    MMCME2_BASE #(.CLKIN1_PERIOD(50.0), .CLKFBOUT_MULT_F(50.0), .DIVCLK_DIVIDE(1), .CLKOUT0_DIVIDE_F(CLKOUT_DIV))
        mmcm (.CLKIN1(clk), .CLKFBIN(fb), .CLKFBOUT(fb), .CLKOUT0(clk_unbuf), .LOCKED(locked), .RST(1'b0),
              .PWRDWN(1'b0), .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(), .CLKOUT3(),
              .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(), .CLKFBOUTB());
    BUFG bufg (.I(clk_unbuf), .O(clkc));
`endif
    reg [7:0] rst_cnt = 0;
    reg rst = 1'b1;
    always @(posedge clkc) begin
        if (!locked) begin rst_cnt <= 0; rst <= 1'b1; end
        else if (rst_cnt != 8'hFF) rst_cnt <= rst_cnt + 1'b1;
        else rst <= 1'b0;
    end

    cnn_top #(.MEMDIR(MEMDIR)) u_top (.clk(clkc), .rst(rst), .sclk(rp_gpio11), .cs_n(rp_gpio8), .mosi(rp_gpio10),
        .miso(rp_gpio9), .done_toggle(rp_gpio25), .led0(led0), .led1(led1), .led2(led2));
endmodule

module cnn_top #(
    parameter MEMDIR = "rtl/gen/"
) (
    input  wire clk, rst,
    input  wire sclk, cs_n, mosi,
    output wire miso,
    output wire done_toggle,
    output wire led0, led1, led2
);
`include "cnn_cfg.vh"
    wire [7:0] rx_byte; wire rx_valid; wire [15:0] rx_idx; wire cs_active, cs_rise, cs_fall;
    wire [15:0] tx_idx; reg [7:0] tx_byte;
    spi_slave u_spi (.clk(clk), .rst(rst), .sclk_in(sclk), .cs_n_in(cs_n), .mosi_in(mosi), .miso(miso),
        .rx_byte(rx_byte), .rx_valid(rx_valid), .rx_idx(rx_idx), .cs_active(cs_active), .cs_rise(cs_rise),
        .cs_fall(cs_fall), .tx_idx(tx_idx), .tx_byte(tx_byte));

    reg img_we, img_bank, img_commit;
    reg img_rx;                              // an accepted image transfer is in progress
    reg [9:0] img_addr; reg [23:0] img_data;
    wire [1:0] bank_full; wire busy;
    wire [7:0] res_seq; wire [1:0] res_cls; wire [2:0] res_exit; wire [31:0] res_cycles; wire signed [31:0] res_margin;
    reg [127:0] thr;

    cnn_core #(.MEMDIR(MEMDIR)) u_core (.clk(clk), .rst(rst), .img_we(img_we), .img_bank(img_bank),
        .img_addr(img_addr), .img_data(img_data), .img_commit(img_commit), .img_rx(img_rx), .bank_full(bank_full), .thr(thr),
        .busy(busy), .res_seq(res_seq), .res_cls(res_cls), .res_exit(res_exit), .res_cycles(res_cycles),
        .res_margin(res_margin), .res_z());

    // ---------------- command decode
    reg [7:0]  cmd;
    reg        drop, overflow;
    reg [1:0]  ch;
    reg [11:0] nbytes;
    reg [31:0] thr_sh;
    reg [15:0] wbuf;
    always @(posedge clk) begin
        img_we <= 1'b0; img_commit <= 1'b0;
        if (rst) begin
            img_bank <= 0; thr <= THR_DEFAULT; overflow <= 0; cmd <= 0; img_rx <= 1'b0;
        end else begin
            if (cs_fall) begin ch <= 0; nbytes <= 0; img_addr <= 10'h3FF; end
            if (rx_valid) begin
                if (rx_idx == 0) begin
                    cmd <= rx_byte;
                    drop <= bank_full[img_bank];
                    img_rx <= (rx_byte == 8'h01) && !bank_full[img_bank];
                    if (rx_byte == 8'h01 && bank_full[img_bank]) overflow <= 1'b1;
                end else begin
                    if (nbytes != 12'hFFF) nbytes <= nbytes + 1'b1;   // saturate: oversized transfers never wrap back to valid
                    if (cmd == 8'h01) begin
                        case (ch)
                            2'd0: begin wbuf[7:0] <= rx_byte; ch <= 2'd1; end
                            2'd1: begin wbuf[15:8] <= rx_byte; ch <= 2'd2; end
                            default: begin
                                ch <= 2'd0;
                                img_data <= {rx_byte, wbuf};
                                img_addr <= img_addr + 1'b1;
                                img_we <= !drop && (nbytes < 12'd3072);
                            end
                        endcase
                    end else if (cmd == 8'h03 || cmd == 8'h04 || cmd == 8'h05 || cmd == 8'h06) begin
                        thr_sh <= {rx_byte, thr_sh[31:8]};
                    end
                end
            end
            if (cs_rise) begin
                if (cmd == 8'h01 && !drop && nbytes == 12'd3072) begin
                    img_commit <= 1'b1;
                end
                if (cmd == 8'h03 && nbytes == 12'd4) thr[31:0]  <= thr_sh;
                if (cmd == 8'h04 && nbytes == 12'd4) thr[63:32] <= thr_sh;
                if (cmd == 8'h05 && nbytes == 12'd4) thr[95:64] <= thr_sh;
                if (cmd == 8'h06 && nbytes == 12'd4) thr[127:96] <= thr_sh;
                cmd <= 0; img_rx <= 1'b0;
            end
            if (img_commit) img_bank <= ~img_bank;
        end
    end

    // ---------------- status frame (snapshot at CS fall)
    reg [127:0] frame;
    always @(posedge clk) if (cs_fall || !cs_active)
        frame <= {thr[31:0], res_margin, res_cycles, {3'h0, res_exit, res_cls}, res_seq,
                  {bank_full, busy, overflow, 4'h0}, 8'hA5};
    always @(*) tx_byte = (tx_idx < 16) ? frame[8*tx_idx[3:0] +: 8] : 8'h00;

    assign done_toggle = res_seq[0];
    // LEDs: led0 = heartbeat/busy, led1/led2 = class code
    reg [24:0] hb;
    always @(posedge clk) hb <= hb + 1'b1;
    assign led0 = busy | hb[24];
    assign led1 = res_cls[0];
    assign led2 = res_cls[1];
endmodule
`default_nettype wire
