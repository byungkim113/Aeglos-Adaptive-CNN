`timescale 1ns/1ps
// Core-level testbench: loads N images from img.hex (1024 x 24-bit words each, RGB packed {B,G,R}),
// runs inference, prints head logits and results for comparison with golden.py.
module tb_pwr;   // generated from tb_core.v by sim/power_saif.sh: core under u_top.u_core (netlist names), 125 MHz
    reg clk = 0, rst = 1;
    always #4 clk = ~clk;   // 125 MHz

    reg        img_we = 0, img_bank = 0, img_commit = 0;
    reg [9:0]  img_addr = 0;
    reg [23:0] img_data = 0;
    wire [1:0] bank_full;
    wire busy;
    wire [7:0] res_seq;
    wire [1:0] res_cls; wire [2:0] res_exit;
    wire [31:0] res_cycles;
    wire signed [31:0] res_margin;
    reg [127:0] thr;
    reg signed [31:0] t0, t1, t2;

    pwr_wrap u_top (
        .clk(clk), .rst(rst), .img_we(img_we), .img_bank(img_bank), .img_addr(img_addr), .img_data(img_data),
        .img_commit(img_commit), .img_rx(1'b0), .bank_full(bank_full), .thr(thr), .busy(busy), .res_seq(res_seq),
        .res_cls(res_cls), .res_exit(res_exit), .res_cycles(res_cycles), .res_margin(res_margin), .res_z());

    integer N, n, a, rstmid;
    reg [23:0] imgs [0:1024*1000-1];
    reg [7:0] seq0;

    // log head logits whenever a head finishes
    always @(posedge clk) if (u_top.u_core.hs == 3'd4)
        $display("HEAD %0d %0d %0d %0d %0d", u_top.u_core.head_sel, u_top.u_core.z[0], u_top.u_core.z[1], u_top.u_core.z[2], u_top.u_core.z[3]);

    initial begin
        if (!$value$plusargs("N=%d", N)) N = 6;
        if (!$value$plusargs("THR0=%d", t0)) t0 = 163932;
        if (!$value$plusargs("THR1=%d", t1)) t1 = 116272;
        if (!$value$plusargs("THR2=%d", t2)) t2 = 32209;
        thr = {32'sh7fffffff, t2, t1, t0};
        $readmemh("img.hex", imgs);
        repeat (5) @(posedge clk);
        rst = 0;
        @(posedge clk);
        if ($value$plusargs("RSTMID=%d", rstmid)) begin
            // directed test: start a frame, assert reset part-way through, then require clean results afterwards
            for (a = 0; a < 1024; a = a + 1) begin
                img_we <= 1; img_addr <= a; img_data <= imgs[(N - 1)*1024 + a]; @(posedge clk);
            end
            img_we <= 0; img_commit <= 1; @(posedge clk); img_commit <= 0;
            repeat (rstmid) @(posedge clk);
            rst = 1; repeat (10) @(posedge clk); rst = 0; @(posedge clk);
            img_bank = 0;
            $display("RSTMID at %0d cycles into a frame", rstmid);
        end
        for (n = 0; n < N; n = n + 1) begin
            // wait until target bank is free (double buffering: load next while computing)
            while (bank_full[img_bank]) @(posedge clk);
            for (a = 0; a < 1024; a = a + 1) begin
                img_we <= 1; img_addr <= a; img_data <= imgs[n*1024 + a];
                @(posedge clk);
            end
            img_we <= 0; img_commit <= 1;
            @(posedge clk);
            img_commit <= 0; img_bank <= ~img_bank;
            @(posedge clk);
        end
        // wait for all results
        while (res_seq != N[7:0]) @(posedge clk);
        repeat (10) @(posedge clk);
        $finish;
    end

    reg [7:0] last_seq = 0;
    always @(posedge clk) if (!rst && res_seq != last_seq) begin
        last_seq <= res_seq;
        $display("RES %0d cls %0d exit %0d cycles %0d margin %0d", res_seq, res_cls, res_exit, res_cycles, res_margin);
    end

    initial begin
        #200000000;  // 200 ms sim time guard
        $display("TIMEOUT");
        $finish;
    end
endmodule

module pwr_wrap (input wire clk, rst, img_we, img_bank, input wire [9:0] img_addr, input wire [23:0] img_data,
                 input wire img_commit, output wire [1:0] bank_full, input wire [127:0] thr, output wire busy,
                 output wire [7:0] res_seq, output wire [1:0] res_cls, output wire [2:0] res_exit,
                 output wire [31:0] res_cycles, output wire signed [31:0] res_margin, output wire [511:0] res_z);
    cnn_core #(.MEMDIR("")) u_core (.clk(clk), .rst(rst), .img_we(img_we), .img_bank(img_bank), .img_addr(img_addr),
        .img_data(img_data), .img_commit(img_commit), .img_rx(1'b0), .bank_full(bank_full), .thr(thr), .busy(busy), .res_seq(res_seq),
        .res_cls(res_cls), .res_exit(res_exit), .res_cycles(res_cycles), .res_margin(res_margin), .res_z(res_z));
endmodule
