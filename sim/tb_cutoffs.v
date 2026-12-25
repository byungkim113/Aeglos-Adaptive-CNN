`timescale 1ns/1ps
// Exercise just the pressure sampler. The current transfer commits at the
// core input. Drive img_rx on falling edges around each sampling instant.
module tb_cutoffs;
    reg clk = 0, rst = 1, commit = 0, rx = 0;
    reg [31:0] mode;
    wire busy;
    always #4 clk = ~clk;
    cnn_core #(.MEMDIR("rtl/gen/")) dut (
        .clk(clk), .rst(rst), .img_we(1'b0), .img_bank(1'b0),
        .img_addr(10'd0), .img_data(24'd0), .img_commit(commit), .img_rx(rx),
        .thr({mode, 32'd2147483646, 32'd116272, 32'd163932}), .busy(busy));

    task check;
        input integer gap;
        input urgent, tight;
        begin
            rst = 1; rx = 0; mode = 4;
            repeat (3) @(negedge clk);
            if (dut.urgent !== 0 || dut.tight !== 0) $fatal(1, "reset left pressure set");
            rst = 0; commit = 1;
            @(negedge clk); commit = 0;
            @(negedge clk);
            if (!busy || dut.cycles !== 0) $fatal(1, "wrong start cycle");
            mode = 0;  // a later mode write must not change the current frame
            repeat (gap) @(negedge clk);
            rx = 1;
            while (dut.cycles < 20807) @(negedge clk);
            if (dut.four_level !== 1 || dut.urgent !== urgent || dut.tight !== tight ||
                dut.allow_early !== tight)
                $fatal(1, "gap %0d got urgent %b, tight %b", gap, dut.urgent, dut.tight);
            // An incomplete, aborted transfer stops qualifying at the decision.
            rx = 0;
            repeat (2) @(negedge clk);
            if (dut.allow_early !== 0) $fatal(1, "early exit after abort");
            $display("PASS gap %0d urgent %b tight %b", gap, urgent, tight);
        end
    endtask

    initial begin
        check(10401, 1, 1);
        check(10402, 0, 1);
        check(20804, 0, 1);
        check(20805, 0, 0);
        $finish;
    end
    initial begin #1000000; $fatal(1, "TIMEOUT"); end
endmodule
