`timescale 1ns/1ps
// Identical SPI transactions for Icarus RTL and Vivado post-route functional simulation.
// settings.hex contains four threshold slots and the interval in ns (0 = serialized).
module tb_activity;
    reg clk = 0, spi_clk = 0, cs = 1, mosi = 0;
    wire miso, done_pin;
`ifdef SIM
    always #4 clk = ~clk;
    zero7_top #(.MEMDIR("")) dut (
`else
    always #25 clk = ~clk;
    zero7_top dut (
`endif
        .clk(clk), .rp_gpio11(spi_clk), .rp_gpio8(cs), .rp_gpio10(mosi),
        .rp_gpio9(miso), .rp_gpio25(done_pin), .led0(), .led1(), .led2());

    reg [23:0] images [0:4095];
    reg [31:0] settings [0:4];
    reg [7:0] rx, status [0:15];
    integer i, k, channel, frame, period, toggles = 0;
    time start_time, sent;
    reg recording = 0;
    always @(done_pin) if (recording) toggles = toggles + 1;

    task xfer(input [7:0] value, input integer half_ns);
        integer b;
        begin
            for (b=7; b>=0; b=b-1) begin
                mosi = value[b]; #(half_ns);
                spi_clk = 1; rx[b] = miso; #(half_ns); spi_clk = 0;
            end
        end
    endtask

    task receive(input integer wanted);
        integer j;
        begin
            cs = 0; #100;
            for (j=0; j<16; j=j+1) begin xfer(0, 100); status[j] = rx; end
            #50 cs = 1; #200;
            if (status[0] !== 8'ha5 || status[1][4] !== 0 ||
                (status[2] !== wanted[7:0] && status[2] !== wanted-1)) begin
                $display("FAIL unexpected status %h %h seq %d", status[0], status[1], status[2]);
                $finish;
            end
        end
    endtask

    task check_answer(input integer wanted);
        begin
            receive(wanted);
            while (status[2] != wanted) receive(wanted);
            $display("AEGLOS %0d %0d %0d %0d %0d", status[2], status[3][1:0], status[3][4:2],
                     {status[7], status[6], status[5], status[4]},
                     $signed({status[11], status[10], status[9], status[8]}));
        end
    endtask

    initial begin
        $readmemh("images.hex", images);
        $readmemh("settings.hex", settings);
        period = settings[4];
        #300100;  // allow MMCM lock and reset release before the SAIF capture
        for (i=0; i<4; i=i+1) begin
            cs = 0; #100;
            xfer(3+i, 20);
            for (k=0; k<4; k=k+1) xfer(settings[i][8*k+:8], 20);
            #50 cs = 1; #200;
        end
        start_time = $time; recording = 1;
        for (frame=0; frame<4; frame=frame+1) begin
            if (period > 0 && frame > 0) begin
                if ($time - sent >= period) begin $display("FAIL missed offered frame"); $finish; end
                #(period - ($time - sent));
            end
            sent = $time;
            cs = 0; #100; xfer(1, 20);
            for (k=0; k<1024; k=k+1)
                for (channel=0; channel<3; channel=channel+1)
                    xfer(images[1024*frame+k][8*channel+:8], 20);
            #50 cs = 1; #200;
            if (period == 0) check_answer(frame+1);
            else if (frame > 0) check_answer(frame);
        end
        if (period > 0) check_answer(4);
        if (toggles != 4) begin $display("FAIL done pin toggled %d times", toggles); $finish; end
        $display("TRANSFER_NS %0d", $time - start_time);
        $display("COMPLETE 4");
        $finish;
    end
    initial begin #25000000; $display("TIMEOUT"); $finish; end
endmodule
