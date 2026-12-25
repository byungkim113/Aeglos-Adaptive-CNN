`timescale 1ns/1ps
// System testbench: SPI master model (mode 0, 20 MHz) talking to zero7_top exactly like the Pi will.
module tb_top;
    reg clk = 0;
    real CLKH = 5.0;       // core clock half-period in ns (+CLKH=4 -> 125 MHz); SIM bypasses the MMCM
    initial if ($value$plusargs("CLKH=%f", CLKH)) ;
    always #(CLKH) clk = ~clk;
    reg sclk = 0, cs_n = 1, mosi = 0;
    wire miso, done_t, l0, l1, l2;
    zero7_top #(.MEMDIR("")) dut (.clk(clk), .rp_gpio11(sclk), .rp_gpio8(cs_n), .rp_gpio10(mosi), .rp_gpio9(miso),
        .rp_gpio25(done_t), .led0(l0), .led1(l1), .led2(l2));

    integer N, n, a, k, STRESS;
    integer period_ns;
    reg [31:0] gov;
    time t_start;
    reg signed [31:0] thr, thr1, thr2;
    reg [23:0] imgs [0:1024*64-1];
    reg [7:0] seq, ref_ce;
    reg [7:0] st [0:15];
    // SCLK low/high times in ns (default 25/25 = 20 MHz); +TLO= +THI= sweep speed and duty cycle
    integer TLO = 25, THI = 25;
    integer SLO = 0, SHI = 0;       // status-read SCLK times (0 = same as TLO/THI)
    integer tlo_s, thi_s;
    integer TMISO = 0, TSKEW = 0;   // MISO board delay back to the master; MOSI change delay after SCLK falls
    reg miso_d = 0;
    always @(miso) miso_d <= #(TMISO) miso;
    reg [7:0] rxb;
    task xfer_byte(input [7:0] tx);
        integer b;
        begin
            for (b = 7; b >= 0; b = b - 1) begin
                #(TSKEW) mosi = tx[b];
                #(TLO - TSKEW) sclk = 1; rxb[b] = miso_d;
                #THI sclk = 0;
            end
        end
    endtask

    task send_image(input integer n);
        begin
            cs_n = 0; #100;
            xfer_byte(8'h01);
            for (a = 0; a < 1024; a = a + 1) begin
                xfer_byte(imgs[n*1024 + a][7:0]); xfer_byte(imgs[n*1024 + a][15:8]); xfer_byte(imgs[n*1024 + a][23:16]);
            end
            #50 cs_n = 1; #200;
        end
    endtask

    task wait_print(input integer want);
        begin
            seq = 0;
            while (seq != want[7:0]) begin read_status; seq = st[2]; end
            if (want == 1) ref_ce = st[3];
            $display("RES %0d cls %0d exit %0d cycles %0d margin %0d status %h", st[2], st[3][1:0], st[3][4:2],
                     {st[7], st[6], st[5], st[4]}, $signed({st[11], st[10], st[9], st[8]}), st[1]);
        end
    endtask

    task read_status;
        integer k;
        begin
            tlo_s = TLO; thi_s = THI;
            if (SLO > 0) begin TLO = SLO; THI = SHI; end
            cs_n = 0; #100;
            for (k = 0; k < 16; k = k + 1) begin xfer_byte(8'h00); st[k] = rxb; end
            #50 cs_n = 1; #200;
            TLO = tlo_s; THI = thi_s;
        end
    endtask


    always @(posedge clk) if (dut.u_top.u_core.hs == 3'd4)
        $display("HEAD %0d %0d %0d %0d %0d", dut.u_top.u_core.head_sel, dut.u_top.u_core.z[0], dut.u_top.u_core.z[1],
                 dut.u_top.u_core.z[2], dut.u_top.u_core.z[3]);

    initial begin
        if (!$value$plusargs("N=%d", N)) N = 2;
        if (!$value$plusargs("THR0=%d", thr)) thr = 32'sh7fffffff;
        if (!$value$plusargs("THR1=%d", thr1)) thr1 = 32'sh7fffffff;
        if (!$value$plusargs("THR2=%d", thr2)) thr2 = 32'sh7fffffff;   // final slot: retry threshold
        if (!$value$plusargs("STRESS=%d", STRESS)) STRESS = 0;
        if ($value$plusargs("TLO=%d", TLO)) ;
        if ($value$plusargs("THI=%d", THI)) ;
        if ($value$plusargs("TMISO=%d", TMISO)) ;
        if ($value$plusargs("SLO=%d", SLO)) ;
        if ($value$plusargs("SHI=%d", SHI)) ;
        if ($value$plusargs("TSKEW=%d", TSKEW)) ;
        $readmemh("img.hex", imgs, 0, 1024 * N - 1);
        #5000;
        // set threshold
        cs_n = 0; #100;
        xfer_byte(8'h03);
        for (k = 0; k < 4; k = k + 1) xfer_byte(thr[8*k +: 8]);
        #50 cs_n = 1; #200;
        cs_n = 0; #100;
        xfer_byte(8'h04);
        for (k = 0; k < 4; k = k + 1) xfer_byte(thr1[8*k +: 8]);
        #50 cs_n = 1; #200;
        cs_n = 0; #100;
        xfer_byte(8'h05);
        for (k = 0; k < 4; k = k + 1) xfer_byte(thr2[8*k +: 8]);
        #50 cs_n = 1; #200;
        read_status;
        if (st[0] !== 8'hA5) begin $display("FAIL bad magic %h", st[0]); $finish; end
        if ({st[15], st[14], st[13], st[12]} !== thr) begin $display("FAIL thr readback"); $finish; end
        if ($value$plusargs("PERIOD=%d", period_ns)) begin
            // Pair sent at a fixed interval. Read status between transfers only at the quiet rate.
            if (N != 2 || !$value$plusargs("GOV=%d", gov)) $fatal(1, "pair needs N=2 and GOV");
            cs_n = 0; #100;
            xfer_byte(8'h06);
            for (k = 0; k < 4; k = k + 1) xfer_byte(gov[8*k +: 8]);
            #50 cs_n = 1; #200;
            t_start = $time;
            send_image(0);
            if (period_ns >= 4000000) wait_print(1);
            if ($time - t_start >= period_ns) $fatal(1, "transfer too long");
            #(period_ns - ($time - t_start));
            $display("Spacing %0d ns", $time - t_start);
            send_image(1);
            if (period_ns < 4000000) wait_print(1);
            wait_print(2);
        end else if (STRESS == 0) begin
            for (n = 0; n < N; n = n + 1) begin send_image(n); wait_print(n + 1); end
        end else begin
            // malformed traffic first: unknown command, then an image transfer aborted after 500 bytes
            cs_n = 0; #100; xfer_byte(8'h7E); xfer_byte(8'h12); xfer_byte(8'h34); #50 cs_n = 1; #200;
            cs_n = 0; #100; xfer_byte(8'h01);
            for (a = 0; a < 500; a = a + 1) xfer_byte(a[7:0]);
            #50 cs_n = 1; #200;
            // oversized image: 7,168 payload bytes (wraps a 12-bit counter back to 3,072) must be rejected
            cs_n = 0; #100; xfer_byte(8'h01);
            for (a = 0; a < 7168; a = a + 1) xfer_byte(a[7:0]);
            #50 cs_n = 1; #200;
            #2000000;                                     // give a wrongly-accepted frame time to finish
            read_status;
            if (st[0] !== 8'hA5 || st[2] !== 8'd0) begin $display("FAIL after malformed traffic: %h seq %0d", st[0], st[2]); $finish; end
            // streaming: image n+1 is sent while image n computes; a threshold write lands mid-inference
            for (n = 0; n < N; n = n + 1) begin
                send_image(n);
                cs_n = 0; #100; xfer_byte(8'h05); for (k = 0; k < 4; k = k + 1) xfer_byte(thr2[8*k +: 8]);
                #50 cs_n = 1; #200;                       // preserve the selected retry mode for queued frames
                if (n > 0) wait_print(n);
            end
            wait_print(N);
            // threshold snapshot: rewrite the exit-1 threshold to "always exit" 100 us into a frame; that frame
            // must still decide with the old value, i.e. reproduce image 0's first result
            send_image(0);
            #100000;
            cs_n = 0; #100; xfer_byte(8'h03); xfer_byte(8'h00); xfer_byte(8'h00); xfer_byte(8'h00); xfer_byte(8'h80);
            #50 cs_n = 1; #200;
            seq = 0;
            while (seq != N + 1) begin read_status; seq = st[2]; end
            if (st[3] !== ref_ce) begin $display("FAIL threshold snapshot: %h vs %h", st[3], ref_ce); $finish; end
            cs_n = 0; #100; xfer_byte(8'h03); for (k = 0; k < 4; k = k + 1) xfer_byte(thr[8*k +: 8]);
            #50 cs_n = 1; #200;
            $display("STRESS done");
        end
        $finish;
    end
    initial begin #100000000; $display("TIMEOUT"); $finish; end
endmodule
