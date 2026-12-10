// SPI mode-0 slave, oversampled in the core clock domain (SCLK <= clk/4).
// Byte stream interface: rx_byte/rx_valid per received byte, byte index (0 = command byte).
// MISO: byte n of a transaction = tx_byte (requested via tx_idx), MSB first.
`default_nettype none
module spi_slave (
    input  wire       clk,
    input  wire       rst,
    input  wire       sclk_in,
    input  wire       cs_n_in,
    input  wire       mosi_in,
    output reg        miso,
    output reg  [7:0] rx_byte,
    output reg        rx_valid,
    output reg [15:0] rx_idx,      // index of rx_byte within transaction
    output wire       cs_active,
    output reg        cs_rise,     // one-cycle pulse at end of transaction
    output reg        cs_fall,     // one-cycle pulse at start of transaction
    output wire [15:0] tx_idx,     // index of byte currently being transmitted
    input  wire [7:0] tx_byte
);
    // 2-flop synchronisers (bits [1:0]); bit [2] is only the previous sample used for SCLK edge detection
    (* ASYNC_REG = "TRUE" *) reg [2:0] sclk_s, cs_s, mosi_s;
    always @(posedge clk) begin
        sclk_s <= {sclk_s[1:0], sclk_in};
        cs_s   <= {cs_s[1:0], cs_n_in};
        mosi_s <= {mosi_s[1:0], mosi_in};
    end
    wire sclk_rise = (sclk_s[2:1] == 2'b01);
    wire cs_n = cs_s[1];
    assign cs_active = ~cs_n;

    reg [2:0]  bitcnt;
    reg [6:0]  sh;
    reg [15:0] idx;
    reg [7:0]  txsh;
    assign tx_idx = idx;

    always @(posedge clk) begin
        rx_valid <= 1'b0;
        cs_rise  <= 1'b0;
        cs_fall  <= 1'b0;
        if (rst) begin
            bitcnt <= 0; idx <= 0;
        end else if (cs_n) begin
            if (cs_s[2] == 1'b0) cs_rise <= 1'b1;
            bitcnt <= 0; idx <= 0;
        end else begin
            if (cs_s[2] == 1'b1) begin
                cs_fall <= 1'b1;
                // first byte: present its MSB immediately (master samples on first rising edge)
            end
            if (sclk_rise) begin
                if (bitcnt == 3'd7) begin
                    rx_byte  <= {sh, mosi_s[1]};
                    rx_valid <= 1'b1;
                    rx_idx   <= idx;
                    idx      <= idx + 1'b1;
                end
                sh     <= {sh[5:0], mosi_s[1]};
                bitcnt <= bitcnt + 1'b1;
            end
        end
    end

    // MISO: updated right after each detected rising edge (master already sampled), so the next bit
    // is stable well before the following rising edge. tx_byte must reflect tx_idx combinationally/with
    // at most one cycle of latency; it is loaded when bitcnt wraps to 0.
    reg load_pending;
    always @(posedge clk) begin
        if (rst || cs_n) begin
            load_pending <= 1'b1;
            miso <= 1'b0;
        end else if (load_pending) begin
            txsh <= {tx_byte[6:0], 1'b0};
            miso <= tx_byte[7];
            load_pending <= 1'b0;
        end else if (sclk_rise) begin
            if (bitcnt == 3'd7) begin
                load_pending <= 1'b1;   // next byte index is idx+1, loaded next cycle
            end else begin
                miso <= txsh[7];
                txsh <= {txsh[6:0], 1'b0};
            end
        end
    end
endmodule
`default_nettype wire
