// Drive only the external ports of zero7_top. SIM bypasses the clock generator.
#include <cstdint>
#include "Vzero7_top.h"
#include "verilated.h"

#define API extern "C" __declspec(dllexport)

namespace {
    VerilatedContext* context = nullptr;
    Vzero7_top* dut = nullptr;
    uint64_t cycles = 0;

    void advance(int count) {
        for (int i = 0; i < count; ++i) {
            dut->clk = 0;
            dut->eval();
            dut->clk = 1;
            dut->eval();
        }
        cycles += count;
    }
}

API void spi_init() {
    delete dut;
    delete context;
    context = new VerilatedContext;
    dut = new Vzero7_top{context};
    dut->rp_gpio8 = 1;
    dut->rp_gpio11 = 0;
    dut->rp_gpio10 = 0;
    advance(640);
    cycles = 0;
}

API uint64_t spi_cycles() { return cycles; }

// Clock lengths are in 8 ns steps. At 25 MHz, exercise both 2/3 and 3/2
// core-clock alignments of the SPI half-period. Sample MISO on rising SCLK.
API int spi_xfer(const uint8_t* tx, uint8_t* rx, int length, int clocks, int phase) {
    if (!dut || length <= 0 || clocks < 5 || clocks > 125 || (phase != 0 && phase != 1)) return -1;
    const int low = (clocks + phase) / 2;
    dut->rp_gpio8 = 0;
    advance(13);
    for (int i = 0; i < length; ++i) {
        uint8_t value = 0;
        for (int bit = 7; bit >= 0; --bit) {
            dut->rp_gpio10 = (tx[i] >> bit) & 1;
            advance(low);
            dut->rp_gpio11 = 1;
            value = (value << 1) | dut->rp_gpio9;
            advance(clocks - low);
            dut->rp_gpio11 = 0;
        }
        rx[i] = value;
    }
    advance(7);
    dut->rp_gpio8 = 1;
    advance(25);
    return 0;
}
