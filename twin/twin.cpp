// Digital twin: the exact cnn_core RTL compiled by Verilator, exposed as a C API (DLL) for Python.
// Every result is produced by clocking the real RTL cycle by cycle; cycle counts are the hardware's.
#include <cstdint>
#include <cstring>
#include "Vcnn_core.h"
#include "verilated.h"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

static VerilatedContext* ctx = nullptr;
static Vcnn_core* top = nullptr;
static uint64_t total_cycles = 0;
static int bank = 0;

static inline void tick() {
    top->clk = 0; top->eval();
    top->clk = 1; top->eval();
    total_cycles++;
}

API int twin_init() {
    if (!ctx) { ctx = new VerilatedContext; top = new Vcnn_core{ctx}; }
    top->rst = 1; top->img_we = 0; top->img_commit = 0; top->img_bank = 0;
    for (int h = 0; h < 4; h++) top->thr[h] = 0x7fffffff;
    for (int i = 0; i < 8; i++) tick();
    top->rst = 0; tick();
    bank = 0;
    return 0;
}

// rgb: 32*32*3 bytes (row-major RGB). thr: 4 per-head thresholds.
// out[0..19] = cls, exit, cycles, margin, z[head 0..3][4] (heads not evaluated this frame hold stale values).
// Returns 0 on success, -1 on timeout.
API int twin_classify(const uint8_t* rgb, const int32_t* thr, int32_t* out) {
    for (int h = 0; h < 4; h++) top->thr[h] = (uint32_t)thr[h];
    while (top->bank_full & (1 << bank)) tick();
    for (int a = 0; a < 1024; a++) {
        top->img_we = 1; top->img_bank = bank; top->img_addr = a;
        top->img_data = rgb[3 * a] | (rgb[3 * a + 1] << 8) | (rgb[3 * a + 2] << 16);
        tick();
    }
    top->img_we = 0; top->img_commit = 1; tick();
    top->img_commit = 0; bank ^= 1;
    uint8_t seq0 = top->res_seq;
    for (int c = 0; c < 2000000 && top->res_seq == seq0; c++) tick();
    if (top->res_seq == seq0) return -1;
    out[0] = top->res_cls; out[1] = top->res_exit; out[2] = (int32_t)top->res_cycles; out[3] = (int32_t)top->res_margin;
    for (int k = 0; k < 16; k++) out[4 + k] = (int32_t)top->res_z[k];
    return 0;
}

API uint64_t twin_total_cycles() { return total_cycles; }

API void twin_close() {
    if (top) { top->final(); delete top; top = nullptr; }
    if (ctx) { delete ctx; ctx = nullptr; }
}
