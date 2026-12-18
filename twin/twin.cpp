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
    top->rst = 1; top->img_we = 0; top->img_commit = 0; top->img_bank = 0; top->img_rx = 0;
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

// Open-loop stream with exact arrival cycles. start[i]: cycle when transfer i begins, tx: its length (>= 1024).
// A transfer that finds its bank occupied is dropped, as in zero7_top. Runs until every accepted frame is answered.
// out[12*i..]: status (0 dropped, 1 answered), cls, exit, reserved, cycles, margin, answer cycle (relative), commit cycle, z[4]
// of the final head (stale when the final head did not run). Returns the number of answers or -1 on timeout.
API int twin_stream(int n, const uint8_t* rgb, const int64_t* start, int tx, const int32_t* thr, int64_t* out) {
    if (tx < 1024) return -2;
    for (int h = 0; h < 4; h++) top->thr[h] = (uint32_t)thr[h];
    tick();
    int cur = -1, next = 0, pix = 0, fifo[4], head = 0, tail = 0, answered = 0;
    int64_t t = 0, t0 = 0, idle = 0;
    uint8_t seq = top->res_seq;
    for (;;) {
        top->img_we = 0; top->img_commit = 0;
        if (cur >= 0) {
            int64_t e = t - t0;
            if (pix < 1024 && e >= (int64_t)pix * tx / 1024) {
                const uint8_t* p = rgb + 3072 * (int64_t)cur + 3 * pix;
                top->img_we = 1; top->img_bank = bank; top->img_addr = pix++;
                top->img_data = p[0] | (p[1] << 8) | (p[2] << 16);
            }
            if (e == tx) {
                top->img_commit = 1; top->img_bank = bank; top->img_rx = 0; bank ^= 1;
                out[12 * cur + 7] = t; fifo[tail++ & 3] = cur; cur = -1;
            }
        } else if (next < n && t >= start[next]) {
            out[12 * next] = 0;
            if (!(top->bank_full & (1 << bank))) { cur = next; t0 = t; pix = 0; top->img_rx = 1; }
            next++;
        }
        tick(); t++; idle++;
        if (top->res_seq != seq) {
            if (head == tail) return -3;
            seq = top->res_seq; idle = 0; answered++;
            int64_t* o = out + 12 * fifo[head++ & 3];
            o[0] = 1; o[1] = top->res_cls; o[2] = top->res_exit; o[3] = 0; o[4] = top->res_cycles;
            o[5] = (int32_t)top->res_margin; o[6] = t;
            for (int k = 0; k < 4; k++) o[8 + k] = (int32_t)top->res_z[8 + k];
        }
        if (next >= n && cur < 0 && head == tail) return answered;
        if (head != tail && idle > 2000000) return -1;
        if (head == tail) idle = 0;
    }
}

API uint64_t twin_total_cycles() { return total_cycles; }

API void twin_close() {
    if (top) { top->final(); delete top; top = nullptr; }
    if (ctx) { delete ctx; ctx = nullptr; }
}
