// Verilator testbench for sa_accel, the memory-mapped accelerator.
//
// The C driver (sw/driver) is linked in unchanged, built with
// SA_ACCEL_MMIO_HOOKS: its register and buffer accesses arrive here as
// sa_mmio_read / sa_mmio_write and are run as bus transactions on the
// model, with the same timing as the Ibex Simple System bus (request in
// one cycle, response in the next, back to back). The DMA engine's bus
// host port is served from a model of system memory (an arena at
// 0x0010_0000, the SRAM address), granted only in cycles the CPU leaves
// the bus free, as with bus.sv's priority, and optionally refused at
// random on top. Test data the DMA engine must reach lives in the arena.
//
// Checks, against the C reference library in sw/lib:
//   * register map: ID, INFO, read-back, ROWS clamping, byte enables,
//     error responses for unmapped addresses, for the buffer halves a run
//     owns and for registers of a busy run or DMA transfer
//   * multi-pass runs: K not a multiple of N with garbage padding, bases,
//     row strides, range check (ERR)
//   * DMA transfers both ways at every byte alignment, stride 0, errors,
//     CPU accesses to the buffers during a transfer
//   * gemm_i8_i32_tiled and conv2d_im2col_i8_i32 with gemm_tile_accel
//     against gemm_i8_i32 and conv2d_direct_i8_i32
//   * gemm_i8_accel and gemm_i8_accel_dma (bias, hardware requantization,
//     unaligned rows) against gemm_i8_i32 + bias + requant_i32_to_i8
//   * im2col transfers (DMA_CTRL.IM2COL) against im2col_hwc_i8 for random
//     layer shapes, start pixels and input alignments, and their errors
//   * conv2d_i8_accel_dma against conv2d_direct_i8_i32 + bias +
//     requant_i32_to_i8, including the benchmark layers and the fallback
//   * the driver's waits with an interrupt handler that acknowledges DONE
//
//   ./Vsa_accel [seed]

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include <verilated.h>

#include "Vsa_accel.h"

#ifdef TRACE
#include <verilated_fst_c.h>
#endif

extern "C" {
#include "conv.h"
#include "gemm.h"
#include "requant.h"
#include "sa_accel.h"
}

namespace {

constexpr int N = ACCEL_DIM;
constexpr uint64_t kTimeout = 1000000;

std::unique_ptr<VerilatedContext> ctx;
std::unique_ptr<Vsa_accel> top;
uint64_t cycle, bus_accesses, dma_words;
unsigned checks, failures;
bool expect_errors;  // a test is provoking error responses on purpose
size_t depth;        // rows per run (driver), half of hw_depth
size_t hw_depth, a_depth, w_tiles;

// System memory seen by the DMA engine.
constexpr uint32_t kMemBase = 0x100000;
constexpr size_t kMemSize = 4 << 20;
std::vector<uint8_t> mem(kMemSize);
size_t mem_top;
int gnt_stall_pct;  // chance that the bus refuses the DMA engine a cycle
bool isr_ack;       // model an interrupt handler that acknowledges DONE
uint64_t isr_acks;
uint64_t idle_polls;  // STATUS reads in a row that saw the block idle

#ifdef TRACE
std::unique_ptr<VerilatedFstC> trace;
#endif

uint64_t rng_state = 0x9e3779b97f4a7c15ull;

uint32_t rnd() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<uint32_t>((rng_state * 0x2545f4914f6cdd1dull) >> 32);
}

int8_t rnd_i8() { return static_cast<int8_t>(rnd()); }
uint32_t rnd_range(uint32_t lo, uint32_t hi) { return lo + rnd() % (hi - lo + 1); }

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        checks++;                                                            \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            if (failures <= 20) {                                            \
                std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);  \
                std::printf(__VA_ARGS__);                                    \
                std::printf("\n");                                           \
            }                                                                \
        }                                                                    \
    } while (0)

template <typename T>
void check_buf(const char* what, const T* got, const T* want, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (got[i] != want[i]) {
            CHECK(got[i] == want[i], "%s[%zu]: got %" PRId32 ", want %" PRId32, what, i,
                  static_cast<int32_t>(got[i]), static_cast<int32_t>(want[i]));
            return;
        }
    }
    checks++;
}

// Arena allocation, 8-byte aligned; mem_reset() frees everything.
template <typename T>
T* mem_alloc(size_t count) {
    size_t bytes = (count * sizeof(T) + 7) & ~size_t{7};
    if (mem_top + bytes > kMemSize) {
        std::printf("FAIL test memory exhausted\n");
        std::exit(1);
    }
    T* p = reinterpret_cast<T*>(&mem[mem_top]);
    mem_top += bytes;
    return p;
}

void mem_reset() { mem_top = 0; }

uint32_t mem_addr(const void* p) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    if (b < mem.data() || b > mem.data() + kMemSize) {
        std::printf("FAIL pointer outside the DMA memory model\n");
        std::exit(1);
    }
    return kMemBase + static_cast<uint32_t>(b - mem.data());
}

// The DMA engine's bus host port: granted when the CPU is not on the bus,
// answered in the next cycle like an SRAM. Addresses outside the memory
// model answer with an error.
void host_port_before_edge(bool& pending, bool& we, uint32_t& addr, uint32_t& be,
                           uint32_t& wdata) {
    bool gnt = top->host_req_o && !top->req_i &&
               !(gnt_stall_pct > 0 && static_cast<int>(rnd() % 100) < gnt_stall_pct);
    top->host_gnt_i = gnt;
    top->eval();
    pending = gnt;
    we = top->host_we_o;
    addr = top->host_addr_o;
    be = top->host_be_o;
    wdata = top->host_wdata_o;
}

void host_port_after_edge(bool pending, bool we, uint32_t addr, uint32_t be, uint32_t wdata) {
    top->host_rvalid_i = pending;
    top->host_err_i = 0;
    top->host_rdata_i = 0;
    if (!pending)
        return;
    dma_words++;
    uint32_t off = (addr & ~3u) - kMemBase;
    if (addr < kMemBase || off + 4 > kMemSize) {
        top->host_err_i = 1;
        return;
    }
    if (we) {
        for (int b = 0; b < 4; b++)
            if (be & (1u << b))
                mem[off + b] = static_cast<uint8_t>(wdata >> (8 * b));
    } else {
        top->host_rdata_i = static_cast<uint32_t>(mem[off]) | mem[off + 1] << 8 |
                            mem[off + 2] << 16 | static_cast<uint32_t>(mem[off + 3]) << 24;
    }
}

void tick() {
    bool pending, we;
    uint32_t addr, be, wdata;

    top->eval();
    host_port_before_edge(pending, we, addr, be, wdata);
#ifdef TRACE
    trace->dump(cycle * 10 + 4);
#endif
    top->clk_i = 1;
    top->eval();
#ifdef TRACE
    trace->dump(cycle * 10 + 5);
#endif
    top->clk_i = 0;
    host_port_after_edge(pending, we, addr, be, wdata);
    top->eval();
    cycle++;
}

void reset() {
    top->req_i = 0;
    top->host_gnt_i = 0;
    top->host_rvalid_i = 0;
    top->host_err_i = 0;
    top->clk_i = 0;
    top->rst_ni = 0;
    top->eval();
    tick();
    tick();
    top->rst_ni = 1;
    top->eval();
}

// One bus transaction: request in this cycle, response after the edge,
// then a cycle with the bus free (Ibex takes at least two cycles per load
// or store, which leaves the DMA engine every other cycle while it polls).
bool bus(uint32_t addr, bool we, uint32_t be, uint32_t wdata, uint32_t* rdata) {
    top->req_i = 1;
    top->addr_i = SA_ACCEL_BASE + addr;
    top->we_i = we;
    top->be_i = be;
    top->wdata_i = wdata;
    tick();
    top->req_i = 0;
    top->eval();
    bus_accesses++;
    if (!top->rvalid_o) {
        std::printf("FAIL no response at cycle %" PRIu64 "\n", cycle);
        std::exit(1);
    }
    if (rdata)
        *rdata = top->rdata_o;
    bool err = top->err_o;
    if (err && !expect_errors)
        CHECK(!err, "unexpected bus error, addr 0x%04x we %d", addr, we);
    tick();
    return err;
}

}  // namespace

extern "C" uint32_t sa_mmio_read(uint32_t off) {
    uint32_t v = 0;
    // The handler runs as soon as the line is high, before the read.
    if (isr_ack && top->irq_o) {
        bus(SA_REG_DONE, true, 0xf, SA_DONE_RUN | SA_DONE_DMA, nullptr);
        ++isr_acks;
    }
    bus(off, false, 0xf, 0, &v);
    // A driver that keeps polling an idle block with no DONE flag set waits forever.
    const uint32_t live = SA_STATUS_BUSY | SA_STATUS_DONE | SA_STATUS_DMA_BUSY | SA_STATUS_DMA_DONE;
    idle_polls = (isr_ack && off == SA_REG_STATUS && !(v & live)) ? idle_polls + 1 : 0;
    if (idle_polls > 100000) {
        std::printf("FAIL driver still waiting after the interrupt handler acknowledged DONE\n"
                    "FAILED\n");
        std::exit(1);
    }
    return v;
}

extern "C" void sa_mmio_write(uint32_t off, uint32_t value) {
    bus(off, true, 0xf, value, nullptr);
}

extern "C" uint32_t sa_mmio_ext_addr(const void* p) { return mem_addr(p); }

namespace {

void fill(int8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++)
        p[i] = rnd_i8();
}

// ---------------------------------------------------------------------------
// Register map
// ---------------------------------------------------------------------------

void test_regs() {
    uint32_t v = 0;

    CHECK(sa_mmio_read(SA_REG_ID) == SA_ID_VALUE, "ID");
    v = sa_mmio_read(SA_REG_INFO);
    CHECK((v & 0xff) == static_cast<uint32_t>(N), "INFO.N = %u", v & 0xff);
    CHECK((v >> 16) == hw_depth, "INFO.DEPTH = %u", v >> 16);
    CHECK(v & SA_INFO_IM2COL, "INFO.IM2COL");
    CHECK(v & SA_INFO_DONE, "INFO.DONE");
    CHECK(sa_mmio_read(SA_REG_DONE) == 0, "DONE after reset");
    CHECK(sa_accel_has_im2col(), "driver sees the im2col mode");
    CHECK(depth == std::min(hw_depth, a_depth) / 2, "driver depth %zu", depth);
    CHECK(sa_mmio_read(SA_REG_STATUS) == 0, "STATUS after reset");
    CHECK(sa_mmio_read(SA_REG_K) == static_cast<uint32_t>(N), "K resets to N");
    CHECK(sa_mmio_read(SA_REG_A_RSTRIDE) == 1, "A_RSTRIDE resets to 1");

    // New registers read back (16-bit fields keep their low half).
    const uint32_t rw16[] = {SA_REG_K, SA_REG_A_BASE, SA_REG_A_RSTRIDE, SA_REG_W_BASE,
                             SA_REG_C_BASE, SA_REG_DMA_LOC, SA_REG_DMA_BYTES, SA_REG_DMA_ROWS,
                             SA_REG_DMA_LOC_STRIDE, SA_REG_IM_CHAN, SA_REG_IM_PAD,
                             SA_REG_IM_OUT_W};
    for (uint32_t r : rw16) {
        uint32_t old = sa_mmio_read(r);
        sa_mmio_write(r, 0xabcd1234);
        CHECK(sa_mmio_read(r) == 0x1234, "register 0x%03x reads 0x%x", r, sa_mmio_read(r));
        sa_mmio_write(r, old);
    }
    sa_mmio_write(SA_REG_DMA_EXT, 0xdeadbeef);
    CHECK(sa_mmio_read(SA_REG_DMA_EXT) == 0xdeadbeef, "DMA_EXT");
    sa_mmio_write(SA_REG_DMA_EXT_STRIDE, 0x12345678);
    CHECK(sa_mmio_read(SA_REG_DMA_EXT_STRIDE) == 0x12345678, "DMA_EXT_STRIDE");
    for (uint32_t r : {SA_REG_IM_SIZE, SA_REG_IM_KERNEL, SA_REG_IM_START}) {
        sa_mmio_write(r, 0x89abcdef);
        CHECK(sa_mmio_read(r) == 0x89abcdef, "register 0x%03x", r);
        sa_mmio_write(r, 0);
    }
    sa_mmio_write(SA_REG_DMA_EXT, 0);
    sa_mmio_write(SA_REG_DMA_EXT_STRIDE, 0);
    sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_TO_MEM);
    CHECK(sa_mmio_read(SA_REG_DMA_CTRL) == SA_DMA_TO_MEM, "DMA_CTRL.DIR");
    sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_IM2COL);
    CHECK(sa_mmio_read(SA_REG_DMA_CTRL) == SA_DMA_IM2COL, "DMA_CTRL.IM2COL");
    sa_mmio_write(SA_REG_DMA_CTRL, 0);
    sa_mmio_write(SA_REG_IRQ_EN, 0xff);
    CHECK(sa_mmio_read(SA_REG_IRQ_EN) == 3, "IRQ_EN");
    CHECK(!top->irq_o, "irq with nothing done");
    sa_mmio_write(SA_REG_IRQ_EN, 0);

    sa_mmio_write(SA_REG_RQ_MULT, 0x12345678);
    sa_mmio_write(SA_REG_RQ_SHIFT, 0xffffffff);
    sa_mmio_write(SA_REG_RQ_ZP, 0xfffffff0);
    sa_mmio_write(SA_REG_RQ_RELU, 3);
    CHECK(sa_mmio_read(SA_REG_RQ_MULT) == 0x12345678, "RQ_MULT");
    CHECK(sa_mmio_read(SA_REG_RQ_SHIFT) == 0x3f, "RQ_SHIFT");
    CHECK(sa_mmio_read(SA_REG_RQ_ZP) == 0xfffffff0, "RQ_ZP");
    CHECK(sa_mmio_read(SA_REG_RQ_RELU) == 1, "RQ_RELU");

    sa_mmio_write(SA_REG_ROWS, 5);
    CHECK(sa_mmio_read(SA_REG_ROWS) == 5, "ROWS");
    sa_mmio_write(SA_REG_ROWS, 0x7fffffff);
    CHECK(sa_mmio_read(SA_REG_ROWS) == hw_depth, "ROWS clamps to DEPTH");

    // Mode bits read back, START does not.
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_RQ | SA_CTRL_ACC_ZERO);
    CHECK(sa_mmio_read(SA_REG_CTRL) == (SA_CTRL_RQ | SA_CTRL_ACC_ZERO), "CTRL");
    sa_mmio_write(SA_REG_CTRL, 0);

    // Weight rows and buffers read back, with byte enables, in both halves.
    size_t w_rows = w_tiles * N;
    const size_t w_probe[] = {0, 1, static_cast<size_t>(N) - 1, w_rows / 2 - 1, w_rows / 2,
                              w_rows - 1};
    for (size_t r : w_probe)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            sa_mmio_write(SA_W_ADDR(r, b), 0x01020304u * static_cast<uint32_t>(r + 1) + b);
    for (size_t r : w_probe)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            CHECK(sa_mmio_read(SA_W_ADDR(r, b)) == 0x01020304u * static_cast<uint32_t>(r + 1) + b,
                  "W[%zu] word %u", r, b);
    for (size_t i : {size_t{0}, hw_depth / 2, hw_depth - 1})
        for (unsigned b = 0; b < SA_A_WORDS; b++) {
            sa_mmio_write(SA_Q_ADDR(i, b), 0x51525354u ^ static_cast<uint32_t>(i * 8 + b));
            CHECK(sa_mmio_read(SA_Q_ADDR(i, b)) == (0x51525354u ^ static_cast<uint32_t>(i * 8 + b)),
                  "Q[%zu] word %u", i, b);
        }
    sa_mmio_write(SA_A_ADDR(a_depth - 1, 0), 0x600df00d);
    CHECK(sa_mmio_read(SA_A_ADDR(a_depth - 1, 0)) == 0x600df00d, "last A unit");

    size_t last = hw_depth - 1;
    sa_mmio_write(SA_A_ADDR(last, 0), 0xa1a2a3a4);
    bus(SA_A_ADDR(last, 0), true, 0x2, 0x0000bb00, nullptr);
    bus(SA_A_ADDR(last, 0), true, 0x8, 0xcc000000, nullptr);
    CHECK(sa_mmio_read(SA_A_ADDR(last, 0)) == 0xcca2bba4, "A byte enables: 0x%08x",
          sa_mmio_read(SA_A_ADDR(last, 0)));
    for (int j = 0; j < N; j++)
        sa_mmio_write(SA_C_ADDR(last, j), 0xc0de0000u + static_cast<uint32_t>(j));
    for (int j = 0; j < N; j++)
        CHECK(sa_mmio_read(SA_C_ADDR(last, j)) == 0xc0de0000u + static_cast<uint32_t>(j),
              "C[last][%d]", j);
    bus(SA_C_ADDR(last, 1), true, 0x1, 0x55, nullptr);
    CHECK(sa_mmio_read(SA_C_ADDR(last, 1)) == 0xc0de0055u, "C byte enable");

    // Unmapped addresses answer with an error.
    expect_errors = true;
    CHECK(bus(0x004C, false, 0xf, 0, nullptr), "read in the register gap");
    CHECK(bus(0x004C, true, 0xf, 0, nullptr), "write in the register gap");
    CHECK(bus(0x0084, false, 0xf, 0, nullptr), "read past the last register");
    CHECK(bus(0x03FC, true, 0xf, 0, nullptr), "write past the last register");
    if (SA_W_ADDR(w_rows, 0) < SA_Q_OFF)
        CHECK(bus(SA_W_ADDR(w_rows, 0), false, 0xf, 0, nullptr), "W row W_TILES * N");
    if (hw_depth * SA_A_STRIDE * 4 < 0x2000)
        CHECK(bus(SA_Q_ADDR(hw_depth, 0), false, 0xf, 0, nullptr), "Q row DEPTH");
    if (a_depth * SA_A_STRIDE * 4 < 0x4000)
        CHECK(bus(SA_A_ADDR(a_depth, 0), false, 0xf, 0, nullptr), "A unit A_DEPTH");
    if (hw_depth * SA_C_STRIDE * 4 < 0x8000)
        CHECK(bus(SA_C_ADDR(hw_depth, 0), true, 0xf, 0, nullptr), "C row DEPTH");
    if (N < SA_C_STRIDE)
        CHECK(bus(SA_C_ADDR(0, N), false, 0xf, 0, nullptr), "C lane N");
    expect_errors = false;
}

// Pack INT8 lanes p0..p0+3 of row into a word (lanes past n are 0).
uint32_t pack(const int8_t* row, size_t p0, size_t n) {
    uint32_t word = 0;
    for (size_t t = 0; t < 4 && p0 + t < n; t++)
        word |= static_cast<uint32_t>(static_cast<uint8_t>(row[p0 + t])) << (8 * t);
    return word;
}

void wait_idle(uint32_t busy_bit, const char* what) {
    uint64_t start = cycle;
    while (sa_mmio_read(SA_REG_STATUS) & busy_bit)
        if (cycle - start > kTimeout) {
            std::printf("FAIL %s never finished\nFAILED\n", what);
            std::exit(1);
        }
}

void default_layout() {
    sa_mmio_write(SA_REG_K, N);
    sa_mmio_write(SA_REG_A_BASE, 0);
    sa_mmio_write(SA_REG_A_RSTRIDE, 1);
    sa_mmio_write(SA_REG_W_BASE, 0);
    sa_mmio_write(SA_REG_C_BASE, 0);
}

// While a run is going, the halves it owns and the run registers are
// locked, the other halves, the DMA registers and register reads work,
// and the run is not disturbed.
void test_busy() {
    int8_t w[N][N];
    std::vector<int8_t> a(depth * N);
    std::vector<int32_t> c(depth * N, 0), want(depth * N);
    uint32_t v = 0;

    fill(&w[0][0], N * N);
    fill(a.data(), a.size());
    gemm_i8_i32(depth, N, N, a.data(), N, &w[0][0], N, want.data(), N);

    default_layout();
    for (int p = 0; p < N; p++)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            sa_mmio_write(SA_W_ADDR(p, b), pack(w[p], 4 * b, N));
    for (size_t i = 0; i < depth; i++)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            sa_mmio_write(SA_A_ADDR(i, b), pack(&a[i * N], 4 * b, N));
    sa_mmio_write(SA_REG_ROWS, static_cast<uint32_t>(depth));
    sa_mmio_write(SA_REG_IRQ_EN, SA_IRQ_RUN);
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);

    v = sa_mmio_read(SA_REG_STATUS);
    CHECK(v == SA_STATUS_BUSY, "STATUS while running: 0x%x", v);
    CHECK(!top->irq_o, "irq while running");
    expect_errors = true;
    CHECK(bus(SA_A_ADDR(0, 0), false, 0xf, 0, nullptr), "A read while busy");
    CHECK(bus(SA_C_ADDR(0, 0), false, 0xf, 0, nullptr), "C read while busy");
    CHECK(bus(SA_C_ADDR(0, 0), true, 0xf, 0, nullptr), "C write while busy");
    CHECK(bus(SA_W_ADDR(0, 0), true, 0xf, 0, nullptr), "W write while busy");
    CHECK(bus(SA_Q_ADDR(0, 0), false, 0xf, 0, nullptr), "Q read while busy");
    CHECK(bus(SA_REG_ROWS, true, 0xf, 1, nullptr), "ROWS write while busy");
    CHECK(bus(SA_REG_K, true, 0xf, 1, nullptr), "K write while busy");
    CHECK(bus(SA_REG_C_BASE, true, 0xf, 1, nullptr), "C_BASE write while busy");
    CHECK(bus(SA_REG_CTRL, true, 0xf, SA_CTRL_START, nullptr), "START while busy");
    expect_errors = false;
    // The other halves stay usable.
    sa_mmio_write(SA_A_ADDR(a_depth / 2, 0), 0x11223344);
    sa_mmio_write(SA_C_ADDR(hw_depth / 2, 0), 0x55667788);
    sa_mmio_write(SA_W_ADDR(w_tiles * N / 2, 0), 0x99aabbcc);
    sa_mmio_write(SA_Q_ADDR(hw_depth / 2, 0), 0x0d0e0f10);
    sa_mmio_write(SA_REG_DMA_ROWS, 3);
    CHECK(sa_mmio_read(SA_A_ADDR(a_depth / 2, 0)) == 0x11223344, "A other half while busy");
    CHECK(sa_mmio_read(SA_C_ADDR(hw_depth / 2, 0)) == 0x55667788, "C other half while busy");
    CHECK(sa_mmio_read(SA_W_ADDR(w_tiles * N / 2, 0)) == 0x99aabbcc, "W other half while busy");
    CHECK(sa_mmio_read(SA_Q_ADDR(hw_depth / 2, 0)) == 0x0d0e0f10, "Q other half while busy");
    CHECK(sa_mmio_read(SA_REG_DMA_ROWS) == 3, "DMA register while busy");
    sa_mmio_write(SA_REG_DMA_ROWS, 0);
    CHECK(sa_mmio_read(SA_REG_ROWS) == depth, "ROWS unchanged");

    wait_idle(SA_STATUS_BUSY, "run");
    CHECK(sa_mmio_read(SA_REG_STATUS) == SA_STATUS_DONE, "STATUS after the run");
    CHECK(top->irq_o, "no irq after the run");
    sa_mmio_write(SA_REG_IRQ_EN, 0);
    CHECK(!top->irq_o, "irq with IRQ_EN clear");

    // Weight load (N) + one-cycle buffer read + rows + array latency, and
    // the cycle that writes the last row and returns to idle.
    uint32_t cyc = sa_mmio_read(SA_REG_CYCLES);
    uint32_t want_cyc = static_cast<uint32_t>(N + 1 + depth + 2 * N - 1 + 1);
    CHECK(cyc == want_cyc, "CYCLES %u, want %u", cyc, want_cyc);

    for (size_t i = 0; i < depth; i++)
        for (int j = 0; j < N; j++)
            c[i * N + j] = static_cast<int32_t>(sa_mmio_read(SA_C_ADDR(i, j)));
    check_buf("busy test result", c.data(), want.data(), c.size());
}

// Multi-pass runs, set up by hand: K not a multiple of N (the A lanes past
// K in the last pass hold garbage, and so do the padding rows of the last
// weight tile), rows strided in A, operands at bases in either half, with
// and without ACC_ZERO and RQ. Also the cycle count of back-to-back passes
// and the range check.
void run_multipass(size_t rows, size_t k, int half, bool acc_zero, bool rq, size_t rstride_pad) {
    size_t kt = std::max<size_t>(1, (k + N - 1) / N);
    size_t rstride = kt + rstride_pad;
    if (kt > w_tiles / 2 || rows > hw_depth / 2 || (rows - 1) * rstride + kt > a_depth / 2)
        return;
    uint32_t a_base = static_cast<uint32_t>(half * a_depth / 2 + rnd_range(0, 1) *
                                            ((a_depth / 2 - ((rows - 1) * rstride + kt)) / 2));
    uint32_t w_base = static_cast<uint32_t>(half * w_tiles / 2 + rnd_range(0, 1) *
                                            ((w_tiles / 2 - kt) / 2));
    uint32_t c_base = static_cast<uint32_t>(half * hw_depth / 2 + rnd_range(0, 1) *
                                            ((hw_depth / 2 - rows) / 2));
    std::vector<int8_t> a(rows * kt * N), wt(kt * N * N);
    std::vector<int32_t> acc(rows * N), want(rows * N);
    requant_params rqp = {static_cast<int32_t>(rnd() >> 2), rnd_range(16, 36),
                          static_cast<int32_t>(rnd_range(0, 30)) - 15, static_cast<int>(rnd() & 1)};

    fill(a.data(), a.size());      // lanes past K included: garbage
    fill(wt.data(), wt.size());    // rows past K included: garbage
    for (auto& x : acc)
        x = static_cast<int32_t>(rnd());
    for (size_t i = 0; i < rows; i++)
        for (int j = 0; j < N; j++) {
            uint32_t sum = acc_zero ? 0u : static_cast<uint32_t>(acc[i * N + j]);
            for (size_t kk = 0; kk < k; kk++)
                sum += static_cast<uint32_t>(a[i * kt * N + kk] * wt[kk * N + j]);
            want[i * N + j] = static_cast<int32_t>(sum);
        }

    for (size_t r = 0; r < kt * N; r++)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            sa_mmio_write(SA_W_ADDR(w_base * N + r, b), pack(&wt[r * N], 4 * b, N));
    for (size_t i = 0; i < rows; i++)
        for (size_t p = 0; p < kt; p++)
            for (unsigned b = 0; b < SA_A_WORDS; b++)
                sa_mmio_write(SA_A_ADDR(a_base + i * rstride + p, b),
                              pack(&a[(i * kt + p) * N], 4 * b, N));
    for (size_t i = 0; i < rows; i++)
        for (int j = 0; j < N; j++)
            sa_mmio_write(SA_C_ADDR(c_base + i, j),
                          static_cast<uint32_t>(acc_zero ? static_cast<int32_t>(rnd())
                                                         : acc[i * N + j]));
    sa_mmio_write(SA_REG_K, static_cast<uint32_t>(k));
    sa_mmio_write(SA_REG_A_BASE, a_base);
    sa_mmio_write(SA_REG_A_RSTRIDE, static_cast<uint32_t>(rstride));
    sa_mmio_write(SA_REG_W_BASE, w_base);
    sa_mmio_write(SA_REG_C_BASE, c_base);
    sa_mmio_write(SA_REG_ROWS, static_cast<uint32_t>(rows));
    sa_mmio_write(SA_REG_RQ_MULT, static_cast<uint32_t>(rqp.multiplier));
    sa_mmio_write(SA_REG_RQ_SHIFT, rqp.shift);
    sa_mmio_write(SA_REG_RQ_ZP, static_cast<uint32_t>(rqp.zero_point));
    sa_mmio_write(SA_REG_RQ_RELU, static_cast<uint32_t>(rqp.relu));
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | (acc_zero ? SA_CTRL_ACC_ZERO : 0u) |
                                   (rq ? SA_CTRL_RQ : 0u));
    wait_idle(SA_STATUS_BUSY, "multi-pass run");
    CHECK(sa_mmio_read(SA_REG_STATUS) == SA_STATUS_DONE, "multi-pass STATUS 0x%x",
          sa_mmio_read(SA_REG_STATUS));

    // Passes back to back: P (N + R) cycles plus the array latency, once
    // R is long enough to cover the weight load and the C read-after-write.
    uint32_t cyc = sa_mmio_read(SA_REG_CYCLES);
    uint32_t want_cyc = static_cast<uint32_t>(kt * (N + rows) + 2 * N + 1 + (rq ? 2 : 0));
    if (rows >= static_cast<size_t>(2 * N + 2))
        CHECK(cyc == want_cyc, "%zu rows x %zu passes: CYCLES %u, want %u", rows, kt, cyc,
              want_cyc);
    else
        CHECK(cyc >= want_cyc, "%zu rows x %zu passes: CYCLES %u < %u", rows, kt, cyc, want_cyc);

    std::vector<int32_t> got(rows * N);
    for (size_t i = 0; i < rows; i++)
        for (int j = 0; j < N; j++)
            got[i * N + j] = static_cast<int32_t>(sa_mmio_read(SA_C_ADDR(c_base + i, j)));
    char what[96];
    std::snprintf(what, sizeof what, "multi-pass %zu rows K=%zu half %d", rows, k, half);
    check_buf(what, got.data(), want.data(), got.size());
    if (rq) {
        std::vector<int8_t> q(rows * N), want_q(rows * N);
        for (size_t i = 0; i < rows * N; i++)
            want_q[i] = requant_i32_to_i8(want[i], &rqp);
        for (size_t i = 0; i < rows; i++)
            for (unsigned b = 0; b < SA_A_WORDS; b++) {
                uint32_t word = sa_mmio_read(SA_Q_ADDR(c_base + i, b));
                for (unsigned t = 0; t < 4 && 4 * b + t < N; t++)
                    q[i * N + 4 * b + t] = static_cast<int8_t>(word >> (8 * t));
            }
        check_buf("multi-pass Q", q.data(), want_q.data(), q.size());
    }
}

// The DONE register: sticky flags, set at the end of every run (refused
// ones included) and transfer, cleared by writing 1 or by the next start,
// writable while busy, and driving the interrupt through IRQ_EN.
void test_done() {
    uint32_t v = 0;

    default_layout();
    sa_mmio_write(SA_REG_DONE, SA_DONE_RUN | SA_DONE_DMA);
    CHECK(sa_accel_done() == 0, "DONE after clearing: 0x%x", sa_accel_done());

    // A run sets RUN, which stays set and drives the interrupt until the
    // CPU clears it; writing 0, or 1 to the other flag, leaves it alone.
    sa_mmio_write(SA_REG_ROWS, 3);
    sa_mmio_write(SA_REG_IRQ_EN, SA_IRQ_RUN);
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);
    CHECK(sa_mmio_read(SA_REG_DONE) == 0, "DONE while the run is going");
    CHECK(sa_accel_wait_done(SA_DONE_RUN) == SA_DONE_RUN, "wait_done returns RUN");
    for (int i = 0; i < 20; i++)
        tick();
    CHECK(sa_mmio_read(SA_REG_DONE) == SA_DONE_RUN, "DONE.RUN is sticky");
    CHECK(sa_mmio_read(SA_REG_STATUS) == SA_STATUS_DONE, "STATUS.DONE mirrors DONE.RUN");
    CHECK(top->irq_o, "irq from DONE.RUN");
    sa_mmio_write(SA_REG_DONE, 0);
    sa_mmio_write(SA_REG_DONE, SA_DONE_DMA);
    CHECK(sa_accel_done() == SA_DONE_RUN, "DONE.RUN kept by writing 0 or the DMA bit");
    sa_accel_clear_done(SA_DONE_RUN);
    CHECK(sa_mmio_read(SA_REG_DONE) == 0, "DONE.RUN cleared");
    CHECK(sa_mmio_read(SA_REG_STATUS) == 0, "STATUS.DONE cleared with it");
    CHECK(!top->irq_o, "clearing DONE.RUN acknowledges the irq");

    // Byte enables: only byte 0 holds the flags.
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);
    sa_accel_wait_done(SA_DONE_RUN);
    bus(SA_REG_DONE, true, 0xe, 0xffffffff, nullptr);
    CHECK(sa_accel_done() == SA_DONE_RUN, "DONE write without byte 0");

    // The next START clears it as before, and DONE can be written while a
    // run is going without a bus error or any effect on the run.
    sa_mmio_write(SA_REG_ROWS, static_cast<uint32_t>(depth));
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);
    CHECK(!top->irq_o, "START clears DONE.RUN and the irq");
    CHECK(!bus(SA_REG_DONE, true, 0xf, SA_DONE_RUN | SA_DONE_DMA, nullptr),
          "DONE write while busy");
    v = sa_mmio_read(SA_REG_STATUS);
    CHECK(v == SA_STATUS_BUSY, "run still going after the DONE write: 0x%x", v);
    wait_idle(SA_STATUS_BUSY, "run");
    CHECK(sa_mmio_read(SA_REG_DONE) == SA_DONE_RUN, "DONE.RUN after the long run");

    // A refused START (operands past the buffer) also ends with DONE set.
    sa_mmio_write(SA_REG_DONE, SA_DONE_RUN);
    sa_mmio_write(SA_REG_C_BASE, static_cast<uint32_t>(hw_depth - 1));
    sa_mmio_write(SA_REG_ROWS, 2);
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START);
    CHECK(sa_mmio_read(SA_REG_STATUS) == (SA_STATUS_DONE | SA_STATUS_ERR), "refused START");
    CHECK(sa_mmio_read(SA_REG_DONE) == SA_DONE_RUN, "DONE.RUN after a refused START");
    sa_mmio_write(SA_REG_DONE, SA_DONE_RUN);
    default_layout();

    // DMA: its own flag, cleared on its own, irq through IRQ_EN.DMA.
    mem_reset();
    uint8_t* src = mem_alloc<uint8_t>(64);
    for (int i = 0; i < 64; i++)
        src[i] = static_cast<uint8_t>(i);
    sa_mmio_write(SA_REG_IRQ_EN, SA_IRQ_DMA);
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);
    sa_accel_wait_done(SA_DONE_RUN);
    CHECK(!top->irq_o, "IRQ_EN.DMA ignores DONE.RUN");
    CHECK(sa_dma_to_accel(SA_A_ADDR(a_depth / 2, 0), SA_A_STRIDE * 4u, src, 16, 16, 4) == 0,
          "DMA for the DONE test");
    CHECK(sa_accel_done() == (SA_DONE_RUN | SA_DONE_DMA), "DONE after run and DMA: 0x%x",
          sa_accel_done());
    CHECK(top->irq_o, "irq from DONE.DMA");
    sa_accel_clear_done(SA_DONE_DMA);
    CHECK(sa_accel_done() == SA_DONE_RUN, "DONE.DMA cleared alone");
    CHECK(!(sa_mmio_read(SA_REG_STATUS) & SA_STATUS_DMA_DONE), "STATUS.DMA_DONE cleared");
    CHECK(!top->irq_o, "clearing DONE.DMA acknowledges the irq");
    // The registers were written behind the driver's cache: start from scratch.
    mem_reset();
    sa_accel_init();
    CHECK(sa_accel_done() == 0, "sa_accel_init clears DONE");
}

void test_multipass() {
    run_multipass(depth, 3 * N + 1, 0, true, false, 0);
    run_multipass(std::min<size_t>(depth, 2 * N + 2), 5 * N, 1, false, true, 1);
    run_multipass(1, 2 * N, 0, false, false, 0);   // C read-after-write stalls
    run_multipass(3, N - 1 ? N - 1 : 1, 1, true, true, 2);
    run_multipass(N + 1, 0, 0, false, false, 0);   // K = 0: acc only
    for (int t = 0; t < 20; t++)
        run_multipass(rnd_range(1, static_cast<uint32_t>(std::min<size_t>(depth, 40))),
                      rnd_range(0, 6 * N), static_cast<int>(rnd() & 1), rnd() & 1, rnd() & 1,
                      rnd_range(0, 2));

    // Range check: any operand past its buffer or across into the other
    // half refuses the run.
    struct Bad {
        uint32_t rows, k, a_base, rstride, w_base, c_base;
        const char* what;
    };
    uint32_t hd = static_cast<uint32_t>(hw_depth), ad = static_cast<uint32_t>(a_depth),
             wtl = static_cast<uint32_t>(w_tiles);
    const Bad bad[] = {
        {hd / 2 + 1, N, 0, 1, 0, 0, "C rows across the half"},
        {2, N, 0, 1, 0, hd - 1, "C rows past the end"},
        {1, N, ad / 2 - 1, 1, 0, 0, "ok"},
        {2, N, ad / 2 - 1, 1, 0, 0, "A units across the half"},
        {1, 2 * N, ad - 1, 1, 0, 0, "A units past the end"},
        {2, N, 0, ad / 2, 0, 0, "A row stride across the half"},
        {1, 2 * N, 0, 1, wtl / 2 - 1, 0, "W tiles across the half"},
        {1, 2 * N, 0, 1, wtl - 1, 0, "W tiles past the end"},
    };
    for (const Bad& b : bad) {
        sa_mmio_write(SA_REG_ROWS, b.rows);
        sa_mmio_write(SA_REG_K, b.k);
        sa_mmio_write(SA_REG_A_BASE, b.a_base);
        sa_mmio_write(SA_REG_A_RSTRIDE, b.rstride);
        sa_mmio_write(SA_REG_W_BASE, b.w_base);
        sa_mmio_write(SA_REG_C_BASE, b.c_base);
        sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);
        wait_idle(SA_STATUS_BUSY, "range check");
        uint32_t st = sa_mmio_read(SA_REG_STATUS);
        bool ok = b.what[0] == 'o';
        CHECK(st == (SA_STATUS_DONE | (ok ? 0u : SA_STATUS_ERR)), "%s: STATUS 0x%x", b.what, st);
    }
    default_layout();
}

// ---------------------------------------------------------------------------
// DMA engine
// ---------------------------------------------------------------------------

uint32_t dma_status() { return sa_mmio_read(SA_REG_STATUS) & 0x700u; }

void dma_program(uint32_t ext, uint32_t ext_stride, uint32_t loc, uint32_t loc_stride,
                 uint32_t bytes, uint32_t rows) {
    sa_mmio_write(SA_REG_DMA_EXT, ext);
    sa_mmio_write(SA_REG_DMA_EXT_STRIDE, ext_stride);
    sa_mmio_write(SA_REG_DMA_LOC, loc);
    sa_mmio_write(SA_REG_DMA_LOC_STRIDE, loc_stride);
    sa_mmio_write(SA_REG_DMA_BYTES, bytes);
    sa_mmio_write(SA_REG_DMA_ROWS, rows);
}

// Reference for a transfer into the accelerator: local word w of row r
// holds bytes 4w..4w+3 of the source row, the bytes past `bytes` being
// whatever follows in memory up to the end of the last aligned word read.
uint32_t dma_ref_word(const uint8_t* row, size_t w, size_t bytes, uint32_t row_addr) {
    uint32_t word = 0;
    size_t off = row_addr & 3u, last_word = (off + bytes - 1) / 4;
    for (size_t t = 0; t < 4; t++) {
        size_t byte = 4 * w + t;  // index from the row start
        if ((off + byte) / 4 <= last_word)
            word |= static_cast<uint32_t>(row[byte]) << (8 * t);
    }
    return word;
}

// Copy a strided block of INT8 rows into A units, at any byte alignment
// and length, then back out of the C buffer, and compare.
void run_dma_roundtrip(size_t rows, size_t bytes, size_t src_off, size_t src_stride,
                       uint32_t unit0, size_t unit_stride) {
    size_t words = (bytes + 3) / 4;
    uint8_t* src = mem_alloc<uint8_t>(rows * src_stride + bytes + 16) + src_off;
    for (size_t i = 0; i < rows * src_stride + bytes + 8; i++)
        src[i] = static_cast<uint8_t>(rnd());

    int rc = sa_dma_to_accel(SA_A_ADDR(unit0, 0), unit_stride * SA_A_STRIDE * 4, src, src_stride,
                             bytes, rows);
    CHECK(rc == 0, "DMA to A failed");
    for (size_t r = 0; r < rows; r++)
        for (size_t w = 0; w < words; w++) {
            uint32_t loc = SA_A_ADDR(unit0, 0) +
                           static_cast<uint32_t>((r * unit_stride * SA_A_STRIDE + w) * 4);
            uint32_t got = sa_mmio_read(loc);
            uint32_t want = dma_ref_word(src + r * src_stride, w, bytes,
                                         mem_addr(src + r * src_stride));
            if (got != want) {
                CHECK(got == want, "DMA in: %zu rows x %zu bytes at +%zu stride %zu: row %zu word "
                      "%zu = 0x%08x, want 0x%08x", rows, bytes, src_off, src_stride, r, w, got,
                      want);
                return;
            }
        }
    checks++;
}

void test_dma() {
    mem_reset();
    gnt_stall_pct = 0;

    // Idle engine: zero rows or bytes finish at once.
    CHECK(dma_status() == 0, "DMA status after reset 0x%x", dma_status());
    dma_program(kMemBase, 0, SA_A_OFF, 4, 0, 5);
    sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_START);
    CHECK(dma_status() == SA_STATUS_DMA_DONE, "zero-byte DMA 0x%x", dma_status());
    // dma_program bypasses the driver's register cache: start from scratch.
    sa_accel_init();

    // Into the accelerator at every alignment, lengths around word edges.
    for (int stall : {0, 30}) {
        gnt_stall_pct = stall;
        for (size_t off = 0; off < 4; off++)
            for (size_t bytes : {size_t{1}, size_t{3}, size_t{4}, size_t{5}, size_t{27},
                                 size_t{64}})
                run_dma_roundtrip(rnd_range(1, 9), bytes, off, bytes + rnd_range(0, 9),
                                  rnd_range(0, 3), (bytes + 3) / 4 / SA_A_STRIDE + 1 +
                                                       rnd_range(0, 2));
        run_dma_roundtrip(37, 27, 1, 27, 5, 7 / SA_A_STRIDE + 1);  // im2col rows, K = 27
        mem_reset();
    }
    gnt_stall_pct = 0;

    // Out of the accelerator: exactly `bytes` per row, stride 0 = the same
    // row again, then a C block written and read back through memory.
    {
        const size_t rows = 6, bytes = 7;
        uint8_t* dst = mem_alloc<uint8_t>(rows * 12 + 8);
        for (size_t i = 0; i < rows * 12 + 8; i++)
            dst[i] = 0xee;
        for (size_t r = 0; r < rows; r++)
            for (unsigned b = 0; b < 2; b++)
                sa_mmio_write(SA_A_ADDR(10, 0) + static_cast<uint32_t>(r * 8 + 4 * b),
                              0x01010101u * static_cast<uint32_t>(r * 2 + b + 1));
        int rc = sa_dma_from_accel(dst, 12, SA_A_ADDR(10, 0), 8, bytes, rows);
        CHECK(rc == 0, "DMA out failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t t = 0; t < 12; t++) {
                uint8_t want = t < bytes ? static_cast<uint8_t>(r * 2 + t / 4 + 1) : 0xee;
                if (dst[r * 12 + t] != want) {
                    CHECK(dst[r * 12 + t] == want, "DMA out row %zu byte %zu = 0x%02x, want 0x%02x",
                          r, t, dst[r * 12 + t], want);
                    r = rows;
                    break;
                }
            }

        const size_t brows = std::min<size_t>(5, hw_depth / 2);
        int32_t* bias = mem_alloc<int32_t>(N);
        int32_t* out = mem_alloc<int32_t>(brows * N);
        for (int j = 0; j < N; j++)
            bias[j] = static_cast<int32_t>(rnd());
        rc = sa_dma_to_accel(SA_C_ADDR(hw_depth / 2, 0), SA_C_STRIDE * 4, bias, 0, N * 4, brows);
        CHECK(rc == 0, "bias broadcast failed");
        rc = sa_dma_from_accel(out, N * 4, SA_C_ADDR(hw_depth / 2, 0), SA_C_STRIDE * 4, N * 4,
                               brows);
        CHECK(rc == 0, "C out failed");
        for (size_t r = 0; r < brows; r++)
            check_buf("bias broadcast", out + r * N, bias, N);
    }

    // The CPU keeps using the buffers during a transfer: its accesses win
    // and the transfer still completes correctly.
    {
        const size_t rows = 64;
        uint32_t* src = mem_alloc<uint32_t>(rows);
        for (size_t i = 0; i < rows; i++)
            src[i] = rnd();
        dma_program(mem_addr(src), 4, SA_A_ADDR(0, 0), SA_A_STRIDE * 4, 4, rows);
        sa_mmio_write(SA_REG_IRQ_EN, SA_IRQ_DMA);
        sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_START);
        CHECK(dma_status() & SA_STATUS_DMA_BUSY, "DMA not busy");
        expect_errors = true;
        CHECK(bus(SA_REG_DMA_ROWS, true, 0xf, 1, nullptr), "DMA register write while busy");
        CHECK(bus(SA_REG_DMA_CTRL, true, 0xf, SA_DMA_START, nullptr), "DMA START while busy");
        expect_errors = false;
        for (int t = 0; t < static_cast<int>(std::min<size_t>(10, hw_depth)); t++) {
            sa_mmio_write(SA_C_ADDR(t, 0), static_cast<uint32_t>(t));
            CHECK(sa_mmio_read(SA_C_ADDR(t, 0)) == static_cast<uint32_t>(t), "CPU during DMA");
        }
        wait_idle(SA_STATUS_DMA_BUSY, "DMA");
        CHECK(dma_status() == SA_STATUS_DMA_DONE, "DMA status 0x%x", dma_status());
        CHECK(top->irq_o, "no DMA irq");
        sa_mmio_write(SA_REG_IRQ_EN, 0);
        for (size_t i = 0; i < rows; i++)
            if (sa_mmio_read(SA_A_ADDR(i, 0)) != src[i]) {
                CHECK(false, "A unit %zu after DMA with CPU traffic", i);
                break;
            }
    }

    // Errors: misaligned local address or stride, misaligned memory side
    // going out, memory outside the model, unmapped local addresses and a
    // half owned by a running run.
    {
        struct Bad {
            uint32_t ext, ext_stride, loc, loc_stride, bytes, rows, dir;
            const char* what;
        };
        const Bad bad[] = {
            {kMemBase, 4, SA_A_OFF + 2, 4, 4, 2, 0, "unaligned DMA_LOC"},
            {kMemBase, 4, SA_A_OFF, 6, 4, 2, 0, "unaligned DMA_LOC_STRIDE"},
            {kMemBase + 1, 4, SA_A_OFF, 4, 4, 2, SA_DMA_TO_MEM, "unaligned DMA_EXT going out"},
            {kMemBase, 2, SA_A_OFF, 4, 4, 2, SA_DMA_TO_MEM, "unaligned stride going out"},
            {0x10, 4, SA_A_OFF, 4, 4, 2, 0, "memory bus error in"},
            {0x10, 4, SA_A_OFF, 4, 4, 2, SA_DMA_TO_MEM, "memory bus error out"},
            {kMemBase, 4, 0x0000, 4, 4, 2, 0, "registers are not a DMA target"},
            {kMemBase, 4, 0x004C, 4, 4, 2, SA_DMA_TO_MEM, "unmapped local address"},
            {kMemBase, 4, SA_C_OFF, 0xC000, 4, 2, 0, "local rows wrap past the window"},
            {kMemBase, 4, 0xFFFC, 4, 8, 1, 0, "local row runs past the window"},
        };
        for (const Bad& b : bad) {
            dma_program(b.ext, b.ext_stride, b.loc, b.loc_stride, b.bytes, b.rows);
            sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_START | b.dir);
            wait_idle(SA_STATUS_DMA_BUSY, b.what);
            CHECK(dma_status() == (SA_STATUS_DMA_DONE | SA_STATUS_DMA_ERR), "%s: status 0x%x",
                  b.what, dma_status());
        }
        CHECK(sa_mmio_read(SA_REG_ID) == SA_ID_VALUE, "registers intact after DMA errors");
        CHECK(sa_dma_to_accel(SA_A_OFF, 4, mem_alloc<uint8_t>(4), 4, 4, 0x10000) == -1,
              "driver refuses 65536 rows");

        // A long run owns half 0; a transfer into it fails, one into half
        // 1 works while the run goes on.
        default_layout();
        sa_mmio_write(SA_REG_ROWS, static_cast<uint32_t>(depth));
        sa_mmio_write(SA_REG_K, static_cast<uint32_t>(std::min<size_t>(w_tiles / 2, 32) * N));
        sa_mmio_write(SA_REG_A_RSTRIDE, 0);
        uint32_t* src = mem_alloc<uint32_t>(8);
        for (int i = 0; i < 8; i++)
            src[i] = 0xa5a5a500u + static_cast<uint32_t>(i);
        sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);
        dma_program(mem_addr(src), 4, SA_C_ADDR(0, 0), SA_C_STRIDE * 4, 4, 8);
        sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_START);
        wait_idle(SA_STATUS_DMA_BUSY, "DMA into a locked half");
        CHECK(dma_status() == (SA_STATUS_DMA_DONE | SA_STATUS_DMA_ERR),
              "DMA into the running half: status 0x%x", dma_status());
        CHECK(sa_mmio_read(SA_REG_STATUS) & SA_STATUS_BUSY, "run too short for the test");
        const uint32_t crows = static_cast<uint32_t>(std::min<size_t>(8, hw_depth / 2));
        dma_program(mem_addr(src), 4, SA_C_ADDR(hw_depth / 2, 0), SA_C_STRIDE * 4, 4, crows);
        sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_START);
        wait_idle(SA_STATUS_DMA_BUSY, "DMA beside a run");
        CHECK(dma_status() == SA_STATUS_DMA_DONE, "DMA beside a run: status 0x%x", dma_status());
        wait_idle(SA_STATUS_BUSY, "run");
        for (int i = 0; i < static_cast<int>(crows); i++)
            CHECK(sa_mmio_read(SA_C_ADDR(hw_depth / 2 + i, 0)) == src[i], "C row %d by DMA", i);
        default_layout();
    }
    mem_reset();
    sa_accel_init();
}

// ---------------------------------------------------------------------------
// GEMM and convolution through the driver
// ---------------------------------------------------------------------------

void test_tiled(size_t m, size_t n, size_t k, size_t pad) {
    size_t lda = k + pad, ldb = n + pad, ldc = n + pad;
    std::vector<int8_t> a(m * lda), b(k * ldb);
    std::vector<int32_t> c(m * ldc, 0x5a5a5a5a), want(m * ldc, 0x5a5a5a5a);

    fill(a.data(), a.size());
    fill(b.data(), b.size());
    gemm_i8_i32(m, n, k, a.data(), lda, b.data(), ldb, want.data(), ldc);
    gemm_i8_i32_tiled(m, n, k, a.data(), lda, b.data(), ldb, c.data(), ldc, gemm_tile_accel);
    check_buf("tiled gemm", c.data(), want.data(), c.size());
}

void test_conv(const conv2d_params& p, gemm_tile_fn tile) {
    size_t in_n = p.in_h * p.in_w * p.in_c, w_n = p.k_h * p.k_w * p.in_c * p.out_c;
    size_t rows = im2col_rows(&p), k = im2col_cols(&p);
    std::vector<int8_t> in(in_n), w(w_n), col(rows * k);
    std::vector<int32_t> bias(p.out_c), out(rows * p.out_c), want(rows * p.out_c);

    fill(in.data(), in_n);
    fill(w.data(), w_n);
    for (auto& x : bias)
        x = static_cast<int32_t>(rnd()) >> 12;
    conv2d_direct_i8_i32(&p, in.data(), w.data(), bias.data(), want.data());
    conv2d_im2col_i8_i32(&p, in.data(), w.data(), bias.data(), col.data(), out.data(), tile);
    check_buf("conv", out.data(), want.data(), out.size());
}

typedef void (*gemm_fn)(size_t, size_t, size_t, const int8_t*, size_t, const int8_t*, size_t,
                        const int32_t*, int32_t*, size_t, const requant_params*, int8_t*, size_t);

void test_gemm_accel(size_t m, size_t n, size_t k, bool use_bias, bool use_rq, bool want_c,
                     gemm_fn fn = gemm_i8_accel, const char* name = "gemm_i8_accel") {
    size_t lda = k + rnd_range(0, 3), ldb = n + rnd_range(0, 3);
    size_t ldc = n + rnd_range(0, 2), ldq = n + rnd_range(0, 5);
    mem_reset();
    int8_t* a = mem_alloc<int8_t>(m * lda + 1);
    int8_t* b = mem_alloc<int8_t>(k * ldb + 1);
    int32_t* bias = mem_alloc<int32_t>(n);
    int32_t* c = mem_alloc<int32_t>(m * ldc);
    int8_t* q = mem_alloc<int8_t>(m * ldq + 4) + (rnd() % 4 == 0 ? 1 : 0);
    std::vector<int32_t> want(m * ldc, 0x77);
    std::vector<int8_t> want_q(m * ldq, 0x33);
    requant_params rq;

    fill(a, m * lda + 1);
    fill(b, k * ldb + 1);
    std::fill(c, c + m * ldc, 0x77);
    std::fill(q, q + m * ldq, 0x33);
    for (size_t j = 0; j < n; j++)
        bias[j] = static_cast<int32_t>(rnd()) >> rnd_range(8, 31);
    rq.multiplier = static_cast<int32_t>(rnd() >> 1);
    rq.shift = rnd_range(20, 40);
    rq.zero_point = static_cast<int32_t>(rnd_range(0, 40)) - 20;
    rq.relu = static_cast<int>(rnd() & 1);

    // Odd offsets into the buffers: rows are not word aligned.
    const int8_t* ap = a + (rnd() & 1);
    const int8_t* bp = b + (rnd() & 1);

    gemm_i8_i32(m, n, k, ap, lda, bp, ldb, want.data(), ldc);
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++) {
            if (use_bias)
                want[i * ldc + j] = static_cast<int32_t>(static_cast<uint32_t>(want[i * ldc + j]) +
                                                         static_cast<uint32_t>(bias[j]));
            want_q[i * ldq + j] = requant_i32_to_i8(want[i * ldc + j], &rq);
        }
    if (!want_c)
        std::fill(want.begin(), want.end(), 0x77);
    if (!use_rq)
        std::fill(want_q.begin(), want_q.end(), 0x33);

    fn(m, n, k, ap, lda, bp, ldb, use_bias ? bias : nullptr, want_c ? c : nullptr, ldc,
       use_rq ? &rq : nullptr, q, ldq);
    char what[96];
    std::snprintf(what, sizeof what, "%s %zux%zux%zu C", name, m, n, k);
    check_buf(what, c, want.data(), m * ldc);
    std::snprintf(what, sizeof what, "%s %zux%zux%zu Q", name, m, n, k);
    check_buf(what, q, want_q.data(), m * ldq);
}

void test_gemm_dma() {
    const size_t big = std::min(a_depth / 2, w_tiles / 2 * N);  // largest K that fits
    for (int stall : {0, 20}) {
        gnt_stall_pct = stall;
        for (int t = 0; t < 40; t++) {
            size_t m = rnd_range(1, static_cast<uint32_t>(t < 30 ? 2 * N + 5 : 2 * depth + 30));
            size_t n = rnd_range(1, 3 * N + 2), k = rnd_range(0, 40);
            test_gemm_accel(m, n, k, rnd() & 1, rnd() & 1, (rnd() % 4) != 0, gemm_i8_accel_dma,
                            "gemm_i8_accel_dma");
        }
    }
    gnt_stall_pct = 0;
    test_gemm_accel(64, 64, 64, false, false, true, gemm_i8_accel_dma, "gemm_i8_accel_dma");
    test_gemm_accel(64, 64, 64, true, true, true, gemm_i8_accel_dma, "gemm_i8_accel_dma");
    test_gemm_accel(3 * depth + 1, N + 3, big, true, true, true, gemm_i8_accel_dma,
                    "gemm_i8_accel_dma");
    // K too large for half the weight tiles: falls back to gemm_i8_accel.
    test_gemm_accel(5, N + 1, w_tiles / 2 * N + 1, true, true, true, gemm_i8_accel_dma,
                    "gemm_i8_accel_dma fallback");
    mem_reset();
}

// An interrupt handler that acknowledges DONE while the driver waits: the
// driver's waits must not need to see the flag. IRQ_EN drives the line
// from both flags; the handler clears them whenever the line is high.
void run_conv_dma(const conv2d_params& p, bool use_bias, bool use_rq, bool want_out,
                  bool give_col);

void test_isr_ack() {
    sa_mmio_write(SA_REG_IRQ_EN, SA_IRQ_RUN | SA_IRQ_DMA);
    isr_ack = true;
    isr_acks = 0;
    test_gemm_accel(2 * depth + 3, 2 * N + 1, 3 * N + 2, true, true, true);
    test_gemm_accel(2 * depth + 3, 2 * N + 1, 3 * N + 2, true, true, true, gemm_i8_accel_dma,
                    "gemm_i8_accel_dma, handler acknowledges DONE");
    run_conv_dma({9, 7, 3, N + 2, 3, 3, 1, 1, 1, 1}, true, true, true, false);
    isr_ack = false;
    CHECK(isr_acks > 0, "the interrupt handler never ran");
    sa_mmio_write(SA_REG_IRQ_EN, 0);
    mem_reset();
}

void test_gemm() {
    // Edges of the tile and of the buffer depth.
    const size_t sizes[] = {1, 2, 3, static_cast<size_t>(N) - 1, static_cast<size_t>(N),
                            static_cast<size_t>(N) + 1, 2 * static_cast<size_t>(N) + 3};
    for (size_t m : sizes)
        for (size_t n : sizes)
            for (size_t k : sizes)
                if (m && n && k)
                    test_tiled(m, n, k, (m + n + k) % 3);
    test_tiled(depth, 2 * N, 3 * N, 0);
    test_tiled(depth + 1, N + 1, N - 1, 1);
    test_tiled(2 * depth + 7, N, 2 * N, 0);
    test_tiled(64, 64, 64, 0);

    for (int t = 0; t < 30; t++) {
        size_t m = rnd_range(1, static_cast<uint32_t>(depth + 40));
        test_tiled(m, rnd_range(1, 3 * N + 2), rnd_range(1, 40), rnd_range(0, 2));
    }

    for (int t = 0; t < 60; t++) {
        size_t m = rnd_range(1, static_cast<uint32_t>(t < 50 ? 2 * N + 5 : depth + 30));
        size_t n = rnd_range(1, 3 * N + 2), k = rnd_range(0, 40);
        test_gemm_accel(m, n, k, rnd() & 1, rnd() & 1, (rnd() % 4) != 0);
    }
    test_gemm_accel(64, 64, 64, false, false, true);
    test_gemm_accel(64, 64, 64, true, true, true);
    test_gemm_accel(2 * depth + 3, N + 3, 2 * N + 1, true, true, false);
}

void test_convs() {
    // in_h, in_w, in_c, out_c, k_h, k_w, stride_h, stride_w, pad_h, pad_w
    const conv2d_params cases[] = {
        {8, 8, 3, 8, 3, 3, 1, 1, 1, 1},
        {7, 9, 5, 6, 3, 3, 1, 1, 1, 1},
        {9, 7, 4, 10, 3, 2, 2, 1, 0, 1},
        {16, 16, 8, 16, 3, 3, 1, 1, 1, 1},
        {6, 6, 16, 32, 1, 1, 1, 1, 0, 0},
        {10, 10, 2, 3, 5, 5, 2, 2, 2, 2},
    };
    for (const auto& p : cases)
        test_conv(p, gemm_tile_accel);
}

// ---------------------------------------------------------------------------
// im2col in the DMA engine
// ---------------------------------------------------------------------------

conv2d_params random_layer(uint32_t max_hw, uint32_t max_c) {
    conv2d_params p;
    do {
        p.in_h = rnd_range(1, max_hw);
        p.in_w = rnd_range(1, max_hw);
        p.in_c = rnd_range(1, max_c);
        p.out_c = rnd_range(1, 3 * N + 2);
        p.k_h = rnd_range(1, 5);
        p.k_w = rnd_range(1, 5);
        p.stride_h = rnd_range(1, 3);
        p.stride_w = rnd_range(1, 3);
        p.pad_h = rnd_range(0, 3);
        p.pad_w = rnd_range(0, 3);
    } while (im2col_rows(&p) == 0);
    return p;
}

// Gather rows [first, first + rows) of the patch matrix into A and compare
// them, byte for byte, with im2col_hwc_i8; the bytes of the last word past
// the row must be zero.
void run_im2col(const conv2d_params& p, size_t first, size_t rows, size_t in_off,
                uint32_t unit0, size_t unit_stride) {
    size_t in_n = p.in_h * p.in_w * p.in_c, k = im2col_cols(&p), words = (k + 3) / 4;
    int8_t* in = mem_alloc<int8_t>(in_n + 8) + in_off;
    std::vector<int8_t> col(im2col_rows(&p) * k);
    fill(in, in_n);
    im2col_hwc_i8(&p, in, col.data());

    uint32_t loc = SA_A_ADDR(unit0, 0), loc_stride = static_cast<uint32_t>(unit_stride * SA_A_STRIDE * 4);
    int rc = sa_dma_im2col(loc, loc_stride, &p, in, first, rows);
    CHECK(rc == 0, "im2col transfer failed: %zux%zux%zu k %zux%zu s %zu,%zu p %zu,%zu", p.in_h,
          p.in_w, p.in_c, p.k_h, p.k_w, p.stride_h, p.stride_w, p.pad_h, p.pad_w);
    for (size_t r = 0; r < rows; r++)
        for (size_t w = 0; w < words; w++) {
            uint32_t got = sa_mmio_read(loc + static_cast<uint32_t>(r * loc_stride + 4 * w));
            uint32_t want = pack(&col[(first + r) * k], 4 * w, k);
            if (got != want) {
                CHECK(got == want, "im2col %zux%zux%zu k %zux%zu s %zu,%zu p %zu,%zu in+%zu: "
                      "row %zu (pixel %zu) word %zu = 0x%08x, want 0x%08x", p.in_h, p.in_w,
                      p.in_c, p.k_h, p.k_w, p.stride_h, p.stride_w, p.pad_h, p.pad_w, in_off, r,
                      first + r, w, got, want);
                return;
            }
        }
    checks++;
}

void test_im2col() {
    mem_reset();
    for (int stall : {0, 30}) {
        gnt_stall_pct = stall;
        for (int t = 0; t < 120; t++) {
            conv2d_params p = random_layer(t < 100 ? 9 : 20, t % 3 == 0 ? 3 : 9);
            size_t total = im2col_rows(&p), k = im2col_cols(&p);
            size_t units = (k + N - 1) / N, stride = units + rnd_range(0, 2);
            size_t max_rows = (a_depth / 2) / stride;
            if (max_rows == 0)
                continue;
            size_t first = rnd() % 3 == 0 ? 0 : rnd() % total;
            size_t rows = std::min<size_t>(rnd_range(1, static_cast<uint32_t>(total - first)), max_rows);
            uint32_t unit0 = static_cast<uint32_t>((rnd() & 1) * (a_depth / 2) + rnd_range(0, 3));
            if (unit0 + rows * stride > (unit0 / (a_depth / 2) + 1) * (a_depth / 2))
                unit0 -= unit0 % (a_depth / 2);
            run_im2col(p, first, rows, rnd() % 4, unit0, stride);
            mem_reset();
        }
    }
    gnt_stall_pct = 0;

    // The benchmark layers, whole and from a pixel in the middle of a row.
    const conv2d_params layers[] = {
        {16, 16, 3, 8, 3, 3, 1, 1, 1, 1},  {16, 16, 8, 16, 3, 3, 1, 1, 1, 1},
        {32, 32, 3, 16, 3, 3, 1, 1, 1, 1}, {8, 8, 16, 32, 3, 3, 1, 1, 1, 1},
        {16, 16, 16, 32, 3, 3, 2, 2, 1, 1},
    };
    for (const auto& p : layers) {
        size_t units = (im2col_cols(&p) + N - 1) / N;
        size_t rows = std::min(im2col_rows(&p), (a_depth / 2) / units);
        run_im2col(p, 0, rows, 1, 0, units);
        run_im2col(p, im2col_rows(&p) - rows / 2 - 3, rows / 2, 2,
                   static_cast<uint32_t>(a_depth / 2), units);
        mem_reset();
    }

    // Window entirely in the padding, 1x1 kernels, kernels wider than the input.
    run_im2col({2, 2, 3, 1, 5, 5, 1, 1, 4, 4}, 0, 9, 3, 0, 75 / N + 1);
    run_im2col({5, 3, 7, 1, 1, 1, 1, 1, 0, 0}, 2, 13, 1, 0, 2);
    run_im2col({3, 4, 1, 1, 3, 6, 1, 1, 1, 2}, 0, 9, 0, 0, 18 / N + 1);
    mem_reset();

    // Errors, and transfers that finish at once.
    {
        conv2d_params p = {4, 4, 3, 1, 3, 3, 1, 1, 1, 1};
        int8_t* in = mem_alloc<int8_t>(64);
        auto start = [&](uint32_t ext, uint32_t loc, uint32_t loc_stride, uint32_t rows,
                         uint32_t chan, uint32_t kernel, uint32_t out_w, uint32_t first,
                         uint32_t flags) {
            sa_mmio_write(SA_REG_DMA_EXT, ext);
            sa_mmio_write(SA_REG_DMA_LOC, loc);
            sa_mmio_write(SA_REG_DMA_LOC_STRIDE, loc_stride);
            sa_mmio_write(SA_REG_DMA_ROWS, rows);
            sa_mmio_write(SA_REG_IM_SIZE, 4u << 16 | 4u);
            sa_mmio_write(SA_REG_IM_CHAN, chan);
            sa_mmio_write(SA_REG_IM_KERNEL, kernel);
            sa_mmio_write(SA_REG_IM_PAD, 0x0101);
            sa_mmio_write(SA_REG_IM_OUT_W, out_w);
            sa_mmio_write(SA_REG_IM_START, first);
            sa_mmio_write(SA_REG_DMA_CTRL, SA_DMA_START | SA_DMA_IM2COL | flags);
            wait_idle(SA_STATUS_DMA_BUSY, "im2col");
            return dma_status();
        };
        const uint32_t k3 = 0x01010303u, ext = mem_addr(in);
        const uint32_t done = SA_STATUS_DMA_DONE, err = SA_STATUS_DMA_DONE | SA_STATUS_DMA_ERR;
        CHECK(start(ext, SA_A_OFF, 16, 0, 3, k3, 4, 0, 0) == done, "im2col, 0 rows");
        CHECK(start(ext, SA_A_OFF, 16, 4, 0, k3, 4, 0, 0) == done, "im2col, 0 channels");
        CHECK(start(ext, SA_A_OFF, 16, 4, 3, k3, 4, 0, 0) == done, "im2col, good");
        CHECK(start(ext, SA_A_OFF, 16, 4, 3, k3, 4, 0, SA_DMA_TO_MEM) == err, "im2col to memory");
        CHECK(start(ext, SA_A_OFF + 2, 16, 4, 3, k3, 4, 0, 0) == err, "im2col, unaligned DMA_LOC");
        CHECK(start(ext, SA_A_OFF, 18, 4, 3, k3, 4, 0, 0) == err, "im2col, unaligned stride");
        CHECK(start(ext, SA_A_OFF, 16, 4, 3, k3, 0, 0, 0) == err, "im2col, OUT_W = 0");
        CHECK(start(ext, SA_A_OFF, 16, 4, 3, k3, 4, 4, 0) == err, "im2col, start ox >= OUT_W");
        CHECK(start(ext, SA_A_OFF, 16, 4, 3, 0x0101ffffu, 4, 0, 0) == err, "im2col, row > 64 kB");
        CHECK(start(ext, 0xFFE0, 16, 4, 3, k3, 4, 0, 0) == err, "im2col, rows past the window");
        CHECK(start(0x10, SA_A_OFF, 16, 4, 3, k3, 4, 0, 0) == err, "im2col, memory bus error");
        CHECK(start(ext, 0x0040, 16, 4, 3, k3, 4, 0, 0) == err, "im2col into the registers");
        CHECK(sa_mmio_read(SA_REG_ID) == SA_ID_VALUE, "registers intact after im2col errors");
        // The driver's register cache no longer matches: start from scratch.
        sa_accel_init();
        p.k_h = 256;
        CHECK(sa_dma_im2col(SA_A_OFF, 16, &p, in, 0, 1) == -1, "driver refuses k_h = 256");
    }
    mem_reset();
}

// conv2d_i8_accel_dma on one layer, against the direct convolution.
void run_conv_dma(const conv2d_params& p, bool use_bias, bool use_rq, bool want_out,
                  bool give_col = false) {
    size_t in_n = p.in_h * p.in_w * p.in_c, w_n = im2col_cols(&p) * p.out_c;
    size_t out_n = im2col_rows(&p) * p.out_c;
    mem_reset();
    int8_t* in = mem_alloc<int8_t>(in_n + 4) + rnd() % 4;
    int8_t* w = mem_alloc<int8_t>(w_n + 4) + rnd() % 2;
    int32_t* bias = mem_alloc<int32_t>(p.out_c);
    int32_t* out = mem_alloc<int32_t>(out_n);
    int8_t* q = mem_alloc<int8_t>(out_n + 4) + (rnd() % 4 == 0 ? 1 : 0);
    int8_t* col = give_col ? mem_alloc<int8_t>(im2col_rows(&p) * im2col_cols(&p)) : nullptr;
    std::vector<int32_t> want(out_n);
    std::vector<int8_t> want_q(out_n, 0x33);
    requant_params rq;

    fill(in, in_n);
    fill(w, w_n);
    for (size_t j = 0; j < p.out_c; j++)
        bias[j] = static_cast<int32_t>(rnd()) >> rnd_range(8, 31);
    std::fill(out, out + out_n, 0x77);
    std::fill(q, q + out_n, 0x33);
    rq.multiplier = static_cast<int32_t>(rnd() >> 1);
    rq.shift = rnd_range(20, 40);
    rq.zero_point = static_cast<int32_t>(rnd_range(0, 40)) - 20;
    rq.relu = static_cast<int>(rnd() & 1);

    conv2d_direct_i8_i32(&p, in, w, use_bias ? bias : nullptr, want.data());
    if (use_rq)
        for (size_t i = 0; i < out_n; i++)
            want_q[i] = requant_i32_to_i8(want[i], &rq);
    if (!want_out)
        std::fill(want.begin(), want.end(), 0x77);

    int rc = conv2d_i8_accel_dma(&p, in, w, use_bias ? bias : nullptr, col,
                                 want_out ? out : nullptr, use_rq ? &rq : nullptr, q);
    char what[128];
    std::snprintf(what, sizeof what, "conv2d_i8_accel_dma %zux%zux%zu c%zu k %zux%zu s %zu,%zu "
                  "p %zu,%zu", p.in_h, p.in_w, p.in_c, p.out_c, p.k_h, p.k_w, p.stride_h,
                  p.stride_w, p.pad_h, p.pad_w);
    CHECK(rc == 0, "%s returned %d", what, rc);
    check_buf(what, out, want.data(), out_n);
    check_buf(what, q, want_q.data(), out_n);
}

void test_conv_dma() {
    for (int stall : {0, 20}) {
        gnt_stall_pct = stall;
        for (int t = 0; t < 50; t++)
            run_conv_dma(random_layer(t < 40 ? 9 : 24, t % 3 == 0 ? 3 : 9), rnd() & 1, rnd() & 1,
                         (rnd() % 4) != 0);
    }
    gnt_stall_pct = 0;
    const conv2d_params layers[] = {
        {16, 16, 3, 8, 3, 3, 1, 1, 1, 1},  {16, 16, 8, 16, 3, 3, 1, 1, 1, 1},
        {32, 32, 3, 16, 3, 3, 1, 1, 1, 1}, {8, 8, 16, 32, 3, 3, 1, 1, 1, 1},
        {16, 16, 16, 32, 3, 3, 2, 2, 1, 1},
    };
    for (const auto& p : layers) {
        run_conv_dma(p, false, false, true);
        run_conv_dma(p, true, true, true);
    }
    // K beyond half the weight tiles: the CPU builds the patch matrix.
    conv2d_params big = {4, 5, w_tiles / 2 * N / 9 + 1, N + 1, 3, 3, 1, 1, 1, 1};
    run_conv_dma(big, true, true, true, true);
    mem_reset();
    std::vector<int8_t> dummy(big.in_h * big.in_w * big.in_c);
    CHECK(conv2d_i8_accel_dma(&big, dummy.data(), dummy.data(), nullptr, nullptr, nullptr,
                              nullptr, nullptr) == -1,
          "fallback without a col buffer");
    mem_reset();
}

// 64^3 GEMM through each driver path, cycles and array utilization, with
// every CPU access costing one bus cycle (the real CPU takes several).
void report_perf() {
    const size_t m = 64, n = 64, k = 64;
    mem_reset();
    int8_t* a = mem_alloc<int8_t>(m * k);
    int8_t* b = mem_alloc<int8_t>(k * n);
    int32_t* c = mem_alloc<int32_t>(m * n);
    std::vector<int32_t> want(m * n);
    fill(a, m * k);
    fill(b, k * n);
    gemm_i8_i32(m, n, k, a, k, b, n, want.data(), n);
    gnt_stall_pct = 0;
    for (int pass = 0; pass < 2; pass++) {
        sa_accel_busy_clear();
        uint64_t start = cycle, acc0 = bus_accesses;
        if (pass == 0)
            gemm_i8_accel(m, n, k, a, k, b, n, nullptr, c, n, nullptr, nullptr, 0);
        else
            gemm_i8_accel_dma(m, n, k, a, k, b, n, nullptr, c, n, nullptr, nullptr, 0);
        uint64_t cycles = cycle - start;
        uint32_t busy = sa_accel_busy_cycles();
        check_buf("perf GEMM", c, want.data(), m * n);
        std::printf("perf: 64x64x64 %s: %" PRIu64 " cycles, %" PRIu64 " CPU bus accesses, "
                    "array busy %.0f%%, %.0f%% of peak MACs\n",
                    pass ? "gemm_i8_accel_dma" : "gemm_i8_accel", cycles, bus_accesses - acc0,
                    100.0 * busy / static_cast<double>(cycles),
                    100.0 * static_cast<double>(m * n * k) / static_cast<double>(cycles) / (N * N));
    }
    mem_reset();
}

void close_trace() {
#ifdef TRACE
    if (trace) {
        trace->close();
        trace.reset();
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    unsigned seed = argc > 1 ? static_cast<unsigned>(std::strtoul(argv[1], nullptr, 0)) : 1;
    rng_state ^= static_cast<uint64_t>(seed) * 0x100000001b3ull;

    ctx = std::make_unique<VerilatedContext>();
    top = std::make_unique<Vsa_accel>(ctx.get());
#ifdef TRACE
    ctx->traceEverOn(true);
    trace = std::make_unique<VerilatedFstC>();
    top->trace(trace.get(), 99);
    trace->open("sim.fst");
#endif
    reset();

    int rc = sa_accel_init();
    if (rc != 0) {
        std::printf("FAIL sa_accel_init returned %d\nFAILED\n", rc);
        close_trace();
        return 1;
    }
    depth = sa_accel_depth();
    hw_depth = sa_mmio_read(SA_REG_INFO) >> 16;
    a_depth = sa_mmio_read(SA_REG_INFO2) & 0xffff;
    w_tiles = sa_mmio_read(SA_REG_INFO2) >> 16;
    std::printf("sa_accel N=%d DEPTH=%zu A_DEPTH=%zu W_TILES=%zu seed=%u\n", N, hw_depth, a_depth,
                w_tiles, seed);

    test_regs();
    test_busy();
    test_done();
    test_multipass();
    test_dma();
    test_gemm();
    test_gemm_dma();
    test_convs();
    test_im2col();
    test_conv_dma();
    test_isr_ack();
    report_perf();

    std::printf("%u checks, %u failures, %" PRIu64 " cycles, %" PRIu64 " bus accesses, %" PRIu64
                " DMA words\n", checks, failures, cycle, bus_accesses, dma_words);
    std::printf(failures ? "FAILED\n" : "PASSED\n");
    top->final();
    close_trace();
    return failures ? 1 : 0;
}
