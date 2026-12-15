// Verilator testbench for sa_accel, the memory-mapped accelerator.
//
// The C driver (sw/driver) is linked in unchanged, built with
// SA_ACCEL_MMIO_HOOKS: its register and buffer accesses arrive here as
// sa_mmio_read / sa_mmio_write and are run as bus transactions on the
// model, with the same timing as the Ibex Simple System bus (request in
// one cycle, response in the next, back to back).
//
// Checks, against the C reference library in sw/lib:
//   * register map: ID, INFO, read-back, ROWS clamping, byte enables,
//     error responses for unmapped addresses and for access while busy
//   * gemm_i8_i32_tiled and conv2d_im2col_i8_i32 with gemm_tile_accel
//     against gemm_i8_i32 and conv2d_direct_i8_i32
//   * gemm_i8_accel (C kept on chip, bias, hardware requantization)
//     against gemm_i8_i32 + bias + requant_i32_to_i8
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
uint64_t cycle, bus_accesses;
unsigned checks, failures;
bool expect_errors;  // a test is provoking error responses on purpose
size_t depth;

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

void tick() {
    top->eval();
#ifdef TRACE
    trace->dump(cycle * 10 + 4);
#endif
    top->clk_i = 1;
    top->eval();
#ifdef TRACE
    trace->dump(cycle * 10 + 5);
#endif
    top->clk_i = 0;
    top->eval();
    cycle++;
}

void reset() {
    top->req_i = 0;
    top->clk_i = 0;
    top->rst_ni = 0;
    top->eval();
    tick();
    tick();
    top->rst_ni = 1;
    top->eval();
}

// One bus transaction: request in this cycle, response after the edge.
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
    return err;
}

}  // namespace

extern "C" uint32_t sa_mmio_read(uint32_t off) {
    uint32_t v = 0;
    bus(off, false, 0xf, 0, &v);
    return v;
}

extern "C" void sa_mmio_write(uint32_t off, uint32_t value) {
    bus(off, true, 0xf, value, nullptr);
}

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
    CHECK((v >> 16) == depth, "INFO.DEPTH = %u", v >> 16);
    CHECK(sa_mmio_read(SA_REG_STATUS) == 0, "STATUS after reset");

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
    CHECK(sa_mmio_read(SA_REG_ROWS) == depth, "ROWS clamps to DEPTH");

    // Mode bits read back, START does not.
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_RQ | SA_CTRL_ACC_ZERO);
    CHECK(sa_mmio_read(SA_REG_CTRL) == (SA_CTRL_RQ | SA_CTRL_ACC_ZERO), "CTRL");
    sa_mmio_write(SA_REG_CTRL, 0);

    // Weight registers and buffers read back, with byte enables.
    for (int p = 0; p < N; p++)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            sa_mmio_write(SA_W_ADDR(p, b), 0x01020304u * static_cast<uint32_t>(p + 1) + b);
    for (int p = 0; p < N; p++)
        for (unsigned b = 0; b < SA_A_WORDS; b++)
            CHECK(sa_mmio_read(SA_W_ADDR(p, b)) == 0x01020304u * static_cast<uint32_t>(p + 1) + b,
                  "W[%d] word %u", p, b);

    size_t last = depth - 1;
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
    CHECK(bus(0x0028, false, 0xf, 0, nullptr), "read past the last register");
    CHECK(bus(0x0028, true, 0xf, 0, nullptr), "write past the last register");
    CHECK(bus(0x0800, false, 0xf, 0, nullptr), "read in the gap after W");
    CHECK(bus(SA_W_ADDR(N, 0), false, 0xf, 0, nullptr), "W row N");
    CHECK(bus(0x2000, false, 0xf, 0, nullptr), "gap before A");
    if (depth * SA_A_STRIDE * 4 < 0x4000)
        CHECK(bus(SA_A_ADDR(depth, 0), false, 0xf, 0, nullptr), "A row DEPTH");
    if (depth * SA_C_STRIDE * 4 < 0x8000)
        CHECK(bus(SA_C_ADDR(depth, 0), true, 0xf, 0, nullptr), "C row DEPTH");
    expect_errors = false;
}

// While a run is going, writes and buffer reads fail, register reads work,
// and the run is not disturbed.
void test_busy() {
    int8_t w[N][N];
    std::vector<int8_t> a(depth * N);
    std::vector<int32_t> c(depth * N, 0), want(depth * N);
    uint32_t v = 0;

    fill(&w[0][0], N * N);
    fill(a.data(), a.size());
    gemm_i8_i32(depth, N, N, a.data(), N, &w[0][0], N, want.data(), N);

    for (int p = 0; p < N; p++)
        for (unsigned b = 0; b < SA_A_WORDS; b++) {
            uint32_t word = 0;
            for (unsigned t = 0; t < 4 && 4 * b + t < N; t++)
                word |= static_cast<uint32_t>(static_cast<uint8_t>(w[p][4 * b + t])) << (8 * t);
            sa_mmio_write(SA_W_ADDR(p, b), word);
        }
    for (size_t i = 0; i < depth; i++)
        for (unsigned b = 0; b < SA_A_WORDS; b++) {
            uint32_t word = 0;
            for (unsigned t = 0; t < 4 && 4 * b + t < N; t++)
                word |= static_cast<uint32_t>(static_cast<uint8_t>(a[i * N + 4 * b + t])) << (8 * t);
            sa_mmio_write(SA_A_ADDR(i, b), word);
        }
    sa_mmio_write(SA_REG_ROWS, static_cast<uint32_t>(depth));
    sa_mmio_write(SA_REG_CTRL, SA_CTRL_START | SA_CTRL_ACC_ZERO);

    v = sa_mmio_read(SA_REG_STATUS);
    CHECK(v == SA_STATUS_BUSY, "STATUS while running: 0x%x", v);
    expect_errors = true;
    CHECK(bus(SA_A_ADDR(0, 0), false, 0xf, 0, nullptr), "A read while busy");
    CHECK(bus(SA_C_ADDR(0, 0), false, 0xf, 0, nullptr), "C read while busy");
    CHECK(bus(SA_C_ADDR(0, 0), true, 0xf, 0, nullptr), "C write while busy");
    CHECK(bus(SA_W_ADDR(0, 0), true, 0xf, 0, nullptr), "W write while busy");
    CHECK(bus(SA_REG_ROWS, true, 0xf, 1, nullptr), "ROWS write while busy");
    CHECK(bus(SA_REG_CTRL, true, 0xf, SA_CTRL_START, nullptr), "START while busy");
    expect_errors = false;
    CHECK(sa_mmio_read(SA_REG_ROWS) == depth, "ROWS unchanged");

    uint64_t start = cycle;
    while (sa_mmio_read(SA_REG_STATUS) & SA_STATUS_BUSY)
        if (cycle - start > kTimeout) {
            std::printf("FAIL run never finished\n");
            std::exit(1);
        }
    CHECK(sa_mmio_read(SA_REG_STATUS) == SA_STATUS_DONE, "STATUS after the run");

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

void test_gemm_accel(size_t m, size_t n, size_t k, bool use_bias, bool use_rq, bool want_c) {
    size_t lda = k + rnd_range(0, 3), ldb = n + rnd_range(0, 3);
    size_t ldc = n + rnd_range(0, 2), ldq = n + rnd_range(0, 5);
    std::vector<int8_t> a(m * lda + 1), b(k * ldb + 1);
    std::vector<int32_t> bias(n), c(m * ldc, 0x77), want(m * ldc, 0x77);
    std::vector<int8_t> q(m * ldq, 0x33), want_q(m * ldq, 0x33);
    requant_params rq;

    fill(a.data(), a.size());
    fill(b.data(), b.size());
    for (auto& x : bias)
        x = static_cast<int32_t>(rnd()) >> rnd_range(8, 31);
    rq.multiplier = static_cast<int32_t>(rnd() >> 1);
    rq.shift = rnd_range(20, 40);
    rq.zero_point = static_cast<int32_t>(rnd_range(0, 40)) - 20;
    rq.relu = static_cast<int>(rnd() & 1);

    // Odd offsets into the buffers: rows are not word aligned.
    const int8_t* ap = a.data() + (rnd() & 1);
    const int8_t* bp = b.data() + (rnd() & 1);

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

    gemm_i8_accel(m, n, k, ap, lda, bp, ldb, use_bias ? bias.data() : nullptr,
                  want_c ? c.data() : nullptr, ldc, use_rq ? &rq : nullptr, q.data(), ldq);
    check_buf("gemm_i8_accel C", c.data(), want.data(), c.size());
    check_buf("gemm_i8_accel Q", q.data(), want_q.data(), q.size());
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
    std::printf("sa_accel N=%d DEPTH=%zu seed=%u\n", N, depth, seed);

    test_regs();
    test_busy();
    test_gemm();
    test_convs();

    std::printf("%u checks, %u failures, %" PRIu64 " cycles, %" PRIu64 " bus accesses\n", checks,
                failures, cycle, bus_accesses);
    std::printf(failures ? "FAILED\n" : "PASSED\n");
    top->final();
    close_trace();
    return failures ? 1 : 0;
}
