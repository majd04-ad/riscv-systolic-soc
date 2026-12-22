// Verilator testbench for sa_core and sa_requant.
//
// Results are checked bit for bit against the C reference library in
// sw/lib, linked in unchanged:
//
//   * gemm_tile_hw is a gemm_tile_fn that runs one tile pass on the RTL.
//     It is plugged into gemm_i8_i32_tiled and conv2d_im2col_i8_i32, which
//     do the tiling exactly as the accelerator driver will, and the results
//     are compared with gemm_i8_i32 and conv2d_direct_i8_i32.
//   * requant_hw streams INT32 values through sa_requant and is compared
//     with requant_i32_to_i8.
//
// Valid and ready are dropped at random (stall percentage per test) to
// exercise back-pressure. Directed tests check the latency, the one row
// per cycle throughput, the ordering of weight tiles and rows with the
// double-buffered weights, and back-to-back tiles with no pipeline drain.
//
//   ./Vtb_top [seed]
//
// Built with --trace-fst (make TRACE=1), it also writes sim.fst.

#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include <verilated.h>

#include "Vtb_top.h"

#if VM_TRACE
#include <verilated_fst_c.h>
#endif

extern "C" {
#include "conv.h"
#include "gemm.h"
#include "requant.h"
}

namespace {

constexpr int N = ACCEL_DIM;
constexpr int LATENCY = 2 * N - 1;
constexpr uint64_t kTimeout = 200000;  // cycles without progress

using RowI8 = std::array<int8_t, N>;
using RowI32 = std::array<int32_t, N>;

std::unique_ptr<VerilatedContext> ctx;
std::unique_ptr<Vtb_top> top;
uint64_t cycle;

#if VM_TRACE
std::unique_ptr<VerilatedFstC> trace;
#endif

unsigned checks, failures;

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

uint64_t rng_state = 0x9e3779b97f4a7c15ull;

uint32_t rnd() {
    // xorshift64*
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<uint32_t>((rng_state * 0x2545f4914f6cdd1dull) >> 32);
}

int8_t rnd_i8() { return static_cast<int8_t>(rnd()); }
int32_t rnd_i32() { return static_cast<int32_t>(rnd()); }
uint32_t rnd_range(uint32_t lo, uint32_t hi) { return lo + rnd() % (hi - lo + 1); }

int stall_pct;  // chance, in percent, that a valid or ready is held low
bool stall() { return stall_pct > 0 && static_cast<int>(rnd() % 100) < stall_pct; }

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

void check_i32(const char* what, const int32_t* got, const int32_t* want, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (got[i] != want[i]) {
            CHECK(got[i] == want[i], "%s[%zu]: got %" PRId32 ", want %" PRId32, what, i,
                  got[i], want[i]);
            return;
        }
    }
    checks++;
}

void check_i8(const char* what, const int8_t* got, const int8_t* want, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (got[i] != want[i]) {
            CHECK(got[i] == want[i], "%s[%zu]: got %d, want %d", what, i, got[i], want[i]);
            return;
        }
    }
    checks++;
}

// ---------------------------------------------------------------------------
// Clocking. Inputs are set while the clock is low, eval() settles the
// combinational ready signals, handshakes are sampled, then the clock rises.
// ---------------------------------------------------------------------------

// Waveform sample at time cycle * 10 + offset: 4 just before the rising
// edge (inputs as driven this cycle), 5 after it, 10 after the falling edge.
void dump(uint64_t offset) {
#if VM_TRACE
    trace->dump(cycle * 10 + offset);
#else
    (void)offset;
#endif
}

void tick() {
    top->eval();
    dump(4);
    top->clk_i = 1;
    top->eval();
    dump(5);
    top->clk_i = 0;
    top->eval();
    dump(10);
    cycle++;
}

void close_trace() {
#if VM_TRACE
    // Destroy the writer here: left to static destruction it would outlive
    // Verilated's own globals and crash on exit.
    if (trace) {
        trace->close();
        trace.reset();
    }
#endif
}

void idle_inputs() {
    top->w_valid_i = 0;
    top->a_valid_i = 0;
    top->c_ready_i = 1;
    top->rq_in_valid_i = 0;
    top->rq_out_ready_i = 1;
}

void reset() {
    idle_inputs();
    top->clk_i = 0;
    top->rst_ni = 0;
    top->eval();
    tick();
    tick();
    top->rst_ni = 1;
    top->eval();
}

[[noreturn]] void timeout(const char* where) {
    std::printf("FAIL timeout in %s at cycle %" PRIu64 "\n", where, cycle);
    std::printf("FAILED\n");
    close_trace();
    std::exit(1);
}

// ---------------------------------------------------------------------------
// sa_core drivers
// ---------------------------------------------------------------------------

void set_w_beat(const int8_t* row) {
    for (int j = 0; j < N; j++)
        top->w_data_i[j] = static_cast<uint8_t>(row[j]);
}

// Load a full N x N weight tile, one row per beat, with random gaps.
void load_weights(const int8_t w[N][N]) {
    for (int p = 0; p < N; p++) {
        uint64_t start = cycle;
        while (stall()) {
            idle_inputs();
            tick();
        }
        set_w_beat(w[p]);
        top->w_valid_i = 1;
        top->a_valid_i = 0;
        top->c_ready_i = 1;
        top->eval();
        while (!top->w_ready_o) {
            tick();
            top->eval();
            if (cycle - start > kTimeout)
                timeout("load_weights");
        }
        tick();
        top->w_valid_i = 0;
    }
    top->eval();
}

struct StreamResult {
    std::vector<RowI32> c;
    std::vector<uint64_t> in_cycle, out_cycle;
    bool a_ready_dropped = false;
};

// Stream rows of A (with their partial sums) through the array and collect
// the result rows. Valid and ready are dropped at random per stall_pct;
// once valid is raised the beat is held until it is accepted.
StreamResult stream_rows(const std::vector<RowI8>& a, const std::vector<RowI32>& acc) {
    StreamResult r;
    size_t in = 0;
    bool presenting = false;
    uint64_t last_progress = cycle;

    while (r.c.size() < a.size()) {
        if (!presenting && in < a.size() && !stall()) {
            for (int p = 0; p < N; p++) {
                top->a_data_i[p] = static_cast<uint8_t>(a[in][p]);
                top->a_acc_i[p] = static_cast<uint32_t>(acc[in][p]);
            }
            presenting = true;
        }
        top->w_valid_i = 0;
        top->a_valid_i = presenting;
        top->c_ready_i = !stall();
        top->eval();

        if (presenting && !top->a_ready_o)
            r.a_ready_dropped = true;
        if (top->c_valid_o && top->c_ready_i) {
            RowI32 row;
            for (int j = 0; j < N; j++)
                row[j] = static_cast<int32_t>(top->c_data_o[j]);
            r.c.push_back(row);
            r.out_cycle.push_back(cycle);
            last_progress = cycle;
        }
        if (presenting && top->a_ready_o) {
            r.in_cycle.push_back(cycle);
            presenting = false;
            in++;
            last_progress = cycle;
        }
        tick();
        if (cycle - last_progress > kTimeout)
            timeout("stream_rows");
    }
    idle_inputs();
    top->eval();
    CHECK(!top->busy_o, "core still busy after the last result");
    return r;
}

RowI32 tile_ref(const int8_t w[N][N], const RowI8& a, const RowI32& acc) {
    RowI32 out;
    for (int j = 0; j < N; j++) {
        uint32_t s = static_cast<uint32_t>(acc[j]);
        for (int p = 0; p < N; p++)
            s += static_cast<uint32_t>(static_cast<int32_t>(a[p]) * w[p][j]);
        out[j] = static_cast<int32_t>(s);
    }
    return out;
}

unsigned hw_passes;

// gemm_tile_fn that runs the pass on the RTL. Inputs past kv and partial
// sums past nv are filled with random values: the zero-padded weights must
// make the former irrelevant and pass the latter through unchanged.
extern "C" void gemm_tile_hw(const int8_t w[ACCEL_DIM][ACCEL_DIM], const int8_t* a, size_t lda,
                             int32_t* c, size_t ldc, size_t m, size_t kv, size_t nv) {
    std::vector<RowI8> a_rows(m);
    std::vector<RowI32> acc(m);

    for (size_t i = 0; i < m; i++) {
        for (int p = 0; p < N; p++)
            a_rows[i][p] = static_cast<size_t>(p) < kv ? a[i * lda + p] : rnd_i8();
        for (int j = 0; j < N; j++)
            acc[i][j] = static_cast<size_t>(j) < nv ? c[i * ldc + j] : rnd_i32();
    }

    load_weights(w);
    StreamResult r = stream_rows(a_rows, acc);
    hw_passes++;

    for (size_t i = 0; i < m; i++) {
        RowI32 want = tile_ref(w, a_rows[i], acc[i]);
        check_i32("tile pass", r.c[i].data(), want.data(), N);
        for (size_t j = 0; j < nv; j++)
            c[i * ldc + j] = r.c[i][j];
    }
}

// ---------------------------------------------------------------------------
// sa_requant driver
// ---------------------------------------------------------------------------

void requant_hw(const int32_t* src, int8_t* dst, size_t count, const requant_params& rq) {
    size_t beats = (count + N - 1) / N, in = 0, out = 0;
    bool presenting = false;
    uint64_t last_progress = cycle;

    top->rq_multiplier_i = static_cast<uint32_t>(rq.multiplier);
    top->rq_shift_i = static_cast<uint8_t>(rq.shift);
    top->rq_zero_point_i = static_cast<uint32_t>(rq.zero_point);
    top->rq_relu_i = rq.relu ? 1 : 0;

    while (out < beats) {
        if (!presenting && in < beats && !stall()) {
            for (int j = 0; j < N; j++) {
                size_t idx = in * N + static_cast<size_t>(j);
                top->rq_in_data_i[j] = static_cast<uint32_t>(idx < count ? src[idx] : rnd_i32());
            }
            presenting = true;
        }
        top->rq_in_valid_i = presenting;
        top->rq_out_ready_i = !stall();
        top->eval();

        if (top->rq_out_valid_o && top->rq_out_ready_i) {
            for (int j = 0; j < N; j++) {
                size_t idx = out * N + static_cast<size_t>(j);
                if (idx < count)
                    dst[idx] = static_cast<int8_t>(top->rq_out_data_o[j]);
            }
            out++;
            last_progress = cycle;
        }
        if (presenting && top->rq_in_ready_o) {
            presenting = false;
            in++;
            last_progress = cycle;
        }
        tick();
        if (cycle - last_progress > kTimeout)
            timeout("requant_hw");
    }
    idle_inputs();
    top->eval();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void rand_tile(int8_t w[N][N]) {
    for (int p = 0; p < N; p++)
        for (int j = 0; j < N; j++)
            w[p][j] = rnd_i8();
}

void rand_rows(size_t m, std::vector<RowI8>& a, std::vector<RowI32>& acc) {
    a.resize(m);
    acc.resize(m);
    for (size_t i = 0; i < m; i++) {
        for (int p = 0; p < N; p++)
            a[i][p] = rnd_i8();
        for (int j = 0; j < N; j++)
            acc[i][j] = rnd_i32();
    }
}

// Back-to-back rows with no stalls: one row per cycle, fixed latency.
void test_latency_throughput() {
    int8_t w[N][N];
    std::vector<RowI8> a;
    std::vector<RowI32> acc;

    stall_pct = 0;
    rand_tile(w);
    rand_rows(3 * N + 5, a, acc);
    load_weights(w);
    StreamResult r = stream_rows(a, acc);

    CHECK(!r.a_ready_dropped, "a_ready dropped with no back-pressure");
    for (size_t i = 0; i < a.size(); i++) {
        RowI32 want = tile_ref(w, a[i], acc[i]);
        check_i32("latency test", r.c[i].data(), want.data(), N);
        CHECK(r.out_cycle[i] - r.in_cycle[i] == LATENCY, "row %zu latency %" PRIu64 ", want %d", i,
              r.out_cycle[i] - r.in_cycle[i], LATENCY);
        if (i > 0)
            CHECK(r.in_cycle[i] == r.in_cycle[i - 1] + 1, "row %zu not accepted back to back", i);
    }
}

// Weight double buffering. A new tile loads into the bank no row in flight
// uses, so it is accepted at once while rows of the previous tile are still
// in the array (even with the output stalled). The tile after that reuses
// the first bank and must wait until the last row of the first tile has
// left. Rows are never accepted while a weight beat waits or a tile is
// partly loaded, and every row uses the tile that preceded it.
void test_weight_ordering() {
    int8_t w1[N][N], w2[N][N], w3[N][N];
    std::vector<RowI8> a;
    std::vector<RowI32> acc;
    std::vector<RowI32> got;
    size_t in = 0;
    const size_t n1 = static_cast<size_t>(LATENCY), n2 = 3;

    stall_pct = 0;
    rand_tile(w1);
    rand_tile(w2);
    rand_tile(w3);
    rand_rows(n1 + n2 + 2 * N + 3, a, acc);
    load_weights(w1);

    auto set_row = [&](size_t i) {
        for (int p = 0; p < N; p++) {
            top->a_data_i[p] = static_cast<uint8_t>(a[i][p]);
            top->a_acc_i[p] = static_cast<uint32_t>(acc[i][p]);
        }
    };
    auto collect = [&]() {
        if (top->c_valid_o && top->c_ready_i) {
            RowI32 row;
            for (int j = 0; j < N; j++)
                row[j] = static_cast<int32_t>(top->c_data_o[j]);
            got.push_back(row);
        }
    };

    // Fill the pipeline with rows of w1, the output stalled.
    top->c_ready_i = 0;
    for (int t = 0; t < 3 * N + 4; t++) {
        top->a_valid_i = in < n1 + 1;
        if (in < a.size())
            set_row(in);
        top->eval();
        if (top->a_valid_i && top->a_ready_o)
            in++;
        tick();
    }
    top->a_valid_i = 0;
    top->eval();
    CHECK(in == n1, "pipeline took %zu rows while stalled, want %zu", in, n1);
    CHECK(top->busy_o, "busy_o low with rows in flight");

    // w2 goes into the other bank straight away, the array still frozen.
    // A row offered alongside must wait.
    set_row(in);
    for (int p = 0; p < N; p++) {
        set_w_beat(w2[p]);
        top->w_valid_i = 1;
        top->a_valid_i = 1;
        top->eval();
        CHECK(top->w_ready_o, "w2 beat %d refused with only w1 rows in flight", p);
        CHECK(!top->a_ready_o, "row accepted while a weight beat is waiting");
        tick();
        if (p + 1 < N) {
            top->w_valid_i = 0;
            top->eval();
            CHECK(!top->a_ready_o, "row accepted during a partial weight load");
        }
    }
    top->w_valid_i = 0;
    top->a_valid_i = 0;
    top->eval();

    // w3 would overwrite the bank of the w1 rows still in the array.
    set_w_beat(w3[0]);
    top->w_valid_i = 1;
    for (int t = 0; t < 4; t++) {
        top->eval();
        CHECK(!top->w_ready_o, "w3 accepted while rows of w1 are in flight");
        tick();
    }
    top->w_valid_i = 0;

    // Release the output; n2 rows go in with w2, then w3 is offered again
    // and must be taken exactly when the last w1 row has come out.
    top->c_ready_i = 1;
    size_t end2 = n1 + n2;
    bool w_taken = false;
    for (int t = 0; t < 4 * N + 8 && !w_taken; t++) {
        bool offer_w = in == end2;
        top->a_valid_i = in < end2;
        if (in < end2)
            set_row(in);
        top->w_valid_i = offer_w;
        top->eval();
        if (offer_w && top->w_ready_o) {
            CHECK(got.size() == n1, "w3 accepted with %zu of %zu w1 results out", got.size(), n1);
            w_taken = true;
        }
        collect();
        if (top->a_valid_i && top->a_ready_o)
            in++;
        tick();
    }
    top->w_valid_i = 0;
    top->a_valid_i = 0;
    CHECK(w_taken, "w3 beat never accepted");
    for (int p = 1; p < N; p++) {
        set_w_beat(w3[p]);
        top->w_valid_i = 1;
        top->eval();
        CHECK(top->w_ready_o, "w3 beat %d refused", p);
        collect();
        tick();
    }
    top->w_valid_i = 0;

    // The remaining rows run with w3.
    uint64_t start = cycle;
    while (got.size() < a.size()) {
        top->a_valid_i = in < a.size();
        if (in < a.size())
            set_row(in);
        top->eval();
        collect();
        if (top->a_valid_i && top->a_ready_o)
            in++;
        tick();
        if (cycle - start > kTimeout)
            timeout("test_weight_ordering");
    }
    idle_inputs();
    top->eval();
    for (size_t i = 0; i < got.size(); i++) {
        const int8_t(*w)[N] = i < n1 ? w1 : i < end2 ? w2 : w3;
        RowI32 want = tile_ref(w, a[i], acc[i]);
        check_i32(i < n1 ? "rows of w1" : i < end2 ? "rows of w2" : "rows of w3", got[i].data(),
                  want.data(), N);
    }
}

// Tiles and rows sent back to back with no back-pressure, as the SoC
// sequencer does: with the weights double-buffered, a pass of R rows costs
// R + N cycles (the weight load), with no drain between passes.
void test_back_to_back_tiles() {
    const int tiles = 5;
    const size_t rows = 2 * N + 3;
    std::vector<std::array<std::array<int8_t, N>, N>> w(tiles);
    std::vector<RowI8> a;
    std::vector<RowI32> acc;
    std::vector<RowI32> got;
    std::vector<uint64_t> w_cycle;

    stall_pct = 0;
    for (auto& t : w)
        for (auto& row : t)
            for (auto& v : row)
                v = rnd_i8();
    rand_rows(tiles * rows, a, acc);

    size_t in = 0;
    int tile = 0, beat = 0;
    uint64_t start = cycle;
    while (got.size() < a.size()) {
        // Weights of tile t go out once the rows of tile t - 1 are all in.
        bool want_w = tile < tiles && in == static_cast<size_t>(tile) * rows;
        top->w_valid_i = want_w;
        top->a_valid_i = !want_w && in < a.size();
        if (want_w)
            for (int j = 0; j < N; j++)
                top->w_data_i[j] = static_cast<uint8_t>(w[tile][beat][j]);
        if (in < a.size())
            for (int p = 0; p < N; p++) {
                top->a_data_i[p] = static_cast<uint8_t>(a[in][p]);
                top->a_acc_i[p] = static_cast<uint32_t>(acc[in][p]);
            }
        top->c_ready_i = 1;
        top->eval();
        if (top->c_valid_o) {
            RowI32 row;
            for (int j = 0; j < N; j++)
                row[j] = static_cast<int32_t>(top->c_data_o[j]);
            got.push_back(row);
        }
        if (want_w && top->w_ready_o) {
            if (beat == 0)
                w_cycle.push_back(cycle);
            if (++beat == N) {
                beat = 0;
                tile++;
            }
        }
        if (top->a_valid_i && top->a_ready_o)
            in++;
        tick();
        if (cycle - start > kTimeout)
            timeout("test_back_to_back_tiles");
    }
    idle_inputs();
    top->eval();
    uint64_t cycles = cycle - start;

    for (size_t i = 0; i < got.size(); i++) {
        int8_t wt[N][N];
        for (int p = 0; p < N; p++)
            for (int j = 0; j < N; j++)
                wt[p][j] = w[i / rows][p][j];
        RowI32 want = tile_ref(wt, a[i], acc[i]);
        check_i32("back-to-back tiles", got[i].data(), want.data(), N);
    }
    // The last result leaves LATENCY - 1 cycles after the last row goes in.
    uint64_t want_cycles = static_cast<uint64_t>(tiles) * (rows + N) + LATENCY;
    CHECK(cycles == want_cycles, "%d tiles of %zu rows took %" PRIu64 " cycles, want %" PRIu64,
          tiles, rows, cycles, want_cycles);
    for (size_t t = 1; t < w_cycle.size(); t++)
        CHECK(w_cycle[t] - w_cycle[t - 1] == rows + N, "tile %zu loaded %" PRIu64
              " cycles after the previous one, want %zu", t, w_cycle[t] - w_cycle[t - 1],
              rows + N);
}

void run_gemm(size_t m, size_t n, size_t k, bool extreme) {
    std::vector<int8_t> a(m * k), b(k * n);
    std::vector<int32_t> want(m * n), got(m * n);

    for (auto& v : a)
        v = extreme ? -128 : rnd_i8();
    for (auto& v : b)
        v = extreme ? -128 : rnd_i8();

    gemm_i8_i32(m, n, k, a.data(), k, b.data(), n, want.data(), n);
    gemm_i8_i32_tiled(m, n, k, a.data(), k, b.data(), n, got.data(), n, gemm_tile_hw);

    char what[64];
    std::snprintf(what, sizeof what, "gemm %zux%zux%zu", m, n, k);
    check_i32(what, got.data(), want.data(), m * n);
}

void test_gemm_random() {
    static const int stalls[] = {0, 25, 60};
    const size_t hi = 3 * N + 2;

    for (int s : stalls) {
        stall_pct = s;
        run_gemm(1, 1, 1, false);
        run_gemm(N, N, N, false);
        run_gemm(hi, hi, hi, true);  // largest magnitudes everywhere
        for (int t = 0; t < 12; t++)
            run_gemm(rnd_range(1, hi), rnd_range(1, hi), rnd_range(1, hi), false);
    }
}

void test_conv_and_requant() {
    static const conv2d_params cases[] = {
        // in_h in_w in_c out_c k_h k_w s_h s_w p_h p_w
        {8, 8, 3, 8, 3, 3, 1, 1, 1, 1},
        {7, 5, 1, 5, 3, 3, 2, 2, 1, 1},
        {6, 6, 4, 4, 1, 1, 1, 1, 0, 0},
        {5, 9, 2, 3, 2, 3, 1, 2, 0, 1},
        {4, 4, 9, 13, 3, 3, 1, 1, 1, 1},
    };

    stall_pct = 20;
    for (const auto& p : cases) {
        size_t rows = im2col_rows(&p), k = im2col_cols(&p);
        std::vector<int8_t> in(p.in_h * p.in_w * p.in_c), w(k * p.out_c), col(rows * k);
        std::vector<int32_t> bias(p.out_c), want(rows * p.out_c), got(rows * p.out_c);
        std::vector<int8_t> q_want(rows * p.out_c), q_got(rows * p.out_c);
        requant_params rq;

        for (auto& v : in)
            v = rnd_i8();
        for (auto& v : w)
            v = rnd_i8();
        for (auto& v : bias)
            v = static_cast<int32_t>(rnd_range(0, 20000)) - 10000;

        conv2d_direct_i8_i32(&p, in.data(), w.data(), bias.data(), want.data());
        conv2d_im2col_i8_i32(&p, in.data(), w.data(), bias.data(), col.data(), got.data(),
                             gemm_tile_hw);
        char what[96];
        std::snprintf(what, sizeof what, "conv %zux%zux%zu k%zux%zu oc%zu", p.in_h, p.in_w,
                      p.in_c, p.k_h, p.k_w, p.out_c);
        check_i32(what, got.data(), want.data(), rows * p.out_c);

        // Requantize the layer output as the next layer's input would be.
        rq.multiplier = static_cast<int32_t>(rnd_range(1 << 14, 1 << 20));
        rq.shift = rnd_range(20, 30);
        rq.zero_point = static_cast<int32_t>(rnd_range(0, 20)) - 10;
        rq.relu = 1;
        requant_i32_to_i8_array(want.data(), q_want.data(), want.size(), &rq);
        requant_hw(got.data(), q_got.data(), got.size(), rq);
        check_i8("conv output requantized", q_got.data(), q_want.data(), q_got.size());
    }
}

void test_requant_random() {
    static const int32_t edges[] = {0, 1, -1, 127, 128, -128, -129, INT32_MAX, INT32_MIN};
    static const int stalls[] = {0, 40};

    for (int s : stalls) {
        stall_pct = s;
        for (int t = 0; t < 150; t++) {
            requant_params rq;
            std::vector<int32_t> x(edges, edges + sizeof edges / sizeof edges[0]);
            switch (t % 5) {
            case 0: rq.multiplier = 1; break;
            case 1: rq.multiplier = INT32_MAX; break;
            case 2: rq.multiplier = INT32_MIN; break;
            case 3: rq.multiplier = static_cast<int32_t>(rnd_range(1, 1 << 16)); break;
            default: rq.multiplier = rnd_i32(); break;
            }
            rq.shift = rnd_range(0, 62);
            switch (t % 3) {
            case 0: rq.zero_point = 0; break;
            case 1: rq.zero_point = static_cast<int32_t>(rnd_range(0, 255)) - 128; break;
            default: rq.zero_point = rnd_i32(); break;
            }
            rq.relu = static_cast<int>(rnd() & 1);

            for (int i = 0; i < 4 * N + 3; i++)
                x.push_back(rnd_i32());
            if (rq.shift > 0 && rq.shift <= 31) {  // rounding ties with multiplier 1
                int64_t half = int64_t{1} << (rq.shift - 1);
                for (int64_t v : {half, -half, 3 * half, -3 * half})
                    if (v >= INT32_MIN && v <= INT32_MAX)
                        x.push_back(static_cast<int32_t>(v));
            }

            std::vector<int8_t> want(x.size()), got(x.size());
            requant_i32_to_i8_array(x.data(), want.data(), x.size(), &rq);
            requant_hw(x.data(), got.data(), x.size(), rq);
            char what[96];
            std::snprintf(what, sizeof what, "requant mult %" PRId32 " shift %u zp %" PRId32
                          " relu %d", rq.multiplier, rq.shift, rq.zero_point, rq.relu);
            check_i8(what, got.data(), want.data(), x.size());
        }
    }
}

// Cycle count of one GEMM with no back-pressure, for a rough utilization
// figure. gemm_tile_hw waits for every pass to drain before the next one,
// so this includes the drain that the double-buffered weights let the SoC
// sequencer hide (see test_back_to_back_tiles).
void report_perf() {
    const size_t m = 64, n = 64, k = 64;
    stall_pct = 0;
    uint64_t start = cycle;
    unsigned passes = hw_passes;
    run_gemm(m, n, k, false);
    uint64_t cycles = cycle - start;
    double macs = static_cast<double>(m * n * k);
    std::printf("perf: %zux%zux%zu GEMM, %u tile passes, %" PRIu64
                " cycles, %.2f MAC/cycle of %d peak (%.0f%%)\n",
                m, n, k, hw_passes - passes, cycles, macs / static_cast<double>(cycles), N * N,
                100.0 * macs / static_cast<double>(cycles) / (N * N));
}

}  // namespace

int main(int argc, char** argv) {
    uint64_t seed = 1;
    if (argc > 1 && argv[1][0] != '+')
        seed = std::strtoull(argv[1], nullptr, 0);
    rng_state ^= seed * 0x9e3779b97f4a7c15ull;
    if (rng_state == 0)
        rng_state = 1;

    ctx = std::make_unique<VerilatedContext>();
    ctx->commandArgs(argc, argv);
#if VM_TRACE
    ctx->traceEverOn(true);
#endif
    top = std::make_unique<Vtb_top>(ctx.get());
#if VM_TRACE
    trace = std::make_unique<VerilatedFstC>();
    top->trace(trace.get(), 99);
    trace->open("sim.fst");
#endif

    reset();
    if (top->dim_o != N) {
        std::printf("FAIL RTL N=%d but the C library was built with ACCEL_DIM=%d\nFAILED\n",
                    top->dim_o, N);
        return 1;
    }

    test_latency_throughput();
    test_weight_ordering();
    test_back_to_back_tiles();
    test_gemm_random();
    test_conv_and_requant();
    test_requant_random();
    report_perf();

    top->final();
    close_trace();
    std::printf("sa_core/sa_requant N=%d seed %" PRIu64 ": %u checks, %u failures, %u tile passes, "
                "%" PRIu64 " cycles\n",
                N, seed, checks, failures, hw_passes, cycle);
    std::printf(failures ? "FAILED\n" : "PASSED\n");
    return failures ? 1 : 0;
}
