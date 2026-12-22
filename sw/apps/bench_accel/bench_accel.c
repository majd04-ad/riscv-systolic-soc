/*
 * GEMM and im2col convolution on the systolic array accelerator, against
 * the CPU on the same data. Same cases, seed and data as bench_cpu, so the
 * CPU results here, and every accelerator result, must hash to the values
 * in the bench_cpu host reference (compare.py checks this).
 *
 * Variants, each timed with mcycle / minstret:
 *   plain / gemm   gemm_i8_i32 on the CPU (the baseline)
 *   tile           gemm_i8_i32_tiled with gemm_tile_accel; for convolutions
 *                  the whole conv2d_im2col_i8_i32(..., gemm_tile_accel),
 *                  im2col included: the library code unchanged, with only
 *                  the tile kernel swapped
 *   accel          gemm_i8_accel, which keeps C in the accelerator across
 *                  the K blocks
 *   rq             gemm_i8_accel with hardware requantization, reading
 *                  back only the INT8 result (checked on target against
 *                  requant_i32_to_i8 of the CPU result)
 *   dma            gemm_i8_accel_dma: the DMA engine moves the data, each
 *                  run does the whole K reduction, and loads and stores
 *                  overlap with the array working
 *   dmarq          gemm_i8_accel_dma with hardware requantization (INT8
 *                  result only)
 *   gather         (convolutions) the DMA engine's im2col mode alone: the
 *                  whole patch matrix gathered into the A buffer, a half
 *                  at a time; only the transfers are timed, and the rows
 *                  read back must hash to the CPU im2col
 *   hw             conv2d_i8_accel_dma, the whole layer with the patch rows
 *                  gathered by the DMA engine (no im2col on the CPU)
 *   hwrq           conv2d_i8_accel_dma with hardware requantization (INT8
 *                  result only)
 *
 * Output, one line per measurement:
 *   BENCH <kind> <name> <phase> cycles=<n> instret=<n> macs=<n> hash=<hex>
 *         [busy=<n>]
 * busy is the number of cycles the accelerator was running during the
 * measurement (accelerator phases only), for the array utilization.
 */
#include <stddef.h>
#include <stdint.h>

#include "bench_platform.h"
#include "conv.h"
#include "gemm.h"
#include "requant.h"
#include "sa_accel.h"
#include "test_util.h"

typedef struct {
    const char *name;
    size_t m, n, k;
} gemm_case;

typedef struct {
    const char *name;
    conv2d_params p;
} conv_case;

/* The bench_cpu cases, in the same order. */
static const gemm_case gemm_cases[] = {
    {"8x8x8", 8, 8, 8},
    {"16x16x16", 16, 16, 16},
    {"32x32x32", 32, 32, 32},
    {"64x64x64", 64, 64, 64},
};

/* in_h, in_w, in_c, out_c, k_h, k_w, stride_h, stride_w, pad_h, pad_w */
static const conv_case conv_cases[] = {
    {"16x16x3_3x3_c8", {16, 16, 3, 8, 3, 3, 1, 1, 1, 1}},
    {"16x16x8_3x3_c16", {16, 16, 8, 16, 3, 3, 1, 1, 1, 1}},
    {"32x32x3_3x3_c16", {32, 32, 3, 16, 3, 3, 1, 1, 1, 1}},
    {"8x8x16_3x3_c32", {8, 8, 16, 32, 3, 3, 1, 1, 1, 1}},
    {"16x16x16_3x3_c32_s2", {16, 16, 16, 32, 3, 3, 2, 2, 1, 1}},
};

/* Requantization for the rq variant: scale ~ 2^-10, ReLU. */
static const requant_params rq_params = {1518500250, 41, -3, 1};

#define NUM_ELEMS(a) (sizeof(a) / sizeof((a)[0]))

#define MAX_A    (64 * 64)
#define MAX_B    (64 * 64)
#define MAX_C    (64 * 64)
#define MAX_IN   (16 * 16 * 16)
#define MAX_W    (3 * 3 * 16 * 32)
#define MAX_COL  (32 * 32 * 27)
#define MAX_OUT  (32 * 32 * 16)

static int8_t buf_a[MAX_A];
static int8_t buf_b[MAX_B];
static int32_t buf_c[MAX_C];
static int8_t buf_in[MAX_IN];
static int8_t buf_w[MAX_W];
static int8_t buf_col[MAX_COL];
static int32_t buf_out[MAX_OUT];
static int8_t buf_q[MAX_OUT];

static unsigned failures;

static uint32_t overhead_cycles, overhead_instret;

typedef struct {
    uint32_t cycles, instret;
} sample;

static sample sample_now(void)
{
    sample s;

    s.instret = bench_instret();
    s.cycles = bench_cycles();
    return s;
}

static sample sample_since(sample start)
{
    sample end = sample_now(), d;

    d.cycles = end.cycles - start.cycles - overhead_cycles;
    d.instret = end.instret - start.instret - overhead_instret;
    return d;
}

static void calibrate(void)
{
    sample s;

    overhead_cycles = overhead_instret = 0;
    s = sample_since(sample_now());
    overhead_cycles = s.cycles;
    overhead_instret = s.instret;
}

/* FNV-1a, as in bench_cpu. */
static uint32_t hash_bytes(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261u;
    size_t i;

    for (i = 0; i < len; i++) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

static void put_u32(uint32_t v)
{
    char buf[10];
    int i = 0;

    do {
        buf[i++] = (char)('0' + v % 10);
        v /= 10;
    } while (v != 0);
    while (i > 0)
        test_putc(buf[--i]);
}

static void put_hex(uint32_t v)
{
    int i;

    for (i = 28; i >= 0; i -= 4)
        test_putc("0123456789abcdef"[(v >> i) & 0xf]);
}

static int busy_valid;
static uint32_t busy_cycles;

/* Start counting accelerator busy cycles for the next report. */
static void busy_start(void)
{
    sa_accel_busy_clear();
}

static void busy_stop(void)
{
    busy_cycles = sa_accel_busy_cycles();
    busy_valid = 1;
}

static void report(const char *kind, const char *name, const char *phase,
                   sample s, uint32_t macs, uint32_t hash)
{
    test_puts("BENCH ");
    test_puts(kind);
    test_putc(' ');
    test_puts(name);
    test_putc(' ');
    test_puts(phase);
    test_puts(" cycles=");
    put_u32(s.cycles);
    test_puts(" instret=");
    put_u32(s.instret);
    test_puts(" macs=");
    put_u32(macs);
    test_puts(" hash=");
    put_hex(hash);
    if (busy_valid) {
        test_puts(" busy=");
        put_u32(busy_cycles);
        busy_valid = 0;
    }
    test_putc('\n');
}

static void mismatch(const char *name, const char *what)
{
    failures++;
    test_puts("MISMATCH ");
    test_puts(name);
    test_puts(": ");
    test_puts(what);
    test_putc('\n');
}

static void fill_i8(int8_t *dst, size_t count)
{
    size_t i;

    for (i = 0; i < count; i++)
        dst[i] = test_rand_i8();
}

static void clear_i32(int32_t *dst, size_t count)
{
    size_t i;

    for (i = 0; i < count; i++)
        dst[i] = 0x5a5a5a5a;
}

/* Poison the INT8 output so a run that writes nothing cannot pass. */
static void clear_q(size_t count)
{
    size_t i;

    for (i = 0; i < count; i++)
        buf_q[i] = 0x5a;
}

/* Hash of requant_i32_to_i8 applied to src, computed in buf_q. */
static uint32_t requant_hash(const int32_t *src, size_t count)
{
    requant_i32_to_i8_array(src, buf_q, count, &rq_params);
    return hash_bytes(buf_q, count);
}

static void bench_gemm(const gemm_case *gc)
{
    size_t m = gc->m, n = gc->n, k = gc->k;
    uint32_t macs = (uint32_t)(m * n * k);
    uint32_t h_plain, h, h_rq;
    sample s;

    if (m * k > MAX_A || k * n > MAX_B || m * n > MAX_C) {
        mismatch(gc->name, "case too large for buffers");
        return;
    }

    fill_i8(buf_a, m * k);
    fill_i8(buf_b, k * n);

    s = sample_now();
    gemm_i8_i32(m, n, k, buf_a, k, buf_b, n, buf_c, n);
    s = sample_since(s);
    h_plain = hash_bytes(buf_c, m * n * sizeof(int32_t));
    report("gemm", gc->name, "plain", s, macs, h_plain);
    h_rq = requant_hash(buf_c, m * n);

    clear_i32(buf_c, m * n);
    busy_start();
    s = sample_now();
    gemm_i8_i32_tiled(m, n, k, buf_a, k, buf_b, n, buf_c, n, gemm_tile_accel);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_c, m * n * sizeof(int32_t));
    report("gemm", gc->name, "tile", s, macs, h);
    if (h != h_plain)
        mismatch(gc->name, "gemm_tile_accel differs from the CPU");

    clear_i32(buf_c, m * n);
    busy_start();
    s = sample_now();
    gemm_i8_accel(m, n, k, buf_a, k, buf_b, n, NULL, buf_c, n, NULL, NULL, 0);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_c, m * n * sizeof(int32_t));
    report("gemm", gc->name, "accel", s, macs, h);
    if (h != h_plain)
        mismatch(gc->name, "gemm_i8_accel differs from the CPU");

    busy_start();
    s = sample_now();
    gemm_i8_accel(m, n, k, buf_a, k, buf_b, n, NULL, NULL, 0, &rq_params, buf_q, n);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_q, m * n);
    report("gemm", gc->name, "rq", s, macs, h);
    if (h != h_rq)
        mismatch(gc->name, "hardware requantization differs from requant_i32_to_i8");

    clear_i32(buf_c, m * n);
    busy_start();
    s = sample_now();
    gemm_i8_accel_dma(m, n, k, buf_a, k, buf_b, n, NULL, buf_c, n, NULL, NULL, 0);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_c, m * n * sizeof(int32_t));
    report("gemm", gc->name, "dma", s, macs, h);
    if (h != h_plain)
        mismatch(gc->name, "gemm_i8_accel_dma differs from the CPU");

    clear_q(m * n);
    busy_start();
    s = sample_now();
    gemm_i8_accel_dma(m, n, k, buf_a, k, buf_b, n, NULL, NULL, 0, &rq_params, buf_q, n);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_q, m * n);
    report("gemm", gc->name, "dmarq", s, macs, h);
    if (h != h_rq)
        mismatch(gc->name, "gemm_i8_accel_dma requantization differs from requant_i32_to_i8");
}

/*
 * The patch matrix gathered by the DMA engine alone, a half of A at a time,
 * timing only the transfers, then read back (untimed) into buf_col: it
 * must hash to the CPU im2col.
 */
static void bench_gather(const conv_case *cc, size_t rows, size_t k, uint32_t h_col)
{
    size_t kt = (k + ACCEL_DIM - 1) / ACCEL_DIM, chunk, r0, n, i, w, t;
    size_t row_bytes = kt * SA_A_STRIDE * 4u;
    sample total = {0, 0}, s;
    uint32_t h;

    chunk = (SA_RD(SA_REG_INFO2) & 0xffffu) / 2 / kt;
    for (r0 = 0; r0 < rows; r0 += n) {
        n = rows - r0 < chunk ? rows - r0 : chunk;
        s = sample_now();
        if (sa_dma_im2col(SA_A_ADDR(0, 0), row_bytes, &cc->p, buf_in, r0, n) != 0)
            mismatch(cc->name, "im2col transfer failed");
        s = sample_since(s);
        total.cycles += s.cycles;
        total.instret += s.instret;
        for (i = 0; i < n; i++)
            for (w = 0; w < (k + 3) / 4; w++) {
                uint32_t word = SA_RD(SA_A_ADDR(i * kt, 0) + 4u * (uint32_t)w);
                for (t = 0; t < 4 && 4 * w + t < k; t++)
                    buf_col[(r0 + i) * k + 4 * w + t] = (int8_t)(uint8_t)(word >> (8u * t));
            }
    }
    h = hash_bytes(buf_col, rows * k);
    report("conv", cc->name, "gather", total, 0, h);
    if (h != h_col)
        mismatch(cc->name, "im2col gathered by the DMA engine differs from the CPU");
}

static void bench_conv(const conv_case *cc)
{
    const conv2d_params *p = &cc->p;
    size_t in_n = p->in_h * p->in_w * p->in_c;
    size_t w_n = p->k_h * p->k_w * p->in_c * p->out_c;
    size_t rows = im2col_rows(p), k = im2col_cols(p);
    size_t out_n = rows * p->out_c;
    uint32_t macs = (uint32_t)(rows * k * p->out_c);
    uint32_t h_col, h_out, h, h_rq;
    sample s;

    if (in_n > MAX_IN || w_n > MAX_W || rows * k > MAX_COL || out_n > MAX_OUT) {
        mismatch(cc->name, "case too large for buffers");
        return;
    }

    fill_i8(buf_in, in_n);
    fill_i8(buf_w, w_n);

    s = sample_now();
    im2col_hwc_i8(p, buf_in, buf_col);
    s = sample_since(s);
    h_col = hash_bytes(buf_col, rows * k);
    report("conv", cc->name, "im2col", s, 0, h_col);

    s = sample_now();
    gemm_i8_i32(rows, p->out_c, k, buf_col, k, buf_w, p->out_c, buf_out, p->out_c);
    s = sample_since(s);
    h_out = hash_bytes(buf_out, out_n * sizeof(int32_t));
    report("conv", cc->name, "gemm", s, macs, h_out);
    h_rq = requant_hash(buf_out, out_n);

    /* The library convolution, unchanged, with the accelerator tile kernel. */
    clear_i32(buf_out, out_n);
    busy_start();
    s = sample_now();
    conv2d_im2col_i8_i32(p, buf_in, buf_w, NULL, buf_col, buf_out, gemm_tile_accel);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_out, out_n * sizeof(int32_t));
    report("conv", cc->name, "tile", s, macs, h);
    if (h != h_out)
        mismatch(cc->name, "conv2d_im2col_i8_i32 with gemm_tile_accel differs from the CPU");

    /* GEMM phase only; buf_col still holds the patch matrix. */
    clear_i32(buf_out, out_n);
    busy_start();
    s = sample_now();
    gemm_i8_accel(rows, p->out_c, k, buf_col, k, buf_w, p->out_c, NULL,
                  buf_out, p->out_c, NULL, NULL, 0);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_out, out_n * sizeof(int32_t));
    report("conv", cc->name, "accel", s, macs, h);
    if (h != h_out)
        mismatch(cc->name, "gemm_i8_accel differs from the CPU");

    busy_start();
    s = sample_now();
    gemm_i8_accel(rows, p->out_c, k, buf_col, k, buf_w, p->out_c, NULL,
                  NULL, 0, &rq_params, buf_q, p->out_c);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_q, out_n);
    report("conv", cc->name, "rq", s, macs, h);
    if (h != h_rq)
        mismatch(cc->name, "hardware requantization differs from requant_i32_to_i8");

    clear_i32(buf_out, out_n);
    busy_start();
    s = sample_now();
    gemm_i8_accel_dma(rows, p->out_c, k, buf_col, k, buf_w, p->out_c, NULL,
                      buf_out, p->out_c, NULL, NULL, 0);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_out, out_n * sizeof(int32_t));
    report("conv", cc->name, "dma", s, macs, h);
    if (h != h_out)
        mismatch(cc->name, "gemm_i8_accel_dma differs from the CPU");

    clear_q(out_n);
    busy_start();
    s = sample_now();
    gemm_i8_accel_dma(rows, p->out_c, k, buf_col, k, buf_w, p->out_c, NULL,
                      NULL, 0, &rq_params, buf_q, p->out_c);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_q, out_n);
    report("conv", cc->name, "dmarq", s, macs, h);
    if (h != h_rq)
        mismatch(cc->name, "gemm_i8_accel_dma requantization differs from requant_i32_to_i8");

    bench_gather(cc, rows, k, h_col);

    clear_i32(buf_out, out_n);
    busy_start();
    s = sample_now();
    conv2d_i8_accel_dma(p, buf_in, buf_w, NULL, NULL, buf_out, NULL, NULL);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_out, out_n * sizeof(int32_t));
    report("conv", cc->name, "hw", s, macs, h);
    if (h != h_out)
        mismatch(cc->name, "conv2d_i8_accel_dma differs from the CPU");

    clear_q(out_n);
    busy_start();
    s = sample_now();
    conv2d_i8_accel_dma(p, buf_in, buf_w, NULL, NULL, NULL, &rq_params, buf_q);
    s = sample_since(s);
    busy_stop();
    h = hash_bytes(buf_q, out_n);
    report("conv", cc->name, "hwrq", s, macs, h);
    if (h != h_rq)
        mismatch(cc->name, "conv2d_i8_accel_dma requantization differs from requant_i32_to_i8");
}

int main(void)
{
    size_t i;
    int rc;

    bench_init();
    calibrate();
    test_seed(418);

    test_puts("bench_accel ACCEL_DIM=");
    test_put_int(ACCEL_DIM);
    rc = sa_accel_init();
    if (rc != 0) {
        test_puts(" accelerator not found or wrong size: ");
        test_put_int(rc);
        test_puts("\nFAILED: 1 mismatches\n");
        return 1;
    }
    test_puts(" depth=");
    put_u32((uint32_t)sa_accel_depth());
    test_puts(" overhead_cycles=");
    put_u32(overhead_cycles);
    test_puts(" overhead_instret=");
    put_u32(overhead_instret);
    test_putc('\n');

    for (i = 0; i < NUM_ELEMS(gemm_cases); i++)
        bench_gemm(&gemm_cases[i]);
    for (i = 0; i < NUM_ELEMS(conv_cases); i++)
        bench_conv(&conv_cases[i]);

    test_puts(failures ? "FAILED: " : "PASSED: ");
    put_u32(failures);
    test_puts(" mismatches\n");
    return failures ? 1 : 0;
}
