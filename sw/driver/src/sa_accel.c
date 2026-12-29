#include "sa_accel.h"

/*
 * Word view of INT8 data for the aligned copy in write_a. may_alias keeps
 * the access valid under strict aliasing; without GCC/Clang attributes the
 * byte path is used instead.
 */
#if defined(__GNUC__)
#define SA_HAVE_ALIAS_WORD 1
typedef uint32_t __attribute__((may_alias)) sa_alias_u32;
#else
#define SA_HAVE_ALIAS_WORD 0
#endif

static size_t accel_depth;        /* rows per run: half the C buffer */
static size_t accel_a_half;       /* A units per half */
static size_t accel_w_half;       /* weight tiles per half */
static size_t accel_c_half;       /* C rows per half */
static int accel_im2col;          /* the DMA engine has the im2col mode */

/*
 * Last values written to the run and DMA registers, so that unchanged ones
 * are not written again: every MMIO access costs CPU cycles.
 */
enum {
    R_ROWS, R_K, R_A_BASE, R_A_RSTRIDE, R_W_BASE, R_C_BASE, R_IRQ_EN,
    R_DMA_EXT, R_DMA_LOC, R_DMA_BYTES, R_DMA_ROWS, R_DMA_EXT_STRIDE, R_DMA_LOC_STRIDE,
    R_IM_SIZE, R_IM_CHAN, R_IM_KERNEL, R_IM_PAD, R_IM_OUT_W, R_IM_START,
    R_COUNT
};

static const uint32_t reg_off[R_COUNT] = {
    SA_REG_ROWS, SA_REG_K, SA_REG_A_BASE, SA_REG_A_RSTRIDE, SA_REG_W_BASE, SA_REG_C_BASE,
    SA_REG_IRQ_EN, SA_REG_DMA_EXT, SA_REG_DMA_LOC, SA_REG_DMA_BYTES, SA_REG_DMA_ROWS,
    SA_REG_DMA_EXT_STRIDE, SA_REG_DMA_LOC_STRIDE,
    SA_REG_IM_SIZE, SA_REG_IM_CHAN, SA_REG_IM_KERNEL, SA_REG_IM_PAD, SA_REG_IM_OUT_W,
    SA_REG_IM_START,
};

static uint32_t reg_cache[R_COUNT];

static void set_reg(int r, uint32_t v)
{
    if (reg_cache[r] != v) {
        SA_WR(reg_off[r], v);
        reg_cache[r] = v;
    }
}

/*
 * mip polls between two STATUS reads in wait_status: often enough that a
 * lost interrupt line costs little, rarely enough that a normal wait
 * (a few hundred cycles) does not read STATUS at all.
 */
#ifndef SA_WAIT_POLLS
#define SA_WAIT_POLLS 64
#endif

/*
 * Wait for the end of a run or DMA transfer: until its done flag is set,
 * or, should something else have cleared the flag first (an interrupt
 * handler acknowledging DONE), until its busy bit in STATUS is clear. Both
 * mean the same here: the caller started the run or transfer, and busy is
 * set from the cycle after its START. On Ibex the CPU watches the
 * accelerator's interrupt line in the mip CSR (fast interrupt 0) instead
 * of polling STATUS, so it stays off the bus while the DMA engine uses it,
 * and reads STATUS only every SA_WAIT_POLLS polls. mip shows the line
 * whether or not the interrupt is enabled; the driver leaves it disabled
 * in mie. IRQ_EN selects which done flag drives the line.
 */
static void wait_status(uint32_t done_bit, uint32_t busy_bit, uint32_t irq_bit)
{
#if defined(__riscv) && !defined(SA_ACCEL_MMIO_HOOKS)
    uint32_t mip;
    unsigned n;

    set_reg(R_IRQ_EN, irq_bit);
    for (;;) {
        for (n = 0; n < SA_WAIT_POLLS; n++) {
            __asm__ volatile("csrr %0, mip" : "=r"(mip));
            if (mip & (1u << 16))
                return;
        }
        if (!(SA_RD(SA_REG_STATUS) & busy_bit))
            return;
    }
    (void)done_bit;
#else
    uint32_t status;

    (void)irq_bit;
    do {
        status = SA_RD(SA_REG_STATUS);
    } while (!(status & done_bit) && (status & busy_bit));
#endif
}

int sa_accel_init(void)
{
    uint32_t info, info2;
    int r;

    if (SA_RD(SA_REG_ID) != SA_ID_VALUE)
        return -1;
    info = SA_RD(SA_REG_INFO);
    if ((info & 0xffu) != ACCEL_DIM)
        return -2;
    /* The driver needs the DONE register (INFO.DONE). */
    if (!(info & SA_INFO_DONE))
        return -3;
    info2 = SA_RD(SA_REG_INFO2);
    accel_c_half = (size_t)(info >> 16) / 2;
    accel_a_half = (size_t)(info2 & 0xffffu) / 2;
    accel_w_half = (size_t)(info2 >> 16) / 2;
    accel_im2col = (info & SA_INFO_IM2COL) != 0;
    /* A single tile pass uses one A unit and one C row per row. */
    accel_depth = (accel_c_half < accel_a_half) ? accel_c_half : accel_a_half;

    /* Known register state: the defaults give a single tile pass. */
    for (r = 0; r < R_COUNT; r++) {
        reg_cache[r] = 0;
        SA_WR(reg_off[r], 0);
    }
    set_reg(R_K, ACCEL_DIM);
    set_reg(R_A_RSTRIDE, 1);
    SA_WR(SA_REG_BUSY_CYC, 0);
    SA_WR(SA_REG_DONE, SA_DONE_RUN | SA_DONE_DMA);
    return accel_depth ? 0 : -1;
}

size_t sa_accel_depth(void)
{
    return accel_depth;
}

int sa_accel_has_im2col(void)
{
    return accel_im2col;
}

uint32_t sa_accel_done(void)
{
    return SA_RD(SA_REG_DONE) & (SA_DONE_RUN | SA_DONE_DMA);
}

void sa_accel_clear_done(uint32_t flags)
{
    SA_WR(SA_REG_DONE, flags & (SA_DONE_RUN | SA_DONE_DMA));
}

uint32_t sa_accel_wait_done(uint32_t flags)
{
    uint32_t done;

    do {
        done = sa_accel_done();
    } while (flags != 0 && !(done & flags));
    return done;
}

uint32_t sa_accel_last_cycles(void)
{
    return SA_RD(SA_REG_CYCLES);
}

uint32_t sa_accel_busy_cycles(void)
{
    return SA_RD(SA_REG_BUSY_CYC);
}

void sa_accel_busy_clear(void)
{
    SA_WR(SA_REG_BUSY_CYC, 0);
}

/* Bytes p0..p0+3 of an INT8 row as one little-endian word; bytes at or past n are 0. */
static uint32_t pack_word(const int8_t *row, size_t p0, size_t n)
{
    uint32_t v = 0;
    size_t p;

    if (p0 + 4 <= n) {
        const uint8_t *r = (const uint8_t *)row + p0;
        return (uint32_t)r[0] | (uint32_t)r[1] << 8 | (uint32_t)r[2] << 16 |
               (uint32_t)r[3] << 24;
    }
    for (p = p0; p < n; p++)
        v |= (uint32_t)(uint8_t)row[p] << (8u * (unsigned)(p - p0));
    return v;
}

/* Row p of the weight tile from b (ldb stride), zero past kv rows / nv columns. */
static void write_w(const int8_t *b, size_t ldb, size_t kv, size_t nv)
{
    size_t p, wd;

    for (p = 0; p < ACCEL_DIM; p++)
        for (wd = 0; wd < SA_A_WORDS; wd++)
            SA_WR(SA_W_ADDR(p, wd), p < kv ? pack_word(b + p * ldb, 4 * wd, nv) : 0);
}

/* rows rows of A, kv inputs each; inputs past kv are sent as 0. */
static void write_a(const int8_t *a, size_t lda, size_t rows, size_t kv)
{
    size_t i, wd;

#if SA_HAVE_ALIAS_WORD
    if (kv == ACCEL_DIM && ACCEL_DIM % 4 == 0 && (((uintptr_t)a | lda) & 3u) == 0) {
        /* Aligned full rows: copy whole words. */
        for (i = 0; i < rows; i++) {
            const sa_alias_u32 *src = (const sa_alias_u32 *)(const void *)(a + i * lda);
            for (wd = 0; wd < SA_A_WORDS; wd++)
                SA_WR(SA_A_ADDR(i, wd), src[wd]);
        }
        return;
    }
#endif
    for (i = 0; i < rows; i++)
        for (wd = 0; wd < SA_A_WORDS; wd++)
            SA_WR(SA_A_ADDR(i, wd), pack_word(a + i * lda, 4 * wd, kv));
}

/* Run layout of a single tile pass from the start of every buffer. */
static void single_pass_layout(void)
{
    set_reg(R_K, ACCEL_DIM);
    set_reg(R_A_BASE, 0);
    set_reg(R_A_RSTRIDE, 1);
    set_reg(R_W_BASE, 0);
    set_reg(R_C_BASE, 0);
}

static void start_run(size_t rows, uint32_t flags)
{
    set_reg(R_ROWS, (uint32_t)rows);
    SA_WR(SA_REG_CTRL, SA_CTRL_START | flags);
}

static void wait_run(void)
{
    wait_status(SA_STATUS_DONE, SA_STATUS_BUSY, SA_IRQ_RUN);
}

static void run(size_t rows, uint32_t flags)
{
    start_run(rows, flags);
    wait_run();
}

/* Start the programmed transfer and wait for it. */
static int dma_go(uint32_t flags)
{
    int err;

    /* The engine reads and writes memory behind the compiler's back. */
    __asm__ volatile("" : : : "memory");
    SA_WR(SA_REG_DMA_CTRL, SA_DMA_START | flags);
    wait_status(SA_STATUS_DMA_DONE, SA_STATUS_DMA_BUSY, SA_IRQ_DMA);
    err = (SA_RD(SA_REG_STATUS) & SA_STATUS_DMA_ERR) != 0;
    __asm__ volatile("" : : : "memory");
    return err ? -1 : 0;
}

static int dma(uint32_t ext, size_t ext_stride, uint32_t loc, size_t loc_stride,
               size_t bytes, size_t rows, uint32_t flags)
{
    /* The local offset, its stride, the row length and count are 16 bits. */
    if (loc > 0xffffu || loc_stride > 0xffffu || bytes > 0xffffu || rows > 0xffffu)
        return -1;
    set_reg(R_DMA_EXT, ext);
    set_reg(R_DMA_EXT_STRIDE, (uint32_t)ext_stride);
    set_reg(R_DMA_LOC, loc);
    set_reg(R_DMA_LOC_STRIDE, (uint32_t)loc_stride);
    set_reg(R_DMA_BYTES, (uint32_t)bytes);
    set_reg(R_DMA_ROWS, (uint32_t)rows);
    return dma_go(flags);
}

int sa_dma_to_accel(uint32_t loc, size_t loc_stride, const void *src, size_t src_stride,
                    size_t bytes, size_t rows)
{
    return dma(SA_EXT_ADDR(src), src_stride, loc, loc_stride, bytes, rows, 0);
}

int sa_dma_from_accel(void *dst, size_t dst_stride, uint32_t loc, size_t loc_stride,
                      size_t bytes, size_t rows)
{
    return dma(SA_EXT_ADDR(dst), dst_stride, loc, loc_stride, bytes, rows, SA_DMA_TO_MEM);
}

/* 1 if the hardware can gather the patch rows of layer p. */
static int im2col_fits(const conv2d_params *p)
{
    return accel_im2col && p->in_h <= 0xffffu && p->in_w <= 0xffffu && p->in_c <= 0xffffu &&
           conv2d_out_w(p) <= 0xffffu && conv2d_out_h(p) <= 0x10000u && p->k_h <= 0xffu && p->k_w <= 0xffu &&
           p->stride_h <= 0xffu && p->stride_w <= 0xffu && p->pad_h <= 0xffu &&
           p->pad_w <= 0xffu && im2col_cols(p) <= 0xffffu;
}

int sa_dma_im2col(uint32_t loc, size_t loc_stride, const conv2d_params *p,
                  const int8_t *in, size_t first, size_t rows)
{
    size_t out_w = conv2d_out_w(p);

    if (!im2col_fits(p) || out_w == 0 || loc > 0xffffu || loc_stride > 0xffffu ||
        rows > 0xffffu || first / out_w > 0xffffu)
        return -1;
    set_reg(R_DMA_EXT, SA_EXT_ADDR(in));
    set_reg(R_DMA_LOC, loc);
    set_reg(R_DMA_LOC_STRIDE, (uint32_t)loc_stride);
    set_reg(R_DMA_ROWS, (uint32_t)rows);
    set_reg(R_IM_SIZE, (uint32_t)p->in_h << 16 | (uint32_t)p->in_w);
    set_reg(R_IM_CHAN, (uint32_t)p->in_c);
    set_reg(R_IM_KERNEL, (uint32_t)p->stride_h << 24 | (uint32_t)p->stride_w << 16 |
                         (uint32_t)p->k_h << 8 | (uint32_t)p->k_w);
    set_reg(R_IM_PAD, (uint32_t)p->pad_h << 8 | (uint32_t)p->pad_w);
    set_reg(R_IM_OUT_W, (uint32_t)out_w);
    set_reg(R_IM_START, (uint32_t)(first / out_w) << 16 | (uint32_t)(first % out_w));
    return dma_go(SA_DMA_IM2COL);
}

void gemm_tile_accel(const int8_t w[ACCEL_DIM][ACCEL_DIM],
                     const int8_t *a, size_t lda,
                     int32_t *c, size_t ldc,
                     size_t m, size_t kv, size_t nv)
{
    size_t r0, rows, i, j;

    single_pass_layout();
    write_w(&w[0][0], ACCEL_DIM, ACCEL_DIM, ACCEL_DIM);

    for (r0 = 0; r0 < m; r0 += rows) {
        rows = (m - r0 < accel_depth) ? m - r0 : accel_depth;

        write_a(a + r0 * lda, lda, rows, kv);
        for (i = 0; i < rows; i++) {
            const int32_t *src = c + (r0 + i) * ldc;
            for (j = 0; j < nv; j++)
                SA_WR(SA_C_ADDR(i, j), (uint32_t)src[j]);
        }

        run(rows, 0);

        for (i = 0; i < rows; i++) {
            int32_t *dst = c + (r0 + i) * ldc;
            for (j = 0; j < nv; j++)
                dst[j] = (int32_t)SA_RD(SA_C_ADDR(i, j));
        }
    }
}

void gemm_i8_accel(size_t m, size_t n, size_t k,
                   const int8_t *a, size_t lda,
                   const int8_t *b, size_t ldb,
                   const int32_t *bias,
                   int32_t *c, size_t ldc,
                   const requant_params *rq, int8_t *q, size_t ldq)
{
    size_t n0, r0, k0, nv, kv, rows, i, j;
    int first, last;

    single_pass_layout();
    if (rq != NULL) {
        SA_WR(SA_REG_RQ_MULT, (uint32_t)rq->multiplier);
        SA_WR(SA_REG_RQ_SHIFT, rq->shift);
        SA_WR(SA_REG_RQ_ZP, (uint32_t)rq->zero_point);
        SA_WR(SA_REG_RQ_RELU, rq->relu ? 1u : 0u);
    }

    for (n0 = 0; n0 < n; n0 += ACCEL_DIM) {
        nv = (n - n0 < ACCEL_DIM) ? n - n0 : ACCEL_DIM;

        for (r0 = 0; r0 < m; r0 += rows) {
            rows = (m - r0 < accel_depth) ? m - r0 : accel_depth;

            /* The C block stays in the accelerator for all K blocks. A
             * K of 0 still makes one pass, with zero weights, so that the
             * bias and requantization are applied. */
            k0 = 0;
            do {
                uint32_t flags = 0;

                kv = (k - k0 < ACCEL_DIM) ? k - k0 : ACCEL_DIM;
                first = (k0 == 0);
                last = (k0 + kv >= k);

                /* With kv = 0 write_w reads nothing; don't offset b past its end. */
                write_w(kv ? b + k0 * ldb + n0 : b, ldb, kv, nv);
                write_a(a + r0 * lda + k0, lda, rows, kv);
                if (first) {
                    if (bias != NULL) {
                        for (i = 0; i < rows; i++)
                            for (j = 0; j < nv; j++)
                                SA_WR(SA_C_ADDR(i, j), (uint32_t)bias[n0 + j]);
                    } else {
                        flags |= SA_CTRL_ACC_ZERO;
                    }
                }
                if (last && rq != NULL)
                    flags |= SA_CTRL_RQ;

                run(rows, flags);
                k0 += kv;
            } while (!last);

            if (c != NULL) {
                for (i = 0; i < rows; i++) {
                    int32_t *dst = c + (r0 + i) * ldc + n0;
                    for (j = 0; j < nv; j++)
                        dst[j] = (int32_t)SA_RD(SA_C_ADDR(i, j));
                }
            }
            if (rq != NULL && q != NULL) {
                for (i = 0; i < rows; i++) {
                    int8_t *dst = q + (r0 + i) * ldq + n0;
                    for (j = 0; j < nv; j += 4) {
                        uint32_t word = SA_RD(SA_Q_ADDR(i, j / 4));
                        size_t t;
                        for (t = 0; t < 4 && j + t < nv; t++)
                            dst[j + t] = (int8_t)(uint8_t)(word >> (8u * (unsigned)t));
                    }
                }
            }
        }
    }
}

/*
 * gemm_i8_accel_dma: the GEMM as a sequence of runs, one per block of
 * up to `rows` rows of A (a chunk) and ACCEL_DIM output columns (a column
 * block), each run doing the whole K reduction. Run j uses half j % 2 of
 * the W and C/Q buffers and its chunk's half of A. While run j computes,
 * the CPU has the DMA engine drain run j - 1's results and load run j + 1's
 * weights (and bias, and its A chunk when the chunk changes) into the
 * other halves.
 */
typedef struct {
    size_t m, n, k, kt, rows, nb;
    const int8_t *a;
    size_t lda;
    const int8_t *b;
    size_t ldb;
    const int32_t *bias;
    int32_t *c;
    size_t ldc;
    const requant_params *rq;
    int8_t *q;
    size_t ldq;
    int q_dma;
    const conv2d_params *conv;  /* A is the im2col of in, gathered by DMA */
    const int8_t *in;
} dma_gemm;

#define SA_ROW_BYTES (SA_A_STRIDE * 4u)

static size_t run_r0(const dma_gemm *g, size_t j)
{
    return (j / g->nb) * g->rows;
}

static size_t run_rows(const dma_gemm *g, size_t j)
{
    size_t r0 = run_r0(g, j);
    return (g->m - r0 < g->rows) ? g->m - r0 : g->rows;
}

static size_t run_n0(const dma_gemm *g, size_t j)
{
    return (j % g->nb) * ACCEL_DIM;
}

static size_t run_nv(const dma_gemm *g, size_t j)
{
    size_t n0 = run_n0(g, j);
    return (g->n - n0 < ACCEL_DIM) ? g->n - n0 : ACCEL_DIM;
}

/* First A unit, weight tile and C row of run j. */
static uint32_t run_a_base(const dma_gemm *g, size_t j)
{
    return (uint32_t)(((j / g->nb) & 1u) * accel_a_half);
}

static uint32_t run_w_base(size_t j)
{
    return (uint32_t)((j & 1u) * accel_w_half);
}

static uint32_t run_c_base(size_t j)
{
    return (uint32_t)((j & 1u) * accel_c_half);
}

/* Load the operands of run j into its halves. */
static void dma_prepare(const dma_gemm *g, size_t j)
{
    size_t r0 = run_r0(g, j), rows = run_rows(g, j), n0 = run_n0(g, j), nv = run_nv(g, j);
    uint32_t c_base = run_c_base(j);

    if (g->k != 0) {
        /* A rows, whole K, once per chunk: unit (row * kt + pass). */
        if (j % g->nb == 0) {
            if (g->conv != NULL)
                sa_dma_im2col(SA_A_ADDR(run_a_base(g, j), 0), g->kt * SA_ROW_BYTES,
                              g->conv, g->in, r0, rows);
            else
                sa_dma_to_accel(SA_A_ADDR(run_a_base(g, j), 0), g->kt * SA_ROW_BYTES,
                                g->a + r0 * g->lda, g->lda, g->k, rows);
        }
        /* Weights: row k of B's column block is W row k from the tile base. */
        sa_dma_to_accel(SA_W_ADDR(run_w_base(j) * ACCEL_DIM, 0), SA_ROW_BYTES,
                        g->b + n0, g->ldb, nv, g->k);
    }
    if (g->bias != NULL)
        sa_dma_to_accel(SA_C_ADDR(c_base, 0), SA_C_STRIDE * 4u, g->bias + n0, 0,
                        nv * sizeof(int32_t), rows);
}

static void dma_start_run(const dma_gemm *g, size_t j)
{
    uint32_t flags = 0;

    set_reg(R_A_BASE, run_a_base(g, j));
    set_reg(R_W_BASE, run_w_base(j));
    set_reg(R_C_BASE, run_c_base(j));
    if (g->bias == NULL)
        flags |= SA_CTRL_ACC_ZERO;
    if (g->rq != NULL)
        flags |= SA_CTRL_RQ;
    start_run(run_rows(g, j), flags);
}

/* Copy the results of run j out of its halves. */
static void dma_finish(const dma_gemm *g, size_t j)
{
    size_t r0 = run_r0(g, j), rows = run_rows(g, j), n0 = run_n0(g, j), nv = run_nv(g, j);
    uint32_t c_base = run_c_base(j);
    size_t i, t;

    if (g->c != NULL)
        sa_dma_from_accel(g->c + r0 * g->ldc + n0, g->ldc * sizeof(int32_t),
                          SA_C_ADDR(c_base, 0), SA_C_STRIDE * 4u, nv * sizeof(int32_t), rows);
    if (g->rq != NULL && g->q != NULL) {
        int8_t *dst = g->q + r0 * g->ldq + n0;
        if (g->q_dma) {
            sa_dma_from_accel(dst, g->ldq, SA_Q_ADDR(c_base, 0), SA_ROW_BYTES, nv, rows);
        } else {
            for (i = 0; i < rows; i++, dst += g->ldq)
                for (t = 0; t < nv; t++) {
                    uint32_t word = SA_RD(SA_Q_ADDR(c_base + i, t / 4));
                    dst[t] = (int8_t)(uint8_t)(word >> (8u * (unsigned)(t % 4)));
                }
        }
    }
}

/* Rows per chunk for a reduction of k, or 0 if it does not fit the buffers. */
static size_t dma_chunk_rows(size_t k, size_t *kt)
{
    size_t rows;

    *kt = (k + ACCEL_DIM - 1) / ACCEL_DIM;
    if (*kt == 0)
        *kt = 1;
    rows = accel_a_half / *kt;
    if (rows > accel_c_half)
        rows = accel_c_half;
    if (ACCEL_DIM % 4 != 0 || *kt > accel_w_half)
        return 0;
    return rows;
}

/* Run the GEMM set up in g (all fields but nb and q_dma). */
static void dma_gemm_run(dma_gemm *g)
{
    size_t j, runs;

    g->nb = (g->n + ACCEL_DIM - 1) / ACCEL_DIM;
    /* Q rows go out by DMA if every row starts on a word boundary. */
    g->q_dma = g->q != NULL && ((SA_EXT_ADDR(g->q) | (uint32_t)g->ldq) & 3u) == 0;

    if (g->rq != NULL) {
        SA_WR(SA_REG_RQ_MULT, (uint32_t)g->rq->multiplier);
        SA_WR(SA_REG_RQ_SHIFT, g->rq->shift);
        SA_WR(SA_REG_RQ_ZP, (uint32_t)g->rq->zero_point);
        SA_WR(SA_REG_RQ_RELU, g->rq->relu ? 1u : 0u);
    }
    set_reg(R_K, (uint32_t)g->k);
    set_reg(R_A_RSTRIDE, (uint32_t)g->kt);

    runs = ((g->m + g->rows - 1) / g->rows) * g->nb;
    dma_prepare(g, 0);
    for (j = 0; j < runs; j++) {
        dma_start_run(g, j);
        if (j > 0)
            dma_finish(g, j - 1);
        if (j + 1 < runs)
            dma_prepare(g, j + 1);
        wait_run();
    }
    dma_finish(g, runs - 1);
}

void gemm_i8_accel_dma(size_t m, size_t n, size_t k,
                       const int8_t *a, size_t lda,
                       const int8_t *b, size_t ldb,
                       const int32_t *bias,
                       int32_t *c, size_t ldc,
                       const requant_params *rq, int8_t *q, size_t ldq)
{
    dma_gemm g;

    g.rows = dma_chunk_rows(k, &g.kt);
    if (g.rows == 0) {
        gemm_i8_accel(m, n, k, a, lda, b, ldb, bias, c, ldc, rq, q, ldq);
        return;
    }
    if (m == 0 || n == 0)
        return;

    g.m = m;
    g.n = n;
    g.k = k;
    g.a = a;
    g.lda = lda;
    g.b = b;
    g.ldb = ldb;
    g.bias = bias;
    g.c = c;
    g.ldc = ldc;
    g.rq = rq;
    g.q = q;
    g.ldq = ldq;
    g.conv = NULL;
    g.in = NULL;
    dma_gemm_run(&g);
}

int conv2d_i8_accel_dma(const conv2d_params *p, const int8_t *in, const int8_t *w,
                        const int32_t *bias, int8_t *col, int32_t *out,
                        const requant_params *rq, int8_t *q)
{
    size_t m = im2col_rows(p), k = im2col_cols(p), n = p->out_c;
    dma_gemm g;

    g.rows = dma_chunk_rows(k, &g.kt);
    if (!im2col_fits(p) || g.rows == 0) {
        if (col == NULL)
            return -1;
        im2col_hwc_i8(p, in, col);
        gemm_i8_accel_dma(m, n, k, col, k, w, n, bias, out, n, rq, q, n);
        return 0;
    }
    if (m == 0 || n == 0)
        return 0;

    g.m = m;
    g.n = n;
    g.k = k;
    g.a = NULL;
    g.lda = 0;
    g.b = w;
    g.ldb = n;
    g.bias = bias;
    g.c = out;
    g.ldc = n;
    g.rq = rq;
    g.q = q;
    g.ldq = n;
    g.conv = p;
    g.in = in;
    dma_gemm_run(&g);
    return 0;
}
