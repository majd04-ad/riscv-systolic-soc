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

static size_t accel_depth;

int sa_accel_init(void)
{
    uint32_t info;

    if (SA_RD(SA_REG_ID) != SA_ID_VALUE)
        return -1;
    info = SA_RD(SA_REG_INFO);
    if ((info & 0xffu) != ACCEL_DIM)
        return -2;
    accel_depth = (size_t)(info >> 16);
    return accel_depth ? 0 : -1;
}

size_t sa_accel_depth(void)
{
    return accel_depth;
}

uint32_t sa_accel_last_cycles(void)
{
    return SA_RD(SA_REG_CYCLES);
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

static void run(size_t rows, uint32_t flags)
{
    SA_WR(SA_REG_ROWS, (uint32_t)rows);
    SA_WR(SA_REG_CTRL, SA_CTRL_START | flags);
    while (SA_RD(SA_REG_STATUS) & SA_STATUS_BUSY)
        ;
}

void gemm_tile_accel(const int8_t w[ACCEL_DIM][ACCEL_DIM],
                     const int8_t *a, size_t lda,
                     int32_t *c, size_t ldc,
                     size_t m, size_t kv, size_t nv)
{
    size_t r0, rows, i, j;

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
                    /* With RQ the INT8 results overwrite the A rows. */
                    for (j = 0; j < nv; j += 4) {
                        uint32_t word = SA_RD(SA_A_ADDR(i, j / 4));
                        size_t t;
                        for (t = 0; t < 4 && j + t < nv; t++)
                            dst[j + t] = (int8_t)(uint8_t)(word >> (8u * (unsigned)t));
                    }
                }
            }
        }
    }
}
