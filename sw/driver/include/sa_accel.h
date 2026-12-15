/*
 * Driver for the memory-mapped systolic array accelerator (rtl/soc/sa_accel.sv).
 *
 * The accelerator holds one ACCEL_DIM x ACCEL_DIM weight tile and two row
 * buffers of DEPTH rows: A (ACCEL_DIM INT8 inputs per row) and C
 * (ACCEL_DIM INT32 partial sums per row). One run streams ROWS rows of A
 * through the array and updates C in place:
 *
 *   C[i][j] = acc[i][j] + sum_p A[i][p] * W[p][j],   acc = C, or 0 with ACC_ZERO
 *
 * The CPU moves all data over the bus (no DMA yet). Two ways to use it:
 *
 *   gemm_tile_accel   a gemm_tile_fn, a drop-in for gemm_tile_sw in
 *                     gemm_i8_i32_tiled and conv2d_im2col_i8_i32. Each call
 *                     sends the tile, the rows of A and the current C
 *                     values, runs, and reads C back.
 *   gemm_i8_accel     a whole GEMM that keeps each C block in the
 *                     accelerator across all K blocks, so C crosses the
 *                     bus once instead of twice per K block, with optional
 *                     bias and INT8 requantization on the way out.
 *
 * Call sa_accel_init() once before either.
 *
 * MMIO goes through SA_RD / SA_WR. They are volatile accesses at
 * SA_ACCEL_BASE, unless SA_ACCEL_MMIO_HOOKS is defined, in which case they
 * call sa_mmio_read / sa_mmio_write (provided by a simulation testbench).
 */
#ifndef SA_ACCEL_H
#define SA_ACCEL_H

#include <stddef.h>
#include <stdint.h>

#include "accel_config.h"
#include "gemm.h"
#include "requant.h"

#ifndef SA_ACCEL_BASE
#define SA_ACCEL_BASE 0x40000u
#endif

/* Register offsets */
#define SA_REG_ID       0x000u
#define SA_REG_INFO     0x004u
#define SA_REG_CTRL     0x008u
#define SA_REG_STATUS   0x00Cu
#define SA_REG_ROWS     0x010u
#define SA_REG_RQ_MULT  0x014u
#define SA_REG_RQ_SHIFT 0x018u
#define SA_REG_RQ_ZP    0x01Cu
#define SA_REG_RQ_RELU  0x020u
#define SA_REG_CYCLES   0x024u

#define SA_W_OFF        0x0400u
#define SA_A_OFF        0x4000u
#define SA_C_OFF        0x8000u

#define SA_ID_VALUE     0x53410001u

#define SA_CTRL_START    (1u << 0)
#define SA_CTRL_RQ       (1u << 1)
#define SA_CTRL_ACC_ZERO (1u << 2)

#define SA_STATUS_BUSY  (1u << 0)
#define SA_STATUS_DONE  (1u << 1)

/* Smallest power of two >= x, for x <= 64. */
#define SA_POW2_CEIL(x) ((x) <= 1 ? 1u : (x) <= 2 ? 2u : (x) <= 4 ? 4u : \
                         (x) <= 8 ? 8u : (x) <= 16 ? 16u : (x) <= 32 ? 32u : 64u)

/* Words per A / W row, and the row strides of the A and C windows in words. */
#define SA_A_WORDS      ((ACCEL_DIM + 3) / 4)
#define SA_A_STRIDE     SA_POW2_CEIL(SA_A_WORDS)
#define SA_C_STRIDE     SA_POW2_CEIL(ACCEL_DIM)

#define SA_W_ADDR(p, b) (SA_W_OFF + ((uint32_t)(p) * SA_A_STRIDE + (uint32_t)(b)) * 4u)
#define SA_A_ADDR(i, b) (SA_A_OFF + ((uint32_t)(i) * SA_A_STRIDE + (uint32_t)(b)) * 4u)
#define SA_C_ADDR(i, j) (SA_C_OFF + ((uint32_t)(i) * SA_C_STRIDE + (uint32_t)(j)) * 4u)

#ifdef SA_ACCEL_MMIO_HOOKS
uint32_t sa_mmio_read(uint32_t off);
void sa_mmio_write(uint32_t off, uint32_t value);
#define SA_RD(off)    sa_mmio_read(off)
#define SA_WR(off, v) sa_mmio_write((off), (v))
#else
#define SA_RD(off)    (*(volatile uint32_t *)(uintptr_t)(SA_ACCEL_BASE + (off)))
#define SA_WR(off, v) (*(volatile uint32_t *)(uintptr_t)(SA_ACCEL_BASE + (off)) = (v))
#endif

/*
 * Check the ID and that the hardware array size matches ACCEL_DIM, and
 * read the buffer depth. Returns 0 on success, -1 if no accelerator
 * answers, -2 on a size mismatch.
 */
int sa_accel_init(void);

/* Rows per run (the buffer depth), valid after sa_accel_init. */
size_t sa_accel_depth(void);

/* Cycles the last run took inside the accelerator. */
uint32_t sa_accel_last_cycles(void);

/* gemm_tile_fn running one tile pass on the accelerator. */
void gemm_tile_accel(const int8_t w[ACCEL_DIM][ACCEL_DIM],
                     const int8_t *a, size_t lda,
                     int32_t *c, size_t ldc,
                     size_t m, size_t kv, size_t nv);

/*
 * C (M x N) = A (M x K) * B (K x N) + bias, on the accelerator.
 *
 * bias holds n INT32 values added to every row, or is NULL for none.
 * c receives the INT32 result (ldc stride) and may be NULL.
 * If rq is not NULL, q (ldq stride) receives the result requantized to
 * INT8 by the hardware, bit-exact with requant_i32_to_i8.
 */
void gemm_i8_accel(size_t m, size_t n, size_t k,
                   const int8_t *a, size_t lda,
                   const int8_t *b, size_t ldb,
                   const int32_t *bias,
                   int32_t *c, size_t ldc,
                   const requant_params *rq, int8_t *q, size_t ldq);

#endif /* SA_ACCEL_H */
