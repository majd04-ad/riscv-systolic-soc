/*
 * Driver for the memory-mapped systolic array accelerator (rtl/soc/sa_accel.sv).
 *
 * The accelerator holds weight tiles (W), INT8 activations (A), INT32
 * partial sums (C) and INT8 results (Q) in on-chip buffers. One run streams
 * ROWS rows through the ACCEL_DIM x ACCEL_DIM array for a reduction of
 * length K, in ceil(K / ACCEL_DIM) passes, and updates C in place:
 *
 *   C[i][j] = acc[i][j] + sum_k A[i][k] * W[k][j],   acc = C, or 0 with ACC_ZERO
 *
 * optionally requantizing the result into Q. A DMA engine moves operands
 * and results between system memory and the buffers, and every buffer is
 * split into two halves so that the DMA engine can fill and drain one half
 * while a run uses the other. Three ways to use it:
 *
 *   gemm_tile_accel     a gemm_tile_fn, a drop-in for gemm_tile_sw in
 *                       gemm_i8_i32_tiled and conv2d_im2col_i8_i32. Each
 *                       call sends the tile, the rows of A and the current
 *                       C values with CPU stores, runs, and reads C back.
 *   gemm_i8_accel       a whole GEMM, the CPU moving the data, that keeps
 *                       each C block in the accelerator across all K
 *                       blocks, with optional bias and INT8 requantization.
 *   gemm_i8_accel_dma   the same GEMM with the DMA engine moving the data
 *                       and the whole K reduction in one run: each block of
 *                       A rows is fetched once and reused for every output
 *                       column block, and the next block's operands load
 *                       while the current one computes.
 *
 * Call sa_accel_init() once before any of them.
 *
 * MMIO goes through SA_RD / SA_WR. They are volatile accesses at
 * SA_ACCEL_BASE, unless SA_ACCEL_MMIO_HOOKS is defined, in which case they
 * call sa_mmio_read / sa_mmio_write and the DMA engine's memory addresses
 * come from sa_mmio_ext_addr (all provided by a simulation testbench).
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
#define SA_REG_INFO2    0x028u
#define SA_REG_K        0x02Cu
#define SA_REG_A_BASE   0x030u
#define SA_REG_A_RSTRIDE 0x034u
#define SA_REG_W_BASE   0x038u
#define SA_REG_C_BASE   0x03Cu
#define SA_REG_IRQ_EN   0x040u
#define SA_REG_BUSY_CYC 0x044u
#define SA_REG_DMA_CTRL 0x050u
#define SA_REG_DMA_EXT  0x054u
#define SA_REG_DMA_LOC  0x058u
#define SA_REG_DMA_BYTES 0x05Cu
#define SA_REG_DMA_ROWS 0x060u
#define SA_REG_DMA_EXT_STRIDE 0x064u
#define SA_REG_DMA_LOC_STRIDE 0x068u

#define SA_W_OFF        0x0400u
#define SA_Q_OFF        0x2000u
#define SA_A_OFF        0x4000u
#define SA_C_OFF        0x8000u

#define SA_ID_VALUE     0x53410002u

#define SA_CTRL_START    (1u << 0)
#define SA_CTRL_RQ       (1u << 1)
#define SA_CTRL_ACC_ZERO (1u << 2)

#define SA_STATUS_BUSY     (1u << 0)
#define SA_STATUS_DONE     (1u << 1)
#define SA_STATUS_ERR      (1u << 2)
#define SA_STATUS_DMA_BUSY (1u << 8)
#define SA_STATUS_DMA_DONE (1u << 9)
#define SA_STATUS_DMA_ERR  (1u << 10)

#define SA_IRQ_RUN      (1u << 0)
#define SA_IRQ_DMA      (1u << 1)

#define SA_DMA_START    (1u << 0)
#define SA_DMA_TO_MEM   (1u << 1)

/* Smallest power of two >= x, for x <= 64. */
#define SA_POW2_CEIL(x) ((x) <= 1 ? 1u : (x) <= 2 ? 2u : (x) <= 4 ? 4u : \
                         (x) <= 8 ? 8u : (x) <= 16 ? 16u : (x) <= 32 ? 32u : 64u)

/* Words per A / W row, and the row strides of the A and C windows in words. */
#define SA_A_WORDS      ((ACCEL_DIM + 3) / 4)
#define SA_A_STRIDE     SA_POW2_CEIL(SA_A_WORDS)
#define SA_C_STRIDE     SA_POW2_CEIL(ACCEL_DIM)

/*
 * Buffer addresses. W row r is K index r % ACCEL_DIM of tile r / ACCEL_DIM
 * (so rows 0..ACCEL_DIM-1 are tile 0); A unit u is ACCEL_DIM INT8 values,
 * one pass's share of a row; C row i lane j; Q row i.
 */
#define SA_W_ADDR(r, b) (SA_W_OFF + ((uint32_t)(r) * SA_A_STRIDE + (uint32_t)(b)) * 4u)
#define SA_A_ADDR(u, b) (SA_A_OFF + ((uint32_t)(u) * SA_A_STRIDE + (uint32_t)(b)) * 4u)
#define SA_C_ADDR(i, j) (SA_C_OFF + ((uint32_t)(i) * SA_C_STRIDE + (uint32_t)(j)) * 4u)
#define SA_Q_ADDR(i, b) (SA_Q_OFF + ((uint32_t)(i) * SA_A_STRIDE + (uint32_t)(b)) * 4u)

#ifdef SA_ACCEL_MMIO_HOOKS
uint32_t sa_mmio_read(uint32_t off);
void sa_mmio_write(uint32_t off, uint32_t value);
uint32_t sa_mmio_ext_addr(const void *p);
#define SA_RD(off)    sa_mmio_read(off)
#define SA_WR(off, v) sa_mmio_write((off), (v))
#define SA_EXT_ADDR(p) sa_mmio_ext_addr(p)
#else
#define SA_RD(off)    (*(volatile uint32_t *)(uintptr_t)(SA_ACCEL_BASE + (off)))
#define SA_WR(off, v) (*(volatile uint32_t *)(uintptr_t)(SA_ACCEL_BASE + (off)) = (v))
#define SA_EXT_ADDR(p) ((uint32_t)(uintptr_t)(p))
#endif

/*
 * Check the ID and that the hardware array size matches ACCEL_DIM, read
 * the buffer sizes and set the run registers to their defaults. Returns 0
 * on success, -1 if no accelerator answers, -2 on a size mismatch.
 */
int sa_accel_init(void);

/* Rows per run (half the C buffer), valid after sa_accel_init. */
size_t sa_accel_depth(void);

/* Cycles the last run took inside the accelerator. */
uint32_t sa_accel_last_cycles(void);

/*
 * Cycles any run was in progress since the last sa_accel_busy_clear(),
 * to measure how busy the array was over a whole computation.
 */
uint32_t sa_accel_busy_cycles(void);
void sa_accel_busy_clear(void);

/*
 * One DMA transfer of rows rows of bytes bytes, started and waited for.
 * loc is an offset in the accelerator window (SA_A_ADDR(...) etc.), word
 * aligned, as is loc_stride. sa_dma_to_accel reads rows at any byte
 * alignment; sa_dma_from_accel needs word-aligned dst and dst_stride and
 * writes exactly bytes bytes per row. A stride of 0 repeats a row.
 * Return 0, or -1 if the engine reported an error.
 */
int sa_dma_to_accel(uint32_t loc, size_t loc_stride, const void *src, size_t src_stride,
                    size_t bytes, size_t rows);
int sa_dma_from_accel(void *dst, size_t dst_stride, uint32_t loc, size_t loc_stride,
                      size_t bytes, size_t rows);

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

/*
 * gemm_i8_accel with the DMA engine moving the data: same arguments and
 * results. Falls back to gemm_i8_accel if the reduction does not fit the
 * buffers (more than half the weight tiles, or not one A row per half).
 * Needs ACCEL_DIM to be a multiple of 4.
 */
void gemm_i8_accel_dma(size_t m, size_t n, size_t k,
                       const int8_t *a, size_t lda,
                       const int8_t *b, size_t ldb,
                       const int32_t *bias,
                       int32_t *c, size_t ldc,
                       const requant_params *rq, int8_t *q, size_t ldq);

#endif /* SA_ACCEL_H */
