# Accelerator with im2col in the DMA engine

The same GEMM and convolution cases as the [CPU-only baseline](cpu_baseline.md),
the [first MMIO version](accel_mmio.md) and the [DMA version](accel_dma.md)
(PR #6), on the project SoC with the DMA engine's im2col mode
(see [`docs/soc/accelerator.md`](../soc/accelerator.md#im2col-gather-dma_ctrlim2col)).

- **Program:** [`sw/apps/bench_accel`](../../sw/apps/bench_accel), same
  cases, seed (418) and data as `bench_cpu`.
- **Platform:** `soc_top` in Verilator 5.020: Ibex v2.1.0, 1 MB single-cycle
  SRAM, `sa_accel` with N = 4, DEPTH 512, A_DEPTH 4096, W_TILES 128.
- **Compiler:** GCC 13.2, `-march=rv32imc_zicsr -O2`, as before.
- **Check:** every INT32 result (16 GEMM, 30 convolution) and the 5 patch
  matrices gathered by the DMA engine hash to the bench_cpu host reference
  (51 outputs); the INT8 outputs of the hardware requantization (rq, dmarq,
  hwrq) are checked on target against `requant_i32_to_i8` of the CPU
  result. All matched.

New variants for the layers: **conv2d_i8_accel_dma** is the whole layer
with the DMA engine gathering the patch rows (no im2col on the CPU),
**with HW requant** the same with INT8 output, **DMA gather** the im2col
transfers alone for the whole patch matrix (a half of A at a time, only the
transfers timed). *im2col + gemm_i8_accel_dma* is the PR #6 way (CPU im2col,
then the DMA GEMM) rerun on this build; *im2col share* is the CPU im2col's
share of it. *vs previous* compares with the PR #6 log
([`accel_dma_small.txt`](accel_dma_small.txt)): its gemm_i8_accel_dma for the
GEMMs, its CPU im2col + gemm_i8_accel_dma for the layers. **busy** is the
share of the time a run was in progress, **MAC util.** is MACs / (16 x
cycles). CPU numbers are the published baseline.

## Ibex `small`

| GEMM (M x N x K) | MACs | CPU cycles | tile kernel | speedup | gemm_i8_accel | speedup | busy | gemm_i8_accel_dma | speedup | vs previous | cycles/MAC | busy | MAC util. | DMA + HW requant | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 x 8 x 8 | 512 | 7,345 | 6,076 | 1.2x | 2,266 | 3.2x | 4% | 1,727 | 4.3x | 0.9x | 3.373 | 4% | 2% | 1,682 | 4.4x |
| 16 x 16 x 16 | 4,096 | 55,737 | 36,704 | 1.5x | 9,434 | 5.9x | 5% | 3,227 | 17.3x | 1.0x | 0.788 | 11% | 8% | 3,009 | 18.5x |
| 32 x 32 x 32 | 32,768 | 435,529 | 249,594 | 1.7x | 47,626 | 9.1x | 6% | 6,794 | 64.1x | 1.0x | 0.207 | 35% | 30% | 5,972 | 72.9x |
| 64 x 64 x 64 | 262,144 | 3,445,353 | 1,824,128 | 1.9x | 277,610 | 12.4x | 7% | 21,520 | 160.1x | 1.0x | 0.082 | 82% | 76% | 21,348 | 161.4x |

| Layer | MACs | CPU total | im2col + gemm_i8_accel_dma | speedup | im2col share | conv2d_i8_accel_dma | speedup | vs previous | busy | MAC util. | with HW requant | speedup | CPU im2col | DMA gather | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16x3_3x3_c8 | 55,296 | 929,019 | 200,762 | 4.6x | 96% | 9,084 | 102.3x | 22.1x | 40% | 38% | 8,358 | 111.2x | 189,389 | 3,078 | 61.5x |
| 16x16x8_3x3_c16 | 294,912 | 4,224,679 | 391,189 | 10.8x | 93% | 26,662 | 158.5x | 14.7x | 73% | 69% | 25,758 | 164.0x | 351,609 | 6,195 | 56.8x |
| 32x32x3_3x3_c16 | 442,368 | 6,668,587 | 816,750 | 8.2x | 95% | 44,627 | 149.4x | 18.3x | 66% | 62% | 41,559 | 160.5x | 761,085 | 12,259 | 62.1x |
| 8x8x16_3x3_c32 | 294,912 | 4,005,903 | 187,601 | 21.4x | 85% | 28,249 | 141.8x | 6.6x | 74% | 65% | 27,862 | 143.8x | 152,993 | 3,267 | 46.8x |
| 16x16x16_3x3_c32_s2 | 294,912 | 4,005,758 | 188,176 | 21.3x | 85% | 28,249 | 141.8x | 6.6x | 74% | 65% | 27,862 | 143.8x | 152,848 | 3,265 | 46.8x |

## Ibex `maxperf`

| GEMM (M x N x K) | MACs | CPU cycles | tile kernel | speedup | gemm_i8_accel | speedup | busy | gemm_i8_accel_dma | speedup | vs previous | cycles/MAC | busy | MAC util. | DMA + HW requant | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 x 8 x 8 | 512 | 4,712 | 4,518 | 1.0x | 1,698 | 2.8x | 5% | 1,417 | 3.3x | 1.0x | 2.768 | 5% | 2% | 1,371 | 3.4x |
| 16 x 16 x 16 | 4,096 | 34,992 | 27,149 | 1.3x | 7,060 | 5.0x | 7% | 2,682 | 13.0x | 1.0x | 0.655 | 13% | 10% | 2,494 | 14.0x |
| 32 x 32 x 32 | 32,768 | 270,656 | 183,749 | 1.5x | 35,288 | 7.7x | 8% | 5,909 | 45.8x | 1.0x | 0.180 | 40% | 35% | 5,167 | 52.4x |
| 64 x 64 x 64 | 262,144 | 2,130,528 | 1,341,104 | 1.6x | 205,632 | 10.4x | 10% | 21,006 | 101.4x | 1.0x | 0.080 | 84% | 78% | 20,797 | 102.4x |

| Layer | MACs | CPU total | im2col + gemm_i8_accel_dma | speedup | im2col share | conv2d_i8_accel_dma | speedup | vs previous | busy | MAC util. | with HW requant | speedup | CPU im2col | DMA gather | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16x3_3x3_c8 | 55,296 | 609,452 | 159,504 | 3.8x | 95% | 8,778 | 69.4x | 18.2x | 42% | 39% | 8,036 | 75.8x | 148,362 | 3,009 | 49.3x |
| 16x16x8_3x3_c16 | 294,912 | 2,681,004 | 325,400 | 8.2x | 92% | 25,747 | 104.1x | 12.6x | 75% | 72% | 25,027 | 107.1x | 286,602 | 6,000 | 47.8x |
| 32x32x3_3x3_c16 | 442,368 | 4,275,372 | 650,927 | 6.6x | 94% | 43,565 | 98.1x | 14.9x | 67% | 63% | 40,508 | 105.5x | 596,106 | 12,012 | 49.6x |
| 8x8x16_3x3_c32 | 294,912 | 2,502,956 | 160,128 | 15.6x | 84% | 27,018 | 92.6x | 5.9x | 77% | 68% | 26,653 | 93.9x | 126,666 | 3,138 | 40.4x |
| 16x16x16_3x3_c32_s2 | 294,912 | 2,503,279 | 161,171 | 15.5x | 84% | 27,018 | 92.7x | 6.0x | 77% | 68% | 26,653 | 93.9x | 126,989 | 3,137 | 40.5x |

## What the numbers say

- **A whole convolution layer is now 102x to 159x faster than the CPU,
  and 6.6x to 22x faster than PR #6** (Ibex small). im2col was 85 to 96%
  of a layer's time with the CPU doing it; now the CPU does none, and the
  layer takes only 1.1x to 1.2x the time of its GEMM alone (for example
  9,084 against 7,735 cycles for 16x16x3, 26,662 against 25,153 for
  16x16x8).
- **The gather itself is 47x to 62x faster than the CPU im2col** (3,078
  against 189,389 cycles for the 16x16x3 layer) and is hidden behind the
  array: each chunk's patch rows are gathered while the previous chunk
  computes. What remains visible is the first chunk's gather, before the
  array has anything to do, and the CPU programming the transfers.
- **The in_c = 3 layers gain the most** (22x and 18x over PR #6): their
  K = 27 patch rows and 9-byte kernel rows are neither word aligned nor a
  multiple of 4, which made the CPU im2col slow; the engine's byte packer
  handles them at the same rate as any other.
- **Array utilization** in the layers is 62 to 69% of peak MACs for the
  larger layers; 16x16x3 with only 8 output channels (2 column blocks per
  chunk) stays at 38%, its gather and the first load are a larger share.
- **GEMMs are unchanged in hardware;** the GEMM driver path is 1.4 to 6%
  slower than PR #6 in cycles (64^3: 21,520 against 21,230) although it
  runs fewer instructions (10,688 against 11,172). The cycle-accurate
  `sim/accel` testbench gives the same cycles and bus accesses for the
  64^3 GEMM before and after this change (20,400), so the difference is
  CPU-side: the code layout of this binary (see the CPU baseline notes on
  alignment).
- **`maxperf`** gives nearly the same accelerator cycles, so against its
  faster CPU the layers are 69x to 104x.

Same caveats as before: single-cycle SRAM and bus, accelerator clocked with
the CPU.

## Reproducing

```sh
make -C sim/soc CONFIG=small
make -C sw/apps/bench_accel run CONFIG=small \
    SIM=$PWD/sim/soc/build/small-n4-d512/sim-verilator/Vsoc_top
python3 sw/apps/bench_accel/compare.py \
    sw/apps/bench_cpu/build/host/dim4/bench.log \
    docs/benchmarks/accel_im2col_small.txt docs/benchmarks/cpu_baseline_small.txt \
    --prev docs/benchmarks/accel_dma_small.txt
```

Use `maxperf` for the other configuration. Raw logs:
[`accel_im2col_small.txt`](accel_im2col_small.txt),
[`accel_im2col_maxperf.txt`](accel_im2col_maxperf.txt).
