# Accelerator over MMIO: GEMM and im2col convolution on Ibex + 4x4 array

First end-to-end run of the accelerator: the same GEMM and convolution
cases as the [CPU-only baseline](cpu_baseline.md), on the project SoC
(Ibex Simple System + `sa_accel`, see [`docs/soc/accelerator.md`](../soc/accelerator.md)),
with the CPU moving all data over the bus. No DMA yet.

- **Program:** [`sw/apps/bench_accel`](../../sw/apps/bench_accel), same
  cases, seed (418) and data as `bench_cpu`.
- **Platform:** `soc_top` in Verilator 5.020: Ibex v2.1.0, 1 MB single-cycle
  SRAM, `sa_accel` with N = 4 and 256-row buffers on the same bus. Ibex
  configurations `small` and `maxperf` as in the baseline.
- **Compiler:** GCC 13.2, `-march=rv32imc_zicsr -O2`, as in the baseline.
- **Check:** every INT32 result (12 GEMM, 20 convolution) hashes to the
  bench_cpu host reference, for both configurations. The INT8 outputs of
  the hardware requantization are checked on target against
  `requant_i32_to_i8` of the CPU result. All matched.

Three ways to run the GEMM on the accelerator:

| Variant | What it is |
| --- | --- |
| tile kernel | `gemm_i8_i32_tiled` / `conv2d_im2col_i8_i32` from `sw/lib`, unchanged, with `gemm_tile_accel` as the tile callback. Every K block sends A and C and reads C back. |
| `gemm_i8_accel` | Whole GEMM in the driver, same tile order, but each C block stays in the accelerator across all K blocks and is read once. |
| with HW requant | `gemm_i8_accel` with requantization in hardware on the last K block; reads back only the INT8 result. |

Speedups are against the published baseline numbers
([`cpu_baseline_small.txt`](cpu_baseline_small.txt),
[`cpu_baseline_maxperf.txt`](cpu_baseline_maxperf.txt)). The benchmark
also runs the CPU GEMM itself, with identical instructions, but there its
inner loop happens to start at an address that is not word aligned
(`0x1002be` instead of `0x1002b8`), which costs exactly one extra fetch
cycle per MAC (3,707,496 vs 3,445,353 cycles at 64^3). Using the faster
baseline keeps the speedups conservative.

## GEMM

**small**

| GEMM (M x N x K) | MACs | CPU cycles | tile kernel cycles | speedup | gemm_i8_accel cycles | speedup | cycles/MAC | with HW requant | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 x 8 x 8 | 512 | 7,345 | 5,894 | 1.2x | 2,231 | 3.3x | 4.36 | 2,399 | 3.1x |
| 16 x 16 x 16 | 4,096 | 55,737 | 36,102 | 1.5x | 9,419 | 5.9x | 2.30 | 9,991 | 5.6x |
| 32 x 32 x 32 | 32,768 | 435,529 | 248,294 | 1.8x | 47,859 | 9.1x | 1.46 | 49,951 | 8.7x |
| 64 x 64 x 64 | 262,144 | 3,445,353 | 1,827,174 | 1.9x | 278,115 | 12.4x | 1.06 | 286,487 | 12.0x |

**maxperf**

| GEMM (M x N x K) | MACs | CPU cycles | tile kernel cycles | speedup | gemm_i8_accel cycles | speedup | cycles/MAC | with HW requant | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 x 8 x 8 | 512 | 4,712 | 4,367 | 1.1x | 1,689 | 2.8x | 3.30 | 1,873 | 2.5x |
| 16 x 16 x 16 | 4,096 | 34,992 | 26,667 | 1.3x | 7,111 | 4.9x | 1.74 | 7,809 | 4.5x |
| 32 x 32 x 32 | 32,768 | 270,656 | 182,899 | 1.5x | 35,739 | 7.6x | 1.09 | 38,353 | 7.1x |
| 64 x 64 x 64 | 262,144 | 2,130,528 | 1,345,955 | 1.6x | 206,179 | 10.3x | 0.79 | 216,609 | 9.8x |

## Convolution (im2col on the CPU, GEMM on the array)

"conv2d_im2col + tile kernel" is the whole library call, im2col included.
"im2col + gemm_i8_accel" is the CPU im2col followed by `gemm_i8_accel`.
"im2col share" is the im2col part of the latter.

**small**

| Layer | MACs | im2col | CPU GEMM | CPU total | conv2d_im2col + tile kernel | speedup | im2col + gemm_i8_accel | speedup | im2col share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16x3_3x3_c8 | 55,296 | 192,937 | 739,630 | 929,019 | 648,141 | 1.4x | 325,728 | 2.9x | 59% |
| 16x16x8_3x3_c16 | 294,912 | 365,737 | 3,873,070 | 4,224,679 | 2,309,249 | 1.8x | 627,990 | 6.7x | 58% |
| 32x32x3_3x3_c16 | 442,368 | 776,361 | 5,907,502 | 6,668,587 | 4,372,649 | 1.5x | 1,837,158 | 3.6x | 42% |
| 8x8x16_3x3_c32 | 294,912 | 160,041 | 3,852,910 | 4,005,903 | 2,200,161 | 1.8x | 444,126 | 9.0x | 36% |
| 16x16x16_3x3_c32_s2 | 294,912 | 160,616 | 3,852,910 | 4,005,758 | 2,200,736 | 1.8x | 444,701 | 9.0x | 36% |

**maxperf**

| Layer | MACs | im2col | CPU GEMM | CPU total | conv2d_im2col + tile kernel | speedup | im2col + gemm_i8_accel | speedup | im2col share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16x3_3x3_c8 | 55,296 | 151,910 | 461,090 | 609,452 | 489,872 | 1.2x | 252,758 | 2.4x | 60% |
| 16x16x8_3x3_c16 | 294,912 | 300,730 | 2,394,402 | 2,681,004 | 1,729,324 | 1.6x | 492,138 | 5.4x | 61% |
| 32x32x3_3x3_c16 | 442,368 | 611,382 | 3,679,266 | 4,275,372 | 3,280,056 | 1.3x | 1,417,074 | 3.0x | 43% |
| 8x8x16_3x3_c32 | 294,912 | 133,714 | 2,376,290 | 2,502,956 | 1,637,620 | 1.5x | 344,846 | 7.3x | 39% |
| 16x16x16_3x3_c32_s2 | 294,912 | 134,757 | 2,376,290 | 2,503,279 | 1,638,663 | 1.5x | 345,889 | 7.2x | 39% |

## What the numbers say

- **Up to 12.4x on GEMM and 9.0x on a full convolution layer** (`small`),
  with the CPU doing every load and store. The 64^3 GEMM drops from 13.1 to
  1.06 cycles per MAC.
- **The array is idle most of the time.** The 64^3 GEMM is 256 runs of 64
  rows, 77 cycles each, so the array is busy for about 19,700 of the
  278,115 cycles (7%). The rest is the CPU writing 16,384 A words, 1,024
  weight words and reading 4,096 C words, at roughly 12 cycles per word
  including address arithmetic and loop overhead. The bus itself could do a
  word every cycle. This is the memory bottleneck the project is about, now
  measured: the next speedups come from data movement, not from the array.
- **Where the C block lives matters most.** The drop-in tile kernel keeps
  the library code unchanged but sends C to the accelerator and back for
  every K block, which limits it to 1.1x to 1.9x. Keeping C on chip
  (`gemm_i8_accel`) is 6.6x faster than that at 64^3 with no hardware
  change beyond the ACC_ZERO bit. This is the case for an on-chip
  accumulator buffer in the design.
- **A is sent once per output column block.** With 4-column tiles, every A
  row crosses the bus n / 4 times (16 times at n = 64). A C buffer that
  holds several column blocks, or a larger array, cuts this directly.
- **Hardware requantization is almost free:** 3 to 11% more than the INT32
  version, while producing the INT8 output the next layer needs, which the
  CPU would otherwise compute at several cycles per value.
- **im2col is now the largest part of a convolution** (36 to 61%), as the
  baseline predicted. Layers with few input channels suffer twice: im2col
  is slow, and with K = 27 the patch rows are not word aligned, so the
  driver packs A bytes one at a time (3.6x on 32x32x3 against 9.0x on
  8x8x16). Padding the patch rows to a multiple of 4 bytes, or generating
  them in hardware, are the fixes.
- **`maxperf` gains less** (10.3x at 64^3) because its CPU baseline is
  faster, while the copy loops benefit less from the single-cycle
  multiplier.

Caveats: single-cycle SRAM and a single-cycle bus, as in the baseline; on an
FPGA with slower memory both sides slow down. The accelerator is clocked
with the CPU. Nothing here is hand-written assembly.

## Reproducing

```sh
# Tools as for the CPU baseline (cpu_baseline.md): Verilator, RISC-V GCC,
# libelf, srecord, and the lowRISC FuseSoC/edalize forks.

# 1. Build the SoC simulator (Ibex small, 4x4 array, 256-row buffers).
make -C sim/soc CONFIG=small
# 2. Build and run the benchmark, check it against the CPU host reference.
make -C sw/apps/bench_accel run CONFIG=small \
    SIM=$PWD/sim/soc/build/small-n4-d256/sim-verilator/Vsoc_top
# 3. Tables against the published CPU baseline, as above.
python3 sw/apps/bench_accel/compare.py \
    sw/apps/bench_cpu/build/host/dim4/bench.log \
    docs/benchmarks/accel_mmio_small.txt docs/benchmarks/cpu_baseline_small.txt
```

Use `maxperf` for the other configuration. A run takes about 2.5 minutes.
Raw logs: [`accel_mmio_small.txt`](accel_mmio_small.txt),
[`accel_mmio_maxperf.txt`](accel_mmio_maxperf.txt).

The unchanged CPU benchmark (`bench_cpu`) also runs on `soc_top`, and gives
exactly the cycle counts in `cpu_baseline_small.txt`: adding the
accelerator to the bus does not change the CPU's timing.
