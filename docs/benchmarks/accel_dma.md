# Accelerator with DMA and double-buffered weights

The same GEMM and convolution cases as the [CPU-only baseline](cpu_baseline.md)
and the [first MMIO version](accel_mmio.md), on the project SoC with the
DMA engine, ping-pong buffers, multi-pass runs and double-buffered weights
(see [`docs/soc/accelerator.md`](../soc/accelerator.md)).

- **Program:** [`sw/apps/bench_accel`](../../sw/apps/bench_accel), same
  cases, seed (418) and data as `bench_cpu`.
- **Platform:** `soc_top` in Verilator 5.020: Ibex v2.1.0, 1 MB single-cycle
  SRAM, `sa_accel` with N = 4, DEPTH 512, A_DEPTH 4096, W_TILES 128, the DMA
  engine as the second bus host.
- **Compiler:** GCC 13.2, `-march=rv32imc_zicsr -O2`, as before.
- **Check:** every INT32 result (16 GEMM, 25 convolution, 41 in all) hashes
  to the bench_cpu host reference; the INT8 outputs of the hardware
  requantization (rq, dmarq) are checked on target against
  `requant_i32_to_i8` of the CPU result. All matched.
- `bench_cpu` on the new `soc_top` gives the cycle counts of
  [`cpu_baseline_small.txt`](cpu_baseline_small.txt): the second bus host
  does not change the CPU's timing.

Variants: *tile kernel* and *gemm_i8_accel* are the CPU-copy drivers of the
first version, now on the new hardware; *gemm_i8_accel_dma* is the DMA
driver; *DMA + HW requant* is the same with INT8 output. **busy** is the
share of the time a run was in progress (the `BUSY_CYC` counter), **MAC
util.** is MACs / (16 x cycles). *vs first MMIO version* compares with
`gemm_i8_accel` in [`accel_mmio_small.txt`](accel_mmio_small.txt).
CPU numbers are the published baseline.

## Ibex `small`

| GEMM (M x N x K) | MACs | CPU cycles | tile kernel | speedup | gemm_i8_accel | speedup | busy | gemm_i8_accel_dma | speedup | vs first MMIO version | cycles/MAC | busy | MAC util. | DMA + HW requant | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 x 8 x 8 | 512 | 7,345 | 6,079 | 1.2x | 2,246 | 3.3x | 4% | 1,624 | 4.5x | 1.4x | 3.172 | 4% | 2% | 1,599 | 4.6x |
| 16 x 16 x 16 | 4,096 | 55,737 | 36,731 | 1.5x | 9,430 | 5.9x | 5% | 3,094 | 18.0x | 3.0x | 0.755 | 12% | 8% | 2,890 | 19.3x |
| 32 x 32 x 32 | 32,768 | 435,529 | 249,717 | 1.7x | 47,430 | 9.2x | 6% | 6,565 | 66.3x | 7.3x | 0.200 | 36% | 31% | 5,778 | 75.4x |
| 64 x 64 x 64 | 262,144 | 3,445,353 | 1,824,635 | 1.9x | 276,838 | 12.4x | 7% | 21,230 | 162.3x | 13.1x | 0.081 | 83% | 77% | 21,052 | 163.7x |

| Layer | MACs | im2col | CPU GEMM | CPU total | im2col + gemm_i8_accel | speedup | gemm_i8_accel_dma | vs first MMIO version | busy | MAC util. | im2col + gemm_i8_accel_dma | speedup | im2col share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16x3_3x3_c8 | 55,296 | 192,937 | 739,630 | 929,019 | 325,678 | 2.9x | 7,735 | 17.2x | 47% | 45% | 200,672 | 4.6x | 96% |
| 16x16x8_3x3_c16 | 294,912 | 365,737 | 3,873,070 | 4,224,679 | 627,586 | 6.7x | 25,153 | 10.4x | 77% | 73% | 390,890 | 10.8x | 94% |
| 32x32x3_3x3_c16 | 442,368 | 776,361 | 5,907,502 | 6,668,587 | 1,836,494 | 3.6x | 40,016 | 26.5x | 73% | 69% | 816,377 | 8.2x | 95% |
| 8x8x16_3x3_c32 | 294,912 | 160,041 | 3,852,910 | 4,005,903 | 442,706 | 9.0x | 27,203 | 10.4x | 77% | 68% | 187,244 | 21.4x | 85% |
| 16x16x16_3x3_c32_s2 | 294,912 | 160,616 | 3,852,910 | 4,005,758 | 443,281 | 9.0x | 27,203 | 10.4x | 77% | 68% | 187,819 | 21.3x | 86% |

## Ibex `maxperf`

| GEMM (M x N x K) | MACs | CPU cycles | tile kernel | speedup | gemm_i8_accel | speedup | busy | gemm_i8_accel_dma | speedup | vs first MMIO version | cycles/MAC | busy | MAC util. | DMA + HW requant | speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 x 8 x 8 | 512 | 4,712 | 4,523 | 1.0x | 1,692 | 2.8x | 5% | 1,354 | 3.5x | 1.2x | 2.645 | 5% | 2% | 1,322 | 3.6x |
| 16 x 16 x 16 | 4,096 | 34,992 | 27,178 | 1.3x | 7,090 | 4.9x | 7% | 2,616 | 13.4x | 2.7x | 0.639 | 14% | 10% | 2,421 | 14.5x |
| 32 x 32 x 32 | 32,768 | 270,656 | 183,874 | 1.5x | 35,478 | 7.6x | 8% | 5,780 | 46.8x | 6.2x | 0.176 | 41% | 35% | 5,036 | 53.7x |
| 64 x 64 x 64 | 262,144 | 2,130,528 | 1,341,613 | 1.6x | 205,630 | 10.4x | 10% | 20,832 | 102.3x | 9.9x | 0.079 | 84% | 79% | 20,660 | 103.1x |

| Layer | MACs | im2col | CPU GEMM | CPU total | im2col + gemm_i8_accel | speedup | gemm_i8_accel_dma | vs first MMIO version | busy | MAC util. | im2col + gemm_i8_accel_dma | speedup | im2col share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16x3_3x3_c8 | 55,296 | 151,910 | 461,090 | 609,452 | 252,752 | 2.4x | 7,541 | 13.4x | 49% | 46% | 159,451 | 3.8x | 95% |
| 16x16x8_3x3_c16 | 294,912 | 300,730 | 2,394,402 | 2,681,004 | 492,006 | 5.4x | 24,513 | 7.8x | 79% | 75% | 325,243 | 8.2x | 92% |
| 32x32x3_3x3_c16 | 442,368 | 611,382 | 3,679,266 | 4,275,372 | 1,416,842 | 3.0x | 39,327 | 20.5x | 74% | 70% | 650,709 | 6.6x | 94% |
| 8x8x16_3x3_c32 | 294,912 | 133,714 | 2,376,290 | 2,502,956 | 344,266 | 7.3x | 26,229 | 8.0x | 80% | 70% | 159,943 | 15.6x | 84% |
| 16x16x16_3x3_c32_s2 | 294,912 | 134,757 | 2,376,290 | 2,503,279 | 345,309 | 7.2x | 26,229 | 8.0x | 80% | 70% | 160,986 | 15.5x | 84% |

## What the numbers say

- **64 x 64 x 64 GEMM: 21,230 cycles, 162x the CPU and 13.1x the first
  MMIO version (278,115).** 0.081 cycles per MAC; the array is running 83%
  of the time and does 77% of its peak MACs, against 7% busy before.
- **Where it comes from.** A crosses the bus once (1,024 words) instead of
  16 times, the K loop runs in hardware (16 passes per run, 68 cycles each
  thanks to the double-buffered weights), and the DMA engine drains C and
  loads the next weights during the run, so the bus work (about 5,400 words)
  hides under 17,550 cycles of compute. The rest is the first A load, the
  last C drain and the CPU programming each transfer.
- **Small GEMMs are driver-bound:** 8^3 is only 4.5x, the fixed cost of
  setting up a few DMA transfers dominates.
- **Convolution: the GEMM part is 10x to 26x faster than the first
  version, a whole layer 4.6x to 21x faster than the CPU.** im2col on the
  CPU is now 85 to 96% of a layer's time, so it is the next thing to move
  into hardware (a gather in the DMA engine).
- **Unaligned rows are no longer a penalty.** The K = 27 patch rows of the
  in_c = 3 layers go straight through the DMA engine's byte realignment
  (32x32x3 GEMM: 26.5x over the first version).

- **`maxperf`** gives nearly the same accelerator cycles (20,832 at 64^3), so
  against its faster CPU baseline the 64^3 GEMM is 102x and 9.9x over the
  first version.

Same caveats as before: single-cycle SRAM and bus, accelerator clocked with
the CPU.

## Reproducing

```sh
make -C sim/soc CONFIG=small
make -C sw/apps/bench_accel run CONFIG=small \
    SIM=$PWD/sim/soc/build/small-n4-d512/sim-verilator/Vsoc_top
python3 sw/apps/bench_accel/compare.py \
    sw/apps/bench_cpu/build/host/dim4/bench.log \
    docs/benchmarks/accel_dma_small.txt docs/benchmarks/cpu_baseline_small.txt \
    --prev docs/benchmarks/accel_mmio_small.txt
```

Use `maxperf` for the other configuration. (compare.py has since gained
the im2col columns, so its layer table now looks like the one in
[`accel_im2col.md`](accel_im2col.md).) Raw logs:
[`accel_dma_small.txt`](accel_dma_small.txt),
[`accel_dma_maxperf.txt`](accel_dma_maxperf.txt).
