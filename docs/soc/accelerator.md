# Connecting the systolic array to Ibex (`rtl/soc`)

First version of the CPU to accelerator connection: the 4x4 systolic array
core from [`rtl/accel`](../accel/systolic_array.md) behind a memory-mapped
register block with on-chip buffers, on the data bus of the Ibex Simple
System. The CPU moves all the data with loads and stores; there is no DMA
yet. Benchmark results are in
[`docs/benchmarks/accel_mmio.md`](../benchmarks/accel_mmio.md).

## Pieces

| File | Contents |
| --- | --- |
| `rtl/soc/sa_accel.sv` | Bus slave: registers, weight tile, A and C buffers, sequencer, `sa_core` and `sa_requant` |
| `rtl/common/sdp_ram.sv` | Generic simple dual-port RAM with byte enables (infers block RAM) |
| `rtl/soc/soc_top.sv` | Ibex Simple System with `sa_accel` added as a fourth bus device |
| `rtl/project418_rtl.core` | FuseSoC core listing the project RTL |
| `sim/accel/` | Verilator testbench: the C driver against `sa_accel` alone |
| `sim/soc/` | FuseSoC core and C++ main for the full SoC in Verilator |
| `sw/driver/` | C driver: `gemm_tile_accel` and `gemm_i8_accel` |
| `sw/apps/bench_accel/` | Benchmark on Ibex, same cases as `bench_cpu` |

`sa_core` and `sa_requant` are used unchanged.

## SoC

```
            +--------+   instr   +------------------+
            |  Ibex  |---------->|                  |
            |        |   data    |   SRAM 1 MB      |
            |        |--+        |   0x0010_0000    |
            +--------+  |        +------------------+
                        |   bus.sv (Simple System)    ^
                        +------+-----------+----------+
                               |           |          |
                       sim ctrl 0x2_0000   timer 0x3_0000
                                           |
                               +-----------------------------+
                               | sa_accel  0x4_0000 (64 kB)  |
                               |  regs, W tile               |
                               |  A buffer  DEPTH x N x 8b   |
                               |  C buffer  DEPTH x N x 32b  |
                               |  sequencer -> sa_core       |
                               |             -> sa_requant   |
                               +-----------------------------+
```

`soc_top` is `ibex_simple_system.sv` with one more device, so programs
that do not use the accelerator run exactly as before: the CPU-only
benchmark gives the same cycle counts on `soc_top` as in
[`cpu_baseline.md`](../benchmarks/cpu_baseline.md). The bus is the Simple
System's `bus.sv`: every request is granted at once and the device answers
in the next cycle, so an accelerator access costs the same as an SRAM
access.

Parameters: `AccelN` (array size, default 4) and `AccelDepth` (rows in each
buffer, default 256). Each region has a fixed window (W 1 kB, A 16 kB, C 32 kB),
so DEPTH can be at most 2048 for N = 4 and 1024 for N = 8; `sa_accel` fails
to elaborate for parameters that do not fit.

## Register map

Base `0x0004_0000`, 64 kB window.

| Offset | Name | Access | Contents |
| --- | --- | --- | --- |
| `0x000` | `ID` | RO | `0x5341_0001` |
| `0x004` | `INFO` | RO | `[7:0]` N, `[31:16]` DEPTH |
| `0x008` | `CTRL` | RW | `[0]` START (write 1 to start, reads 0), `[1]` RQ, `[2]` ACC_ZERO |
| `0x00C` | `STATUS` | RO | `[0]` BUSY, `[1]` DONE (set when a run ends, cleared by START) |
| `0x010` | `ROWS` | RW | rows per run, 0 to DEPTH (larger values are clamped) |
| `0x014` | `RQ_MULT` | RW | requantization multiplier |
| `0x018` | `RQ_SHIFT` | RW | `[5:0]` requantization shift |
| `0x01C` | `RQ_ZP` | RW | requantization zero point |
| `0x020` | `RQ_RELU` | RW | `[0]` ReLU |
| `0x024` | `CYCLES` | RO | length of the last run in clock cycles |
| `0x400` | `W` | RW | weight tile; row p at `0x400 + p * A_STRIDE * 4` |
| `0x4000` | `A` | RW | A buffer; row i at `0x4000 + i * A_STRIDE * 4` |
| `0x8000` | `C` | RW | C buffer; `C[i][j]` at `0x8000 + (i * C_STRIDE + j) * 4` |

W and A rows are N INT8 values packed little-endian, byte p of the row in
byte p % 4 of word p / 4, so a word store from a row-major `int8_t` matrix
lands directly. `A_STRIDE` is ceil(N / 4) rounded up to a power of two
(1 word for N = 4, 2 for N = 8); C rows are N INT32 words, `C_STRIDE` is N
rounded up to a power of two. All buffers take byte enables.

Errors (the bus `err` signal, which Ibex turns into a load or store access
fault): any unmapped address, any write while BUSY, and any buffer read
while BUSY. Register reads always work, so `STATUS` can be polled.

## What one run does

Writing `CTRL` with START set (while idle) latches RQ and ACC_ZERO and
starts the sequencer:

1. **Load weights**: the N rows of `W` go into the array as N beats of the
   `w` stream (N cycles).
2. **Stream rows**: rows 0 to ROWS - 1 are read from the A buffer and, as
   partial sums, from the C buffer (or zero with ACC_ZERO), one per cycle,
   into the `a` stream.
3. **Write back**: every result row from the `c` stream is written over the
   same row of the C buffer. With RQ it also goes through `sa_requant` and
   the INT8 row is written over the same row of the A buffer.

So a run computes, for i < ROWS:

```
C[i][j] = (ACC_ZERO ? 0 : C[i][j]) + sum_{p < N} A[i][p] * W[p][j]
A[i][j] = requant(C[i][j])          (RQ only)
```

The C buffer is read and written in the same pass, row i being read well
before its result comes back, so the update is in place. A run of R rows
takes N + R + 2N + 1 cycles (`CYCLES`): 4 + 64 + 9 = 77 for 64 rows on the
4x4 array. The sequencer reads the buffers one cycle ahead and always
accepts results, so after the weight load the array takes a row every
cycle.

Each buffer is split into 32-bit banks (A: one bank per 4 lanes, C: one
bank per lane), each a simple dual-port RAM: one read port and one write
port. While a run is going the sequencer owns both ports (read row i,
write result row i - latency); while idle the bus uses them. That is why
the bus is locked out during a run; it keeps every bank to the
one-read-one-write RAM that every FPGA family infers from `sdp_ram.sv`.
For N = 4 and DEPTH = 256 the buffers are 1 kB (A) and 4 kB (C), in 5
banks of 256 x 32.

## Driver (`sw/driver`)

`sa_accel.h` has the register map and two ways to run a GEMM.

**`gemm_tile_accel`** is a `gemm_tile_fn`, so it drops into the existing
library code with nothing else changed:

```c
gemm_i8_i32_tiled(m, n, k, a, lda, b, ldb, c, ldc, gemm_tile_accel);
conv2d_im2col_i8_i32(&params, in, w, bias, col, out, gemm_tile_accel);
```

One call is one tile pass: it writes the tile to `W`, then, in chunks of up
to DEPTH rows, writes the rows of A and the current C values, runs, and
reads C back. This is the 1:1 mapping of the callback contract onto the
hardware, and it is verified against `gemm_tile_sw`'s results, but C
crosses the bus twice for every K block.

**`gemm_i8_accel`** does the whole GEMM with the same tile order but keeps
each block of C in the accelerator for all the K blocks: the first pass
uses ACC_ZERO (or starts from a bias written into C), later passes
accumulate in place, and C is read once at the end. Optionally the last
pass sets RQ and the driver reads back only the packed INT8 result, one
word per row for N = 4 instead of four.

```c
gemm_i8_accel(m, n, k, a, lda, b, ldb, bias, c, ldc, &rq, q, ldq);
```

Both are plain C99, no heap. The MMIO macros are volatile accesses at
`SA_ACCEL_BASE`; built with `-DSA_ACCEL_MMIO_HOOKS` they call
`sa_mmio_read` / `sa_mmio_write` instead, which is how the Verilator
testbench runs the same driver code against the RTL.

`sa_accel_init()` checks `ID`, checks that `INFO.N` equals `ACCEL_DIM` and
reads DEPTH, which the driver uses to split long matrices into runs.

## Verification

- **`sim/accel`** (CI, N = 4 and 8, DEPTH 256 and small depths that force
  chunking): the driver runs against `sa_accel` in Verilator, every MMIO
  access a bus transaction with Simple System timing. It checks the
  register map, byte enables, error responses, the run length in `CYCLES`,
  `gemm_i8_i32_tiled` and `conv2d_im2col_i8_i32` with `gemm_tile_accel`
  against `gemm_i8_i32` and `conv2d_direct_i8_i32`, and `gemm_i8_accel`
  (bias, unaligned rows, K = 0, INT32 and INT8 outputs) against
  `gemm_i8_i32` plus `requant_i32_to_i8`.
- **`sw/apps/bench_accel`** on the full SoC: every result of the benchmark
  matches the CPU-only reference hashes (see the benchmark page).

```sh
make -C sim/accel                   # N = 4, DEPTH = 256
make -C sim/accel N=8 DEPTH=8
```

## Known limits and next steps

- **The CPU still moves every byte.** In the benchmark the array is busy
  for a few percent of the time; the rest is loads and stores. A DMA engine
  that copies A rows and C blocks between SRAM and the buffers is the
  obvious next step, followed by double buffering so the next chunk loads
  while the current one runs.
- **Bus locked during a run.** With DMA and double buffering the CPU would
  write the other half of a buffer while the array works on this one; that
  needs either true dual-port banks or a ping-pong pair.
- **Polling only.** `STATUS.DONE` exists; an interrupt line from it to
  Ibex's fast interrupts would let the CPU do im2col for the next layer
  while the array runs.
- **Simulation-only SoC.** `soc_top` uses the Simple System's simulator
  control device and 1 MB SRAM. The FPGA top level (clock, reset, UART,
  BRAM size) waits for the board choice; `sa_accel` itself has no
  simulation-only code.
