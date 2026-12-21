# Connecting the systolic array to Ibex (`rtl/soc`)

The 4x4 systolic array core from [`rtl/accel`](../accel/systolic_array.md)
behind a memory-mapped register block with on-chip buffers, on the data
bus of the Ibex Simple System, with a DMA engine that moves operands and
results between the SRAM and the buffers on its own. Benchmark results are
in [`docs/benchmarks/accel_dma.md`](../benchmarks/accel_dma.md) (and, for
the first, CPU-copy-only version, [`accel_mmio.md`](../benchmarks/accel_mmio.md)).

## Pieces

| File | Contents |
| --- | --- |
| `rtl/soc/sa_accel.sv` | Bus device and host: registers, W/A/C/Q buffers, sequencer, `sa_core`, `sa_requant`, `sa_dma` |
| `rtl/soc/sa_dma.sv` | DMA engine: 2D copies between system memory (bus host) and the buffers (local port) |
| `rtl/common/pp_ram.sv` | Ping-pong buffer: two halves, each a simple dual-port RAM, owned by the sequencer or by the bus/DMA side |
| `rtl/common/sdp_ram.sv` | Generic simple dual-port RAM with byte enables (infers block RAM) |
| `rtl/soc/soc_top.sv` | Ibex Simple System with `sa_accel` as a fourth bus device and a second bus host |
| `rtl/project418_rtl.core` | FuseSoC core listing the project RTL |
| `sim/accel/` | Verilator testbench: the C driver against `sa_accel` alone, with a memory model for the DMA engine |
| `sim/soc/` | FuseSoC core and C++ main for the full SoC in Verilator |
| `sw/driver/` | C driver: `gemm_tile_accel`, `gemm_i8_accel`, `gemm_i8_accel_dma`, DMA calls |
| `sw/apps/bench_accel/` | Benchmark on Ibex, same cases as `bench_cpu` |

## SoC

```
            +--------+   instr   +------------------+
            |  Ibex  |---------->|                  |
            |        |   data    |   SRAM 1 MB      |
            |        |--+        |   0x0010_0000    |
            +--------+  |        +------------------+
              ^ irq     |  host 0                ^
              | fast 0  |                        |
              |     +---+-- bus.sv (Simple System, 2 hosts) --+
              |     |  host 1        |           |            |
              |     |         sim ctrl 0x2_0000  timer 0x3_0000
              |     |                            |
              |  +--+----------------------------+-------------+
              +--| sa_accel  0x4_0000 (64 kB)    device port   |
                 |  sa_dma ------ local port --+               |
                 |  regs                       |               |
                 |  W  tiles     pp_ram  <-----+---- bus       |
                 |  A  units     pp_ram  <-----+               |
                 |  C  partials  pp_ram  <-----+               |
                 |  Q  INT8 out  pp_ram  <-----+               |
                 |  sequencer -> sa_core -> sa_requant         |
                 +---------------------------------------------+
```

`soc_top` is `ibex_simple_system.sv` with one more device and one more
host. The bus is the Simple System's `bus.sv`: one transfer per cycle in
total, a request granted at once and answered in the next cycle, the lower
host index first. Ibex's data port is host 0, so the CPU always wins and
the DMA engine gets the cycles the CPU leaves free. With the CPU off the
bus the DMA engine moves one 32-bit word per cycle. Programs that do not
use the accelerator run exactly as before (the CPU-only benchmark gives the
cycle counts in [`cpu_baseline.md`](../benchmarks/cpu_baseline.md)).

The accelerator's interrupt line goes to Ibex fast interrupt 0 (bit 16 of
`mip`/`mie`). The driver does not take the interrupt; it polls `mip`, a
CSR read that keeps the CPU off the bus while it waits (see
[Driver](#driver-swdriver)).

Parameters: `AccelN` (array size, default 4) and `AccelDepth` (C and Q
rows, default 512). `sa_accel` also has `A_DEPTH` (A units, default 4096
at N = 4, 2048 at N = 8) and `W_TILES` (weight tiles, default 128 at
N = 4, 64 at N = 8). All must be powers of two and fit the address map;
`sa_accel` fails to elaborate otherwise. At the defaults and N = 4 the
buffers are 2 kB (W), 16 kB (A), 8 kB (C) and 2 kB (Q).

## Register map

Base `0x0004_0000`, 64 kB window. ID `0x5341_0002` (the first version was
`0x5341_0001`).

| Offset | Name | Access | Contents |
| --- | --- | --- | --- |
| `0x000` | `ID` | RO | `0x5341_0002` |
| `0x004` | `INFO` | RO | `[7:0]` N, `[31:16]` DEPTH (C and Q rows) |
| `0x008` | `CTRL` | RW | `[0]` START (write 1 to start, reads 0), `[1]` RQ, `[2]` ACC_ZERO |
| `0x00C` | `STATUS` | RO | `[0]` BUSY, `[1]` DONE, `[2]` ERR, `[8]` DMA_BUSY, `[9]` DMA_DONE, `[10]` DMA_ERR |
| `0x010` | `ROWS` | RW | rows per run, 0 to DEPTH (larger values are clamped) |
| `0x014` | `RQ_MULT` | RW | requantization multiplier |
| `0x018` | `RQ_SHIFT` | RW | `[5:0]` requantization shift |
| `0x01C` | `RQ_ZP` | RW | requantization zero point |
| `0x020` | `RQ_RELU` | RW | `[0]` ReLU |
| `0x024` | `CYCLES` | RO | length of the last run in clock cycles |
| `0x028` | `INFO2` | RO | `[15:0]` A_DEPTH, `[31:16]` W_TILES |
| `0x02C` | `K` | RW | `[15:0]` reduction length; reset N |
| `0x030` | `A_BASE` | RW | `[15:0]` A unit of row 0, pass 0 |
| `0x034` | `A_RSTRIDE` | RW | `[15:0]` A units from one row to the next; reset 1 |
| `0x038` | `W_BASE` | RW | `[15:0]` weight tile of pass 0 |
| `0x03C` | `C_BASE` | RW | `[15:0]` C and Q row of row 0 |
| `0x040` | `IRQ_EN` | RW | `[0]` DONE drives the interrupt, `[1]` DMA_DONE drives it |
| `0x044` | `BUSY_CYC` | RW | cycles any run was in progress; a write clears it |
| `0x050` | `DMA_CTRL` | RW | `[0]` START (write 1, reads 0), `[1]` DIR: 0 memory to accelerator, 1 accelerator to memory |
| `0x054` | `DMA_EXT` | RW | system memory byte address of the first row |
| `0x058` | `DMA_LOC` | RW | `[15:0]` offset of the first row in this window (word aligned) |
| `0x05C` | `DMA_BYTES` | RW | `[15:0]` bytes per row |
| `0x060` | `DMA_ROWS` | RW | `[15:0]` rows |
| `0x064` | `DMA_EXT_STRIDE` | RW | bytes between rows in memory (0 repeats a row) |
| `0x068` | `DMA_LOC_STRIDE` | RW | `[15:0]` bytes between local rows (word aligned) |
| `0x0400` | `W` | RW | weight rows; row r (K index r % N of tile r / N) at `0x0400 + r * A_STRIDE * 4` |
| `0x2000` | `Q` | RW | INT8 results; row i at `0x2000 + i * A_STRIDE * 4` |
| `0x4000` | `A` | RW | activations; unit u at `0x4000 + u * A_STRIDE * 4` |
| `0x8000` | `C` | RW | partial sums; `C[i][j]` at `0x8000 + (i * C_STRIDE + j) * 4` |

W rows, Q rows and A units are N INT8 values packed little-endian, byte p
in byte p % 4 of word p / 4. `A_STRIDE` is ceil(N / 4) rounded up to a
power of two (1 word for N = 4, 2 for N = 8); C rows are N INT32 words,
`C_STRIDE` is N rounded up to a power of two. All buffers take byte
enables. W tile 0 sits where the first version's single weight tile was.

Errors (the bus `err` signal, which Ibex turns into a load or store access
fault): any unmapped address; while a run is going, any access to a
buffer half the run owns and any write to the run registers (`CTRL` to
`RQ_RELU`, `K` to `C_BASE`); while a DMA transfer is going, any write to the
DMA registers. Everything else works at any time, so the CPU can program
the next DMA transfer while the array runs.

## What one run does

Writing `CTRL` with START set (while idle) checks the run, latches RQ and
ACC_ZERO and starts the sequencer. With P = max(1, ceil(K / N)) passes, a
run computes, for i < ROWS:

```
C[C_BASE + i][j] = (ACC_ZERO ? 0 : C[C_BASE + i][j])
                   + sum_{p < P} sum_{x < N} A[A_BASE + i * A_RSTRIDE + p][x] * W[(W_BASE + p) * N + x][j]
Q[C_BASE + i]    = requant(C[C_BASE + i])                  (RQ only)
```

where in the last pass the A lanes at or past K - (P - 1) * N are fed as
zero. So the padding of the last A unit and of the last weight tile can hold
anything, and the DMA engine can copy rows of any length without
zero-filling.

Pass p streams the N weight rows of tile W_BASE + p, then the ROWS rows,
each with its partial sums read from the C buffer, and writes every result
row back over the same C row. The weights are double-buffered inside
`sa_core`, so pass p + 1's tile goes in while the last rows of pass p are
still in the array, and a run of P passes takes P * (N + ROWS) + 2N + 1
cycles (+2 with RQ), as long as ROWS is at least 2N + 2. A row of pass
p + 1 needs the C row pass p wrote, so with fewer rows the sequencer waits
for that write. For the 64 x 64 x 64 GEMM (64 rows, 16 passes) that is
16 * 68 + 9 = 1097 cycles for 65,536 MACs, 93% of the array's peak.

The defaults (K = N, bases 0, A_RSTRIDE 1) give the single tile pass of the
first version: tile 0, A rows 0..ROWS - 1, in place in C rows 0..ROWS - 1,
in N + 1 + ROWS + 2N cycles.

A START is refused, with DONE and ERR set and nothing run, if an operand
would fall outside its buffer or cross from one half into the other (see
below). ROWS = 0 finishes at once.

## Ping-pong buffers

Each buffer is split into two halves (`pp_ram`), each half its own simple
dual-port RAM. A run owns the half that holds `W_BASE` of W, the half that
holds `A_BASE` of A and the half that holds `C_BASE` of both C and Q; the
sequencer then uses both ports of those halves (read row i, write the
result of row i - latency). The bus and the DMA engine share the other
halves, the CPU first. So while the array works on one set of halves, the
DMA engine can load the next weights, bias and A rows into the other ones
and drain the last results, and every bank is still the one-read,
one-write RAM that every FPGA infers from `sdp_ram.sv`.

With A and C in one half each, a run handles up to DEPTH / 2 = 256 rows and
A_DEPTH / 2 = 2048 A units, for example 128 rows of K = 64 (16 units per
row) or 256 rows of K = 27 (7 units per row).

## DMA engine (`sa_dma`)

One transfer copies `DMA_ROWS` rows of `DMA_BYTES` bytes:

- **to the accelerator** (DIR = 0): local word w of row r =
  bytes 4w..4w+3 of the row at `DMA_EXT + r * DMA_EXT_STRIDE`. External rows
  may start at any byte: the engine reads only the aligned words that cover
  the row and shifts the bytes into place, so im2col rows of K = 27 bytes
  (which are not word aligned) are fetched directly. Bytes of the last word
  past the row end are whatever follows in memory.
- **to memory** (DIR = 1): row r of `DMA_BYTES` bytes from the local row goes
  to `DMA_EXT + r * DMA_EXT_STRIDE`; the external address and stride must be
  word aligned, and the last word of each row is written with byte enables,
  so exactly `DMA_BYTES` bytes per row land in memory.

The local address and stride are byte offsets in the accelerator window
and must point into the buffers. A stride of 0 repeats a row, which is how
the driver writes a bias into every C row.

The engine has a four-word FIFO between its reading and writing side and
keeps one request per cycle going on both, so with the bus free it moves a
word per cycle. A bus error, a refused local address (unmapped, the
registers, or a half the running sequencer owns) or a misaligned
parameter ends the transfer with DMA_ERR set; DMA_DONE is set at the end
either way. Both are cleared by the next DMA START.

## Driver (`sw/driver`)

`sa_accel.h` has the register map, single DMA transfers
(`sa_dma_to_accel`, `sa_dma_from_accel`) and three ways to run a GEMM.

**`gemm_tile_accel`** is a `gemm_tile_fn`, so it drops into the existing
library code with nothing else changed:

```c
gemm_i8_i32_tiled(m, n, k, a, lda, b, ldb, c, ldc, gemm_tile_accel);
conv2d_im2col_i8_i32(&params, in, w, bias, col, out, gemm_tile_accel);
```

One call is one tile pass with CPU stores and loads: W, then in chunks of
up to 256 rows the rows of A and the current C values, run, read C back.

**`gemm_i8_accel`** does the whole GEMM with the CPU moving the data but
keeps each block of C in the accelerator for all the K blocks, one run per
K block, with optional bias and hardware requantization (the INT8 result is
read from Q).

**`gemm_i8_accel_dma`** has the same arguments and results, with the DMA
engine moving the data and the hardware doing the K loop:

```c
gemm_i8_accel_dma(m, n, k, a, lda, b, ldb, bias, c, ldc, &rq, q, ldq);
```

The GEMM becomes one run per block of up to R rows (a chunk) and N output
columns (a column block), each run doing the whole K reduction in
ceil(K / N) passes. R is the largest chunk that fits half of A
(A_DEPTH / 2 / ceil(K / N) rows) and half of C (256). The A rows of a
chunk, the whole K, are copied once (row i at unit i * ceil(K / N)) and
reused for every column block, so A crosses the bus once instead of n / N
times. Run j uses half j % 2 of W and C/Q and its chunk's half of A. While
run j computes, the driver has the DMA engine copy run j - 1's results out
(C rows, or the INT8 Q rows), then load run j + 1's weights (K rows of the
column block of B), its bias (a stride-0 copy into every C row) and, when
the chunk changes, the next chunk's A rows. Then it waits for run j.

Waiting: on Ibex the driver sets `IRQ_EN` to the event it waits for and
spins on the accelerator's bit in `mip` (a CSR read) instead of reading
`STATUS` over the bus, which would take bus cycles away from the DMA engine.
The interrupt stays disabled in `mie` and is never taken.

`gemm_i8_accel_dma` falls back to `gemm_i8_accel` when ceil(K / N) is more
than half the weight tiles (K > 256 at N = 4) or when ACCEL_DIM is not a
multiple of 4. The INT8 output goes out by DMA when `q` and `ldq` are word
aligned, else the CPU reads it.

All three are plain C99, no heap. Unchanged registers are not written
again (the driver caches them). The MMIO macros are volatile accesses at
`SA_ACCEL_BASE`; built with `-DSA_ACCEL_MMIO_HOOKS` they call
`sa_mmio_read` / `sa_mmio_write` instead and DMA addresses come from
`sa_mmio_ext_addr`, which is how the Verilator testbench runs the same
driver code against the RTL.

`sa_accel_init()` checks `ID`, checks that `INFO.N` equals `ACCEL_DIM`,
reads the buffer sizes and sets the run registers to their defaults.

## Verification

- **`sim/tb`** (CI): `sa_core` alone, including the double-buffered weights
  (see the [core page](../accel/systolic_array.md#verification)).
- **`sim/accel`** (CI, N = 4 and 8, DEPTH 256 and small depths): the driver
  runs against `sa_accel` in Verilator, every MMIO access a bus transaction
  with Simple System timing, and the DMA engine's host port served by a
  memory model that only grants cycles the CPU leaves free (and, in some
  tests, refuses 20 to 30% of the rest at random). It checks the register
  map, byte enables, error responses (unmapped addresses, locked halves,
  registers of a busy run or transfer), the run length in `CYCLES` for one
  and many passes, multi-pass runs with K not a multiple of N, garbage in
  the padding, strided rows and bases in either half, the range check, DMA
  transfers both ways at every byte alignment, stride 0, every DMA error
  case, a transfer into a running half (refused) and beside it (works), CPU
  buffer accesses during a transfer, `gemm_tile_accel` against the C
  library, and `gemm_i8_accel` and `gemm_i8_accel_dma` (bias, unaligned
  rows, K = 0, INT32 and INT8 outputs, the fallback) against `gemm_i8_i32`
  plus `requant_i32_to_i8`.
- **`sw/apps/bench_accel`** on the full SoC: every result of the benchmark
  matches the CPU-only reference hashes (see the benchmark page).

```sh
make -C sim/accel                   # N = 4, DEPTH = 256
make -C sim/accel N=8 DEPTH=8
```

## Known limits and next steps

- **im2col is on the CPU.** With the GEMM this fast, im2col is now most of
  a convolution layer's time (see the benchmark page). Generating the patch
  rows in the DMA engine (a 3D gather over the HWC input) is the next big
  step.
- **One DMA channel, driven by the CPU.** The driver issues the transfers
  one at a time and waits for each, which costs a few hundred CPU cycles per
  run. A small descriptor queue, or a sequencer that steps through the
  column blocks by itself, would let the CPU do im2col for the next layer
  meanwhile.
- **Weight loads cost N cycles per pass.** Rows are not accepted while a
  tile loads; at 64 rows per pass that is 6%.
- **Simulation-only SoC.** `soc_top` uses the Simple System's simulator
  control device and 1 MB SRAM. The FPGA top level (clock, reset, UART,
  BRAM size) waits for the board choice; `sa_accel` itself has no
  simulation-only code.
