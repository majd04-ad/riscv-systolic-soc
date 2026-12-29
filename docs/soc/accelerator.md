# Connecting the systolic array to Ibex (`rtl/soc`)

The 4x4 systolic array core from [`rtl/accel`](../accel/systolic_array.md)
behind a memory-mapped register block with on-chip buffers, on the data
bus of the Ibex Simple System, with a DMA engine that moves operands and
results between the SRAM and the buffers on its own and can build the
im2col patch rows of a convolution itself. Benchmark results are in
[`docs/benchmarks/accel_im2col.md`](../benchmarks/accel_im2col.md) (and, for
the earlier versions, [`accel_dma.md`](../benchmarks/accel_dma.md) and
[`accel_mmio.md`](../benchmarks/accel_mmio.md)).

## Pieces

| File | Contents |
| --- | --- |
| `rtl/soc/sa_accel.sv` | Bus device and host: registers, W/A/C/Q buffers, sequencer, `sa_core`, `sa_requant`, `sa_dma` |
| `rtl/soc/sa_dma.sv` | DMA engine: 2D copies between system memory (bus host) and the buffers (local port), and the im2col gather |
| `rtl/common/pp_ram.sv` | Ping-pong buffer: two halves, each a simple dual-port RAM, owned by the sequencer or by the bus/DMA side |
| `rtl/common/sdp_ram.sv` | Generic simple dual-port RAM with byte enables (infers block RAM) |
| `rtl/soc/soc_top.sv` | Ibex Simple System with `sa_accel` as a fourth bus device and a second bus host |
| `rtl/project418_rtl.core` | FuseSoC core listing the project RTL |
| `sim/accel/` | Verilator testbench: the C driver against `sa_accel` alone, with a memory model for the DMA engine |
| `sim/soc/` | FuseSoC core and C++ main for the full SoC in Verilator |
| `sw/driver/` | C driver: `gemm_tile_accel`, `gemm_i8_accel`, `gemm_i8_accel_dma`, `conv2d_i8_accel_dma`, DMA calls |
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
[Driver](#driver-swdriver)). The CPU can also read and clear the
[done flags](#done-flags) over the bus.

Parameters: `AccelN` (array size, default 4) and `AccelDepth` (C and Q
rows, default 512). `sa_accel` also has `A_DEPTH` (A units, default 4096
at N = 4, 2048 at N = 8) and `W_TILES` (weight tiles, default 128 at
N = 4, 64 at N = 8). All must be powers of two and fit the address map;
`sa_accel` fails to elaborate otherwise. At the defaults and N = 4 the
buffers are 2 kB (W), 16 kB (A), 8 kB (C) and 2 kB (Q).

## Register map

Base `0x0004_0000`, 64 kB window. ID `0x5341_0002` (the first version was
`0x5341_0001`). The im2col mode only added registers and bits, so the ID
is unchanged and older software runs as before; `INFO.IM2COL` says whether
the mode is there, and `INFO.DONE` does the same for the `DONE` register.

| Offset | Name | Access | Contents |
| --- | --- | --- | --- |
| `0x000` | `ID` | RO | `0x5341_0002` |
| `0x004` | `INFO` | RO | `[7:0]` N, `[8]` IM2COL (the DMA engine has the im2col mode), `[9]` DONE (the `DONE` register exists), `[31:16]` DEPTH (C and Q rows) |
| `0x008` | `CTRL` | RW | `[0]` START (write 1 to start, reads 0), `[1]` RQ, `[2]` ACC_ZERO |
| `0x00C` | `STATUS` | RO | `[0]` BUSY, `[1]` DONE, `[2]` ERR, `[8]` DMA_BUSY, `[9]` DMA_DONE, `[10]` DMA_ERR (DONE and DMA_DONE read the two `DONE` flags) |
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
| `0x048` | `DONE` | W1C | `[0]` RUN, `[1]` DMA; sticky, write 1 to clear (see [Done flags](#done-flags)) |
| `0x050` | `DMA_CTRL` | RW | `[0]` START (write 1, reads 0), `[1]` DIR: 0 memory to accelerator, 1 accelerator to memory, `[2]` IM2COL: gather patch rows (DIR 0 only) |
| `0x054` | `DMA_EXT` | RW | system memory byte address of the first row |
| `0x058` | `DMA_LOC` | RW | `[15:0]` offset of the first row in this window (word aligned) |
| `0x05C` | `DMA_BYTES` | RW | `[15:0]` bytes per row |
| `0x060` | `DMA_ROWS` | RW | `[15:0]` rows |
| `0x064` | `DMA_EXT_STRIDE` | RW | bytes between rows in memory (0 repeats a row) |
| `0x068` | `DMA_LOC_STRIDE` | RW | `[15:0]` bytes between local rows (word aligned) |
| `0x06C` | `IM_SIZE` | RW | im2col input: `[15:0]` width, `[31:16]` height (pixels) |
| `0x070` | `IM_CHAN` | RW | `[15:0]` input channels |
| `0x074` | `IM_KERNEL` | RW | `[7:0]` k_w, `[15:8]` k_h, `[23:16]` stride_w, `[31:24]` stride_h |
| `0x078` | `IM_PAD` | RW | `[7:0]` pad_w, `[15:8]` pad_h (zero rows/columns on each side) |
| `0x07C` | `IM_OUT_W` | RW | `[15:0]` output width (output pixels per row) |
| `0x080` | `IM_START` | RW | `[15:0]` ox, `[31:16]` oy of the first patch row |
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

## Done flags

`DONE` (`0x048`) holds two flags, in the same bit positions as `IRQ_EN`:

- `[0]` RUN: a run ended, or a START was refused (`STATUS.ERR` tells which).
- `[1]` DMA: a DMA transfer ended, with or without an error (`STATUS.DMA_ERR`).

They are the flags `STATUS.DONE` and `STATUS.DMA_DONE` always showed. A
flag stays set until the CPU writes 1 to it or the next START of its kind;
writing 0 leaves it alone. `DONE` is not locked while a run or transfer is
going, and if one ends in the same cycle as the clear, its flag stays set.

The interrupt line is still `(IRQ_EN[0] & RUN) | (IRQ_EN[1] & DMA)`.
Before this register, nothing but the next START lowered it, so an
interrupt handler could not acknowledge it. Now the handler writes 1 to
the flag it served.

| Use | How |
| --- | --- |
| Poll over the bus | read `DONE` until the flag is set, then write it back |
| Poll off the bus (the driver) | set `IRQ_EN`, leave `mie` bit 16 clear, spin on `mip` bit 16 |
| Take the interrupt | set `IRQ_EN` and `mie` bit 16; the handler writes 1 to `DONE` |

The driver's GEMM and convolution calls wait on `mip`. If the interrupt is
enabled during one of them and the handler clears `DONE`, the line drops
before the driver sees it. So the driver also reads `STATUS` every
`SA_WAIT_POLLS` (64) `mip` polls and stops waiting once `BUSY` (or
`DMA_BUSY`) is clear. Without that check the call would wait forever.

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

## im2col gather (`DMA_CTRL.IM2COL`)

With `IM2COL` set, a DMA transfer does not copy rows: it builds `DMA_ROWS`
rows of the im2col patch matrix of an INT8 HWC tensor at `DMA_EXT`, in
the layout of `im2col_hwc_i8` (`sw/lib/conv.h`), straight into the
buffers. Local row r, at `DMA_LOC + r * DMA_LOC_STRIDE`, is the receptive
field of the r-th output pixel counted from `IM_START` in row-major order
(`IM_OUT_W` pixels per output row): for ky < k_h, kx < k_w, c < C, byte
(ky * k_w + kx) * C + c of the row is

```
in[(iy * W + ix) * C + c],  iy = oy * stride_h - pad_h + ky,  ix = ox * stride_w - pad_w + kx
```

or 0 where (iy, ix) is outside the input. A row is k_h * k_w * C bytes, at
most 65535; `DMA_BYTES` and `DMA_EXT_STRIDE` are not used. The bytes of a
row's last word past its end are written as zero. Output height is not a
register: the engine just walks `DMA_ROWS` pixels.

How it works: for one output pixel and one kernel row, the k_w * C bytes
of the window are contiguous in the input (one run of input row iy),
except where the window hangs over the left or right edge. So the engine
walks the window a kernel row at a time and splits each one into up to
three parts: zeros for the left padding, the valid bytes, zeros for the
right padding (all zeros if iy is in the padding). It reads only the
aligned words that cover the valid bytes, makes zero chunks itself
without a bus cycle, and a byte packer joins the chunks into local words
at any byte alignment, so in_c = 3 layers (K = 27, rows and runs not word
aligned) need nothing special. Moving to the next pixel adds
stride_w * C to the window's x offset, or wraps to the next output row;
the window is tracked as a byte offset and an address, so there is no
multiplier in the walk. At the start the engine spends 10 cycles deriving
these byte counts and the start position from the registers with one
shared multiplier.

Throughput: one chunk (up to 4 bytes) per cycle on the reading side, one
word per cycle into the buffers. A kernel row of k_w * C bytes takes about
ceil(k_w * C / 4) + 1 chunks, so a 3x3 window over C = 3 (27 bytes, 7
words) takes about 10 cycles and over C = 16 (144 bytes) about 39, with
the bus to itself. For each output pixel each input byte is read k_h * k_w
/ (stride_h * stride_w) times on average, which costs far less than the
array spends on the row: a patch row is reused for every block of N
output channels, ceil(K / N) cycles each.

Errors (DMA_ERR, nothing more written): `DIR` = 1, a misaligned
`DMA_LOC` or `DMA_LOC_STRIDE`, `IM_OUT_W` = 0, a start ox of `IM_OUT_W` or
more, a row over 65535 bytes, local rows past the 64 kB window, and, as
for copies, a bus error or a refused local address. `DMA_ROWS` = 0 or a
row of 0 bytes (C = 0, k_h = 0 or k_w = 0) finishes at once without error.
The `IM_*` registers, like the other DMA registers, cannot be written while
a transfer is going.

## Driver (`sw/driver`)

`sa_accel.h` has the register map, single DMA transfers
(`sa_dma_to_accel`, `sa_dma_from_accel`, `sa_dma_im2col`), three ways to
run a GEMM and one to run a whole convolution layer.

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
The interrupt stays disabled in `mie` and is never taken. Every
`SA_WAIT_POLLS` polls it also reads `STATUS`, so the wait ends even if a
handler cleared the done flag (see [Done flags](#done-flags)).

For code that starts runs or transfers itself, `sa_accel_done()` returns
the set flags (`SA_DONE_RUN`, `SA_DONE_DMA`), `sa_accel_clear_done(flags)`
clears them and `sa_accel_wait_done(flags)` polls until one is set.
`sa_accel_init()` clears both and returns -3 on hardware without the
register.

**`conv2d_i8_accel_dma`** runs a whole convolution layer, bias and
requantization included, without im2col on the CPU:

```c
conv2d_i8_accel_dma(&params, in, w, bias, NULL, out, &rq, q);
```

It is `gemm_i8_accel_dma` with M = out_h * out_w, K = k_h * k_w * in_c and
the HWIO weights as B, except that each chunk's A rows come from
`sa_dma_im2col` (an im2col transfer for output pixels r0 .. r0 + R - 1)
instead of a copy of a patch matrix. The chunk is still gathered once and
reused for every block of N output channels, and the gather for chunk
c + 1 runs while chunk c computes. If the layer does not fit the hardware
(no im2col mode, a size beyond its registers, or K too large for the
weight buffer) it builds the patch matrix in the `col` argument on the CPU
and calls `gemm_i8_accel_dma`; with `col` NULL it returns -1 instead.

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
  registers of a busy run or transfer), the `DONE` flags and the
  interrupt they drive, the driver's waits with a handler that clears
  `DONE`, the run length in `CYCLES` for one
  and many passes, multi-pass runs with K not a multiple of N, garbage in
  the padding, strided rows and bases in either half, the range check, DMA
  transfers both ways at every byte alignment, stride 0, every DMA error
  case, a transfer into a running half (refused) and beside it (works), CPU
  buffer accesses during a transfer, `gemm_tile_accel` against the C
  library, and `gemm_i8_accel` and `gemm_i8_accel_dma` (bias, unaligned
  rows, K = 0, INT32 and INT8 outputs, the fallback) against `gemm_i8_i32`
  plus `requant_i32_to_i8`.
  The im2col mode: transfers against `im2col_hwc_i8` for 240 random layer
  shapes (in_c = 3 every third one, kernels 1 to 5 wide and high, strides
  1 to 3, padding 0 to 3, windows wider than the input or entirely in the
  padding), random start pixels, input addresses at every byte alignment,
  with and without refused bus cycles, plus the benchmark layers; every
  error case; and `conv2d_i8_accel_dma` (bias, INT32 and INT8 outputs, the
  CPU fallback) against `conv2d_direct_i8_i32` plus `requant_i32_to_i8` on
  100 random layers and the benchmark layers.
- **`sw/apps/bench_accel`** on the full SoC: every result of the benchmark,
  including the patch matrix gathered by the DMA engine, matches the
  CPU-only reference hashes (see the benchmark page).

```sh
make -C sim/accel                   # N = 4, DEPTH = 256
make -C sim/accel N=8 DEPTH=8
```

## Known limits and next steps

- **im2col is in the DMA engine**, but each patch row is gathered from
  memory, so an input byte crosses the bus up to k_h * k_w / stride^2
  times (9 times for a 3x3 stride-1 layer). That is hidden behind the
  array for the benchmark layers; for wide 1x1 or very shallow layers the
  gather could become the limit. Caching a few input rows on chip (a line
  buffer) would read each byte once.
- **Deep layers fall back to the CPU im2col.** `conv2d_i8_accel_dma`
  gathers in hardware only when K fits half the weight tiles (K <= 256 at
  N = 4, for example 3x3 with up to 28 input channels); deeper layers would
  need the driver to split K over several runs.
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
