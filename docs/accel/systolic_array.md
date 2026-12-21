# Systolic array core (`rtl/accel`)

The accelerator datapath: an N x N weight-stationary systolic array (N = 4
by default) with INT8 inputs, INT32 accumulation and double-buffered
weights, plus a requantization stage. It has stream interfaces only; the
bus registers, buffers and DMA engine around it are in
[`rtl/soc`](../soc/accelerator.md).

Everything here is checked bit for bit against the C library in `sw/lib`
(see [Verification](#verification)).

## What it computes

One beat of input is one row of A restricted to a K block, plus N partial
sums. With the weight tile W (N x N) loaded, each beat produces

```
c[j] = acc[j] + sum_{p < N} a[p] * W[p][j]        j = 0 .. N-1
```

which is exactly one row of one `gemm_tile_fn` pass in `sw/lib/gemm.h`
(`c[i][j] += sum_p a[i][p] * w[p][j]`). The partial sums are what makes the
accumulation over K blocks work: the driver sends the C values from the
previous K block (or a bias, or zero) as `acc` and gets the updated values
back. GEMM tiling, im2col and edge padding stay in software
(`gemm_i8_i32_tiled`, `conv2d_im2col_i8_i32`) and need no changes.

## Files

| File | Contents |
| --- | --- |
| `sa_pe.sv` | Processing element: two weight registers (one per bank), `a` and its bank select passed right, `psum + a*w[sel]` passed down, all registered |
| `sa_array.sv` | N x N grid of PEs, no skew |
| `sa_delay.sv` | Enable-gated delay line (depth 0 is a wire), used for skew and deskew |
| `sa_core.sv` | Array + input skew + output deskew + valid pipeline + double-buffered weight loader + stream handshakes |
| `sa_requant.sv` | N-lane INT32 to INT8 requantization, 2-stage pipeline |

All modules are plain SystemVerilog with no vendor primitives. Parameters:
`N` (array size), `DATA_W` (8), `ACC_W` (32).

## Dataflow and skew

PE (r, c) holds `W[r][c]`: rows of the array are the K index, columns the
output index.

```
             acc[0]   acc[1]   acc[2]   acc[3]     (skewed 0,1,2,3 cycles)
               |        |        |        |
 a[0] -------> PE00 --> PE01 --> PE02 --> PE03
 (+0 cycles)   |        |        |        |
 a[1] -------> PE10 --> PE11 --> PE12 --> PE13
 (+1)          |        |        |        |
 a[2] -------> PE20 --> PE21 --> PE22 --> PE23
 (+2)          |        |        |        |
 a[3] -------> PE30 --> PE31 --> PE32 --> PE33
 (+3)          |        |        |        |
            deskew 3 deskew 2 deskew 1 deskew 0
               |        |        |        |
              c[0]     c[1]     c[2]     c[3]
```

For a row accepted in cycle t:

- `a[r]` is delayed r cycles, then moves one PE right per cycle, so it is
  at PE (r, c) in cycle t + r + c.
- `acc[c]` is delayed c cycles, then moves one PE down per cycle, picking
  up `a[r] * W[r][c]` at each row, so it is also at PE (r, c) in cycle
  t + r + c. The two always meet.
- Column c leaves the bottom row in cycle t + N + c, so it is delayed
  another N - 1 - c cycles to line all columns up again.

The PE and grid follow the deep-learning-accelerator reference design, but
its skew logic is not wired into the array. Here skew and deskew are part
of the core, so the interface takes and returns plain, unskewed rows.

## Interface (`sa_core`)

Three valid/ready streams. A beat moves in a cycle where valid and ready
are both high; lane x of a packed port is bits `[x*W +: W]`.

| Stream | Direction | Data | Notes |
| --- | --- | --- | --- |
| `w` | in | `w_data_i[N][8]`: row p of W | N beats per tile, row 0 first. Goes into the bank no row in flight uses (see below). |
| `a` | in | `a_data_i[N][8]`: `A[i][k0+p]`, `a_acc_i[N][32]`: partial sums | Not accepted while a weight beat is waiting or a load is partly done. |
| `c` | out | `c_data_o[N][32]` | Results in input order. |

`busy_o` is high while rows are in flight or a weight load is incomplete.

Timing:

- **Latency** is 2N - 1 cycles (7 for N = 4): a row accepted in cycle t is
  on `c_data_o` from cycle t + 2N - 1.
- **Throughput** is one row per cycle when `c_ready_i` stays high, that is
  N x N MACs per cycle.
- **Back-pressure** stalls the whole array with one enable,
  `en = c_ready_i | ~c_valid_o`. `a_ready_o` therefore depends
  combinationally on `c_ready_i` (and on `w_valid_i`). A wrapper that needs
  registered ready signals can add a skid buffer in front.
- **Weight changes** are safe by construction, and rows wait for the tile:
  every row uses the last tile completed before it was accepted. If both
  streams are valid at once, weights go first.

## Double-buffered weights

Every PE holds two weights, one per bank. A new tile is written into the
bank that the current tile does not use, and its last beat makes that bank
the active one. Each row carries the bank it was accepted with through the
array, as one extra bit next to the activation (skewed with it, passed
right with it), so PE (r, c) multiplies a row by the weight of that row's
tile even while the other bank is being rewritten.

`w_ready_o` is low only while some row in the pipeline still uses the bank
the load would overwrite, which means rows of the tile before the current
one. A producer that sends tile, rows, tile, rows, ... back to back (as the
SoC sequencer does) never waits for a drain: a pass of R rows costs
R + N cycles instead of N + R + 2N - 1, as long as R covers the 2N - 1
cycle latency. The stream semantics are unchanged, so a producer written
for the single-buffered core (load, stream, drain, load) works the same.

Cost: one more 8-bit register, a 2:1 mux and one flop for the bank bit per
PE, plus 2N - 1 bank bits in the valid pipeline.

Driver sequence for one tile pass (what `gemm_tile_hw` in the testbench
does): send the N weight rows, then stream the M rows of A with their
partial sums, then collect M results. Rows past `kv` may hold any value
(the padded weights are zero), and outputs past `nv` simply return `acc`.

## Requantization (`sa_requant`)

```
y = clamp(round(x * multiplier / 2^shift) + zero_point, lo, 127)
lo = relu ? max(-128, zero_point) : -128
```

rounding to nearest with ties away from zero, same as `requant_i32_to_i8`.
Stage 1 registers the 32 x 32 to 64-bit product (one DSP multiply per
lane on most FPGAs), stage 2 rounds, adds the zero point and clamps.
`multiplier_i`, `shift_i` (0..62), `zero_point_i` and `relu_i` are static
configuration inputs and must not change while data is in flight. It has
the same valid/ready and stall scheme as `sa_core`, so it can sit directly
on the `c` stream once accumulation over K is done.

## Verification

- `sim/golden/sa_golden.py`: Python model of GEMM (plain and tiled),
  im2col, convolution, requantization, and a cycle-level model of
  `sa_core` (skew, deskew, 2N - 1 latency). `check_golden.py` builds
  `sw/lib` as a shared library and checks the Python model against it.
- `sim/tb`: Verilator testbench. It links `sw/lib` unchanged and plugs the
  RTL into `gemm_i8_i32_tiled` and `conv2d_im2col_i8_i32` as a
  `gemm_tile_fn`, then compares against `gemm_i8_i32`,
  `conv2d_direct_i8_i32` and `requant_i32_to_i8`. Valid and ready are
  dropped at random. Directed tests check the exact latency, back-to-back
  throughput, the ordering of tiles and rows with two banks (a tile loads
  while rows of the previous one are in flight, the next tile waits for
  them), and that tiles sent back to back cost exactly R + N cycles each.

```sh
make -C sim/tb              # lint + build + run, N = 4
make -C sim/tb N=8
python3 sim/golden/check_golden.py --dim 4
```

CI runs both for N = 4 and 8 (`.github/workflows/rtl-tests.yml`).

The testbench also prints a rough utilization figure. For a 64 x 64 x 64
GEMM at N = 4 it is about 85% of peak, because its `gemm_tile_hw` drains the
array after every pass. Sent back to back, as the SoC sequencer does, a
64-row pass reaches 64 / (64 + 4) = 94%.

## Known limits and next steps

- **Weight load still takes N cycles per tile.** Rows are not accepted
  while a tile loads, which keeps the stream order simple. Loading a tile in
  one wide beat, or letting rows of the old tile pass during the load,
  would close the last 6% at 64 rows per pass.
- **INT32 wraps** like the C code. With INT8 inputs and zero partial sums,
  K up to 131071 cannot overflow
  (131071 x 128 x 128 < 2^31).
