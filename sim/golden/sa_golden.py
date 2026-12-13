"""
Python golden model of the systolic array accelerator.

Bit-exact with the C reference library in sw/lib (same conventions, same
rounding), so either can be used to check RTL results:

  * GEMM: C (M x N) = A (M x K) * B (K x N), INT8 inputs, INT32 results.
    B holds the weights, which stay in the array (weight-stationary).
  * Tensors: HWC activations, HWIO weights; im2col turns a convolution into
    one GEMM with the weights as the K x out_c B matrix.
  * Requantization: clamp(round(x * multiplier / 2^shift) + zero_point),
    round to nearest with ties away from zero, optional ReLU.

Matrices are lists of rows of Python ints. Python ints never overflow, so
INT32 wraparound is applied explicitly where the C code relies on it.

The module also has a cycle-level model of the array (SystolicArrayModel)
that mirrors rtl/accel/sa_core.sv register for register: input skew,
weight-stationary PE grid, output deskew and the 2N-1 cycle latency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

Matrix = List[List[int]]


def wrap_i32(x: int) -> int:
    """Two's complement wraparound to INT32, as the hardware accumulator does."""
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


def check_i8(x: int) -> int:
    if not -128 <= x <= 127:
        raise ValueError(f"{x} is not an INT8 value")
    return x


# --------------------------------------------------------------------------
# GEMM
# --------------------------------------------------------------------------

def gemm(a: Matrix, b: Matrix) -> Matrix:
    """Plain GEMM, the reference result (gemm_i8_i32)."""
    m, k = len(a), len(b)
    n = len(b[0]) if k else 0
    return [[wrap_i32(sum(a[i][p] * b[p][j] for p in range(k))) for j in range(n)]
            for i in range(m)]


def tile_pass(w: Matrix, a_rows: Matrix, acc: Matrix, dim: int) -> Matrix:
    """
    One weight-stationary pass of a dim x dim array, as the hardware runs it.

    w is the full dim x dim weight tile (zero-padded at matrix edges),
    a_rows has one row of dim activations per input beat and acc the dim
    partial sums that enter the top of the array with it. Returns, for each
    beat, acc[j] + sum_p a[p] * w[p][j].
    """
    return [[wrap_i32(acc_row[j] + sum(a_row[p] * w[p][j] for p in range(dim)))
             for j in range(dim)]
            for a_row, acc_row in zip(a_rows, acc)]


def gemm_tiled(a: Matrix, b: Matrix, dim: int) -> Matrix:
    """
    GEMM split into dim x dim weight tiles in the hardware's order
    (gemm_i8_i32_tiled): for each column block of B, for each row block,
    load the weight tile and stream every row of A through it.
    """
    m, k = len(a), len(b)
    n = len(b[0]) if k else 0
    c = [[0] * n for _ in range(m)]

    for n0 in range(0, n, dim):
        nv = min(dim, n - n0)
        for k0 in range(0, k, dim):
            kv = min(dim, k - k0)
            w = [[b[k0 + p][n0 + j] if p < kv and j < nv else 0 for j in range(dim)]
                 for p in range(dim)]
            a_rows = [[a[i][k0 + p] if p < kv else 0 for p in range(dim)] for i in range(m)]
            acc = [[c[i][n0 + j] if j < nv else 0 for j in range(dim)] for i in range(m)]
            out = tile_pass(w, a_rows, acc, dim)
            for i in range(m):
                for j in range(nv):
                    c[i][n0 + j] = out[i][j]
    return c


# --------------------------------------------------------------------------
# Convolution
# --------------------------------------------------------------------------

@dataclass
class Conv2dParams:
    in_h: int
    in_w: int
    in_c: int
    out_c: int
    k_h: int
    k_w: int
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0

    @staticmethod
    def _out_dim(size: int, k: int, stride: int, pad: int) -> int:
        padded = size + 2 * pad
        if stride == 0 or k == 0 or k > padded:
            return 0
        return (padded - k) // stride + 1

    @property
    def out_h(self) -> int:
        return self._out_dim(self.in_h, self.k_h, self.stride_h, self.pad_h)

    @property
    def out_w(self) -> int:
        return self._out_dim(self.in_w, self.k_w, self.stride_w, self.pad_w)

    @property
    def gemm_k(self) -> int:
        return self.k_h * self.k_w * self.in_c


def _pixel(p: Conv2dParams, x: Sequence[int], py: int, px: int, c: int) -> int:
    """Input value at padded-frame coordinates, 0 in the padding."""
    iy, ix = py - p.pad_h, px - p.pad_w
    if 0 <= iy < p.in_h and 0 <= ix < p.in_w:
        return x[(iy * p.in_w + ix) * p.in_c + c]
    return 0


def im2col_hwc(p: Conv2dParams, x: Sequence[int]) -> Matrix:
    """Patch matrix, (out_h * out_w) x (k_h * k_w * in_c), rows in (ky, kx, c) order."""
    rows = []
    for oy in range(p.out_h):
        for ox in range(p.out_w):
            rows.append([_pixel(p, x, oy * p.stride_h + ky, ox * p.stride_w + kx, c)
                         for ky in range(p.k_h)
                         for kx in range(p.k_w)
                         for c in range(p.in_c)])
    return rows


def hwio_as_matrix(p: Conv2dParams, w: Sequence[int]) -> Matrix:
    """HWIO weights are already the K x out_c B matrix, row-major."""
    return [list(w[r * p.out_c:(r + 1) * p.out_c]) for r in range(p.gemm_k)]


def conv2d_direct(p: Conv2dParams, x: Sequence[int], w: Sequence[int],
                  bias: Optional[Sequence[int]] = None) -> List[int]:
    """Convolution from the definition; HWC INT32 output, flattened."""
    out = []
    for oy in range(p.out_h):
        for ox in range(p.out_w):
            for oc in range(p.out_c):
                acc = bias[oc] if bias is not None else 0
                for ky in range(p.k_h):
                    for kx in range(p.k_w):
                        for c in range(p.in_c):
                            v = _pixel(p, x, oy * p.stride_h + ky, ox * p.stride_w + kx, c)
                            acc += v * w[((ky * p.k_w + kx) * p.in_c + c) * p.out_c + oc]
                out.append(wrap_i32(acc))
    return out


def conv2d_im2col(p: Conv2dParams, x: Sequence[int], w: Sequence[int],
                  bias: Optional[Sequence[int]] = None, dim: Optional[int] = None) -> List[int]:
    """Convolution as im2col + GEMM (tiled for a dim x dim array if dim is given)."""
    col = im2col_hwc(p, x)
    b = hwio_as_matrix(p, w)
    c = gemm_tiled(col, b, dim) if dim else gemm(col, b)
    return [wrap_i32(v + (bias[oc] if bias is not None else 0))
            for row in c for oc, v in enumerate(row)]


# --------------------------------------------------------------------------
# Requantization
# --------------------------------------------------------------------------

@dataclass
class RequantParams:
    multiplier: int   # INT32
    shift: int        # 0..62
    zero_point: int   # INT32
    relu: bool = False


def requant(x: int, rq: RequantParams) -> int:
    """INT32 -> INT8, bit-exact with requant_i32_to_i8."""
    prod = x * rq.multiplier
    mag = abs(prod)
    if rq.shift > 0:
        mag = (mag + (1 << (rq.shift - 1))) >> rq.shift
    y = (-mag if prod < 0 else mag) + rq.zero_point
    lo = max(-128, rq.zero_point) if rq.relu else -128
    if y < lo:
        y = lo
    if y > 127:
        y = 127
    return y


# --------------------------------------------------------------------------
# Cycle-level model of sa_core
# --------------------------------------------------------------------------

class SystolicArrayModel:
    """
    Register-level model of rtl/accel/sa_core.sv with no back-pressure.

    PE (r, c) holds weight w[r][c]. Activation a[r] enters row r on the left
    after an r-cycle skew and moves one PE right per cycle; the partial sum
    for column c enters at the top after a c-cycle skew and moves one PE
    down per cycle, adding a * w at each PE. Column c leaves the bottom row
    c cycles late, so it is delayed another N-1-c cycles to realign. A row
    accepted in cycle t comes out in cycle t + 2N - 1.
    """

    def __init__(self, dim: int):
        self.n = dim
        self.latency = 2 * dim - 1
        self.w = [[0] * dim for _ in range(dim)]
        self.a_q = [[0] * dim for _ in range(dim)]     # PE activation registers
        self.p_q = [[0] * dim for _ in range(dim)]     # PE partial-sum registers
        self.a_skew = [[0] * r for r in range(dim)]    # row r: r stages
        self.acc_skew = [[0] * c for c in range(dim)]  # column c: c stages
        self.deskew = [[0] * (dim - 1 - c) for c in range(dim)]
        # Valid bit of each pipeline stage, as (tag,) for a row or None for
        # a bubble, so that a row tagged None still counts as valid.
        self.vld: List[Optional[tuple]] = [None] * self.latency

    def load_weights(self, w: Matrix) -> None:
        if any(v is not None for v in self.vld):
            raise RuntimeError("weights can only change while the array is empty")
        self.w = [[check_i8(v) for v in row] for row in w]

    @staticmethod
    def _shift(line: List[int], d: int) -> None:
        """Clock a delay line: d enters stage 0, the oldest value drops out."""
        line[1:] = line[:-1]
        line[0] = d

    def step(self, a: Optional[Sequence[int]] = None, acc: Optional[Sequence[int]] = None,
             tag: object = None):
        """
        Advance one clock. a/acc are the row presented this cycle (None for a
        bubble). Returns (tag, result) once a row's result reaches the
        outputs, or None.
        """
        n = self.n
        valid = a is not None
        a = [check_i8(v) for v in a] if valid else [0] * n
        acc = list(acc) if valid and acc is not None else [0] * n

        # Values seen at the PE inputs this cycle (outputs of the delay lines,
        # or the input port itself where the delay is zero).
        a_in = [self.a_skew[r][-1] if r else a[0] for r in range(n)]
        acc_in = [self.acc_skew[c][-1] if c else acc[0] for c in range(n)]

        new_a = [[0] * n for _ in range(n)]
        new_p = [[0] * n for _ in range(n)]
        for r in range(n):
            for c in range(n):
                left = a_in[r] if c == 0 else self.a_q[r][c - 1]
                above = acc_in[c] if r == 0 else self.p_q[r - 1][c]
                new_a[r][c] = left
                new_p[r][c] = wrap_i32(above + left * self.w[r][c])

        for c in range(n):
            if self.deskew[c]:
                self._shift(self.deskew[c], self.p_q[n - 1][c])
        for r in range(1, n):
            self._shift(self.a_skew[r], a[r])
        for c in range(1, n):
            self._shift(self.acc_skew[c], acc[c])
        self.a_q, self.p_q = new_a, new_p

        self.vld[1:] = self.vld[:-1]
        self.vld[0] = (tag,) if valid else None
        # After this clock edge the outputs hold the row whose valid bit is
        # now in the last stage; it is visible from the next cycle on.
        done = self.vld[-1]
        if done is None:
            return None
        return done[0], self._outputs()

    def _outputs(self) -> List[int]:
        n = self.n
        return [self.deskew[c][-1] if self.deskew[c] else self.p_q[n - 1][c] for c in range(n)]

    def run(self, w: Matrix, a_rows: Matrix, acc: Optional[Matrix] = None) -> Matrix:
        """Load w, stream a_rows back to back, return results in order."""
        self.load_weights(w)
        acc = acc or [[0] * self.n for _ in a_rows]
        results = {}
        cycle = 0
        while len(results) < len(a_rows):
            i = cycle
            if i < len(a_rows):
                r = self.step(a_rows[i], acc[i], tag=(i, cycle))
            else:
                r = self.step()
            if r is not None:
                (row, t_in), res = r
                # The row is visible on the output from the next cycle on.
                assert cycle + 1 - t_in == self.latency, (cycle, t_in)
                results[row] = res
            cycle += 1
        return [results[i] for i in range(len(a_rows))]
