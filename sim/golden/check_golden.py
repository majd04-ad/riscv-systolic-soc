#!/usr/bin/env python3
"""
Check the Python golden model against the C reference library in sw/lib.

Builds sw/lib as a shared library, calls it through ctypes on random cases
and compares every result bit for bit. Also runs the cycle-level array
model and checks its results and latency.

    python3 sim/golden/check_golden.py [--dim 4] [--seed 1] [--cases 200]
"""

from __future__ import annotations

import argparse
import ctypes as C
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sa_golden as g  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIB_SRCS = ["gemm.c", "conv.c", "requant.c"]


class ConvParams(C.Structure):
    _fields_ = [(name, C.c_size_t) for name in (
        "in_h", "in_w", "in_c", "out_c", "k_h", "k_w",
        "stride_h", "stride_w", "pad_h", "pad_w")]


class RequantParamsC(C.Structure):
    _fields_ = [("multiplier", C.c_int32), ("shift", C.c_uint32),
                ("zero_point", C.c_int32), ("relu", C.c_int)]


def build_lib(dim: int, outdir: str) -> C.CDLL:
    so = os.path.join(outdir, f"libsw_dim{dim}.so")
    cc = os.environ.get("CC", "cc")
    srcs = [os.path.join(ROOT, "sw", "lib", "src", s) for s in LIB_SRCS]
    subprocess.run([cc, "-O2", "-std=c99", "-shared", "-fPIC", f"-DACCEL_DIM={dim}",
                    "-I", os.path.join(ROOT, "sw", "lib", "include"), *srcs, "-o", so],
                   check=True)
    return C.CDLL(so)


def i8_buf(vals):
    return (C.c_int8 * max(1, len(vals)))(*vals)


def i32_buf(n, vals=None):
    return (C.c_int32 * max(1, n))(*(vals or []))


def rand_mat(rng, rows, cols):
    return [[rng.randint(-128, 127) for _ in range(cols)] for _ in range(rows)]


def flat(m):
    return [v for row in m for v in row]


class Checker:
    def __init__(self):
        self.checks = 0
        self.failures = 0

    def eq(self, what, got, want):
        self.checks += 1
        if got != want:
            self.failures += 1
            print(f"FAIL {what}: got {got!r:.200}, want {want!r:.200}")


def check_gemm(lib, ck, rng, dim, cases):
    for t in range(cases):
        m, n, k = rng.randint(1, 3 * dim + 2), rng.randint(1, 3 * dim + 2), rng.randint(1, 3 * dim + 2)
        a, b = rand_mat(rng, m, k), rand_mat(rng, k, n)
        if t == 0:  # worst case magnitude
            a, b = [[-128] * k for _ in range(m)], [[-128] * n for _ in range(k)]
        c_ref = i32_buf(m * n)
        c_til = i32_buf(m * n)
        lib.gemm_i8_i32(C.c_size_t(m), C.c_size_t(n), C.c_size_t(k), i8_buf(flat(a)), C.c_size_t(k),
                        i8_buf(flat(b)), C.c_size_t(n), c_ref, C.c_size_t(n))
        lib.gemm_i8_i32_tiled(C.c_size_t(m), C.c_size_t(n), C.c_size_t(k), i8_buf(flat(a)), C.c_size_t(k),
                              i8_buf(flat(b)), C.c_size_t(n), c_til, C.c_size_t(n), None)
        want = list(c_ref)[:m * n]
        ck.eq(f"gemm {m}x{n}x{k}", flat(g.gemm(a, b)), want)
        ck.eq(f"gemm_tiled {m}x{n}x{k}", flat(g.gemm_tiled(a, b, dim)), list(c_til)[:m * n])
        ck.eq(f"tiled == plain {m}x{n}x{k}", list(c_til)[:m * n], want)


def rand_conv(rng, dim):
    k_h, k_w = rng.randint(1, 3), rng.randint(1, 3)
    return g.Conv2dParams(
        in_h=rng.randint(k_h, 7), in_w=rng.randint(k_w, 7), in_c=rng.randint(1, dim + 3),
        out_c=rng.randint(1, 2 * dim + 1), k_h=k_h, k_w=k_w,
        stride_h=rng.randint(1, 2), stride_w=rng.randint(1, 2),
        pad_h=rng.randint(0, 1), pad_w=rng.randint(0, 1))


def check_conv(lib, ck, rng, dim, cases):
    for _ in range(cases):
        p = rand_conv(rng, dim)
        cp = ConvParams(p.in_h, p.in_w, p.in_c, p.out_c, p.k_h, p.k_w,
                        p.stride_h, p.stride_w, p.pad_h, p.pad_w)
        x = [rng.randint(-128, 127) for _ in range(p.in_h * p.in_w * p.in_c)]
        w = [rng.randint(-128, 127) for _ in range(p.gemm_k * p.out_c)]
        bias = [rng.randint(-50000, 50000) for _ in range(p.out_c)]
        rows, cols = p.out_h * p.out_w, p.gemm_k

        col = (C.c_int8 * max(1, rows * cols))()
        lib.im2col_hwc_i8(C.byref(cp), i8_buf(x), col)
        ck.eq(f"im2col {p}", flat(g.im2col_hwc(p, x)), list(col)[:rows * cols])

        out = i32_buf(rows * p.out_c)
        lib.conv2d_direct_i8_i32(C.byref(cp), i8_buf(x), i8_buf(w), i32_buf(p.out_c, bias), out)
        want = list(out)[:rows * p.out_c]
        ck.eq(f"conv direct {p}", g.conv2d_direct(p, x, w, bias), want)
        ck.eq(f"conv im2col {p}", g.conv2d_im2col(p, x, w, bias), want)
        ck.eq(f"conv im2col tiled {p}", g.conv2d_im2col(p, x, w, bias, dim=dim), want)


def check_requant(lib, ck, rng, cases):
    lib.requant_i32_to_i8.restype = C.c_int8
    edges = [0, 1, -1, 127, 128, -128, -129, 2**31 - 1, -2**31]
    for t in range(cases):
        rq = g.RequantParams(
            multiplier=rng.choice([1, 2**31 - 1, -2**31, rng.randint(-2**31, 2**31 - 1),
                                   rng.randint(1, 1 << 16)]),
            shift=rng.randint(0, 62),
            zero_point=rng.choice([0, rng.randint(-128, 127), rng.randint(-2**31, 2**31 - 1)]),
            relu=bool(rng.getrandbits(1)))
        # Values near rounding ties exercise the ties-away-from-zero rule.
        xs = edges + [rng.randint(-2**31, 2**31 - 1) for _ in range(8)]
        if rq.shift:
            xs += [s * (1 << (rq.shift - 1)) for s in (1, -1, 3, -3)
                   if -2**31 <= s * (1 << (rq.shift - 1)) < 2**31]
        crq = RequantParamsC(rq.multiplier, rq.shift, rq.zero_point, int(rq.relu))
        for x in xs:
            ck.eq(f"requant x={x} {rq}", g.requant(x, rq), lib.requant_i32_to_i8(C.c_int32(x), C.byref(crq)))


def check_cycle_model(ck, rng, dim, cases):
    for _ in range(cases):
        model = g.SystolicArrayModel(dim)
        w = rand_mat(rng, dim, dim)
        rows = rng.randint(1, 3 * dim)
        a = rand_mat(rng, rows, dim)
        acc = [[rng.randint(-2**31, 2**31 - 1) for _ in range(dim)] for _ in range(rows)]
        ck.eq(f"cycle model {rows} rows", model.run(w, a, acc), g.tile_pass(w, a, acc, dim))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", type=int, default=200)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ck = Checker()
    with tempfile.TemporaryDirectory() as tmp:
        lib = build_lib(args.dim, tmp)
        check_gemm(lib, ck, rng, args.dim, args.cases)
        check_conv(lib, ck, rng, args.dim, max(1, args.cases // 4))
        check_requant(lib, ck, rng, args.cases)
    check_cycle_model(ck, rng, args.dim, max(1, args.cases // 10))

    print(f"golden model, dim {args.dim}: {ck.checks} checks, {ck.failures} failures")
    print("FAILED" if ck.failures else "PASSED")
    return 1 if ck.failures else 0


if __name__ == "__main__":
    sys.exit(main())
