#!/usr/bin/env python3
"""Check an accelerator benchmark log against the CPU host reference and
print speedup tables.

    compare.py <bench_cpu host bench.log> <bench_accel Ibex bench.log>
               [<bench_cpu Ibex bench.log>]

The Ibex run must report PASSED. Every GEMM and convolution output (CPU
and accelerator) must hash to the bench_cpu host value for the same case:
gemm plain/tile/accel against gemm plain, conv im2col against im2col,
conv gemm/tile/accel against conv gemm. The rq outputs are INT8 and have no
host counterpart; the program checks them on target against
requant_i32_to_i8 of the CPU result. Exits non-zero on any mismatch.

With the optional third log (a bench_cpu run on Ibex, for example
docs/benchmarks/cpu_baseline_small.txt), the CPU columns and speedups use
its cycle counts instead of the CPU runs inside bench_accel. The CPU code
is the same in both programs, but it sits at different addresses, and the
GEMM inner loop's alignment alone changes it by one cycle per MAC.
"""
import re
import sys

LINE = re.compile(r"BENCH (\S+) (\S+) (\S+) cycles=(\d+) instret=(\d+) "
                  r"macs=(\d+) hash=([0-9a-f]{8})")

# Accelerator log phase -> host reference phase.
REF_PHASE = {
    ("gemm", "plain"): "plain",
    ("gemm", "tile"): "plain",
    ("gemm", "accel"): "plain",
    ("conv", "im2col"): "im2col",
    ("conv", "gemm"): "gemm",
    ("conv", "tile"): "gemm",
    ("conv", "accel"): "gemm",
}

# Phases the accelerator log must have for every host case.
PHASES = {
    "gemm": ("plain", "tile", "accel", "rq"),
    "conv": ("im2col", "gemm", "tile", "accel", "rq"),
}


def parse(path):
    rows = {}
    passed = False
    with open(path) as f:
        for line in f:
            m = LINE.match(line)
            if m:
                kind, name, phase = m.group(1, 2, 3)
                rows[(kind, name, phase)] = {
                    "cycles": int(m.group(4)),
                    "instret": int(m.group(5)),
                    "macs": int(m.group(6)),
                    "hash": m.group(7),
                }
            elif line.startswith("PASSED"):
                passed = True
    return rows, passed


def gemm_table(rows, cpu):
    out = ["| GEMM (M x N x K) | MACs | CPU cycles | tile kernel cycles | "
           "speedup | gemm_i8_accel cycles | speedup | cycles/MAC | "
           "with HW requant | speedup |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    names = [k[1] for k in rows if k[0] == "gemm" and k[2] == "plain"]
    for name in names:
        t, a, q = (rows[("gemm", name, ph)] for ph in ("tile", "accel", "rq"))
        p = cpu[("gemm", name, "plain")]
        out.append(f"| {name.replace('x', ' x ')} | {p['macs']:,} | "
                   f"{p['cycles']:,} | {t['cycles']:,} | "
                   f"{p['cycles'] / t['cycles']:.1f}x | {a['cycles']:,} | "
                   f"{p['cycles'] / a['cycles']:.1f}x | "
                   f"{a['cycles'] / a['macs']:.2f} | {q['cycles']:,} | "
                   f"{p['cycles'] / q['cycles']:.1f}x |")
    return "\n".join(out)


def conv_table(rows, cpu):
    out = ["| Layer | MACs | im2col | CPU GEMM | CPU total | "
           "conv2d_im2col + tile kernel | speedup | im2col + gemm_i8_accel | "
           "speedup | im2col share |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    names = [k[1] for k in rows if k[0] == "conv" and k[2] == "gemm"]
    for name in names:
        c, t, a = (rows[("conv", name, ph)] for ph in ("im2col", "tile", "accel"))
        g = cpu[("conv", name, "gemm")]
        cpu_total = cpu[("conv", name, "im2col")]["cycles"] + g["cycles"]
        acc = c["cycles"] + a["cycles"]
        out.append(f"| {name} | {g['macs']:,} | {c['cycles']:,} | "
                   f"{g['cycles']:,} | {cpu_total:,} | {t['cycles']:,} | "
                   f"{cpu_total / t['cycles']:.1f}x | {acc:,} | "
                   f"{cpu_total / acc:.1f}x | "
                   f"{100 * c['cycles'] / acc:.0f}% |")
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    if len(args) not in (2, 3):
        sys.exit(__doc__)
    host, host_passed = parse(args[0])
    ibex, passed = parse(args[1])
    cpu = ibex
    if len(args) == 3:
        cpu, cpu_passed = parse(args[2])
        if not cpu_passed:
            sys.exit(f"{args[2]}: CPU baseline did not report PASSED")

    errors = []
    if not host or not host_passed:
        sys.exit(f"{args[0]}: host reference is empty or did not report PASSED")
    if not ibex:
        sys.exit(f"{args[1]}: no BENCH lines")
    if not passed:
        errors.append("Ibex run did not report PASSED")
    checked = 0
    for (kind, name, phase), got in sorted(ibex.items()):
        if phase == "rq":
            continue
        ref_phase = REF_PHASE.get((kind, phase))
        ref = host.get((kind, name, ref_phase)) if ref_phase else None
        if ref is None:
            errors.append(f"no host reference for {kind} {name} {phase}")
        elif got["hash"] != ref["hash"]:
            errors.append(f"hash mismatch {kind} {name} {phase}: "
                          f"ibex {got['hash']} host {ref['hash']}")
        else:
            checked += 1
    for kind, name in sorted({(k, n) for k, n, _ in host}):
        for phase in PHASES[kind]:
            if (kind, name, phase) not in ibex:
                errors.append(f"missing on Ibex: {kind} {name} {phase}")

    print(gemm_table(ibex, cpu))
    print()
    print(conv_table(ibex, cpu))
    print()
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print(f"OK: all {checked} outputs match the host reference")


if __name__ == "__main__":
    main()
