#!/usr/bin/env python3
"""Check an accelerator benchmark log against the CPU host reference and
print speedup tables.

    compare.py <bench_cpu host bench.log> <bench_accel Ibex bench.log>
               [<bench_cpu Ibex bench.log>] [--prev <earlier bench_accel log>]

The Ibex run must report PASSED. Every GEMM and convolution output (CPU
and accelerator) must hash to the bench_cpu host value for the same case:
gemm plain/tile/accel/dma against gemm plain, conv im2col/gather against
im2col, conv gemm/tile/accel/dma/hw against conv gemm. The rq, dmarq and
hwrq outputs are INT8 and have no host counterpart; the program checks
them on target against requant_i32_to_i8 of the CPU result. Exits non-zero
on any mismatch.

Tables: GEMMs with the CPU-copy driver (gemm_i8_accel) and the DMA driver
(gemm_i8_accel_dma); convolution layers with the CPU im2col followed by
gemm_i8_accel_dma, and conv2d_i8_accel_dma, which has the DMA engine
gather the patch rows. Both with speedups, the share of the time the array
was running (busy) and the MAC utilization (MACs / (N^2 * cycles)). With
--prev (an earlier bench_accel log, for example
docs/benchmarks/accel_dma_small.txt), the speedup over its best variant is
shown: gemm_i8_accel_dma (or gemm_i8_accel in a log without it) for the
GEMMs, CPU im2col + gemm_i8_accel_dma for the layers.

With the optional third log (a bench_cpu run on Ibex, for example
docs/benchmarks/cpu_baseline_small.txt), the CPU columns and speedups use
its cycle counts instead of the CPU runs inside bench_accel. The CPU code
is the same in both programs, but it sits at different addresses, and the
GEMM inner loop's alignment alone changes it by one cycle per MAC.
"""
import re
import sys

LINE = re.compile(r"BENCH (\S+) (\S+) (\S+) cycles=(\d+) instret=(\d+) "
                  r"macs=(\d+) hash=([0-9a-f]{8})(?: busy=(\d+))?")
DIM = re.compile(r"bench_accel ACCEL_DIM=(\d+)")

# Accelerator log phase -> host reference phase.
REF_PHASE = {
    ("gemm", "plain"): "plain",
    ("gemm", "tile"): "plain",
    ("gemm", "accel"): "plain",
    ("gemm", "dma"): "plain",
    ("conv", "im2col"): "im2col",
    ("conv", "gemm"): "gemm",
    ("conv", "tile"): "gemm",
    ("conv", "accel"): "gemm",
    ("conv", "dma"): "gemm",
    ("conv", "gather"): "im2col",
    ("conv", "hw"): "gemm",
}

# Phases checked on target only (INT8 outputs).
TARGET_ONLY = ("rq", "dmarq", "hwrq")

# Phases the accelerator log must have for every host case.
PHASES = {
    "gemm": ("plain", "tile", "accel", "rq", "dma", "dmarq"),
    "conv": ("im2col", "gemm", "tile", "accel", "rq", "dma", "dmarq", "gather", "hw",
             "hwrq"),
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
                    "busy": int(m.group(8)) if m.group(8) else None,
                }
            elif line.startswith("PASSED"):
                passed = True
            d = DIM.match(line)
            if d:
                rows["dim"] = int(d.group(1))
    return rows, passed


def busy(r):
    return "" if r["busy"] is None else f"{100 * r['busy'] / r['cycles']:.0f}%"


def util(r, dim):
    return f"{100 * r['macs'] / (dim * dim * r['cycles']):.0f}%"


def gemm_table(rows, cpu, prev):
    dim = rows.get("dim", 4)
    head = ["GEMM (M x N x K)", "MACs", "CPU cycles", "tile kernel", "speedup",
            "gemm_i8_accel", "speedup", "busy", "gemm_i8_accel_dma", "speedup",
            "cycles/MAC", "busy", "MAC util.", "DMA + HW requant", "speedup"]
    if prev:
        head[10:10] = ["vs previous"]
    out = ["| " + " | ".join(head) + " |",
           "| --- |" + " ---: |" * (len(head) - 1)]
    names = [k[1] for k in rows if k[0] == "gemm" and k[2] == "plain"]
    for name in names:
        t, a, d, dq = (rows[("gemm", name, ph)] for ph in ("tile", "accel", "dma", "dmarq"))
        p = cpu[("gemm", name, "plain")]
        cells = [name.replace("x", " x "), f"{p['macs']:,}", f"{p['cycles']:,}",
                 f"{t['cycles']:,}", f"{p['cycles'] / t['cycles']:.1f}x",
                 f"{a['cycles']:,}", f"{p['cycles'] / a['cycles']:.1f}x", busy(a),
                 f"{d['cycles']:,}", f"{p['cycles'] / d['cycles']:.1f}x",
                 f"{d['cycles'] / d['macs']:.3f}", busy(d), util(d, dim),
                 f"{dq['cycles']:,}", f"{p['cycles'] / dq['cycles']:.1f}x"]
        if prev:
            old = prev.get(("gemm", name, "dma")) or prev[("gemm", name, "accel")]
            cells[10:10] = [f"{old['cycles'] / d['cycles']:.1f}x"]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def conv_table(rows, cpu, prev):
    dim = rows.get("dim", 4)
    # Layers are compared with an earlier log only if it has the DMA driver.
    if prev and not any(k[0] == "conv" and k[2] == "dma" for k in prev if k != "dim"):
        prev = None
    head = ["Layer", "MACs", "CPU total", "im2col + gemm_i8_accel_dma", "speedup",
            "im2col share", "conv2d_i8_accel_dma", "speedup", "busy", "MAC util.",
            "with HW requant", "speedup", "CPU im2col", "DMA gather", "speedup"]
    if prev:
        head[8:8] = ["vs previous"]
    out = ["| " + " | ".join(head) + " |",
           "| --- |" + " ---: |" * (len(head) - 1)]
    names = [k[1] for k in rows if k[0] == "conv" and k[2] == "gemm"]
    for name in names:
        c, d, hw, hq, ga = (rows[("conv", name, ph)]
                            for ph in ("im2col", "dma", "hw", "hwrq", "gather"))
        g = cpu[("conv", name, "gemm")]
        cpu_im2col = cpu[("conv", name, "im2col")]["cycles"]
        cpu_total = cpu_im2col + g["cycles"]
        dma = c["cycles"] + d["cycles"]
        cells = [name, f"{g['macs']:,}", f"{cpu_total:,}", f"{dma:,}",
                 f"{cpu_total / dma:.1f}x", f"{100 * c['cycles'] / dma:.0f}%",
                 f"{hw['cycles']:,}", f"{cpu_total / hw['cycles']:.1f}x", busy(hw),
                 util(hw, dim), f"{hq['cycles']:,}", f"{cpu_total / hq['cycles']:.1f}x",
                 f"{cpu_im2col:,}", f"{ga['cycles']:,}", f"{cpu_im2col / ga['cycles']:.1f}x"]
        if prev:
            old = prev[("conv", name, "im2col")]["cycles"] + prev[("conv", name, "dma")]["cycles"]
            cells[8:8] = [f"{old / hw['cycles']:.1f}x"]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    prev = None
    if "--prev" in args:
        i = args.index("--prev")
        if i + 1 >= len(args):
            sys.exit(__doc__)
        prev, _ = parse(args[i + 1])
        del args[i:i + 2]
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
    for key, got in sorted((k, v) for k, v in ibex.items() if k != "dim"):
        kind, name, phase = key
        if phase in TARGET_ONLY:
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
    for kind, name in sorted({(k[0], k[1]) for k in host if k != "dim"}):
        for phase in PHASES[kind]:
            if (kind, name, phase) not in ibex:
                errors.append(f"missing on Ibex: {kind} {name} {phase}")

    print(gemm_table(ibex, cpu, prev))
    print()
    print(conv_table(ibex, cpu, prev))
    print()
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print(f"OK: all {checked} outputs match the host reference")


if __name__ == "__main__":
    main()
