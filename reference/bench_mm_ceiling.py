"""The ceiling of a bit-exact blocked SIMD matmul, against the scalar loop it would replace.

  taskset -c 3 reference/.venv/bin/python reference/bench_mm_ceiling.py

`bench/mm_ceiling/kernel.c` is one 1024^3 `matmul_nt` twice: a scalar 4-accumulator loop with
the sum order Bend's kernel uses, and a blocked AVX2 kernel (8 columns x 4 rows, packed
operands, four rotating accumulators per cell, no FMA). It prints both times, the speedup and
`max|diff|`; this builds it, requires `max|diff| == 0`, and writes
`results/bench-mm-ceiling.json` and `results/BENCH-mm-ceiling.md`.

Refuses above MAX_LOAD (default 1.0) unless FORCE=1, which records the load.
"""
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "bench/mm_ceiling/kernel.c")
REPEATS = 3
PIN = 3
LINE = re.compile(r"scalar (?P<sms>[\d.]+) ms \((?P<sg>[\d.]+) GFLOP/s\).*?"
                  r"blocked-avx2 (?P<bms>[\d.]+) ms \((?P<bg>[\d.]+) GFLOP/s\).*?"
                  r"max\|diff\| (?P<d>\S+)")


def load1():
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except OSError:
        return 0.0


def main():
    load = load1()
    max_load = float(os.environ.get("MAX_LOAD", "1.0"))
    forced = os.environ.get("FORCE") == "1"
    if load > max_load and not forced:
        print(f"refusing: load average {load} > MAX_LOAD={max_load} "
              f"(FORCE=1 runs anyway and records the load)", file=sys.stderr)
        sys.exit(2)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {PIN})

    d = tempfile.mkdtemp()
    obj, binary = os.path.join(d, "kernel.o"), os.path.join(d, "kernel")
    subprocess.run(["gcc", "-O3", "-mavx2", "-ffp-contract=off", "-fno-tree-vectorize",
                    "-c", SRC, "-o", obj], check=True)
    subprocess.run(["gcc", "-O3", "-mavx2", "-ffp-contract=off", obj, "-o", binary], check=True)

    runs = []
    for _ in range(REPEATS):
        out = subprocess.run([binary], capture_output=True, text=True, check=True).stdout.strip()
        m = LINE.search(out)
        if not m:
            raise SystemExit("no timing line in:\n" + out)
        runs.append({k: float(v) for k, v in m.groupdict().items()})

    best = min(runs, key=lambda r: r["bms"])
    if best["d"] != 0:
        raise SystemExit(f"the blocked kernel is not bit-identical: max|diff| {best['d']}")

    result = {
        "name": "mm-ceiling",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "shape": {"n": 1024, "k": 1024, "flops": 2 * 1024 ** 3},
        "load1": load,
        "forced": forced,
        "scalar": {"ms": best["sms"], "gflops": best["sg"]},
        "blocked_avx2": {"ms": best["bms"], "gflops": best["bg"]},
        "speedup": round(best["sms"] / best["bms"], 2),
        "max_diff": best["d"],
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
    }
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "bench-mm-ceiling.json"), "w") as f:
        json.dump(result, f, indent=2)

    text = "\n".join([
        "# matmul_nt 1024^3: the blocked SIMD ceiling",
        "",
        "One product, one thread: a scalar 4-accumulator loop with Bend's sum order, against a",
        "blocked AVX2 kernel (8 columns x 4 rows, packed, four rotating accumulators per cell,",
        "no FMA). Bits compared; the run fails if `max|diff|` is not 0. `make bench-mm-ceiling`",
        "writes this file.",
        "",
        f"Machine: {result['machine']['platform']} · {result['machine']['cpu_count']} CPUs", "",
        "| kernel | ms | GFLOP/s |", "|---|---:|---:|",
        f"| scalar, 4 accumulators | {best['sms']:.1f} | {best['sg']:.1f} |",
        f"| blocked AVX2, no FMA | {best['bms']:.1f} | {best['bg']:.1f} |",
        "",
        f"{result['speedup']:.2f}x, `max|diff| = {best['d']}`.",
        f"Taken at load average {load}." + (" (FORCE=1: a reference.)" if forced else ""), "",
    ])
    with open(os.path.join(out_dir, "BENCH-mm-ceiling.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
