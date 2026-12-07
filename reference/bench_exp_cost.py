"""`F32.exp` in the C lane is `(f32)exp(double)`; this measures what the float overload would save.

  taskset -c 3 reference/.venv/bin/python reference/bench_exp_cost.py

`bench/exp_cost/kernel.c` runs 4,194,304 cells through `(f32)exp((double)x)` and through
`expf(x)`, then the same for `tanh`/`tanhf`, and prints ms and ns per cell. This builds it and
writes `results/bench-exp-cost.json` and `results/BENCH-exp-cost.md`.

The emitted C it is the consequence of (bendlang/bend#2380):

    bend silu.bend -o silu.c && grep -n 'exp(' silu.c
    1383:    Term _a_1 = f32_rewrap((f32)exp(f32_unbox(_a_0)));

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
SRC = os.path.join(ROOT, "bench/exp_cost/kernel.c")
REPEATS = 3
PIN = 3
LINE = re.compile(r"exp\(double\) (?P<dm>[\d.]+) ms \((?P<dn>[\d.]+) ns/cell\)\s+"
                  r"expf (?P<fm>[\d.]+) ms \((?P<fn>[\d.]+) ns/cell\)\s+ratio (?P<er>[\d.]+)x")
TLINE = re.compile(r"tanh\(double\) (?P<dm>[\d.]+) ms \((?P<dn>[\d.]+) ns/cell\)\s+"
                   r"tanhf (?P<fm>[\d.]+) ms \((?P<fn>[\d.]+) ns/cell\)\s+ratio (?P<tr>[\d.]+)x")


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
    binary = os.path.join(d, "exp_cost")
    subprocess.run(["gcc", "-O2", SRC, "-o", binary, "-lm"], check=True)

    best = None
    for _ in range(REPEATS):
        out = subprocess.run([binary], capture_output=True, text=True, check=True).stdout
        m, t = LINE.search(out), TLINE.search(out)
        if not m or not t:
            raise SystemExit("no timing lines in:\n" + out)
        # separate namespaces: both patterns use dm/dn/fm/fn
        got = {f"e_{k}": float(v) for k, v in m.groupdict().items()}
        got.update({f"t_{k}": float(v) for k, v in t.groupdict().items()})
        if best is None or got["e_dm"] < best["e_dm"]:
            best = got

    result = {
        "name": "exp-cost",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "cells": 4096 * 1024,
        "load1": load,
        "forced": forced,
        "exp": {"double_ms": best["e_dm"], "double_ns_cell": best["e_dn"],
                "float_ms": best["e_fm"], "float_ns_cell": best["e_fn"], "ratio": best["e_er"]},
        "tanh": {"double_ms": best["t_dm"], "double_ns_cell": best["t_dn"],
                 "float_ms": best["t_fm"], "float_ns_cell": best["t_fn"], "ratio": best["t_tr"]},
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
    }
    # the tanh row reuses group names, so read it from the raw match order instead
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "bench-exp-cost.json"), "w") as f:
        json.dump(result, f, indent=2)

    text = "\n".join([
        "# `F32.exp`: the double round trip against the float overload",
        "",
        "4,194,304 cells, one thread, `-O2`, values in [-2, 2]. The C lane emits",
        "`(f32)exp(f32_unbox(x))` today (bendlang/bend#2380), while the GPU lane takes the float",
        "overload. `make bench-exp-cost` writes this file.", "",
        f"Machine: {result['machine']['platform']} · {result['machine']['cpu_count']} CPUs", "",
        "| | ms | ns/cell |", "|---|---:|---:|",
        f"| `(f32)exp((double)x)` | {best['e_dm']:.1f} | {best['e_dn']:.2f} |",
        f"| `expf(x)` | {best['e_fm']:.1f} | {best['e_fn']:.2f} |",
        f"| `(f32)tanh((double)x)` | {best['t_dm']:.1f} | {best['t_dn']:.2f} |",
        f"| `tanhf(x)` | {best['t_fm']:.1f} | {best['t_fn']:.2f} |",
        "",
        f"**{best['e_er']}x** on `exp`, **{best['t_tr']}x** on `tanh`.", "",
        f"Taken at load average {load}." + (" (FORCE=1: a reference.)" if forced else ""), "",
    ])
    with open(os.path.join(out_dir, "BENCH-exp-cost.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
