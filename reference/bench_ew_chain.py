"""A three-op elementwise chain, fused into one pass against three passes.

  taskset -c 3 reference/.venv/bin/python reference/bench_ew_chain.py

`bench/ew_chain/main.bend` applies f3(f2(f1(x))) once per iteration to the previous output, two
ways: as one `Ew.map` with the three ops composed per cell, and as three `Ew.map` passes with two
materialised intermediates. It does this for two chains, so the measurement says where fusion
pays: `silu, *3, +1` (a transcendental in it) and three negations (pure traffic). Each run prints
the sum of the output's column sums, so the bits are compared and not assumed.

Writes `results/bench-ew-chain.json` and `results/BENCH-ew-chain.md`, and refuses above
MAX_LOAD (default 1.0) unless FORCE=1, which records the load.
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEND = os.environ.get("BEND_BIN") or os.path.expanduser("~/.bend/bin/bend")
ENV = dict(os.environ, BEND_NO_TELEMETRY="1")
ENV_DIR = os.path.join(ROOT, ".bend", "env")
if os.path.isdir(ENV_DIR):
    ENV["BEND_LIB"] = ENV_DIR

PROGRAM = os.path.join(ROOT, "bench/ew_chain/main.bend")
ITERS = 5
REPEATS = 3
PIN = 3
PAIRS = (("silu", "fused", "unfused"), ("neg", "neg-fused", "neg-unfused"))


def load1():
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except OSError:
        return 0.0


def build():
    binary = os.path.join(tempfile.mkdtemp(), "mlbend-ew-chain")
    out = subprocess.run([BEND, "-o", binary, PROGRAM], capture_output=True, text=True,
                         env=ENV, cwd=ROOT, timeout=1800)
    if out.returncode != 0:
        raise SystemExit("the Bend program did not build:\n" + out.stdout + out.stderr)
    return binary


def run(binary):
    out = subprocess.run([binary, str(ITERS), "+RTS", "--threads", "1", "-RTS"],
                         capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=1800)
    if out.returncode != 0:
        raise SystemExit("the Bend program did not run:\n" + out.stdout + out.stderr)
    got = {}
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].startswith("ms=") and parts[2].startswith("sum="):
            got[parts[0]] = (int(parts[1][3:]), int(parts[2][4:]))
    return got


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

    binary = build()
    best, sums = {}, {}
    for _ in range(REPEATS):
        got = run(binary)
        for tag, (ms, s) in got.items():
            best[tag] = min(best.get(tag, 10**9), ms)
            sums[tag] = s

    rows, bad = [], []
    for name, a, b in PAIRS:
        if a not in best or b not in best:
            bad.append(f"{name}: missing a timing")
            continue
        if sums[a] != sums[b]:
            bad.append(f"{name}: the fused and unfused sums differ ({sums[a]} against {sums[b]})")
        fa, fb = best[a] / ITERS, best[b] / ITERS
        rows.append({"chain": name, "fused_ms": round(fa, 3), "unfused_ms": round(fb, 3),
                     "speedup": round(fb / fa, 2) if fa else None})
    if bad:
        print("\n".join(bad))
        raise SystemExit("FAIL")

    result = {
        "name": "ew-chain",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "shape": {"rows": 4096, "cols": 1024, "cells": 4096 * 1024, "iters": ITERS},
        "load1": load,
        "forced": forced,
        "chains": rows,
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(),
                    "python": platform.python_version()},
    }
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "bench-ew-chain.json"), "w") as f:
        json.dump(result, f, indent=2)

    lines = ["# Elementwise chains: one fused pass against three", "",
             "4096x1024 per iteration, one thread pinned, the same input to both, and the",
             "output's column-sum checksum compared so the bits are gated. `make bench-ew-chain`",
             "writes this file.", "",
             f"Machine: {result['machine']['platform']} · {result['machine']['cpu_count']} CPUs", "",
             "| chain | fused | three passes | speedup |", "|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['chain']} | {r['fused_ms']:.2f} ms | {r['unfused_ms']:.2f} ms | {r['speedup']:.2f}x |")
    lines += ["", f"Taken at load average {load}." + (" (FORCE=1: a reference.)" if forced else ""), ""]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "BENCH-ew-chain.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
