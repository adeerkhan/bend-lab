"""Causal attention in scalar C: materialized against online softmax, and how far the bits move.

  taskset -c 3 reference/.venv/bin/python reference/bench_attn_ceiling.py

`bench/attn_ceiling/kernel.c` runs one head, hd = 64, at t = 256, 1024 and 4096 three ways:
the materialized form Bend uses today (a t x t score row per query, softmax, then P . V), the
naive online-softmax form, and the blocked one (FlashAttention's algorithm: a block of keys,
one block max, one rescale of the accumulator per block). It prints each time, the ratio, the
score matrix's size and the largest relative difference from the materialized output.

This is the probe that decides whether fusing attention is worth it: the memory saving is
real but the dots dominate at hd = 64, and the online forms do extra arithmetic.
"""
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "bench/attn_ceiling/kernel.c")
PIN = 3
LINE = re.compile(r"t=\s*(?P<t>\d+)\s+materialized\s+(?P<mat>[\d.]+) ms \(\s*(?P<mb>[\d.]+) MB scores\)\s+"
                  r"online\s+(?P<on>[\d.]+) ms \(\s*(?P<onx>[\d.]+)x\)\s+blocked\s+(?P<bl>[\d.]+) ms \(\s*(?P<blx>[\d.]+)x\)\s+"
                  r"max rel (?P<rel>\S+)")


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
    binary = os.path.join(d, "kernel")
    subprocess.run(["gcc", "-O3", "-mavx2", "-ffp-contract=off", "-fno-tree-vectorize", SRC,
                    "-o", binary, "-lm"], check=True)
    out = subprocess.run([binary], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        m = LINE.search(line)
        if m:
            rows.append({k: (float(v) if k != "t" else int(v)) for k, v in m.groupdict().items()})
    if not rows:
        raise SystemExit("no timing lines in:\n" + out)

    lines = ["# Attention: materialized against online softmax (scalar C, one head, hd 64)", "",
             "`make bench-attn-ceiling` writes this file; raw output stays local.", "",
             f"Machine: {platform.platform()} · {os.cpu_count()} CPUs", "",
             "| t | scores | materialized | naive online | blocked (FlashAttention) | max rel |",
             "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['t']} | {r['mb']:.1f} MB | {r['mat']:.1f} ms | {r['on']:.1f} ms ({r['onx']:.2f}x) | "
                     f"{r['bl']:.1f} ms ({r['blx']:.2f}x) | {r['rel']} |")
    lines += ["", f"Taken at load average {load}." + (" (FORCE=1: a reference.)" if forced else ""), ""]
    text = "\n".join(lines)
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "BENCH-attn-ceiling.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
