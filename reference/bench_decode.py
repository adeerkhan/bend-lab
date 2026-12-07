"""A decode step at SmolLM2-135M's width, one row, Bend against PyTorch eager.

  taskset -c 3 reference/.venv/bin/python reference/bench_decode.py

`bench/decode/main.bend` chains rms_norm(576) -> linear(576,1536) -> silu ->
linear(1536,576) at one row, with the weights built once and threaded through the Fwd, so the
step is the arithmetic and the allocation of one 576-number output, not of the weights. This
times it against the same four ops in PyTorch eager on one thread and writes
`results/bench-decode.json` and `results/BENCH-decode.md`.

A run above the load ceiling is refused (exit 2) unless FORCE=1, which records the load with
the result; a number taken while something else builds is a reference, not a measurement.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEND = os.environ.get("BEND_BIN") or os.path.expanduser("~/.bend/bin/bend")
ENV = dict(os.environ, BEND_NO_TELEMETRY="1")
ENV_DIR = os.path.join(ROOT, ".bend", "env")
if os.path.isdir(ENV_DIR):
    ENV["BEND_LIB"] = ENV_DIR

PROGRAM = os.path.join(ROOT, "bench/decode/main.bend")
ITERS = 2000
REPEATS = 5
PIN = 3


def load1():
    try:
        with open("/proc/loadavg") as f:
            return float(f.read().split()[0])
    except OSError:
        return 0.0


def build():
    binary = os.path.join(tempfile.mkdtemp(), "mlbend-decode-bench")
    out = subprocess.run([BEND, "-o", binary, PROGRAM], capture_output=True, text=True,
                         env=ENV, cwd=ROOT, timeout=1800)
    if out.returncode != 0:
        raise SystemExit("the Bend program did not build:\n" + out.stdout + out.stderr)
    return binary


def bend_run(binary):
    out = subprocess.run([binary, str(ITERS), "+RTS", "--threads", "1", "-RTS"],
                         capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=1800)
    if out.returncode != 0:
        raise SystemExit("the Bend program did not run:\n" + out.stdout + out.stderr)
    for line in out.stdout.splitlines():
        if line.startswith("iters="):
            return int(line.split("ms=")[1]) * 1e3 / ITERS  # microseconds per step
    raise SystemExit("no iters= line in:\n" + out.stdout)


def torch_step(x, g, w1, b1, w2, b2):
    h = F.rms_norm(x, (576,), g, 1e-5)
    h = F.linear(h, w1, b1)
    h = F.silu(h)
    return F.linear(h, w2, b2)


def torch_run():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    x = torch.ones(1, 576)
    g = torch.ones(576)
    w1 = torch.zeros(1536, 576)
    b1 = torch.zeros(1536)
    w2 = torch.zeros(576, 1536)
    b2 = torch.zeros(576)
    ts = []
    for _ in range(REPEATS):
        for _ in range(20):
            torch_step(x, g, w1, b1, w2, b2)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            torch_step(x, g, w1, b1, w2, b2)
        ts.append((time.perf_counter() - t0) * 1e6 / ITERS)
    return statistics.median(ts)


def main():
    load = load1()
    max_load = float(os.environ.get("MAX_LOAD", "1.0"))
    forced = os.environ.get("FORCE") == "1"
    if load > max_load and not forced:
        print(f"refusing: load average {load} > MAX_LOAD={max_load} "
              f"(FORCE=1 runs anyway and records the load)", file=sys.stderr)
        sys.exit(2)  # scripts/bench_ab.sh's convention for "not a measurement"

    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {PIN})

    binary = build()
    bend = min(bend_run(binary) for _ in range(REPEATS))
    ref = torch_run()

    result = {
        "name": "decode-step",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "shape": {"rows": 1, "d": 576, "ff": 1536,
                  "ops": ["rms_norm", "linear", "silu", "linear"]},
        "iters": ITERS,
        "load1": load,
        "forced": forced,
        "bend": {"us_per_step": round(bend, 1)},
        "torch": {"us_per_step": round(ref, 1), "threads": 1},
        "ratio": round(bend / ref, 2),
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(),
                    "python": platform.python_version(), "torch": torch.__version__},
    }
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "bench-decode.json"), "w") as f:
        json.dump(result, f, indent=2)

    caveat = (f"\nTaken at load average {load} (FORCE=1: a reference, not an idle measurement)."
              if forced else f"\nTaken at load average {load}.")
    text = "\n".join([
        "# Decode step: one row, Bend against PyTorch",
        "",
        "One row, SmolLM2-135M's width: `rms_norm(576)` -> `linear(576,1536)` -> `silu` ->",
        "`linear(1536,576)`, weights built once, one thread pinned. `make bench-decode`",
        "writes this file and `results/bench-decode.json`.",
        "",
        f"Machine: {result['machine']['platform']} · {result['machine']['cpu_count']} CPUs · "
        f"torch {result['machine']['torch']}",
        "",
        "| step | Bend | PyTorch eager | Bend/PyTorch |",
        "|---|---:|---:|---:|",
        f"| 4 ops, 1 row | {bend:.1f} us | {ref:.1f} us | {result['ratio']:.2f}x |",
        caveat,
        "",
    ])
    with open(os.path.join(out_dir, "BENCH-decode.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
