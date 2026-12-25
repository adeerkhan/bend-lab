"""CPU copy budgets for six BendTorch layers, plus injected-clone controls.

  reference/.venv/bin/python reference/test_copy_layers.py

Compares outputs with float64 references on two small 1x2 inputs. Counts
blk_copy calls in temporary emitted C. Only the listed one-thread CPU fixture
is measured; no timing or GPU traffic is claimed.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BEND = Path(os.environ.get("BEND_BIN") or Path.home() / ".bend/bin/bend")
TOL = 2e-5

HEADER = """import Base
import bendtorch@2.1.0.0/main.bend as T
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

def cells(m: TA.ML<1n, 2n>) -> String:
  match m:
    case TA.ML{mat, xs}:
      List.show(&2, F32, v => F32.show(v), xs)

def show(m: TA.Mat<1n, 2n>) -> String:
  cells(TA.Mat.to_list(1n, 2n, m))

def discard_twin(p: TA.MM2<1n, 2n>) -> TA.Mat<1n, 2n>:
  match p:
    case TA.MM2{a, b}:
      a

def run(f: T.Fwd<PTYPE, TA.Mat<1n, 2n>, STYPE>) -> String:
  match f:
    case T.Fwd{p, y, s}:
      show(y)

def main() -> IO(Unit):
  x = TA.Mat.from_list(1n, 2n, INPUT)
  IO.print(run(BODY))
"""

CASES = {
    "relu": ("Unit", "TA.Mat<1n, 2n>", 1,
             "T.Layer.fwd(Unit, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, "
             "T.ReLU(1n, 2n), Unit{}, ARG)"),
    "linear": ("T.Lin<2n, 2n>", "TA.Mat<1n, 2n>", 0,
               "T.Layer.fwd(T.Lin<2n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, "
               "T.Linear(1n, 2n, 2n, 0n), T.Lin{"
               "TA.Mat.from_list(2n, 2n, Con{1.0, Con{0.0, Con{0.0, Con{1.0, Nil{}}}}}), "
               "TA.Mat.from_list(1n, 2n, Con{0.0, Con{0.0, Nil{}}})}, ARG)"),
    "rmsnorm": ("TA.Mat<1n, 2n>", "TA.Mat<1n, 2n>", 0,
                "T.Layer.fwd(TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, "
                "T.RMSNorm(1n, 2n, 0.00001), "
                "TA.Mat.from_list(1n, 2n, Con{1.0, Con{1.0, Nil{}}}), ARG)"),
    "layernorm": ("T.LN<2n>", "TA.Mat<1n, 2n>", 0,
                  "T.Layer.fwd(T.LN<2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, "
                  "T.LayerNorm(1n, 2n, 0.00001), T.LN{"
                  "TA.Mat.from_list(1n, 2n, Con{1.0, Con{1.0, Nil{}}}), "
                  "TA.Mat.from_list(1n, 2n, Con{0.0, Con{0.0, Nil{}}})}, ARG)"),
    "softmax": ("Unit", "TA.Mat<1n, 2n>", 1,
                "T.Layer.fwd(Unit, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, "
                "T.Softmax(1n, 2n), Unit{}, ARG)"),
    "sigmoid": ("Unit", "TA.Mat<1n, 2n>", 1,
                "T.Layer.fwd(Unit, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, "
                "T.Sigmoid(1n, 2n), Unit{}, ARG)"),
}

INPUTS = {
    "small": "Con{F32.neg(1.0), Con{3.0, Nil{}}}",
    "offset": "Con{8388611.0, Con{8388613.0, Nil{}}}",
}


def reference(case, values):
    x = np.array(values, dtype=np.float64)
    if case == "relu":
        return np.maximum(x, 0.0)
    if case == "linear":
        return x.copy()
    if case == "rmsnorm":
        return x / np.sqrt(np.mean(x * x) + 1e-5)
    if case == "layernorm":
        d = x - x.mean()
        return d / np.sqrt(np.mean(d * d) + 1e-5)
    if case == "softmax":
        e = np.exp(x - x.max())
        return e / e.sum()
    if case == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    raise ValueError(case)


def measure(case, input_name, clone=False):
    ptype, stype, _, body = CASES[case]
    arg = "discard_twin(TA.Mat.clone(1n, 2n, x))" if clone else "x"
    source = (HEADER.replace("PTYPE", ptype).replace("STYPE", stype)
              .replace("INPUT", INPUTS[input_name])
              .replace("BODY", body.replace("ARG", arg)))
    env = dict(os.environ, BEND_NO_TELEMETRY="1")
    if (ROOT / ".bend/env").is_dir():
        env["BEND_LIB"] = str(ROOT / ".bend/env")
    with tempfile.TemporaryDirectory() as tmp:
        src, c, exe = (Path(tmp) / name for name in ("main.bend", "main.c", "layer"))
        src.write_text(source)
        subprocess.run([str(BEND), "-o", str(c), str(src)], check=True, env=env)
        emitted = c.read_text()
        hook = "OUTLINE Term blk_copy(Env e, Term a) {"
        if emitted.count(hook) != 1 or not re.search(r"^#define BANGS\s+0$", emitted, re.M):
            raise SystemExit("copy count unavailable: expected one CPU blk_copy definition and BANGS 0")
        c.write_text(emitted.replace(hook, hook + '\n  fputs("blk_copy\\n", stderr);'))
        subprocess.run(["clang", "-std=c11", "-O3", str(c), "-lpthread", "-lm", "-o", str(exe)],
                       check=True)
        result = subprocess.run([str(exe), "+RTS", "--threads", "1", "--gpu", "off", "-RTS"],
                                capture_output=True, text=True, check=True)
        values_text = result.stdout.strip().strip("[]")
        if not values_text:
            raise SystemExit(f"{case}/{input_name}: no numeric output")
        values = np.array([float(v) for v in values_text.split(",")], dtype=np.float64)
        copies = result.stderr.splitlines().count("blk_copy")
        return values, copies


def check_close(label, got, want):
    ok = np.allclose(got, want, rtol=TOL, atol=TOL * max(1.0, float(np.max(np.abs(want)))))
    if not ok:
        raise SystemExit(f"{label}: {got.tolist()} differs from {want.tolist()}")
    return ok


def main():
    for case in CASES:
        budget = CASES[case][2]
        for input_name, raw in (("small", [-1.0, 3.0]), ("offset", [8388611.0, 8388613.0])):
            values, copies = measure(case, input_name)
            check_close(f"{case}/{input_name}", values, reference(case, raw))
            if copies != budget:
                raise SystemExit(f"{case}/{input_name}: {copies} copies, expected budget {budget}")
            print(f"ok   {case:<10} {input_name:<7} blk_copy={copies} out={values.tolist()}")
    for case in ("linear", "relu"):
        budget = CASES[case][2]
        base, base_copies = measure(case, "small")
        mutated, mutated_copies = measure(case, "small", clone=True)
        if mutated_copies != base_copies + 1 or mutated_copies <= budget:
            raise SystemExit(f"{case}: extra clone was not caught: "
                             f"base={base_copies}, mutated={mutated_copies}, budget={budget}")
        if not np.array_equal(base, mutated):
            raise SystemExit(f"{case}: clone changed values {base.tolist()} vs {mutated.tolist()}")
        print(f"ok   {case:<10} extra clone: blk_copy {base_copies} -> {mutated_copies} "
              f"(over budget {budget}), identical values")


if __name__ == "__main__":
    main()
