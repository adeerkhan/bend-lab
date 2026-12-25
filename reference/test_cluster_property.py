"""Property-style k-means checks against an independent float64 oracle.

  reference/.venv/bin/python reference/test_cluster_property.py

Blood's pkg/kmeans pairs its Lloyd implementation with an independent f64
oracle and generated cases. This script builds one Bend program covering
exact offset, translated, cancellation and constant fixtures plus seeded
integer cases, then compares labels, centres and inertia with a Python
float64 implementation. No value is proved here; labels are checked exactly
and centres/inertia with tolerances that account for F32 storage.
"""
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BEND = Path(os.environ.get("BEND_BIN") or Path.home() / ".bend/bin/bend")

PRELUDE = """import Base
import ../../../cluster/main.bend as C

def centres_of(m: C.Model) -> List<&2, List<&2, F32>>:
  match m:
    case C.Model{centres, k}:
      centres

def nat_list(+xs: List<&2, Nat>, +acc: String) -> String:
  match xs:
    case Nil{}:
      acc
    case Con{h, t}:
      nat_list(t, String.append(acc, String.append(U32.show(U32.from_nat(h)), " ")))

def f32_list(+xs: List<&2, F32>, +acc: String) -> String:
  match xs:
    case Nil{}:
      acc
    case Con{h, t}:
      f32_list(t, String.append(acc, String.append(F32.show(h), " ")))

def rows_flat(+rows: List<&2, List<&2, F32>>, +acc: String) -> String:
  match rows:
    case Nil{}:
      acc
    case Con{h, t}:
      rows_flat(t, f32_list(h, acc))

def report(k: Nat, rounds: Nat, +rows: List<&2, List<&2, F32>>) -> String:
  m = C.fit(k, rounds, rows)
  +cs = centres_of(m)
  +ls = C.assign(cs, rows)
  String.append(nat_list(ls, ""),
    String.append(" | ", String.append(rows_flat(cs, ""),
      String.append(" | ", F32.show(C.inertia(cs, rows, ls))))))

def one_row(x: F32) -> List<&2, F32>:
  Con{x, Nil{}}

"""


def lit(v):
    if v < 0:
        return f"F32.neg({abs(v):.1f})"
    return f"{v:.1f}"


def bend_rows(rows):
    expr = "Nil{}"
    for row in reversed(rows):
        cells = "Nil{}"
        for v in reversed(row):
            cells = f"Con{{{lit(v)}, {cells}}}"
        expr = f"Con{{{cells}, {expr}}}"
    return expr


def bend_case_rows(name, rows):
    return f"def {name}() -> List<&2, List<&2, F32>>:\n  {bend_rows(rows)}\n"


def exact_cases():
    cases = []
    rows = [[8388612.0]] * 14 + [[8388611.0], [8388613.0]]
    cases.append(("offset", rows, 1, 1, True))
    rows = [[0.0]] * 14 + [[-1.0], [1.0]]
    cases.append(("translated", rows, 1, 1, True))
    rows = [[33554432.0, 8388613.0], [3.0, 8388613.0], [-33554432.0, 8388613.0]]
    cases.append(("cancellation", rows, 1, 1, True))
    rows = [[8388613.0, 5.0]] * 3
    cases.append(("constant", rows, 1, 1, True))
    a = [[8388608.0 + j, 1.0] for j in (-2, 0, 3)]
    b = [[-8388608.0 + j, -4.0] for j in (-3, 1, 2)]
    rows = [a[0], b[0]] + a[1:] + b[1:]
    cases.append(("two_clusters", rows, 2, 2, False))
    return cases


def generated_cases():
    cases = []
    offsets = [0.0, 1048576.0, 4194304.0, 8388608.0, -8388608.0]
    rng = random.Random(20261225)
    for seed in range(6):
        d = rng.randint(1, 3)
        n = rng.randint(5, 12)
        rounds = rng.randint(1, 3)
        base = offsets[rng.randrange(len(offsets))]
        rows = []
        for _ in range(n):
            row = []
            for j in range(d):
                off = base if j == 0 else offsets[rng.randrange(len(offsets))]
                row.append(float(off + rng.randint(-7, 7)))
            rows.append(row)
        cases.append((f"seed{seed}", rows, 1, rounds, False))
    return cases


def ref_lloyd(rows, k, rounds):
    xs = np.array(rows, dtype=np.float64)
    centres = xs[:k].copy()
    labels = np.zeros(len(xs), dtype=int)
    for r in range(rounds):
        d = ((xs[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        new = []
        for i in range(k):
            members = xs[labels == i]
            if len(members) == 0:
                raise AssertionError(f"generated case emptied cluster {i} at round {r}")
            new.append(members.mean(axis=0))
        centres = np.array(new)
    inertia = float(((xs - centres[labels]) ** 2).sum())
    return labels, centres, inertia


def run_bend(cases):
    parts = [PRELUDE]
    for i, (name, rows, k, rounds, exact) in enumerate(cases):
        parts.append(bend_case_rows(f"case_rows_{i}", rows))
    lines = ["def main() -> IO(Unit):", "  do IO<Unit>:"]
    for i, (name, rows, k, rounds, exact) in enumerate(cases):
        lines.append(f'    IO.print(String.append("{i}: ", report({k}n, {rounds}n, case_rows_{i}())))')
    lines.append('    IO.print(String.append("nearest: ", U32.show(U32.from_nat(C.nearest('
                 'Con{one_row(4.0e15), Con{one_row(2.0e15), Nil{}}}, one_row(0.0))))))')
    source = "".join(parts) + "\n".join(lines) + "\n"
    scratch = ROOT / ".scratch" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        src = Path(tmp) / "cluster_property.bend"
        exe = Path(tmp) / "cluster_property"
        src.write_text(source)
        env = dict(os.environ, BEND_NO_TELEMETRY="1")
        if (ROOT / ".bend/env").is_dir():
            env["BEND_LIB"] = str(ROOT / ".bend/env")
        build = subprocess.run([str(BEND), "-o", str(exe), str(src)],
                               capture_output=True, text=True, env=env, cwd=ROOT)
        if build.returncode != 0:
            raise SystemExit("the property program did not build:\n" + build.stdout + build.stderr)
        out = subprocess.run([str(exe)], capture_output=True, text=True, env=env, cwd=ROOT)
        if out.returncode != 0:
            raise SystemExit("the property program did not run:\n" + out.stdout + out.stderr)
        return out.stdout


def main():
    cases = exact_cases() + generated_cases()
    out = run_bend(cases)
    parsed = {}
    for line in out.splitlines():
        if ": " not in line:
            continue
        key, _, value = line.partition(": ")
        parsed[key] = value.strip()
    ok = True
    for i, (name, rows, k, rounds, exact) in enumerate(cases):
        labels_text, _, rest = parsed[str(i)].partition(" | ")
        centres_text, _, inertia_text = rest.partition(" | ")
        got_labels = [int(v) for v in labels_text.split()]
        # F32.show prints enough significant digits to round back to the
        # stored float32 value, which avoids comparing a decimal rounding.
        got_centres = np.array([float(np.float32(v)) for v in centres_text.split()], dtype=np.float64)
        xs = np.array(rows, dtype=np.float64)
        got_centres = got_centres.reshape(-1, xs.shape[1])
        got_inertia = float(inertia_text)
        want_labels, want_centres, _ = ref_lloyd(rows, k, rounds)
        case_ok = True
        if got_labels != want_labels.tolist():
            print(f"ERROR {name}: labels {got_labels} vs {want_labels.tolist()}")
            case_ok = False
        # Tolerance covers F32 storage of the centre; the exact fixtures
        # require the representable result with no drift.
        for got, want in zip(got_centres.ravel(), want_centres.ravel()):
            if exact:
                tol = 0.0
            else:
                # Dividing the compensated sum and its correction into two
                # F32 quotients allows one extra final rounding step, so one
                # representable step is the reasoned tolerance here.
                tol = max(1e-5, 1.01 * float(np.spacing(np.float32(abs(want)))))
            if abs(got - want) > tol:
                print(f"ERROR {name}: centre {got} vs {want} (tol {tol})")
                case_ok = False
                break
        # Inertia is the F32 sum around the returned F32 centres, checked
        # against a float64 evaluation of those same centres and labels.
        want_inertia = float(np.sum((xs - got_centres[got_labels]) ** 2))
        if not np.isclose(got_inertia, want_inertia, rtol=2e-5, atol=1e-4):
            print(f"ERROR {name}: inertia {got_inertia} vs {want_inertia}")
            case_ok = False
        if exact:
            exact_centres = want_centres.ravel().tolist()
            exact_inertia = [
                float(np.sum((xs - want_centres[want_labels]) ** 2))
            ][0]
            if not np.isclose(got_inertia, exact_inertia, rtol=2e-5, atol=1e-4):
                print(f"ERROR {name}: exact-fixture inertia {got_inertia} vs {exact_inertia}")
                case_ok = False
            if got_centres.ravel().tolist() != exact_centres:
                print(f"ERROR {name}: exact centre {got_centres.ravel().tolist()} vs {exact_centres}")
                case_ok = False
        if case_ok:
            print(f"ok   {name:<12} n={len(rows):<2} d={xs.shape[1]} k={k} "
                  f"rounds={rounds} labels={got_labels} centre={got_centres.ravel().tolist()}")
        else:
            ok = False
    nearest = parsed.get("nearest")
    if nearest != "1":
        print(f"ERROR nearest large finite distances: {nearest} vs 1")
        ok = False
    else:
        print("ok   nearest: 1 for squared distances above 1e30")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
