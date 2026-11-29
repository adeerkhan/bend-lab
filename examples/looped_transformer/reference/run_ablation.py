#!/usr/bin/env python3
"""Controlled plain/looped Loop Transformer runs: seeds, checkpoints, pass sweeps.

  BEND_MEM=6G scripts/bend-guard.sh make session TASK=looped-ablation \
    CMD="python3 examples/looped_transformer/reference/run_ablation.py --build"

Each variant/seed trains once (`LOOP_SAVE`), then evaluates the saved weights
at every requested pass count (`LOOP_LOAD`). The eval sample is 128 puzzles per
hop. `summary.csv`, `summary.json` and `aggregate.json` are written under
`--out`; the aggregate is mean ± std over seeds.

The default model has no short convolution: `short_conv.bend` is a separate,
parity-gated experiment and is not in `KVL`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BEND = os.environ.get("BEND_BIN") or os.path.expanduser("~/.bend/bin/bend")
GUARD = ROOT / "scripts" / "bend-guard.sh"
SRC = ROOT / "examples/looped_transformer/main.bend"
DATA = ROOT / "examples/looped_transformer/data"
HERE = Path(__file__).resolve().parent
HOP_STEPS = 16
HOP_BATCH = 8
HOPS = 12


def base_env() -> dict[str, str]:
    env = dict(os.environ, BEND_NO_TELEMETRY="1",
               BEND_LIB=str(ROOT / ".bend" / "env"),
               BEND_MEM=os.environ.get("BEND_MEM", "6G"))
    llvm = os.path.expanduser("~/.local/lib/llvm22")
    if os.path.isdir(llvm):
        env["LD_LIBRARY_PATH"] = llvm + (":" + env["LD_LIBRARY_PATH"]
                                         if env.get("LD_LIBRARY_PATH") else "")
    return env


def run(cmd: list[str], env: dict[str, str], timeout: int) -> tuple[str, float]:
    start = time.monotonic()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=timeout)
    elapsed = time.monotonic() - start
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-1200:] + (proc.stderr or "")[-1200:]
        raise SystemExit(f"{' '.join(cmd)} failed:\n{tail}")
    return proc.stdout, elapsed


def accuracies(out: str) -> list[float]:
    return [float(line.split()[1]) for line in out.splitlines()
            if line.startswith("accuracy ")]


def losses(out: str) -> list[float]:
    return [float(line.split()[1]) for line in out.splitlines()
            if line.startswith(("loss ", "final_loss ")) and not line.endswith(" 0")]


def hop_means(values: list[float]) -> list[float]:
    if len(values) != HOP_STEPS * HOPS:
        raise SystemExit(f"{len(values)} accuracy lines, expected {HOP_STEPS * HOPS}")
    return [sum(values[i * HOP_STEPS:(i + 1) * HOP_STEPS]) / HOP_STEPS
            for i in range(HOPS)]


def summarize(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, default=ROOT / ".scratch" / "looped")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "looped-transformer" / "ablation")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--train-passes", type=int, default=4)
    ap.add_argument("--eval-passes", default="1,2,4,6,8,12,16")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="plain,looped")
    ap.add_argument("--eval-count", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()

    train_file = args.data / "train.bin"
    eval_file = args.data / "eval-all.bin"
    if not train_file.is_file() or not eval_file.is_file():
        raise SystemExit(f"missing {train_file} or {eval_file}; run make_data.py first")
    args.out.mkdir(parents=True, exist_ok=True)

    env = base_env()
    if args.build:
        print(f"building {args.binary}", flush=True)
        run([str(GUARD), BEND, "-o", str(args.binary), str(SRC)], env, args.timeout)

    eval_passes = [int(p) for p in args.eval_passes.split(",") if p]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    rows: list[dict] = []

    for variant in [v for v in args.variants.split(",") if v]:
        passes = 1 if variant == "plain" else args.train_passes
        for seed in seeds:
            run_dir = args.out / f"{variant}-s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            ckpt = run_dir / "params.bin"
            env_run = dict(env, LOOP_SEED=str(seed), LOOP_SAVE=str(ckpt),
                           LOOP_LOAD="")
            print(f"{variant} seed {seed}: train {args.steps} steps, "
                  f"{passes} pass(es)", flush=True)
            out, seconds = run([str(args.binary), "train_eval_all", str(args.steps),
                                str(passes), str(train_file), str(eval_file)],
                               env_run, args.timeout)
            (run_dir / "train.log").write_text(out)
            train_losses = losses(out)
            final_loss = train_losses[-1] if train_losses else None
            means = hop_means(accuracies(out))
            rows.append({
                "variant": variant, "seed": seed, "eval_passes": passes,
                "kind": "train", "final_loss": final_loss,
                "seen": sum(means[:8]) / 8, "unseen": sum(means[8:]) / 4,
                "hop1": means[0], "seconds": seconds,
            })
            if not ckpt.is_file():
                raise SystemExit(f"{ckpt} was not written")

            sweeps = [1] if variant == "plain" else eval_passes
            for p in sweeps:
                env_eval = dict(env, LOOP_SEED=str(seed),
                                LOOP_LOAD=str(ckpt), LOOP_SAVE="")
                out, sec = run([str(args.binary), "eval_all", str(p),
                                str(eval_file)], env_eval, args.timeout)
                (run_dir / f"eval-p{p}.log").write_text(out)
                means = hop_means(accuracies(out))
                rows.append({
                    "variant": variant, "seed": seed, "eval_passes": p,
                    "kind": "eval", "final_loss": None,
                    "seen": sum(means[:8]) / 8, "unseen": sum(means[8:]) / 4,
                    "hop1": means[0], "seconds": sec,
                })

    fields = ["variant", "seed", "eval_passes", "kind", "final_loss",
              "seen", "unseen", "hop1", "seconds"]
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))

    aggregates = {}
    for variant in sorted({row["variant"] for row in rows}):
        variant_rows = [row for row in rows if row["variant"] == variant]
        train_rows = [row for row in variant_rows if row["kind"] == "train"]
        passes = sorted({row["eval_passes"] for row in variant_rows
                         if row["kind"] == "eval"})
        aggregates[variant] = {
            "seeds": len({row["seed"] for row in variant_rows}),
            "train": {key: summarize([row[key] for row in train_rows])
                      for key in ("final_loss", "seen", "unseen", "hop1",
                                  "seconds") if key != "final_loss"},
            "eval": {
                str(p): {key: summarize([row[key] for row in variant_rows
                                         if row["kind"] == "eval"
                                         and row["eval_passes"] == p])
                         for key in ("seen", "unseen", "hop1")}
                for p in passes
            },
        }
        loss_values = [row["final_loss"] for row in train_rows
                       if row["final_loss"] is not None]
        aggregates[variant]["final_loss"] = summarize(loss_values)
    (args.out / "aggregate.json").write_text(json.dumps(aggregates, indent=2))

    print("\nvariant,passes,seeds,loss,seen,unseen,hop1 (mean +/- std)")
    for variant, agg in aggregates.items():
        passes = 1 if variant == "plain" else args.train_passes
        def stat(key):
            s = agg["train"].get(key) or {}
            return f"{s.get('mean', float('nan')):.4f}+/-{s.get('std', 0):.4f}"
        loss = agg.get("final_loss") or {}
        loss_text = f"{loss.get('mean', float('nan')):.4f}+/-{loss.get('std', 0):.4f}"
        print(f"{variant},{passes},{agg['seeds']},{loss_text},"
              f"{stat('seen')},{stat('unseen')},{stat('hop1')}")
    for variant, agg in aggregates.items():
        if not agg["eval"]:
            continue
        print(f"\n{variant}: eval pass sweep (mean +/- std over seeds)")
        for p, s in agg["eval"].items():
            print(f"  pass {p:>2}: seen {s['seen']['mean']:.4f}+/-{s['seen']['std']:.4f}  "
                  f"unseen {s['unseen']['mean']:.4f}+/-{s['unseen']['std']:.4f}  "
                  f"hop1 {s['hop1']['mean']:.4f}+/-{s['hop1']['std']:.4f}")
    print(f"\nwrote {args.out}/summary.csv, summary.json, aggregate.json")


if __name__ == "__main__":
    main()
