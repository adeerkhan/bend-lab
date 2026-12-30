# Looped transformer ablation, 2026-12-30

Three seeds, plain versus looped, 2,000 steps, 128 puzzles per hop. The default
model has no short convolution.

**This replaces the 2026-11-29 run (452).** Its looped rows came from wrong
gradients: with more than one pass, each pass's backward used another pass's
activations. The plain rows are repeated here and are identical, digit for
digit. The old looped means were 11.20% seen and 12.96% unseen.

    BEND_MEM=2G reference/.venv/bin/python reference/session.py \
      --task looped-ablation-order-fix -- reference/.venv/bin/python \
      examples/looped_transformer/reference/run_ablation.py \
      --binary .scratch/looped_grads --steps 2000 --seeds 0,1,2 \
      --eval-passes 1,2,4,6,8,12,16 --jobs 6 --threads 1 \
      --out .scratch/looped-runs/ablation

Run 634, exit 0, Bend 2.0.38. `.scratch/looped_grads` is the binary
`reference/test_looped_grads.py` builds from `main.bend`. The files here are the
harness summaries: `summary.csv`, `summary.json`, `aggregate.json`.

The `seconds` in `summary.csv` were measured with up to eleven runs side by
side, one thread each. They are not a benchmark.

## Train result (mean ± std over three seeds)

| variant | passes | loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 | 16.93% ± 1.63 |
| looped | 4 | 2.3425 ± 0.0784 | 16.37% ± 1.91 | 18.29% ± 0.11 | 15.10% ± 2.51 |

Per seed, seen: plain 14.16 / 18.16 / 16.60; looped 14.55 / 18.36 / 16.21.
Unseen: plain 18.36 / 16.60 / 16.41; looped 18.36 / 18.16 / 18.36. The standard
error of one seed is about 1.2 points on the 1,024 seen puzzles and 1.7 on the
512 unseen ones. Both arms are below the 25% chance line at one hop.

## Test-time pass sweep (looped, mean ± std)

| passes | seen 1-8 | unseen 9-12 | hop 1 |
|---:|---:|---:|---:|
| 1 | 13.67% ± 0.52 | 15.30% ± 2.09 | 14.06% ± 2.07 |
| 2 | 15.62% ± 1.64 | 15.95% ± 0.88 | 14.06% ± 3.41 |
| 4 | 16.37% ± 1.91 | 18.29% ± 0.11 | 15.10% ± 2.51 |
| 6 | 16.34% ± 1.96 | 18.23% ± 0.49 | 15.89% ± 3.16 |
| 8 | 16.57% ± 2.01 | 18.42% ± 0.11 | 15.36% ± 3.16 |
| 12 | 16.54% ± 1.76 | 18.49% ± 0.30 | 14.32% ± 2.74 |
| 16 | 16.50% ± 1.71 | 18.42% ± 0.74 | 14.58% ± 2.39 |

One pass scores below the trained four on all three seeds, seen and unseen. From
4 through 16 passes the curve is level, so loops beyond the trained count do not
help, which matches burn-lab's 16-note observation.

## What this settles

- Looping shows no clear gain at this scale, and no loss either. The five-point
  deficit reported before was the gradient bug.
- The 1.2-point unseen difference in looped's favour is inside the sampling
  error. Settling it needs more seeds.
- No arm has learned the task, so this says little about looping in general. The
  missing pieces are architecture (gate, per-head Q/K norm) and initialization.
- The equal-application control is in [`../deep/`](../deep/).
