# Looped transformer ablation, 2026-11-29

Three seeds, plain versus looped, 2,000 steps, 128 puzzles per hop. The default
model has no short convolution.

    BEND_MEM=6G scripts/bend-guard.sh make session TASK=looped-ablation-2k \
      CMD="python3 examples/looped_transformer/reference/run_ablation.py \
      --steps 2000 --seeds 0,1,2 --eval-passes 1,2,4,6,8,12,16 \
      --out /tmp/opencode/looped-ablation-2k"

Run 452, exit 0. The files here are the harness summaries:
`summary.csv`, `summary.json`, `aggregate.json`.

The wall times in `summary.csv` were measured while unrelated jobs saturated
this machine (session wall 3,280.6 s). They are not a benchmark; the idle
single-run timings are 108.6 s plain and 258.6 s looped.

## Train result (mean ± std over three seeds)

| variant | passes | loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 | 16.93% ± 1.63 |
| looped | 4 | 2.3252 ± 0.0412 | 11.20% ± 2.40 | 12.96% ± 3.16 | 8.33% ± 1.63 |

Plain is ahead by about five points seen and four points unseen. The ranges
overlap at the edge (plain seed 0 14.2% seen, looped seed 1 14.0%), so this is
a consistent direction, not a large effect. Both are below the 25% chance line
at one hop.

## Test-time pass sweep (looped, mean ± std)

| passes | seen 1-8 | unseen 9-12 | hop 1 |
|---:|---:|---:|---:|
| 1 | 11.78% ± 2.09 | 13.67% ± 3.10 | 8.07% ± 1.19 |
| 2 | 11.23% ± 2.20 | 13.02% ± 2.93 | 8.59% ± 1.35 |
| 4 | 11.20% ± 2.40 | 12.96% ± 3.16 | 8.33% ± 1.63 |
| 6 | 11.52% ± 2.14 | 12.89% ± 3.23 | 8.85% ± 1.19 |
| 8 | 11.56% ± 2.12 | 13.02% ± 3.10 | 8.33% ± 1.63 |
| 12 | 11.59% ± 2.10 | 12.96% ± 3.16 | 8.33% ± 1.63 |
| 16 | 11.59% ± 2.10 | 12.96% ± 3.16 | 8.33% ± 1.63 |

The pass curve is flat within the seed spread. More test-time loops do not
help, which matches burn-lab's 16-note observation.

## What this settles

- The one-seed result was not a seed accident: plain is ahead on all three
  seeds in the seen mean, and the direction is stable.
- Looping does not improve accuracy at this scale. The missing pieces are
  architecture (gate, per-head Q/K norm, convolution) and initialization, not
  more passes.
- A deep arm is still absent. Until it exists, "looped" and "more compute"
  are not separated; the flat pass curve is the closest control here.
