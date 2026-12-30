# Deep arm: eight blocks applied once each

The equal-application control for the looped transformer: four looped passes
apply the two shared middle blocks eight times, so the control applies eight
separate `Block()`s once each. Built by
[`examples/looped_transformer/deep/make_deep.py`](../../../examples/looped_transformer/deep/make_deep.py)
from the committed example; only `Body` changes.

**Corrected 2026-12-30.** The first version of this run (2026-12-01) had a wrong
backward: it went from the first block to the last, so the loss gradient entered
at the wrong end. Its means were 12.66% seen and 13.80% unseen. The arm now
matches PyTorch's gradients (`reference/test_looped_grads.py`) and was retrained.

## Command

```sh
BEND_MEM=4G scripts/bend-guard.sh make looped-deep \
  LOOP_DEEP_STEPS=2000 LOOP_DEEP_SEEDS=0,1,2
```

The numbers here are run 632, the same harness with `--binary
.scratch/looped_grads_deep --variants plain --jobs 3 --threads 1`; that binary is
the one the gradient check builds. The harness names the arm `plain` (its
`passes` argument is ignored by this body); that is why the rows below say
`plain`. Environment: Bend **2.0.38** (the workspace pin), `bendtorch@2.1.0.0`,
the seeded uniform initialisation of `init_params`, batch 8, 128 puzzles per
hop, 2,000 steps. The `seconds` in `summary.csv` were measured with other runs
alongside and are not a benchmark.

## Result

Three seeds, from `summary.csv`:

| arm | block applications | stack parameters | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|
| plain, 4 blocks | 4 | 4 × 10,304 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 | 16.93% ± 1.63 |
| looped, 2 blocks × 4 passes | 8 | 2 × 10,304 | 2.3425 ± 0.0784 | 16.37% ± 1.91 | 18.29% ± 0.11 | 15.10% ± 2.51 |
| deep, 8 blocks | 8 | 8 × 10,304 | 2.2866 ± 0.0727 | 17.12% ± 0.56 | 16.08% ± 1.19 | 15.36% ± 2.74 |

Per seed, seen: plain 14.16 / 18.16 / 16.60; looped 14.55 / 18.36 / 16.21; deep
17.77 / 16.80 / 16.80.

## What it says

- The three arms cannot be told apart on this budget. Deep has the highest seen
  mean and looped the highest unseen mean, and neither gap clears the sampling
  error with three seeds.
- So looping does not show a gain over equal application, and extra applications
  show no clear gain over plain. The earlier reading, that plain beats both on
  all three seeds, was an effect of the gradient bugs.
- The control is **equal-application, not equal-parameter**: the deep stack
  carries four times the parameters of the two looped blocks. A user comparing
  the arms should say so.
- The stack's `Mat<1, 92736>` has room for nine blocks of 10,304 cells; the
  ninth is never read. It only shifts the seeds of the final norm and the head.
- Three seeds is thin. The plain and looped rows are the published ablation
  ([`../ablation/`](../ablation/)); the deep row is this directory.
