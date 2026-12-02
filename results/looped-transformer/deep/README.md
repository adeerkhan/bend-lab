# Deep arm: eight blocks applied once each

The equal-application control for the looped transformer: four looped passes
apply the two shared middle blocks eight times, so the control applies eight
separate `Block()`s once each. Built by
[`examples/looped_transformer/deep/make_deep.py`](../../../examples/looped_transformer/deep/make_deep.py)
from the committed example; only `Body` changes.

## Command

```sh
BEND_MEM=4G scripts/bend-guard.sh make looped-deep \
  LOOP_DEEP_STEPS=2000 LOOP_DEEP_SEEDS=0,1,2
```

The harness names the arm `plain` (its `passes` argument is ignored by this
body); that is why the rows below say `plain`. Environment: Bend **2.0.38**
(the workspace pin), `bendtorch@2.1.0.0`, the seeded uniform initialisation of
`init_params`, batch 8, 128 puzzles per hop, 2,000 steps.

## Result

Three seeds, from `summary.csv`:

| arm | block applications | stack parameters | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|
| plain, 4 blocks | 4 | 4 × 11,584 | 2.3554 ± 0.1098 | **16.31% ± 2.02** | **17.12% ± 1.08** | 16.93% ± 1.63 |
| looped, 2 blocks × 4 passes | 8 | 2 × 11,584 | 2.3252 ± 0.0412 | 11.20% ± 2.40 | 12.96% ± 3.16 | 8.33% ± 1.63 |
| deep, 8 blocks | 8 | 8 × 11,584 | 2.2966 ± 0.0312 | 12.66% ± 1.33 | 13.80% ± 1.57 | 12.76% ± 1.97 |

Per seed, seen: plain 14.16 / 18.16 / 16.60; looped 9.96 / 13.96 / 9.67; deep
12.21 / 14.16 / 11.62.

## What it says

- Eight independent blocks beat four looped passes on two of three seeds, by
  about 1.5 points seen; plain four beats both on all three.
- So at this budget looping does not beat equal application, and the extra
  applications of the deep arm do not recover plain accuracy either: the looped
  gap is not explained by "more compute" alone.
- The control is **equal-application, not equal-parameter**: the deep stack
  carries four times the parameters of the two looped blocks. A user comparing
  the arms should say so.
- Three seeds is thin; the overlap is noted rather than hidden. The plain and
  looped rows are the published ablation
  ([`../ablation/`](../ablation/)); the deep row is this directory.
