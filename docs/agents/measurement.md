# Measurement protocol

Every model comparison in this lab follows the same checklist. It is the
burn-lab discipline applied to Bend: one protocol, several seeds, a control at
equal compute, held-out data, and the failed runs recorded next to the wins.

## 1. State the question before the run

Write one sentence that names the two arms and the quantity:

> Does looping the two shared middle blocks change held-out one-hop accuracy
> against a plain four-block model at the same step budget?

If the sentence needs a second quantity ("and is faster"), it is two
experiments. Split it.

## 2. Fix the protocol

| field | what to record |
|---|---|
| data | the generator or dataset, its seed, and the exact file hashes |
| split | train and held-out; the held-out set is never used for selection |
| sample | puzzles/images/tokens per hop or per class, not one batch |
| arms | plain / looped / deep, and the number of layer applications each runs |
| control | equal applications, equal parameters, or both, stated explicitly |
| seed | the initialization seed and every seed used |
| steps | optimizer steps, batch size, learning rate and schedule |
| metric | the exact metric and the chance or floor beside it |
| variance | mean ± std over seeds, or a confidence interval |
| lane | CPU/GPU, device, threads, Bend and package versions |
| wall | one idle run, with the hardware and load noted; never a best-of |
| command | the exact `make session` or script invocation |

## 3. Run enough seeds to see the spread

Three seeds is the minimum for a mean ± std. One seed is a smoke result and is
labelled as such. If two arms differ by less than one standard deviation, the
result is **not** an architecture verdict.

The looped example's harness is the model:

```sh
BEND_MEM=6G scripts/bend-guard.sh make session TASK=looped-ablation-2k \
  CMD="make looped-ablation BUILD=1 LOOP_STEPS=2000 LOOP_SEEDS=0,1,2"
```

It trains each variant/seed once, saves the checkpoint, and evaluates the saved
weights at every requested pass count. `summary.csv`, `summary.json` and
`aggregate.json` are the evidence; the report is generated from them.

## 4. Include the control that separates the claim

- **Plain vs looped** separates weight sharing from nothing only if both use
  the same stored blocks.
- **Looped vs deep** separates looping from extra compute only at equal layer
  applications. The current model cannot build a ten-block deep arm (Bend
  2.0.38's 247-arity limit), so that control is marked absent, not inferred.
- **Pass sweep** (1, 2, 4, 8, 16) tests whether test-time loops help without
  retraining. A flat curve is a result, not a failure to tune.

## 5. Report the negative and the messy results

- A failed replication stays in `docs/NOTES.md` and in the result page, with
  its run id.
- A lane change is a banner, never a delta. CPU and GPU numbers are kept side
  by side, never averaged.
- A missing measurement prints `unavailable`, never zero and never an estimate.
- A gate is never loosened to make a run fit. A configuration comes down with
  its measured reason.

## 6. Where the evidence lives

- The run store: `results/runs.sqlite3` (every `make session`).
- The report: `results/<topic>/REPORT.md`, with commands and run ids.
- The raw summaries: `results/<topic>/<run>/` or `results/<topic>/ablation/`.
- Local-only raw artifacts: outside the repository; `.local/` is never
  committed, linked or quoted publicly.
- The handoff: `docs/agents/handoff.md` names the current lane and the next
  control.

## 7. A result is not a claim about the paper

The small-model notebook, the paper, and a production model are different
lanes. The report says which one it measured. Burn-lab's 25.7M/750B GLM work
and the 0.22M looped toy are not the same experiment; neither is the Bend
0.04M model.
