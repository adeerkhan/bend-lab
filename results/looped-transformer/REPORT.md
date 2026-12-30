# Looped transformer, Bend v0: measured lanes

Local measurements of `examples/looped_transformer/main.bend`. The model is a
reduced Bend arm of `burn-lab/looped`: four stored transformer blocks (one
prelude, two shared middle blocks, one coda), runtime `passes`, answer-only
loss, and the 16-note chain puzzle. Evaluation uses 128 puzzles per hop:
`eval-all.bin` is 12 hops × 16 steps × 8 puzzles.

## Correction, 2026-12-30: the looped and deep gradients were wrong

Every looped and deep number recorded before this date came from a wrong
backward pass. The plain arm was not affected.

- **Looped.** `Repeat` saves one state per pass. Its forward returned them
  oldest first, while its backward takes the head of the list as it goes from
  the last pass back to the first. With more than one pass, each pass's gradient
  used another pass's activations. With one pass there is nothing to mix up.
- **Deep.** The flat stack does not use `Repeat`, but its own backward ran from
  block 0 to block 7, so the loss gradient entered at the first block.

`reference/test_looped_grads.py` compares every gradient on batch 0 (seed
12345) with PyTorch autograd, at `1e-6 + 1e-5 * |torch|`:

| arm | before (runs 627, 628) | after (run 631) |
|---|---|---|
| looped, 1 pass | 40 of 40 inside | 40 of 40 inside, worst 0.115 of the tolerance |
| looped, 4 passes | 29 of 40 outside | 40 of 40 inside, worst 0.236 |
| deep, 8 blocks | 73 of 76 outside | 76 of 76 inside, worst 0.328 |

What the retraining changed (mean over seeds 0, 1 and 2):

| arm | seen, wrong gradients | seen, corrected | unseen, wrong gradients | unseen, corrected |
|---|---:|---:|---:|---:|
| plain, 1 pass | 16.31% | 16.31% | 17.12% | 17.12% |
| looped, 4 passes | 11.20% | 16.37% | 12.96% | 18.29% |
| deep, 8 blocks | 12.66% | 17.12% | 13.80% | 16.08% |

**Does "looping does not help" still hold?** As "no clear gain", yes. The
stronger claims do not: plain is not five points ahead of looped, eight blocks
do not beat four passes, and the pass sweep is not flat below four passes.

## Default model (no short convolution)

The default `KVL` is the two linear projections. RMSNorm is the published
`T.RMSNorm`; every zero-initialized parameter, including norm gains, is
uniform in `[-0.5, 0.5)`. The model is `d=32`, four heads, batch 8, FF=64.

Seed 12345, Bend 2.0.38. Summaries: [`seed12345/`](seed12345/).

| arm | run | wall | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|
| plain, 1 pass | 340, repeated in 633 | 108.6 s | 2.0886405 | 16.50% | 18.55% | 20.31% |
| looped, 4 passes | 633 | unavailable | 2.1453705 | 16.11% | 19.53% | 20.31% |
| looped, wrong gradients | 341 | 258.6 s | 2.2999907 | 10.3% | 10.7% | 10.2% |

Run 633 reproduces run 340's plain numbers exactly, so the model, the data and
the seeds are the same. It ran beside ten other trainings, so it gives no wall
time. Both arms are below the 25% chance line at one hop and have not learned
the task.

### Multi-seed ablation (three seeds)

The harness trains each variant/seed once, saves its parameters, and evaluates
the saved weights at every requested pass count:

    BEND_MEM=2G reference/.venv/bin/python reference/session.py \
      --task looped-ablation-order-fix -- reference/.venv/bin/python \
      examples/looped_transformer/reference/run_ablation.py \
      --binary .scratch/looped_grads --steps 2000 --seeds 0,1,2 \
      --eval-passes 1,2,4,6,8,12,16 --jobs 6 --threads 1 \
      --out .scratch/looped-runs/ablation

Run 634, exit 0. The binary is the one `reference/test_looped_grads.py` builds.
Summaries: `results/looped-transformer/ablation/`.

| variant | passes | loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 | 16.93% ± 1.63 |
| looped | 4 | 2.3425 ± 0.0784 | 16.37% ± 1.91 | 18.29% ± 0.11 | 15.10% ± 2.51 |

Looped minus plain, by seed: seen +0.39, +0.20, -0.39 points; unseen 0.00,
+1.56, +1.95. One seed's accuracy has a binomial standard error of about 1.2
points on the 1,024 seen puzzles and 1.7 on the 512 unseen ones, so the unseen
difference is not established. More seeds would be needed to settle it.

The pass sweep rises up to the trained pass count and is level after it: seen
13.67% at one pass, 15.62% at two, and 16.3-16.6% from 4 through 16. Four
passes beat one on all three seeds. Loops beyond the trained count do not help,
matching burn-lab's 16-note observation.

The harness wall times were measured with up to eleven runs side by side at one
thread each and are not a benchmark. The idle single-run timings (108.6 s plain,
258.6 s looped) are the timing figures; the looped one predates the fix.

### Deep arm: eight blocks applied once each (equal application)

Four looped passes apply two blocks eight times; the control applies eight
separate blocks once each. It is built by `examples/looped_transformer/deep/`
from the committed model (only `Body` changes) and run with `make looped-deep`.
Same seeds, steps, batch and 128-puzzle evaluation (run 632); the harness labels
the arm `plain` because its `passes` argument is ignored by this body.

| arm | applications | stack parameters | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---:|---:|---:|---:|---:|---:|
| plain, 4 blocks | 4 | 4 × 10,304 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 | 16.93% ± 1.63 |
| looped, 2 × 4 passes | 8 | 2 × 10,304 | 2.3425 ± 0.0784 | 16.37% ± 1.91 | 18.29% ± 0.11 | 15.10% ± 2.51 |
| deep, 8 blocks | 8 | 8 × 10,304 | 2.2866 ± 0.0727 | 17.12% ± 0.56 | 16.08% ± 1.19 | 15.36% ± 2.74 |

Deep has the highest seen mean and looped the highest unseen mean. Looped is
ahead of deep on unseen hops on all three seeds (+0.98, +3.12, +2.54 points) and
behind it on seen hops on two of three. Neither gap clears the sampling error
with three seeds, so neither looping nor depth shows a clear gain on this
budget. The control is equal-application, not equal-parameter: the deep stack
carries four times the parameters of the two looped blocks. Summaries:
[`deep/`](deep/).

Earlier versions of this table gave 11,584 parameters a block. A block has
10,304: four 32 × 32 projections, three 32 × 64 ones and two norms.

## Short-convolution experiment (available, not default)

`examples/looped_transformer/short_conv.bend` is a local depthwise causal
Conv1d (kernel 4, padding 3, no bias), written as a dense patch matrix because
`bendtorch@2.1.0.0` has no grouped Conv1d. Its parity probe matches PyTorch on
y, dx and dw0..dw3 at **0.017x** the oracle tolerance (run 425).

Enabling it in `KVL` gives:

| arm | run | wall | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|
| plain, 1 pass | 439 | 1073.9 s | 2.0790858 | 15.7% | 16.6% | 14.1% |
| looped, 4 passes, wrong gradients | 440 | 3052.4 s | 2.3482094 | 9.3% | 10.0% | 8.6% |

The looped row predates the 2026-12-30 gradient fix and was not repeated, so only
the plain row is evidence. There it did not improve the task, and it costs about **10x** the default lane. The
dense patch-matrix implementation is the cost: a direct four-shift/per-channel
rewrite was parity-identical but slower still (104.7 s vs 23.1 s for two
steps), because the row-list shift and per-element scale are O(n·d²) in Bend.
The convolution is therefore kept as an available, parity-gated experiment,
not enabled in the default model.

## Superseded: the `RMSNormOne` lane

An earlier lane used a wrapper whose `zeros` returned 1 for RMSNorm gains. That
also seeded the gradient accumulator and the Adam moments, so the norm-gain
gradients started at 1. The model trained, but the numbers were not exact:
runs 350/351 reported 24.3% / 24.0% (plain) and 18.4% / 20.1% (looped, also with
the wrong loop gradients). The
wrapper is reverted to the published `T.RMSNorm`. Those numbers are recorded
for history only.

## Fidelity banners

- the learned `keep`/`let_in` gate is absent;
- per-head Q/K RMSNorm before RoPE is absent;
- the short K/V convolution is available and parity-gated, but not enabled by
  default because it is slower and did not improve this lane;
- every zero-initialized parameter, including RMSNorm gains, is uniform in
  `[-0.5, 0.5)`. A proper gain-of-one or fan-in initializer needs a separate
  API: `Layer.zeros` is also the optimizer and gradient identity;
- the deep arm's result is equal-application but not equal-parameter, and no arm
  reaches the 25% chance line on this lane;
- the Bend arm is `d=32`, batch 8, FF=64. Burn-lab's recorded comparison is
  `d=64`, batch 16, FF=192.

Burn-lab's recorded 2,000-step article run uses the full architecture, 128
puzzles per hop, and reaches 100% at one hop. Its seen/unseen means are 35.4% /
25.8% for plain, 35.1% / 25.4% for looped fixed four passes, and 37.3% / 26.4%
for deep. These are a different lane; the Bend numbers above must not be
reported as a reproduction of them.

The next fidelity work is a proper initializer API, then the learned gate and a
true per-head Q/K norm. The convolution can return once it has a fast
matrix-threaded shift/scale form or the released grouped `Conv1d`.
