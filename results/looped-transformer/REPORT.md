# Looped transformer, Bend v0: measured lanes

Local measurements of `examples/looped_transformer/main.bend`. The model is a
reduced Bend arm of `burn-lab/looped`: four stored transformer blocks (one
prelude, two shared middle blocks, one coda), runtime `passes`, answer-only
loss, and the 16-note chain puzzle. Evaluation uses 128 puzzles per hop:
`eval-all.bin` is 12 hops × 16 steps × 8 puzzles.

## Default model (no short convolution)

The default `KVL` is the two linear projections. RMSNorm is the published
`T.RMSNorm`; every zero-initialized parameter, including norm gains, is
uniform in `[-0.5, 0.5)`. The model is `d=32`, four heads, batch 8, FF=64.

Build run 441, exit 0, 51.7 s.

| arm | run | wall | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|
| plain, 1 pass | 340 | 108.6 s | 2.0886405 | 16.5% | 18.6% | 20.3% |
| looped, 4 passes | 341 | 258.6 s | 2.2999907 | 10.3% | 10.7% | 10.2% |

Both arms are below the 25% chance line at one hop and have not learned the
task. The two-step probe reproduces the same first losses as run 340
(`3.712968`, `3.8758836`), so this is the same model.

## Short-convolution experiment (available, not default)

`examples/looped_transformer/short_conv.bend` is a local depthwise causal
Conv1d (kernel 4, padding 3, no bias), written as a dense patch matrix because
`bendtorch@2.1.0.0` has no grouped Conv1d. Its parity probe matches PyTorch on
y, dx and dw0..dw3 at **0.017x** the oracle tolerance (run 425).

Enabling it in `KVL` gives:

| arm | run | wall | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|
| plain, 1 pass | 439 | 1073.9 s | 2.0790858 | 15.7% | 16.6% | 14.1% |
| looped, 4 passes | 440 | 3052.4 s | 2.3482094 | 9.3% | 10.0% | 8.6% |

It did not improve the task, and it costs about **10x** the default lane. The
dense patch-matrix implementation is the cost: a direct four-shift/per-channel
rewrite was parity-identical but slower still (104.7 s vs 23.1 s for two
steps), because the row-list shift and per-element scale are O(n·d²) in Bend.
The convolution is therefore kept as an available, parity-gated experiment,
not enabled in the default model.

## Superseded: the `RMSNormOne` lane

An earlier lane used a wrapper whose `zeros` returned 1 for RMSNorm gains. That
also seeded the gradient accumulator and the Adam moments, so the norm-gain
gradients started at 1. The model trained, but the numbers were not exact:
runs 350/351 reported 24.3% / 24.0% (plain) and 18.4% / 20.1% (looped). The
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
