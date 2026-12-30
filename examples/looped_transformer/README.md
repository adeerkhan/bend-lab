# Looped Transformer in Bend

A Bend port of the loop transformer experiment in
[`burn-lab/looped`](../../../../burn-lab/looped/README.md). The model has four
stored transformer blocks: one prelude block, two middle blocks reused for
several passes, and one coda block. The middle passes share their weights and
feed a recurrent message back into the next pass.

This is the Bend arm only. The PyTorch parity fixture and the trained Burn
reference live in `burn-lab`; this directory consumes their protocol, not their
code.

## Status

The Bend arm trains, and the same binary takes `passes` at run time. Plain and
looped use the same stored blocks and code path. Evaluation can run every hop
of a 128-puzzle sample in one process.

This v0 is deliberately reduced, and its numbers are **not** a verdict on the
article:

- RMSNorm gains and all zero-initialized weights use uniform `[-0.5, 0.5)`;
  a proper initializer needs a separate API because `Layer.zeros` also seeds
  the optimizer state;
- the message is `start + RMSNorm(message)`; the learned `keep`/`let_in` gate
  is absent;
- the four-token causal depthwise K/V convolution is available in
  `short_conv.bend` and parity-gated against PyTorch at 0.017x, but it is not
  enabled by default: its dense patch-matrix form costs about 10x and did not
  improve this lane;
- per-head Q/K RMSNorm before RoPE is absent;
- the model is `d=32`, four heads, batch 8, FF=64. Burn-lab's recorded
  comparison is `d=64`, batch 16, FF=192.

## Measured result

2,000 steps, 128 puzzles per hop, the same data for both arms. The default
model is the no-convolution `KVL`; the convolution experiment is in the report.

| arm | passes | layer runs | wall | loss | seen 1-8 | unseen 9-12 |
|---|---:|---:|---:|---:|---:|---:|
| plain | 1 | 4 | 108.6 s | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 |
| looped | 4 | 10 | 258.6 s | 2.3425 ± 0.0784 | 16.37% ± 1.91 | 18.29% ± 0.11 |

The loss and accuracy columns are mean ± std over seeds 0, 1 and 2; the wall
times are the earlier idle single runs, not the seed sweep, and the looped one
predates the gradient fix below. The two arms cannot be told apart: 0.1 points
seen and 1.2 points unseen, against a sampling error of 1.2 and 1.7 points a
seed. Both are below the 25% chance line at one hop (plain 16.9%, looped
15.1%). The looped weights score lower at one or two passes than at the four
they were trained with, and level from 4 to 16. The convolution experiment is
in the report; it did not help.

Looped numbers recorded before 2026-12-30 came from wrong gradients: `Repeat`
handed the backward its saved states oldest first, so with more than one pass
each pass used another pass's activations.

## Ablation harness

`reference/run_ablation.py` is the controlled run: each variant/seed trains
once, saves its parameters, then evaluates the saved weights at every requested
pass count.

```sh
BEND_MEM=6G scripts/bend-guard.sh make session TASK=looped-ablation \
  CMD="make looped-ablation BUILD=1 STEPS=2000 SEEDS=0,1,2"
```

It writes `summary.csv`, `summary.json` and `aggregate.json` under `OUT`
(default `/tmp/opencode/looped-ablation`), with per-hop seen/unseen means and
mean ± std over seeds. The binary reads three environment variables:
`LOOP_SEED` (initialization seed), `LOOP_SAVE` (checkpoint path after training)
and `LOOP_LOAD` (checkpoint before training or evaluation). The checkpoint is
the flat parameter array in `T.Layer` order.

Plain trains at one pass; looped trains at `--train-passes` (default 4) and is
evaluated at `--eval-passes` (default `1,2,4,6,8,12,16`). The deep arm has its
own binary and target, `make looped-deep`; see [`deep/`](deep/).

`--jobs 6 --threads 1` runs the seeds side by side, one thread and about 40 MB
each. The losses do not depend on the thread count.

## Gradient check

The binary's `grads <passes> <batch-file>` mode writes every parameter's
gradient after one forward and backward to `LOOP_SAVE`. The check builds the
looped and deep arms and compares each number with PyTorch autograd, at 1 and 4
passes; `make check` runs it with the other references.

```sh
reference/.venv/bin/python reference/test_looped_grads.py
```

## Layout

```
examples/looped_transformer/
  main.bend                 model, puzzle reader, train/eval modes
  deep/                     the eight-block equal-application control
  reference/make_data.py    deterministic puzzle batches (burn-lab RNG)
  reference/run_ablation.py seeds, checkpoints and pass sweeps
  reference/summarize_eval.py  aggregate the per-step evaluation log
  data/                     generated batches (gitignored)
  README.md
```

## Data

The chain puzzle: sixteen shuffled notes form four chains; one question asks
for the digit at the end of a chain. Answering needs one hop per note.

```sh
python3 reference/make_data.py --out data --steps 500 --batch 8 \
  --eval-all-count 128 --eval-all-batch 8 --eval-hops 12 --max-hops 8
```

Writes `data/train.bin`, one-step `eval-hop-{1..12}.bin` smoke files, and
`data/eval-all.bin`. The last is 12 hops × 16 steps × 8 sequences; each step
contains all of its inputs followed by all of its shifted targets.

## Run

```sh
# this machine's clang wrapper needs its LLVM libraries on the path
BEND_MEM=6G PATH=$HOME/.local/bin:$HOME/.bend/bin:$HOME/.elan/bin:$PATH \
  LD_LIBRARY_PATH=$HOME/.local/lib/llvm22 \
  scripts/bend-guard.sh bend -o .scratch/looped examples/looped_transformer/main.bend

.scratch/looped train_eval_all 2000 1 data/train.bin data/eval-all.bin
.scratch/looped train_eval_all 2000 4 data/train.bin data/eval-all.bin
python3 reference/summarize_eval.py results/<task>/runs/<run>.log
```

`train_eval` and `eval` remain for single eight-puzzle batches.
