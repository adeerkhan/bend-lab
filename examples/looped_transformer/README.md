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
| looped | 4 | 10 | 258.6 s | 2.3252 ± 0.0412 | 11.20% ± 2.40 | 12.96% ± 3.16 |

The loss and accuracy columns are mean ± std over seeds 0, 1 and 2; the wall
times are the earlier idle single runs, not the seed sweep. Plain is ahead by
about five points seen and four points unseen, with overlapping seed ranges at
the edge. Both are below the 25% chance line at one hop (plain 16.9%, looped
8.3%). The looped test-time pass sweep is flat from 1 to 16 passes. The
convolution experiment is in the report; it did not help.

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
evaluated at `--eval-passes` (default `1,2,4,6,8,12,16`). The deep arm is not
in the harness yet: it needs a ten-block parameter type, which the current
shared-middle model does not have.

## Layout

```
examples/looped_transformer/
  main.bend                 model, puzzle reader, train/eval modes
  reference/make_data.py    deterministic puzzle batches (burn-lab RNG)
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
