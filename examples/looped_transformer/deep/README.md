# The deep arm: eight blocks applied once each

The equal-application control for the looped transformer. Four looped passes
apply the two shared middle blocks eight times; this arm applies eight separate
`Block()`s once each, so "more loops" and "more depth" can be told apart.

`make_deep.py` writes `.scratch/looped_deep.bend` from the committed example by
replacing only `Body`: the embedding and head stay as they are. The stack's
parameters and gradients are one flat `Mat<1, 92736>`, stepped by `LinearNB`'s
elementwise `mat_step`; each block's own forward and backward run through
`Layer.load`/`Layer.store` at an offset, so no block math is rewritten.

Why not spell the stack directly: an unrolled `Seq.at` with the nested parameter
type written out fails with `Error: an arity over 247`; a recursive Nat-count
definition builds at 8/10/12/16 blocks but its type is not accepted as an
explicit argument at `Layer.dump`/`Layer.load`. The flat wrapper avoids both.

```sh
BEND_MEM=2G scripts/bend-guard.sh bend .scratch/looped_deep.bend -o .scratch/looped_deep
BEND_MEM=4G scripts/bend-guard.sh python3 \
  examples/looped_transformer/reference/run_ablation.py \
  --binary .scratch/looped_deep --variants plain \
  --steps 2000 --seeds 0,1,2 --out /tmp/opencode/looped-deep
```

`make looped-deep` runs exactly that. The `--variants plain` name is the
harness's; the `passes` argument is ignored by this body, which is the point.
The measured result and its caveats are in
[`results/looped-transformer/REPORT.md`](../../../results/looped-transformer/REPORT.md).
