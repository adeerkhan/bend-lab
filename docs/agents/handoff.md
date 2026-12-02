# Handoff

One file, overwritten at the end of every session. A fresh agent reads this
first, then the issue it names, then `AGENTS.md`.

## 2026-11-28 — clean-runner setup, CPU Mamba-3 twins, and the looped Bend arm

### Goal

Make bend-lab a reproducible corpus for Bend ML: a clean hosted runner can
provision every fixture, the full gate reports unavailable CUDA lanes honestly,
and the Bend looped-transformer arm produces measured results rather than a
smoke claim.

### Landed on `main`

- `8c88632` — clean-runner fixtures and a self-contained DiT oracle. Setup now
  materializes the six SHA-pinned datasets, both GLM53 corpus windows, the
  Mamba-3 tiny dump and the MambaViT dump. The six DiT probes use
  `reference/oracle.py`; `test_dit_ref.py` keeps its two parity gates green and
  freezes the full-block gradient gap at 5.454x. MambaViT uses a deterministic
  sine image instead of downloading MNIST.
- `02f87cd` — looped evaluation at 128 puzzles per hop. `eval-all.bin` is 12
  hops × 16 steps × 8 puzzles; `train_eval_all` evaluates all 192 steps in one
  process and `summarize_eval.py` aggregates them. The generator now stops
  after 100,000 infeasible splits instead of spinning forever.
- `404c936` — RMSNorm gains initialize to one. The flat initializer randomizes
  zero-valued linear/embedding entries and preserves nonzero gains. This is a
  separate measured lane, not a delta against the random-norm lane.
- `dd4d0f6` — CPU-only Mamba-3 twins. `Mamba3` is a lazy proxy with a
  parameter-identical `PureMamba3` fallback when Triton/einops are absent. The
  GQA and outnorm twins use the same proxy. Five CUDA gates are reported as
  unavailable on a CPU runner; they still run when CUDA is present.

### Clean CI state

Hosted workflow `46264322873` (`4c4f36f`) is **success**. `make validate` ran
69m45s and `reference-long` ran 54m42s (the three long references plus the
`vit-step` smoke), both under the unchanged 90-minute limit. The previous run
had completed the full check but was cancelled in the smoke at 90 minutes, so
the smoke moved to the long job; no timeout was changed. Setup provisions every
fixture; the five CUDA/Triton gates are reported `unavailable`.

### GPU

Read `docs/agents/gpu.md` before any CUDA build, GPU gate or device timing. It
records the `CUDA_HOME`/`lib64` NVRTC layout, the `.venv-rf` split, the
`--gpu on/off` runtime, the five CUDA gates, and the lane rules. This machine's
CUDA package is `~/.local/cuda-nvrtc`; the hosted CI runner has no GPU, so those
five gates are `unavailable` there.

### Looped transformer: current state

**Default model: no short convolution.** Build run 441, 51.7 s. The published
`T.RMSNorm` is used and every zero-initialized parameter is uniform in
`[-0.5, 0.5)`. The multi-seed ablation (run 452, three seeds, 2,000 steps,
128 puzzles/hop) is in `results/looped-transformer/ablation/`:

| variant | run | loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---|---:|---:|---:|
| plain, 1 pass | 340 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 | 16.93% ± 1.63 |
| looped, 4 passes | 341 | 2.3252 ± 0.0412 | 11.20% ± 2.40 | 12.96% ± 3.16 | 8.33% ± 1.63 |

Plain is ahead by about five points seen and four unseen; the seed ranges
overlap at the edge. The looped test-time pass sweep (1,2,4,6,8,12,16) is flat
at seen 11.2–11.8% / unseen 12.9–13.7%. The harness is
`examples/looped_transformer/reference/run_ablation.py`; the binary reads
`LOOP_SEED`, `LOOP_SAVE` and `LOOP_LOAD`, and a save/load round trip
reproduced the same 192 accuracy lines. The harness wall times were measured
under heavy unrelated load and are not a benchmark. A deep arm is still
absent, so looping and extra compute are not fully separated.

**Short-convolution experiment, not default.** The parity-gated layer
(`0.017x`, run 425) was enabled in `KVL` and measured cleanly after the
`RMSNormOne` revert: plain run 439 (1,073.9 s, 15.7% / 16.6%, hop 1 14.1%) and
looped run 440 (3,052.4 s, 9.3% / 10.0%, hop 1 8.6%). It did not help and
costs about 10x, so it is not enabled. A direct four-shift/per-channel rewrite
was parity-identical but slower still (104.7 s vs 23.1 s for two steps)
because the row-list shift and per-element scale are O(n·d²) in Bend.

The learned `keep`/`let_in` gate and true per-head Q/K RMSNorm are still
absent. Per-layer fan-in and gain-of-one initialization need a BendTorch API
change: `Layer.zeros` is also the optimizer and gradient identity.

### Upstream state

- BendTorch #46 and #47 are open, mergeable, with green selected CI and no
  review yet. No public comment was posted without approval.
- bend-ml #40 remains draft at `4d07592`. The general round-trip statement is
  false without a size bound (`r*c <= 2^31`), and the `Fill.Other` construction
  is still incomplete. No axiom, `@unsafe` or unproved law was added.

### Next, in order

1. The **deep arm is unblocked** (2026-12-01): the 247-arity error came from an
   unrolled `Seq.at` spelling. A recursive `Deep(k : Nat)` builds at k=8, 10, 12
   and 16 under a 3 GB cgroup (92,736 cells at k=8). Wiring it into the training
   helpers still needs a spelling: recursive type functions are not accepted as
   explicit type arguments at `Layer.dump`/`Layer.load`. Use a flat-parameter
   wrapper (P is one Mat, blocks reconstructed with `Layer.load` at offsets),
   was implemented and measured on 2026-12-01 (3 seeds, 2,000 steps), and is
   committed as `examples/looped_transformer/deep/` with `make looped-deep`):
   deep 12.66 seen / 13.80 unseen vs looped 11.20 / 12.96, both below plain
   four blocks 16.31 / 17.12. Summaries in `results/looped-transformer/deep/`;
   the arm builds against the published `bendtorch@2.1.0.0`, so it is
   reproducible today.
2. Add the learned `keep`/`let_in` gate and a true per-head Q/K norm. This is
   blocked on the BendTorch initializer API merging (open PR #50): `Layer.zeros` is also the optimizer
   and gradient identity, so gain-of-one and fan-in cannot be expressed
   through it.
3. A full-model parity fixture against burn-lab's deterministic weights is the
   next local check; it will expose the remaining architecture gaps.
4. The dense patch-matrix convolution is correct but about 10x slower. A direct
   four-shift/per-channel rewrite was parity-identical (0.017x) but slower
   (104.7 s vs 23.1 s for two steps) because the row-list shift and per-element
   scale are O(n*d^2) in Bend. The performance fix needs a matrix-threaded
   shift and a specialized `Tile`/`Mul2` scale, or the upstream grouped
   `Conv1d` once released.
5. Keep #40 draft until the owner approves the size-bounded statement.
