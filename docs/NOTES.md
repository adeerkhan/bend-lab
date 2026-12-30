# Notes

## 2026-12-30: the looped and deep transformers were trained on wrong gradients

- **Found by a port.** The same model in Blood and in PyTorch ended the
  2,000-step looped run at 2.1453705 where this repository had 2.2999907; the
  plain arm agreed. The port also reports that the wrong order, repeated in
  PyTorch, gives our old seed-0 loss exactly (2.2960918).
- **Looped.** `rep_fwd` returned the saved states oldest first and `rep_bwd`
  takes the head of the list from the last pass back, so with more than one pass
  each pass used another pass's activations. It now returns them newest first.
- **Deep.** `flat_bwd_go` ran the backward from block 0 to block 7. The arm does
  not use `Repeat`, so the first bug did not touch it, but checking that claim
  found this one. It now starts at the last block.
- **The check.** `reference/test_looped_grads.py` compares every gradient on
  batch 0 with PyTorch autograd at `1e-6 + 1e-5 * |torch|`, through a new `grads`
  mode of the binary. Before: 1 pass inside, 4 passes 29 of 40 outside, deep 73
  of 76 outside (runs 627, 628). After: all inside, worst 0.328 (run 631). The
  loss fell normally with the wrong gradients, so no training curve showed it.
- **Retrained** (Bend 2.0.38, 2,000 steps, 128 puzzles a hop; runs 632-634).
  Plain repeats its old numbers exactly: 16.31 / 17.12 seen / unseen. Looped is
  16.37 ± 1.91 / 18.29 ± 0.11 (was 11.20 / 12.96), deep 17.12 ± 0.56 / 16.08 ±
  1.19 (was 12.66 / 13.80). Seed 12345 looped: loss 2.1453705, 16.11 / 19.53,
  hop 1 20.31, the values of the Blood and PyTorch runs.
- **What still holds.** Looping shows no clear gain, and passes beyond the
  trained four do not help. **What does not:** plain five points ahead of looped,
  eight blocks ahead of four passes, and a flat sweep from one pass (one pass is
  2.7 points below four on seen hops). No arm reaches the 25% chance line.
- **Not repeated:** the looped short-convolution run (440) and the older
  initialization and Q/K norm probes (351, 388, 424). Their looped numbers are
  marked in the entries below; their plain numbers stand.
- A block has 10,304 parameters, not the 11,584 the reports gave. The deep stack
  is stored in a matrix nine blocks wide, and the ninth is never read.
- `run_ablation.py` takes `--jobs` and `--threads`: the losses are identical at
  1, 2, 4, 8 and the default threads, so seeds can run side by side at one
  thread and about 40 MB each.

## 2026-12-25: precision fixes, copy layers and the k-means oracle (#49, #47, #48)

- **#49 pipeline and preprocess.** Both now use Neumaier-compensated column
  sums (`PipeCol`, `PrepCol`) and divide the sum and correction separately
  before adding them. `preprocess.standardize` no longer calls
  `bend-ml-tensor`'s `Mat.layernorm`; it walks the rows directly. On the
  offset fixture (fourteen `8388612`, then `8388611` and `8388613`) both
  return mean `8388612`, std `0.35355338` and a transformed cell of `0`.
  Mixed-sign cancellation and constant-three-row checks pass against float64:
  `reference/test_pipeline.py` and `reference/test_preprocess.py` passed on
  Bend 2.0.38 (runs 620, 626), and the three package golden outputs match.
- **#47 copy budgets.** `reference/test_copy_layers.py` checks six small
  BendTorch layers on `[-1, 3]` and `[8388611, 8388613]` against float64.
  `Linear`, `RMSNorm` and `LayerNorm` make zero `blk_copy` calls; `ReLU`,
  `Softmax` and `Sigmoid` make one each. Injected clones in `Linear` and
  `ReLU` left values unchanged and raised the counts to 1 and 2, over their
  budgets (run 610, Linux x86-64, Bend 2.0.38, one CPU thread).
- **#48 k-means oracle.** `reference/test_cluster_property.py` generates
  deterministic small Lloyd cases with large offsets, translations and mixed
  signs, and compares labels, centres and inertia against an independent
  float64 implementation. The oracle caught that adding the correction to
  the total before division loses it again; dividing the sum and correction
  separately in `cluster/main.bend` fixed it (runs 613-622). Exact fixtures
  still require exact centres/inertia; generated centres allow one F32
  representable step. `make check-fast` passed 33/33 (run 623). No timing,
  GPU or throughput claims.

## 2026-12-24: ReLU copy budget (#45)

`make session TASK=relu-copy CMD="scripts/bend-guard.sh reference/.venv/bin/python reference/test_copy_budget.py"`
passed on Linux x86-64 with Bend 2.0.38 and 2.0.40, BendTorch 2.1.0.0 and
tensor-array 0.1.20.0 (runs 546 and 545). The executable runs with
`+RTS --threads 1 --gpu off -RTS`. ReLU on `[-1, 3]` produced `[0, 3]`
as both output and saved activation. The fixture made one `blk_copy` call.
An extra input clone left the values unchanged and produced two calls.
Putting that clone inside the baseline also made the test exit 1 (560).

`make check` discovers `reference/test_copy_budget.py` with the other
reference tests. Instrumentation changes only the temporary C file. Missing
or ambiguous hooks fail the check. The count measures calls to this helper
in the whole fixture. No timing, byte count or GPU behaviour was measured.

## 2026-12-24: k-means precision (#46)

`make session TASK=cluster-precision CMD="scripts/bend-guard.sh reference/.venv/bin/python reference/test_cluster.py"`
on Linux x86-64 with Bend 2.0.38 and 2.0.40 reproduced a one-round failure
(runs 530 and 529). Fourteen first coordinates equal 8388612 and the last
two differ by one in opposite directions. The old centre was 8388610,
below every input. Squared error rose from 2 to 66. Two large, finite
distances also exposed the fixed `1e30` initial bound in `nearest`.

Neumaier summation recovered the low bits, including in a mixed-sign column.
Multiplying by the rounded reciprocal still moved three identical values
from 8388613 to 8388614 (run 536). Dividing the corrected sum by the count
fixed that case. The original six-row outputs now round to the same values
as NumPy (`centre 1` 10.333333, inertia 2.6666667). The new cases use exact
comparisons. The existing tolerances are unchanged. The search now compares
against the first distance, preserving the first index on ties.

The same command passed on both compilers (537 and 550). With 2.0.38,
`make session TASK=cluster-precision CMD="scripts/bend-guard.sh make check-fast"`
passed 33/33 including the cluster kernel verdict (547). The test imports
the workspace file directly. `bendenv lock --check` and `bendenv check`
passed after syncing the local package. No throughput comparison was run.

`make session TASK=cluster-precision CMD="scripts/bend-guard.sh reference/.venv/bin/python reference/test_kmeans.py"`
on 2.0.38 (561) gave the same wine sizes as NumPy, `[2384, 990, 3123]`,
and inertia 50645.613 against 50645.64456047263. On 2.0.40 the wine
experiment fails to build. `bend datasets/main.bend --check-only` in the
workspace environment (556) reproduces it independently: Base and
`bend-kit-http@0.36.0.0` both declare `Lost`. The package pin is unchanged.
The wine experiment also passed on 2.0.38 (564):
`make session TASK=cluster-precision CMD="scripts/bend-guard.sh reference/.venv/bin/python reference/experiment.py --task wine-kmeans --out .scratch/cluster-precision --no-latest"`.

The first full `make check` was interrupted by a host restart (555).
`BEND_MEM=4G BEND_BIN=$HOME/.bend-side/2.0.38/bin/bend TMPDIR=$PWD/.scratch/tmp make session TASK=cluster-copy-full CMD="scripts/bend-guard.sh make PATH=$HOME/.bend-side/2.0.38/bin:$HOME/.elan/bin:$PATH check"`
reached 98
passing checks, including the cluster golden output, before the memory
guard killed a Bend process (569). Both changed references passed through
`check_all.run` separately (570). The full suite remains unverified.

## 2026-11-29 — measurement protocol for model comparisons

- Added `docs/agents/measurement.md`, linked from `AGENTS.md`: one question, a
  fixed protocol table, at least three seeds, an equal-application control,
  held-out data, variance, the lane/hardware, the exact command, and the
  negative results. It is the burn-lab comparison discipline written down for
  this repository.
- A missing control is recorded as absent, not inferred. The deep arm is the
  current example: its ten-block form cannot be built under Bend 2.0.38's
  247-arity limit, so the report says so instead of treating looped as “more
  compute”.

## 2026-12-01 — the deep arm was blocked by a spelling, not the compiler

*Corrected 2026-12-30: one block is 10,304 cells, not 11,584, and this `Deep(k)` holds k + 1 blocks, because its base case is a block too. See the entry of that date.*

The "arity over 247" wall came from writing `Deep8`/`Deep10` as *unrolled*
`T.Seq.at` expressions with all the nested parameter types spelled out at one
call site. A recursive definition over a Nat count builds instead:

```bend
def Deep(k: Nat) -> T.Layer<DeepP(k), A(D()), A(D()), DeepS(k)>:
  match k:
    case 0n: Block()
    case 1n+q: T.Seq.at(BlockP, DeepP(q), A(D()), A(D()), A(D()),
                       BlockS(), DeepS(q), Block(), Deep(q))
```

Bend 2.0.40 checks and builds `Deep(8n)` through `Deep(16n)` under a 3 GB
cgroup: 92,736 / 113,344 / 133,952 / 175,168 cells respectively (one block is
11,584 cells). So no flat-parameter layer and no compiler change is needed.
The equal-application control is `Deep(8n)`: four looped passes apply two
blocks eight times, and the control applies eight separate blocks once each.

**Building is not the same as training it.** Substituting the model's helpers
(`init_params`, `dump`, `load`, `train_run`) to take the deep parameter type
typechecks when the type is written recursively, but then fails at the
`Layer.dump`/`Layer.load` call sites: Bend does not treat the recursive type
function and its unfolded `Two<...>` form as the same type in an explicit type
argument. A template Nat in the type function is refused (a `match` on `~k`
cannot infer). So the training harness still needs one of two spellings: a
script-generated explicit eight-fold `Two` type repeated at every call site,
or a flat-parameter wrapper (P is one `Mat`; each block is reconstructed with
`Layer.load` at an offset and the gradient stored back the same way). The
second is the robust route and reuses each block's own closures.

I tried the first route on 2026-12-01: generated `DN0..DN7` with the eight-fold
`Two<BlockP, ...>` and `Two<BlockS(), ...>` types spelled out, then rewrote the
model's typed helpers (`init_params`, `dump_bind`, `load_bind`, `train_run`) to
use them. It still fails at `Layer.dump` with expected and observed eight-fold
types that print identically — Bend does not accept the two spellings as the
same type in that argument position. A template Nat in the type function is
also refused (`match ~k` cannot infer). So do not retry type substitution:
write the flat-parameter wrapper.

## 2026-11-29 — deep arm blocked by the compiler's 247-arity limit (superseded)

- `Deep2`, `Deep4` and `Deep6` compositions of `Block` type-check. A
  `Deep6` layer alone builds and reports 61,824 parameters.
- `Deep8` and `Deep10` fail to build with `Error: an arity over 247`, and the
  full `ModelDeep` with `Deep6` fails the same way, with both `T.Seq` and
  `T.Seq.at`. `Deep4` builds, but the existing plain model already runs four
  independent blocks, so it is not a useful depth control.
- The wall is the compiler's constructor arity, not the parameter count or the
  model. A ten-block deep arm needs a flat-parameter/custom layer or a compiler
  change. The deep definitions were reverted; the harness remains plain/looped.
- No gate or tolerance was changed. The multi-seed plain/looped result still
  stands; it simply cannot yet separate looping from extra compute with a
  deep-6/deep-10 control.

## 2026-11-29 — main CI job reached 90 minutes in the smoke stage

- Hosted run `46252550498` (`235ebc4`) completed the full check but was
  cancelled at the 90-minute limit while the `vit-step` smoke binary
  (`mlbend-exp-vit-step`) was running. The `reference-long` job passed in
  47m39s. This was runner slowness, not a gate failure.
- No timeout was loosened. The smoke moved to the `reference-long` job:
  `make smoke` is now a target, `scripts/validate.sh` skips it when
  `CI_SPLIT=1`, and the workflow runs it after `make check-long`. The main job
  is now env-check, the cheap gate and the full check only.
- `make smoke` passed standalone in 140.0 s (run 454), and hosted run
  `46264322873` (`4c4f36f`) passed: `make validate` 69m45s and
  `make check-long` 54m42s, both under the 90-minute limit.

## 2026-11-29 — looped multi-seed ablation harness

*Corrected 2026-12-30: the looped numbers below came from wrong gradients (each pass's backward used another pass's activations). The plain numbers stand. See the entry of that date.*

- The looped binary now reads `LOOP_SEED`, `LOOP_SAVE` and `LOOP_LOAD`.
  `train_run` loads a checkpoint or initializes from the seed, saves the flat
  parameter array after training, and `eval_all` can load it. A save/load round
  trip reproduced the same 192 accuracy lines exactly.
- `examples/looped_transformer/reference/run_ablation.py` trains each
  variant/seed once, saves, and evaluates at `1,2,4,6,8,12,16` passes. Run 452:
  three seeds, 2,000 steps, 128 puzzles per hop. Summaries are in
  `results/looped-transformer/ablation/`.
- Plain: loss 2.3554 ± 0.1098, seen 16.31% ± 2.02, unseen 17.12% ± 1.08,
  hop 1 16.93% ± 1.63. Looped: loss 2.3252 ± 0.0412, seen 11.20% ± 2.40,
  unseen 12.96% ± 3.16, hop 1 8.33% ± 1.63. Plain is ahead by about five points
  seen and four unseen; the seed ranges overlap at the edge.
- The looped pass sweep is flat: seen 11.2–11.8%, unseen 12.9–13.7% from 1
  through 16 passes. More test-time loops do not help, as in burn-lab.
- The harness wall times were measured under heavy unrelated load and are not
  a benchmark; the idle single-run timings remain 108.6 s plain and 258.6 s
  looped. A deep arm is still absent, so looping and extra compute are not yet
  fully separated.

## 2026-11-29 — agent GPU guide

- Added `docs/agents/gpu.md`, linked from `AGENTS.md` and the README's GPU
  section. It covers `CUDA_HOME`, the `lib64` NVRTC path, the LLVM library path,
  the CPU/CUDA venv split, the `--gpu on/off` runtime, the five CUDA gates, the
  `unavailable` status on a CPU runner, the lane rules, and the known failure
  modes (`libnvrtc.so.13`, missing clang, CPU venv at `.venv-rf`).
- No code, gate or package version changed. The guide records the current pins:
  `bendtorch@2.1.0.0`, `bendtorch-gpu@2.1.0.0`,
  `bend-ml-tensor-array@0.1.20.0`, `bend-ml-tensor-gpu@0.1.5.2`.

## 2026-11-28 — `RMSNormOne` corrupted the optimizer state; reverted

- `RMSNormOne` returned 1 from `zeros` so the norm gains would initialize to
  one. But `Train.new` and `OptState.new` also call `Layer.zeros` for the
  gradient accumulator and the Adam moments. The norm-gain gradients therefore
  started at 1 instead of 0, and Adam's first step saw a fabricated gradient.
- The model still trained, but the v0.2 numbers in runs 423/424 came from that
  state and are not exact. The layer is reverted to the published `T.RMSNorm`,
  and `init_fill_go` randomizes every zero parameter as in the original v0.
  This is the same `Layer.zeros` API limitation that blocked per-layer fan-in.
- Clean rebuild run 437 took 70.9 s; two steps printed 4.1497974 and 3.6094952.
  The clean 2,000-step reruns are recorded in the convolution entry above; the
  convolution is not the default. Hosted CI `46236948263` (`9aa3629`, default
  no-convolution model plus the `test_short_conv` probe) passed:
  `make validate` 68m43s, `make check-long` 44m23s.

## 2026-11-28 — direct shift/scale convolution: parity passes, slower than dense

- I replaced the dense patch matmul with the direct form
  (`sum_j w_j * shift(3-j, x)`) and its adjoint. The parity probe still matched
  PyTorch on y, dx and dw0..dw3 at **0.017x** (run 433), and the first two
  training losses were identical to the dense implementation
  (`6.525202`, `5.3460016`), so the math is the same.
- It was slower, not faster: a two-step train/eval took **104.7 s** against
  **23.1 s** for the dense patch form. The row-list shift uses `List.get`,
  which walks the list, so each shift is O(n*d^2); the per-element scale loops
  add the same factor. The dense version's `Mat.matmul` is the optimized path.
- A generic `Tile(1,n,d)` also returns `Mat<Nat.add(n,0),d>` rather than
  `Mat<n,d>`, so an optimized `Tile`/`Mul2` scale would need a specialized
  width (the model's 528 x 32) or a type-level `Nat.mul(1,n) = n` lemma.
- The code was reverted to the dense convolution. The next performance step is
  a matrix-threaded shift (read a row, recurse with the returned matrix) plus a
  specialized `Tile`/`Mul2` scale, or the upstream grouped `Conv1d` once a
  release contains it.

## 2026-11-28 — looped short convolution: parity passes, no accuracy gain

*Corrected 2026-12-30: the looped numbers below came from wrong gradients (each pass's backward used another pass's activations). The looped convolution run was not repeated. See the entry of that date.*

- `examples/looped_transformer/short_conv.bend` implements the four-token
  causal depthwise K/V convolution as a dense patch matrix: patches are
  `N x 4d`, the block-diagonal weight is `4d x d`, and `y = P W`. The backward
  is `dP = dy W^T`, `dW = P^T dy`, then the adjoint of the patch map.
- The parity probe (`short_conv_probe.bend`, `reference/test_short_conv.py`)
  matches PyTorch `conv1d(groups=d)` on y, dx and dw0..dw3 at **0.017x** the
  oracle tolerance (run 425). The model build run 421 took 69.3 s. Hosted CI
  `46161208616` then passed with the new probe in the main job: `make validate`
  53m57s, `make check-long` 49m36s, both under the 90-minute limit.
- Plain run 423: 2,000 steps, 888.2 s, final loss 2.1289926, seen 23.2%,
  unseen 24.4%, hop 1 21.9%. Looped four-pass run 424: 2,261.5 s, final loss
  1.9377306, seen 19.9%, unseen 20.9%, hop 1 20.3%. These used `RMSNormOne` and
  are **superseded** by the clean reruns: plain run 439 (1,073.9 s, final
  2.0790858, seen 15.7%, unseen 16.6%, hop 1 14.1%) and looped run 440
  (3,052.4 s, final 2.3482094, seen 9.3%, unseen 10.0%, hop 1 8.6%). The
  convolution did not unlock one-hop lookup, costs about 10x, and is **not
  enabled in the default model**. The default no-convolution lane is runs
  340/341: plain 16.5% / 18.6%, looped 10.3% / 10.7%, at 108.6 s / 258.6 s.
- Two Bend constraints surfaced. A layer's `zeros` field is also the optimizer
  and gradient identity, so it cannot carry an initializer. And a four-row
  parameter type pushed the composed model over the compiler's 247-arity
  limit; packing the four taps into one `1 x 128` row fixed it. The layer now
  uses one matrix parameter and one `Mat.matmul` per K/V pass.

## 2026-11-28 — looped init and Q/K norm probes: no accuracy gain

*Corrected 2026-12-30: the looped numbers below came from wrong gradients (each pass's backward used another pass's activations). Those probes were not repeated. See the entry of that date.*

- **Per-layer fan-in through `Layer.zeros` is not available.** The first
  attempt encoded `1/sqrt(fan_in)` in a custom linear layer's `zeros`. That
  works for `init_params`, but `Train.new` and `OptState.new` also call
  `Layer.zeros` for the gradient accumulator and the Adam moments. The
  sentinels corrupted both, and every run printed `loss nan` at step 2. The
  model files were reverted; this is a BendTorch API constraint, not a Bend
  bug: `zeros` means “additive identity”, not “initializer”.
- **A global fan-in scale helped the loss, not the accuracy.** Scaling every
  zero-initialized weight by `2/sqrt(32)` gave the plain arm a final loss of
  1.716 (run 382) and seen/unseen 23.1% / 24.2%, with hop 1 at 14.8%. The
  norm-init baseline is 2.1634831 and 24.3% / 24.0%, hop 1 20.3%. The change
  was reverted.
- **Full-width Q/K RMSNorm did not help.** The reference normalizes each
  head's slice; the Bend probe applied one 32-wide RMSNorm to Q and one to K
  before RoPE. Plain reached 23.7% / 22.1% (run 387); looped reached 18.8% /
  20.3% (run 388), against the baseline's 24.3% / 24.0% and 18.4% / 20.1%.
  The code was reverted; a true per-head norm needs a reshape or a custom
  head-width layer.
- The short K/V convolution remains the likely blocker for one-hop lookup.
  The released `bendtorch@2.1.0.0` still lacks the grouped `Conv1d` merged in
  upstream PR #45, so the next attempt needs a local layer with a PyTorch
  forward/backward parity gate.

## 2026-11-28 — clean CI green on the hosted CPU runner

- Hosted workflow `46143520699` (`4d3ca67`) is **success**. The main
  `make validate` job ran 12:12:45–13:22:22 UTC (69m37s); the
  `reference-long` job ran `make check-long` 12:12:44–13:09:24 (56m40s).
  Both are under the unchanged 90-minute limit.
- Setup now provisions the six pinned datasets, MNIST, both GLM53 corpus
  windows, the GLM hybrid `data/h` weights, the Mamba-3 tiny dump and the
  MambaViT dump. The five CUDA/Triton gates print `unavailable` and are
  counted separately. The three long references run in `reference-long`.
- The previous main-job run was 177/182 with five errors; the fixes are the
  GLM `data/h` preparation and the lane-robust DiT gap gate. Each now passes
  standalone: canary 4/4, h_bwd 33/33, h_bwd128 34/34, iso2 3/3, DiT ref PASS.
  The main job exits 0, so every available gate in its lane passes.
- No gate, tolerance or timeout was loosened.

## 2026-11-28 — clean-runner GLM weights and a lane-robust DiT gap gate

- Hosted run `46137018192` (`6279c2b`) split the jobs and kept both under the
  90-minute limit; `make check-long` passed in 60m42s. The main job finished
  **177/182** with five errors: `test_dit_ref.py` and four GLM tests
  (`test_glm53_canary.py`, `test_glm53_h_bwd.py`, `test_glm53_h_bwd128.py`,
  `test_glm53_iso2.py`).
- The four GLM tests start a program whose default weights are
  `examples/language/glm53_flash/data/h`. A clean runner had no `h/`, so the
  program printed its header and failed at the first weight read. Setup now
  runs `reference/glm53_h_data.py --prepare`; the generated tree hashes to
  `ad64589cff4930260c2148c4c1c439807967fc070bece48201b7333fd243d4e0`
  and is byte-identical to the existing local copy.
- `test_dit_ref.py` froze the full-block gradient gap at exactly 5.454x. The
  hosted CPU runner measures 2.038x for the same probe, so the frozen digits
  were a lane property, not a composition change. The gate now requires the
  gap to stay above 1.0x and prints the measured value; the oracle tolerance
  is unchanged and the full block is still FAIL by design. Both lanes are
  recorded: 5.454x local, 2.038x hosted CPU.

## 2026-11-28 — CI splits the three long references into a second job

- Hosted run `46127994381` (`60fd377`) reached the full gate and was cancelled
  at the workflow's 90-minute limit (job 09:00:17–10:30:33 UTC). The cancelled
  step log names `mv_train.bin` as the running process, so the
  `test_mamba_vit_train.py` gate was the last one still executing. The gate
  timeout is 1800 s; the job timeout, not a gate, was the limit.
- No gate or timeout was loosened. `check_all.py` gained `--without-long`
  (prints `deferred` for the three long references) and `--only-long` (runs
  only them). `make check-ci` and `make check-long` wrap the two modes, and
  `scripts/validate.sh` selects `check-ci` when `CI_SPLIT=1`.
- The push workflow now has two jobs with the same 90-minute limit:
  `make validate` with `CI_SPLIT=1`, and `reference-long` running
  `make check-long`. Both must pass. The scheduled `make validate LONG=1` job
  is unchanged and keeps its 240-minute limit.
- The main job's full-gate log is now uploaded on `cancelled()` as well as
  `failure()`, so a job-timeout cancellation leaves the exact gate log.

## 2026-11-28 — MNIST fixture completes the clean-runner full check

- The MambaViT training gate imports `torchvision` and reads
  `/tmp/opencode/mnist`. Neither was provisioned on a clean runner, so the
  local CPU full check stopped at `test_mamba_vit_train.py` with
  `ModuleNotFoundError: No module named 'torchvision'`.
- `reference/requirements.txt` now pins `torchvision==0.29.2`, and
  `reference/materialize_mnist.py` downloads the four canonical MNIST gz files
  to that cache with pinned SHA-256 values. It removes any stale extraction so
  torchvision re-extracts the verified archive. `scripts/setup.sh` calls it.
- After the fix, `test_mamba_vit_train.py` passes on CPU in 772.8 s (run 366;
  gate 1800 s): loss curve worst 9.468e-08, train hits 13/96 both sides, test
  hits 11/64 both sides, final weights worst 2.476e-05. The local CPU full
  check before the fix was **184/185 passed, 5 unavailable**, with this gate as
  the only error; the gate now passes on its own and is included in the next
  full run.

## 2026-11-28 — Mamba-3 pure constructor makes the CPU runner self-contained

- `mamba3_twin.Mamba3` is now lazy: it imports the fused module only when a
  caller constructs it, and falls back to `PureMamba3` when Triton/einops are
  unavailable. `PureMamba3` mirrors the vendored constructor's random-draw
  order and parameter shapes for SISO, GQA and outproj-norm. The GQA and
  outnorm twins use the same proxy, so their pure recurrences no longer import
  the fused stack at module load.
- CPU `torch 2.15.0+cpu` and the CUDA reference `torch 2.11.0+cu128` produce
  identical state-dict SHA-256 values for all three configurations at seed 71:
  SISO `84b2dc9f...`, GQA `29698ffe...`, outnorm `96375cce...`. The CPU-generated
  tiny-LM `w_init/manifest.json` is byte-for-byte equal to the CUDA-generated
  one (19 tensors, 71,952 parameters).
- CPU-only runs pass: `test_mamba3_fd.py` (run 357, 2.2 s),
  `test_mamba3_step_gqa.py` (run 360, 38.1 s),
  `test_mamba3_step_on.py` (run 361, 33.1 s), and
  `test_mamba3_step_varlen.py` (run 362, 30.5 s), each with
  `PYRF=reference/.venv/bin/python`.
- The CPU runner now marks five gates unavailable instead of three:
  `test_mamba3_bf16_curve.py`, `test_mamba3_cases.py`,
  `test_mamba3_clamps.py`, `test_mamba3_lanes.py`, and
  `test_mamba3_wrap.py`. Each invokes a CUDA path. They still run when CUDA is
  present; no check is silently skipped.

## 2026-11-28 — looped transformer: RMSNorm gains start at one (measurement)

*Corrected 2026-12-30: the looped numbers below came from wrong gradients (each pass's backward used another pass's activations). That lane was already superseded. See the entry of that date.*

- `RMSNormOne` keeps the published RMSNorm forward, backward and parameter
  round trip, but changes its zero initializer to a gain of one. The flat
  initializer now randomizes zero-valued entries (linear and embedding
  weights) and preserves nonzero initial gains. The previous lane randomized
  every parameter, including norm gains.
- Build run 349: 115.5 s. Plain run 350: 2,000 steps, 92.1 s, final loss
  2.1634831, seen 24.3%, unseen 24.0%, hop 1 20.3%. Looped four-pass run 351:
  229.3 s, final loss 2.1318007, seen 18.4%, unseen 20.1%, hop 1 25.0%.
  Summaries are runs 352 and 353.
- Plain reaches the chance line overall but does not learn one-hop lookup;
  looped remains below chance overall. The change is closer to the reference
  initialization, but the Bend v0 still lacks the gate, short convolution and
  per-head Q/K norm, and its linear weights are not fan-in scaled. The two
  initialization lanes are reported separately in
  `results/looped-transformer/REPORT.md`.

## 2026-11-28 — looped transformer: 128 puzzles per hop, and an undertrained v0

*Corrected 2026-12-30: the looped numbers below came from wrong gradients (each pass's backward used another pass's activations). The plain numbers stand. See the entry of that date.*

- `eval-all.bin` is now one hop-major file: 12 hops × 16 steps × 8 puzzles,
  or 128 puzzles per hop. `train_eval_all` trains once and evaluates all 192
  steps in the same process; `summarize_eval.py` aggregates each block of 16
  accuracy lines. The generator now fails after 100,000 infeasible splits
  instead of spinning forever when `--max-hops` is too small, and rejects a
  training/evaluation batch other than the binary's compiled batch of eight.
- Build run 338: 118.8 s. Plain run 340: 2,000 steps, 108.6 s, final loss
  2.0886405, seen 16.5%, unseen 18.6%. Looped four-pass run 341: 258.6 s,
  final loss 2.2999907, seen 10.3%, unseen 10.7%.
- Both arms are below the 25% four-digit chance line at hop 1: plain 20.3%
  (26/128), looped 10.2% (13/128). The earlier eight-puzzle smoke (25.0% and
  12.5%) was noise. The full per-hop table and commands are in
  `results/looped-transformer/REPORT.md`.
- The first 128-puzzle lane was not the burn-lab architecture. It lacked the
  learned `keep`/`let_in` gate, the four-token depthwise K/V convolution and
  per-head Q/K RMSNorm; it initialized every parameter, including norm gains,
  uniformly in `[-0.5, 0.5)`; and it was `d=32`, batch 8, FF=64 against
  burn-lab's `d=64`, batch 16, FF=192. The grouped `Conv1d` is merged upstream
  in BendTorch PR #45 but is not in the released `bendtorch@2.1.0.0`. The result
  was an undertrained Bend smoke, not a loop-transformer verdict.

## 2026-11-28 — clean-runner fixtures and self-contained DiT policy (tooling)

- `scripts/setup.sh` now provisions the inputs that the full check previously
  found only on a developer machine: the six pinned dataset downloads, the two
  GLM53 `corpus128` windows, the Mamba-3 tiny corpus/twin dump, the MambaViT
  forward/backward dump, `.scratch` and `/tmp/opencode`. Dataset downloads are
  SHA-256 checked before reuse; generated fixtures are deterministic.
- `reference/oracle.py` carries the same `ATOL=1e-6`, `RTOL=1e-5` policy as the
  upstream BendTorch checkout. The six DiT probes and `test_dit_ref.py` now use
  the local file, so bend-lab no longer needs a sibling checkout to test
  itself. `test_dit_ref.py` passes with its two parity gates green and the
  full-block gradient gap frozen at 5.454x.
- The reference environment installs pinned CPU `torch==2.15.0` and
  `numba==0.68.1`. MambaViT's dump uses a deterministic sine image instead of
  downloading MNIST; its forward and backward gates still pass.
- On a CPU-only reference environment, `test_mamba3_bf16_curve.py`,
  `test_mamba3_cases.py`, `test_mamba3_clamps.py`, `test_mamba3_lanes.py` and
  `test_mamba3_wrap.py` print `unavailable: needs CUDA/Triton` and are counted
  separately. They still run when CUDA is present. No tolerance or timeout was
  changed.

Measured with `scripts/setup.sh` (exit 0), `make session TASK=dit-ref-local-oracle
CMD="reference/.venv/bin/python reference/test_dit_ref.py"` (run 326, exit 0,
58.3 s), `make session TASK=mamba-vit-fwd-final ...` (exit 0, 4.9 s),
`make session TASK=mamba-vit-bwd-final ...` (exit 0, 21.6 s), and
`make session TASK=ci-fast-final CMD="make check-fast"` (run 347, 33/33, 43.1 s).
A full `make check` reached 166/190 with no `ERROR` line before the session
environment restarted and its `/tmp` log was lost; it is not counted as a pass.

## 2026-11-15 — MambaViT A3: the checksums, not the loss curve, test the update

- **A rotated flat gradient passes a 1e-3 loss gate.** The trainer keeps the
  83,050 parameters as one flat list in `named_parameters()` order (`pos`,
  `cls`, then the patch embedding, the eight blocks, the final norm and the
  head) and builds each image's gradient by prepending, which reverses the
  order of the prepends. The first version put the patch embedding's six
  tensors in front of `pos`/`cls` and rotated the first 2,272 values by
  1,632. Every weight still moved by ~1e-3 (AdamW's first step is
  `±lr/(1-0.9) = ±1e-3` on any element whose gradient is above eps), so the
  loss moved by ~1e-6 and a 1e-3 loss gate would have passed. The per-tensor
  sums of squares localized it in one run: six tensors off by `1e-02` to
  `1e-04`, the other 102 under `1e-06`. The order now matches the manifest
  and all 108 are under `4e-06` after one step.
- **The first AdamW step is a sign, not a magnitude.** With `v` starting at
  zero, `sqrt(v)/sqrt(1-0.999) = |g|` and `m/(1-0.9) = g`, so the update is
  `lr*g/(|g|+eps)`: `±1e-3` for every element whose gradient clears `eps`,
  and damped only in the `1e-8` neighbourhood. Any tensor whose gradients
  land near `1e-8` therefore has an update that depends on the last float32
  digit (the `pos_embedding` gradient has entries at `3.7e-08`, and its
  checksum agrees at `5.7e-05` where the rest agree at `1e-06`). That is a
  property of the schedule, not of the port.
- **The bias the A1b/A2 dump could not carry.** `to_patch_embedding.1.bias`
  is zero in the seed-0 dump, so the forward gate's program never adds it
  and the backward gate's LayerNorm reads the unbiased `pre`. After one
  update it is no longer zero, and the LayerNorm is over the 16 patch
  values, so the bias is not a shift the mean can absorb: both directions
  need it. The probes are unchanged; the trainer adds it in both.
- **The scan's per-token state rows are a carry, not an index.** The A2
  backward reads `h_t` and `h_{t-1}` out of the 50x1024 state list with
  `take_row`, which walks up to 51,200 values per token per block. Passing
  the remaining list and the row one ahead instead took the A2 probe's
  8.36 s single image to 12.8 s per *training* image including the update,
  the flat accumulation and the parameter slicing; the carry is exact (the
  row one ahead is `h_{t-1}`, empty at the last token, where the probe's
  `hp_of` returns zeros).
- **The budget is the honest part of the result.** Measured 2026-11-15
  (`reference/test_mamba_vit_train.py`): 1869.8 s wall for the 160 training +
  256 held-out images (4.49 s per image), so the 2,048-image subset the task
  asked for is on the order of hours and one 60,000-image epoch on the order
  of days. The gate therefore
  trains 160 images (5 steps of 32) and evaluates 256 held-out images, with
  the same schedule on both sides, and prints that the twin's 94.61 %
  full-epoch number is `unavailable` on Bend.

Every finding, every measurement and every discarded hypothesis, by date. Read the
relevant entry before changing performance-sensitive code or a law.

## 2026-11-14 — MambaViT A2: the backward is the sharper test of the scan

- **The forward gate passed on a state whose slots were reversed.** `upd_c`
  built the 64x16 state by reversing each channel's 16-slot row and then
  reversing the whole 1024-float list. Across rows the two reversals cancel;
  inside a row they do not, so every row came out in the reverse of
  `A`/`B`/`C`'s slot order. The forward is self-consistent (the update and
  the `y = <C, h>` read share the layout), so its outputs were right to
  `4e-07` even though the recurrence ran with slot `q` decaying by
  `A[15-q]`: in this initialisation `D * x` is `~1e-2` and the state's
  contribution to `y` is `~1e-9`, a factor `1e-7` below the gate.
- **Three gradients localised it in one run.** With the slot order wrong,
  `g_x_proj`'s `C` rows were 100 % off and the `A_log` rows 90 %, while
  `dB` (same tensor, rows 2..18) matched at `1e-06`, and `dD`, `in_proj`,
  `out_proj`, `conv1d` and the norms all matched. The three that read the
  stored state are exactly `dC = sum_c h[c,q] dyv[c]`, `dA` and `d(dt)`;
  `dB` reads only `dt`, `xs` and the carry. A per-column breakdown of one
  tensor's rows is what named the state, not a stage dump.
- **Deleting one `List.reverse` fixed it.** The state now matches a NumPy
  replica at `1.6e-06` relative over all 50 tokens, and the forward's block
  tags improved fourfold (worst `block5` `2.16e-06` to `4.15e-07`). The
  A1b forward gate stays green; the A1a/A1b dump is untouched (byte-identical
  to the 130 files those gates were run on).
- **The A2 gate: 120 gradients, worst `5.67e-06` relative, gate `1e-4`.**
  `g_layers_4_mixer_A_log` is the worst; the median is `3.8e-07`; 22 of the
  120 are above `1e-06` and every one of those is a gradient of `A_log`,
  `x_proj`, `dt_proj` or `dt_bias`, whose true values are `1e-11` to
  `1e-15` because `dt = softplus(...)` is `~1e-3` and the state `~1e-7`.
  On those the relative gate measures whether both sides perform the same
  float32 operations in the same order (absolute agreement `1e-17` to
  `1e-22`), not whether either is accurate in isolation.
- **The oracle needed the right environment.** A first float64 replica of
  the twin built in `reference/.venv` did not match the dump's weights:
  `nn.init.trunc_normal_` consumes the RNG differently in that torch build,
  so the Linear weights differed while the LayerNorms, biases, `A_log` and
  `dt_bias` matched. Every recomputation for this example uses
  `reference/.venv-rf`, the environment `mamba_vit_bins.py` was run in.
- **A NumPy replica of the backward formulas is a cheap oracle for a
  formula.** The 34x64 `x_proj` gradient splits into rows `0..1` (dt), `2..17`
  (B) and `18..33` (C), so a per-row comparison names the broken term without
  any Bend-side debug tags. Two of this session's three suspected bugs were
  in the replica (the conv taps read time-reversed, one `chunk` on the wrong
  tensor), not in the probe.

## 2026-11-10 — the 128 gate, the canary, the mask and the leak

- **The full-model gate now runs at the size the model runs.** `test_glm53_h_bwd128.py` sends
  one masked-CE backward through `model_h.bend` at 128 positions and compares all 74,144
  gradients per tensor. Worst tensor **b3/ln2 = 4.837e-07**; loss **5.5634737** against torch
  **5.563475** (**2.5e-07** relative). The N=8 gate could not see a 128-only shape, RoPE,
  gather or join; this one does. It also runs twice with the same gradient sha256.
- **The canary is the cheapest test with the widest reach.** Two runs of `train_h128 --steps 1
  --no-val` give **5.5634737** and the same weight sha256; one changed input token gives
  **5.5687194** and a different hash. A row-order or scale bug can move the loss by 0.007
  (ISSUE-093) and pass a 1e-2 tolerance; the hash cannot.
- **The four-head 128 gate is separate from the core gates.** The wrapper at 128 against the
  vendored `LinearAttention`/`SparseAttention` is **4.389e-07** worst, with a moved-dout
  rejection at **3.676e-01**. The N=8 wrapper test did not cover this path.
- **The mask is exact, and 32/32 is now a real function.** 16/16 and 32/32 match the reference
  `_indices` in every one of 4,096 cells; the 8/8 can-fail differs in **436**. The 32/32 mask
  is not wired into the model yet.
- **The 0/8 reverse result is not a data leak.** The holdout stream contains **0 of 263**
  reverse tasks; the full stream contains them; dev and confirm each have **8/8** reverse
  tasks; the frozen manifest records **0/8** on both. What remains is whether the model can
  learn it, not whether the data contains it.
- **Twenty steps show what one step cannot.** The 20-step gate (`test_glm53_train20.py`,
  33 checks) has final loss **3.7224956** against torch **3.7224958**; the worst final weight
  is `b0/qkv` at **5.673e-05** (gate 1e-3). The lr 0.004 can-fail is **4.937e-02**, so the
  optimizer path is load-bearing, not a formality.
- **Two sequences are isolated, forward and backward.** The 2 x 128 model gives sequence 1 a
  logit difference of **0** and a parameter-gradient difference of **0** when sequence 0
  changes; sequence 0 itself moves **0.53063375**, so the comparison is not blind. The first
  gradient version leaked **13.299267**: `dS = dnum V^T + dden` masked only the first term, so
  the per-row denominator term carried sequence 0 into sequence 1. Adding `dden` before the
  mask, then masking once, fixed it. This is exactly the leak a forward-only isolation test
  cannot see.
- **Batch 32 is blocked by the mask builder, not the math.** One 4096 x 4096 block mask is
  16,777,216 cells, builds in **159.60 s**, and peaks at **589,356 KiB**. A step needs several,
  so the model needs a tiled-mask constructor and a batch dimension before a 4096 equivalence
  test makes sense. The stop condition is met honestly: measured limit, not an estimate.
- **What would have passed without these tests?** A 128-only shape or RoPE/gather bug (the N=8
  gate), a row-order bug inside a tolerance (the canary), a wrong 32/32 mask (the mask golden),
  and a 0/8 result from a leak (the leak test). Each test removes one of those false
  confidences.

## 2026-11-10 — the linear core becomes dense, and the step falls to 1.1 s

- **The formula, in matmuls.** `S = q~ k~^T`, `S_masked` to `s <= t`, `den = rowsum(S_masked)`,
  `num = S_masked V`, `y = num / clamp(den, 1e-6)`. Backward: `dnum = dy/c`,
  `dden = -sum(dy*num)/c^2` when unclamped, `dS = dnum V^T` **masked to s <= t** plus `dden`
  on the allowed cells, `dq~ = dS k~`, `dk~ = dS^T q~`, `dV = S_masked^T dnum`, then the ELU
  derivative. The first version forgot the mask on `dnum V^T`: dV matched the oracle at
  3.6e-07 while dq and dk were 8.43 and 0.67 out. dV does not read dS, so only a gate on all
  four gradients sees it.
- **Measured against `lin_fast`/`lin_bwd` at 128**: y **7.451e-08**, dq **4.718e-08**, dk
  **1.192e-07**, dV **3.576e-07**; removing the causal mask moves y by **8.934e-01**.
- **The step.** `train_h128 --steps 1 --no-val` median **1.12 s** (was 24.83 s, **22.2x**),
  peak RSS **16,956 KiB**; with the validation pass and the save the same run is **1.49 s**
  (16.7x). `--no-val` was added so the step is the measured thing; the 1.6M budget at 1.12 s
  is 12,800 steps / **3.98 h**. The 1.24 s gate passes on the step and not on the validating
  run; both numbers are recorded.
- **The builder trap, again.** Consing rows and then `List.reverse`-ing the flat list reverses
  the numbers *inside* each row. The loss moved to 5.5566473 (0.0068 away) and every gate
  would still pass a loose tolerance. Descending by `p` (index = left - 1) conses the rows in
  ascending order with no reverse, and the loss is again **5.5634737** bit for bit.
- **Still not 20x on the literal run, and no batch 32.** The four-head path is still four
  per-head calls; a single block-diagonal four-head matmul is four times the arithmetic at
  these sizes. Batch 32 needs a 4096-row block-diagonal model, which is a separate change.

## 2026-11-10 — the sparse core becomes dense, and the model step is 7x

- **The dense core.** `sp_dense.bend` computes the reference's gathered causal attention as a
  dense T x T score matrix plus a mask, one row softmax and matmuls: `S = Q K^T`, `P =
  softmax(S + mask)`, `Y = P V`; backward `dP = dY V^T`, `dS = softmax_bwd(P, dP)`, `dQ = dS K`,
  `dK = dS^T Q`, `dV = P^T dY`. The mask is `s <= t && (s % 16 == 0 || t - s < 16)`, the
  reference's `_indices`. At 32 and 128 positions the y/dq/dk/dv differences against the list
  core are **8.9e-08 .. 5.96e-07**, gate **1e-06**.
- **The speed, measured with one command.** `probe_time_cores.bend`, four heads, one forward and
  one backward, median of three: old **1,976 + 17,136 = 19,112 ms**; new **122 + 172 = 294 ms**;
  **65.0x** for the sparse core. The full model step (`train_h128 --steps 1`, old binary from
  `cc2a7ca` and the new tree) is **24.83 -> 3.56 s**, **7.0x**, RSS **15,940 -> 15,500 KiB**.
  The gap is the linear core (three blocks) and the per-head gather/rope/join, not the sparse
  core; the 20x model-step target is **not** met and step 5 is not started on a false premise.
- **A mask that is wrong only in the forward.** The first `mask_row` started at s = t - 1, so
  the diagonal was missing. Gradients still matched the oracle (the backward rebuilt its own
  softmax from a row that also missed the diagonal, and the comparison was between two equally
  wrong paths); y moved by **0.30** at 4 positions and **0.48** at 128. Checking y as well as
  every gradient is what found it.
- **A scale that is wrong only in the forward.** `y_of` passed raw q to `p_of` while the
  backward scaled q by hd^-1/2. The gradients matched and y did not; adding the scale to `y_of`
  brought y to **8.941e-08**. Two independent forward-only bugs, both caught by the same gate.
- **Trap: a `Mat` is affine and a `T.Two<Mat, Mat>` cannot be matched as a local binder.** The
  working shape is a chain of helper defs, each taking the pair as a parameter and matching it
  once (`bwd_start`, `bwd_p`, `bwd_fin` in `sp_dense.bend`). `T.Mat.dup` copies the matrix; the
  helpers use each half once.

## 2026-11-10 — every parameter gradient of the hybrid, at one step

- **The full backward is gated, not just the cores.** `probe_model_bwd.bend` runs the masked
  cross-entropy on the first eight corpus tokens, `T.Layer.bwd` through `model_h8`, and dumps
  all 74,144 gradients with `T.Layer.dump`. The dump order is `glm53_h_data.shapes()`': the
  per-tensor comparison would be meaningless otherwise, and it holds because every tensor
  matches at its own offset.
- **Measured against PyTorch autograd** (`glm53_h_bwd.py`, golden `glm53_h_bwd_golden.npz`):
  loss **5.5453690** against **5.5453691** (**2.673e-08** relative); the worst of the 30
  tensors is `b2/down` at **6.761e-07**, the largest whole-tensor difference **1.788e-07**,
  and all 30 are inside **7e-07** (the gate is 1e-5). The eight-token batch is the first row of
  `corpus128-train_batch.bin` and its next-token labels; the bad label moves `39` to `40`.
- **The can-fail is a moved label, and the step-1 gradient sees it.** The bad-label gradient
  misses the correct golden by **1.286** relative (the gate rejects it) while matching the
  bad-label golden at **3.701e-07**. A step-1 corruption therefore cannot pass.
- **Trap: `match` cannot inspect a local binder inside a `case`.** The first version bound
  `fw`, `lo` and `bw` with `=` and matched them in place; the checker reports "a match cannot
  scrutinize a local binder: give it its own def". The working shape is one def per stage,
  each taking the value as a parameter (`res_fwd`, `res_loss`, `res_bwd`).

## 2026-11-10 — the four-head layer's backward, at the same weights as its forward

- **The backward is now gated through the layer, not only through the core.** The Stage B gate
  exercised `lin_bwd` and `sp_t_go` on q/k/v lists; the four-head wrapper (`attn_mh`) had only
  ever been run forward, and its backward had only ever run inside a training step, where a
  wrong `dx` or weight gradient can still lower the loss. `probe_attn_bwd.bend` runs
  `T.Layer.bwd` on `LinAttention` and `SpAttention` with the same x, qkv and out as the forward
  check, and prints `dx`, `dqkv` and `dout`.
- **Measured against PyTorch autograd** (golden `glm53_attn_bwd_golden.npz`, generated by
  `glm53_attn_bwd.py` on the vendored modules): linear `y/dx/dqkv/dout` at
  **3.172e-07 / 2.069e-07 / 1.580e-07 / 1.983e-07** relative, sparse at
  **1.359e-07 / 2.593e-07 / 3.231e-07 / 2.660e-07**. The gate is 1e-5; the measured values are
  30x inside it.
- **The can-fail is a moved dout, and it is rejected by the same comparison.** One element of
  dout moves by +0.5; the resulting `dx`, `dqkv` and `dout` gradients miss the correct golden by
  **3.212e-01**, **1.763e-01** and **4.601e-01** relative, while matching the bad-dout golden at
  **1.992e-07**. A gate that accepted the bad gradients would be unable to see a wrong `dout`
  path; this one sees it.
- **Trap: assigning a torch Parameter after creation detaches the tensor you held.** The first
  golden attempt read `qkv.grad` from the local tensor and found `None`; the parameter that the
  module actually used is `m.qkv.weight`, and its `.grad` is the one to save.

## 2026-11-09 — the dense Stage A baseline: a masked-CE gradient bug, and the length the baseline does not cover

- **The masked loss had the right loss and the wrong gradient.** The first `train_a` run matched
  the PyTorch twin at step 1 (5.595126) and then went the wrong way (step 2 5.596049 against the
  twin's 5.562067). The cause was in `loss_masked.bend`: `mask_one` called `T.ce_pick`, which
  returns `AS{z, loss}` with the row's softmax written over `z`, but skipped `T.ce_row2`, which
  writes `(p - onehot)/n`. The backward therefore received the softmax itself. A 2x3 probe with
  `T.CrossEntropy` and the masked loss on the same logits printed the two `dy` rows; the
  `CrossEntropy` row was `-0.3497, 0.1661, 0.1836`, the masked row was the unnormalised softmax
  `0.3006, 0.3322, 0.3672`. Adding `T.ce_row2` made the tiny rows exact and the 74,144-value
  gradient agree with the Stage A golden at **2.24e-08**. The whole-tensor 20-step gate then
  passed at **5.599e-07** on the loss and **3.455e-07 / 2.157e-07** on the final weights and
  gradients.
- **The 1e-3 weights/gradients gate is measured, not guessed.** Twenty AdamW steps amplify the
  last-bit differences of BendTorch's and PyTorch's matrix products; the loss stays inside
  1e-4 by a factor of 193, while the parameter trees need 1e-3. The gate is not widened for the
  loss.
- **The evaluation is a length extrapolation, and it scores 0.** The 400-step run reuses one
  fixed 64-byte batch (the requested dense baseline), and `gen_a` evaluates at 192 positions
  because the reference prompts are 76-95 tokens plus 48 new. Positions 64-191 and this corpus
  distribution were never trained. Dev and confirm are **0/64 solved, 0/192 tests**, every family
  0/8. The earlier Stage A loss 5.5654626 and the 400-step first loss 5.595126 differ because the
  batches differ, not because the model moved.

## 2026-11-04 (later) — the pin is on 2.0.0.0, and nothing moved

- **Adopted `bendtorch@2.0.0.0`** (released 2026-11-03): 22 files, 21 imports,
  13 `Train.step` call sites that lose their configuration argument, 59
  `T.Train{…}` patterns that gain `c` after `st`. `tensor-array` stays at
  `0.1.18.0`.
- **The trap is the wrapper, not the step.** `bench/plumbing_cifar` called
  `M.do_step(0n, cfg(), tr, x0)`, so the configuration was one call up and
  invisible to `grep Train.step`; `--check-only` reported it as
  `- expected : T.Train<…>` / `- observed : T.OptCfg`, which is how all 13 were
  found.
- **No number moved.** `make check` **113/113** on the migrated tree (all frozen
  references), and the sweep on the hub package reads 0.5790425 / 0.87949044 /
  0.99899477, the same three rows `devel@211ae84` gave. Posted on #24, which is
  closed.
- **#28 is answered.** At the block's shape (1024 rows, 64 wide, 64 images of 16
  tokens, one head) masked full attention is **9.55 ms** a pass against causal's
  **10.65 ms**: the mask is not the cost. The core is 64 tiny 16x16 products
  rather than one large one, so the lever is fewer, larger calls — a layer design
  question, not a bug. Numbers are comparable within a run only: the same build
  read a block at 13.8-15.5 ms today against 11.2 yesterday, under load.
- **`Conv2d` is in the pin**, so an unconditional UNet has no upstream
  dependency left (#15 closed for that reason). It is the next task.

## 2026-11-04 (late) — #29: the invariant is tested, the proof is not done

- **The lemma's statement is now evidence, not a guess.** The mixed-radix decode
  needs Bend's unary division (`Nat.divmod.go`, repeated subtraction) to meet its
  spec, and the induction carries: with `b` the original divisor, at every step
  `a = n + d·b + r` **and** `b = m + r + 1`, hence at `n = 0` `a = d·b + r` with
  `r < b`. Instrumented over 41 `(a, b)` pairs and **860 steps: 0 failures**.
- **The proof itself did not land.** Two attempts got the case split and the
  invariant through and stopped on one arithmetic ordering the kernel rejects
  (`1 + (np + X)` against `np + (1 + X)`), which needs the `NL.add_succ` /
  `add_comm` chain spelled out step by step. `PROOF.bend` is unchanged and
  `--verdict` reads ALL PROOFS CHECK; no half-proved law was committed.
- **What #29 has from us now:** the tested ground widened to `k = 1`, `k = s = 2`,
  `k = s = 3` and `k = s = 4`, all `0.000e+00`, plus the invariant above as the
  first lemma to prove. The two questions on the issue (the form of a general law
  over `k`, and whether the decode lemma is a `law` or a `def` beside
  `divmod_one`) still gate the write-up.

## 2026-11-04 (night) — the UNet's 1.86e-4 was three twin bugs, and k = s is exact at 2, 3 and 4

- **ISSUE-051 closed: 5.96e-08.** The UNet forward (`Conv2d` s2 -> `GroupNorm` ->
  `SiLU` -> `Up2` -> `Conv2d` s1 -> `GroupNorm` -> `SiLU` -> `+ x`) now matches
  its NumPy twin on the first eight cells to float32 rounding, and
  `reference/test_unet.py` gates it at 1e-6. Three causes, all in the twin:
  - **`GroupNorm(ng=1, cg=2)` is torch's**: mean and variance over the group's
    channels **and all its pixels, per sample**, i.e. axes 0, 1 and 2 of
    `(h, w, c)`. Read out of the program: `m = 13.903`, `var = 140.246`. A
    per-pixel LayerNorm (`axis=-1`) and a per-channel one (`axis=(0,1)`) both
    reproduce nothing, and the second *looks* global on a 3-D array — which is
    why it survived a round.
  - **The weight matrix is row-major `(co, c*k*k)`**, settled by one matmul:
    `Mat.from_list(2, 3, [1..6]) @ [1,0,0] = [1, 4]`, not `[1, 2]`.
  - **A zero `GroupNorm` scale makes a channel uninformative.** `lnp` built its
    scale from `gen`, giving `[0.0, -0.01]`; channel 0's output was `0.5`
    whatever the conv did, so the first entry's "channel 0 matches exactly"
    proved nothing. Both scales are 0.5 now, and the earlier claim is corrected.
- **ISSUE-052, small:** `reference/im2col_check.py` builds the probe only when
  the binary is missing, so running it by hand after an edit reads a stale one
  and dies on the extra lines it now expects. `make check` is unaffected (it
  passes the built path); the fix is to rebuild when the source is newer.
- **BendTorch#29's tested ground widened:** the `k = s` round trip is exact at
  **k = 1, k = s = 2, k = s = 4 and k = s = 3** (6x6 image, the mixed-radix
  case), all `0.000e+00` against the input. Branch `test/im2col-ks`, and the
  issue carries the two questions I need answered before writing the law itself:
  the form of a general law (over `k`, with `s = k` in the statement) and whether
  the decode lemma belongs in `LAWS.bend` or beside `divmod_one`.

## 2026-11-04 — an outside corpus, and the gate that says it still agrees

- **What QwenBend is, in one line:** a 0.8B model that writes a BendLite program
  and then executes it inside its own weights (a 16-register CPU built from
  one-hot rows, saturated SwiGLU gates and RMSNorm ballast, about 53M nonzero
  weights). Its engineering is not our layer -- 9 GB, 20 tokens/s -- but its
  *front end* is: Bend2's static rules reimplemented four times, each checked
  against the last and finally against the compiler.
- **What we took:** the corpus, not the model. 200 model-written programs, each
  checked with real Bend2 upstream, vendored under
  `reference/corpus/qwenbend/` (Apache-2.0, pinned by sha256; re-projecting the
  upstream file reproduces our bytes exactly).
- **Measured, and it agrees completely:** on `bend 2.0.38`, 116/116 accepted,
  84/84 rejected, 116/116 values equal to Bend2's, 84/84 first diagnostic lines
  equal. 36 s.
- **The negative control is part of the gate.** A comparison that cannot fail
  proves nothing, so the test corrupts one verdict, one output and one
  diagnostic in turn and requires each to be reported. All three fire.
- **What we did not take:** the in-weights executor, the LoRA, the checkpoint.
  Also not taken: their benchmark claim, which is honest that this is *less*
  accurate than asking the model directly (50% vs 70%) -- the win there is
  exactness and a replayable trace, not answers.

## 2026-11-03 (night) — the forward's floor was 64x too small, and the attention is 3x its arithmetic

- **ISSUE-049: `vit_step`'s bound counted tokens, not rows.** Every other bound
  (`cifar_step`, `flow64_step`) uses `rows` — the rows a forward actually
  multiplies — but the ViT's used `tokens = 16`, one image's token count, where
  the batch is `rows = 1024` (64 images x 16). The forward's dense bound was
  3.22 MFLOP instead of **206.3 MFLOP**, so the page read "0.5% of its floor"
  for a forward that is at **32.6%**: floor **20.55 ms** against 63 ms, and
  `loss_backward_opt` **43.1%** (floor 41.11 ms against 95.3). "How much is on
  the table" moved from 151.4 ms of kernels to **96.7**.
- **A bound is a declaration, so the sidecar now wins.** `bounds_for` reads
  `results/bounds-<task>.json` first and the record's own copy only as evidence:
  a corrected formula has to reach every page without re-running a 10-minute
  task, and the page already names the sidecar it used.
- **ISSUE-050: the attention block is 3.2x its arithmetic, and it is not the
  matmul.** `make call-cost` (new, `bench/call_cost/main.bend`, 20 passes each,
  median of 3 runs) times the model's own shapes:
  | phase | per pass | its floor | ratio |
  |---|---:|---:|---:|
  | one `Mat.matmul(1024x64 · 64x64)` | 0.9 ms | 0.84 ms | 1.07x |
  | the same as `Layer.fwd(LinearNBF)` | 0.7 ms | 0.84 ms | 0.83x |
  | one `LayerNorm(1024x64)` | 0.18 ms | - | - |
  | one `AttBlk` | **11.2 ms** | 3.5 ms | **3.2x** |
  | one `Mlp` | **3.2 ms** | 3.3 ms | 0.97x |
  The MLP is at its floor and the matmul is at 10.5 GFLOP/s, so the forward's
  42 ms of headroom is **the attention block**: 3 x ~8 ms beyond its projections,
  in the per-query score/softmax path (`qrow`/`prow` build and softmax i+1
  scores per query, per image). That is a number to take upstream, and it is the
  first time the worklist's "a faster kernel" has a location.
- **What this retires.** The "per-call overhead" hypothesis is dead: the
  `LinearNBF` wrapper costs nothing and the matmul runs at peak. The 40 ms was
  never a toll.
- **Verified:** `make call-cost` (3 runs, 11.2 / 3.2 ms stable to 0.2),
  `make report TASK=diffusion-vit` (32.6% / 43.1%, ladder 118.7 ms),
  `make bounds TASK=vit-step` and `TASK=diffusion-vit`.

## 2026-11-03 (later still) — the floors were the fixture, not the model

- **The page said the ViT forward was 0.5% of its floor, and the floor was
  wrong.** Two independent defects, both in the denominator:
  - **The peaks were one cold pass of 16 MB.** `IO.now()` counts whole
    milliseconds and one pass was 2-5 ms, so the medians were 5.0 / 2.0 / 3.0 ms
    and the first pass carried the page faults of a freshly allocated array.
    Repeating each phase 200 times inside one timed region gives 333 / 115 / 279
    ms samples and **3.355 -> 12.027 GB/s read, 8.389 -> 29.178 write,
    11.185 -> 24.053 copy**. The reducing read is now published separately
    (`reduce_gbs` **10.076**) instead of being called a bandwidth: it pays an add
    chain, and the copy's per-byte rate is the honest ceiling for a read-only
    stage.
  - **Nothing recorded the thread count**, so a stage could be scored against a
    ceiling measured at another one. `peaks.threads`, `flops_threads` and
    `variant.threads` are recorded now, `--threads` reaches the runtime
    (`+RTS --threads N -RTS`), and `bounds.floor_us` refuses a mismatch with the
    reason the page prints.
- **What did not change: the forward is still ~0.5% of a 10 GFLOP/s ceiling.**
  The flops peak comes from `bench/matmul` at 128x128 (its own record says so),
  and the forward's bound counts matmul MACs only (3.22 MFLOP for 64 tokens of
  100,736 parameters). The gap is not the memory fixture; it is per-call cost and
  elementwise work the bound does not count. That is why the worklist now says
  `matmul flops only` beside the percentage instead of implying a kernel number.
- **The same step measured 131 / 173 / 134 ms on three kernels** (7.2.9 on
  10-30, 7.2.13 on 11-01, 7.2.14 today), with the 1.3.0.0 bump in between and no
  effect from it. `make plumbing` now writes one record per machine and the page
  prints one row per machine: the step time is the machine's, not the model's.
- **A lever needs a measurement.** `worklist.py` used to attach "a faster kernel
  (upstream)" to every leaf without a floor, which is how a 0.5% came to look
  like a kernel verdict. Without a floor it now prints `unavailable` and the
  reason (e.g. `peaks measured with bend 9.9.9, this record with 2.0.38`).
- **Verified:** `make peaks` (samples 115/333/279 ms, `sample_enough: true`,
  `read <= write`, `reduce <= read`), `make plumbing` (one row, 134 ms),
  `make report TASK=diffusion-vit`, `--threads 16` through
  `reference/experiment.py` (`variant.threads: 16`), `test_report`,
  `test_stages`, `test_artifacts`, `test_pipeline`.

## 2026-11-03 (later) — the pin moves to BendTorch 1.3.0.0, and it is 45 import lines

- **The bump is imports only: 24 files, 45 lines** (`bendtorch@1.1.1.0` ->
  `@1.3.0.0` in 19, `bendtorch-gpu` in 3, `bend-ml-tensor-array@0.1.14.0` /
  `@0.1.16.0` -> `@0.1.18.0` in 23). Every one of the 24 programs type-checks
  against the new pins; `bend-ml-tensor-gpu` and `bend-ml-tensor-fork` were
  already at `0.1.5.0`, which is 1.3.0's pair, so they do not move.
- **The "31 call sites" the handoff carried was wrong.** `type Train`,
  `Train.new` and `Train.step` are **byte-identical** between the pinned
  `1.1.1.0` (lines 901/919/946) and `devel` at `1a37d12` (902/920/947): a diff
  of the whole block is 0 lines. The repository has 13 `Train.step(` call
  sites, not 31. So BendTorch#24 does not block the bump; it blocks only the
  *later* signature change the issue proposes (option 1, dropping `step`'s
  `+cfg`). The bump inherits the bug unchanged, which the repro now shows on
  `devel` too (`built 0.1 stepped 0.001` and `built 0.001 stepped 0.001` both
  6.5033846).
- **Measured inert, not assumed.** With the new pins: `reference/test_flow64.py`
  passes with the same deltas to the digit (4.77e-07 on the 32-step endpoint,
  0.477 / 0.324 for the prefixes); the `flow64-first` cell reads -1.877e-08 /
  -2.404e-07 / -1.049e-06, the same three numbers as before the bump; and
  `vit-first` — the training step, the path `Train.step` runs — reads
  `loss_at_0` 1.00919 against 1.00919, **-6.271e-09**, the same delta the twin
  recorded on 1.1.1.0.
- **v1.3.0 is what the UNet needed.** `FullAttention` and `GroupNorm` are in it
  (`#17` closed, `#15`'s GroupNorm half done), so after `#22`'s `Conv2d` there is
  no upstream dependency left for an unconditional UNet: RoPE2d (`#18`) and
  adaLN (`#19`) are for a conditional one. The pin was the last thing on our
  side standing between the repository and that model.
- **ISSUE-045, found by the bump.** `bench/cifar_learning`,
  `bench/cifar_learning_gpu` and `bench/fill_cross` do **not** type-check, and
  did not before the bump either (stashed and re-checked on `main`): `bench/`
  is in no gate — `check_all.py` runs the packages' `tests/` and
  `reference/test_*.py`, never a bench program. Rot went unnoticed because
  nothing compiles those files.
- **A clock, still.** `make experiment` rewrote `results/latest/vit-first.json`
  and `flow64-first.json` with a new `created_at`/`fetch_seconds`/branch while
  every number stayed equal: the class of write ISSUE-033 closed for the five
  tests is still open for the runner's latest record. Reverted here so the bump
  is imports and documentation only.

## 2026-11-03 — the 64x64 flow's twin: the shapes that made it match on the first build

- **ISSUE-043 is closed.** `reference/probe_flow64.bend` prints the frozen
  model's dump and four states; `reference/twin_flow64.py` mirrors the model and
  the Euler sampler in float32; `reference/test_flow64.py` gates them elementwise
  at 1e-5. Measured: features **1.19e-07**, forward **2.68e-07**, one Euler step
  **3.58e-07**, 8/16/32 endpoints **3.58e-07 / 4.77e-07 / 4.77e-07**, parameters
  413,440 on both sides. The whole gate is 9 s on a built probe (56 s with the
  build), and it passed on its first build — which is the point of writing the
  twin from the type-level shapes rather than from the paper.
- **The four facts that had to be read off the code, not assumed.** One: the
  model is 128 rows, not 2 x 64 — `B() = 2` with `TK() = 64` makes `RW() = 128`,
  and the tokens are rows 0..127 of a 128-row sequence. Two: the feature order
  per token is the 64 pixels, then **position** (sin/cos of `k/TK` at 0.5, 1, 2
  and 4 turns), then **time** at the same frequencies — `feats` conses time in
  front of position and `lr_of` reverses the whole list, so both blocks come out
  ascending, position first. Three: the attention is **causal** and **batched in
  two windows of 64 rows** (`Attention`'s `b = 2`, `t = 64`, one head, head dim
  128), with `sc = 0.125` fixed rather than `1/sqrt(head dim)`, which is 0.0884
  at this width. Four: the sampler's `dt` is **0.03125 in `upd`, not
  `1/EULER()`**, so the 8- and 16-step runs are prefixes of the 32-step one, not
  coarser samplers.
- **The last of those is a latent coupling, not a live bug.** Every preset in
  `scripts/flow-config.py` sets `EULER = 32`, so the hardcoded `1/32` is the
  preset's step today and the published numbers are consistent. A preset with
  `EULER = 16` would divide the level by 32 while taking 16 steps: half the
  interval, silently. `1.0 / F32.from_nat(EULER())` is bit-identical at 32
  (0.03125 is exact in binary), so it can be cleaned up in a change that moves
  no number; it was left alone here so this change stays a measurement.
- **ISSUE-044, measured and mirrored.** `tok_go` passes `img` unchanged, so its
  `case 8n _` branch is unreachable and rows 64..127 read `k/TK` for
  `k = 64..127` — positions 1.0..1.98 rather than restarting at 0 — while both
  images take `level(s, 0)`. The twin reproduces it and the forward agrees to
  2.68e-07, which is the evidence that this is what the program computes. It is
  the ISSUE-040 pattern: a permutation that costs nothing statistically, mirrored
  in the twin, not fixed under a published run.
- **The cell.** `bench/flow64_first` (3.8 s, 52 s with the build) prints the
  count and three mean squares; the task `flow64-first` compares them with the
  twin's own numbers, frozen in `results/reference/flow64-first.json`. Deltas:
  `out_sq` 1.9e-08, `step_sq` 2.4e-07, `euler32_sq` 1.0e-06, all relative 1e-4
  (the value the `vit-first` cell uses for the same reason: a mean square is
  summed in a different order on the two sides). The matrix is 18 cells.
- **Bend traps paid for here.** A `List<&2, F32>` read twice needs `+` on the
  *callee's* parameter (`+xs`), or the second reader sees "consumed more than
  once"; a two-value match must name the binders in parameter order (`match xs
  left`, not `match left xs`); a recursive `IO` call is the do-block's last
  expression, never `return f(...)` (that asks for `Unit` and gets an `IO.OP`);
  and a dump that big wants eight lines, not one 413k-value `String`.

## 2026-11-02 (later still) — the flow example writes, resumes and refuses a checkpoint

- **ISSUE-034 (B9) is closed end to end.** The identity layer and `Train.dump` /
  `Train.restore` existed, but no example wrote a checkpoint, so nothing had
  exercised the path on a real model. `examples/diffusion/flow_matching` now
  takes `--save PATH`, `--resume PATH`, `--start N`, `--steps N` and
  `--no-sample`: `Train.save` writes the parameters, both Adam moments and
  `1 - b1^t`, `1 - b2^t`; `Train.restore` reads them back. Without flags the
  program is unchanged.
- **The resume is the contract, measured.** `reference/test_flow_checkpoint.py`
  (7.8 s, build included) runs 200 steps once, then 100 steps + a resume at step
  100 for 100 more. The two segments print exactly the single run's 200 losses,
  bit for bit; at step 100 the stopped run ended 0.9704682 and the resumed run's
  first number is 0.9746805, the same value the single run printed. The file is
  **207,392 bytes** = 3 × 17,282 parameters + 2, float32.
- **The identity refuses before the first step.** `reference/flow_checkpoint.py`
  writes the sidecar (model, config, packages, weights sha256, step) and
  `--check` calls `checkpoints.refuse`: an lr moved 0.003 -> 0.004 prints
  `config.lr: 0.003 -> 0.004`, a width moved 128 -> 64 prints
  `model.declared`. The test asserts both and never launches the program on a
  mismatch.
- **The default run is bit-identical.** The 6,000-step curve and the sample
  mean/std from the new binary equal `results/flow-matching/run.json` exactly;
  the only differences are the log's F32 `data_mean`/`data_std` against the
  record's float64 ones, which were never the record's source.
- **Traps paid for, for the next example.** A `String` is linear: `String.eq`
  consumes it, so emptiness is a `SNil`/`SCon` match that rebuilds the string
  for the non-empty branch. A `match` cannot be the second statement on a
  binder (match in parameter order, and match a list head before its tail); a
  self-call's shrinking argument must be a direct tail, not `tail_of(rest)`; a
  `Nat` reused twice needs `+` on the parameter (`+start`); `do IO<Train<..>>`
  takes angle brackets while the return type takes `IO(Train<..>)`.

## 2026-11-02 (later) — `make check` no longer leaves the tree dirty

- **ISSUE-033 is fixed.** The five tests that write `results/<task>/` compared
  nothing before writing, so every gate re-timed five committed records: the
  numbers were identical and `created_at` and the wall `seconds` were not. Two
  hand `git checkout --` reverts in the previous session were the workaround,
  and the risk was committing a timestamp as a result.
- **One writer, and the comparison is on content.** `reference/artifacts.py`
  provides `save_text` (the loss tables and the SVG figures, byte for byte) and
  `save_json` (the record, after dropping `created_at`, `git`, `machine`,
  `process`, `seconds` and `*_seconds`, `speed_ratio` and `repeat`). A file is
  written only when a number moved, and then the whole record is written,
  clock included. All 15 write sites in the five tests go through it and print
  `wrote` or `unchanged`; on this tree all five print `unchanged`.
- **Measured.** `BEND_MEM=9G scripts/bend-guard.sh make check` → **97/97**
  (`test_artifacts.py` is the 97th), `git status --short results` lists no
  tracked file, and the five tests read `test_transformer` 6 s,
  `test_diffusion` 58 s, `test_diffusion_digits` 185 s, `test_cifar` 127 s,
  `test_cifar_train` 196 s. Before the fix the same gate left five modified
  records; the two earlier full runs ended with a hand revert of the same five.
- **The guard has a gate of its own.** `reference/test_artifacts.py` copies each
  of the five committed records to a temporary directory and checks that an
  identical record writes nothing, a moved `bend.first_loss` writes, and a new
  `created_at` and `seconds` alone does not; it does the same for a loss table.
  Without it, a wrong key in the volatile list would either dirty the tree
  again (too small a list) or swallow a real change (too large a list).

## 2026-11-02 — `flowers-flow` is a task, and the port is neutral to three decimals

- **The newest generative result is inside the experiment layer.**
  `flowers-flow` (6,000 steps, 32 Euler, the `corpus` preset: 413,440
  parameters, 128 rows a step) reads `params` **413440 exact**,
  `legibility_heldout` **0.490093** against the reference's **0.489027**
  (0.87 × the ceiling), `ceiling` **0.5621** and `final_loss` **0.289049**.
  Those are the 2026-10-31 hand measurements (0.490 / 0.562 / 0.289) to three
  decimals, which is the proof that making the export path portable moved
  nothing: the same bytes, read through `MLBEND_DATA` instead of one machine's
  absolute path.
- **The cost, measured by the record rather than remembered.** `build 28 s +
  compute 1,176 s` (19.6 min), so a cell is 1,204 s and `flowers-flow` is a
  `NO_CELL` line. **NOTES' 2026-10-31 entry says 47 minutes for the same
  preset**, which is a load/machine difference, not a delta: from now on the
  record's `compute_seconds` is the number to quote, and the step's split says
  where it goes — 137.7 ms a step: input 1, forward 32, loss + backward +
  optimizer 104.7.
- **What the gate is, and what it is not.** There is no NumPy twin of the
  3-block flow, so the reference is a *measured expectation*: the ceiling from
  the 102 held-out images (0.5621) and the 87% of it the corpus run reached.
  `params` is exact, which pins the preset — the model's shape is one number, so
  a preset change fails the task instead of silently measuring another model.
  The frozen probe for one forward and one Euler step is still owed, and the
  task's description says so.
- **The matrix now refuses silence in code**, not prose: `matrix.silent()`
  compares `TASKS` against `CELLS` + `NO_CELL` and `make matrix` exits naming
  any task that is in neither (ISSUE-041's rule). `--summary-only` re-renders
  the page from the artifact and keeps the measurement's `created_at`, so
  fixing a line of `NO_CELL` prose does not dirty the tree or re-measure a cell
  (the same shape as ISSUE-033, caught the first time it was used).

## 2026-11-01 — the CIFAR fills: the target, not the input

- **Every finding from this session is now a cell** (the plan's B5 rule). The
  one that matters is `vit-first`: a one-second program (`bench/vit_first`)
  against the twin's `loss_pieces(0)`, gating `loss_at_0`, `tgt_sq` and
  **`out_sq`**. The loss alone would have hidden ISSUE-040 for another week
  because it is dominated by the target's mean square: with the old pairing
  `loss_at_0` moves 1.149e-04 and `out_sq` moves 2.5e-3 relative, and gates of
  1e-6 and 1e-4 are what make the wiring testable in a second instead of a
  3000-step run. `reference/test_stages.py` does the same for ISSUE-039 in
  0.3 s, and `make matrix` now names all sixteen tasks — 15 cells and two
  `no_cell` lines with measured costs — so the matrix cannot shrink silently
  (ISSUE-041).
- **`diffusion-vit` is green again, and the gap was two different things**
  (ISSUE-032, ISSUE-040). The task's gate compared `twin.first_loss()` — one
  timestep for the whole batch, the pre-ISSUE-016 wiring — against a program
  that runs one level per image: 1.0069675 against 1.0091865, 2.1e-3. With the
  gate on `loss_at(0)` the delta was still 1.15e-4, and a 1-second probe
  (`bench/vit_first`: the example's own `init_params` and `do_step(0)`) named
  the second cause: `ab_img`/`te_img` reverse a list that is already ascending,
  so image i is trained at image 63-i's level. Mirroring that in the twin gives
  **6.3e-09**, the first rows match value for value, and `TOL_FIRST` went from
  1e-3 to **1e-5** (tightened, from the measurement). The example is unchanged:
  the reversal is a harmless permutation of which image draws which level, and
  removing it would move the published 0.7875/0.8110 for no gain.
- **`cifar-train` is the first CIFAR task whose loss is a training
  measurement.** `examples/cifar_train` is the same denoiser over the same 256
  images with a level from {16, 32, 48} each step and lr 1e-3, 600 steps:
  `first_loss` **1.0022775**, `final_loss` **0.9960275**, `loss_drop`
  **1.0062749** against the twin's 1.0069602 (delta 6.85e-04, gated at 2e-3
  relative, which is the measured delta and not a widened one). The fall is
  0.6% in 600 steps — a falling curve, not a trained model: ISSUE-036's table
  said a repeating level is what makes a CIFAR loss move, and 0.6% is what the
  scheduled run gives at this budget (the 0.529 in the same table is one fixed
  noise draw, i.e. memorising a single pair, which is not a denoiser).
- **The step split at these sizes** (`bench/plumbing_cifar`, three runs,
  renamed to the keys the stage reader reads): input **41 ms**, forward
  **37**, target **4**, loss + backward + optimizer **45.7**, one step
  **127.7**, sampler 322-327. The floor `cifar_step` puts 807,168 parameters against 256
  rows: 413 GFLOP a forward, 827 with the backward, and the achieved numbers
  are 111% and 180% of those floors (`make experiment TASK=cifar-train`).
- **The first `cifar-train` split was measured on an empty dataset**
  (ISSUE-039). `reference/stages.py` ran the stage program without
  `MLBEND_DATA`, so the probe's `Datasets.csv_of` fell back to the hub, failed
  and returned `Nil{}`; the record then said input `<1 ms` and a step of
  80.7 ms where the probe reads 41 and 126. The cache is now in the stage
  environment and a run that prints `the dataset failed` is refused rather than
  timed. Any task whose stage program reads the cache was exposed to this.
- **The stage reader now speaks the CIFAR probe's keys.** `bench/plumbing_cifar`
  prints `step_in_ms`, `step_tgt_ms` and `forward_ms` (the names
  `reference/stages.py` reads), and the forward is timed on a second
  `params()` (3.1 s, outside every timer) because a parameter record is affine.
  The numbers are the ones item 1 measured under `input`/`target`.

- **`Train.step`'s config overrides `Train.new`'s, and that is the whole of
  ISSUE-037** (upstream: [nuxyel/BendTorch#24](https://github.com/nuxyel/BendTorch/issues/24)).
  `Train` is `Train{p, g, st, p1, p2, loss}` — no config — and `step` derives
  the optimizer from `+cfg` at the call site (`Opt.at(cfg, q1, q2)`,
  `OptCfg.c1/c2`), so the lr `Train.new` got reaches only `OptState.new` and
  `q_start`. `bench/train_cfg`: three `Train`s built at lr 0.001, 0.01 and 0.1
  and all stepped at 0.001 read **6.5033846** three times; stepped at their own
  rates they read 6.5033846 / 1.2917502 / 0.4104244. The issue proposes
  carrying the config in the `Train` and dropping the argument, or refusing a
  step whose lr/b1/b2/wd differ; we would take the first, because the bug is
  two sources for one value, and removing the parameter removes the class.
  Locally `do_step` now takes the config, and the numbers are bit-identical.

- **The fill crosses the version clash.** `bend-ml-tensor-gpu@0.1.5.0` imports
  `bend-ml-tensor-array@0.1.18.0` and this project pins 0.1.14.0; both resolve
  (`bendenv lock`: two `bend-ml-tensor-array` entries, 0.1.14.0 and 0.1.18.0)
  and a Mat of one is not a Mat of the other. What crosses is the return of
  `fill_gauss`: a Base `Array<F32>`, which is no package's type.
  `bench/fill_cross` builds `TA.Mat<2,4>{TG.fill_gauss(1, 8, 3)}` from the
  0.1.14 every example uses, prints the eight values beside `G.gauss_at`,
  multiplies it, and reads **max_diff 2.0861626e-7**. So the blocker the plan
  feared is not a blocker, and the stack bump is not a workaround we need: it
  stays its own change, for the packages that want one version.
- **What the fill is worth, measured** (`bench/plumbing_cifar`, three runs;
  the numbers are one run's, the run-to-run spread is ±15 ms on the step):
  the target's noise was `G.noise_of` (786,432 `gauss_at` plus a list) at
  **29 ms** and `Mat.from_list` at 3; as one fill it is **4-5 ms**. The step
  falls from **143 ms** (426/430/441 for three) to **128** (382/385/393). The
  input is unchanged at **40-41 ms** and the input cells do not move:
  0.5865267, 1.0214669, 0.9998779 at cells 0, 73728, 788479 before and after.
- **The input keeps `gauss_at`, and that is a measured negative.** Noising a
  pixel reads the noise by index, so `input_of` needs a list, not an array.
  Built from the fill (`arr_list_go` over the `Array`'s leaves, 17-28 ms for
  1,048,576 cells: `cap_depth` rounds 786,432 up to 2^20) the input reads
  **70 ms** against **40**; with the list built outside the timer the walk
  alone is 53-58 against 40, i.e. matching two lists per pixel costs more than
  the `gauss_at` it replaces. `Array.to_list` is not the way out either
  (32-34 ms, and its `List<F32>` is a Type that cannot ride in a record with
  `+` reuse).
- **On the CUDA lane the fill is slower, not faster** (`CUDA_HOME` and
  `LD_LIBRARY_PATH` at `~/.local/cuda-nvrtc`, `ldd` resolving
  `libnvrtc.so.13`, `nvidia-smi --query-compute-apps` showing the process at
  104 MiB, so it executes there): the first fill is **33-41 ms**, the warm one
  17, and the step **159-165 ms** against 128 on the CPU threads. One bang
  over 786,432 values is kernel work too small to pay the launch, and the
  values still have to come back to the host for `Mat.from_list` and the row
  walk. This is ISSUE-018's shape again: the device lane is not where this
  step's seconds are.
- **The gate held without a twin change**: `first_loss` 1.0014538 against the
  twin's 1.0014538764 (7.65e-08) and `final_loss` 1.0163177, so the fill
  mirrored nothing and no tolerance moved. `reference/test_cifar.py` prints
  `ok the first loss agrees: 1.0014538 vs 1.0014538764`.
- **The lock was already stale.** `bendenv lock --check` on the committed tree
  said "the lock is not current" before this change: four local packages'
  content hashes and `bend-ml-tensor-fork` (0.1.4.0, from `*`) had drifted. The
  relock here carries that, and tensor-fork moves to 0.1.5.0; no import in the
  tree uses it.

## 2026-10-29 (later) — the ViT reaches the gate, and the card is not the bottleneck

- **M1 is met.** The ViT denoiser, with **one timestep per image** (the
  reference's training distribution) and the Weyl schedule kept, reaches
  **0.783 DDIM / 0.807 ancestral** nearest-digit legibility in 3000 steps at
  batch 64, nearest-digit MSE 0.0618 / 0.0569, cloud mean/std
  **+0.3007 / 0.3450** against the data's 0.3076 / 0.3767. The torch arm of the
  comparison, same architecture and budget, is **0.790 / 0.779**; the lucidrains
  UNet is 0.932 / 0.940. The gap that remains is the convolution, not the
  training.
- **The last variable was the loop, and the isolation table said so.** One
  timestep per batch: 0.359 / 0.344 (deterministic), 0.392 / 0.441 (random),
  0.409 (Weyl). One timestep per image: 0.770 / 0.778. The first attempt at that
  table was **miswired** — the "random" arm drew a timestep *per image* — which
  is why ISSUE-016's first version is in the ledger with a correction above the
  table. Read the arm's code before its number.
- **The gate moved into `make check`**: `reference/test_diffusion_vit.py`, six
  measured checks (first loss tol 1e-3 from the 1.27e-4 delta between the twin's
  `loss_at(0)` and the run; forward 1.19e-07; step 4.77e-07; DDIM 6.38e-06;
  eta = 0 exactly 0; legibility ≥ 0.75; cloud within 1e-6 of [0,1]). **92/92.**
- **`Nat` fail-stops past 2^48−1; it does not wrap** (ISSUE-017). The per-image
  Weyl product `(i + s·64)·a` crossed it at `s ≈ 1653` and killed a 3000-step run
  with `bend: a Nat past the largest immediate 2^48-1` and no location. `U32` is
  the right type for a mixer, and the wrap is bit-free: `(x − k·2^32) >> 26`
  differs from `x >> 26` by a multiple of 64.
- **The GPU lane executes, and buys nothing here** (ISSUE-018). `bendtorch@1.1.1.0`
  + `bendtorch-gpu@1.1.1.0`, eight `LinearNBF` and one `F.Attention`: the binary
  links `libnvrtc`, `nvidia-smi` shows the process with **104 MiB on the card**
  during the run, the frozen values are **bit-identical** to the CPU lane — and
  the wall time is **unchanged** (5m44 both ways). The reason is where the time
  goes: seven `init_params()` calls, 1024 rows built per forward, and the list
  conversions are host work the card cannot touch. **A training step's seconds
  need splitting before any CIFAR decision**: plumbing against matmul.
- **Flow matching is much smaller than DDPM.** `reference/flow_probe.py`
  (rectified flow on two moons, 2×128×128×2, batch 256, 6000 steps, Euler 32):
  loss **2.1253 → 0.8662**, samples mean [-0.111, 0.150] / std [0.546, 0.745]
  against the data's [-0.002, -0.000] / [0.583, 0.741], 465/512 inside the data's
  box. The method is four lines — `x_t = noise·(1−t) + data·t`, `v = data −
  noise`, MSE, Euler — with no schedule, posterior, sigma, eta, clamp or rungs.
- **`#1894` closed as a known limit**, not a bug: the JS run path is bounded by
  the host engine's call stack, the native build is the path for data-sized
  recursion, and replacing host recursion in the JS emitter is not planned. The
  house rule stands: data-sized recursion runs from a native binary, under
  `setsid`, with `stdbuf`.
- **Two claims of mine were wrong and are corrected where they were made:**
  ISSUE-014 (the GPU lane is a separate package, not absent) and ISSUE-018's
  first version ("linking is not execution" — the witness says it is). Both
  corrections are above the original text, not replacements of it.

## 2026-10-28 — the ViT denoiser: the residual, causality, and the gates

- **The twin disagreed with Bend at O(1), and the ladder named the operation.**
  With Bend's own `Layer.dump` fed to the twin, `eps` differed by maxabs 0.343
  (1.41 relative). One probe printed five checkpoints and the twin printed the
  same: the staging row, `emb0`, `ln0` (block 1's norm) and `att0` (block 1's
  attention output) were **identical to the last float32**, and `blk0` (the
  block's output) was not. So the staging, the weights, the traversal, the first
  linear, the norm, the scores, the causal mask and the output projection were
  all already right, and the disagreement began in the block's residual
  (ISSUE-010).
- **What it was.** `AttBlk` was `Seq(LayerNorm, Residual(Att))`. `Seq` runs left
  then right, so that computes `ln(x) + att(ln(x))` — the residual taken on the
  *normalized* value. The intended block is `x + att(ln(x))`, which is what the
  twin and the torch probe implement. Four probe outputs were spent ruling out
  the attention (six Q/K/V permutations, all six `wo` positions, causal and
  not, three scales); the answer was in the wiring, not the arithmetic.
  Feeding the dump through Bend's own wiring reproduces `blk0` to **7.5e-08**;
  the pre-LN wiring is 0.64 away. The block is now `Residual(x, Seq(ln, f))` on
  both halves, parameter order unchanged, count still 100,736.
- **Why it mattered beyond the gate.** The stream was re-normalized twice per
  block and kept no identity path: every half threw away the incoming residual
  and passed on only its norm. That is not the architecture the torch probe
  measured, and it is what "trains to a plateau" looks like from the inside.
- **BendTorch's only attention is causal** (ISSUE-011). `qrow` builds `i + 1`
  scores for query `i`, `prow` softmaxes exactly those, and the layer takes no
  mask — the three trailing arguments are erased shape facts. A causal twin
  reproduces Bend's `att0` exactly; a bidirectional one cannot. So the 16 patch
  tokens are attended as a sequence (token 0 sees only itself, token 15 sees
  all), the torch arm of the comparison runs the same mask to be the same
  architecture, and every earlier ViT number in this file (0.809, 0.798, 0.778)
  is **bidirectional** and not comparable: the causal numbers are 0.782 (lr
  3e-3, batch 64), 0.779 ancestral, and 0.721 at the MLP's lr 1e-2.
- **The twin's cloud was one image wide.** `frozen_eps` reshaped the flat 4096
  into (64, 64) before patching, but `ddim_cloud` and the gate's `start` called
  `patch()` on the flat list, which reads the first 64 numbers as one image. The
  DDIM gate would have compared 64 values with 4096 and "passed" only because
  the shapes never met. Both now reshape first. Same class as the moons
  interleaving (2026-10-27): row 0 agrees, the rest does not.
- **The gates, measured** (`reference/vit_gate.py`, float32, different
  summation orders over 64 terms): frozen `eps` **maxabs 1.19e-07**, one
  ancestral step **4.77e-07**, the 16-step DDIM cloud **6.38e-06**, eta = 0
  moves the cloud by exactly **0** (the sampler's draw is inert). The M2 gate
  file is `reference/test_diffusion_vit.py` — the twin's first loss against the
  run's, those three, the eta invariance and legibility >= 0.75 from the
  recorded run.
- **The learning rate is not shared with the MLP** (ISSUE-012). Same architecture,
  same 3000 steps, torch: 1e-2 with batch 64 → 0.721, 3e-3 with batch 64 →
  **0.782**, 3e-3 with batch 128 → 0.774. The example runs 3e-3.
- **The minibatch was static, not rotating** (ISSUE-013). `step_in` took the
  first 64 digits every step, so Bend trained on 1/16 of the data while the
  torch arm sampled all 1024 — and the loss said so: **0.00546 at step 275**
  against torch's **0.0608 after 3000**. The batch is now chunk `s mod 16` of
  the sixteen 64-digit chunks, which is what "deterministic minibatch" was
  meant to be: reproducible and covering every digit. The first loss is
  unchanged, because step 0 is chunk 0 — the 64 digits the twin's
  `first_loss` already used.
- **Correction, same day: the gap is one t per batch, not the schedule.** The
  first reading of the isolation table blamed the periodic `t = 1 + s mod 64`.
  The PyTorch arm that "randomized t" was miswired — it drew a t *per image*.
  Written correctly, one t per batch scores 0.392/0.441 whether the level is
  deterministic, random or Weyl; one t per image scores 0.770/0.778. So the fix
  is per-image timesteps (a per-image time embedding and per-image `a`/`b` in
  the input mix), not randomness. Bend's Weyl run measures 0.409, with the
  schedule randomized and the loop unchanged — the number the corrected table
  predicts. `ISSUE-016` in the local issue ledger carries the corrected table and says
  plainly that the first version of the entry was wrong.
- **The loss curve is a sawtooth, and that is the timestep, not the optimiser.**
  The example draws **one t for the whole 64-digit batch** (`t = 1 + s mod 64`),
  so the printed loss is the loss at *that* t: ~1.0 at low t, where x_t is
  almost clean and the noise cannot be recovered from the input (the best
  predictor of ε is 0, so the loss is E[ε²] = 1), falling to ~0.002 at high t.
  Three runs at lr 1e-3, 2e-3 and 3e-3 spike at the *same* printed steps —
  which is the tell: it is the data's timestep, not divergence. It also means
  the per-step loss is not comparable between Bend (one t per batch) and the
  torch arm (a t per image, so its printed loss is an average over t); the
  legibility of the cloud is the comparison, not the loss.
- **A 64-wide torch model wants few threads.** The same 3000-step run took
  **21 minutes on 16 threads and 4 minutes on 3** — the matmuls are too small
  to pay for the synchronisation. `THREADS` is an environment variable in both
  torch arms now.
- **The three arms, on the same 1024 digits, the same starting cloud
  (`noise_of(2000000, 4096)`) and the same step counts**, nearest-digit
  correlation and nearest-digit MSE:

  | arm | DDIM 16 | ancestral 64 | DDIM MSE | ancestral MSE |
  |---|---|---|---|---|
  | torch-ViT (causal, 1 head) | 0.786 | 0.779 | 0.0602 | 0.0633 |
  | lucidrains UNet | 0.932 | 0.940 | 0.0202 | 0.0183 |

  The Bend arm's row is added by the run below; `reference/compare_vit.py`
  writes all three to `results/compare/`. (With the arms' own starting
  draws the two rows were 0.782/0.779 and 0.926/0.938; on the one cloud above
  they are these.) **PyTorch on a 64-wide model wants few threads:** the same
  run took 21 minutes and 5 GB of thread-time at 16 threads and 4 minutes at
  3 — the matmuls are too small to pay for the synchronisation.
- **The 0.809/0.798/0.778 numbers, re-read.** They were measured with a
  bidirectional mask, four (or one) heads and a learned position table. The
  causal, one-head, fixed-position model that Bend can express is the 0.782
  row above — a 0.03 difference, not a 0.4 one, and the gap to the reference
  UNet (0.926) is the architecture (convolutions) rather than the training.

## 2026-10-27 (later) — the digits denoiser, rebuilt against the reference

- **Why a reference at all.** The NumPy twin agrees with the Bend example *by
  construction* — it is a mirror I wrote — so it cannot tell me whether the
  example is right, only whether the two agree. `lucidrains/denoising-diffusion-pytorch`
  is what the field actually runs, so it became the second opinion. Vendored
  verbatim (`reference/lucidrains/`, commit `c8155b1d`, MIT, sha256 manifest,
  its own torch venv; nothing in `make check` imports it). Its `__init__`
  imports every submodule, so "the necessary files" is the whole package.
- **The comparison, on the same task** (1024 optdigits, T = 64, noise
  prediction, linear schedule): the reference reaches **0.106 in 300 steps**
  and **0.078 in 3000** (batch 128), and its sampled clouds sit at
  **0.2774/0.3400** (DDIM) and **0.2838/0.3515** (ancestral) with **4096/4096**
  pixels in [0,1], against the data's 0.3076/0.3767. Bend, at the time:
  **1.0258 after 3000 full-batch steps**, cloud mean 1.2e17.
- **The cause was the initialiser, and the ablation says so.** Our exact MLP,
  optimizer and data, one factor at a time (`reference/digits_ablation.py`):
  the example's init `[-0.2, +0.5]` ends at **1.3766/1.1827**, PyTorch's
  zero-mean init at **0.1455** — while [0,1] vs [−1,1] input range and our
  schedule vs the reference's move it only between 0.1455 and 0.1787. The
  positive mean (+0.100, not zero) adds `72 × 0.100 × 0.329 ≈ +2.4` to every
  pre-activation of the 72-wide first layer, and each following layer multiplies
  that common mode by `fan_in × 0.100 = 6.4`: measured z1 +2.36 → z2 +13.8 →
  output +88.4 rms, against a target of rms 1.0. That is the first loss,
  **8062.6895**, against the reference's 0.963. Fixed: a 97-value hash on [−1, 1), scaled by
  `1/sqrt(fan_in)` at the row builder — the first loss became **1.0039**
  (against the twin's 1.003894329, a delta of 2.9e-08) and the final **0.0417**.
- **Learning was half of it; the sampler was the other half.** After the fix
  the loss fell to **0.0417** (better than the reference's 0.078) but the cloud
  was still **std 35.8**, mean −1.39. The reference clamps the predicted
  start to its data range before forming the posterior mean, and re-derives ε̂
  from the clamped start for DDIM; we did neither. Isolated on one trained MLP
  (`reference/digits_sample_probe.py`): DDPM **32.79 → 0.3005**, DDIM
  **17.77 → 0.3614**, pixels in [0,1] **123/4096 → 4096/4096**. Both steps now
  reconstruct `x0 = (x − √(1−ᾱ)ε̂)/√ᾱ`, clamp to [0,1], and form the mean from
  it. The Bend clouds are now **0.3846/0.3549** (ancestral) and
  **0.4153/0.4059** (DDIM), 4096/4096 in range — the digits example finally
  shows what it claims.
- **The twins' backward pass was wrong, and only the fixed Bend arm could
  reveal it.** Both NumPy twins evaluated the SiLU derivative at the
  *activated* value instead of the pre-activation (BendTorch's `silu_d` takes
  the pre-activation). It was invisible while both arms sat at the mean —
  wrong and right gradients are both ~0 there — and it became visible the
  moment Bend learned and the twin did not: **identical first loss**
  (1.0038943 vs 1.003894329) and finals of **0.044 against 1.031**. The gated
  number is one step with no update, so `make check` could not see it; that is
  now written down in `docs/AUDIT.md`. After the fix the mirror is far better
  than it had ever been measured: the 2d final loss over 4000 steps agrees to
  **1.4e-08** and its clouds to ~1e-6, and the digits final loss to **1 %**
  (0.04408 vs 0.04449).
- **What the reference did right that we did not, in order of effect**:
  zero-mean init (fixed), x̂₀ clamp (fixed), data normalised to [−1,1]
  (measured as not the cause; still a fidelity option), the schedule's
  `1000/T` rescale (measured as not the cause; ours is a different linear
  schedule — ISSUE-002), and the sinusoidal embedding injected as per-block
  scale/shift rather than concatenated as 8 input columns (not the cause; a
  model-quality question — H4).
- **The denoiser is the remaining gap, and the route is measured.** The
  reference's UNet scores **0.926** on the legibility statistic (best
  correlation with any training digit), the dense MLP **0.408** (random
  images 0.326) — and the MLP has the *lower* training loss, 0.042 against
  0.078, so the loss was flattering it. `Conv2d` does not exist in BendTorch
  (issue #15), so the route is attention: the torch probe
  (`reference/digits_vit_probe.py`, 16 tokens of 2×2 patches, dim 64, 4 heads,
  3 blocks, 103k parameters, 3000 steps) reaches **0.798** with the cloud at
  0.260/0.299 and 4096/4096 in range. The port to Bend is
  [adeerkhan/MLBend#16](https://github.com/adeerkhan/MLBend/issues/16); the
  digits test now reports the statistic (`sample_corr`, 0.408 today) so the
  gate can be set when that denoiser lands.
- **The port's design is fixed, and the end-to-end numbers now exist.** Two
  things had to be settled before writing Bend code. (1) BendTorch has no
  per-row position table, so a learned position embedding is not expressible;
  the same ViT with fixed sinusoidal position *features* (8 values per token,
  beside the 8 time-embedding values) scores **0.809** — against 0.798 for the
  learned table — so the port uses features: 4 pixels + 8 time + 8 position =
  20 per token, embedded to 64. (2) The pipelines were compared end to end on
  the *same* architecture (the MLP), each trained and sampled by its own side,
  legibility = best correlation with any training digit, random 0.326:

  | arm | DDPM | DDIM |
  |---|---|---|
  | Bend MLP (full batch, AdamW 0.01) | 0.408 | 0.407 |
  | torch MLP (batch 128, Adam 1e-3) | 0.566 | 0.365 |

  Same order, different recipes; neither sampler is the limiter. The quality
  ceiling is the denoiser: ViT **0.809**, the reference's UNet **0.926**.
- **M1 starts: the token staging and the attention block (2026-10-28).** The
  ViT needs the digit as 16 tokens of 2x2 pixels. `reference/probe_patch.bend`
  is the staging and its inverse; the permutation matches the NumPy side
  exactly (the printed patch is the expected one up to the last printed
  digit) and the round trip returns the original at both ends. The checker
  taught two things worth keeping: a self-call must put its shrinking
  argument *first* (a growing counter before it is refused), and a
  `List<&2, F32>` read several times in one frame needs `+` on the
  parameter. The model then compiles as `LayerNorm -> Residual(Att())` over
  1024 token rows of width 64 with single-head attention
  (`Attention(1024, 64, 64, 64, 16, 1, 1, 64, 0.125, {==}, {==}, {==})`), and
  the two type facts that cost the iterations are: `LayerNorm`'s parameter is
  `T.LN<d>` (not `Mat<1,d>`; `RMSNorm` is the one that takes a row), and
  `Residual` nests its types as `Two<Two<Unit, P>, Unit>`. A single head is
  enough to clear the gate: 0.778 legibility against 0.809 for four heads in
  the torch probe, so the port starts single-head.
- **M1: the ViT compiles and runs (2026-10-28).** `reference/probe_vit_model.bend`
  is the whole denoiser — embed 20->64, three blocks of
  `LayerNorm -> Residual(Attention)` and `LayerNorm -> Residual(64->128->64)`,
  head 64->4 per token — **100,608 parameters**, over 1024 token rows (64
  digits x 16 tokens), single head (0.778 legibility in torch against 0.809
  for four). A zero-parameter forward returns 4096 values (1024 tokens x 4),
  so the shapes and the layer wiring are right end to end. Three borrowing
  facts, learned the hard way: `Mat` is a Type, so a bound matrix cannot take
  `+`; `IO(Unit)` is the signature but `IO<Unit>` is the `do` heading; and
  `Mat.to_list` returns the `ML` wrapper, not a list.
- **M1: the ViT trains in Bend (2026-10-28).** The probe now stages the token
  input (`20480` values = 1024 rows x 20: 4 patched pixels, 8 time, 8
  position), builds the target the same way (`patch(noise)`, so input and
  target share the permutation), initialises through the layer's own loader
  (`Layer.count` -> random `Array` -> `Layer.load`), and steps `T.Train`.
  Two runs, 400 steps each, one fixed window of 64 digits per step: with
  N(0,1) weights the loss falls **5803 -> 11.0**; with the weights scaled by
  0.1 (a 64-wide layer wants ~1/sqrt(64)) it starts at 0.93 and sits at the
  mean predictor. Neither is a surprise: 400 x 64 = 25.6k samples against the
  torch probe's 3000 x 128 = 384k, and 0.75 s a step means the full 3000
  steps is ~37 minutes. The next run is that long one, then the sampler.
  A step is 0.75 s, so the groundwork (staging, init, step, loss) is real;
  what is not yet shown is a loss below 1.
- **M1: the sampler path is written (2026-10-28).** The probe now carries the
  token-ordered cloud through the reverse loop — the start is
  `patch(noise)`, the model is fed the same 20-feature rows, each step forms
  the clamped start and the posterior mean (`c1`, `c2`, `sa`, `sm`, `sig`),
  and the result is unpatched only for the grid and the legibility
  statistic. It compiles; it has not been run against trained weights yet —
  the 3000-step training run was still going when this was written. The
  sampler needed the same three borrowing rules as the training path (a
  `match` on a computed `VS`/`PA`, `+` on a `Type`, `U32.from_nat`), all
  already in `AGENTS.md`.
- **M1's measurement tool (2026-10-28).** `reference/vit_report.py` reads a
  probe run and prints the loss curve, the cloud's statistics and the
  legibility next to the four references (random 0.326, MLP 0.408, torch ViT
  0.809, UNet 0.926), with the M1 threshold (>= 0.70) stated as PASS or FAIL.
  It is read-only and writes nothing, so a run's numbers can be re-read
  without re-running it.
- **M5's compute decision has evidence now (2026-10-28).** The installed
  `bendtorch@1.0.1.0` carries only the CPU layers: `.bend/env/<hash>/` holds
  `main.bend`, `tensor.bend`, `dtype.bend`, `spec.bend`, `LAWS.bend`,
  `PROOF.bend`, `package.bend` — there is no `torch/gpu.bend`, so `Attention`
  has no device mirror in the published package. A ViT step is already 0.75 s
  at 1024 tokens of width 64; CIFAR (64 tokens, wider dim, more rows) would be
  several times that, so a 10k-step run on the CPU is 10+ hours. CIFAR-10 on
  the CUDA lane therefore needs a GPU-capable layer package first (the
  upstream repo's `torch/gpu.bend` is not in what we install), or a much
  smaller model/steps budget. This is the "compute decision" the milestone
  asks for, answered with the directory listing and the measured step time.
- **The two DoD decisions, settled with what was measured (2026-10-28).**
  (1) *The schedule.* Ours is `lin_beta_at(t, T) = 1e-4 + 0.2799·t/T`, the
  reference's is `linspace(1000/T·1e-4, 1000/T·0.02, T)`: at T = 64 that is
  β 0.00447..0.28 and ᾱ₆₄ 4.085e-05 against β 0.00156..0.3125 and
  ᾱ₆₄ 1.224e-05, a 65% worst-step gap. It is a *different schedule*, not a
  rescaling of ours, and both examples and their twins use ours consistently;
  the ablation put it at 0.1787 against 0.1755 for the reference's, so it is
  not what any of the failures turned on. Kept and named, not adopted.
  (2) *The 2d clamp.* The reference clamps the predicted start in every
  sampler; the digits example needs it (ISSUE-005: 32.8 → 0.30 std). The 2d
  example does not have it and does not need it: its cloud is already inside
  the data's range (std 0.599/0.424 against the data's 0.866/0.494, means
  0.385/0.028 against 0.5/0.25), and adding it would move a task whose gates
  are green without a measured reason. Recorded here; if the 2d model is ever
  trained harder or the sampler is shared, the clamp comes with it.
- **Its DDIM step was already right.** `sigma_of`/`step_of`/`ddim` expand to
  the reference's `sigma` and `c` term for term; reading the vendored file
  confirmed the algebra rather than changing it.
- **Checker rules paid for here.** A pattern variable read twice needs the
  plus *inside the pattern* (`case Con{+xv, xt} …`, as `drop64_go` does); a
  record of `F32`s (`RC`) can be a `+` parameter and be reused; `F32.clamp`
  exists in Base and takes the bounds as ordinary arguments.
- **What ran:** the vendored import and a smoke train; the reference
  comparison at 300 and 3000 steps; the 5-variant ablation; the 4-way clamp
  probe; the Bend example before and after each fix (binary, build + 3000
  steps); `--check-only` (only the accepted 315-defs message). **What did
  not:** `make check` and the digits test after the clamp (running now), the
  2d example's sampler (its cloud is already in range; left as a fidelity
  item), and any GPU lane.

## 2026-10-27

- **The DDIM sampler, and the two sampling bugs it exposed (issues #12, #14,
  #15).** `mlbend-generative` 0.1.1.0 adds the DDIM algebra — `sigma_of` (the
  posterior's σ), `step_of` (the five coefficients of one step), `ddim` (the
  element-wise fold) and the strided rung walk (`strided_from`, `groups_of`) —
  with two new laws: `strided_length` (the every-k-th walk emits exactly the
  count `groups_of` says, so the rung lists run in lockstep) and
  `ddim_length` (one step over n elements is n elements). Both examples now
  run the same trained weights down all 64 rungs (ancestral) and down every
  4th rung (DDIM, **16 model calls instead of 64**), and at η = 0 the step
  reads no noise at all: `reference/probe_digits.bend` draws the same cloud
  bit for bit with the draw on, another salt and 4096 elements, and
  `test_ddim.py` gates it on the 2d model too. That invariance is a **test, not
  a law**, and `docs/AUDIT.md` says why: it is a claim about which terms the
  loop evaluates, and the loop lives in an example.
- **#14: the ancestral step's noise was wrong twice.** It used σ = √β_t *inside*
  the 1/√α scale, where Ho et al.'s Algorithm 2 puts the posterior's
  σ = √β̃_t *outside* it. Measured on the linear schedule the examples use:
  the effective noise at t = 64 was **0.6236 against the posterior's 0.5291**,
  at t = 1 **0.0670 where the posterior is exactly 0** (so the last step drew
  noise it must not), and over the whole walk the noise variance was
  **11.29 against 8.914** — 21% too much. The 2d cloud responded: its spread
  against the data's 0.866/0.494 went from **0.363/0.259** (pre-fix report) to
  **0.599/0.424**, while the gate (first loss 152.954, delta 1.5e-5) did not
  move, because training never sees σ.
- **#15: the 2d step divided by the cosine schedule's ᾱ while training used the
  linear one.** `G.alpha_at(t, 64n)` (cosine) and `G.lin_alphas(64n)` (linear)
  disagree by up to **1.9312×** (t = 4) and agree at the top rung; the table is
  in issue #15, with the committed pre-fix report gap that led to it. The fix
  is `abar(t)` everywhere, and the same `abar_below(t)` the digits example got.
- **#13: the digits array's order, and what the probe can and cannot see.** The
  consing `rev_go` handed back a reversed array; one step showed it
  (Bend vs the in-order twin 27.0, vs the reversed twin 3.6e-7). Two things I
  had to measure before choosing a tolerance: the *statistics* (mean, std over
  the flat array) are **order-blind**, so only element-wise reads can catch a
  reorder — hence the probe — and Bend's own `eps` differs from the twin's by
  **7 ulps** (BendTorch's `dotr` accumulates in four partial sums; numpy's BLAS
  does not), with `x` at 3 ulps and `z` at 2. So the probe's tight gate feeds
  **Bend's model output to both sides**: what it gates is the sampler's
  arithmetic and the array's order, not the matmul. Measured, with that gate:
  the step **3.81e-06** absolute (one FMA ulp of the 30-magnitude values), the
  frozen clouds **5.05e-04** (ancestral) and **3.91e-04** (DDIM) relative
  against a reversed array's **1.98**. The gates are `TOL_STEP = 1e-5` and
  `TOL_CLOUD = 5e-3`, ~5× over their own measurement. One correction worth
  keeping: for an **even** number of steps the old alternating orientation
  cancelled, so the digits *cosine* cloud was not reversed in the end; what
  was reversed was every intermediate and every odd-count probe. The 2d walk
  never had the bug (it appends in ascending index order).
- **The digits report's cloud, and an f32 variance that overflowed.** With the
  corrected step the trained digits sampler's cloud is deterministic (two runs
  bit for bit: final loss 1.0258427) and reaches **1.08e20** — the underfit
  denoiser's known geometric expansion (still the residual-head follow-up, not
  a gate). The example's `std_of` summed squares in f32, so 4096 values of
  1e20 overflowed the sum and the report printed `sample_std: inf`, which also
  breaks every parser in the layer. I made the variance overflow-safe instead
  of tolerating `inf`: it factors each deviation by the largest one, sums the
  squares of *those*, and multiplies the scale back — the same variance, finite
  at any magnitude (**1.0752e19** here). The underfit denoiser itself is not
  touched: `sample_mean` 1.2e17 against the data's 0.31 is the debt the README
  already names.
- **Measured in `reference/test_ddim.py`** (the 91st check): the posterior's
  variance against its closed form a **8.196e-08**, η = 0 reads exactly **0.0**
  of noise, one 2d step **9.54e-07**, the rung positions exact (the
  skip = (T−1) mod k anchor lands the top at ᾱ_T for every k), and the four
  clouds walk **2.7e-06, 7.07e-06, 5.53e-06, 2.0e-06** from their twins — the
  same order as the twin-to-twin baseline (6.0e-06), so the 16-call walk costs
  no more than the 64-call one.
- **Three checker rules I paid for again.** A `match` cannot scrutinize a local
  binder (bind the `Bool` and hand it to a def that matches on it — `std_of`
  does); a let that is read twice needs `+` (even when one read is only the
  guard's `is_eq`); and a parameter whose type is a `Type` (the trained
  `B4P()`, `T.Train`) cannot be marked `+` and cannot be used twice, so the
  digits report hands the weights to the second sampler through the `PS` state
  exactly as the 2d example does.

## 2026-10-26

- **The digits layout bug, found and fixed (commit `2f2631b`).** The last
  open difference in `examples/diffusion_digits` was the staged input build.
  `row_of` returned `tail` — the list after *one* pixel — instead of the
  remainder after the row's 64 pixels, so every row from 1 on was shifted by
  a pixel; and `rows_go` consed, so the rows arrived newest-first while the
  twin staged them oldest-first. Two changes fixed it: `drop64_go` consumes
  exactly the 64 pixels of a row (`Con{+h, +tail}` so the head survives the
  copy), and `rows_rev` puts row 0 back first — in both `input_of` and
  `sinput_of`. After it: first loss **8062.6895 against 8062.689453125** and
  data mean **0.30756474 against 0.30756473541259766**. The tell was always
  the gate: order-blind statistics (mean over 65536 pixels) barely moved
  while the loss did.
- **What the printed losses mean** (measured, not assumed). The loop prints
  `loss:` at i = 1, 99, 199, …, 2999 and each line carries the loss of the
  state *entering* step i−1, so the first printed line is the twin's
  `curve[0]` — verified: Bend 8062.6895, `curve[0]` 8062.689453125, while
  `curve[1]` is already 4111.5. The base case's `final_loss:` line carries
  the twin's `curve[-1]`. `loss.tsv`'s step column ({0, 98, 198, …}) matches
  the print schedule exactly, so the pairing was right and the visible drift
  at later steps (Bend 18.330002 vs 18.466026306152344 at step 98) is two
  optimizers rounding differently over 99 AdamW steps — which is why only
  the first loss is gated.
- **The task is wired and passes** (`diffusion-digits`, commit `855af5b`):
  first run **PASS**, first loss delta **4.69e-05** (relative 5.8e-9), data
  mean delta **4.6e-9**; build 124 s, run 298 s, reference 35 s. The
  report-mode fields say the sampler is the weak part: final loss 1.02584 vs
  1.07458, `sample_mean` **50256.9** against the data's 96.7,
  `sample_std` **748808** against 753.9 — an underfit denoiser whose
  geometric expansion through 64 reverse steps is the known follow-up (a
  residual head, `T.Residual`), not a pass condition.
- **The GPU lane's `libnvrtc.so.13` failure was an environment bug, not a
  compiler bug.** `bend -o` could not load `libnvrtc.so.13: cannot open
  shared object file` because the default `CUDA_HOME` named a nonexistent
  `~/.local/cuda12`, the libraries live in `lib64` (not `lib`), and
  `LD_LIBRARY_PATH` was unset. The toolkit here is three RPMs —
  `~/nvrtc.rpm`, `~/nvrtc-devel.rpm`, `~/cudart-devel.rpm` — unpacked into
  `~/.local/cuda-nvrtc`, which holds `include/nvrtc.h`, `include/cuda.h`
  and `lib64/libnvrtc.so.13`. The fix is committed in **bendtorch**
  (`6ee6721`): `CUDA_HOME ?= $(HOME)/.local/cuda-nvrtc`,
  `CUDA_LIB := $(if $(wildcard $(CUDA_HOME)/lib64),$(CUDA_HOME)/lib64,$(CUDA_HOME)/lib)`,
  and every GPU recipe and demo run exports `LD_LIBRARY_PATH=$(CUDA_LIB)`.
  With it, `make gpu` and `scripts/gpu_expcr.sh` pass: `gpu_test` all
  eight zeros,
  `gpu_layers` SiLU 4 ulps, cross-entropy 4, attention 176128 at the small
  sizes and 7680 at the large ones — their documented ulp policy.
  (Earlier sessions ran it with `PY=<a local torch venv>/bin/python`
  only because no `reference/.venv` existed anywhere on this machine;
  `scripts/setup.sh` builds one with `torch==2.14.1+cpu` and that is what
  the verified run used — the oracles are CPU-side.)
  **Upstreamed on 2026-10-26**: BendTorch issue **#10** (both failure
  modes reproduced from scratch: the hardcoded `lib` vs `lib64`, and the
  gate printing "on the GPU" for a CPU build when no toolkit is found —
  `ldd` shows zero CUDA libraries) + PR **#11** with the detection/lib64/
  guard fix (`make laws`, `make gpu`, `make check` green on the branch),
  and the recipe doc issue **bendlang/bend#1863**.
- **`make check` is 90/90**: `reference/test_diffusion_digits.py` is the
  90th check (440 s, the slowest — Bend build + 3000-step run + the NumPy
  twin). Both diffusion examples now have a README with their saved picture
  (`scatter.svg`, `grid.svg`); regenerating them refreshed crossval prose
  that predated the shared folds (both sides 0.9307) and heart naive Bayes'
  number that predated the `var_smoothing` fix (0.95).

- **One `~/.bend/bin/bend`, two pins: MLBend 2.0.38 vs BendTorch
  2.0.39.** BendTorch's `scripts/setup.sh` SHA-checks **2.0.39** and
  installs to the *same* global `$HOME/.bend` that MLBend pins at
  **2.0.38** — so running the former in the BendTorch worktree silently
  replaced the global compiler, and MLBend's `check_all.py` toolchain
  gate caught it exactly as designed: `ERROR: bend 2.0.38 is required
  (found bend 2.0.39)`. Restored with MLBend's own SHA-verified
  `scripts/setup.sh`. **The recipe going forward**: BendTorch's setup
  honors `BEND_HOME`, so run it as
  `BEND_HOME=$HOME/.bend-2.0.39 scripts/setup.sh` and keep its pin
  beside the global one; give each repo its own `BEND_BIN`. The gate
  turning red within minutes of the flip is the system working — a
  number checked is a number caught.

- **CIFAR-scale steps are host-bound: the GPU lane does not help
  (measured, both lanes).** A probe built from the digits example at
  CIFAR shapes (n=256, d=3072, hidden 128, T=64, 16 samples), run on the
  RTX 5060 with Bend 2.0.38 on an idle machine, three runs each:

  | config | CPU (`torch/main.bend` + layers) | GPU (`torch/gpu.bend` layers) |
  |---|---|---|
  | 0 steps (x0 noise + stats + 64-step sampler) | 214.3 / 216.1 / 217.0 → **215.8 s** | 225.5 / 225.6 / 229.7 → **226.9 s** |
  | 1 step (S1 − S0) | **~7.4 s/step** (S1: 223.1 / 223.1 / 223.4) | **~8.7 s/step** (S1: 234.0 / 234.5, one 255.0 outlier) |
  | full 5-step run | 192.8 s | 201.6 s |
  | `final_loss` after 5 steps | 71710.04 | 71710.03 (1 ulp — the lane's bits hold) |

  **The GPU is never faster: +5 % on the sampler, +18 % on the step.**
  The reason is arithmetic: a step's matrix work is ≈1.2 GFLOP
  (0.1–0.3 s at BendTorch's own 10 GFLOP/s bench rate) against ~7 s of
  **host** work — the counter noise (`G.noise_of` builds 786 432
  Gaussians per step, each `gauss_at` recomputing *both* uniforms of its
  pair and the `log`/`sqrt` radius: ~100 host graph reductions ≈ µs each)
  plus the staged list input. The bangs make the ~2 % device share free
  and leave the 98 % where it was; the sampler is ~215 s of pure host
  noise in both lanes. Implications: (a) a CIFAR task must be sized by
  *steps × 7.4 s* until the noise can be filled on the device — the
  candidate fix is a counter-RNG fill bang in `bend-ml-tensor-gpu`
  (filed as bend-ml#23); (b) MLBend's examples stay on the proved
  `main.bend` layers with no loss, because the proved lane is the fast
  lane here too; (c) the probe files live in `/tmp/opencode/` and
  `bendtorch/.scratch/` (throwaway), the patch script is
  `patch_cifar_probe.py`.

- **The retraction lesson (BendTorch#12, closed within the hour).** I
  filed "the published package ships neither `gpu.bend` nor `fast.bend`"
  from listing the `bendtorch@` core hash's files. Wrong:
  `scripts/package.sh` assembles **four** hub packages — the law-clean
  core plus the `bendtorch-fast` / `bendtorch-gpu` / `bendtorch-load`
  satellites, all live at **1.1.1.0** — and a consumer imports the lanes
  by name. The lesson for the next issue: read the packaging pipeline's
  *outputs* and ask the hub itself
  (`curl https://hub.bend-lang.com/name/<name>`) before claiming what
  does not exist; a hash's file list is one package, not the design.
  What survived: #13 (a `main.bend`-written program still needs the
  `Linear -> LinearF` renames — the aliases PR is BendTorch#13's).

## 2026-10-25

- **The first diffusion model in Bend** (`examples/diffusion`, the task
  `diffusion-2d`): a three-linear-layer denoiser with SiLU trained by
  `T.Train.step`/AdamW to predict the noise of a 32-step DDPM forward
  process over two moons, then sampled by the ancestral loop. The gate is
  the **first training loss, 6.542548, agreeing with a float32 NumPy twin
  to 1.8e-7**: every "random" number is a pure function of a counter —
  murmur3's fmix32 (the hash shape bendtorch's dropout mask uses, though
  theirs is lowbias32) over the step salt and the index, Box-Muller over
  uniforms on a 24-bit grid (`(m24+1)/2^24`, exactly representable, never
  zero, so `log(u)` is safe). Base has `F32.sin/cos/log/exp` — they are
  laws with builtin bodies, and they were the difference between a
  sinusoidal time embedding plus real Gaussians and a much weaker design.
- **The affine rule owns the sampling loop.** Model parameters hold
  arrays, so they cannot be reused: a first draft passed `p` into 32
  reverse steps and the checker refused ("p consumed more than once"), and
  `+p` is refused too (a `+` needs Data, and an `Array` is not one). The
  answer is bendtorch's own: `T.Layer.fwd` **returns the parameters** in
  `Fwd{p, y, s}`, and nuxyel's eval loop (smol.bend's `ev_loop`) threads
  them through a record into a continuation. Our sampler does the same
  with a `PS{p, x}` record; `Mat.dup` exists for one-shot duplication but
  a loop wants the threading shape. House rule for the future: *a Bend
  inference loop returns its weights.*
- **Arrays are linear; lists are the data plane.** The example was drafted
  over raw `Array<F32>` and every multi-read walk failed (two `Array.get`
  on one array is a double consume; `Array.get` returns the array beside
  the value, so kernels thread it through tuples). The rewrite moved the
  data, the noise, the embeddings and the samples to `List<&2, F32>`
  (duplicable), touching `TA.Mat` only at the edges via `Mat.from_list` /
  `Mat.to_list`. That is also the knn/attention house style.
- **The one real bug the exact comparison caught**: the moons list is
  *interleaved* (u0, l0, u1, l1, ...) — the walk appends one point of each
  moon per step — and the NumPy twin first wrote the upper moon whole,
  then the lower. Row 0 agreed, every later row did not; the first loss
  sat 2 % off (6.5425 vs 6.4183) while every scalar stage (hash, uniform,
  Gaussian, ᾱ, embedding, weights, single forward outputs) matched to an
  ulp. The data's mean and std still agreed — order-blind statistics hide
  layout bugs; only the gated loss caught it. Fixed in the twin; the Bend
  side was right.
- **The checker's rules the file cost the most to satisfy**, on top of the
  known ones: no lets inside a `do` block after the first statement (put
  computation in defs); a match cannot scrutinize a computed value, so
  every unwrap of a `Fwd`/`LossOut`/`Pt` is its own def taking the value
  as a parameter; a binder read twice in one match arm needs `++`; a Nat
  match needs a `case _` catch-all; U32 literals are plain decimals with
  `: U32` annotations (no `1u`, no hex); `Seq`'s state type parameter is
  the *saved* state — `Linear` saves its input (`Mat<n,i>`), an activation
  its output; and a Data record cannot hold arrays (`type PS is Type:` is
  the affine record, the shape smol.bend uses for the same purpose).
- **`mlbend-report@0.1.0.0` is written** (issue #9): the confusion matrix and
  the per-class report — precision, recall, F1, support, the macro and the
  weighted averages — over `Nat` labels, on `mlbend-metrics`' counts. Two laws
  are proved: `matrix_rows` (n rows of the matrix are n rows) and
  `row_length` (n cells of a row are n cells), stated over the counted forms
  (`matrix_from`, `row_from`) because those are the recursions the checker can
  follow — the checker refused the law stated over the `k`-classes wrapper,
  because the walker keeps the *total* `k` fixed (every row is still `k` long)
  while only the rows-remaining counter shrinks. The wrapper `matrix` is the
  law at `n := k`. The debt — the cells add up to the number of samples — is
  the value-dependent wall of issues #1 and #8.
- **The numbers match scikit-learn exactly.** `reference/test_report.py`
  compares the matrix, every per-class score, the macro and weighted averages
  and the accuracy of `report/tests/ok.bend` (seven samples, three classes
  present, one absent — a zero-support class exercises `zero_division=0`)
  with `confusion_matrix` and `classification_report(labels=…, zero_division=0)`:
  every check agrees within F32 precision. `cancer-knn` now prints the report
  beside its accuracy (`examples/knn/main.bend`), and `reference/test_knn.py`
  checks the matrix `[[100, 2], [1, 34]]` and the per-class scores against
  scikit-learn's kNN on the same predictions. The weighted F1 lands at
  0.59999996 where scikit-learn says 0.6 — F32 rounding in the sum, exactly
  why the values are tested and never proved.
- **The checker's rules the package cost the most time to satisfy**, all
  already recorded in these notes and all confirmed: a list consumed twice
  needs `+`; a record has no field access (match on a parameter instead); a
  match cannot scrutinize a local binder, so an unwrap is its own def; a def
  must come before the defs that use it; an F32 binder read three times needs
  `+n = F32.from_nat(k)`.
- **Two upstream issues filed.** `bendlang/bend#1848`: the two spellings of an
  effect — a return type written `IO<Unit>` reports "a declared datatype
  (unknown: IO)" (the compiler reads an application as a declaration) and a
  `do IO(Unit)` reports `expected '<', observed '('`; neither names the pair.
  Both repros verified on 2.0.38 — and the first attempt at the repro
  reproduced *neither* until `import Base` was added, which itself is a
  finding: without the import, even the correct `IO(Unit)` return type reports
  "expected: a defined name, observed: IO". `nuxyel/bend-ml#20`: the design
  question the frozen `bend-ml-autograd` leaves — re-base autodiff on the
  maintained `tensor-array`, or declare BendTorch the answer and standardize
  the conversion seam; the leaning stated there is (2), with the conversion
  surface as the cheaper, law-carrying artifact.
- **The toolchain on this machine caught up.** `~/.bend/bin/bend` was still
  2.0.37 (the 2.0.38 move of 2026-10-24 had landed in the repo but not here)
  and the Python venv predated the repository's move to `github/bend/MLBend`
  (its interpreter pointed at the old path). `scripts/setup.sh` rebuilt both;
  Lean 4.34.0 was already installed, so the kernel `--verdict` runs locally
  from now on — and it proves the two new laws here, not only in CI
  (`make check` is 81/81 on this machine).

## 2026-10-24

- **The evidence stage (2026-10-24).** Three things changed under the
  corpus. The datasets are pinned to a HuggingFace revision (`resolve/<sha>`)
  and each task carries the expected SHA-256; the runner verifies the bytes it
  reads. `MLBEND_DATA` is now authoritative: a miss is an error, not a quiet
  fetch, so a manifest can never hash one file while the program reads
  another. `mlbend-datasets@0.1.6.0` carries both changes.
- **The same folds, and five seeds (2026-10-24).** `examples/crossval` prints
  the fold of every row and takes the seed as its first argument; the runner
  builds once, runs seeds 42–46, and the NumPy reference reads that assignment
  and runs the same 60 SGD steps. The means agree to **5.9e-8** and the folds to
  **2e-8**, instead of the old 0.03 tolerance for two different partitions.
  `RESULTS.md` now reports mean ± sample deviation; every seed must pass.
- **The naive Bayes variance (2026-10-24).** The exact comparison found the
  heart baseline at **0.9333** against scikit-learn's **0.95**. The cause was
  not the split or the data: scikit-learn adds `var_smoothing = 1e-9 ×
  max(variance)` to every variance, and the Bend examples did not. With the
  same smoothing both baselines agree exactly: heart **0.95**, breast
  **0.98540145**. The heart test now gates at 1e-6.
- **Upstream (2026-10-24).** `bendlang/bend#1845` makes `File.read` fill its
  buffer instead of answering one `read(2)`; the repro is a pipe that writes
  three bytes, sleeps, then three more, and a six-byte read that used to
  answer three. The PR has a FIFO regression on both lanes. The bend-ml
  finding — `bend-ml-tensor` is the only `Mat` autograd trains, while
  `bend-ml-tensor-array` is the faster one — is architectural and already
  documented as frozen/superseded; it is not a PR-shaped change.
- **The dataset cache (2026-10-24).** `mlbend-datasets@0.1.5.0` reads a
  local file when `MLBEND_DATA` is set: the directory is laid out as
  `<repo>/<path>`, the same shape as the hub (`mstz/iris/iris.data`), and a
  missing file falls back to the network. The experiment runner fills
  `reference/.cache/datasets` with the exact bytes it hashes and sets the
  variable before the Bend run, so a warm task records `fetch: 0.0` and its
  run time is compute. A cold first run still pays the fetch; run the corpus
  twice, or warm the cache once, before reading the timing column. The
  iris-crossval run fell from **0.85 s** to **0.098 s** of compute. The
  loader reads the file at its real size (`File.size`, then `File.read`)
  rather than a fixed cap, so a larger dataset is not silently truncated;
  the cache is gitignored and the SHA-256 stays in the manifest.
- **The structural graph (2026-10-24).** `/understand` built a fresh graph
  at `05eacbd`: 102 files, 958 nodes, 905 edges, 6 layers, 7 tour steps and
  no validation issues. It is structural, not LLM-enriched per file, and it
  is at `.ua/knowledge-graph.json`; the point is orientation, not evidence.
- **The foundation correction (2026-10-24).** The “BendTorch has no softmax”
  finding was true only of `bendtorch-core@0.1.0.0` (`aaaxn/bendtorch`, the old
  line). The maintained library is `bendtorch@1.0.1.0` (`nuxyel/BendTorch`),
  which has `Attention`, `RMSNorm`, `Embedding`, `CrossEntropy`, `AdamW` and
  `Train`, and targets Bend 2.0.38. MLBend now pins **Bend 2.0.38** and depends
  on the real `bendtorch`. The two artifacts opened against the wrong tree were
  closed; no upstream issue is open for a gap that does not exist.
- **The first trained transformer (2026-10-24).** `examples/transformer` is a
  one-block causal transformer on the real library: embedding, RMSNorm,
  single-head causal attention, output projection, RMSNorm, linear head,
  AdamW, 200 steps on next-token prediction over the periodic sequence 0..7.
  The loss falls from **2.3591** to **0.0021**; a NumPy twin with the same
  deterministic weights starts at **2.3591** (the two agree to 6.8e-7) and ends
  at **0.1351**. The Bend update moves faster after the first step; the curves
  and the table are in `results/transformer/` (`loss.svg`, `loss.tsv`,
  `run.json`), and the task is `transformer-periodic` in the experiment layer.
  The plain-Bend `attention` example remains the library-free forward parity
  check (1.5e-8).
- **Bend 2.0.38 (2026-10-24).** `scripts/setup.sh`, the check pin, the Makefile
  and the docs moved from 2.0.37; the SHA256s are the release tarballs'. The three old examples (`tape`, `regression`, `stacks`) were retired on
  2026-10-24, and `bendtorch-core` left `bend.toml` with them.

## 2026-10-23 — the experiment layer, and what a law is for

- **The merge (2026-10-23).** `devel` went into `main` as a fast-forward (55
  commits) and the work continues on `main`. The old branch stays for history;
  the rules in `AGENTS.md` and the issue tracker now say `main`.
- **The identity (2026-10-23).** MLBend is the experiment layer, not another
  model library. bend-ml owns the tensors and the laws, BendTorch owns the
  training, and this repository owns the data, the splits, the transformations,
  the selection, the metrics, the reports and the manifests. The boundary rule
  is now in `AGENTS.md`, `README.md` and `docs/PLAN.md`: a model enters through
  an adapter; no tensor, no autodiff, no optimizer, no second trainer.
- **The runner (2026-10-23).** `reference/experiment.py` turns a task into a
  report card: it builds and runs the program, parses the number, computes the
  reference with NumPy or scikit-learn, compares them within a declared
  tolerance, and writes the manifest — git commit and dirtiness, Bend version,
  every `mlbend-*`, `bend-ml-*` and `bendtorch-*` package with its hub hash,
  machine, seed, build time, run time and reference time. The reports are
  committed under `results/`; `--wandb` sends the same manifest to Weights &
  Biases, offline without an API key.
- **The timings are two different questions (2026-10-23).** A task's Bend run
  and its Python reference both fetch the dataset from HuggingFace, so their
  ratio compares the whole program, not the kernel. The compute-only benchmark
  is the second answer: fifty sequential 128 x 128 float32 products take
  **18.4 ms** in Bend over `bend-ml-tensor-array` and **1.0 ms** in NumPy —
  11.4 against 218.4 GFLOP/s, NumPy 19x faster, one Bend thread against BLAS.
  The two numbers belong in different tables, and `results/` keeps them apart.
- **The two new examples (2026-10-23).** Gaussian naive Bayes over breast
  cancer scores **0.98540145**, the same as scikit-learn's `GaussianNB` on the
  same split; PCA's first component explains **0.275443** of the variance,
  against scikit-learn's **0.2754426**. Neither needs standardising (a Gaussian
  is affine-invariant) or a trainer.
- **The pipeline, and the leakage it removes (2026-10-23).** `mlbend-pipeline`
  fits the scaler on the training rows of a fold and transforms both sides;
  `examples/crossval` had standardised the whole matrix first, so the test rows
  were in the means and the deviations. The law `pipeline_preserves_rows`
  proves one output row per input row; the numbers are compared with
  scikit-learn's `StandardScaler` and with `Pipeline(StandardScaler,
  LogisticRegression)` on the same folds. The iris mean is unchanged (0.9333)
  because standardising everywhere is nearly harmless there — the API is what
  changed, and the leakage is now impossible by construction.
- **CI hit its 30-minute ceiling (2026-10-23).** The run on `42ad0f4` was
  cancelled at 30m16s: 58 checks, each building a program, do not fit in 30
  minutes on a 4-vCPU runner. `.github/workflows/ci.yml` now allows 60, and
  the retired `devel` branch is out of the push filter.
- **The two spellings of an effect (2026-10-23).** A return type written
  `IO<Unit>` rather than `IO(Unit)` reports `a declared datatype (unknown:
  IO)`, and the reverse (`do IO(Unit)`) reports `expected '<', observed '('`.
  Neither names the pair or the position; the minimal repro and the suggested
  message are for `bendlang/bend` (the `#1632` diagnostic series).
- **The first transformer block, and the op it needs (2026-10-23).** A
  single-head self-attention block over four tokens of eight features — Q, K,
  V, scaled dot-product scores, row softmax, the weighted sum of V — is written
  in plain Bend (`examples/attention`) and agrees with PyTorch to **1.5e-8**
  on every output number (`reference/test_attention.py`). The weights are a
  fixed formula, so the task is `attention-parity` and the checksum agrees to
  3e-9.
  **The gap is training.** BendTorch's tape records add, sub, mul, matmul,
  relu, slice, gather, cross-entropy and MSE; it has no recorded `exp`, no
  broadcast `div`, and therefore no softmax backward. A transformer cannot be
  trained on it until those operations (and their VJPs) exist. The forward is
  pure Bend over lists for now; the next upstream step is a BendTorch issue for
  `softmax` (or `exp`/`div`/`sum_dims` with gradients), then a trained attention
  task here.
- **A function is a Type, so a builder cannot be passed and reused (2026-10-23).**
  Writing one `row(builder, ...)` and passing `x_cell`, `wq_cell`, ... needs
  `+f`, which the checker refuses: `+x` requires a `Data` type, and a function
  is a `Type`. The example builds by a `kind` number instead
  (`cell(kind, i, j)`), which is also what made the termination check simple:
  the decreasing `n` must sit before the increasing column index in the
  recursive call.
- **Laws: what they are for here (2026-10-23).** A law belongs to a pure
  structural claim — a count, a partition, a cover, a composition — and the
  kernel proves it. A number (`F32`), a wall time, a dataset fetch and a W&B
  log are not laws: they are tested against a reference and recorded in a
  manifest. So the experiment runner adds no laws, the two examples add none
  (they are examples, not packages), and the next Bend package — the
  no-leakage pipeline — owes one: *fitting sees only the training rows of the
  fold*. Until that proof exists, the claim is an issue, not a package.

## 2026-10-23

- **The tape accumulates gradients until `zero_grad` (2026-10-23).** A
  backward pass in bendtorch adds its contribution to each working slot, and
  `Sgd.step` keeps the slot after it steps (`Backward.zero_grad` is what
  empties it). A training loop that calls `backward` and `step` without
  `zero_grad` therefore applies the sum of every gradient so far: the first
  regression run printed 0.9000 after 200 steps at 0.1 and 0.9293 after 1000
  steps at 0.3 — more steps, worse loss, because the step was growing. With
  `Backward.zero_grad(tape)` after each step the same run reaches **0.7078516**
  where scikit-learn's `LinearRegression` gives **0.7078631**
  (`reference/test_regression.py`). The one-step `examples/tape` had hidden
  this: one backward, one step, nothing to accumulate.
- **The two-layer network is the rectifier's chain (2026-10-23).** A hidden
  layer of eight rectified units over iris, trained with `AG.linear`,
  `AG.mask.rows`, `AG.linear`, `AG.ce_loss`, `AG.ce_grad`,
  `AG.linear_bwd`, `AG.relu_bwd` and `AG.linear_bwd` again, reaches accuracy
  **0.9733** after 400 steps at 0.5, the same accuracy scikit-learn's
  `MLPClassifier(hidden_layer_sizes=(8,))` reaches on the same data. The
  starting weights are a fixed small pattern: all-zero weights leave the
  hidden units with a zero gradient, because the gradient of the rectifier at
  zero is zero.
- **k-means is a package now (2026-10-23).** `mlbend-cluster@0.1.0.0` carries
  the Lloyd rounds, the assignment and the inertia from `examples/kmeans`,
  with the law `cluster_covers` (one label per row). The example that read the
  wine dataset keeps only the data and the standardising, and the numbers did
  not move: inertia 50645.64, sizes 2384 990 3123.

## 2026-10-22

- **48/48 on the consolidated tree (2026-10-22).** `make check` after the six
  packages became one repository: every proof checks, the two programs that
  must be refused are refused, the pinned outputs match, and the NumPy and
  scikit-learn numbers match. The kernel `--verdict` was skipped for want of
  Lean 4.34.0 here; CI runs it. Verification is the same command as before —
  consolidation changed where the packages live, not what they compute.
- **One repository for the six packages (2026-10-22).** The per-package
  `mlbend-*` repositories were a mistake in shape, not in content: the packages
  were always developed side by side in the workspace `bend.toml`, and the
  release script existed only to copy each directory into a repository of its
  own. A package's identity is its name and version on BendHub, not a
  repository; the commit and the tag `<name>-v<version>` here record where the
  published bytes came from. `bend-env` keeps its repository because it is a
  tool, not a package, and is consumed by checkout rather than by the hub.
- **The one file that had drifted.** The datasets README was newer in the
  standalone clone than in `datasets/`: the four-dataset table, the `Table`
  type and the `drop` argument were only there. The package's `main.bend` was
  identical in both places, so the hub hash was never in question; the README
  is merged now.

- **bendtorch's shapes are settled (2026-10-22).** The question the
  handoff carried — the weight orientation and the rank of the bias — is
  answered by bendtorch's own source, not by guessing:
  - `src/tensor/matmul.bend`: "x @ W^T for x of [rows, inner] and W of
    [columns, inner]: cell (row, column) adds x[row, k] * W[column, k]".
    So the weight is **[out, in]** (PyTorch's layout) and the input is
    [rows, in].
  - `src/autograd/tensor_backward.bend`: "Linear: records x @ W^T with W
    of [out, in], PyTorch's layout, then adds the bias b of [out] to
    every row." So the bias is a **vector of [out]**.
  - The MNIST demo agrees: `weight1 [128, 784]`, `bias1 [128]`,
    `weight2 [10, 128]`, `bias2 [10]`.
  - The tape example now builds the weights as `[3, 4]` (three classes,
    four features) and the bias as `[3]`, and standardises the features
    through `mlbend-preprocess` so it trains the same model as
    `examples/logistic`.
  - **The 106 was the shape, after all.** bendtorch's `linear` records
    `x @ W^T`, so the inner dimensions are x's columns and W's columns:
    with the data of [150, 4] the weights must be [3, 4] and not [4, 3].
    The bias is [3], a vector of the outputs. With the shapes right the
    refusal is gone.
  - **A node's value is fixed when it is recorded.** The loss *after* the
    step is therefore a second forward pass on the stepped tape: the step
    writes the new weights into the leaves, and a recording after it
    reads them ("Recording an operation after a step reads the new
    values", as bendtorch's sgd.bend says). bendtorch's own MNIST demo
    rebuilds the tape each step for the same reason.
  - **The two stacks agree.** `examples/tape` (bendtorch) and
    `examples/logistic` (bend-ml) train the same model on the same
    standardised iris data with a learning rate of 0.5, and the losses
    agree to F32 precision: 1.0986128 before, 0.7287295 and 0.7287296
    after (`reference/test_tape.py`). Two independent libraries, one
    gradient step.

- **`mlbend-preprocess` (v0.3, issue #5).** The transformers of
  scikit-learn over **bend-ml's** matrix: `Mat<r, c>` from
  `bend-ml-tensor`, the one bend-ml's autodiff takes. MLBend writes no
  matrix of its own.
  - The standardiser is bend-ml's own arithmetic: a column-wise
    normalisation is `Mat.transpose`, then `Mat.layernorm` (which
    centres a row and scales it by its own standard deviation), then
    `Mat.transpose` back. The layernorm's variance is the population
    one (divided by the count), the same as scikit-learn's.
  - The numbers match scikit-learn's `StandardScaler`,
    `MinMaxScaler`, `Normalizer` (l1 and l2) and `np.eye` on the same
    matrix, to the precision of an F32 (`reference/test_preprocess.py`).
  - What is proved: the one-hot matrix has one row for every label
    (`one_hot_count_length`, an induction over the labels). What is
    only tested: the values, because F32 is opaque to the checker.
    "The standardised column has mean 0 and variance 1" is the debt of
    the issue.
  - `Mat.transpose` and `Mat.layernorm` take the *width* as a runtime
    argument, so a generic transformer over `Mat<r, c>` has to declare
    `+r: Nat, +c: Nat` (linear) — the dimensions are erased type
    parameters, and a transformer that needs them at run time cannot
    have them erased.
- **The logistic example standardises its features (2026-10-22).** With
  the standardiser the learning rate of 0.5 is sane: the loss goes
  1.0986128, 0.7287295, 0.6035278, 0.5403903. On the raw features (which
  run from 0.1 to 7) that same rate overshoots and the loss *rises* —
  the step overshooting, not a wrong gradient.
- **Issue #2 (the containers) is answered by the work.** The matrix is
  bend-ml's `bend-ml-tensor` `Mat`: it is a list of rows with the
  dimensions in the type, it is the one `bend-ml-autograd` takes (so
  the estimators can feed a model without a copy), and it has
  `col_sums`, `to_rows`, `transpose` and `layernorm` — everything the
  transformers need. The flat `bend-ml-tensor-array` is a *different*
  `Mat` type: using it would mean a second matrix in the ecosystem,
  which `docs/PLAN.md` forbids.

- **The bendtorch tape trains (2026-10-22).** The 106 was the shape after
  all: bendtorch's `linear` records `x @ W^T`, so the weights are
  `[out, in]` — three rows of four for the iris data, not four rows of
  three — and the bias is a vector of `[out]`. The second half of the
  puzzle was that a node's value is fixed when it is recorded: the loss
  *after* the step is a second forward pass on the stepped tape, because
  the step writes the new weights into the leaves. `examples/tape` now
  trains, and `reference/test_tape.py` checks it against
  `examples/logistic`: bendtorch and bend-ml are two implementations of
  the same gradient step, and they agree to F32 precision (1.0986128
  before, 0.7287295 and 0.7287296 after).
- **The cross-validation example now sits on the packages (2026-10-22).** It
  used to shuffle and deal the rows out itself; the folds come from
  `mlbend-select` now, so the split is written in one place. The
  assignment changed with it (the package deals the rows of a class out
  in turn, the example dealt them out in blocks), so the per-fold
  accuracies moved: 0.9667, 0.8333, 0.9667, 0.9333, 0.9667. The **mean is
  the same, 0.9333**, and scikit-learn's is 0.9533, so
  `reference/test_crossval.py` still agrees within 0.02.
- **The plan's v0.9 is reached (2026-10-22).** The iris dataset goes
  through standardize -> logistic regression -> cross-validation, and
  the accuracy matches scikit-learn's:
  - the Bend program (5 stratified folds, seed 42) scores 0.9667, 0.9,
    0.9333, 0.9, 0.9667 — a mean of 0.9333;
  - scikit-learn's LogisticRegression over its own stratified folds
    scores a mean of 0.9533.
  - The folds are *not* the same folds: scikit-learn shuffles each class
    with numpy's generator, the Bend program with bend-kit-random's
    xoshiro128**. What agrees is the procedure, to within the spread of
    two random partitions of 150 rows.
- **`mlbend-preprocess` (v0.3, issue #5) is published** as
  `mlbend-preprocess@0.1.0.0` (`0xa8182854f375cd61135ccd32993993cc`).
  The transformers run over bend-ml's `Mat<r, c>` — bend-ml's matrix,
  not one of ours — and the standardiser is bend-ml's own arithmetic:
  `Mat.transpose`, then `Mat.layernorm` (which centres a row and scales
  it by its own standard deviation), then `Mat.transpose` back. The
  numbers match scikit-learn's `StandardScaler`, `MinMaxScaler` and
  `Normalizer` to the precision of an F32.
- **The PRNG question is answered.** `bend-kit-random@0.1.0.1` is on the
  hub: xoshiro128**, pure (a draw returns the value beside the next
  state), with unbiased ranges and Fisher-Yates shuffles. It is someone
  else's package, so the split uses it rather than a generator of our
  own. The plan's open question about the PRNG is closed.
- **`mlbend-split` (v0.4) is written and published** as
  `mlbend-split@0.1.0.0` (`0x97faf074f5fec7518a7b67151e3be4f7`), on the
  hub and on GitHub under the tag `v0.1.0.0`. The package deals the rows
  of a class out over the folds in turn, so every fold holds the same
  proportion of every class. The shuffle is `bend-kit-random`'s
  xoshiro128**, seeded: the same seed gives the same split, and another
  seed gives another one. The law `fold_covers` says every row of the
  dataset is placed in a fold, so the folds partition the rows.
- **The fold sizes and the class counts match scikit-learn's exactly**
  (150 rows, three classes of fifty, five folds: 30 rows a fold, ten of
  each class a fold, on both sides). The two programs do not agree on
  *which* rows go where — scikit-learn shuffles with numpy's generator,
  the package with bend-kit-random's — so the comparison is of the shape
  of the split, not of its contents.
- **The sum law is the same wall as the accounting law (2026-10-22).** I
  tried to prove "the rows of a fold and the rows outside it add up to all
  the rows" (`Nat.add(count_in(xs, f), count_out(xs, f)) ==
  List.length(xs)`) and the checker named the shape it wants:
  `Nat.add(count_in_go(t, f, same_of(Nat.is_eq(h, f))),
  count_out_go(t, f, same_of(Nat.is_ne(h, f)))) == 1n+_`. The head's
  contribution is *data-dependent* — `same_of` is a `Bool` the checker
  cannot reduce — so the tail's two counts do not line up with the
  hypothesis's `Nat.add(count_in_go(t, f, 0n), count_out_go(t, f, 0n))`.
  This is the wall issue #1 records for the metrics' accounting law: a
  count that depends on the *value* of an element cannot be lifted to a
  `1n + ...` shape. The way out is a count that walks with the test
  decided by the caller, or arithmetic over `Nat` that the checker can
  reassociate — `bend-ml-nat-lemmas` has `add_comm` and `add_assoc`, but
  the hypothesis shape has to be the goal's shape, and neither lemma
  matches it.
- **`mlbend-select` (v0.5) is written and published** as
  `mlbend-select@0.1.0.0` (`0xf6594aa2392363c8ab774bc81fb20b9d`), on the
  hub and on GitHub under the tag `v0.1.0.0`. It hands out the folds
  `mlbend-split` makes, so the two agree by construction, and adds the
  walk over the folds: the test rows of each fold, the training rows,
  and the sizes. The law `select_covers` says every row of the dataset is
  in exactly one fold. The fold sizes and the class counts match
  scikit-learn's `StratifiedKFold` exactly (150 rows, three classes of
  fifty, five folds: 30 rows a fold, ten of each class a fold, on both
  sides).
- **`mlbend-split` is at 0.1.1.0** (`0xe8b7953f71ec5b441a90a08e0961269b`):
  it gained `test_of` and `train_of`, which take the fold list instead of
  the labels, so the folds are computed once and asked of as many times
  as needed.
- **The two new packages' laws are checked, not certified (2026-10-22).**
  `mlbend-split` and `mlbend-select` depend on `bend-kit-random`, which
  carries `entropy` and `from_os` — two defs that call the operating
  system. Neither package calls them (both seed the generator), but
  Bend's verdict refuses a book that holds any foreign code, and it
  cannot tell that nothing calls them. So the two laws are *checked* by
  Bend's checker, and the verdict is a refusal to certify — the same
  shape as the HTTP packages. The metrics package's law has no such
  dependency and is certified. The price of not writing a generator of
  our own is a weaker guarantee, and the READMEs and `docs/AUDIT.md` say
  so.
- **Bend facts paid for today.**
  - A `def` with no return type *fills a law*: the checker looks for a
    law of the same name, so a helper that is not a proof needs a
    return type.
  - A self-call has to pass its arguments unchanged until one of them
    shrinks, and the shrinking one comes first. A walk that counts
    *up* therefore has to be written with the `1n+rest` pattern and the
    recursion on `rest`, and the fold it handles is `rest`, not `f`.
  - A `case` binder read twice needs `++`: `case 1n++rest:`. The `+`
    on a *def* parameter is a different marker.
  - A hypothesis `%f(args) : {shape}` must have the *goal's* shape, with
    `_` marking the part the call fills in — not the lemma's own
    shape.
  - A match cannot scrutinize a computed value — not even
    `Nat.is_eq(fold, f)`; the comparison needs its own def, or the
    value has to arrive as a parameter.
  - A record has no field access: `l.before` is not a term. The record
    is destructured by a match, and the fields come out as binders.
  - `Bool.pick` evaluates both branches, so it cannot be used to choose
    between two lists without building both.
  - The decreasing argument of a self-call has to be *structurally*
    smaller. A `Nat` counter does not shrink by arithmetic that the
    checker can see (`Nat.sub(k, 1n)` is refused); it shrinks by being
    unpacked (`case 1n+rest` and passing `rest`), the way
    `bend-ml-nat-lemmas` proves `add_comm`. A list shrinks by its tail.
  - `List.range(n)` takes the count alone, and it counts *down*:
    `List.range(3n)` is `[2n, 1n, 0n]`.
  - `List.append(a, -A, xs, ys)` takes the element type as its second
    argument, and its two list arguments are the accumulator and the
    element.
  - The PRNG's shuffle returns a pair: the list and the generator that
    comes after it, which has to be threaded by hand.

## 2026-10-21

- **The CI was red before this session, and the reason was the verdict.**
  `bend hf/main.bend` and `bend datasets/main.bend` end in "SOME PROOFS
  FAIL: 312 defs rely on unsafe or foreign code". A file with no `main`
  is checked by the *verdict* path (`cli_verdict` in `bend2/main.ts`),
  and the verdict refuses a book that holds any foreign code — the
  socket bindings of the http package are foreign code. So a package
  that does IO can never have a clean verdict, and the check now reads
  it as a pass when the *only* complaint is the foreign code (a type
  error has "expected" and "observed" in it).
  - The laws of `mlbend-metrics` are still proved by the kernel — that
    package is pure and its verdict is clean.
- **clang lives in the tree, not in /tmp (2026-10-21).** The wrapper at
  `~/.local/bin/clang` pointed its `LD_LIBRARY_PATH` at a directory whose
  libraries were symlinks into `/tmp/opencode`. `/tmp` is cleaned, and
  one morning the builds failed with "bend needs clang 14 or newer
  (found no clang)". The wrapper now names the tree's own libraries, and
  `scripts/setup.sh` asks for clang — the checks build every program
  before it runs it.
- **k-nearest neighbours over the breast cancer dataset
  (`examples/knn/main.bend`).** Plain Bend again: the neighbours are
  sorted by distance with `List.sort`, and the three nearest vote. The
  accuracy over the last fifth of the rows is 0.9781022, and
  scikit-learn's `KNeighborsClassifier(n_neighbors=3)` over the same
  split gives 0.9781021897810219 (`reference/test_knn.py`).
  - Two Bend details cost the most here. `List.sort` takes its
    comparator as a *template*: `List.sort(~Neighbour, ~nearer, xs)`,
    with the `~` at the call site.
  - A vote that counts the labels must count them over the whole list,
    not over the tail of the recursion: the count is computed once and
    the recursion only walks to the end.
- **The datasets are the UCI sets, not scikit-learn's subsets.** The `mstz`
  mirrors on HuggingFace carry the whole file: wine is 6497 rows (not 178),
  breast cancer 683 (not 569), heart failure 299. The loader is now one
  generic CSV reader instead of a function per dataset: `mlbend-datasets`
  fetches the file over the hub client, drops the header, reads every cell
  as a number (`True` is 1, `False` is 0) and takes the last column as the
  label. The labels are `F32`, not `Nat`: a class label is the index of the
  class and a regression label is the value, and the model decides which.
- **k-means over the wine dataset (`examples/kmeans/main.bend`).** Plain
  Bend: no gradients, no library, no tensors. The features are standardised
  first (the wine columns run from 0 to 160), the first three rows are the
  centres, and ten rounds of Lloyd's algorithm follow.
  - The result matches NumPy: the cluster sizes are the same (1071, 717,
    4709) and the inertia agrees to the fifth digit (57343.812 against
    57344.120). `reference/test_kmeans.py` runs the Bend program and
    `reference/kmeans_wine.py` is the NumPy side.
  - The arithmetic is done on whole rows, never by the place of a column:
    a fold over the rows adds the columns up (`zip_add`), a fold over a row
    adds the cells up. A row may then be short, which the wine file's last
    row is.
- **A counter is never a decreasing argument (2026-10-21).** The checker
  reads the arguments of a self-call left to right and wants the first
  changed argument to *shrink*: the parameter has to be a constructor and
  the argument a subterm of it (`term_descend` in `bend2/bend.ts`). So
  `f(Nat.sub(k, 1n), ...)` is refused: `Nat.sub(k, 1n)` is a call, not a
  smaller term. A loop over a number is written with `List.range(n)` and a
  loop over a list with the tail, and the index rides along as an
  accumulator. This is the same rule as "no forward references" and it
  costs the same number of round trips.
- **A def body has one result.** `def f(): e1` and then `e2` is a parse
  error: the second statement wants a new `def`. Several effects go in a
  `do IO<Unit>:` block, and a `match` heads a def body, so it cannot be a
  statement inside a `do` block: it goes in a def of its own.
- **The interpreter's stack is a few hundred frames.** `bend file.bend`
  overflows on a fold over 300 rows (`memory fault (machine stack
  overflow?)`); the same program built with `bend -o` runs. Every test in
  `reference/check_all.py` is therefore built and then run.
- **`scripts/reuse.py` and `scripts/sort_defs.py` (2026-10-21).** Bend
  consumes a value once unless it is bound with `+`, and the error for a
  value read twice ("consumed more than once") came up once per def.
  `scripts/reuse.py` marks the parameters, the pattern binders and the
  binds that the body reads twice; it is a script over the source, not a
  change to the language. `scripts/sort_defs.py` now keeps a comment with
  the def it describes: the comments at the end of a block belong to the
  next one.

## 2026-10-20

- **v0.1: `mlbend-metrics`.** The first package: the evaluation surface (MSE,
  MAE, RMSE, accuracy, precision, recall, F1) and the counts they rest on. The
  ten metrics of `metrics/tests/ok.bend` match NumPy and scikit-learn within a
  relative 1e-5 (`reference/test_metrics.py`). One law proved so far:
  `count_length`, the number of samples is the length of the label list.
- **The plan** is in `docs/PLAN.md`: the packages, the order and the stop
  criteria. The order is metrics -> linalg -> preprocess -> split -> linear ->
  cluster -> pipeline -> datasets -> select.
- **Bend traps this package paid for** (they are in `AGENTS.md`): `match` only
  inspects a parameter, so every comparison is computed by the caller and passed
  in (`same_len_of(Nat.is_eq(n, m), n, m)`); there is no `let` keyword (`x = v`,
  and `+x = v` to reuse); a def cannot be used before it is defined, so the
  helpers come first; `Result` is a `Type` and cannot be reused with `+`; the
  comparison operators are not terms (`Nat.is_eq`, `F32.is_eq`); a negative
  literal is not a term (`(0.0 - 0.5 : F32)`).
- **Debt, not in the package.**
  - The accounting law ("the samples predicted right and the samples predicted
    wrong add up to the number of samples") is not in v0.1. It needs the
    hypothesis that the two label lists have the same length, and the proof
    needs the counts to come out of one walk, so the statement can name both.
    It is v0.2's first law, with the `mlbend-linalg` inner-product lemmas.
  - The classification metrics are stated per class (`precision(ys, ps, k)`);
    scikit-learn also has a macro and a weighted average over the classes.
    Those come with the confusion matrix, in v0.2.
  - `r2` and the log loss are not here: both need the variance of the targets
    (a second sum) and a zero-denominator case of their own. v0.2.
- **The process, and where the memory lives.** An agent's durable context is
  this repository, not a transcript: `AGENTS.md` (the rules, the read order, the
  traps), `docs/agents/handoff.md` (where we are, what was run, what was not),
  `docs/agents/domain.md` (the vocabulary and the design rules),
  `docs/agents/issue-tracker.md` (how the issues carry the work), `NOTES.md`
  (what was measured and what failed), `docs/AUDIT.md` (the trust base) and the
  issues themselves (the debt). The laws are the real memory: a claim that
  survives the Lean kernel needs no log to stay true.
- **The bend repository stays where it is.** It is not vendored here: it is a
  fork with two remotes, it moves daily, and the copy would be wrong tomorrow.
  The pinned install (`~/.bend`) is the versioned reference (the guide and
  `base.bend` come with it), the hub cache (`~/.bend/lib`) is an offline mirror
  of the published packages, and `make sync-bend` fetches the pinned tag into
  `../bend-ref` when a read-only copy of the compiler is wanted.
- **Housekeeping on the bend fork**: the `/understand` knowledge graph (`.ua/`)
  is generated and must never be committed — it is now in that repository's
  `.git/info/exclude`, because it would otherwise fail bend's own repo gate (the
  allow list) the first time an agent ran `git add -A`.
- **The base layer exists (2026-10-20).** The plan was wrong about
  `mlbend-linalg`: the ecosystem already has the containers, the CSV reader,
  the bytes, the integers, the soft float, the proved lemmas and the parser
  combinators (`bend-kit-csv`, `-bytes`, `-int`, `-f64`, `-lemmas`, `-parse`),
  and bend-ml has the tensors and the reverse-mode autodiff. MLBend writes the
  *machine-learning* surface and imports the rest. A second `Mat` and a second
  set of lemmas would be the third copy of the same thing in the ecosystem, so
  the `mlbend-linalg` package is off the plan.
- **The numbers gap, and the ask (2026-10-20).** Base can print a number but
  not read one: no `U32.of_string`, no `F32.of_string`, and `bend-kit-f64`
  says so outright ("Decimal text is not here"). The data layer needs it, so
  the ask is upstream: bendlang/bend#1789, with the shape (Base's own
  `Result<&1, &1, U32 & String, A>`) and the law (`U32.of_string
  (U32.show x) == x`, provable). Until it lands, v0.2 carries a small decimal
  parser and drops it when Base has one.
- **The environment (2026-10-20).** The repository is a workspace now: a
  root `bend.toml` names the members (`metrics`), one `bend.lock` holds
  every package in the closure, and one `.bend/env` holds them all.
  `bendenv` is at <https://github.com/adeerkhan/bend-env>; it is a Rust
  tool that takes uv's shape (a global content-addressed cache, hard
  links into the environment, parallel downloads, one lock per
  workspace). `make env` builds it, `make env-check` verifies it and
  runs `examples/stacks/main.bend` over it.
  - **The example is the proof.** One program, one environment, two
    stacks: `bend-ml-tensor-array@0.1.14.0` computes a 2x2 product
    (`[12, 12, 12, 12]`) and `bendtorch-core@0.1.0.0` builds a tensor
    of four words. Both come from the lock.
  - **The ecosystem's tensors do not mix, and the tool says so.** A
    Bend type belongs to the package that declares it, so
    `bend-ml-tensor` and `bend-ml-tensor-array` are two different
    `Mat`, and so are the `G` of `bend-ml-autograd` and of
    `bend-ml-tensor-array`. `bendenv` reports every type two packages
    of the closure declare. The consequence: **the flat tensor library
    has no autodiff behind it** — `bend-ml-autograd@0.1.1.0` is written
    against the list-based `bend-ml-tensor@0.1.0.0`. That is the gap
    the deep-learning half has to close.
  - **The versions skew too.** `bend-ml-autograd@0.1.1.0` imports
    `bend-ml-nat-lemmas@0.1.0.0` while this repository asks for
    `0.1.1.0`; both are in the lock, and the tool says so. Not a bug:
    a Bend source names its dependencies exactly, so two versions can
    live side by side.
  - **The publish path is verified.** `bendenv hash <file.bend>`
    computes the hash a package would publish under, and on
    `aaaxn/bendtorch`'s checkout it gives
    `0x1689e5deb278c16abd3bd45eac101ef3` — the hash the hub holds for
    `bendtorch-core@0.1.0.0`, over the same 196 files. So the file
    set, the paths, the digests and the hash are the compiler's, byte
    for byte.
- **The datasets come from HuggingFace (2026-10-21).** Two new packages:
  `mlbend-hf` (a HuggingFace client: the dataset page, the file tree, a
  file's bytes, and the rows server's JSON rows) and `mlbend-datasets`
  (the datasets of scikit-learn, fetched at run time). The iris dataset
  comes from the file the dataset's own repository holds, which holds the
  same numbers scikit-learn ships: 150 rows of four features and the class
  of each, as a `Mat<150n, 4n>` and a list of the labels. Nothing but
  Bend: `bend-kit-http` for the HTTP, `bend-kit-json` for the JSON, and a
  parser of my own for the rows.
  - **The shape of the code is Bend's, not mine.** The checker will not
    let a match scrutinize a computed value, so every helper that
    unwraps a `Maybe` takes it as a parameter and matches on that, and a
    caller gets one call each. A def must also come before the defs that
    use it, which is a rule I broke often enough to write a sorter for.
  - **The toolchain is up.** `clang` 22 (the Fedora RPMs, unpacked into
    `~/opt/llvm-tree`, no root) and a native `bend` 2.0.37 at
    `~/.bend/bin/bend` (a compiled bun binary; a build is 0.8 s). Without
    clang the bend compiler cannot build anything.
- **The ecosystem's other package manager does not compile (2026-10-21).**
  `ezx` is on the hub: "ez, the package manager for Bend 2", by
  noah-emp, v1.5.0.0, 74 files. Its manifest is `ez.toml`, a ledger of
  every dependency with its hash and its origin (a hub name or a git
  commit with a NAR hash), it vendors into `.ez/lib`, and it pins tools.
  It does not compile against bend 2.0.37: `emerging-ezhttp` declares
  `Body.Text{text: String}` and Base's `Event` declares
  `Event.Text{text: String}`, and a program that imports both has two
  `Text` constructors in scope. `bendenv lock` now says so before you
  try:
  `Text: 0xf1c957a470368870a6d1d62a8c0cbe32, bend2/base.bend, ezx`.
  That is the second time the collision report has earned its place: Base
  is not on the hub and it moves, so a constructor it gains can break a
  package published before it.
  - **ezx pins its dependencies by hash, not by name.** All five of them.
    The resolver follows those now.
- **The tensors and the autodiff are bend-ml's and bendtorch's (2026-10-21).**
  Two packages of our own, `mlbend-nn` and `mlbend-torch`, re-implemented
  what bend-ml and bendtorch already provide, and they are gone. The
  examples use the libraries directly: the forward pass is `AG.linear`,
  the loss is `AG.ce_loss`, the gradient of the loss is `AG.ce_grad`, the
  backward of the layer is `AG.linear_bwd`, the step is `AG.sgd`, and on
  the other side the tape is `Backward.leaf`, `Backward.linear`,
  `Backward.cross_entropy`, `Backward.backward` and `Sgd.step`.
  - What this repository adds is the classic-ML surface around them:
    the metrics, the datasets, and the estimators that come next.
  - The logistic example over the online iris dataset loses 1.0986 to
    1.0672 in three steps. The learning rate is 0.01 because the
    features are not standardised: at 0.5 the loss *rises* (1.099 to
    1.537 to 6.88), which is the step overshooting and not a wrong
    gradient. `mlbend-preprocess`, which standardises, is what makes a
    larger rate sane.
  - The bendtorch path compiles and runs -- the data, the weights and
    the bias are built, the leaves go on the tape, the loss reads back --
    and the `linear` node still refuses the operands (error 106, an inner
    dimension mismatch). The shape convention of the weights (PyTorch's
    `[out, in]` or the mathematical `[in, out]`) and the rank of the
    bias are not settled yet; bendtorch's own MNIST demo is the
    reference.
- **The data (2026-10-20).** iris (150 rows, 4 features) and breast cancer
  (569 rows, 30 features) are in `mlbend-datasets/data/`, taken from
  scikit-learn's copies (which come from UCI). A hub package is one file, so
  the data lives with the program that uses it, not in the package: the loaders
  take a path.

## The 64x64 build's memory wall (2026-10-30)

`bend -o examples/diffusion/flowers_flow/main.bend` does not finish. On a 15 GB
machine it reached **9.3 GB RSS at 29 s** and was still climbing when a 15-minute
timeout killed it; the desktop went into swap and froze twice.

Measured with a cgroup (`MemoryMax=10G`, `MemorySwapMax=0`) and a 1 s RSS
sampler, bisecting the file by prefix:

| prefix | result |
|---|---|
| model only (up to the data section) | 0.6 s, builds |
| model + data (512 rows, 3 blocks) | **4.3 GB peak**, 7 s |
| + `cfg`, `mse`, `init_params`, `load_p` | past 6 GB, OOM-killed |
| + the training step | past 8 GB, OOM-killed |

The control is `examples/diffusion/vit/main.bend`, the same architecture at the
same 512 rows: it builds in **82 s under 8 GB**, into a 7.8 MB binary. So the
shape is buildable on this machine and ours is heavier by more than 2x, with the
training step's instantiation the largest single term.

`ulimit -v` is not a usable guard: Bun reserves address space, so a 4 GB cap
aborts the compiler at 2.3 GB RSS and the abort looks like a program bug. A
cgroup with swap disabled is the guard that works; `scripts/bend-guard.sh` wraps
any command in one (`BEND_MEM`, default 6G) and was verified to kill a 1 GB
overflow while the host stayed up.

Nothing was trained. The data export, the typecheck verdict, the example source
and `reference/flowers_report.py` all predate the wall and are unaffected.

### After the config split, and the guard (2026-10-30, later)

The example now takes its shapes from `config.bend`, the data is one grayscale
byte per pixel (`reference/flowers_export.py`, sha256 `6b9c4c66…`), and every
build runs under `scripts/bend-guard.sh`. The wall did not move with the model:

| build | result |
|---|---|
| `tiny` (1 image, 64 wide, 1 block), full program | **past 7.5 GB in 11 s**, killed |
| `tiny`, training only (sampler removed from the file) | past 7.5 GB in 10 s, killed |
| `tiny`, model + data + the sampler-input builders | 7.0–7.5 GB, 13 s, builds |
| `tiny` via the interpreter (`bend file.bend`, no `-o`) | past 4 GB, killed |
| ViT control, 512 rows, 3 blocks | **82 s under 8 GB**, 7.8 MB binary |

So shrinking the model 8x did not shrink the compile: the cost tracks how many
large recursive builders sit in one program, not the dimensions. The 4.3 GB
figure above is the pre-split file, whose model+data prefix stopped before the
sampler-input builders; adding those is what takes it to 7 GB at one block.

The next experiment is therefore structural, not numerical: **one program per
phase**, training and sampling built separately, each with only the builders it
uses. The ViT example proves the architecture fits in 8 GB when the program is
shaped that way.

### The wall was a three-value match (2026-10-30, found)

`tok_go`'s state machine matched three values at once:

```bend
match img row col:
  case 8n _ _:      ...
  case _ 64n _:     ...
  case _ _ 64n:     ...
  case _ _ _:       ...
```

That one shape costs **4.8 GB** of codegen. The same function with `match img
col:` (two values, three cases, same behaviour, `row` still a parameter) costs
**6 MB**. Measured on the same file with a `main` that prints `hi`, in a cgroup:

| build | peak |
|---|---|
| model + data, `match img row col` | 4.8 GB, 7 s |
| model + data, `match img col` | 6 MB, 1 s |
| full program, three-value match | past 9.5 GB, killed |
| full program, two-value match | **926 MB, 19 s** |

The cost is in the number of values a `match` scrutinises, not in the model
depth (1 and 3 blocks cost the same), not in the image size (32x32 dies like
64x64), not in the fuel (a runtime-equal fuel changes nothing), and not in the
feature builder (~400 MB of the 4.8).

With the two-value match the flow trains and samples:

```
medium (2 images, 128 wide, 1 block), 2000 steps, 32 Euler
  loss 1.316 -> 0.328
  samples  mean -0.128  std 0.363   against the data's -0.204 / 0.453
           8136 of 8192 in [-1, 1]
  legibility 0.419 (random baseline 0.048)
```

`legibility` is the best absolute correlation of a sample with any training
flower: 0.419 is a blurred flower, not noise. The run takes 2m03s on 28 cores.

### The 8-image run (2026-10-30)

`make flow64 PRESET=full` (8 images per step, 128 wide, one block, 2000 steps,
32 Euler) builds at 926 MB in 19 s and runs in 12m on 28 cores:

```
loss 1.369 -> 0.203 (min 0.185)
samples  mean -0.165  std 0.355   against the data's -0.204 / 0.453
         32466 of 32768 in [-1, 1]
legibility 0.344 (worst 0.233)    random baseline 0.049
```

Note the two runs disagree on the legibility proxy in the direction the loss
does not: the 2-image run reaches 0.419 with a final loss of 0.328, the 8-image
run 0.344 with 0.203. More images per step gives the better loss and the less
memorised samples, which is what a legibility proxy built on the training set
should do. Neither is a quality measurement beyond "these are blurred flowers".

### The 256x256 attempt is void (2026-10-30, corrected the same hour)

`PRESET=hi` builds in 940 MB / 18 s and ran 2000 steps in 2m33, but the run
does not measure a 256x256 model. The token builders advance on the literal
`64n`:

```bend
match img col:
  case _ 64n:   # the row is full
```

A pattern cannot be `TK()` (patterns are constructors and literals), so the row
length is baked into the builder, and at RES=256 the builder takes 64 pixels per
row and 64 rows per image: a quarter of each row, a quarter of the image. The
sample printer is hardcoded the same way, which is why the block came back as
256 lines of 64 numbers instead of 256 of 256.

The legibility 0.060 and the std 1.02 in the commit before this one are therefore
about a miscut sample block, not about 256x256. The build number (940 MB) is
real and is the useful part: resolution does not move the compile.

The fix for a real 256 preset is a builder that never matches a resolution: count
down from `TK()` and match only `0n`, and print with `TK()`.

### Attention and depth at 64x64 (2026-10-31)

Three runs, same budget (2000 steps, 2 images per step, 128 wide, 32 Euler,
28 cores), all on the 512-image grayscale export:

| model | attention | final loss | legibility | wall |
|---|---|---|---|---|
| 1 block | causal | 0.328 | 0.419 | 2m03 |
| 1 block | full | 0.328 | 0.427 | 4m30 |
| 3 blocks | causal | 0.325 | **0.450** | 17m02 |
| 3 blocks | full | **0.316** | 0.418 | 11m22 |

Full attention costs 2.2x the time and buys 0.008 legibility at one block: at 64
tokens the causal restriction was not what limited the model, even though it is
the wrong layer for an image (row 40 cannot see rows 41..63). Depth is the
lever: two more blocks buy 0.031 for 8x the time.

At three blocks full attention gives the best loss of the four (0.316) and the
lowest legibility of the pair (0.418 against 0.450): the same inversion the
2-image and 8-image runs showed, and the reason a training-set legibility proxy
cannot rank models. The wall times are machine variance, not the layer (the
11m22 full run and the 17m02 causal one are the same program shape).

The full-attention run imports the local `feat/full-attention` branch of
BendTorch (`examples/diffusion/flowers_flow/full.bend` points at
`../../../../bendtorch/torch/`), so it exercises the layer before the PR lands.

### The data is ordered by class, so a contiguous holdout is biased (2026-10-31)

`train-00000-of-00001-12de94e121bdbead.parquet` is grouped by label: the first
512 images are 12 classes (0..11), and the last 12 images are all class 11. A
holdout taken as "the last N" is therefore one class, and the training split
keeps only 9 of that class in its first 500.

The 500/12 split still measures *unseen images of a seen class*, which is what
the sample question needs, but it is not a per-class holdout and the number must
not be read as one. A proper split takes one image per class: a re-export that
writes the 500 training images and the 12 held-out ones as two pinned files.

### What the model actually learned (2026-10-31)

The 500/12 run, three blocks, causal, 2000 steps:

```
final loss 0.2625
legibility  trained 0.529 (min 0.525)   held out 0.227 (min 0.212)
            random baseline on the held-out set 0.032
            gap +0.301
```

Read the three numbers together. The samples resemble unseen flowers at 0.227
against a 0.032 baseline, so the model learned something transferable. They
resemble the training flowers at 0.529, so **more than half of the training-set
legibility is memorisation**. Every "0.450" in the table above is therefore an
upper bound on quality, not an estimate of it; the honest figure for unseen
images is 0.227.

The practical consequence is that 512 images is the binding constraint, not the
step count: longer training on the same 512 would raise 0.529 and leave 0.227
roughly where it is. The next lever is data (a larger export, or augmentation),
not more blocks, more steps or a different attention.

Caveats recorded with the number: the holdout is one class (the parquet is
grouped by label), and `final_loss` is the last batch's loss, not a held-out
loss.

### Legibility is a fraction of a ceiling, not a number (2026-10-31)

The proxy is "the best absolute correlation of a sample with any training
flower", so it depends on **how many images the reference set holds** and on what
a *real* image scores in the same comparison. Measured on the 3,874/102 split:

```
real held-out flowers vs the training set   0.562   <- the ceiling
noise                     vs the training set   0.055
the 512-trained model's samples, held out       0.414   = 73% of the ceiling
the same samples, against the 512 it trained on 0.450
```

So the earlier "held out 0.227, gap +0.301" was measured against **12** images,
one class, and is not comparable with 0.414 against **102**. The samples were
never as bad as that number suggested: on unseen classes they reach 73% of what a
real unseen flower scores.

Rules that follow, and are now in the reporter:

- report the **ceiling** beside the sample score, and read the sample as a
  fraction of it;
- never compare two legibility numbers taken against reference sets of different
  sizes;
- the random baseline stays as the floor (0.046–0.055), since it is the other end
  of the same scale.

### The corpus run, 3,874 images (2026-10-31)

Exported from the pinned parquet, evenly across classes, by
`reference/flowers_export.py --split`: 40 training and 1 held-out image per
class, 64x64 grayscale, all 102 classes.

| file | images | bytes | sha256 |
|---|---|---|---|
| `flowers64-train-gray.u8` | 3,874 | 15,867,904 | `1ff86747f9b070c3ed7b2058dd0c1f88317dfea931ed883379513f121385566e` |
| `flowers64-hold-gray.u8` | 102 | 417,792 | `f08730fe6730aacf440526420dfd645cd78f2ed1ef3fa82dacb1d90f2b978cf8` |

`make flow64 PRESET=corpus` (3 blocks, 2 images per step, 6,000 steps, 32 Euler)
builds at 926 MB and runs in 47 minutes. Loss 0.289 at the last step.

```
legibility  trained 0.536   held out 0.490   gap +0.046
ceiling     real held-out flowers vs the training set 0.562  -> samples reach 87%
floor       noise vs the training set 0.046
```

Against the 512-image model (73% of the same ceiling), the corpus moves unseen
flowers up 14 points and costs 0.046 of memorisation. The corpus was a
constraint; the remaining 13% is not answered by more of the same data.

### The proof shape the checker accepts (2026-10-31)

A law whose return type calls a recursive function does not reduce its branch
goal when the recursion is made inside a two-list match:

```
law accounting:
  {Nat.add(right(ys, ps), wrong(ys, ps)) == walked(ys, ps) : Nat}
```

`case Con{y, yt} Con{p, pt}:` leaves the goal at `right(y <> yt, ps)`, while the
recursive call returns the statement over `yt, pt`; the checker will not rewrite
one into the other, and six other shapes (a record threaded through the walk, an
accumulator induction, `+` binders, a `let` for the Bool) each failed at a
different point.

The shape that works is `tensor-array`'s, at `main.bend:1943-1980` in the
installed package: the helper (`ASet.node_t`) is defined **before** the recursion
(`ASet.facts`), takes the subtree's fact as a **parameter**, and states its
return type over the **constructor** (`ASet.Facts(T, ANode{xs, ys}, ...)`), so
the branch body is a call whose type already is the goal. Applied here:

```
def split_pair(... , hf: {Nat.add(right(yt, pt), wrong(yt, pt)) == walked(yt, pt)}) ->
  {Nat.add(right(Con{y, yt}, Con{p, pt}), wrong(...)) == walked(...)}

def split_ok(+ys, +ps) -> {Nat.add(right(ys, ps), wrong(ys, ps)) == walked(ys, ps)}:
  match ys ps:
    case Con{y, yt} Con{p, pt}:
      split_pair(y, p, yt, pt, Nat.is_eq(y, p), split_ok(yt, pt))
    case Nil{} _:
      {==}
    case Con{y, yt} Nil{}:
      {==}
```

The `_ _` base case does not refine `ps`, so the two lists need their three
cases written out. The same template carries `law rows_labels` in
`mlbend-datasets`: `rows_break` is defined before `rows_ok`, the accumulator's
invariant arrives as `h`, and `rows_step` is a closed Nat lemma over
`length_append`.

`law rows_labels` is type-checked but not kernel-certified: `mlbend-datasets`
holds the HuggingFace socket bindings, and the verdict refuses a book with
foreign code (314 definitions listed, before and after the law). It is the
trust base, not the proof, and `datasets/README.md` says so.

### cifar-10: the 3072-output DDPM (2026-10-31)

`examples/cifar/main.bend` is the digits skeleton at CIFAR shapes, and
`reference/test_cifar.py` is its NumPy twin.

The data is `arwics/cifar10` at revision `f44619ab`, `train.csv`, 54,902,548
bytes, sha256
`80f3ca81e56946a0eabc65f68b69558b4fdc741e1aafb0d9f552fcee768b3161`: 5,000 rows of
3,072 pixels (0..255, channel-height-width) with the label last. The first 256
rows are the training set, the pixels scaled by 255.

`n=256`, `hidden=128`, `inwidth=3080`, `steps=40`, `samples=8`, the 64-step
linear schedule, full-batch AdamW, the ancestral loop and DDIM.

| measured | value |
|---|---|
| build | 50.8 s |
| run | 65.4 s |
| twin | 5.4 s |
| fetch | 0.069 s |
| `first_loss` | 1.00143 vs 1.00145 (-2.518e-05) |
| `data_mean` | 0.474855 vs 0.474855 (1.689e-09) |

121 s against the 410 s estimate the issue sized from the probe, so the config
stayed where it was; the run's wall time in the manifest and `RESULTS.md` is
this one. `final_loss` and the sample statistics are report mode: 40 steps is
a pipeline, not a trained model. The legibility report reads 0.071 against
random images' 0.055.

Two findings came out of the gates, not out of reading:

- **`drop` counts from the right, and the issue's `1n` was wrong.** With
  `csv_of(..., False{}, 1n)` the label is the second-to-last column and one
  pixel column is dropped, so the rows hold 3,071 features and the data mean
  reads 0.47471285. `0n` is the label-last call the file's shape wants; it
  reads 0.47485462 and the 1e-5 gate passes. The issue text says drop=1 takes
  the label off the end; it does not.
- **The data mean is a sum-order number.** The example walks the pixels with one
  float32 running sum; `numpy.mean` adds pairwise, and over 786,432 values the
  two orders differ by 9.6e-5, ten times the gate. The twin therefore mirrors
  the running sum and prints the exact mean beside it; the tolerance is
  unchanged.

### The flat cifar-10 loss is the schedule, not the step (2026-11-01)

The task trains 40 steps and its loss barely moves (`1.0014539` after the first
update, `1.0163207` at the end), which reads as a step that does nothing. It is
not: the same program, with the noise level held fixed, trains.

`bench/cifar_learning/main.bend` steps the example's own model and its own
`Train.step`, with two schedules and three learning rates. Bend 2.0.38, the
cached data, one run each:

| run | steps | lr | at step 50 | last |
|---|---:|---:|---:|---:|
| A. t = 1..40 cycling (the example) | 600 | 1e-2 | 1.3992742 | 1.0026302 |
| B. fixed t = 32 | 600 | 1e-2 | 0.9728233 | 0.7803922 |
| C1. fixed t = 32 | 150 | 1e-3 | 0.8405294 | **0.5791386** |
| C2. fixed t = 32 | 150 | 1e-1 | 1.0839473 | 0.9990001 |
| D. fixed t = 32 | 600 | 1e-3 | 0.8405294 | **0.5286835** |
| E. t = 1..40 cycling | 600 | 1e-3 | 1.0016015 | 1.0006951 |

Three things follow.

- **The step works.** At t = 32 (`x_t = 0.7 x0 + 0.7 eps`) the loss falls from
  0.841 at step 50 to 0.529 at step 600, starting near 1.0 (1.0015 after the
  first update of the 1e-2 run). Gradients reach the weights, the optimizer
  updates them, and the input carries the target's information: a misaligned
  noise pair would hold the loss at 1.0, and it does not.
- **The schedule is what does not.** Cycling t = 1..40 visits each noise level
  15 times in 600 steps, and the loss stays at 1.0007, better only than the
  1e-2 cycle (which spikes to 1.399 and settles back to 1.003). One gradient
  step per level in sequence, each pulling a different way, leaves the weights
  where they started.
- **The example's lr is high for its budget.** At step 50 the 1e-3 runs are at
  0.841 where the 1e-2 runs are at 0.973 (fixed level) and 1.399 (cycle): the
  1e-2 step overshoots for the first tens of steps. The example is a 1e-2 run,
  so its printed losses carry that overshoot.

`final_loss` is report mode because 40 steps is a pipeline; that stays true. What
this entry adds is that the number is not a measurement of whether the model
learns, and that a task wanting to show learning needs a repeating level and a
1e-3-scale lr, not 40 single visits. Recorded as ISSUE-036 in the local ledger.

### The device lane trains the CIFAR step, 1.4e-3 from the CPU lane (2026-11-01)

The same probe on BendTorch's device lane: `bench/cifar_learning_gpu/main.bend`
keeps the example's parameter types and swaps the layer values for
`bendtorch-gpu`'s `LinearFirstF`/`LinearF`/`SiLU` and its `MSE`. Fixed
t = 32, lr 1e-3, 600 steps, the same init and the same inputs:

| step | CPU lane (`torch/main.bend`) | device lane, CPU threads | device lane, RTX 5060 |
|---:|---:|---:|---:|
| 100 | 0.64049715 | 0.64049715 | 0.64050174 |
| 200 | 0.5624825 | 0.5624825 | 0.5634144 |
| 300 | 0.5463061 | 0.5463061 | 0.5547442 |
| 400 | 0.53720737 | 0.53720737 | 0.53706175 |
| 500 | 0.5315328 | 0.5315328 | 0.53129405 |
| 600 | 0.5286835 | 0.5286835 | 0.52727836 |

Two things, one expected and one worth writing down.

- **The layer swap is exact on the CPU threads** — every printed loss is the
  CPU lane's to the last digit — so `bendtorch-gpu` and `torch/main.bend` are
  interchangeable as a training model, not only per layer.
- **On the GPU the curve tracks and does not match**: 0.6405 against 0.6405 at
  step 100, 0.5273 against 0.5287 at 600, a 1.4e-3 gap that compounds. This is
  the documented exp-ulp policy, not a defect: `SiLU` is `x/(1+exp(-x))` and
  the device's `exp` is a device function; `demo/gpu_layers_test.bend` already
  prints 176128 ulps for its SiLU case, and 600 steps of 807,168 weights carry
  that into the loss. A task that runs on the device lane therefore needs a
  measured tolerance, not bit equality.

**The device lane is not faster at this size.** 600 steps took 101.4 s on the
CPU lane and 136.7 s on the RTX 5060 (1.35x slower; the forward is 0.2 GFLOP a
step, and 600 steps of bangs cost more in launches than they save). That is the
same shape as bend-ml#23's table: at CIFAR scale with batch 256, the device
buys nothing until the work per step is much larger.

## 2026-11-04 (late) — #29's law is in, and the lemma under it

- **BendTorch `a0ecfdd`** (`test/im2col-ks`, pushed): `conv_roundtrip_ks`, the
  im2col/col2im round trip at `s = k` and `p = 0`, proved and `--verdict` green;
  `make laws` green on that tree (36 laws). The numbers did not move — `k = 1`,
  `k = s = 2`, `k = s = 4`, `k = s = 3` (6x6) are all `0.000e+00`, rerun from
  `reference/im2col_check.py` after the proof.
- **The lemma beside `divmod_one`:** `divmod_go_spec` (`a = n + d·b + r` and
  `b = m + r + 1` at every step, so `a = d·b + r` at the end) and
  `divmod_spec`. The statement had been instrumented over 41 `(a,b)` pairs and
  860 steps first, so the induction was not guessed.
- **What had really blocked it — two things, both mechanical:** the ordering
  rewrite is `NL.add_succ` (`1 + (np + X) = np + (1 + X)`), and a proof used
  twice in one branch needs `+e`/`+f` on its parameters or the kernel says
  "consumed more than once". ISSUE-054 is closed with that.
- **What the decode needed:** each level of `i = (ch·k + ky)·k + kx` is a block
  count plus a rest (`go_count`, `go_blocks`, `div_blocks` generalised to give
  both halves), the index split (`split_idx`), and the room `k·k` leaves the
  inner cell (`radix_bound`: `k·k = 1 + ((ky·k + kx) + (k·a + b))`). The bounds
  are hypotheses, `k = 1 + ky + a` and `k = 1 + kx + b`, the way `gqa_head`
  writes one: Bend has no order predicate to assume, and a decode genuinely
  needs them.
- **The two questions on #29 are answered by the shape of what landed:** the law
  is one law over `k` with `s = k` in the statement (not a `k = 2` statement
  generalised), and the decode is a set of `def`s beside `divmod_one`, not a
  second law (the law is the round trip).
- **Left:** `s ≠ k` and `p > 0` are not stated, and Conv2d's adjoint (that
  `col2im` is the transpose of the gather) is the next piece of #29.

## 2026-11-04 (later) — the conv round trip at the geometry the layers actually use

- **BendTorch `a2732c7`** (`test/im2col-ks`): `conv_roundtrip_window` — for
  every kernel, stride and padding, slot `(ch, ky, kx)` of output position
  `(oy, ox)` is image cell `(oy·s + ky − p, ox·s + kx − p)`, channel `ch`. The
  decode does not mention `s` or `p` at all, so it is one subtraction lemma
  (`(p + t) − p = t`) away from `conv_roundtrip_ks`, which is now *proved as an
  instance* of it (`s = k`, `p = 0`) — the subsumption is kernel-checked, not a
  comment.
- **This is the conv the UNet runs**: `k = 3, s = 2, p = 1`. The numbers were
  rebuilt and rerun, not carried: `reference/conv2d_check.py` gives `0.000e+00`
  on y, dx, dW and db for all three shapes, `c1`/`c2` being `k = 3, p = 1, s = 2`.
- **`make laws` green on that tree, 37 laws.**
- **The adjoint (#15) is a project, not an afternoon:** `col2im` accumulates
  into an array by index and the checker cannot follow that, so the law must be
  stated over `spec.bend`, and `spec.bend` has dots and matrix products over
  whole lists but no indexed access (`nth`/`set_at`). For `s = k` the reindexing
  is a bijection the decode already gives; for overlapping windows it is a fiber
  sum, which needs `Nat` equality reasoning the codebase does not have. Recorded
  in `docs/limitations.md` and BendTorch `NOTES.md`.

## 2026-11-05 — our own debt, taken in order: the runner pin, the ViT levels, and the two examples

The open `issues-hit` entries that are ours, and what each turned out to need.

- **ISSUE-042, fixed.** A generated dataset had no way to be pinned, so `flowers-flow`'s export was hashed inside the
  *parse*, after 19.6 minutes of training. The pin now lives in the task (`dataset["pin"]: {roots, files}`),
  `check_pins` enforces it, and `run_bend` calls it before the build; `_flowers_paths()` calls the same function so the
  pre-run check and the parse cannot drift. `--check-dataset TASK` runs exactly that check and exits — `flowers-flow:
  2 pinned file(s) ok` on the real export, and a one-byte-flipped copy in a temporary root is refused with both
  digests printed.
- **ISSUE-040, still open, and deeper than the ledger said.** `ab_img`/`te_img` reverse lists that `ab_rev`/`te_rev`
  build ascending, and the ledger called that a permutation of which image draws which level — "the pixels, the
  coefficients and the embedding stay consistent within an image". **Not quite.** Reversing a 128-value row also
  swaps each pixel's `(a, b)` pair, and `twin_vit`'s token order was derived from the old, reversed rows. Dropping the
  two `List.reverse`s and setting `levels_of(s) = t_of(s, i)` takes the twin's step-0 loss to 1.0093014 against Bend's
  1.00921 — a 9.2e-5 gap, where the pre-fix pair matched to 6.3e-9. So the fix needs the twin's token order re-derived
  from the corrected rows (and its own `tokens_of` checked pair by pair) before either side is re-recorded; the
  experiment run and `vit_results.py` then have to be redone. Reverted to the green state rather than shipped at
  9.2e-5, with the measurement above as the starting point.
- **ISSUE-038, accepted with the decision written down.** The target's noise costs one `fill_gauss` now (29 → 4-5 ms);
  the input's path needs a *list* in raster order, which a fill cannot produce, so it stays as it is until a
  measurement says the list is avoidable.
- **ISSUE-011 closed** (`FullAttention` in v1.3.0) and **ISSUE-026 narrowed**: of the three layers a TEM needs, RoPE2d
  is PR #33 and Tile is PR #34; what is left is `LayerNormMod` and the gated residual.


## 2026-11-05 — two probes, and what they said (040 pinned; 044 localised)

- **ISSUE-040 is solved on paper and blocked on a re-record.** `reference/probe_vit_tokens.bend` prints the example's
  `step_in(0, synthetic)` (1024 x 20 raw words) so the token order can be *read*. Decoded: row 0 is image 0's pixels
  with level `t_of(0, 63)`'s coefficients and its `temb`, no pair swap. So the `List.reverse` in `ab_img`/`te_img`
  corrects three things at once — the image order, the `(a, b)` pair order, and the 8-value `temb` block order. The fix
  is to drop both reverses, cons `(sqrt(abar), sqrt(1-abar))` in `ab64_rev`, and reverse each `temb_of` block; the probe
  then matches the twin's reconstruction on all 1024 rows to the last float digit. What is not done is the recorded run:
  a direct `bend examples/diffusion/vit/main.bend` dies with `machine stack overflow`, so it must go through
  `BEND_MEM=9G scripts/bend-guard.sh` (or `make experiment`) and `reference/vit_results.py` to write `run.json`.
- **ISSUE-044 is localised, not solved.** The images -> rows -> cells rewrite (fuel first, because Bend needs one
  shrinking argument) compiles, and `test_flow64.py` says `ok input` but `FAIL forward 0.568` — the first two tokens
  agree and the rest do not, which points at rows 64..127 (the per-image row reset). The next step is the same
  instrument: print the example's `inp` at rows 64/65 and compare with `tokens_of`'s, rather than reading a forward
  difference. Both examples are back to their green state.


### ISSUE-040 fixed: the reverse was correcting three things

`reference/probe_vit_tokens.bend` read the token order instead of inferring it: row 0 was image 0's pixels with level
`t_of(0,63)`'s coefficients and its `temb`, no pair swap. So the `List.reverse` in `ab_img`/`te_img` was correcting the
image order **and** the `(a,b)` pair order **and** the 8-value `temb` block order. The fix does all three at the source
(drop both reverses, cons `(sqrt(abar), sqrt(1-abar))`, reverse each `temb_of` block) and `levels_of(s) = t_of(s, i)`.

Re-recorded through the guard (`BEND_MEM=9G scripts/bend-guard.sh bend -o …`, then the binary, then
`reference/vit_results.py`): `first loss: twin 1.0093014 bend 1.0093014 delta 2.40e-08` (tol 1e-5), forward 1.19e-07,
ancestral 4.77e-07, ddim 6.38e-06, eta=0 invariance 0, legibility **0.795** (gate 0.75). PASS. A plain `bend` run of
the example dies with `machine stack overflow`; that is the guard's reason for existing.

### ISSUE-044 fixed: the boundary ate the second image's last feature block

`reference/probe_flow_tokens.bend` printed 10224 values against the twin's 10240 — one 16-value `feats` block, with the
drift at row 64. The cause was the image transition: after a row's cells the loop set `col` back to `PX()` and consumed
the *next row's* cells before taking the transition, so the second image ran out of cells one row early. A simulation of
the control flow gave `B*TK` appends for `(TK,PX,B) = (64,64,2), (4,3,2), (64,64,1), (8,5,3)` once the transition moved
into the row-append step, which is what the code now does (both `tok_go` and `stok_go`, fuel first, per-image level,
`tokens_of` reading `k % TK`).

Verified: the probe prints 10240 values matching `tokens_of` to `5.96e-08` with no row over tolerance; `test_flow64.py`
**PASS** (forward `2.98e-07`, euler `3.58e-07`; it failed at `0.568` before); the 6,000-step record passed —
`legibility_heldout 0.484633` vs the reference's `0.489027` (delta `-0.0044`, tolerance `0.05`), `final_loss 0.291029`,
`params 413440` exact. `results/latest/flowers-flow.json` is the new record.


## 2026-11-05 — A1: the 2D flow's missing gate

The 2D rectified flow (`examples/diffusion/flow_matching`) was the one example whose only evidence was an end-to-end
number; its own README said the frozen probe and the NumPy twin were still owed. They are `reference/probe_flow2d.bend`
and `reference/twin_flow2d.py` now, gated by `reference/test_flow2d.py` (six gates: input rows, one forward step at
`t = 0.5`, one Euler step at `t = 0`, and the 8/16/32-step states), all under `4e-7` against `1e-5`, on the probe's own
`Layer.dump` so neither side's initialisation is trusted.

Two things it taught while being built. **`fwd_v` is not the velocity**: the example's `fwd_v` flattens the forward's
output and returns `x + dt*v` through `euler_x_go`, so the gate compares a *step*, not the raw field — the twin's first
version compared the velocity and was off by 2.9. **The Euler level is `i/32`**, so `k` steps have to be one call:
restarting at 0 re-samples `t = 0`, which is why an `euler 8` built as `1 + 7` was off by 2.2e-3 while `euler 32` was
right at 3.6e-7.

The plateau is now measurable rather than arguable: the data's zero-predictor floor is **1.4665** (its own moons and
noise), the run goes **1.4768 → 0.8360** with the last 100 at **0.8859**, and the design probe plateaus at **0.8662**.
So the model learns about 40% of the way to zero and stops; whether that is the setup (lr, width, steps) or the method
is the next experiment, and it now has a gate to keep the forward honest while the setup changes.

## 2026-11-05 — the UNet's second level: 64 -> 32 -> 16 -> 32 -> 64

`examples/diffusion/unet/main.bend` now carries a real two-level U (four `Conv2d`, four `GroupNorm`, two `up2` upsamples,
two additive skips) instead of one down/up pair. The level's own gate is `reference/test_unet.py`, extended to the whole
forward: first eight cells of `y`, `z` and `out`, each **5.96e-08** against `1e-6`, plus the can-fail (a cell moved by
0.5 is rejected) and the `up2` adjoint.

**The trap, paid once.** A conv's `Fwd` state type is the **im2col matrix**, not the output image. `conv4` was written
with `MID()` and the checker printed

    expected : T.Fwd<T.Lin<18n, 2n>, TA.Mat<1024n, 2n>, TA.Mat<1024n, 2n>>
    observed : T.Fwd<T.Lin<18n, 2n>, TA.Mat<1024n, 2n>, TA.Mat<1024n, 18n>>

`1024 x 18` is output positions by `c*k*k`, i.e. `CST1()`; the 16x16 stage is `CST3()` (`256 x 18`). A second cost was
structural, not a bug: the 32x32 stage needs `y` twice, and a `Mat` is linear, so `T.Mat.dup` hands both copies to
`mid_pair`, the same pattern as the input's own skip.

**Whole-plane PyTorch, not eight cells.** `--dump` prints `y_all`/`z_all`/`out_all` (2,048 cells per intermediate, 8,192
for `out`), and `reference/compare_unet_torch.py` rebuilds the same deterministic weights and forward in torch. Measured:
`y` 1.19e-06, `z` 1.19e-06, `out` 7.63e-06, with Bend-vs-NumPy and torch-vs-NumPy the same order (9.54e-07 on `y`/`z`).
The gate is combined, `2e-6 + 1e-6*|value|` per cell, because the second skip adds the input ramp and `out` reaches
+-82, where one float32 ulp is already 7.63e-06; no cell exceeds a third of its allowance. Record: `run.json`,
`level.svg`, `features.svg`, `stats.svg` under `results/diffusion-unet/`, written by `reference/unet_results.py`; the
write-up is `examples/diffusion/unet/RESULTS.md`.

`make check` passes with the extended twin (it globs `reference/test_*.py`).

## 2026-11-05 — the flow's "width win" was a batch-size bug, and the torch comparison closes

**The 0.4318 was not a width result.** Changing the 2D flow's width was done by replacing lines that were exactly
`  128n`, which also hit `def n() -> Nat:` — the batch size. Those runs trained a 256-row batch against a 128-point
dataset, and `at()` returns `0.0` past the end, so half of every target was zero. Kept as
`variants/zeropad-artifact.json` so the mistake is on the record. With `n()` restored, the same settings read:
baseline **0.8360** / last 100 **0.8859**, lr 1e-3 0.8412, 12,000 steps 0.8630, 256 wide 0.8471, 256 wide + 12,000
0.8614 — **no setting beats the baseline**, and 256 wide is slightly worse at both step counts. The design probe's
plateau (0.8662) and these runs agree.

**ISSUE-060 closed: three reference bugs, not a convention.** `compare_flow2d.py` now agrees with Bend — first loss
**1.476769 vs 1.476769 (8.97e-08)**, final 0.835969 vs 0.846537, last 100 0.885889 vs 0.893301, sample means within
2.3e-02. The corrections, each measured: `moons_norm()` must interleave the moons (the example's `moons()` alternates
`upper0, lower0, ...` and `norm` reads consecutive pairs; concatenating moved the first loss by 0.05); the example's
`do_step(s, …)` draws `noise_of(s, 256)` **per step**, not one cloud reused; and the init scale is `1/sqrt(cols - j)`
per column, not `1/sqrt(cols)` (the example's `row_vals` divides by the remaining column count), worth 0.03.
The printed-loss convention was never wrong: Bend prints the step's own loss with its pre-step weights.

**The width change also broke two gates** (ISSUE-062): `test_flow2d`'s twin had `HID = 128` and
`test_flow_checkpoint` expected `3 × 17,282 + 2` bytes. Both now read `reference/flow_config.py`, the single reader of
`hidden()`/`steps()`/`euler()` from the example's source, which `compare_flow2d` and `flow_checkpoint.MODEL` use too.
`make check` is 116/116 with them.

## 2026-11-05 — item 4 opened: the U32 facts are a Word library, and Lean is here

The next item after the UNet and the flow is the four U32 bit facts that `ASet.Apart` on perfect trees needs
(`J(j, 2^d) == j`, `shr(2^(d+1)) == 2^d`, `Z` is bit `d-1`, and the subtraction bound). They are not four one-liners:
Base states only `U32.add_comm`, and `Word` is a little-endian bit list, so the library has to start with word
inductions. **Four lemmas are proved** — A (`shr(shl(w)) == ctop(w)`), B (`ctop(w) == w` when the top bit is False), C1
(`init(shl(w)) == shl.put(False, init(w))`, i.e. dropping the top bit commutes with shifting up) and
`top(shl(w)) == top(init(w))` — and `--verdict` is green; the draft with the derivations is
a local scratch file (not committed). **Six lemmas are proved** and `--verdict` is green, including a canonical `2^d`: `p2(d, n)` is `d` zeros, a one, then
zeros, and `shl_p2` says `shl(p2(d,n)) == p2(d+1,n)`. Two Bend restrictions shaped it: matching `d` after `n` is the
match-order trap, and splitting the builder into two defs is mutual recursion, which the language forbids; matching `d`
first and `n` inside the branches is what works. The structural facts that made the earlier lemmas go: `init_p` (drop
the top bit) and `shl.put` (shift one bit in) are the *same recursion*, differing only at length 0.

**C is proved in its structural form**: `top_p2` says `top(p2(d, d+2+j)) == False` for every `j, d`, by induction on
`d`, since `p2(d+1,n)` is `F :: p2(d,n-1)` and `top_cons` reduces a cons to its tail. The only piece left is the
32-bit instantiation, `top(32, p2(d,32))`, which needs `d + (2+j) == 32` — the bound `d <= 30`, and that is the array
law's to carry (a U32 holds `2^d`, so `d <= 31`; the top bit is exactly the `d = 31` edge). No standalone bit lemma can
supply it. D and F remain a separate layer: Base has **no** law for `Word.and`, `Word.sub` or `Word.cmp` (only
`Word.adc` and `Word.add_comm`). The `and` half is started: `and_ones`, `and_zeros`, `and_idem` are proved in the same
draft, over `ones`/`zeros`. What D still needs is the borrow chain (`sub(2^d,1) = ones(d)` through `Word.adc`) and the
`Word.cmp` bound; F needs subtraction without borrow on top of both.

Two facts worth keeping: **Lean 4.34.0 is installed** at `~/.elan/bin/lean` and is simply not on the shell PATH, so
`PATH=$HOME/.elan/bin:$PATH bend FILE --verdict` proves locally (the earlier "no Lean here" note was the PATH, not the
machine). And the oracle `tensor-array/tests/apart.bend` checks **21,590 pairs through depth 7 with 0 failures**; the
symbolic proof is what is missing, not the evidence.

## 2026-11-05 — the UNet is trained, and its samples say what the loss cannot

`examples/diffusion/unet/train.bend` now trains the two-level U on the 512 flowers with the flow objective, saves and
resumes, and draws. The gates are exact: NumPy and torch twins on the whole forward at **4.47e-08** (1e-6), and a
40-step run against 20 + 20 resumed is **bit-identical** (5,489 weights, 65,876 bytes). The record is
`results/diffusion-unet/{run.json,loss.svg,samples.svg,stats.svg}` and `TRAINED.md`.

**The learning is the weak half, and it is measured.** Loss 1.1279 → 0.8131 against a predictor of zero at 1.0645,
while the draws' std is 0.992 (the noise's 1.003) against the data's 0.226: the sampler barely contracts. Three
architectures were measured: group norms + linear head (this record, 0.813), the same without group norms (0.90 at 600),
and an outer skip (`v = head + x`, which diverged: std 2.68, the field ~ x). lr 1e-2 gave the same 0.84 at 600 steps as
3e-3, so it is not the rate or the steps — 5,489 parameters and 23 epochs fit the marginal field and stop. ISSUE-065
carries the levers: 32 channels, 8 images a step, 20k steps, and a skip of channel 0 without the 5-channel dilution.

**Two Bend facts paid for.** A `Nat.mul(...)` in a type argument to a polymorphic def overflows the checker's stack
(literals work; `Nat.mul` in a type alias does not), and a 300-line model plus its IO in one module overflows it too —
splitting `model.bend` out fixed that. Also: `draw` first read the sampler's state in pairs, which halved every draw
and scrambled the grid; the picture looked like noise for two reasons, and only one of them was the model.

## 2026-11-05 — the trained UNet: the init was scrambling the weights, and the field is linear

The trained flow (`examples/diffusion/unet/{model,train}.bend`) is recorded: 5,489 parameters, 3,000 steps, loss
**1.1284 → 0.8364** against a predictor of zero at **1.0645**, 16 draws whose std is **1.012** against the data's
0.226. The draws are noise; `TRAINED.md` says so.

**Two bugs came out of the eight variants, and both were ours.** `init_arr` zeroed and one-filled hardcoded offsets
from the first two-channel layout, so every later model started with real weights zeroed and unrelated cells at one —
after the fix the same model's loss moved from 0.98 to 0.63 at 25 steps. And `drawn` read the sampler's state in pairs,
which halved every picture and scrambled the grid; the first "noise" grid was wrong for two reasons, only one of them
the model.

**What the variants measure.** A single 1×1 convolution reaches **0.086 in 300 steps**: the marginal conditional field
is linear in `x_t`, and a linear model finds it. Four convs without norms reach 0.18 at 3,000; with group norms 0.84;
with an outer skip the sampler diverges (std 2.68 = e¹, the field being ≈ x — the field at `t = 0` is `-x`, so a
residual makes the head learn twice the input's size). lr 3e-3 is flat at 0.81 over 6,000 steps; lr 1e-2 diverges after
~1,000. So it is the optimization: the stack settles in the mean-field basin (its output's std is 0.06-0.14 where the
target's is 1.03), and it cannot discover the linear map that a one-layer model finds immediately.

**Next:** a learned linear bypass (5→1 added to the head) should reproduce 0.086 and give the body a gradient; then 32
channels, 8 images a step, 20k steps. ISSUE-065.

## 2026-11-05 — the UNet's draws were noise because two functions built the input differently

The trained flow (`examples/diffusion/unet/{model,train}.bend`) is recorded at 6,000 steps: **1.2687 → 0.1652** against
a zero predictor at **1.0645** (84% below), 16 draws with mean/std **+0.359 / 0.262** against the data's
+0.398 / 0.226. The pictures show structure in the right proportion, blurry rather than recognisable.

**The root cause was a permutation, and it took a measured contradiction to find it.** The model trained (loss fell)
and every gate passed, yet the draws stayed at the *noise's* spread (1.01 against the data's 0.226). The training pair
builder consed `[xt, f1, f2, f3, f4]` per pixel and then reversed the whole list, which yields `[f4, f3, f2, f1, xt]`,
while the sampler built `[x, f1, f2, f3, f4]`: the field learned on one order was applied to another. After the fix the
draws' spread fell to 0.262. Two smaller faults were fixed with it: `init_arr` zeroed offsets from the first
two-channel layout (corrupting weights), and the draw loop read the sampler's state in pairs (halving the pictures).

**What the variants ruled out**, each measured: group norms vs none, an outer skip (`v = head + x`) which diverged
because the field at `t = 0` is `-x`, lr 1e-2 which diverged after ~1,000 steps, 3e-3 which was flat, a single 1×1
convolution reaching 0.086 in 300 steps (the marginal field is linear), and a learned linear bypass beside the U which
took the loss from 0.84 to 0.19 at 3,000 steps. ISSUE-065 carries the next levers: 32 channels, 8 images a step, 20k
steps.

## 2026-11-15 (later) — Mamba-3 decode breadth (C1-C3): the SISO step is the wrong model for the LM

- **The SISO decode and the two-layer LM are different models.** The gated
  SISO step is the single-block model: `y1 = block(u); y2 = block(y1);
  logits = Wh @ y2`. The two-layer LM (the lm golden) is residual per layer,
  RMSNorm with `nw` before the head, independent l1/l2 weights:
  `h1 = u + y1; h2 = h1 + y2; hn = rms(h2, nw); logits = hn @ Wh`. The C
  probes ported the SISO wire verbatim at first, which decodes the *same
  deterministic wrong stream* in the step and a *different* stream in the
  full-prefix pass; the gates fail on token equality and the two streams can
  never agree. The fix was to wire the step into the LM's model (residual
  add, RMSNorm with `nw`, then the head), not to re-derive the block.
- **The packed varlen prompt is a prompt.** `next_in(t, nxt)` returned the
  position-t argmax for every t >= 3, so rows 4..7 of the packed prompt were
  fed the argmax instead of the literal packed tokens. The twin and the
  full-prefix pass agree; the step differed at the first generated token.
  `next_in` knows the fixed pack (`[0,1,2,3,0,1,2,3]`) and hands over to
  greedy only at row 8.
- **A gate that runs is not a gate that passes.** All three probes were
  built and printed plausible tokens before they were compared to anything;
  `step_mamba3_*.bend` only became gates when the two independent passes
  were generated first and the tokens compared exactly. A debug copy left in
  the varlen probe (plen 4n, pstart 3n, plain seed) had to be reverted to the
  packed-prompt constants.
- **`+c = Nat.cmp(...)` then `match c` is also rejected.** The "a match cannot
  scrutinize a computed value" rule covers a local binder created in the same
  def; the comparison has to travel as a parameter of a second def
  (`tiny_lr_go(+c: Cmp, ...)`).

## 2026-11-15 (later) — D is out of budget, recorded as such

- The architecture comparison (Mamba-3 / Mamba-1 / tiny Transformer, equal
  parameters, flowers 5-class and the byte corpus) was **not run**: no
  Bend Transformer exists in this repo, no flowers Bend task/adapter exists,
  the 5-class folder set is unpinned, and an equal-parameter match
  across three architectures is a design task, not an experiment. No numbers
  were recorded for D; the reasons and the measured anchors (1297.2 s per
  20 steps for the Mamba-3 arm, 1869.8 s per 160+256 images for the
  Mamba-1 arm, baselines 3.3569 / 4.8093 bits/byte) are in
  `results/mamba3-arch-comparison.md`.

## 2026-11-18 — the 2.0.38 install was a 2.0.40 hybrid, and how it looked

- `make mamba3` failed on code that had not changed (`Error: a live call
  into the law F32.from_nat`), and a three-line program calling
  `F32.from_nat` failed the same way. The binary was the 2.0.38 one
  (`bend version`, md5 against the pre-update copy), but `bend update`,
  run earlier to test BendTorch PR #44 on 2.0.40, had replaced
  `~/.bend/bend2/base.bend`, `bendtt.lean` and `effs/` with 2.0.40's
  files, visible only in their ctimes: every `F32.from_nat` became a law
  with no implementation.
- Restoring those three from the language repository's `v2.0.38` tag fixed
  it; a trivial program prints 3 and all Mamba-3 gates pass. Restoring the
  binary alone was not enough, and deleting `~/.bend/bend2` is not a
  re-extract: the compiler reads `BASE_BEND` from that path and dies on the
  missing file. A version test must check `bend version` **and** the Base/
  effs ctimes, not the binary alone.

## 2026-11-18 — a permutation with the same sum is not the same gradient

- The first list-vs-array benchmark of the in_proj accumulation wrote the
  array side in column-major order (fixed column, contiguous dpre) while
  `outer` is row-major. Every cell is touched once per token either way, so
  both sides summed to the same number and the 5,605 ms vs 35 ms ratio was
  right, but the resulting 19,456-cell list was a transpose: shipping that
  accumulator would have trained with a silently transposed in_proj
  gradient.
- The check that catches it is cheap: run both sides on distinct values,
  convert the array back to a list, and print the sum of squared
  differences. It is exactly 0 only if the layout and the add order are the
  same. `bench/mamba_tiny_accum/main.bend` does that now, and the trainer's
  helpers (`acc_outer`, `arr_dW`) are the ones it measures.

## 2026-11-18 — Mamba-3 and the attention arm, cost measured (quality not)

- Same session, same corpus, same 128 positions, load average 2.9: one
  Mamba-3 tiny-LM training step is **10,860 ms** at 71,952 parameters, one
  GLM-5.3-Flash hybrid step is **1,245 ms** at 74,144. The Mamba step is
  8.7x, and 8,972 ms of it is the two-block scan. This is a cost fact; the
  two losses are on different vocabularies and do not rank the models.
- `nuxyel/llama.bend` is an inference engine for pretrained SmolLM2, not a
  trained-from-scratch model and not a Mamba. Its 76 ms/token at 135M is an
  engine-versus-engine number (against llama.cpp, transformers, candle), so
  nothing in it answers Llama against Mamba at our budget. The closest arm
  we own is the GLM hybrid; the quality comparison is one pass each
  (3,200 steps) with one shared optimizer and schedule, hours not minutes.

## 2026-11-19 — a side-by-side install is the version test

- The Bend binary finds its `base.bend` and `guide/` next to its own path
  (`BEND_DIR = dirname(execPath)/../bend2`), so a release can live under
  `~/.bend-side/<version>/.bend/` with a plain wrapper and no `HOME` change.
  Changing HOME breaks the machine's clang wrapper, which resolves
  `~/opt/llvm-tree`; the first version of `scripts/bend-side.sh` did that and
  failed the smoke test with "clang fails --version".
- Bend 2.0.40, installed that way, passes `F32.from_nat` and the model shape
  laws (`--verdict`). `bend version` alone is not an install check; the
  smoke test is.

## 2026-11-19 — the record writer's promised variables were undefined

- `c31dd1d` said `UNET_RUN` and `UNET_TASK` let any committed run be
  registered, but `reference/unet_record.py` used `NAME` and `DEFAULT_RUN`
  without defining them, and wrote to a fixed output path. A fresh
  `make unet-record` after that commit failed with `NameError`. Fixed by
  defining both from the environment with the original values as defaults,
  naming the output after `UNET_TASK`, and adding
  `reference/test_unet_record.py` to the automatic gate.
- The rebuilt `--four` binary matters independently of the flag: the binary
  used for the 21:23 run was built at 18:45, three minutes before the flag
  landed in the source (18:48). Unknown flags are ignored, so that run was
  k=1 with a different `--save` path; its checkpoint is byte-identical to
  the k=1 one. The binary is now rebuilt under the memory guard and the
  3,600-step run is registered as a dashboard session.

## 2026-11-19 — GLM optimizer and schedule parity, and a sampling-only UNet task

- `train_h128.bend` gains `--matched`: CAdamW 0.9/0.999, wd 0.01, c1 0.1,
  c2 0.001, eps 1e-8, with the Mamba warmup (5 steps to 3e-4) and cosine
  (to 3e-5 at the shared budget) applied through `T.Train.with_cfg`. A
  12-step smoke at load ~5 printed `5.5634737 -> 5.4061995` with --matched
  and `5.5634737 -> 5.344054` without it; the first step agrees, the rest
  differ, so the flag changes the trajectory. Gradient clipping (Mamba 1.0)
  has no BendTorch field and stays a banner in the matched report.
- `reference/arch_compare.py --matched` writes `results/arch-matched.{md,json}`
  instead of overwriting the pilot. A 4-step matched run did not finish in
  600 s under load 5-6 while the UNet run was still alive; the wiring is
  validated by the 12-step direct smoke and the source-level parity gate.
- `make unet-sample CKPT=<checkpoint>` resumes with `--steps 0` and scores
  64 Euler draws through the existing metric gate. The results parser now
  accepts an inference log with no training loss lines. A full 64-draw
  sample takes tens of minutes on this loaded host, so no sampled
  legibility number is quoted here.
- The rebuilt 3,600-step --four run was stopped before completion (see the
  local ledger); no four-pair legibility result exists yet.

## 2026-11-20 — the full gate caught a stale bench call

- `bench/plumbing_mamba_tiny/main.bend` had four calls to the old
  `M.tiny_lr(s)`. The schedule now takes the shared budget and peak; passing
  `M.steps_n()` and `M.peak_of(1000n)` restores the old values (20 steps,
  0.001 peak, 1e-4 floor). Type-check passes and the pinned lines are
  unchanged. Found by the full `make check`, which had been stopped twice
  before reaching a final count.

## 2026-11-20 — the second full-gate failure: a missing reference timing

- `test_oracle_boundary.py` found `unet-flowers.json` without
  `run.reference_seconds`. The writer now times the gate subprocess and
  records the measured wall time (0.76 s in the regenerated record); the
  oracle-boundary gate reports 13 records, 0 missing.

## 2026-11-20 — unknown flags are no longer silently ignored

- Verified with Bend 2.0.38 that the runtime passes unknown flags through to
  `IO.args()` intact (`./argflag_repro.bin --four --bogus` printed both). The
  fault was ours: `run_go`'s wildcard case ignored every unrecognised flag.
  No upstream issue was opened; the evidence did not support one.
- The three trainers' parsers now return `IO(Run)` and die with
  `unknown flag: <name>` and exit 1. `run_of` drops argv[0] explicitly (the
  Mamba parser had relied on the tolerant wildcard for that). All three
  type-check, and built binaries were run with `--bogus` to confirm the
  failure and with known flags to confirm training still starts.

## 2026-11-21 — fresh idle tiny-LM step record

- `make bench-mamba-tiny` at load 0.43 (Bend 2.0.38) printed
  `ms_per_step=8180.0 loss=4.838168 load=0.43 tokens=128 ok`. The prior idle
  record was 11163 ms/step at load 0.52 (2026-11-19), before the backward
  state-walk and `dW_out` array fixes, so the ~3.0 s/step drop is a
  within-lane comparison of those fixes. Both rows are idle (load well under
  the gate's 1.0). Recorded in `bench/history.md`.

## 2026-11-21 — cap every build at 4G

- The machine has 15 GiB RAM with roughly 11 GiB held by the desktop; a bare
  `bend -o` can want 9 GB and freeze it. The guard default is now 4G and no
  Makefile or bench-script build bypasses it. Verified with a real guarded
  build and run (`guard-ok`). The compiler and its memory growth are upstream
  (`bendlang/bend`); this only bounds what we run here.

## 2026-11-21 — HiT reference on flowers

- Built a small faithful HiT (arXiv:2611.22962) in `reference/hit_ref.py`:
  symmetric affinity, scipy average-linkage hard groups, softmax soft weights,
  column-normalized pooling, ungroup with skip, sigmoid soft group count and
  the ratio compression loss, plus the paper's velocity loss. tau is calibrated
  once on fixed noisy examples and frozen (a per-batch tau collapsed grouping
  at high t).
- Matched plain-ViT arm at the same patch/width/blocks. 300 steps on 1,024
  flowers: HiT 0.220 held-out legibility vs ViT 0.210, with 368k vs 343k
  params; HiT is ~8x slower per step (tree rebuilt each forward). Neither
  reaches the 0.521 real-flower ceiling. No FID or ImageNet claim is imported.
- `results/hit-reference/{hit,vit}` records, `group_maps.png` (the paper's
  Figure 4 analogue: gold collects disconnected background) and
  `comparison.png` are generated from the committed records.

## 2026-11-21 — correcting the HiT-vs-ViT efficiency claim

- I had reported HiT as ~8x slower than ViT from wall time (44 s vs 6 s for
  300 steps). Profiling the reference showed 11.8 ms of a 16.9 ms HiT grouping
  stage was my Python merge-affinity replay, while scipy linkage itself was
  0.8 ms. The official HiT release (Nicholas0228/HiT-Released) runs the same
  linkage through numba JIT and the soft means through Triton kernels.
- The architecture-level cost is token-blocks: HiT 412 vs ViT 640 at matched
  10 blocks (0.64x), agreeing with the paper's 22.2 vs 25.2 GFLOPs. The
  comparison report and chart now state that the wall-time gap is a prototype
  artifact, and the gate refuses a report without that correction.

## 2026-11-22 — final plots, visual organization, and the speed question

- Rebuilt `hit_plot_final.py`: no ceiling references, no spectrum panel, and a
  3x3 grid (three model columns x three samples) from IDENTICAL starting noise
  using saved v4 checkpoints. `visual_organization.png` shows level-1 outlines
  on clean flowers and level-2 hard maps with gold highlights, from the
  model's own forward.
- Added `hit_linkage.py` (numba, from the release). Verified exact merge
  heights against scipy and 12x speedup. After fixing an input inversion,
  steady-state forward is HiT 1.28 s, ViT 1.03 s, JiT 2.42 s per 16 images:
  HiT is not faster than ViT here. The paper's comparison is against JiT and
  measures cumulative training FLOPs to a target FID, not per-step wall time.
- HiT's genuine advantages: ~0.58x JiT's token-block work per forward, learned
  adaptive groups (object/background/nonlocal without labels), and a compute
  bottleneck at ~12 group tokens. Where it helps most is any setting where
  content is sparse/irregular and resolution is high — 3D volumes, video,
  large 2D maps — because grouping can allocate tokens to relevant regions
  instead of a fixed grid. This is reasoning from the mechanism, not a
  measured result on those domains.

## 2026-11-22 — why the level-1 flower outlines look like a grid

The frozen router threshold (0.662 from init) is stale after 1200 steps: at
t=0.75 the merge scores require tau=0.880 for 32 groups, so only ~9 merges
happen and 64 tokens stay as 55 near-singleton groups. Measured at t=0.25,
0.5, 0.75, 1.0: required tau 0.687, 0.771, 0.880, 0.918. The paper's figures
use 250k+ updates, EMA 0.99995 and a 16x16 token grid; ours is 1200 steps at
8x8. The contour drawing itself is correct. Capability gaps in BendTorch /
bendlang are real but did not cause this artifact.

## 2026-11-22 — precise Bendlang/BendTorch blockers for HiT

Re-checked the installed libraries. FullAttention (PR #20) is bidirectional,
and RMSNorm/RoPE/SiLU/GroupNorm/Mul2/Add2 exist; the causal-Attention blocker
is stale. Runtime Nat dims also type-check, so dynamic group counts are not
the problem.

Correction (2026-11-23): item (1), the missing row-wise adaLN layer, is no
longer a blocker. BendTorch #19 closed by building the per-image scale/shift
modulation as a composition of `Tile`/`Fork`/`Both`/`Mul2`/`Add2`; a Bendlang
DiT block in `examples/diffusion/dit/block.bend` implements
`h + Tile(g) * f(LayerNorm(h) * Tile(m) + Tile(sh))` with `f` a QKV +
FullAttention branch, and its forward matches PyTorch at 0.07 of the fixed
oracle tolerance (`results/dit/COMPARISON.md`). The conditioned block's
gradient gate does not pass at the oracle's 1e-6 atol (worst 5.454 of
tolerance); that gap is isolated and recorded, not accepted as a pass.

What still blocks a faithful HiT port: (1) no scatter_add / average-linkage /
affinity argsort / masked group-mean primitives — filed as bend-ml#41 for the
tensor-array primitive; (2) bendlang#2146 and #2147 ergonomics for router
records and the recursive hierarchy; (3) compiler memory (#2038, mitigated
locally by the capped build guard). A full-width conditioned denoiser and a
training task are not yet built.

## 2026-11-25 — BendTorch #46/#47 review fixes and exact gates

Applied nuxyel's review requests to both open PRs; no new issue or PR comment
was posted.

- **BendTorch#46:** `Conv2d` and `Conv2dNB` now carry the two erased guards
  `2p < k + hs` and `2p < k + ws` in `main.bend` and `gpu.bend`. The local
  `.gitignore` hunk was removed, the law comment now explains that the shared
  `cimg` makes the height law cover the width, and the CHANGELOG records the
  source-level migration from nine arguments to eleven. Independent height-only
  and width-only bad geometries are refused. The limitations, API, design and
  law docs were updated; the badge is 57 laws including `dtype.bend`'s
  `unpair_pair`. The review head is `c6fa78e`; its mutation run reports 230
  mutants, 227 as expected and 3 skipped for the absent SmolLM2 safetensors.
  Its selected CI job passed in 1h1m45s.
- **BendTorch#47:** review head `13d0d95` is pushed. Both adaLN and AdaIN probes
  use package `T.Rewire`; the duplicated `sw`/`sw2` helpers are replaced by one
  descriptive `two_swap`.
  The package comment and docs say that the caller supplies the inverse
  backward and nothing checks it. A direct exact case in the native and
  JavaScript ops suites routes three differently shaped matrices through the
  pair involution and back. Its random draws were placed after the existing
  cases so their seeded inputs did not move.
- **Measured on Bend 2.0.40 / Lean 4.34.0 under a 2.5 GB memory guard:** both
  branches pass `make check` and `make check-js`. #46's Conv2d and Conv2dNB
  probes are `0.000e+00`; all 26 GPU-layer cases match `main.bend` on 1 and 16
  CPU threads; `bad_conv2d.bend` is refused with `expected True{}` / `observed
  False{}`. #47's ops suite is 65,980 numbers, 57,696 bit-identical, worst
  0.427 of tolerance; adaLN is 390 / 235 / 0.381; AdaIN is 406 / 270 / 0.163,
  and 0.087 against StyleTTS2's AdaIN1d. `make affected-check` passes on both.
  #47's `make mutate` was cancelled by the user before completion, so no
  mutation result is claimed; its selected CI passed in 39m27s.
- **Tensor-array 0.1.22.0 compatibility:** detached copies of `c6fa78e` and
  `13d0d95` repinned to tensor-array 0.1.22.0, tensor-gpu 0.1.5.4 and
  tensor-fork 0.1.7.3 pass the full `make check`. #47's exact results are
  unchanged: ops 65,980 numbers / 57,696 exact / 0.427 worst; adaLN 390 / 235 /
  0.381; AdaIN 406 / 270 / 0.163. The release's two new laws are present in the
  package source; its delta from 0.1.21.0 is 150 added lines and the version
  header only. `tensor-array/main.bend` passes `--check-only` and `--verdict` on
  Bend 2.0.40, and `reference/test_published.py` passes for tensor-array
  0.1.22.0, tensor-fork 0.1.7.3 and tensor-gpu 0.1.5.4.
- **bendlang #2146/#2147 checked:** the scalar-only `Data` record prints 3 on
  Bend 2.0.38 and 2.0.40, while an `Array<F32>` field fails `expected Data /
  observed Type`; the phase-loop sketch prints 33 on both. The boundary and
  workaround are in `docs/TRAPS.md`. Mamba3's `train10` and `lm_train10` now use
  one recursive loop each instead of the unrolled `rest1..rest10`/`lm_rest1..lm_rest10`
  chains. `make mamba3` and `make mamba3-train-curve` pass on Bend 2.0.38 and
  2.0.40; the curve keeps the same ten losses and tokens. The committed curve
  is regenerated on the lab pin, 2.0.38. The curve and plumbing generators now
  query `bend version` instead of hardcoding 2.0.38.
- **bend-ml#40:** rebased the one-cell round-trip branch from `66bb483` onto
  `devel` `c2b6cd1` and pushed `4d07592`. The rebased package passes
  `--check-only`, `--verdict` and the 44-law README check. It remains a draft:
  the owner asked for the one-cell case to be folded into the general law, and
  a proof-development attempt found that the previously sketched law is false
  for `r*c > 2^31` (`cap_depth = 32`, `U32.shln(1,32) = 0`, so all writes and
  reads reach one leaf). The corrected statement needs an explicit size bound.
  A single-pass multi-write lemma, U32 associativity/carry facts, list-order
  laws and the induction remain. No review was requested.
- **Toolchain traps:** the global Bend is 2.0.38, while BendTorch pins 2.0.40;
  the side install must be passed through `make PATH=...`. The mutation runner
  prepends `$HOME/.bend/bin`, so it needs a temporary HOME pointing at 2.0.40.
  Its GPU exactness script replaces `LD_LIBRARY_PATH`, so the local clang
  wrapper needs absolute LLVM and CUDA library paths. The first JavaScript run
  failed only because the worktree lacked `data/mnist`; linking the existing
  local dataset fixed it. `make lint` fetched an incompatible newer bend-lint;
  the pinned 0.2.2 CLI reports 0 findings and 36 suppressed fact-dependent
  checks. All of this is in `.local/issues-hit.md`; `.local/` stays local.

## 2026-11-27 — full-width DiT output contract and head initialization

The third registered default `make validate` attempt passed `env-check` and
`check-fast`, then exposed a real `test_dit_full.py` failure: the program no
longer printed `data_len` or `data_sum8`, although the gate asserts both. The
full stage then reached the final tests before the 5 GB cgroup was OOM-killed;
systemd records a 5G memory peak and `UNIT_RESULT=oom-kill`. No full green
baseline is claimed.

Restoring the diagnostics required marking the loaded list `+data`, because
the checksum and training loop both read it. The gate then reached its unchanged
loss-scale assertion and printed first loss 11.8269005. The cause was the head
LayerNorm added in `cb3e976`: its scale and shift used the deterministic test
matrix rather than the standard 1/0 initialization. With scale 1 and shift 0,
the registered command
`BEND_MEM=5G TMPDIR=/tmp/opencode scripts/bend-guard.sh make session TASK=dit-full-final CMD="make check-dit-full"`
prints checksum 2.1875, first loss 5.020 and final loss 1.5133939: PASS
(run 259, `results/dit-full-final/runs/20261127-112524-20524.log`).
`make check-fast` remains 33/33. No tolerance or timeout was changed.

CI for `0e087c8` then failed before `env-check` could run: the restored
toolchain cache contained Bend but no `bendenv`. `setup.sh` had never installed
the environment manager, so the cache was an accidental dependency. Setup now
installs `bendenv` from pinned commit
`f750578f677c89689900ef29f07c2c2f67bf0ee3` with `cargo install --force --locked`
and records the commit beside the binary. Registered proof run 261
(`results/bendenv-setup-proof/runs/20261127-114027-78978.log`) verifies fresh
install, idempotent reuse and stale-marker repair; `bendenv check` reports 37
packages in all three environments.

CI for `20010d1` then reached the full check and failed only
`test_unet_flowers_metric.py` and `test_unet_record.py`: the clean runner had no
`~/.cache/bend-lab/flowers/flowers64-trainfull-gray.u8`. The full export was
not reproducible by the current script. Its pinned bytes were recovered from
the existing cache: one held-out image per class, all remaining images in
`numpy.default_rng(0).permutation(7067)` order, 64x64 BICUBIC RGB, float32
Rec.601 weights `[0.299, 0.587, 0.114]`, round-to-nearest. Pillow 12.3.0 is
required to reproduce the pinned 64x64 RGB array; Pillow 13 changes some images.
`flowers_export.py --setup` now fetches the pinned parquet, writes all three
grayscale fixtures, verifies their hashes, and reuses matching files. The
Rec.601 conversion uses explicit elementwise float32 operations: a dot product
matched locally but produced `e409a796…` on the CI CPU. Registered clean setup
run 282 verifies `1ff86747…`, `f08730fe…`, and `87ee501c…`; run 281 passes both
formerly failing gates.

CI for `20010d1` then reached `env-check` and reported all 37 locked packages
missing. `.bend/env` is ignored and setup had never materialized it. Setup now
runs `bendenv lock --check`, `bendenv sync --locked` and `bendenv check`.
Registered clean-project proof run 263
(`results/bendenv-clean-setup-proof-2/runs/20261127-115846-106383.log`) starts
without `.bend/env`, creates a 37-package environment, and passes a second setup
with all 73 files already linked.

CI for `dc8ed36` then reached the full check and failed only
`reference/test_unet_flowers.py`: `maxabs 2.146e-05` against the unchanged
`2e-05` gate. The checkpoint, metric and record gates passed. The frozen weights
and fixture hashes were correct; the twin's convolution used NumPy's BLAS
matmul, whose accumulation order and SIMD width depend on the CPU.

The first correction, a float32 `cumsum` per output channel, still failed CI
(`f77f3ed`, `maxabs 2.384e-05`). Reading the pinned tensor-array source showed
why: `dotr` is not one running sum. It keeps four partial sums, rotates them
with every product, and finishes with `(a0 + a1) + (a2 + a3)`. The twin now uses
that exact order. A synthetic check over `k = 45, 576, 577` matches a scalar
four-partial-sum implementation bit for bit. Neither the tolerance nor any gate
was changed; the next CI run must confirm the gate.

## 2026-11-27 — first Bend looped transformer on the chain puzzle

*Corrected 2026-12-30: the looped numbers below came from wrong gradients (each pass's backward used another pass's activations). The eight-puzzle runs were not repeated. See the entry of that date.*

`examples/looped_transformer/` is the first Bend arm of the
[loop transformer](https://www.k-a.in/loop-transformer.html). The model has one
prelude block, two shared middle blocks and one coda block. A local `Repeat`
layer threads the same parameter record through a runtime number of passes and
accumulates each pass's gradient; the first pass starts from the prelude output
and later passes use `start + RMSNorm(previous middle output)`.

The v0 is deliberately smaller than `burn-lab/looped`: no learned
`keep`/`let_in` gate, no four-token depthwise K/V convolution, `d=32`, batch 8,
answer-only loss. Burn-lab's recorded 2,000-step 16-note result is plain 35.4%,
looped 34.8%, deep 37.3% over 128 puzzles per hop, with the loop showing no
advantage. The Bend run is not yet that comparison.

Build run 320 (82.6 s, memory-guarded) and the exact commands are in
`results/looped-transformer/REPORT.md`. At 2,000 steps on 8 hop-1 puzzles, plain
scores 25.0% and the four-pass loop 12.5%; the run 318/319 logs are in
`results/looped-plain-2k-fix/` and `results/looped-loop4-2k-fix/`. The loss falls
from `3.66` (`log 39`) to about `1.7` (plain) and `2.4` (looped), so the shared
training path is live; the 8-puzzle sample is too small and the model too reduced
to separate the arms. The next fidelity step is the short convolution and the
learned gate, then a 128-puzzle eval matching burn-lab.

## 2026-12-01 — equal-application deep control measured locally

*Corrected 2026-12-30: the deep and looped numbers below came from wrong gradients (the deep stack's backward ran from the first block to the last). See the entry of that date.*

- The flat-parameter wrapper builds and trains under a 2 G cgroup; three seeds at 2,000 steps give deep eight 12.66 seen / 13.80 unseen against looped four passes 11.20 / 12.96 and plain four blocks 16.31 / 17.12. Eight independent blocks slightly edge four looped passes (two of three seeds), and plain four beats both on all three: at this budget the looped gap is not explained by extra applications alone.
- The control is equal-application, not equal-parameter (eight blocks carry four times the stack parameters of two). Code: `examples/looped_transformer/deep/`; `make looped-deep`; summaries in `results/looped-transformer/deep/`.

## 2026-12-02 — the README and the figures re-recorded

*Corrected 2026-12-30: the looped and deep numbers quoted below came from wrong gradients. See the entry of that date.*

- **The README now carries the looped transformer.** A new section gives the equal-application table (plain four blocks 16.31 / 17.12, looped four passes 11.20 / 12.96, deep eight blocks 12.66 / 13.80), points at `results/looped-transformer/REPORT.md`, and states the fidelity banners: no learned gate, no per-head Q/K norm, the short convolution parity-gated but off, and the missing initializer API. The corpus table and the example map gain the new directory. `docs/assets/figures/looped.webp` is the new figure; `reference/make_readme_figures.py` generates it from the same numbers as the table.
- **The ViT figures were stale, not current.** `results/diffusion-vit/run.json` was re-recorded after the ISSUE-040 token fix (`e6d2b10`, legibility 0.795, final loss 0.0737), but `legibility/loss/samples.webp` still showed the pre-fix run (0.787, 0.071). All three are regenerated, and `reference/compare_vit.py` is re-run so `results/compare/compare.json`, `index.html` and the README table agree: Bend-ViT DDIM 0.795 / ancestral 0.807, MSE 0.0576 / 0.0571, cloud mean/std 0.2946 / 0.3402, 4089/4096 in [0, 1]. The PyTorch and UNet arms were not retrained; their records are unchanged.
- **The re-record wrote `steps: 0`.** `reference/vit_results.py` only read `VIT_STEPS`, which was not exported for the re-record, while the example prints `steps: N` (`examples/diffusion/vit/main.bend`, the `--steps` default is 3000). `parse()` now reads that line, and `results/diffusion-vit/run.json` and `REPORT.md` are corrected to 3000. The number is the one in the re-record's commit message and the example's default; the loss curve, first loss 1.0093014 and legibility 0.795 are untouched.
- **What was run.** `make figures` (deterministic: a second run reproduces every webp byte for byte), `reference/compare_vit.py`, and `make validate QUICK=1` (19 s, run 466, passed) with Bend 2.0.38 at `~/.bend-side/2.0.38`. The full `make check` was not re-run this session; the hosted run `46848964771` at `dfc8f48` passed both jobs (`make validate` 1h06m, `make check-long` 52m).

## 2026-12-03 — the tensor-array pin is resolved: 0.1.20.0 stays

The README cites the `Array.get` return laws that ship in tensor-array
`0.1.22.0`, while `bend.toml` and `bend.lock` stay on `0.1.20.0`. To decide
whether that is a gap or a lane, a check-only probe imported tensor-array twice
under aliases `A` and `B` and declared
`def mixed() -> A.Mat<1n, 1n>: B.Mat.zeros(1n, 1n)`. Both commands ran on Bend
2.0.38 (`~/.bend-side/2.0.38/bin/bend`) through the dashboard:

    make session TASK=pin-control-2 CMD="$HOME/.bend-side/2.0.38/bin/bend .scratch/pin-probe/control.bend --check-only"
    make session TASK=pin-candidate-2 CMD="$HOME/.bend-side/2.0.38/bin/bend .scratch/pin-probe/candidate.bend --check-only"

- control (`A` and `B` both `0.1.20.0`): run 470, `ALL PROOFS CHECK`, 0.2 s.
- candidate (`B` = `0.1.22.0`): run 471, `SOME PROOFS FAIL`, 0.3 s,
  `expected : A.Mat<1n, 1n>` against `observed : B.Mat<1n, 1n>` at `mixed`.
  The `Mat` types are nominally different even at the same shape.
- An earlier shell-quoting mistake lost the file name (run 467), and a first
  probe used an invalid `IO` body (runs 468/469). Neither is evidence; the two
  runs above replace them.

`bend.lock` records the reason: `bendtorch@2.1.0.0` depends on tensor-array
`0.1.20.0`, and `bendtorch-gpu@2.1.0.0` on tensor-array `0.1.20.0` and
tensor-gpu `0.1.5.2`. The newest published BendTorch release is `v2.1.0`
(2026-11-12), so no published trainer imports `0.1.22.0`. A detached BendTorch
tree with its imports repinned to `0.1.22.0` / `0.1.5.4` / `0.1.7.3` passed a
full `make check` on 2026-11-25; that is an unpublished tree and does not move
the lab's lane. The pin stays at `0.1.20.0` and moves when BendTorch publishes
a release on the newer array. The README's GPU-lane section, the review table,
the upstream map and the changelog carry the same decision.

## 2026-12-03 — the README figures now have a regression gate

`reference/check_figures.py` regenerates every figure into a temporary
directory (`FIGURES_OUT`). The six SVG and `index.html` are compared byte for
byte; each webp must exist and be non-empty. The webp is a rendering of the
SVG, and CI proved it is not portable: the first run matched every SVG while all
six webp bytes differed, and a second run with lossless webp and a decoded-pixel
comparison still differed, because the SVG rasterisation itself changes with the
ImageMagick build. The portable source is the SVG and the gallery. `make figures-check` runs it;
the stage joins `make validate` after `check-fast` and a separate `figures`
workflow runs it on every push and pull request, so the docs path filter cannot
hide a stale figure. The check needs ImageMagick; the workflow installs it when
`convert` is absent.

Tamper test: appending one comment line to `loss.svg` produced
`figures-check: changed loss.svg` and a non-zero exit; restoring it passed. The
CI runs on the byte and pixel variants failed on the webp (see above); the
final gate compares only the portable files. `make validate QUICK=1` passed with the new stage (run 487,
49 s; `figures` 2 s). The check regenerates in a temp directory, so it never
writes the working tree.

## 2026-12-05 — two regulariser ideas tested locally, both negative here

Two published ideas were checked before any BendTorch proposal: ANNA
(activation nearest-neighbour alignment) and RAD (representation-augmented
diffusion). Both need a representation that carries information the loss can
use; the probes below test that condition on small Bend tasks.

**ANNA.** A faithful k=1 term was written in plain Bend over a `Mat<32,16>`
hidden activation: per-dimension batch normalisation, per-sample L2
normalisation, nearest neighbour chosen from plain values, and the full chain
rule back to the hidden input. It was checked against a NumPy finite-difference
reference on a fixed input: `max |analytic - numeric| = 9.4e-10`. Environment:
Bend 2.0.38 at `~/.bend-side/2.0.38/bin/bend`, BendTorch 2.1.0.0, CPU,
`BEND_MEM=6G scripts/bend-guard.sh`, every run registered in the dashboard.

- On the `periodic` transformer's post-RMSNorm hidden, the ANNA gradient is
  exactly zero: the rows normalise to the same vector, so nearest distances are
  0. Control and ANNA runs (475/476) both printed loss 0.17509587 and accuracy
  0.875 at 50 steps, while ANNA cost 22.7 s against 4.5 s for the control.
- A varied token stream produced distinct raw hidden rows but a zero ANNA
  gradient again: the rows are parallel, so L2 normalisation makes them equal.
- On a trainable linear hidden, where the gradient is non-zero, ANNA raised
  cross-entropy on three seeds: 1.2751113 -> 1.2754629, 1.2833458 -> 1.2833998,
  1.2423109 -> 1.2455772 (runs 481-486), with accuracy unchanged. The term used
  `lambda * (h - neighbour)` with no pair averaging, so its scale is not the
  paper's lambda.

**RAD-like three arms.** A local probe on the same periodic task compared
control, alignment to a frozen target, feedback of that target into the head,
and both. The frozen target was label-derived (`((r + c) mod 8)/8 - 0.5`), not a
DINOv2 encoder; feedback was addition, not adaLN; the task was next-token, not
denoising. All runs used one model, seed, step budget and data.

| arm | lambda | run | loss (CE) | accuracy |
|---|---:|---:|---:|---:|
| control | 0 | 490 | 0.17509587 | 0.875 |
| feedback only | 0 | 492 | 0.17469303 | 0.875 |
| align | 0.001 | 496 | 0.45628712 | 0.875 |
| both | 0.001 | 497 | 0.44060645 | 0.875 |
| align | 0.1 | 502 | 1.9910035 | 0.375 |
| both | 0.1 | 503 | 1.9645 | 0.25 |

At 200 steps, control 504 printed 0.1737545, feedback 505 0.17364109, and
both at lambda 0.001 (506) 0.3552904; accuracy stayed 0.875. Alignment
dominated the task loss; feedback gave a small CE improvement alone and did not
recover the aligned arms.

**What these numbers do and do not say.** The implementations are correct
enough to test the mechanism, but these are not reproductions of ANNA or RAD:
no pretrained semantic encoder, no denoising objective, no gated conditioning,
no paper-scale step budget, and lambda scales that are not comparable. An
earlier ANNA sweep contained a recursion that started at index 0 and therefore
produced a zero term; those runs were discarded. Nothing here justifies a
BendTorch regulariser PR. A useful follow-up would need a denoising task, a
semantic frozen target, the existing adaLN composition and a properly gated
long run. Every bug and negative result from this work is registered in the
local ledger before the next item, as `AGENTS.md` now requires.

## 2026-12-05 — review cleanup: portable figure gate and shared helpers

The figure gate no longer renders webp: `FIGURES_NO_WEBP=1` makes the generator
skip `convert`, the checker compares SVG and `index.html` byte for byte, and it
requires the six committed webp to exist. A committed file outside the expected
set now fails too. The stage is 0-1 s and needs no ImageMagick; the ImageMagick
install steps are gone from the CI workflows. Test binaries now go to `TMPDIR`
or `.scratch/tmp` instead of `/tmp` (`reference/check_all.py`,
`test_flow2d.py`, `test_glm53_lin_dense.py`), and a bare `make` prefers the
pinned `~/.bend-side/2.0.38/bin/bend` when present.

The same pass removed `reference/hit_v5.py` (no target, test, doc or result) and
shared the exact duplicate helpers: the tag parser in twelve mamba3 checks,
the pass/fail line in eight tests, SHA-256 in seven files (`hashlib.file_digest`),
the HiT data/patching helpers in v2-v4, twin ops in the GLM53/Mamba3 twins, and
the DiT value patterns. `make validate QUICK=1` passes in 22 s (run 509);
`test_flow2d.py`, `test_glm53_lin_dense.py` and the modified test imports pass.
The historical `scripts/reuse.py` and `sort_defs.py` stay: NOTES documents them.

## 2026-12-07 — decode shape: batch 1 does not rescue the GEMV, and the numbers say why

The open question after the per-op map was whether Bend's design (static shapes, no
dispatcher, no allocation per op) pays off where PyTorch's big advantages do not apply:
a single row, one core. Measured on the reference machine (i7-14700HX, AVX2, no AVX-512),
CPU 3 only, `torch.set_num_threads(1)`:

step = `rms_norm(576)` → `linear(576→1536)` → `silu` → `linear(1536→576)`, one row,
median of five runs of 2,000 steps (per-op: 500). Bend 2.0.40 via `bend`, PyTorch 2.14.1
eager (torch.compile is unavailable on Python 3.15).

| | Bend µs | torch µs | |
|---|---:|---:|---|
| step | 824 | 119 | 6.9x behind |
| rms_norm | 2.0 | 5.6 | **2.8x ahead** |
| linear 576x1536 | 412 | 53.4 | 7.7x behind |
| silu | 6.0 | 1.2 | 5.0x behind |
| linear 1536x576 | 404 | 49.6 | 8.1x behind |

Two things this settles. First, the dispatcher is 7.5% of PyTorch's step (110 µs of op
time against 119 µs wall): a runtime that eliminated dispatch entirely would still be
behind by ~8x, so dispatch is not the lever it was hoped to be at this size. Second,
the 1,536x576 GEMV reads 3.5 MB in 53 µs — 66 GB/s, at the machine's memory roofline —
while Bend's 404 µs is 2 cycles per multiply-add, i.e. exactly its scalar mul-then-add
ceiling. PyTorch is bandwidth-bound and Bend is compute-bound, so the gap is the SIMD
width again, now measured at the shape where Bend was supposed to look best.

What is left of the thesis is narrower and more interesting: Bend is ahead on the
elementwise and reduction ops (2.8x on `rms_norm`), the ops PyTorch runs as separate
kernels with a dispatch each. Any future case for comparing favourably has to come from
chains of cheap, fuseable elementwise work at small sizes, not from matmuls. Nothing
here supports a performance PR; it argues that the dense-math gap is the compiler's to
close, and that the honest deliverable is the map.
