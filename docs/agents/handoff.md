# Handoff

One file, overwritten at the end of every session. A fresh agent reads this
first, then the issue it names, then `AGENTS.md`.

## 2026-12-02 — the README and figures are current; the deep arm landed

### Goal

Keep the published README and its figures equal to the committed evidence:
the looped-transformer arm, the corrected ViT record, and the four-arm
denoiser comparison. No new model work in this session.

### Landed on `main`

- `dfc8f48` — the eight-block equal-application control (`examples/looped_transformer/deep/`,
  `make looped-deep`, summaries in `results/looped-transformer/deep/`). It
  builds against the published `bendtorch@2.1.0.0`, so it reproduces today.
- `results/diffusion-vit/` carries the ISSUE-040 re-record (`e6d2b10`):
  legibility 0.795, first loss 1.0093014, final 0.0737, minimum 0.0590.
- This session's branch adds the looped-transformer README section and
  `docs/assets/figures/looped.webp`, regenerates the legibility, loss and
  sample figures from the current `run.json`/`compare.json`, and re-runs the
  three-arm comparison from each arm's own record.

### Measured on 2026-12-02

- `make figures` writes the six webp files deterministically; a second run
  reproduces every hash. `make figures-check` regenerates into a temp directory
  and diffs the committed SVG, webp and gallery; it is a stage in
  `make validate` and the `figures` CI workflow (run 487, 49 s).
- `reference/compare_vit.py` now reports Bend-ViT DDIM 0.795 / ancestral
  0.807 (MSE 0.0576 / 0.0571), cloud mean/std 0.2946 / 0.3402, 4089/4096 in
  [0, 1]. The PyTorch and UNet arms were not retrained; their records did not
  change.
- `make validate QUICK=1`: 19 s, run 466, passed (Bend 2.0.38 at
  `~/.bend-side/2.0.38`).
- Hosted run `46848964771` at `dfc8f48` is green: `make validate` 1h06m,
  `make check-long` 52m.

### Tensor-array pin (2026-12-03)

Resolved: the pin stays at `0.1.20.0`. BendTorch 2.1.0.0 is the newest published
release and imports `0.1.20.0`; a check-only probe mixing it with `0.1.22.0`
fails with `expected A.Mat<1n, 1n>`, `observed B.Mat<1n, 1n>` (run 471, Bend
2.0.38), while the same probe at one version checks (run 470). README, the
review table, the upstream map and the changelog carry the decision; the
commands are in `docs/NOTES.md`. The cheap gate passed again at run 472 (20.8 s).

### Environment

- This machine has an RTX 5060 Laptop; the NVRTC package is
  `~/.local/cuda-nvrtc`, so export
  `CUDA_HOME="$HOME/.local/cuda-nvrtc"` and
  `LD_LIBRARY_PATH="$CUDA_HOME/lib64:$HOME/.local/lib/llvm22"` before a GPU
  build. A bare `bend` without them reports no toolkit; that is a missed path,
  not a missing GPU.
- bend-lab pins Bend 2.0.38 (`~/.bend-side/2.0.38`); `~/.bend/bin/bend` is the
  newer global install. Keep `TMPDIR` off `/tmp` (tmpfs) and run heavy builds
  under `BEND_MEM=<n>G scripts/bend-guard.sh`.
- The hosted runner has no GPU: the five CUDA/Triton gates report
  `unavailable` there and run locally.

### The `steps: 0` repair

The ISSUE-040 re-record left `results/diffusion-vit/run.json` with
`"steps": 0`: `reference/vit_results.py` read only the `VIT_STEPS`
environment variable, which was not exported. The example prints `steps: N`
and its `--steps` default is 3000, so `parse()` now reads that line, and the
run.json/REPORT.md field is 3000. The curve, first loss, final loss and
legibility are untouched. The commit message and the example default are the
two sources for 3000.

### Looped transformer: current state

Four stored blocks (one prelude, two shared middle blocks, one coda), runtime
`passes`, answer-only loss, `d=32`, four heads, batch 8, FF=64. Three seeds,
2,000 steps, 128 puzzles per hop:

| arm | applications | loss | seen 1-8 | unseen 9-12 |
|---|---:|---:|---:|---:|
| plain, 4 blocks | 4 | 2.3554 ± 0.1098 | 16.31% ± 2.02 | 17.12% ± 1.08 |
| looped, 2 × 4 passes | 8 | 2.3252 ± 0.0412 | 11.20% ± 2.40 | 12.96% ± 3.16 |
| deep, 8 blocks | 8 | 2.2966 ± 0.0312 | 12.66% ± 1.33 | 13.80% ± 1.57 |

Eight blocks edge four looped passes on two of three seeds; plain four beats
both on all three. The control is equal-application, not equal-parameter. The
test-time pass sweep is flat (seen 11.2–11.8%, unseen 12.9–13.7% from 1 to 16
passes). The short convolution is parity-gated (0.017x) but about 10x slower
and did not improve the task, so it is not default. Per-seed numbers and the
fidelity banners are in `results/looped-transformer/REPORT.md`.

Still absent: the learned `keep`/`let_in` gate and a true per-head Q/K norm.
Both need a gain-of-one/fan-in initializer API; open BendTorch #50 is that API.
The deep arm's result is not equal-parameter and three seeds is thin.

### Upstream state

- BendTorch #50 (initializer beside `zeros`) is open, mergeable, with CI
  pending on `07da62d`; the rebase onto `devel` after #46/#47 is done and
  `NOTES.md` is intentionally untouched (the maintainer writes the entry).
- BendTorch #49 (`ConvTranspose1d`) is open and was reviewed from here. If it
  lands first, `ct1_matrix` gains its `init` line in #50's follow-up.
- BendTorch #45, #46 and #47 merged; bend-ml #38 and #39 merged and ship in
  `bend-ml-tensor-array@0.1.22.0` (bend-ml v1.12.0). bend-ml #40 remains
  draft: the general round trip needs a size bound.
- bendlang/bend #2362 (checker memory on a record field-count mismatch) is
  open with the cgroup repro. #2172 (proof-bound `Array.get_in`) is still a
  draft; `get_returns_array` applies to it, but a loop still needs the bridge
  from `fst(read)` to the destructured array.

### Next, in order

1. Wait for BendTorch #50 to merge, then use `Train.init`/`WithInit` for the
   learned gate and the per-head Q/K norm in the looped arm, as a new lane
   (a banner, not a delta against the uniform-init lane).
2. After #49 merges, add the `init` line to `ct1_matrix` as #50's body notes.
3. The full `make check` was not re-run this session; run it before the next
   release or pin bump. Bend-lab still pins 2.0.38 while BendTorch pins
   2.0.40, so a bump is its own change with a NOTES entry.
4. Revisit the tensor-array pin only when BendTorch publishes a release that
   imports `0.1.22.0`; the unpublished repinned tree is not a lab lane.
5. The dense patch-matrix convolution stays available. A matrix-threaded
   shift/scale or the released grouped `Conv1d` is the only route to making it
   competitive.

### Not done

- No training run in this session: the figures were regenerated from committed
  records, not re-measured.
- The three-arm comparison's PyTorch and UNet arms were not re-trained; only
  the Bend arm's current record was re-summarised.
