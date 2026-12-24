# Handoff

One file, overwritten at the end of every session. A fresh agent reads this
first, then the issue it names, then `AGENTS.md`.

## 2026-12-24 — clustering stability and copy counts

- [Blood #3792](https://github.com/anomalyco/blood/issues/3792) is open
  with the zero-column test and the scaled overflow case.
- bend-lab #46: compensated column sums and direct division preserve the
  Lloyd fixed point (runs 552 and 553 on one and sixteen threads). Starting
  with the first actual distance fixes the large-distance assignment.
  `reference/test_cluster.py` passed on Bend 2.0.38 and 2.0.40 (537, 550).
  The wine comparison and experiment passed on 2.0.38 (561, 564). The 2.0.40 dataset build
  fails on the duplicate `Lost` constructor (556); see `docs/NOTES.md`.
- bend-lab #45: the normal reference suite discovers `test_copy_budget.py`.
  Both compilers passed (545, 546). A regressed baseline exited 1 (560).
  The counter covers one CPU helper. No compiler or BendTorch edits.
- `make check-fast` passed 33/33 (547). A restart interrupted full run
  555; the surviving cluster executable matched all nine pinned lines (563).
  Full run 569 reached 98 passing checks, including the cluster golden
  output, before the 4G memory guard killed a Bend process. Run 570 passed
  both affected references through `check_all.run`. Full verdict pending
  a run with sufficient memory.
- Next: `pipeline/main.bend` has a separate column sum. The same sixteen
  inputs produce a transformed value of 0.9847319 at the exact mean
  instead of zero (565, 567, 568). The ordinary scaler test passed (559).
  Test this through `Pipeline.fit` and `transform_row` against StandardScaler.

## 2026-12-05 — all bend-lab PRs merged; the ANNA/RAD probes are negative

### Goal

Keep the published corpus and its figures equal to the committed evidence, and
record every bug or negative result in the local ledger before moving on.

### Landed on `main`

- `55a340e` (#20) — README and figures refreshed: looped-transformer section,
  `looped.webp`, current ViT numbers (legibility 0.795 / 0.807, loss 1.009 →
  0.074, minimum 0.059), steps field repaired to 3000, three-arm comparison
  re-summarised.
- `ec96c07` (#21) — tensor-array pin resolved: stay on `0.1.20.0` because
  BendTorch 2.1.0.0 imports it and no published BendTorch release imports
  `0.1.22.0`.
- `ee2e853` — `AGENTS.md` now requires every bug to be registered in
  `.local/issues-hit.md` and rendered with `make issues` to
  `.local/issues-hit.html` before the next task.
- `0411b27` (#22) — `make figures-check` plus a `figures` CI workflow. It
  regenerates into `FIGURES_OUT`, compares the six SVG and `index.html` byte for
  byte, and requires the six webp to exist. Webp bytes and pixels are not
  portable across ImageMagick builds, so they are deliberately not compared.

### Measured

- #22 CI: both `figures-check` jobs pass (33 s, 52 s), `make validate` 1h24m,
  `make check-long` 43m. Locally `make validate QUICK=1` passed (run 489, 44 s).
- The figure gate caught a real portability problem: two CI runs matched every
  SVG while all six webp differed, including a lossless/pixel comparison. The
  final gate compares only the portable files.
- `make issues`: 70 ledger entries, 15 fixed, 6 open. `.local/` stays local.

### Negative experiments, recorded locally, not published

- ANNA: a faithful k=1 implementation was verified against a NumPy finite
  difference (error ~9.4e-10). It is a structural no-op on the post-RMSNorm
  hidden (parallel rows, zero dy) and slightly harms a linear hidden over three
  seeds. No BendTorch PR.
- RAD-like three-arm probe: control / alignment / feedback / both on the
  periodic proxy with a label-derived frozen target (not DINOv2). Alignment
  dominates and hurts; feedback gives only a tiny CE gain; RAD never beats
  control. No upstream PR.
- bend#2172: a minimal loop reproducer and the exact checker errors were posted
  on the PR; a dependent-pair bridge was tried locally and hits affine reuse of
  the array. The depth-witness workaround is the only checked path.

### Upstream state

- `bendlang/bend#1934`: commented, asking that Base also state
  `fst(Array.get(T,a,i)) == a`; linked to this session.
- `bendlang/bend#2172` (draft) and `#2362` remain open, awaiting maintainers.
- `nuxyel/bend-ml#40` (draft, size-bounded round trip) and `#41` (masked
  scatter-add) remain open.
- `nuxyel/BendTorch#49` conflicts, `#50` is open and unreviewed. Nothing to
  merge locally.

### Next, in order

1. Wait for a maintainer response on #1934 / #2172 / #50. No small patch exists
   for the proof bridge without a Base law or a compiler rule.
2. The clean-CI prerequisite entry is closed: CI run `47318089645` passed every
   `make validate` stage on a clean runner. The remaining open ledger items are
   upstream compiler/environment records, not local code work.
3. A real RAD test would need a denoising task, a semantic frozen encoder,
   adaLN-style conditioning and a long budget. The current negative probes do
   not justify a BendTorch proposal.
4. Write the handoff again before stopping.
