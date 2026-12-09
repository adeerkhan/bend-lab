# Where BendTorch fits: the measured answer

**2026-12-09.** Two weeks of measurements (the per-op map in `NOTES.md`, `dense-math-plan.md`)
all point one way, and this is the short version: what BendTorch is good for, what it is not,
and what would have to change in the language for the second list to shrink.

## The map

One thread, CPU 3, Bend 2.0.40, PyTorch 2.14.1, i7-14700HX (AVX2, no AVX-512).

| workload | Bend | PyTorch | |
|---|---:|---:|---|
| matmul 1024^3 | 18 GFLOP/s | 155 GFLOP/s | 8.6x behind |
| Conv2d 4x16x33x33 | 2.6 ms | 0.18 ms | ~15x behind (62x before the index fix) |
| LayerNorm / GroupNorm, 4096x1024 | ~13 ms | ~2.4 ms | ~6x behind |
| RMSNorm, same shape | 9 ms | 12 ms | **1.3x ahead** |
| attention, 8x64 GQA | 25 / 46 ms | 1.2 ms | 20x / 39x behind |
| decode step, 1 row | 659 us | 121 us | 5.5x behind |
| decode step, SIMD products | 126 us | 121 us | **level** |

## What the numbers say

- **The gap is the width of the arithmetic.** A blocked, packed, 8-wide kernel with Bend's
  exact sum order reaches 73 GFLOP/s where Bend today does 18 (`make bench-mm-ceiling`), and
  61 us against 363 on a decode GEMV. The machine's FMA peak is 155, so a bits-preserving
  kernel caps near half of MKL -- competitiveness, never parity.
- **Bend's design is not the problem.** The dispatcher is 7.5% of PyTorch's decode step, so
  a zero-dispatch runtime could not close an 8x gap; and at one row with the products
  vectorised, the step is level with eager PyTorch.
- **Where Bend already wins**: small ops with a reduction and no materialisation --
  `rms_norm` at 2.8x -- because PyTorch runs them as several aten ops with conversions
  (measured: 24 aten ops for one `rms_norm`, 9 of them copies). That advantage grows with
  chains of cheap ops and shrinks with tensor size.
- **Fusion is not the missing 10x.** A traffic-bound chain fuses 2.44x, but one with `silu`
  only 1.13x, and FlashAttention-style blocking is 1.1x in scalar C (and changes the bits).
- **Threads are not the missing 10x either.** An 8-way split of independent elementwise
  work gives 1.65x, because this machine's bandwidth does not scale with its cores.

## What it is for

BendTorch is a **typed, bit-exact tensor library** for work where reproducibility and
structure matter more than throughput: numerical research where a result must be the same on
every lane and thread count, models whose shapes are part of their specification, and
training code whose gradients can be checked against finite differences (the `gradcheck`
gate) rather than only against a reference implementation.

It is **not** a PyTorch replacement and should not be positioned as one: it has no
dispatcher, no dynamic shapes, no BLAS, one device back end and a small layer set. The
honest boundary is the file format: safetensors in and out (`torch/load.bend`,
`torch/save.bend`), so a Bend model can be trained here and evaluated there.

## What would change the picture

In order of leverage, all filed with measurements:

1. **A native float product primitive** (bendlang/bend#2379, specced in
   `docs/simd-primitive.md`): the 8-wide width, bits preserved. This moves every dense layer.
2. **`F32.exp` as `expf`** (bendlang/bend#2380): the C lane widens to double and back, 2.7x
   on the one op that dominates activations.
3. **A dense file write** (bendlang/bend#2381): checkpoints are one list cell per byte today.
4. **A safe read-only borrow for parallel lets** (bendlang/bend#1376): without it a row split
   pays a clone, which is why the par lanes above are the size they are.

## What to stop doing

Chasing per-op parity with PyTorch by rewriting library loops: the remaining gap is in the
compiler's code generation, and the library-level wins (conv indexing, pooling) are already
taken. The useful work left is upstream, or in making the library's guarantees easier to
use -- buffers and a train/eval mode (BendTorch#56) being the largest.
