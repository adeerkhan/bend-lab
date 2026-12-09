# The SIMD primitive Bend needs: a spec, not a wish

**2026-12-09.** The per-op map and the probes behind it (this directory's plan, plus the
`bench/simd_gemv` and `bench/mm_ceiling` experiments) say the same thing everywhere: Bend's
dense math is scalar where the hardware is 8-wide. The measured case: a 1536x576 GEMV takes
478 us as tensor-array computes it, 82 us through an 8-wide C kernel that keeps the bits,
55 us for the kernel alone, and 53 us for MKL. This document states the primitive that
would put that 82 into the language, so the ask is implementable rather than a direction.

## Why a primitive at all

The C lane lowers Bend to C, so in principle it could vectorize any loop. Two things stop it:

- The sums are ordered and the compiler may not reassociate them (`#pragma clang fp
  contract(off)` is deliberate: the bits must not depend on the lane or the thread count).
  A vectorizer that keeps the order can still work, but it has to prove it, and that is a
  compiler project.
- A *function* cannot cross into C: `Ew.map(~f, ...)` is a template, and the foreign code
  would need `f` as C. So elementwise loops can only be vectorized by the compiler, not by
  a library primitive. A product is different: its inner loop is fixed arithmetic, so a
  primitive can state its meaning once and have C do it.

That is why this spec is about products only. Elementwise fusion and vectorization stay a
compiler matter (the plan's item 3 measures a 2.44x ceiling there).

## The primitive

```python
# For each j in [0, m): t = +0.0; for i in [0, k): t = t + a[from + i] * b[j * ld + i];
# acc[j] = acc[j] + t.  The sums are independent, so a lane never mixes two of them, and
# every t is summed left to right. Returns a, b and acc.
def Array.row_products(a: Array<F32>, b: Array<F32>, +from: U32, +k: U32, +m: U32, +ld: U32,
                       acc: Array<F32>) -> Array<F32> & Array<F32> & Array<F32>
```

- `a` is the row (k numbers from `from`), `b` is m rows of stride `ld` (a weight matrix),
  `acc` is m accumulators.
- It covers a GEMV (`m` outputs), a GEMM row block (call it per row of A), and an
  accumulating product (the `acc` in, the sum out), which is what a backward needs.
- The reference meaning is the plain Bend loop above, and it is what the tests compare
  against: the C lane may keep 8 lanes and unroll k, but each output cell's sum must be the
  reference's, term for term, in order. That is a stronger promise than a tolerance and it
  is the one BendTorch's laws are built on.

## The bits question, which has to be decided

Tensor-array today does not use a single running sum: `dotr` keeps four rotating sums and
combines them with a rotation at the end (`t8_comb`). So a primitive with the reference
above would *change* the numbers of every existing product.

- **Option A (no bits move):** the primitive's reference is `dotr`'s order, and the C lane
  reproduces it: 8 output cells per vector, four rotating accumulator vectors, the same
  rotation before the final combine. This is implemented and verified in
  `bench/simd_gemv`: seven shapes (k mod 4 = 0..3, m divisible by 8 and not) cell for cell
  equal to `matmul_nt`, and the check fails if the rotation is dropped. It reads a little
  oddly (a rotation on top of a vector) but it is exact and costs nothing measurable.
- **Option B (one banner):** the primitive is the simple left-to-right sum and tensor-array
  switches to it. Cleaner to implement and to reason about, and arguably more accurate (a
  single running sum has less rounding error than four partial ones on some inputs, more on
  others -- it is a different answer either way). It moves every recorded number in the
  repository once, which is a maintainer's call.

I would take A for the first primitive (it can land without invalidating a single gate) and
keep B as a separate discussion. The implementation is the same either way.

## What the C lane does

- 8 output cells per `__m256`, one accumulator vector per rotating sum (A) or one (B).
- k blocked so the weight rows for one 8-cell tile stay in L1: in `bench/mm_ceiling`, 8
  columns x 4 rows with both operands packed reached 73.4 GFLOP/s bit-identically, 4.1x
  Bend's 18 and 93% of the no-FMA cap.
- Packing the operands is a layout the caller keeps (a decode loop reuses its weights
  thousands of times). A first version that packed per call measured 1.75x instead of 5.8x.
- No FMA: `mul` then `add`, as the reference rounds each product before adding it.
- The JS lane is the reference loop, unchanged.

## Tests the primitive needs

1. Bit equality against the Bend reference on the shapes that cover the edges: k in
   {1, 4, 5, 7, 8, 9, 64, 576}, m in {1, 7, 8, 16, 61, 1536}, `ld > k` and `ld == k`, and
   accumulating versus not. Compare as words, not as floats. (Note: values that are exact
   in F32 -- quarters -- cannot see an ordering bug; use thirds.)
2. The mutation check: drop the rotation (A) or reverse two terms (B), and confirm test 1
   fails.
3. A performance floor on the reference machine, so a regression is visible: the GEMV at
   1536x576 under 120 us for a call of 2000 (today's Bend is 478, the C kernel 55).

## What it does not promise

It does not make a matmul fast by itself. Vectorizing across outputs without cache blocking
measured *slower* than the scalar loop (6.3 against 7.8 GFLOP/s at 1024^3), and the 73.4
GFLOP/s needs packed, blocked operands. The primitive is the width; the blocking is the
caller's kernel (tensor-array's `t8_*` already has the shape of one).
