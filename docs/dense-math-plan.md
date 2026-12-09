# Dense math and elementwise: what to build next

**2026-12-07.** The per-op map (`docs/NOTES.md`, 2026-12-06 and 2026-12-07) says where Bend
stands against PyTorch. This document answers the next question: given static shapes, affine
ownership, bit-identical results across lanes and threads, no BLAS and a compiler that emits
scalar C, which techniques transfer, which cannot, and what to build first.

Machine: Intel i7-14700HX, 28 threads, AVX2 (no AVX-512), one core pinned to CPU 3 for every
run. Bend 2.0.40; PyTorch 2.14.1+cpu; GCC 16.2.1 for the C probes. Every number below comes
from a command recorded with it; raw outputs stay in the local ledger.

## 1. Three claims, measured

### a. The fusion ceiling

Three elementwise passes over 4096x1024 (negate, three times), one thread:

| | per chain of 3 passes |
|---|---:|
| Bend, three `Ew.map` passes | 6.6 ms |
| C, three separate passes | 2.8 ms |
| C, one fused pass | 1.1 ms |

So a fused, vectorised kernel is **5.9x** faster than what Bend does today for the same
arithmetic, and 2.5x faster than the same three passes without fusion. Bend at
`+RTS --threads 16` is unchanged (32 ms): none of these kernels has a `par` lane.

At a decode step the same work is 2.0 us (rms_norm) + 6.0 us (silu) per layer, against
816 us of GEMV per layer, so fusion is worth about **1%** of a decode step. It matters for
large, memory-bound chains, not for small ones.

### b0. The decode step with SIMD products: level with PyTorch

The 5.8x GEMV, put into the whole four-op step (`rms_norm(576)` -> `linear(576,1536)` -> `silu` ->
`linear(1536,576)`, one row, the weights packed once, the two products through the C effect and
the norm and silu through BendTorch's layers), one thread pinned, load ~0.4:

| | us a step |
|---|---:|
| BendTorch layers (`make bench-decode`) | 659 |
| PyTorch eager (same run, one thread) | 120.8 |
| the SIMD-effect step | **126** |

So at one row the step goes from 5.46x behind to 1.05x behind -- level -- with the products
bit-identical to tensor-array's. Two things it does not mean: the effect is foreign C (a
`Layer.fwd` is pure, and a foreign def must return `IO(...)`, so this cannot be a real `Layer`
without a language change), and the JS lane was not exercised. It is the first workload in this
map where Bend's design is level with PyTorch, and it is the one the 2.8x rms_norm already
hinted at: small ops, one row, no BLAS advantage to give away.

### b. The SIMD ceiling

Two kernels, same summation order per output cell (ascending k), `-ffp-contract=off`,
`max|diff| = 0` against the scalar result:

| shape | kernel | time | rate |
|---|---|---:|---:|
| GEMV 1536x576 (one row) | Bend, today | 404 us | 8.8 GB/s |
| | scalar C, 4 accumulators | 249 us | 14.2 GB/s |
| | AVX2, 8 outputs x k-block 64, packed | **74 us** | **48.0 GB/s** |
| | PyTorch (cblas_sgemv) | 53.4 us | 66 GB/s |
| matmul_nt 1024^3 | Bend, today (scalar, 8 cells) | 118 ms | 18 GFLOP/s |
| | scalar C, 4 accumulators, i-j-k | 288 ms | 7.4 GFLOP/s |
| | AVX2, 8 outputs, no blocking | 363 ms | 5.9 GFLOP/s |
| | PyTorch (MKL) | 13.8 ms | 155 GFLOP/s |

Three readings. First, the decode GEMV is **reconstructible within 1.4x of MKL** with a
hand-written AVX2 kernel that keeps the bits: 404 us -> 74 us, a 5.5x win, and the packed
weights cost 1.4 us to build. Second, **SIMD without cache blocking is a regression** at
1024^3 (5.9 against Bend's own 18 GFLOP/s): the win needs packing plus an i-blocked
micro-kernel, which is a BLAS-class kernel, not a pragma. Third, the arithmetic: MKL's
155 GFLOP/s is the FMA peak on this machine, and a kernel restricted to separate mul and add
caps at half of that for the same vector width, so the bit-exact ceiling is ~78 GFLOP/s
(derived, not measured) against Bend's 18 today: about 4x is available without changing the
numerics.

### c0. The elementwise parallel ceiling

Before giving the elementwise kernels a `par` lane, the ceiling: 30 passes over 4096x1024, one
array sequentially against 8 independent arrays of 512x1024 in a parallel let per pass (sharing
nothing, so no clone or join is paid for), 16 threads over cores 0-15, load ~4.9:

| | ms for 30 passes |
|---|---:|
| sequential, one array | 43 |
| 8 tasks in parallel | **26** (1.65x) |

So the ceiling is 1.65x, not the 8x the core count suggests: the passes are memory-bound, and
this machine's bandwidth does not scale with its cores (480 MB in 43 ms is 11 GB/s on one core,
18 GB/s on eight). A safe split would pay a clone (~0.63 of a pass, measured) and a join on top of
that, so the lane would be worth less than the 2.44x fusion already gives. The elementwise `par`
lane is rejected on this evidence, and the same bandwidth ceiling explains why a two-way split of
a norm measured 1.65x on 16 threads.

### c. Threads at decode

`split_depth(4, 1, 1536, 576) = 0`: a one-row product is 884k multiply-adds, below the
2^23 threshold, so `par` is ignored by construction. Timed: `matmul_nt(1, 576, 1536, par)`
is 116 ms for 200 calls at `par` 0 and `par` 4, on 1 thread and on 16. The split axis is
rows, and a one-row product has none.

The same split, on square products, is a policy problem rather than a threshold one. `par` is a
`Nat` chosen where the layer is built; the thread count is chosen when the binary runs. Min of
five runs at load ~2, `demo/bench_matmul.bend` (`1 thread` pinned to CPU 3; `16 threads`
unpinned, because pinning them all to one core is not a threaded measurement):

| n | 1 thread par 0 / 2 / 4 | 16 threads par 0 / 2 / 4 |
|---|---:|---:|
| 256 | 2 / 3 / 3 ms | 2 / 3 / 2 ms |
| 512 | 19 / 23 / 25 ms | 17 / 13 / **10** ms (1.7x) |
| 1024 | 156 / 173 / 182 ms | 142 / 92 / **55** ms (2.6x) |

So one binary gives up 1.7-2.6x when run on 16 threads, or pays 11-32% when run on one.

**It cannot be fixed at run time with this layer API.** I tried reading `IO.thread_count()` and
passing it down: it does not compile, for a structural reason. `Seq` and `Fork` take their layers
as comptime arguments (`~la: Layer<...>`), so a layer whose `par` depends on a runtime value is
not comptime and cannot be composed. `par` is a compile-time constant by construction;
`IO.thread_count()` exists (bendlang#971, completed — it returns 1, 16 and 28 for `--threads 1`,
`--threads 16` and no flag here), but the layer API cannot consume it.

The workable policy is a build per lane, which is what `scripts/bench.sh` does now: the 1-thread
block runs `smol_block_par0` (the same file with `PAR` set to 0) and the threaded lanes run the
tuned build, the same way `scripts/block.sh` already writes the 360M and 1.7B variants. Checked at
16 threads under load 21, where both builds share the load: 923 ms per 3 steps at `par` 8 against
4009 ms at `par` 0, so the tuned depth is worth 4.3x there and must not be given up.

Making `par` a runtime choice means carrying the split depth in the layer's state or in its `fwd`
arguments, which is a library change rather than a harness one — and exactly the kind of thing a
Burn-style autotuner would want.

## 2. What a small-op cost looks like in PyTorch

`torch.nn.functional.rms_norm` on 4096x1024 runs **24 aten ops**, nine of them conversions or
copies (`to`, `_to_copy`, `copy_`); `layer_norm` runs **7**, one of them the kernel. That is
the measured reason Bend's single-pass `rms_norm` is ahead (2.0 us against 5.6 us) while
`layer_norm` is 6x behind: at small sizes the winner is decided by op count and layout
conversions, not by the reduction. It is also the one place where Bend's design is
structurally ahead, and it is a *chain* effect, so it compounds with depth.

## 2b. How to reproduce

The probes are local (`bendtorch-perf/.scratch/`); the commands and the environment are
what the numbers above are traceable to. All runs pinned with `taskset -c 3`, torch with
`torch.set_num_threads(1)`.

```
# (a) fusion: 4096x1024, three negations
bend ew_chain.bend -o ew_chain && taskset -c 3 ./ew_chain +RTS --threads 1 -RTS
gcc -O3 -mavx2 ew_fused.c -o ew_fused && taskset -c 3 ./ew_fused

# (b) SIMD: scalar 4-accumulator, naive AVX2, tiled AVX2; mul+add only
gcc -O3 -mavx2 -ffp-contract=off -fno-tree-vectorize vec_ceiling.c -o vec_ceiling
gcc -O3 -mavx2 -ffp-contract=off -fno-tree-vectorize vec_tile.c -o vec_tile
taskset -c 3 ./vec_ceiling && taskset -c 3 ./vec_tile

# (c) threads: split_depth, then the product at par 0 and 4
bend par_gemv.bend -o par_gemv && taskset -c 3 ./par_gemv +RTS --threads 16 -RTS

# decode step and the torch sides
bend decode_step.bend -o decode_step && taskset -c 3 ./decode_step +RTS --threads 1 -RTS
taskset -c 3 reference/.venv/bin/python decode_ref.py
# or, for the step with the weights built once (the harness that supersedes the scratch pair):
taskset -c 3 make bench-decode     # refuses above MAX_LOAD=1.0; FORCE=1 records the load
```

The aten-op counts come from `torch.profiler` on one `F.rms_norm` and one `F.layer_norm`
call at 4096x1024, counting events whose name starts with `aten::`.

## 2c. Attention fusion is not the 10x it was assumed to be

`make bench-attn-ceiling` (`bench/attn_ceiling/kernel.c`, scalar C, one head, hd 64, min of
the runs):

| t | scores | materialized (Bend's form) | naive online | blocked (FlashAttention's) | max rel |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.3 MB | 1.6 ms | 2.5 ms (0.64x) | 1.6 ms (1.04x) | 1.0e-3 |
| 1024 | 4.2 MB | 28.6 ms | 40.2 ms (0.71x) | 25.7 ms (1.11x) | 2.6e-3 |
| 4096 | 67.1 MB | 450.1 ms | 626.9 ms (0.72x) | 395.1 ms (1.14x) | 9.9e-3 |

Two things this corrects. First, **naive online softmax is slower than materializing** (0.64-0.72x):
it rescales the output accumulator on every key, so it does roughly twice the arithmetic for a
memory saving that does not matter yet. The blocked form (one rescale per block of keys) is the
only version that wins, and it wins **1.04-1.14x**, not 10x: at hd 64 the dot products dominate,
and the score matrix is a few percent of the time even at t = 4096 where it is 67 MB. Second,
**the bits move**: 1e-3 to 1e-2 relative at the output, because the online form rounds a different
sequence of rescalings. A fused attention is therefore a banner, not a drop-in, under BendTorch's
bit-exact promise.

So attention's 20-39x gap against PyTorch is not the materialized score matrix. It is the
efficiency of the dots and the per-head slicing around them -- the same SIMD story as every other
product -- and the memory argument only becomes dominant at contexts far past what this probe
covers. The fused kernel is worth having for memory at long context; it is not the performance fix,
and the plan should not spend a week on it expecting one.

## 3. The plan, ranked

1. **A tiled vectorised GEMV, with packed weights.** Owner: compiler (a vector type) or a
   small intrinsic kernel behind the existing FFI, with tensor-array storing the packed
   layout. Gain: measured, 5.5x on the decode GEMV at load 1.7 (55 us against Bend's 404),
   bits identical, within 1.05x of MKL's 53. Projected from those parts, the decode step
   (one rms_norm, these two products, one silu) would be about 120 us against PyTorch
   eager's 180, i.e. ahead rather than 4.65x behind; the projection is arithmetic on
   measured parts, not a run.
   Cost: a vector abstraction plus a packing pass, 1-2 days. Risk: the packed layout must
   live with the weights (or be built on first use), and every product that uses it must keep
   its k order.
2. **A blocked SIMD GEMM.** Owner: compiler upstream. Measured since this plan was
   written (`make bench-mm-ceiling`): a blocked AVX2 kernel (8 columns x 4 rows, packed
   operands, four rotating accumulators per cell, no FMA) does 1024^3 in **29.3 ms = 73.4
   GFLOP/s** with `max|diff| = 0` against the scalar loop, **4.1x Bend's 18** and 93% of the
   derived no-FMA cap (~78). Packing the two operands costs 4.5-6.4 ms, once per weight.
   Cost: the kernel is ~90 lines of C; expressing it in Bend needs the primitive in #2379,
   plus threading on top. Risk: without FMA the ceiling is half of MKL's, so this buys
   competitiveness, never parity.
3. **Fused elementwise chains, where the chain is memory-bound.** Owner: bend-lab /
   BendTorch. Measured since this plan was written (`make bench-ew-chain`, 4096x1024, one
   thread, the same input to both sides and the output's column-sum checksum compared):
   **2.44x** for three negations (1.80 ms fused against 4.40 ms), but only **1.13x** for
   `silu, *3, +1` (18.20 against 20.60 ms). The reason is that `F32.exp` costs about 4.5 ns
   a cell here, so a 4M-cell `silu` is ~18 ms of arithmetic against ~2 ms of traffic: the
   chain is exp-bound and fusion has nothing to save. The earlier 5.9x was an exp-free
   chain. So the case is narrow — residual, bias, scale and mask chains — and an activation
   chain is not one. Cost: medium. Risk: none to the bits if each cell keeps its order,
   which elementwise fusion does by construction.
4. **State: non-trainable buffers and a train/eval mode.** Owner: BendTorch design, then
   implementation. Gain: not a speed number: it is what makes BatchNorm, dropout at
   inference and honest checkpoints possible. Cost: medium-high (the `Layer` record).
   Risk: API and laws.
5. **Nothing else.** The remaining gaps (attention fusion, checkpoint export) are already
   named in the analysis and are not dense-math work.

## 4. Rejected, and why

- **Link BLAS.** It would close the gap today and abandon the premise that the math stays in
  Bend; the maintainer has been explicit about that. It is also what makes the fast C++
  reference implementations fast: their own GEMM fallbacks are scalar loops.
- **TensorIterator-style broadcasting and strided views.** Static shapes already give what it
  recovers at run time; a view is a copy under affine ownership, and the copy is the cost the
  elementwise measurements show.
- **Dynamic autograd.** A different project, and the affine `fwd`/`bwd` pair is the feature.
- **A `par` lane for the norms.** Measured at 1.65x on 16 threads for two halves, and the
  disjoint-output write needs `Array.join`, which is `@unsafe` and would propagate through
  `Layer`.
- **Threads for decode.** `split_depth` blocks it by construction and the split axis is rows.
- **Fusion as a decode optimisation.** 1% of the step.

## 5. Three experiments, sized

Each is one question with a pass/fail, and each keeps the bits.

1. **Tiled GEMV in the fast lane.** A `Vec8`-style tile kernel for `matmul_nt` with `n = 1`,
   weights packed once. Size: 1-2 days. Command: the decode harness
   (`bendtorch-perf/.scratch/decode_step.bend`, `decode_ref.py`) plus `make check-ops`.
   Pass: decode step <= 120 us (from 824; torch is 119) and `max|diff| = 0` against the
   current kernel on the ops gate.
2. **Blocked SIMD GEMM.** The ceiling is measured in C (`make bench-mm-ceiling`): 73.4
   GFLOP/s bit-identical. A Bend implementation is the work: from #2379's primitive to a
   4x8 micro-kernel with packed panels. Size: 1-2 weeks. Command: `make bench-mm-ceiling`
   for the ceiling, `reference/bench_matmul.py` for the real kernel. Pass: >= 40 GFLOP/s at
   1024^3 (2.2x today) with the bits of the scalar kernel unchanged, or a declared banner
   saying which; the C ceiling says 73 is reachable without FMA.
3. **Fused elementwise pass.** One kernel for a chain of elementwise ops on the same shape.
   Built and measured: `bench/ew_chain` and `make bench-ew-chain`, which compares the fused
   and three-pass versions of both chains and fails if the checksums differ. Result: 2.44x
   for the traffic-bound chain, 1.13x for the one with `silu` in it. Pass condition now
   reads: fuse only chains whose cost is traffic, and prove it with the probe's two rows
   before writing the pass.

## 6. The recommendation

**Build experiment 1.** It is the only measured win that is large (5.5x), cheap (1-2 days),
bit-identical, and aimed at the workload where Bend's design should compete; it brings the
decode GEMV to within 1.4x of MKL. **Stop** chasing dense-math parity with loop tweaks inside
BendTorch: the matmul ceiling is the compiler's to raise, naive SIMD without blocking
regresses (measured), and the elementwise op-count advantage only compounds if the chains
stay small and fused.
