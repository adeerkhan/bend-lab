# Fusing elementwise chains: what is measured, what the options are

**2026-12-07.** `docs/dense-math-plan.md` item 3 says "fuse only chains whose cost is traffic".
This note records the measurement behind that, the three ways to get it, and what I would pick.

## What is measured

`make bench-ew-chain` (`bench/ew_chain`), 4096x1024 per iteration, one thread, the fused and
three-pass versions from the same input, the output's column-sum checksum compared:

| chain | fused | three passes | |
|---|---:|---:|---:|
| three negations (traffic-bound) | 1.80 ms | 4.40 ms | **2.44x** |
| `silu, *3, +1` (exp-bound) | 18.20 ms | 20.60 ms | **1.13x** |

The second row is the interesting one. `F32.exp` costs ~4.5 ns a cell (it compiles to
`(f32)exp(double)`, bendlang/bend#2380), so a 4M-cell `silu` is ~19 ms of arithmetic against
~2 ms of traffic: there is nothing for fusion to save. Any chain with an activation, a softmax or
a sigmoid in it is in this regime today, and bendlang/bend#2380 changes the constant, not the
shape of the conclusion.

Inductor and Burn's fusion backend both make the first row cheap: they see a pointwise chain and
emit one loop. Neither makes the second row cheaper, because the cost is not the loops.

## Three ways to get it

1. **A fused layer per chain, written once.** `Ew.zip` already does two inputs into one pass; the
   real chains are `silu(g) * u`, `x + scale * y`, `mask ? a : b`. Each is a `Layer` with a
   `fwd`/`bwd` that reads its inputs and writes its outputs in one pass. No compiler change, no
   new concept; the cost is a handful of layers and their parity gates. The backward is where the
   subtlety is: it pays only if the forward's intermediate is *not* needed by it (otherwise the
   fused forward has to write it anyway, and the traffic is the same — measured: the SwiGLU
   backward would need `silu(g)`, so fusing it trades two passes for one extra `exp`).
2. **An in-place pass** (`Array.map_in_place` or a reused buffer). Saves the allocation and the
   page faults, keeps the traffic. Worth it for a chain of *unary* ops on one buffer; not the
   2.44x.
3. **A compiler fusion pass.** The honest general answer, and the largest: it needs the `Array`
   map loops to be visible, a fusion rule for pointwise chains, and a bit-exactness argument per
   fusion (elementwise fusion keeps each cell's order, so no banner is needed for the ones above —
   but a pass that reassociates would need one).

## What I would pick

**Start with (1), for the two chains that occur in the models we run, and gate each against the
two-pass version by checksum.** It is a day's work each, it needs nobody's permission, and it
lands the 2.4x where it exists. A compiler pass is the right long-term home, but it should be
proposed after two hand-written fusions show which rule it would need — and after #2380, because
until `exp` is not the bottleneck the fusion story is a 1.13x story on the chains people actually
care about.

## Open questions

- Does Bend's `Ew.map`/`Ew.zip` survive as the *only* interface, with fused chains as layers on
  top, or does the library want a `Chain` combinator (a record of ops) that a later pass can see?
  Functions are not `Data` in Bend, so a chain cannot be a list; that constrains the API and is
  part of why (1) is the cheap route.
- A fused chain's backward needs its forward's intermediates. The rule worth measuring: fuse only
  when the intermediate is dead after the next op (inference, masks, scales), or when the backward
  can recompute it cheaper than a write (small tensors).
- Where does the 2.44x actually land in a step? At training batch sizes the GEMM dominates; at
  decode the elementwise share is ~1% (measured). So the honest buyer is a memory-bound model
  (long context, small batch) and the case should be made on one.
