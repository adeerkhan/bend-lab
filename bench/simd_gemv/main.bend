# A SIMD product inside Bend, as a library effect: y = W · x for one row, with the
# C lane using AVX2 and the JS lane the scalar loop. This is the prototype for
# bendlang/bend#2379.
#
# PROVEN: the bits. Seven shapes (m = 64/61/16/8, k = 36/37/35/1/4/5, so the tile
# tail, the rotation for k mod 4 != 0 and m not divisible by 8 all run) are cell
# for cell equal to tensor-array's own matmul_nt, on inexact values. The check
# bites: dropping the rotation in the AVX combine reports a mismatch.
#
# PENDING: the speed. The effect call goes through the IO work machinery, whose
# per-call cost could not be separated from the kernel on a machine at load 15-37;
# the numbers printed below are only meaningful pinned on an idle machine. If that
# overhead is large, it is itself an argument for #2379's shape -- a *pure* Array
# primitive, not an effect.

#   bend bench/simd_gemv/main.bend -o .scratch/simd_gemv
#   .scratch/simd_gemv +RTS --threads 1 -RTS
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

# Wp (m x k) = W (m x k) in the 8-wide tile order; run once per weight matrix
def pack(m: U32, k: U32, W: Array<F32>, Wp: Array<F32>) ->
  IO(Array<F32>):
  import "./gemv.c"
  import "./gemv.js"

# y (m) = Wp (m x k, packed) · x (k), into y's cells; the three arrays come back
def gemv(m: U32, k: U32, Wp: Array<F32>, x: Array<F32>, y: Array<F32>) ->
  IO(Array<F32> & (Array<F32> & Array<F32>)):
  import "./gemv.c"
  import "./gemv.js"

def ITERS() -> Nat: 2000n

def vals(+k: Nat, +i: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{(((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 11n)) - 5.0 : F32) / 3.0 : F32)), vals(q, Nat.add(i, 1n))}

# the first cell that differs, compared as words through lists, or m (all equal).
# One self-recursive walk with its fuel and all state as binders, matched left to right.
def walk(+left: Nat, xs: List<&2, F32>, ys: List<&2, F32>, +i: Nat, +ok: Bool) -> IO(Nat):
  match left xs ys ok:
    case 0n _ _ _:
      IO.pure(Nat, i)
    case 1n+q Nil{} _ _:
      IO.pure(Nat, i)
    case 1n+q Con{h, t} Nil{} _:
      IO.pure(Nat, i)
    case 1n+q Con{h, t} Con{+h2, t2} True{}:
      walk(q, t, t2, Nat.add(i, 1n), U32.is_eq(F32.bits(h), F32.bits(h2)))
    case 1n+q Con{h, t} Con{+h2, t2} False{}:
      IO.pure(Nat, i)

def lst1(~m: Nat, ml: TA.ML<1n, m>) -> List<&2, F32>:
  match ml:
    case TA.ML{mat, l}:
      l

def take3(~m: Nat, r: Array<F32> & (Array<F32> & Array<F32>)) -> TA.Mat<1n, m>:
  match r:
    case Tuple{w, Tuple{x, y}}:
      TA.Mat{y}

def take_ref(~m: Nat, ~k: Nat, r: TA.MMulNT<1n, k, m>) -> TA.Mat<1n, m>:
  match r:
    case TA.MMulNT{x, w, z}:
      z

def ca(-r: Nat, -c: Nat, m: TA.Mat<r, c>) -> Array<F32>:
  match m:
    case TA.Mat{a}:
      a

# one shape: the SIMD effect against tensor-array's product, cell by cell as words.
# The values are thirds, so no sum is exact and a different summation order shows.
def tuple1(r: Array<F32> & Array<F32>) -> Array<F32>:
  match r:
    case Tuple{a, b}:
      a

def shape(~m: Nat, ~k: Nat, u: Unit) -> IO(Unit):
  # k is needed twice (the row length and the gemv's argument), so it is taken as +
  do IO<Unit>:
    w1 : TA.Mat<m, k> <- IO.pure(TA.Mat<m, k>, TA.Mat.from_list(m, k, vals(Nat.mul(m, k), 0n)))
    w2 : TA.Mat<m, k> <- IO.pure(TA.Mat<m, k>, TA.Mat.from_list(m, k, vals(Nat.mul(m, k), 0n)))
    x1 : TA.Mat<1n, k> <- IO.pure(TA.Mat<1n, k>, TA.Mat.from_list(1n, k, vals(k, 5n)))
    x2 : TA.Mat<1n, k> <- IO.pure(TA.Mat<1n, k>, TA.Mat.from_list(1n, k, vals(k, 5n)))
    y0 : TA.Mat<1n, m> <- IO.pure(TA.Mat<1n, m>, TA.Mat.zeros(1n, m))
    wp : TA.Mat<m, k> <- IO.pure(TA.Mat<m, k>, TA.Mat.zeros(m, k))
    wp1 : Array<F32> <- pack(U32.from_nat(m), U32.from_nat(k), ca(m, k, w1), ca(m, k, wp))
    r : Array<F32> & (Array<F32> & Array<F32>) <- gemv(U32.from_nat(m), U32.from_nat(k), wp1, ca(1n, k, x1), ca(1n, m, y0))
    y : TA.Mat<1n, m> <- IO.pure(TA.Mat<1n, m>, take3(m, r))
    z : TA.Mat<1n, m> <- IO.pure(TA.Mat<1n, m>, take_ref(m, k, TA.Mat.matmul_nt(1n, k, m, 0n, x2, w2)))
    first : Nat <- walk(m, lst1(m, TA.Mat.to_list(1n, m, y)), lst1(m, TA.Mat.to_list(1n, m, z)), 0n, True{})
    IO.print("m=" ++ Nat.show(m) ++ " k=" ++ Nat.show(k) ++ " mismatch at " ++ Nat.show(first) ++ " of " ++ Nat.show(m))

# ---- timing at the decode shapes: 1 x 576 x 1536 and 1 x 1536 x 576 (SmolLM2-135M's FF) ----
# Both loops thread what the call returns, so neither rebuilds its operands inside the
# timed region. The weights are packed once, outside it.

def BI() -> Nat: 2000n

def bvals(+k: Nat, +i: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{(((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 11n)) - 5.0 : F32) / 3.0 : F32)), bvals(q, Nat.add(i, 1n))}

def bloop(~m: Nat, ~k: Nat, +n: Nat, r: Array<F32> & (Array<F32> & Array<F32>)) -> IO(Unit):
  match n:
    case 0n:
      IO.pure(Unit, Unit{})
    case 1n+q:
      match r:
        case Tuple{W, Tuple{x, y}}:
          do IO<Unit>:
            r2 : Array<F32> & (Array<F32> & Array<F32>) <- gemv(U32.from_nat(m), U32.from_nat(k), W, x, y)
            bloop(~m, ~k, q, r2)

def mloop(~m: Nat, ~k: Nat, +n: Nat, r: TA.MMulNT<1n, k, m>) -> IO(Unit):
  match n:
    case 0n:
      IO.pure(Unit, Unit{})
    case 1n+q:
      match r:
        case TA.MMulNT{x, w, z}:
          do IO<Unit>:
            r2 : TA.MMulNT<1n, k, m> <- IO.pure(TA.MMulNT<1n, k, m>, TA.Mat.matmul_nt(1n, k, m, 0n, x, w))
            mloop(~m, ~k, q, r2)

def wof(~m: Nat, ~k: Nat, am: TA.Mat<m, k>) -> Array<F32>:
  match am:
    case TA.Mat{a}:
      a

def xof(~k: Nat, am: TA.Mat<1n, k>) -> Array<F32>:
  match am:
    case TA.Mat{a}:
      a

def yof(~m: Nat, am: TA.Mat<1n, m>) -> Array<F32>:
  match am:
    case TA.Mat{a}:
      a

def bx(~k: Nat) -> TA.Mat<1n, k>: TA.Mat.from_list(1n, k, bvals(k, 5n))
def bw(~m: Nat, ~k: Nat) -> TA.Mat<m, k>: TA.Mat.fill(m, k, 1.0)
def by(~m: Nat) -> TA.Mat<1n, m>: TA.Mat.zeros(1n, m)

def product(~m: Nat, ~k: Nat, u: Unit) -> IO(Unit):
  do IO<Unit>:
    W1 : Array<F32> <- IO.pure(Array<F32>, wof(~m, ~k, bw(~m, ~k)))
    P1 : Array<F32> <- IO.pure(Array<F32>, wof(~m, ~k, TA.Mat.zeros(m, k)))
    Pp : Array<F32> <- pack(U32.from_nat(m), U32.from_nat(k), W1, P1)
    x1 : Array<F32> <- IO.pure(Array<F32>, xof(k, bx(~k)))
    y1 : Array<F32> <- IO.pure(Array<F32>, yof(m, by(~m)))
    t0 : Nat <- IO.now()
    bloop(~m, ~k, BI(), Tuple{Pp, Tuple{x1, y1}})
    t1 : Nat <- IO.now()
    IO.print("m=" ++ Nat.show(m) ++ " k=" ++ Nat.show(k)
      ++ " simd gemv per call us=" ++ Nat.show(Nat.div(Nat.mul(Nat.sub(t1, t0), 1000n), BI())))
    r0 : TA.MMulNT<1n, k, m> <- IO.pure(TA.MMulNT<1n, k, m>, TA.Mat.matmul_nt(1n, k, m, 0n, bx(~k), bw(~m, ~k)))
    t2 : Nat <- IO.now()
    mloop(~m, ~k, BI(), r0)
    t3 : Nat <- IO.now()
    IO.print("m=" ++ Nat.show(m) ++ " k=" ++ Nat.show(k)
      ++ " matmul_nt per call us=" ++ Nat.show(Nat.div(Nat.mul(Nat.sub(t3, t2), 1000n), BI())))

def all(u: Unit) -> IO(Unit):
  do IO<Unit>:
    shape(~64n, ~36n, Unit{})
    shape(~64n, ~37n, Unit{})
    shape(~61n, ~35n, Unit{})
    shape(~61n, ~36n, Unit{})
    shape(~16n, ~1n, Unit{})
    shape(~16n, ~4n, Unit{})
    shape(~8n, ~5n, Unit{})
    product(~1536n, ~576n, Unit{})
    product(~576n, ~1536n, Unit{})

def main() -> IO(Unit):
  all(Unit{})
