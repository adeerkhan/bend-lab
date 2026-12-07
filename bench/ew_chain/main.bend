# Three elementwise ops over 4096 x 1024, as three passes and as one, from the same input.
#
#   bend bench/ew_chain/main.bend -o .scratch/bench_ew_chain
#   .scratch/bench_ew_chain <iters> +RTS --threads 1 -RTS
#
# The chain is f3(f2(f1(x))) with f1 = silu, f2 = *3, f3 = +1, applied once per iteration to
# the previous output, so no input is rebuilt inside the timed loop. `fused` applies the three
# per cell in one pass; `unfused` is three `Ew.map` passes with two materialised intermediates.
# Both print the sum of the output's column sums, so the bits are compared and not assumed.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import bendtorch@2.1.0.0/main.bend as T

def R() -> Nat: 4096n
def C() -> Nat: 1024n

def one(r: Array<F32> & F32) -> IO(Unit):
  match r:
    case Tuple{a, v}:
      IO.print("")

def f1(+x: F32) -> F32:
  T.silu_v(x)

def f2(+x: F32) -> F32:
  (x * 3.0 : F32)

def f3(+x: F32) -> F32:
  (x + 1.0 : F32)

def f123(+x: F32) -> F32:
  f3(f2(f1(x)))

# the traffic-bound control: the same three passes with no transcendental in them
def n1(+x: F32) -> F32:
  (0.0 - x : F32)

def n2(+x: F32) -> F32:
  (0.0 - x : F32)

def n3(+x: F32) -> F32:
  (0.0 - x : F32)

def n123(+x: F32) -> F32:
  n3(n2(n1(x)))

def fused_step(x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  T.Ew.map(~f123, R(), C(), x)

def unfused_step(x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  h1 = T.Ew.map(~f1, R(), C(), x)
  h2 = T.Ew.map(~f2, R(), C(), h1)
  T.Ew.map(~f3, R(), C(), h2)

def nfused_step(x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  T.Ew.map(~n123, R(), C(), x)

def nunfused_step(x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  h1 = T.Ew.map(~n1, R(), C(), x)
  h2 = T.Ew.map(~n2, R(), C(), h1)
  T.Ew.map(~n3, R(), C(), h2)

def nfused_loop(+k: Nat, x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  match k:
    case 0n:
      x
    case 1n+q:
      nfused_loop(q, nfused_step(x))

def nunfused_loop(+k: Nat, x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  match k:
    case 0n:
      x
    case 1n+q:
      nunfused_loop(q, nunfused_step(x))

def fused_loop(+k: Nat, x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  match k:
    case 0n:
      x
    case 1n+q:
      fused_loop(q, fused_step(x))

def unfused_loop(+k: Nat, x: TA.Mat<R(), C()>) -> TA.Mat<R(), C()>:
  match k:
    case 0n:
      x
    case 1n+q:
      unfused_loop(q, unfused_step(x))

def fold(xs: List<&2, F32>, +acc: F32) -> F32:
  match xs:
    case Nil{}:
      acc
    case Con{+h, t}:
      fold(t, (acc + h : F32))

def ck(r: TA.MColSum<R(), C()>) -> F32:
  match r:
    case TA.MColSum{dy, gb}:
      fold(T.ml_list(1n, C(), TA.Mat.to_list(1n, C(), gb)), 0.0)

# the sum of the 1024 column sums: cheap, and any cell that differs moves it
def checksum(m: TA.Mat<R(), C()>) -> F32:
  ck(TA.Mat.col_sums(R(), C(), m))

def show(+tag: String, +ms: Nat, m: TA.Mat<R(), C()>) -> IO(Unit):
  IO.print(tag ++ " ms=" ++ Nat.show(ms) ++ " sum=" ++ U32.show(T.bits(checksum(m))))

def run(+n: Nat) -> IO(Unit):
  do IO<Unit>:
    x0 : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, TA.Mat.fill(R(), C(), 1.0))
    t0 : Nat <- IO.now()
    a : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, fused_loop(n, x0))
    t1 : Nat <- IO.now()
    show("fused", Nat.sub(t1, t0), a)
    y0 : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, TA.Mat.fill(R(), C(), 1.0))
    t2 : Nat <- IO.now()
    b : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, unfused_loop(n, y0))
    t3 : Nat <- IO.now()
    show("unfused", Nat.sub(t3, t2), b)
    p0 : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, TA.Mat.fill(R(), C(), 1.0))
    t4 : Nat <- IO.now()
    c : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, nfused_loop(n, p0))
    t5 : Nat <- IO.now()
    show("neg-fused", Nat.sub(t5, t4), c)
    q0 : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, TA.Mat.fill(R(), C(), 1.0))
    t6 : Nat <- IO.now()
    d : TA.Mat<R(), C()> <- IO.pure(TA.Mat<R(), C()>, nunfused_loop(n, q0))
    t7 : Nat <- IO.now()
    show("neg-unfused", Nat.sub(t7, t6), d)

def read_n(ps: Maybe<&2, Nat>) -> Nat:
  match ps:
    case Some{n}:
      n
    case None{}:
      5n

def args_of(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{s, Nil{}}}:
      run(read_n(Nat.read(s)))
    case _:
      IO.print("usage: bench_ew_chain <iters>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    args_of(args)
