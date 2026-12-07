# One decode step at SmolLM2-135M's width, one row: rms_norm(576) -> linear(576,1536) ->
# silu -> linear(1536,576), chained so the output is the next step's input. The weights are
# built once and threaded through the Fwd, as a decode loop does; only the 576-number gain is
# rebuilt per step.
#
#   bend bench/decode/main.bend -o .scratch/bench_decode
#   .scratch/bench_decode <iters> +RTS --threads 1 -RTS      # prints "iters= ms="
#
# reference/bench_decode.py builds it, times it against PyTorch, and refuses to record a run
# above the load ceiling.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import bendtorch@2.1.0.0/main.bend as T

def K() -> Nat: 576n
def M() -> Nat: 1536n

def one(r: Array<F32> & F32) -> IO(Unit):
  match r:
    case Tuple{a, v}:
      IO.print("")

def show1(m: TA.Mat<1n, M()>) -> IO(Unit):
  match m:
    case TA.Mat{a}:
      one(Array.get(F32, a, 0))

def showk(m: TA.Mat<1n, K()>) -> IO(Unit):
  match m:
    case TA.Mat{a}:
      one(Array.get(F32, a, 0))

# ---- the four ops ----

def rms_l() -> T.Layer<TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>>:
  T.RMSNorm(1n, K(), 0.00001)

def lin1() -> T.Layer<T.Lin<K(), M()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>>:
  T.Linear(1n, K(), M(), 0n)

def lin2() -> T.Layer<T.Lin<M(), K()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>>:
  T.Linear(1n, M(), K(), 0n)

def silu_l() -> T.Layer<Unit, TA.Mat<1n, M()>, TA.Mat<1n, M()>, TA.Mat<1n, M()>>:
  T.SiLU(1n, M())

def g0() -> TA.Mat<1n, K()>:
  T.Layer.zeros(TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>, rms_l())

def p1() -> T.Lin<K(), M()>:
  T.Layer.zeros(T.Lin<K(), M()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>, lin1())

def p2() -> T.Lin<M(), K()>:
  T.Layer.zeros(T.Lin<M(), K()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>, lin2())

type PR is Type:
  PR{p1: T.Lin<K(), M()>, p2: T.Lin<M(), K()>}

def y_rms(f: T.Fwd<TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>>) -> TA.Mat<1n, K()>:
  match f:
    case T.Fwd{pp, y, ss}:
      y

def y_l1(f: T.Fwd<T.Lin<K(), M()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>>) -> TA.Mat<1n, M()>:
  match f:
    case T.Fwd{pp, y, ss}:
      y

def y_l2(f: T.Fwd<T.Lin<M(), K()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>>) -> TA.Mat<1n, K()>:
  match f:
    case T.Fwd{pp, y, ss}:
      y

def y_silu(f: T.Fwd<Unit, TA.Mat<1n, M()>, TA.Mat<1n, M()>>) -> TA.Mat<1n, M()>:
  match f:
    case T.Fwd{pp, y, ss}:
      y

def pp_l1(f: T.Fwd<T.Lin<K(), M()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>>) -> T.Lin<K(), M()>:
  match f:
    case T.Fwd{pp, y, ss}:
      pp

def pp_l2(f: T.Fwd<T.Lin<M(), K()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>>) -> T.Lin<M(), K()>:
  match f:
    case T.Fwd{pp, y, ss}:
      pp

# ---- one step, then the loop ----

def step5(p1: T.Lin<K(), M()>, f2: T.Fwd<T.Lin<M(), K()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>>) -> T.Two<PR, TA.Mat<1n, K()>>:
  match f2:
    case T.Fwd{pp, y, ss}:
      T.Two{PR{p1, pp}, y}

def step3(p1: T.Lin<K(), M()>, y1: TA.Mat<1n, M()>, p2: T.Lin<M(), K()>) -> T.Two<PR, TA.Mat<1n, K()>>:
  step5(p1, T.Layer.fwd(T.Lin<M(), K()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>, lin2(), p2, y_silu(T.Layer.fwd(Unit, TA.Mat<1n, M()>, TA.Mat<1n, M()>, TA.Mat<1n, M()>, silu_l(), Unit{}, y1))))

def step4(f1: T.Fwd<T.Lin<K(), M()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>>, p2: T.Lin<M(), K()>) -> T.Two<PR, TA.Mat<1n, K()>>:
  match f1:
    case T.Fwd{pp, y, ss}:
      step3(pp, y, p2)

def step2(p1: T.Lin<K(), M()>, p2: T.Lin<M(), K()>, x: TA.Mat<1n, K()>) -> T.Two<PR, TA.Mat<1n, K()>>:
  step4(T.Layer.fwd(T.Lin<K(), M()>, TA.Mat<1n, K()>, TA.Mat<1n, M()>, TA.Mat<1n, K()>, lin1(), p1, y_rms(T.Layer.fwd(TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>, TA.Mat<1n, K()>, rms_l(), g0(), x))), p2)

def step(r: PR, x: TA.Mat<1n, K()>) -> T.Two<PR, TA.Mat<1n, K()>>:
  match r:
    case PR{p1, p2}:
      step2(p1, p2, x)

# the state is the pair, matched as a parameter, so the recursion needs no helper
def loop(+k: Nat, st: T.Two<PR, TA.Mat<1n, K()>>) -> T.Two<PR, TA.Mat<1n, K()>>:
  match k st:
    case 0n _:
      st
    case 1n+q T.Two{r, x}:
      loop(q, step(r, x))

def show(t: T.Two<PR, TA.Mat<1n, K()>>) -> IO(Unit):
  match t:
    case T.Two{r, x}:
      showk(x)

def read_n(ps: Maybe<&2, Nat>) -> Nat:
  match ps:
    case Some{n}:
      n
    case None{}:
      100n

def run(+n: Nat) -> IO(Unit):
  do IO<Unit>:
    x0 : TA.Mat<1n, K()> <- IO.pure(TA.Mat<1n, K()>, TA.Mat.fill(1n, K(), 1.0))
    t0 : Nat <- IO.now()
    res : T.Two<PR, TA.Mat<1n, K()>> <- IO.pure(T.Two<PR, TA.Mat<1n, K()>>, loop(n, T.Two{PR{p1(), p2()}, x0}))
    t1 : Nat <- IO.now()
    IO.print("iters=" ++ Nat.show(n) ++ " ms=" ++ Nat.show(Nat.sub(t1, t0)))
    show(res)

def args_of(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{s, Nil{}}}:
      run(read_n(Nat.read(s)))
    case _:
      IO.print("usage: bench_decode <iters>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    args_of(args)
