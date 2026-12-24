# CPU copy-budget fixture. Observe both the output and the saved activation.
import Base
import bendtorch@2.1.0.0/main.bend as T
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

def cells(m: TA.ML<1n, 2n>) -> String:
  match m:
    case TA.ML{mat, xs}:
      List.show(&2, F32, v => F32.show(v), xs)

def observe(f: T.Fwd<Unit, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>>) -> IO(Unit):
  match f:
    case T.Fwd{p, y, s}:
      do IO<Unit>:
        IO.print(cells(TA.Mat.to_list(1n, 2n, y)))
        IO.print(cells(TA.Mat.to_list(1n, 2n, s)))

# The negative control in test_copy_budget.py discards the redundant twin.
def discard_twin(p: TA.MM2<1n, 2n>) -> TA.Mat<1n, 2n>:
  match p:
    case TA.MM2{a, b}:
      a

def forward(x: TA.Mat<1n, 2n>) -> IO(Unit):
  observe(T.Layer.fwd(Unit, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, TA.Mat<1n, 2n>, T.ReLU(1n, 2n), Unit{}, x))

def main() -> IO(Unit):
  x = TA.Mat.from_list(1n, 2n, Con{F32.neg(1.0), Con{3.0, Nil{}}})
  forward(x)
