# The k-means over a fixed dataset: the labels, the sizes and the inertia.
# The numbers are checked against NumPy by reference/test_cluster.py.
#
#| labels: 0 0 0 1 1 1
#| sizes: 3 3
#| inertia: 2.6666667
#| centre 0: 0.33333334 0.33333334
#| centre 1: 10.333333 10.333333
#| offset: 8388612 0 2
#| translated: 0 0 2
#| cancellation: 1 8388613
#| nearest: 1 0 0
import Base
import ../main.bend as Cluster

# A row of two numbers.
def row(a: F32, b: F32) -> List<&2, F32>:
  Con{a, Con{b, Nil{}}}

# The six rows: two tight groups, the first two rows are the start.
def sample() -> List<&2, List<&2, F32>>:
  Con{row(0.0, 0.0),
    Con{row(0.0, 1.0),
      Con{row(1.0, 0.0),
        Con{row(10.0, 10.0),
          Con{row(10.0, 11.0),
            Con{row(11.0, 10.0), Nil{}}}}}}}

# The model of the test: two clusters, two rounds.
def model() -> Cluster.Model:
  Cluster.fit(2n, 2n, sample())

# The centres of a model, out of it.
def centres_of(m: Cluster.Model) -> List<&2, List<&2, F32>>:
  match m:
    case Cluster.Model{centres, k}:
      centres

# A list of numbers, as text.
def cells_go(+xs: List<&2, Nat>, +acc: String) -> String:
  match xs:
    case Nil{}:
      acc
    case Con{h, t}:
      cells_go(t, String.append(acc, String.append(U32.show(U32.from_nat(h)), " ")))

# A list of numbers, as text.
def cells(+xs: List<&2, Nat>) -> String:
  cells_go(xs, "")

# The cells of a row, as text.
def row_text_go(+xs: List<&2, F32>, +acc: String) -> String:
  match xs:
    case Nil{}:
      acc
    case Con{h, t}:
      row_text_go(t, String.append(acc, String.append(F32.show(h), " ")))

# The cells of a row, as text.
def row_text(+xs: List<&2, F32>) -> String:
  row_text_go(xs, "")

# The labels of the rows.
def labels() -> List<&2, Nat>:
  Cluster.assign(centres_of(model()), sample())

# One Lloyd step starts at the exact mean; the last two residuals cancel.
def fixed_point(+x: F32) -> String:
  +xs = List.append(&2, List<&2, F32>, List.replicate(List<&2, F32>, 14n, row(x, 0.0)),
    Con{row(F32.sub(x, 1.0), 0.0), Con{row(F32.add(x, 1.0), 0.0), Nil{}}})
  +cs = centres_of(Cluster.fit(1n, 1n, xs))
  loss = Cluster.inertia(cs, xs, Cluster.assign(cs, xs))
  String.append(row_text(Cluster.centre_at(cs, 0n)), F32.show(loss))

def cancellation() -> List<&2, F32>:
  Cluster.means_of(Con{row(33554432.0, 8388613.0), Con{row(3.0, 8388613.0),
    Con{row(F32.neg(33554432.0), 8388613.0), Nil{}}}})

def nearest_cases() -> List<&2, Nat>:
  +z = row(0.0, 0.0)
  far = Cluster.nearest(Con{row(4.0e15, 0.0), Con{row(2.0e15, 0.0), Nil{}}}, z)
  tie = Cluster.nearest(Con{row(1.0, 0.0), Con{row(0.0, 1.0), Nil{}}}, z)
  Con{far, Con{tie, Con{Cluster.nearest(Nil{}, z), Nil{}}}}

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(String.append("labels: ", cells(labels())))
    IO.print(String.append("sizes: ", cells(Cluster.sizes(labels(), 2n))))
    IO.print(String.append("inertia: ", F32.show(Cluster.inertia(centres_of(model()), sample(), labels()))))
    IO.print(String.append("centre 0: ", row_text(Cluster.centre_at(centres_of(model()), 0n))))
    IO.print(String.append("centre 1: ", row_text(Cluster.centre_at(centres_of(model()), 1n))))
    IO.print(String.append("offset: ", fixed_point(8388612.0)))
    IO.print(String.append("translated: ", fixed_point(0.0)))
    IO.print(String.append("cancellation: ", row_text(cancellation())))
    IO.print(String.append("nearest: ", cells(nearest_cases())))
