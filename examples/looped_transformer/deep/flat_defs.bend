# ---- flat-parameter eight-block stack (local deep-arm control) ----
def FP() -> Type:
  TA.Mat<1n, 92736n>

def FS() -> Type:
  List<&1, BlockS()>

def BCELLS() -> U32:
  T.Layer.count(BlockP, A(D()), A(D()), BlockS(), Block())

def f_array(p: FP()) -> Array<F32>:
  match p:
    case TA.Mat{a}:
      a

def flat_pair_bind(-Z: Type, r: BlockP & Array<F32>,
  k: BlockP -> Array<F32> -> Z) -> Z:
  match r:
    case (p, a):
      k(p, a)

def flat_load_bind(-Z: Type, r: T.PA<BlockP>,
  k: BlockP -> Array<F32> -> Z) -> Z:
  match r:
    case T.PA{p, xs, next}:
      k(p, xs)

def flat_load_at(arr: Array<F32>, +off: U32) -> BlockP & Array<F32>:
  flat_load_bind(BlockP & Array<F32>, T.Layer.load(BlockP, A(D()), A(D()), BlockS(), Block(),
    T.Layer.zeros(BlockP, A(D()), A(D()), BlockS(), Block()), arr, off),
    p => xs => (p, xs))

def flat_fwd_bind(-Z: Type, r: T.Fwd<BlockP, A(D()), BlockS()>,
  acc: List<&1, BlockS()>,
  k: A(D()) -> List<&1, BlockS()> -> Z) -> Z:
  match r:
    case T.Fwd{p, y, s}:
      k(y, Con{s, acc})

def flat_fwd_go(+k: Nat, +off: U32, arr: Array<F32>, x: A(D()),
  acc: List<&1, BlockS()>) -> T.Fwd<FP(), A(D()), FS()>:
  match k:
    case 0n:
      T.Fwd{TA.Mat{arr}, x, acc}
    case 1n+q:
      flat_pair_bind(T.Fwd<FP(), A(D()), FS()>, flat_load_at(arr, off),
        bp => arr2 => flat_fwd_bind(T.Fwd<FP(), A(D()), FS()>,
          T.Layer.fwd(BlockP, A(D()), A(D()), BlockS(), Block(), bp, x), acc,
          y => acc2 => flat_fwd_go(q, (off + BCELLS() : U32), arr2, y, acc2)))

def flat_bwd_bind(-Z: Type, r: T.Bwd<BlockP, A(D())>,
  k: A(D()) -> BlockP -> Z) -> Z:
  match r:
    case T.Bwd{p, dx, g}:
      k(dx, g)

def match_stored(-Z: Type, r: T.PA<BlockP>, k: Array<F32> -> Z) -> Z:
  match r:
    case T.PA{p, xs, next}:
      k(xs)

# last block first: `k` blocks are left, so the one to do is block k - 1, and its
# state is the head of the list (flat_fwd_go leaves the newest there)
def flat_bwd_go(+k: Nat, ss: FS(), dy: A(D()),
  arr: Array<F32>, g: Array<F32>) -> T.Bwd<FP(), A(D())>:
  match k ss:
    case 0n _:
      T.Bwd{TA.Mat{arr}, dy, TA.Mat{g}}
    case 1n+q Nil{}:
      T.Bwd{TA.Mat{arr}, dy, TA.Mat{g}}
    case 1n++q Con{s, st}:
      +off = (U32.from_nat(q) * BCELLS() : U32)
      flat_pair_bind(T.Bwd<FP(), A(D())>, flat_load_at(arr, off),
        bp => arr2 => flat_pair_bind(T.Bwd<FP(), A(D())>, flat_load_at(g, off),
          bgp => gkeep => flat_bwd_bind(T.Bwd<FP(), A(D())>,
            T.Layer.bwd(BlockP, A(D()), A(D()), BlockS(), Block(), bp, s, dy, bgp),
            dx => bg => match_stored(T.Bwd<FP(), A(D())>,
              T.Layer.store(BlockP, A(D()), A(D()), BlockS(), Block(), bg, gkeep, off),
              g2 => flat_bwd_go(q, st, dx, arr2, g2)))))

def flat_step_bind(r: T.Step<FP()>,
  k: FP() -> FP() -> T.OptState<FP()> -> T.Step<FP()>) -> T.Step<FP()>:
  match r:
    case T.Step{p, g, st}:
      k(p, g, st)

def flat_step(+op: T.Opt, p: FP(), g: FP(), st: T.OptState<FP()>) -> T.Step<FP()>:
  flat_step_bind(T.Layer.step(FP(), TA.Mat<1n, 92736n>, TA.Mat<1n, 1n>,
    TA.Mat<1n, 92736n>, T.LinearNB(1n, 92736n, 1n, 0n), op, p, g, st),
    q => gg => ss => T.Step{q, gg, ss})

def Flat() -> T.Layer<FP(), A(D()), A(D()), FS()>:
  T.Layer{
    p => x => flat_fwd_go(8n, (0 : U32), f_array(p), x, Nil{}),
    p => ss => dy => g => flat_bwd_go(8n, ss, dy, f_array(p), f_array(g)),
    op => p => g => st => flat_step(op, p, g, st),
    u => TA.Mat.zeros(1n, 92736n),
    p => T.Mat.dump(1n, 92736n, p),
    p => xs => off => T.Mat.restore(1n, 92736n, p, xs, off),
    p => xs => off => T.Mat.store(1n, 92736n, p, xs, off),
    u => U32.from_nat(92736n)
  }

