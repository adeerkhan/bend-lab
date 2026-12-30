"""The looped transformer's gradients against a PyTorch twin, on batch 0.

  reference/.venv/bin/python reference/test_looped_grads.py

`examples/looped_transformer/main.bend` runs its two middle blocks `passes`
times with shared weights, so its backward must meet each pass's own saved
activations, last pass first. One pass cannot show an order mistake; four can.
The deep arm applies eight blocks once each through its own stack layer, so it
is checked too. The binary's `grads` mode writes every parameter's gradient
after one forward and backward (no optimizer step), and this file compares each
number with autograd's from the same seeded weights, under BendTorch's
tolerance |x - torch| <= 1e-6 + 1e-5 * |torch|.

  --arms looped,deep   the arms to check
  --no-build           use the binaries already in .scratch/
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEND_SIDE = os.path.expanduser("~/.bend-side/2.0.38/bin/bend")
BEND = os.environ.get("BEND_BIN") or (BEND_SIDE if os.path.exists(BEND_SIDE)
                                      else os.path.expanduser("~/.bend/bin/bend"))
GUARD = os.path.join(ROOT, "scripts", "bend-guard.sh")
EXAMPLE = os.path.join(ROOT, "examples", "looped_transformer")
SCRATCH = os.path.join(ROOT, ".scratch")
sys.path.insert(0, os.path.join(EXAMPLE, "reference"))
import make_data  # noqa: E402

ATOL, RTOL = 1e-6, 1e-5
D, H, HD, FF, V, SL, B = 32, 4, 8, 64, 39, 66, 8
EPS, BASE, SEED = 1e-5, 10000.0, 12345
DEEP_BLOCKS = 8


def env() -> dict[str, str]:
    e = dict(os.environ, BEND_NO_TELEMETRY="1",
             BEND_LIB=os.path.join(ROOT, ".bend", "env"),
             BEND_MEM=os.environ.get("BEND_MEM", "2G"),
             TMPDIR=os.path.join(SCRATCH, "tmp"))
    os.makedirs(e["TMPDIR"], exist_ok=True)
    llvm = os.path.expanduser("~/.local/lib/llvm22")
    if os.path.isdir(llvm):
        e["LD_LIBRARY_PATH"] = llvm + (":" + e["LD_LIBRARY_PATH"]
                                       if e.get("LD_LIBRARY_PATH") else "")
    return e


# ---- the seeded weights, in the binary's flat order ----

def mix32(x: int) -> int:
    x &= 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 2146121005) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 2221713035) & 0xFFFFFFFF
    return x ^ (x >> 16)


def rand_f32(i: int, seed: int) -> np.float32:
    return np.float32(np.float32(mix32(seed ^ mix32(i)))
                      / np.float32(4294967296.0)) - np.float32(0.5)


def block_spec(name: str) -> list[tuple[str, tuple[int, ...]]]:
    return [(f"{name}.ln1", (D,)), (f"{name}.wq", (D, D)), (f"{name}.wk", (D, D)),
            (f"{name}.wv", (D, D)), (f"{name}.wo", (D, D)), (f"{name}.ln2", (D,)),
            (f"{name}.wg", (FF, D)), (f"{name}.wu", (FF, D)), (f"{name}.wd", (D, FF))]


def spec(arm: str) -> list[tuple[str, tuple[int, ...]]]:
    if arm == "deep":
        stack = [s for i in range(DEEP_BLOCKS) for s in block_spec(f"block{i}")]
        # flat_defs.bend's Mat<1, 92736> is nine blocks wide; the ninth is never read
        stack.append(("unused", (sum(int(np.prod(n)) for _, n in block_spec("")),)))
    else:
        stack = (block_spec("prelude") + block_spec("mid0") + block_spec("mid1")
                 + [("loop_norm", (D,))] + block_spec("coda"))
    return [("emb", (V, D))] + stack + [("ln_f", (D,)), ("head", (V, D))]


def split_flat(flat: np.ndarray, arm: str) -> dict[str, np.ndarray]:
    out, off = {}, 0
    for name, shape in spec(arm):
        n = int(np.prod(shape))
        out[name] = flat[off:off + n].reshape(shape)
        off += n
    if off != flat.size:
        raise SystemExit(f"{arm}: {flat.size} numbers, the twin has {off}")
    return out


# ---- the twin ----

def rmsnorm(x, g):
    return g * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def rope(x):
    inv = 1.0 / (BASE ** (torch.arange(0, HD, 2).float() / HD))
    ang = (torch.arange(x.shape[0]) % SL).float()[:, None] * inv[None, :]
    ang = torch.cat((ang, ang), dim=-1)[:, None, :]
    h = x.reshape(-1, H, HD)
    half = torch.cat((-h[..., HD // 2:], h[..., :HD // 2]), dim=-1)
    return (h * ang.cos() + half * ang.sin()).reshape(x.shape)


def heads(x):
    return x.reshape(B, SL, H, HD).transpose(1, 2)


def block(x, p, name):
    n1 = rmsnorm(x, p[f"{name}.ln1"])
    q = heads(rope(F.linear(n1, p[f"{name}.wq"])))
    k = heads(rope(F.linear(n1, p[f"{name}.wk"])))
    v = heads(F.linear(n1, p[f"{name}.wv"]))
    score = (q @ k.transpose(-1, -2)) * (1.0 / HD ** 0.5)
    mask = torch.tril(torch.ones(SL, SL, dtype=torch.bool))
    att = score.masked_fill(~mask, float("-inf")).softmax(-1) @ v
    h = x + F.linear(att.transpose(1, 2).reshape(B * SL, D), p[f"{name}.wo"])
    n2 = rmsnorm(h, p[f"{name}.ln2"])
    gated = F.silu(F.linear(n2, p[f"{name}.wg"])) * F.linear(n2, p[f"{name}.wu"])
    return h + F.linear(gated, p[f"{name}.wd"])


def twin_loss(p, arm: str, passes: int, x, y):
    h = p["emb"][x]
    if arm == "deep":
        for i in range(DEEP_BLOCKS):
            h = block(h, p, f"block{i}")
    else:
        start = block(h, p, "prelude")
        # the message is zero before the first pass, and RMSNorm(0) is 0
        h = block(block(start, p, "mid0"), p, "mid1")
        for _ in range(1, passes):
            z = start + rmsnorm(h, p["loop_norm"])
            h = block(block(z, p, "mid0"), p, "mid1")
        h = block(h, p, "coda")
    logits = F.linear(rmsnorm(h, p["ln_f"]), p["head"])
    last = torch.arange(B) * SL + (SL - 1)
    return F.cross_entropy(logits[last], y[last])


def twin(arm: str, passes: int, batch: np.ndarray):
    total = sum(int(np.prod(s)) for _, s in spec(arm))
    flat = np.array([rand_f32(i, SEED) for i in range(total)], dtype=np.float32)
    p = {name: torch.tensor(a.copy(), requires_grad=True)
         for name, a in split_flat(flat, arm).items()}
    x, y = (torch.tensor(part.astype(np.int64)) for part in np.split(batch, 2))
    loss = twin_loss(p, arm, passes, x, y)
    loss.backward()
    grads = {name: (torch.zeros_like(t) if t.grad is None else t.grad).numpy()
             for name, t in p.items()}
    return float(loss.detach()), grads


# ---- the comparison ----

def check(arm: str, passes: int, binary: str, data: str, tmp: str) -> bool:
    out_path = os.path.join(tmp, f"{arm}-p{passes}.bin")
    run = subprocess.run([binary, "grads", str(passes), data], capture_output=True, text=True,
                         env=dict(env(), LOOP_SEED=str(SEED), LOOP_LOAD="", LOOP_SAVE=out_path))
    if run.returncode != 0 or not os.path.exists(out_path):
        raise SystemExit(f"{binary} grads {passes} failed:\n{run.stdout[-800:]}{run.stderr[-800:]}")
    bend_loss = float(run.stdout.split()[1])
    bend = split_flat(np.fromfile(out_path, dtype="<f4"), arm)
    loss, grads = twin(arm, passes, np.fromfile(data, dtype=np.uint8))

    def ratio(got, want):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        return np.abs(got - want) / (ATOL + RTOL * np.abs(want))

    worst = float(ratio(bend_loss, loss))
    failed = [f"loss: bend {bend_loss} torch {loss}"] if worst > 1.0 else []
    for name, want in grads.items():
        r = float(ratio(bend[name], want).max())
        worst = max(worst, r if np.isfinite(r) else float("inf"))
        if not r <= 1.0:
            size = float(np.linalg.norm(want)) or 1.0
            gap = float(np.linalg.norm(bend[name].astype(np.float64) - want)) / size
            failed.append(f"{name}: {r:.3g}x the tolerance, relative error {gap:.3g}")
    label = "deep" if arm == "deep" else f"{arm}, {passes} pass{'es' if passes > 1 else ''}"
    print(f"{'ok  ' if not failed else 'FAIL'} {label}: loss {loss:.7f}, {len(grads)} gradients, "
          f"{len(failed)} outside, worst {worst:.3g} of the tolerance", flush=True)
    for line in failed[:8]:
        print(f"     {line}")
    return not failed


def build(arm: str) -> str:
    os.makedirs(SCRATCH, exist_ok=True)
    src, binary = os.path.join(EXAMPLE, "main.bend"), os.path.join(SCRATCH, "looped_grads")
    if arm == "deep":
        subprocess.run([sys.executable, os.path.join(EXAMPLE, "deep", "make_deep.py")],
                       check=True, capture_output=True)
        src, binary = os.path.join(SCRATCH, "looped_deep.bend"), binary + "_deep"
    if os.path.exists(binary):
        os.remove(binary)
    run = subprocess.run([GUARD, BEND, "-o", binary, src], env=env(),
                         capture_output=True, text=True, cwd=ROOT)
    if run.returncode != 0 or not os.path.exists(binary):
        raise SystemExit(f"{src} did not build:\n{run.stdout[-1200:]}{run.stderr[-1200:]}")
    return binary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="looped,deep")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "batch0.bin")
        with open(data, "wb") as f:
            rng = make_data.Rng(0)
            make_data.write_step(f, [make_data.sequence(rng, 8) for _ in range(B)])
        arms = args.arms.split(",")
        if args.no_build:
            binaries = [os.path.join(SCRATCH, "looped_grads" + ("_deep" if arm == "deep" else ""))
                        for arm in arms]
        else:
            # side by side: the two builds peak at 1.1 GB and 0.5 GB
            with ThreadPoolExecutor(2) as pool:
                binaries = list(pool.map(build, arms))
        for arm, binary in zip(arms, binaries):
            for passes in ((1,) if arm == "deep" else (1, 4)):
                ok = check(arm, passes, binary, data, tmp) and ok
    print("LOOPED GRADS PASS" if ok else "LOOPED GRADS FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
