# CUDA and the GPU lane

This is the practical guide for an agent that has a CUDA device and wants to
run Bend on it. It is not a claim that the whole lab is GPU-ready: most of the
corpus is CPU, and several gates are explicitly `unavailable` without CUDA.

## What the GPU lane is

Bend compiles one program. With a CUDA toolkit and the GPU packages, the same
source builds a binary whose `!` bangs run on the device; the same binary with
`+RTS --gpu off -RTS` runs them on the CPU threads. The workspace pins both
lanes in `bend.toml`:

```text
bendtorch@2.1.0.0          bendtorch-gpu@2.1.0.0
bend-ml-tensor-array@0.1.20.0   bend-ml-tensor-gpu@0.1.5.2
```

`bendtorch-gpu` is a separate package, not a flag on the CPU one. A layer that
only exists in `bendtorch` cannot be moved to the device by changing the
import.

## Check what this machine has

```sh
nvidia-smi
bend version
reference/.venv-rf/bin/python -c 'import torch; print(torch.cuda.is_available())'
printf '%s\n' "$CUDA_HOME" "$CUDA_PATH"
ls "$CUDA_HOME/include/nvrtc.h" "$CUDA_HOME/lib64/libnvrtc.so" "$CUDA_HOME/lib64/libcuda.so"
```

- `reference/.venv` is the CPU reference and is pinned to CPU torch.
- `reference/.venv-rf` is the CUDA reference. On a CPU-only machine
  `scripts/setup.sh` makes it a symlink to `.venv`; on a GPU machine it must be
  a real venv with a CUDA torch build. Do not symlink it there.
- `reference/.venv-rf` is what the CUDA gates use through `PYRF`.

## Environment

**This machine has CUDA.** Not a full toolkit, but the NVRTC package in
`~/.local/cuda-nvrtc` (RTX 5060 Laptop, driver 620.70.06). A bare `bend` finds
no toolkit and says so, because it looks only at `$CUDA_HOME`, `$CUDA_PATH`,
`/usr/local/cuda` and `/opt/cuda`; that message is a missed search path, never
evidence that the machine has no GPU. Never write "this machine has no CUDA
toolkit". The Makefile's `CUDA_CANDIDATES` already lists this package, so
`make gpu` finds it; a bare `bend` needs the variables exported:

```sh
export CUDA_HOME="$HOME/.local/cuda-nvrtc"
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$HOME/.local/lib/llvm22${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BEND_LIB="$PWD/.bend/env"
```

- `lib64`, not `lib`: the package stores `libnvrtc.so.13` in `lib64`.
- `~/.local/lib/llvm22` is needed here because the `clang` wrapper on PATH
  looks for its LLVM libraries under `~/opt/llvm-tree`, which does not hold
  `libLLVM.so.22.1`. Without it Bend reports "found clang, which fails
  --version" — a path problem, not a missing compiler. The Makefile's
  `LD_LIBRARY_PATH=$(CUDA_LIB)` alone is therefore not enough on this machine:
  export both, as above, when running a device gate by hand.
- `BEND_LIB` selects the workspace's pinned packages; `bendenv run -- bend ...`
  does the same through the lockfile.
- A full toolkit (`/usr/local/cuda`) also works; point `CUDA_HOME` there.

`scripts/bend-guard.sh` caps **host memory** only. It does not cap GPU memory
and does not provide a CUDA toolkit. Export the CUDA variables outside it:

```sh
BEND_MEM=9G scripts/bend-guard.sh bend program.bend -o /tmp/program
```

## Build and run

With a full toolkit and a working `clang`:

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bend program.bend -o /tmp/program
/tmp/program +RTS --gpu on -RTS
/tmp/program +RTS --gpu off -RTS     # same binary on the host threads
```

With the NVRTC-only package used here, use the compiler's C output and `gcc`:

```sh
bun "$HOME/.bend/bend2/main.ts" program.bend -o /tmp/program.c
gcc -O3 -DBEND_CUDA=1 -I"$CUDA_HOME/include" /tmp/program.c \
  -L"$CUDA_HOME/lib64" -lcuda -lnvrtc -lpthread -lm -o /tmp/program
LD_LIBRARY_PATH="$CUDA_HOME/lib64" /tmp/program +RTS --gpu-build
LD_LIBRARY_PATH="$CUDA_HOME/lib64" /tmp/program +RTS --gpu on -RTS
```

`+RTS --gpu-build` compiles the device modules once; `--gpu on` runs them.
A build that silently fell back to CPU is the failure to watch for: check
`ldd /tmp/program` for `libnvrtc`/`libcuda`, and watch `nvidia-smi` while the
program runs. An older gate once printed "on the GPU" for a CPU build when no
toolkit was found; do not trust the label without `ldd` and `nvidia-smi`.

## The CUDA gates

These five reference tests call `.cuda()`, Triton, or a CUDA-only probe:

```text
reference/test_mamba3_bf16_curve.py
reference/test_mamba3_cases.py
reference/test_mamba3_clamps.py
reference/test_mamba3_lanes.py
reference/test_mamba3_wrap.py
```

On a GPU machine, `make check` runs them. On a CPU machine `check_all.py`
prints `unavailable: needs CUDA/Triton` and counts them separately; it does not
count them as passes. Useful commands:

```sh
make mamba3-cases
make mamba3-clamps
make mamba3-lanes
make mamba-bf16-curve
make mamba3-wrap
```

The parent `make` target uses `reference/.venv/bin/python`; the tests spawn
`PYRF` for the CUDA work. Point `PYRF` at the CUDA venv if it is not the
default:

```sh
PYRF="$PWD/reference/.venv-rf/bin/python" make mamba3-lanes
```

Other device checks:

```sh
make session TASK=gpu-probe CMD="reference/.venv-rf/bin/python reference/gpu_probe.py"
BEND_LIB="$PWD/.bend/env" bend examples/language/mamba3/probe_bendtorch_gpu.bend -o /tmp/gpu_probe
```

`reference/gpu_probe.py` runs a 15 s CUDA matrix product and is the dashboard's
real GPU load. `probe_bendtorch_gpu.bend` compares the CPU and GPU linear bits
and prints the number of differing words.

## Rules

- **A lane is a banner, never a delta.** Keep CPU and GPU numbers separate;
  `make report TASK=... AGAINST=...` prints `lane changed` and keeps both.
- **Prove the device was used.** `ldd` must show the CUDA libraries and
  `nvidia-smi` must show the process. A label is not evidence.
- **Do not put only dense layers on the GPU around a CPU scan.** The host/device
  copies dominate; measure the whole step, not the layer.
- **A missing GPU prints `unavailable`.** Never a zero, never an estimate, and
  never a pass.
- **Do not loosen a gate to fit a device.** A smaller configuration comes down
  with its measured reason.
- **Timing needs an idle device.** One GPU job at a time; record the driver,
  CUDA version, toolkit path and the exact command.

## CI

The hosted `ubuntu-24.04` runner has no GPU. The five CUDA gates are
`unavailable` there by design, and the full check still exits 0. A real GPU
lane needs a self-hosted runner with the toolkit and a CUDA `reference/.venv-rf`;
that runner is not configured in `.github/workflows/ci.yml`. Do not mark a CUDA
gate as passed on the CPU runner; the honest status is `unavailable`.

## Troubleshooting

| symptom | cause and fix |
|---|---|
| `libnvrtc.so.13: cannot open shared object file` | `CUDA_HOME` points at a missing tree, or `LD_LIBRARY_PATH` is unset. The library is in `lib64`. |
| `no clang` / missing `libLLVM` | add `$HOME/.local/lib/llvm22` to `LD_LIBRARY_PATH`. |
| `torch.cuda.is_available()` is `False` | `reference/.venv-rf` is the CPU venv (often a setup symlink). Create a CUDA venv there. |
| `no CUDA-capable device` | driver or permissions; check `nvidia-smi`. |
| the program runs but `nvidia-smi` never shows it | it is a CPU build. Check `ldd` and rebuild with `CUDA_HOME` set. |
| the GPU step is slower at small sizes | expected; context and launch cost dominate. Use the CPU lane for tiny probes. |
