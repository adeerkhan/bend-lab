# Decode step: one row, Bend against PyTorch

One row, SmolLM2-135M's width: `rms_norm(576)` -> `linear(576,1536)` -> `silu` ->
`linear(1536,576)`, weights built once, one thread pinned. `make bench-decode`
writes this file and `results/bench-decode.json`.

Machine: Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44 · 28 CPUs · torch 2.15.0+cpu

| step | Bend | PyTorch eager | Bend/PyTorch |
|---|---:|---:|---:|
| 4 ops, 1 row | 838.5 us | 180.3 us | 4.65x |

Taken at load average 1.96.
