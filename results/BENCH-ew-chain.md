# Elementwise chains: one fused pass against three

4096x1024 per iteration, one thread pinned, the same input to both, and the
output's column-sum checksum compared so the bits are gated. `make bench-ew-chain`
writes this file.

Machine: Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44 · 28 CPUs

| chain | fused | three passes | speedup |
|---|---:|---:|---:|
| silu | 18.20 ms | 20.60 ms | 1.13x |
| neg | 1.80 ms | 4.40 ms | 2.44x |

Taken at load average 1.84.
