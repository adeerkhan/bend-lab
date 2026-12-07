# `F32.exp`: the double round trip against the float overload

4,194,304 cells, one thread, `-O2`, values in [-2, 2]. The C lane emits
`(f32)exp(f32_unbox(x))` today (bendlang/bend#2380), while the GPU lane takes the float
overload. `make bench-exp-cost` writes this file.

Machine: Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44 · 28 CPUs

| | ms | ns/cell |
|---|---:|---:|
| `(f32)exp((double)x)` | 19.8 | 4.70 |
| `expf(x)` | 7.4 | 1.80 |
| `(f32)tanh((double)x)` | 9.1 | 2.20 |
| `tanhf(x)` | 7.3 | 1.70 |

**2.68x** on `exp`, **1.26x** on `tanh`.

Taken at load average 18.04.
