# Attention: materialized against online softmax (scalar C, one head, hd 64)

`make bench-attn-ceiling` writes this file; raw output stays local.

Machine: Linux-7.3.8-300.fc45.x86_64-x86_64-with-glibc2.44 · 28 CPUs

| t | scores | materialized | naive online | blocked (FlashAttention) | max rel |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.3 MB | 1.6 ms | 2.5 ms (0.64x) | 1.6 ms (1.04x) | 0.00104 |
| 1024 | 4.2 MB | 28.6 ms | 40.2 ms (0.71x) | 25.7 ms (1.11x) | 0.00256 |
| 4096 | 67.1 MB | 450.1 ms | 626.9 ms (0.72x) | 395.1 ms (1.14x) | 0.00993 |

Taken at load average 5.97.
