"""Deterministic value patterns for the DiT probes."""
import numpy as np


def vals(n, start=0):
    return np.array([((i * 7) % 13 - 6) / 4 for i in range(start, start + n)], dtype=np.float32)


def vals2(n, start=0):
    return np.array([((i * i * 5 + i * 3) % 17 - 8) / 4 for i in range(start, start + n)], dtype=np.float32)


def tt(a, r, c):
    import torch
    return torch.tensor(a.reshape(r, c)).requires_grad_(True)


def lin(i, o, s):
    return tt(vals(o * i, s), o, i), tt(vals(o, s + 40), 1, o)
