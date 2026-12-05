"""Small torch/numpy ops shared by the reference twins."""
import numpy as np
import torch

F = np.float32


def silu(x):
    return F(x / F(1.0 + np.exp(np.float32(-x))))


def rmsnorm(x, g):
    return g * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))


def heavy_tail(x):
    return torch.where(x >= 0, 1.0 + x, torch.reciprocal(1.0 - x))


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w
