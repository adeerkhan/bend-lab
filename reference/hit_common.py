"""Shared pieces of the HiT reference arms (v2-v4): data, patching and EMA sampling."""
import os

import numpy as np
import torch

DATA = os.path.expanduser("~/.cache/bend-lab/flowers")
EDGE, PATCH, GRID = 64, 8, 8
TOKENS, PDIM = GRID * GRID, PATCH * PATCH
AMIN = 0.05


def load(n=2048, nh=102):
    tr = np.fromfile(os.path.join(DATA, "flowers64-trainfull-gray.u8"), np.uint8).reshape(-1, EDGE, EDGE)[:n].astype(np.float32) / 255
    ho = np.fromfile(os.path.join(DATA, "flowers64-hold-gray.u8"), np.uint8).reshape(-1, EDGE, EDGE)[:nh].astype(np.float32) / 255
    return tr, ho


def patchify(x):
    B = x.shape[0]
    return x.reshape(B, GRID, PATCH, GRID, PATCH).permute(0, 1, 3, 2, 4).reshape(B, TOKENS, PDIM)


def unpatch(z):
    B = z.shape[0]
    return z.reshape(B, GRID, GRID, PATCH, PATCH).permute(0, 1, 3, 2, 4).reshape(B, EDGE, EDGE)


def modulate(x, sh, sc):
    return x * (1 + sc[:, None]) + sh[:, None]


def sample(model, x0, steps=32):
    model.eval()
    x = x0
    with torch.no_grad():
        for t in np.linspace(0, 1, steps + 1)[:-1]:
            tt = torch.full((x.shape[0],), float(t))
            pred, _ = model(x, tt, torch.zeros_like(tt))
            x = x + (pred - x) / max(1 - t, AMIN) * (1 / steps)
    return torch.clamp(x, 0, 1)
