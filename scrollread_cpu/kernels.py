"""Projection kernels for CPU inputs of the published 17-plane readers."""

import numpy as np
import torch
from numba import njit, prange


@njit(cache=True, parallel=True)
def histogram(xx):
    # No 64-bit per-pixel index buffer. The output is the original integer type.
    b, d, n = xx.shape
    result = np.zeros((b * d, 256), np.int64)
    for k in prange(b * d):
        counts = result[k]
        for m in range(n):
            counts[xx[k // d, k % d, m]] += 1
    return result.reshape(b, d, 256)


@njit(cache=True, parallel=True)
def remap(x, tables, out):
    b, d, n = x.shape
    for k in prange(b * d):
        j = k // d
        tab = tables[j]
        for i in range(n):
            out[j, k % d, i] = tab[x[j, k % d, i]]


@njit(cache=True, parallel=True)
def both(features, att, out, count):
    b, d, n, _c = features.shape
    chunks = (n + count - 1) // count
    for outer in prange(chunks * b):
        row = outer // chunks
        lo = (outer % chunks) * count
        hi = min(n, lo + count)
        sums = out[row]
        f = features[row]
        a = att[row]
        for i in range(lo, hi):
            q = a[0, i]
            for j in range(16):
                e = f[0, i, j]
                sums[i, j] = e * q
                sums[i, 16 + j] = e
        for m in range(1, d):
            for i in range(lo, hi):
                p = a[m, i]
                for j in range(16):
                    h = f[m, i, j]
                    sums[i, j] += p * h
                    sums[i, 16 + j] = max(sums[i, 16 + j], h)


@njit(cache=True, parallel=True)
def partial_stats(x):
    b, n, c = x.shape
    size = max(128, 65536 // c)
    count = (n + size - 1) // size
    out = np.zeros((b, count, 2, c), dtype=np.float64)
    for chunk in prange(count * b):
        i = chunk // count
        ix = chunk % count
        beg = ix * size
        stop = min(n, beg + size)
        for k in range(beg, stop):
            for j in range(c):
                v = np.float64(x[i, k, j])
                out[i, ix, 0, j] += v
                out[i, ix, 1, j] += v * v
    return out


def histograms(x):
    """Counts per plane for the same scaling tables used by ScrollRead."""
    if x.ndim != 4 or x.device.type != "cpu" or x.dtype != torch.uint8 or not x.numel():
        raise ValueError("Requires nonempty 8-bit stacks on the CPU")
    return torch.from_numpy(histogram(x.contiguous().numpy().reshape(*x.shape[:2], -1)))


def scale(x, table):
    if (
        x.dtype != torch.uint8
        or x.device.type != "cpu"
        or x.ndim != 4
        or not x.numel()
        or table.device.type != "cpu"
        or table.shape != (len(x), 256)
        or table.dtype != torch.float32
    ):
        raise ValueError(
            "Expected CPU uint8 [batch, depth, height, width] and float32 [batch, 256]"
        )
    out = torch.empty(x.shape, dtype=torch.float32, device="cpu")
    remap(
        x.contiguous().numpy().reshape(*x.shape[:2], -1),
        table.contiguous().numpy(),
        out.numpy().reshape(*x.shape[:2], -1),
    )
    return out


def reduce_depth(features, att):
    """Compute both projections while the same feature rows are still in cache."""
    if (
        features.ndim != 5
        or features.device.type != "cpu"
        or features.dtype != torch.float32
        or not features.numel()
    ):
        raise ValueError("Expected nonempty 5D CPU float32 features")
    b, c, d, h, w = features.shape
    if (
        c != 16
        or att.shape != (b, 1, d, h, w)
        or att.dtype != torch.float32
        or att.device.type != "cpu"
    ):
        raise ValueError("Expected 16 features and one attention weight per voxel")
    z = features.permute(0, 2, 3, 4, 1).contiguous().numpy().reshape(b, d, h * w, c)
    a = att.contiguous().numpy().reshape(b, d, h * w)
    out = torch.empty((b, h, w, 32), dtype=torch.float32, device="cpu")
    both(z, a, out.numpy().reshape(b, h * w, 32), 256)
    return out.permute(0, 3, 1, 2)
