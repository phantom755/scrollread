"""Trilinear CT sampling in native cube order. No interpolation of missing scan data."""

import numba
import numpy as np
import torch


@numba.njit(cache=True, inline="always")
def _base(table, wide, deep, shift, mask, i, j, k):
    cell = table[(i >> shift) * wide + (j >> shift) * deep + (k >> shift)]
    return (
        (cell << (3 * shift))
        + ((i & mask) << (2 * shift))
        + ((j & mask) << shift)
        + (k & mask)
    )


@numba.njit(cache=True, parallel=True, boundscheck=True)
def _planes(voxels, table, wide, deep, shift, x, y, z, nx, ny, nz, offsets, out):
    step = 1 << shift
    mask = step - 1
    one, half = np.float32(1), np.float32(0.5)
    n = x.shape[0]
    # A short span keeps output writes contiguous and reuses the neighboring voxels.
    for group in numba.prange((n + 127) // 128):
        start = 128 * group
        stop = min(n, start + 128)
        for m in range(len(offsets)):
            offset = offsets[m]
            for idx in range(start, stop):
                zp = z[idx] + offset * nz[idx]
                yp = y[idx] + offset * ny[idx]
                xp = x[idx] + offset * nx[idx]
                i, j, k = np.int64(zp), np.int64(yp), np.int64(xp)
                u, v, w = zp - np.float32(i), yp - np.float32(j), xp - np.float32(k)
                safe = (i & mask) != mask and (j & mask) != mask and (k & mask) != mask
                block = _base(table, wide, deep, shift, mask, i, j, k)
                total = np.float32(0.0)
                # Use the exact FP32 multiply and accumulation order of Scan._look_up.
                for a in range(2):
                    for b in range(2):
                        for c in range(2):
                            if safe:
                                pt = block + (a << (2 * shift)) + (b << shift) + c
                            else:
                                pt = _base(
                                    table, wide, deep, shift, mask, i + a, j + b, k + c
                                )
                            part = (
                                (u if a else one - u)
                                * (v if b else one - v)
                                * (w if c else one - w)
                            )
                            total += np.float32(voxels[pt]) * part
                out[m, idx] = np.uint8(min(max(total + half, one), np.float32(255.0)))


def planes(view, place, normal, offsets):
    """Match the CPU View API for standard ScrollRead surfaces. Validate before compiled access."""
    if (
        not offsets
        or place.ndim != 2
        or place.shape[0] != 3
        or place.shape != normal.shape
    ):
        raise ValueError("Expected nonempty offsets and matching XYZ arrays")
    if any(q.device.type != "cpu" or q.dtype != torch.float32 for q in (place, normal)):
        raise ValueError("Expected float32 place and unit normals on CPU")
    if (
        view.voxels.ndim != 1
        or view.voxels.device.type != "cpu"
        or view.voxels.dtype != torch.uint8
        or view.table.ndim != 1
        or view.table.device.type != "cpu"
        or view.table.dtype != torch.int64
    ):
        raise ValueError("Expected the CPU voxel and cube buffers")
    edge = int(view.edge)
    if edge < 2 or edge & (edge - 1):
        raise ValueError("Expected power-of-two cubes")
    grid = [(s + edge - 1) // edge for s in view.shape]
    table = view.table.numpy()
    if (
        len(grid) != 3
        or np.prod(grid) != len(table)
        or grid[2] != view.deep
        or grid[1] * grid[2] != view.wide
        or table.min() < 0
        or (int(table.max()) + 1) * edge**3 > view.voxels.numel()
    ):
        raise ValueError("Incorrect cube table")
    off = np.array(offsets, dtype=np.float32)
    reach = max(abs(t) for t in offsets) + 2
    if (
        off.ndim != 1
        or not np.isfinite(off).all()
        or min(view.shape) < 2 * reach + 2
        or not torch.isfinite(place).all()
        or not torch.isfinite(normal).all()
        or normal.abs().max() > 1.00001
        or reach > 1e4
        or max(view.shape) > 2**22
    ):
        raise ValueError("Nonfinite or unsafe scan coordinates")
    x, y, z = (
        p.clamp(reach, s - 2 - reach).contiguous().numpy()
        for p, s in zip(place, view.shape[::-1])
    )
    nx, ny, nz = normal.contiguous().numpy()
    out = torch.empty((len(off), len(x)), dtype=torch.uint8, device="cpu")
    _planes(
        view.voxels.numpy(),
        table,
        view.wide,
        view.deep,
        edge.bit_length() - 1,
        x,
        y,
        z,
        nx,
        ny,
        nz,
        off,
        out.numpy(),
    )
    return out
