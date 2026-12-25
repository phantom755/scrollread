"""How well is known text read? Looks up the reading of one set of surfaces at the places of another one with labels.

The labels were drawn on a published surface. Every labelled point of it is a point of the scan, and there the reading
of whichever automatic winding passes is taken. Where none passes, nothing was read. bench/known.py gives the scores
without these places, and once more with them ("everywhere"), where the ink that was not read counts as missed.
"""

import numpy as np
from scipy.spatial import cKDTree

NEAR = 8.0  # voxels from a surface within which a point lies on the same sheet


def measure(value, ink, levels=65536):
    """Area under the ROC curve, average precision, and false ink where 80 % of the ink is found. value: 0 to 1."""
    grey = np.clip(np.asarray(value, np.float64) * (levels - 1), 0, levels - 1).round().astype(np.int64)
    a = np.bincount(grey[ink], minlength=levels).astype(float)
    b = np.bincount(grey[~ink], minlength=levels).astype(float)
    if not a.sum() or not b.sum():
        return np.nan, np.nan, np.nan
    roc = ((a * (np.cumsum(b) - b)).sum() + 0.5 * (a * b).sum()) / (a.sum() * b.sum())
    right, wrong = np.cumsum(a[::-1]), np.cumsum(b[::-1])
    precision = (np.diff(np.r_[0, right]) * right / np.maximum(right + wrong, 1)).sum() / a.sum()
    k = min(np.searchsorted(right, 0.8 * a.sum()), levels - 1)
    return roc, precision, wrong[k] / b.sum()


def locate(points, surfaces, near=NEAR, neighbours=6):
    """Where on these surfaces do points of the scan lie? points: [n, xyz].

    Gives for each the number of the surface (-1: none passes), row and column in nodes, and the distance in voxels.
    """
    low, high = points.min(0) - 40, points.max(0) + 40
    where, nodes = [], []
    for number, surface in enumerate(surfaces):
        with np.errstate(invalid="ignore"):
            inside = surface.there & (surface.points > low).all(-1) & (surface.points < high).all(-1)
        rows, columns = np.nonzero(inside)
        if len(rows):
            where.append(np.stack([np.full(len(rows), number), rows, columns], 1))
            nodes.append(surface.points[rows, columns])
    best = np.full(len(points), np.inf)
    out = np.full(len(points), -1), np.zeros(len(points)), np.zeros(len(points)), best
    if not where:
        return out
    where, nodes = np.concatenate(where), np.concatenate(nodes)
    reach = 1.1 * max(s.step for s in surfaces)
    away, index = cKDTree(nodes).query(points, neighbours, distance_upper_bound=np.hypot(reach, near), workers=-1)
    grids = [np.pad(s.points, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan) for s in surfaces]
    for k in range(neighbours):
        found = np.isfinite(away[:, k])
        number, row, column = where[index[found, k]].T
        p, node = points[found], nodes[index[found, k]]
        down, along = np.empty((2, len(p), 3))
        for surface in np.unique(number):
            here, grid = number == surface, grids[surface]
            r, c = row[here] + 1, column[here] + 1
            for vector, (i, j) in ((down, (1, 0)), (along, (0, 1))):
                first, second = grid[r + i, c + j] - grid[r, c], grid[r, c] - grid[r - i, c - j]
                vector[here] = np.nanmean(np.stack([first, second]), 0) if len(first) else 0
        with np.errstate(invalid="ignore", divide="ignore"):
            offset = p - node
            a, b, m = (down * down).sum(1), (along * along).sum(1), (down * along).sum(1)
            u, v = (offset * down).sum(1), (offset * along).sum(1)
            det = a * b - m * m
            dr, dc = (b * u - m * v) / det, (a * v - m * u) / det
            distance = np.linalg.norm(offset - dr[:, None] * down - dc[:, None] * along, axis=1)
            good = (np.abs(dr) <= 0.75) & (np.abs(dc) <= 0.75) & (distance <= near)
        at = np.nonzero(found)[0]
        better = good & (distance < best[at])
        at = at[better]
        out[0][at], out[1][at], out[2][at] = number[better], (row + dr)[better], (column + dc)[better]
        best[at] = distance[better]
    return out


def looked_up(maps, number, row, column):
    """The values of the maps (one per surface) at these places, 0 where nothing was read."""
    out = np.zeros(len(number), np.uint8)
    for surface in np.unique(number[number >= 0]):
        here = number == surface
        picture = maps[surface]
        per = picture.about["pixels_per_node"]
        y, x = (row[here] * per).astype(int), (column[here] * per).astype(int)
        top, left = max(y.min(), 0), max(x.min(), 0)
        part = picture.read(top, y.max() + 1, left, x.max() + 1)
        good = (y >= top) & (x >= left) & (y - top < part.shape[0]) & (x - left < part.shape[1])
        values = np.zeros(len(y), np.uint8)
        values[good] = part[y[good] - top, x[good] - left]
        out[here] = values
    return out
