"""Unrolled surfaces: loading them, which way is in, and cutting the scan along them.

A surface is a folder in the tifxyz format: x.tif, y.tif and z.tif give a point of the scan for every node of a flat
grid, meta.json how dense the grid is, and confidence.tif (optional, percent) how sure a point is.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F

TORN = 1.8  # two neighbouring nodes that lie more than this times the usual distance apart are not one sheet


class Surface:
    """name, points [rows, columns, xyz] (NaN where there are none), step = voxels from node to node, sure = percent,
    down = 1 if the rows follow each other toward higher z, -1 if toward lower."""

    def __init__(self, folder, least=0, scale=1.0):
        """least: leave out nodes that are less sure than this. scale: factor on the coordinates."""
        folder = Path(folder)
        self.name, self.folder = folder.name, folder
        points = [tifffile.imread(folder / f"{axis}.tif").astype(np.float32) for axis in "xyz"]
        points = np.stack(points, -1)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if not meta.get("scale"):
            raise ValueError(f"{folder / 'meta.json'} gives no scale, the nodes for a voxel")
        self.step = scale / meta["scale"][0]
        there = np.isfinite(points).all(-1) & (points > 0).all(-1)
        points *= scale
        points[~there] = np.nan
        sure = folder / "confidence.tif"
        self.sure = tifffile.imread(sure) if sure.exists() else None
        if self.sure is not None and self.sure.dtype.kind == "f":  # some programs write 0 to 1
            self.sure = (self.sure * 100).round().astype(np.uint8)
        self.points, self.there = points, connected(points, self.step)
        rise = (points[1:, :, 2] - points[:-1, :, 2])[self.there[1:] & self.there[:-1]]
        self.down = -1 if len(rise) and np.median(rise) < 0 else 1
        self.wanted = self.there if self.sure is None or not least else self.there & (self.sure >= least)  # to be read
        self.chosen = None  # nodes: only the tiles that reach into these are read, but each of them as a whole

    def area(self, um):
        """Square centimetres that are to be read."""
        nodes = self.wanted if self.chosen is None else self.wanted & self.chosen
        return float(nodes.sum()) * (self.step * um * 1e-4) ** 2


def connected(points, step):
    """Nodes whose neighbours are where a continuous sheet has them."""
    there = np.isfinite(points[..., 0])
    filled, torn = np.nan_to_num(points), np.zeros(there.shape, bool)
    for axis in (0, 1):
        first = tuple(slice(None, -1) if k == axis else slice(None) for k in (0, 1))
        second = tuple(slice(1, None) if k == axis else slice(None) for k in (0, 1))
        far = np.linalg.norm(filled[second] - filled[first], axis=-1) > TORN * step
        far &= there[second] & there[first]
        torn[second] |= far
        torn[first] |= far
    return there & ~torn


def fitted(points, there, width=1.0):
    """The noise of single nodes taken off, and gaps filled from around them: a plane is fitted around every node.

    Gives the points and the unit normals, as the grid turns (rows x columns). Where a hole or the end of the sheet is
    near, a plane goes on straight, while a mean of the neighbours would bend toward them.
    """
    held = np.where(there[..., None], points, 0).astype(np.float32)
    middle = held[there].mean(0) if there.any() else np.zeros(3, np.float32)
    held = np.where(there[..., None], held - middle, 0).astype(np.float32)

    def plane(width):
        reach = np.arange(-int(4 * width + 0.5), int(4 * width + 0.5) + 1, dtype=np.float32)
        bell = np.exp(-0.5 * (reach / width) ** 2)
        bell /= bell.sum()
        line = [bell, bell * reach, bell * reach**2]  # weights for the 0th, 1st and 2nd moment
        moment = lambda a, i, j: cv2.sepFilter2D(a, cv2.CV_32F, line[j], line[i], borderType=cv2.BORDER_CONSTANT)
        share = there.astype(np.float32)
        weight, u, v = moment(share, 0, 0), moment(share, 1, 0), moment(share, 0, 1)
        uu, uv, vv = moment(share, 2, 0), moment(share, 1, 1), moment(share, 0, 2)
        some = np.maximum(weight, 1e-9)
        value, down, along = (moment(held, i, j) / some[..., None] for i, j in ((0, 0), (1, 0), (0, 1)))
        u, v, uu, uv, vv = u / some, v / some, uu / some, uv / some, vv / some
        # around the centre of the neighbours that are there; a little more stiffness where they lie on one side only
        a, b, c = uu - u * u + 0.02 * width**2, uv - u * v, vv - v * v + 0.02 * width**2
        down, along = down - value * u[..., None], along - value * v[..., None]
        det = (a * c - b * b)[..., None]
        slopes = (down * c[..., None] - along * b[..., None]) / det, (along * a[..., None] - down * b[..., None]) / det
        return value - slopes[0] * u[..., None] - slopes[1] * v[..., None], *slopes, weight

    near, down, along, weight = plane(width)
    thin = weight < 0.05
    if thin.any():
        for fine, coarse in zip((near, down, along), plane(6 * width)):
            fine[thin] = coarse[thin]
    normal = np.cross(along, down)
    return near + middle, normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)


def axis_of(surfaces, known=None, apart=400):
    """The axis of a scroll, as a function that gives (y, x) at heights z.

    known: some points (z, y, x) on it. Without them it is the middle of the surfaces. For a piece of a winding that is
    not the axis, but it lies on the same side of the sheet, which is bent around the axis.
    """
    if known is None:
        points = np.concatenate([s.points[s.there][:: 1 + s.there.sum() // 20000] for s in surfaces])
        band = points[:, 2] // apart
        parts = [points[band == k] for k in np.unique(band)]
        known = [(part[:, 2].mean(), *np.median(part[:, 1::-1], 0)) for part in parts]
    z, y, x = np.array(sorted(known), float).T  # np.interp wants rising heights
    return lambda height: (np.interp(height, z, y), np.interp(height, z, x))


def inward(surfaces, axis=None, small=2e6):
    """1 or -1 for every surface: the factor that turns its normals toward the axis of the scroll. And the names of
    those for which this is not sure.

    axis: see `axis_of`; without it, it is found for every surface from its own bend. A surface that does not show
    clearly where the axis is, or that is smaller than `small` square voxels (1.5 cm2 at 8.64 um), follows the others
    if these agree.
    """
    share, size = [], []
    for surface in surfaces:
        every = max(1, int(np.sqrt(surface.there.sum() / 20000)))
        there = surface.there[::every, ::every]
        points, normal = (a[there] for a in fitted(surface.points[::every, ::every], there))
        size.append(surface.there.sum() * surface.step**2)
        share.append(0.5)
        if len(points):
            y, x = (axis or axis_of([surface]))(points[:, 2])
            side = normal[:, 0] * (x - points[:, 0]) + normal[:, 1] * (y - points[:, 1])
            share[-1] = float((side > 0).mean())
    share, size = np.array(share), np.array(size)
    clear = (np.abs(share - 0.5) > 0.3) & (size > small)
    alike = np.average(share[clear] > 0.5, weights=size[clear]) if clear.any() else 0.5
    if alike > 0.9 or alike < 0.1:
        share = np.where(clear, share, alike)
    unsure = [s.name for s, v in zip(surfaces, share) if s.there.any() and abs(v - 0.5) <= 0.3]
    return [1 if v > 0.5 else -1 for v in share], unsure


def prepared(surface, sign, box, size):
    """The part of a surface that a tile needs, smoothed and with its normals: work for the processor, done ahead.

    box: rows and columns (top, bottom, left, right) in pixels of the flat picture; pixel (0, 0) is node (0, 0)
    size: voxels per pixel
    """
    per = surface.step / size
    top, bottom, left, right = box
    rows, columns = surface.there.shape
    a, b = max(int(top / per) - 4, 0), min(int(bottom / per) + 6, rows)
    c, d = max(int(left / per) - 4, 0), min(int(right / per) + 6, columns)
    there = surface.there[a:b, c:d]
    if b - a < 3 or d - c < 3 or not there.any():
        return None
    points, normal = fitted(surface.points[a:b, c:d], there)
    middle = points[there].mean(0)
    layers = np.concatenate([points - middle, normal * sign, there[..., None]], -1, dtype=np.float32)
    # positions of the pixels on this piece of the grid, from -1 to 1
    y = (np.arange(top, bottom, dtype=np.float32) / per - a) * 2 / (b - a - 1) - 1
    x = (np.arange(left, right, dtype=np.float32) / per - c) * 2 / (d - c - 1) - 1
    return (
        torch.from_numpy(layers).permute(2, 0, 1)[None],
        middle.astype(np.float32),
        torch.from_numpy(y),
        torch.from_numpy(x),
    )


def laid(piece, device):
    """Where the pixels of a prepared piece lie in the scan: points and unit normals [xyz, pixels], and which of them
    are on papyrus [rows, columns]."""
    layers, middle, y, x = piece
    layers = layers.to(device, non_blocking=True)
    y, x = y.to(device, non_blocking=True), x.to(device, non_blocking=True)
    grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)[None]
    fine = lambda part, mode, rim: F.grid_sample(part, grid, mode=mode, align_corners=True, padding_mode=rim)[0]
    papyrus = fine(layers[:, 6:], "bilinear", "zeros")[0] > 0.98
    place = fine(layers[:, :3], "bicubic", "border").view(3, -1) + torch.from_numpy(middle).to(device)[:, None]
    normal = fine(layers[:, 3:6], "bilinear", "border").view(3, -1)
    return place, normal / normal.norm(dim=0, keepdim=True).clamp(min=1e-6), papyrus


def cut(piece, size, offsets, view):
    """The scan along a prepared piece: uint8 [planes, rows, columns], 0 where there is no papyrus; and where there is.
    Where a surface goes on beyond the scan, there is none.

    offsets: distance of the planes from the surface in pixels, positive = toward the axis
    """
    place, normal, papyrus = laid(piece, view.device)
    papyrus &= view.holds(place).view_as(papyrus)
    planes = view.planes(place, normal, [o * size for o in offsets]).view(len(offsets), *papyrus.shape)
    return torch.where(papyrus, planes, 0), papyrus


def cubes_near(points, there, reach, scan):
    """The cubes of the scan that lie within `reach` voxels of these nodes, as a set of (z, y, x). A surface may go on
    beyond the scan; there it is the cubes at the rim, where `View.planes` takes its values from.
    """
    p = points[there][:, ::-1]  # z, y, x
    if not len(p):
        return set()
    corners = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.float32) * reach
    keys = np.concatenate([np.floor((p + corner) / scan.edge).astype(np.int64) for corner in corners])
    keys = keys.clip(0, np.array(scan.grid) - 1)
    code = np.unique((keys[:, 0] << 40) + (keys[:, 1] << 20) + keys[:, 2])
    return set(zip((code >> 40).tolist(), ((code >> 20) & 0xFFFFF).tolist(), (code & 0xFFFFF).tolist()))
