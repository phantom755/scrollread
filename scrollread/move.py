"""Surfaces that were made on one scan of a scroll, used on another scan of it.

The two scans are laid over each other: first as a whole on small versions of them (turned, shifted and scaled), then
in many small cubes, each of which finds the shift at which the two agree best. What remains is a smooth field of
shifts, because a scroll moves a little between two scans and every scan has its own small distortions.
"""

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .scan import Files, Line

DARK = 30  # grey value below which there is hardly any papyrus


class Volume:
    """One resolution of a scan, for pieces of any size and place. Keeps the last `memory` bytes of cubes it fetched."""

    def __init__(self, root, level, pool, memory=2e9, base=0):
        """base: the level of the stored scan that counts as level 0 here. Where the scan is not stored as coarse as
        this level, voxels of a finer one are averaged.
        """
        for more in range(min(4, base + level + 1)):
            try:
                self.files = Files(f"{str(root).rstrip('/')}/{base + level - more}/", 64)
                break
            except FileNotFoundError:
                continue
        else:
            raise FileNotFoundError(f"{root} has no level {base + level}, and no finer one near it")
        self.pool, self.level, self.many, self.lines = pool, level, 2**more, []
        self.shape = tuple(n // self.many for n in self.files.shape)
        self.kept, self.most, self.lock = OrderedDict(), int(memory / self.files.edge**3), threading.Lock()

    def _cube(self, cube):
        with self.lock:
            if cube in self.kept:
                self.kept.move_to_end(cube)
                return self.kept[cube]
        voxels = self._fetched(cube)
        with self.lock:
            self.kept[cube] = voxels
            while len(self.kept) > self.most:
                self.kept.popitem(last=False)
        return voxels

    def _fetched(self, cube):
        edge = self.files.edge
        out = np.empty(edge**3, np.uint8)
        for attempt in range(6):  # the kept connections may have been closed meanwhile, so the next tries use a new one
            line = self.lines.pop() if self.lines and not attempt else Line(self.files.root)
            try:
                self.files.cube(line, cube, out)
                self.lines.append(line)
                return out.reshape((edge,) * 3)
            except Exception as problem:
                error = problem
                time.sleep(0.2 * 2**attempt if attempt else 0)
        raise OSError(f"{self.files.root} {cube}: {error}")

    def box(self, low, high):
        """The voxels from low to high (z, y, x), 0 outside the scan."""
        low, high, many = np.asarray(low, int), np.asarray(high, int), self.many
        if many == 1:
            return self._stored(low, high)
        fine = self._stored(low * many, high * many)
        fine = fine.reshape([n for size in high - low for n in (size, many)])
        return fine.mean((1, 3, 5), dtype=np.float32).round().astype(np.uint8)

    def _stored(self, low, high):
        edge = self.files.edge
        a, b = np.clip(low, 0, self.files.shape), np.clip(high, 0, self.files.shape)
        out = np.zeros(high - low, np.uint8)
        if (b <= a).any():
            return out
        cubes = np.stack(
            np.meshgrid(*[np.arange(p // edge, -(-q // edge)) for p, q in zip(a, b)], indexing="ij"), -1
        ).reshape(-1, 3)
        for cube, voxels in zip(cubes, self.pool.map(self._cube, map(tuple, cubes.tolist()))):
            c, d = np.maximum(a, cube * edge), np.minimum(b, (cube + 1) * edge)
            out[tuple(slice(p, q) for p, q in zip(c - low, d - low))] = voxels[
                tuple(slice(p, q) for p, q in zip(c - cube * edge, d - cube * edge))
            ]
        return out


def turn(angles):
    """The matrix (z, y, x) that turns around z, y and x."""
    zero, one = torch.zeros_like(angles[0]), torch.ones_like(angles[0])
    (a, b, c), (p, q, r) = angles.cos(), angles.sin()
    around_z = torch.stack([one, zero, zero, zero, a, -p, zero, p, a]).view(3, 3)
    around_y = torch.stack([b, zero, q, zero, one, zero, -q, zero, b]).view(3, 3)
    around_x = torch.stack([c, -r, zero, r, c, zero, zero, zero, one]).view(3, 3)
    return around_z @ around_y @ around_x


def softer(volume):
    kernel = torch.exp(-(torch.arange(-3, 4, dtype=torch.float32, device=volume.device) ** 2) / 2)
    kernel, volume = kernel / kernel.sum(), volume[None, None]
    for axis in range(3):
        shape, rim = [1] * 3, [0] * 3
        shape[axis], rim[axis] = 7, 3
        volume = F.conv3d(volume, kernel.view(1, 1, *shape), padding=rim)
    return volume[0, 0]


def rough(old, new, scale, device="cuda"):
    """new = matrix @ old + shift, in voxels of these small versions, from comparing the two as a whole.

    scale: voxels of the new scan for one of the old. The ends, where there may be a holder, are left out.
    """
    old, new = (softer(torch.from_numpy(v.astype(np.float32)).to(device)) for v in (old, new))

    def papyrus(volume):
        rim = len(volume) // 18
        places = torch.nonzero(volume[rim : len(volume) - rim] > DARK).float()
        places[:, 0] += rim
        return places

    points, size = papyrus(old), torch.tensor(new.shape, device=device).float()
    from_, to = points.mean(0), papyrus(new).mean(0)
    points = points[torch.randperm(len(points), generator=torch.Generator().manual_seed(0))[:60000].to(device)]
    value = old[tuple(points.long().T)]

    def alike(angles, shift, scales):
        """How well the grey values agree, from -1 to 1, where the new scan holds the points at all."""
        place = (points - from_) * scales @ turn(angles).T + to + shift
        held = ((place >= 0) & (place <= size - 1)).all(-1).float()
        found = F.grid_sample(
            new[None, None], (2 * place / (size - 1) - 1).flip(-1)[None, None, None], align_corners=True
        )
        mean = lambda v: (v * held).sum() / held.sum().clamp(min=1)
        a, b = found.flatten(), value
        a, b = a - mean(a), b - mean(b)
        return mean(a * b) / (mean(a * a) * mean(b * b)).sqrt().clamp(min=1e-6)

    start = lambda degrees: torch.tensor([np.radians(degrees), 0, 0], dtype=torch.float32, device=device)
    with torch.no_grad():
        nothing, even = torch.zeros(3, device=device), torch.full((3,), float(scale), device=device)
        found = sorted(((float(alike(start(d), nothing, even)), d) for d in range(0, 360, 6)), reverse=True)
    angles, shift, scales = (v.clone().requires_grad_() for v in (start(found[0][1]), nothing, even))
    steps = torch.optim.Adam(
        [dict(params=[angles], lr=4e-3), dict(params=[shift], lr=0.3), dict(params=[scales], lr=4e-4)]
    )
    for k in range(600):
        steps.zero_grad()
        loss = -alike(angles, shift, scales)
        loss.backward()
        steps.step()
        if k == 400:
            for group in steps.param_groups:
                group["lr"] *= 0.1
    with torch.no_grad():
        matrix = turn(angles) * scales
        shift = to + shift - matrix @ from_
    return matrix.cpu().double().numpy(), shift.cpu().double().numpy(), -float(loss.detach())


def shifts(old, new):
    """[n, side, side, side] twice. The shift r with old(p) = new(p + r), and how far its peak stands out (above 1)."""
    count, side, device = len(old), old.shape[-1], old.device
    bell = torch.hann_window(side, periodic=False, device=device)
    bell = bell[:, None, None] * bell[:, None] * bell
    parts = [torch.fft.rfftn((v - v.mean((1, 2, 3), True)) * bell, dim=(1, 2, 3)) for v in (old, new)]
    cross = parts[1] * parts[0].conj()
    size = cross.abs().sqrt()
    peaks = torch.fft.irfftn(cross / (size + 1e-3 * size.mean((1, 2, 3), True) + 1e-9), s=(side,) * 3, dim=(1, 2, 3))
    flat = peaks.view(count, -1)
    top, at = flat.max(1)
    at = torch.stack([at // side**2, at // side % side, at % side], 1)
    out, line = torch.zeros(count, 3, device=device), torch.arange(side, device=device)
    for k in range(3):  # between the voxels: a parabola through the top and its two neighbours
        low, high = at.clone(), at.clone()
        low[:, k], high[:, k] = (low[:, k] - 1) % side, (high[:, k] + 1) % side
        low, high = (flat.gather(1, (i[:, :1] * side + i[:, 1:2]) * side + i[:, 2:])[:, 0] for i in (low, high))
        part = (low - high) / (2 * (low - 2 * top + high) - 1e-9)
        out[:, k] = torch.where(at[:, k] < side / 2, at[:, k], at[:, k] - side) + part.clamp(-0.5, 0.5)
    near = [((line[None] - at[:, k : k + 1] + side // 2) % side - side // 2).abs() <= 3 for k in range(3)]
    near = near[0][:, :, None, None] & near[1][:, None, :, None] & near[2][:, None, None, :]
    second = peaks.masked_fill(near, -torch.inf).view(count, -1).max(1)[0]
    return out, top / second.clamp(min=1e-9)


class Move:
    """Where a point of the old scan lies in the new one: matrix @ point + shift + a smooth field of small shifts."""

    def __init__(self, matrix, shift, places=None, moves=None, apart=256):
        """places: [n, zyx] of the old scan, moves: what is to be added there, in voxels of the new one."""
        self.matrix, self.shift, self.places, self.moves, self.apart = matrix, shift, places, moves, apart
        self.field = None
        if places is not None and len(places):
            self.low = places.min(0) - apart
            count = np.ceil((places.max(0) + 2 * apart - self.low) / apart).astype(int)
            nodes = (
                np.stack(np.meshgrid(*[np.arange(n) for n in count], indexing="ij"), -1).reshape(-1, 3) * apart
                + self.low
            )
            smooth = RBFInterpolator(places, moves, neighbors=min(40, len(places)), smoothing=5.0, kernel="linear")
            near = cKDTree(places).query(nodes)[0] < 6 * apart
            field = np.zeros((len(nodes), 3), np.float32)
            field[near] = smooth(nodes[near])
            self.field = field.reshape(*count, 3)

    @property
    def scale(self):
        return float(np.abs(np.linalg.det(self.matrix)) ** (1 / 3))

    def __call__(self, places):
        """places: [..., zyx] in voxels of the old scan."""
        flat = np.asarray(places, np.float64).reshape(-1, 3)
        out = flat @ self.matrix.T + self.shift
        if self.field is not None:
            at = np.nan_to_num((flat - self.low) / self.apart).T
            for k in range(3):
                out[:, k] += map_coordinates(self.field[..., k], at, order=1, mode="nearest")
        return out.reshape(np.shape(places))

    def surface(self, surface, size):
        """Takes a surface.Surface to the new scan. size: voxel size of the old scan by that of the new one, as they are
        given for the scans; so the maps that are read on both have the same pixels.
        """
        surface.points = self(surface.points[..., ::-1])[..., ::-1].astype(np.float32)
        surface.step *= size
        return surface

    def save(self, file):
        field = {} if self.places is None else dict(places=self.places, moves=self.moves)
        np.savez_compressed(file, matrix=self.matrix, shift=self.shift, apart=self.apart, **field)

    @classmethod
    def load(cls, file):
        return cls(**{k: v if v.ndim else int(v) for k, v in np.load(file).items()})


def finer(old, new, move, places, side=32, turns=2, batch=48, clear=1.6, device="cuda"):
    """A better Move from small cubes around these places (in voxels of the old scan). old, new: Volumes of one level.

    Gives the Move, the share of the places where the two agree clearly, and by how much they moved in the last turn.
    """
    size, half = 2**old.level, side // 2
    grid = np.stack(np.meshgrid(*[np.arange(side) - half] * 3, indexing="ij"), -1).reshape(-1, 3)
    middle = np.round((places - (size - 1) / 2) / size).astype(int)
    centre = middle * size + (size - 1) / 2
    linear, plain = move.matrix, centre @ move.matrix.T + move.shift
    moves, turned = move(centre) - plain, grid * size @ linear.T
    # no matrix products in the threads: the ones of numpy's OpenBLAS on Windows crash when several run at once

    def pair(k):
        low = middle[k] - half
        first = old.box(low, low + side)
        to = (plain[k] + turned + moves[k] - (size - 1) / 2) / size
        low, high = np.floor(to.min(0)).astype(int) - 1, np.ceil(to.max(0)).astype(int) + 2
        return first, new.box(low, high), (to - low).astype(np.float32)

    with ThreadPoolExecutor(8) as pool:
        for _ in range(turns):
            found, sure = [], []
            for start in range(0, len(places), batch):
                parts = list(pool.map(pair, range(start, min(start + batch, len(places)))))
                first = torch.from_numpy(np.stack([p[0] for p in parts])).to(device).float()
                second = []
                for _, box, to in parts:
                    shape = torch.tensor(box.shape, device=device).float()
                    at = (2 * torch.from_numpy(to).to(device) / (shape - 1) - 1).flip(-1)[None, None, None]
                    box = torch.from_numpy(box).to(device).float()[None, None]
                    second.append(F.grid_sample(box, at, align_corners=True).view(side, side, side))
                shift, peak = shifts(first, torch.stack(second))
                found.append(shift.cpu().numpy())
                sure.append(peak.cpu().numpy())
            found, sure = np.concatenate(found), np.concatenate(sure)
            good = sure > clear
            if good.sum() < 4:
                raise ValueError("the two scans do not agree anywhere near these places")
            step = size * found @ linear.T
            wanted = moves + step
            near = cKDTree(centre[good]).query(centre[good], min(9, int(good.sum())))[1]
            usual = np.median(wanted[good][near], 1)
            keep = (
                np.abs(wanted[good] - usual).max(1) < 0.75 * size + 1
            )  # one that disagrees with its neighbours is wrong
            use = np.nonzero(good)[0][keep]
            better = Move(move.matrix, move.shift, centre[use], wanted[use], move.apart)
            moves = better(centre) - plain
    return better, float(good.mean()), np.median(np.abs(step[good]), 0)


def whole(root, base, level, pool, rows=32):
    """All of a scan at a coarse level."""
    volume = Volume(root, level, pool, base=base)
    high, *across = volume.shape
    return np.concatenate([volume.box((k, 0, 0), (min(k + rows, high), *across)) for k in range(0, high, rows)])


def fit(old, new, scale, say=print, level=5, finest=3, apart=(500, 400), device="cuda"):
    """The whole way: from two scans of a scroll to a Move.

    old, new: (address, level) of the scans; places are in voxels of these levels, and all levels here count from them.
    scale: voxel size of the old scan by that of the new one. finest: the finest level that is compared.
    apart: voxels between the places at the coarsest and at the finest level.
    """
    with ThreadPoolExecutor(48) as pool:
        first, second = (whole(*one, level, pool) for one in (old, new))
        size, inside = 2**level, F.avg_pool3d((torch.from_numpy(first) > DARK).float()[None, None], 9, 1, 4)[0, 0] > 0.7
        matrix, shift, alike = rough(first, second, scale, device)
        middle, inside = (size - 1) / 2, inside.numpy()
        move = Move(matrix, size * shift + middle - matrix @ np.full(3, middle))
        turned = np.degrees(np.arctan2(matrix[2, 1], matrix[1, 1]))
        say(f"as a whole: {alike:.3f} alike, turned by {turned:.1f} degrees", flush=True)
        rim = len(inside) // 18
        inside[:rim], inside[-rim:] = False, False
        steps = np.linspace(*apart, level - finest).round().astype(int)
        for step, now in zip(steps, range(level - 1, finest - 1, -1), strict=True):
            nodes = [np.arange(step // 2, n * size, step) for n in inside.shape]
            nodes = np.stack(np.meshgrid(*nodes, indexing="ij"), -1).reshape(-1, 3)
            nodes = nodes[inside[tuple(np.minimum(nodes // size, np.array(inside.shape) - 1).T)]]
            pair = [Volume(root, now, pool, base=base) for root, base in (old, new)]
            better, share, moved = finer(*pair, move, nodes, device=device)
            say(f"level {now}: {len(nodes)} places, {share:.1%} clear, last moved by {np.round(moved, 2)}", flush=True)
            if share < 0.7:  # what the two scans show at this size is mostly noise
                if now == level - 1:
                    raise ValueError("these do not seem to be two scans of the same scroll")
                say("not clear enough: the fit of the coarser level is kept", flush=True)
                break
            move = better
    return move
