"""The ink of all windings as one volume in the frame of the scan, in the format of the scans (OME-Zarr, version 2).

Every pixel of a reading lies at a point of the scan. Its ink is written into the voxels there. A program that shows one
volume over another, like VC3D, then shows the ink on any slice and on any surface, not only on the windings that were
read. 0: no ink, or not read; 255: surely ink; in 16 steps, so that the volume stays small.
"""

import json
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
import torch

from .maps import Map
from .scan import Files, read_file
from .surface import laid, prepared

EDGE = 128
CODEC = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.NOSHUFFLE)


class Level:
    """One resolution of the volume that is written."""

    def __init__(self, folder, shape):
        self.folder, self.shape = Path(folder), tuple(shape)
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = dict(zarr_format=2, shape=list(shape), chunks=[EDGE] * 3, dtype="|u1", order="C", fill_value=0)
        meta.update(filters=None, compressor=CODEC.get_config(), dimension_separator="/")
        (self.folder / ".zarray").write_text(json.dumps(meta))

    def write(self, cube, voxels):
        """What is there already stays, where it is more."""
        file, before = self.folder.joinpath(*map(str, cube)), self.read(cube)
        voxels = voxels if before is None else np.maximum(voxels, before)
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_name(file.name + ".part")
        part.write_bytes(CODEC.encode(np.ascontiguousarray(voxels)))
        os.replace(part, file)

    def read(self, cube):
        file = self.folder.joinpath(*map(str, cube))
        return np.frombuffer(CODEC.decode(file.read_bytes()), np.uint8).reshape((EDGE,) * 3) if file.exists() else None

    def cubes(self):
        return [tuple(map(int, f.relative_to(self.folder).parts)) for f in self.folder.glob("*/*/*") if f.suffix == ""]


def voxels(surface, ink, row, column, size, step, layers, shape, device="cpu"):
    """The voxels that one tile of a reading fills: the lowest corner of a box in the new volume, and the ink in it.

    size: voxels of the scan for a pixel of the reading; step: voxels of the scan for one of the new volume
    """
    finer = max(1, round(2 * size / step))  # points for a pixel, so many that a slanting sheet has no holes
    top, left = ((k * ink.edge + 0.25) * finer + 0.5 - finer / 2 for k in (row, column))  # a pixel is the mean of 2 x 2
    piece = prepared(surface, 1, (top, top + ink.edge * finer, left, left + ink.edge * finer), size / finer)
    if piece is None:
        return None
    place, normal, there = laid(piece, device)
    value = torch.from_numpy(ink.tile(row, column).copy()).to(device)
    value = ((value.float() - 1) / 254 * 15).round().clamp(min=0).to(torch.uint8) * 17
    value = value.repeat_interleave(finer, 0).repeat_interleave(finer, 1)
    good = (there & (value > 0)).view(-1).nonzero()[:, 0]
    place, normal, value = place[:, good].flip(0), normal[:, good].flip(0), value.view(-1)[good]
    away = torch.arange(-layers, layers + 1, device=device) * float(step)
    at = (((place + 0.5)[:, None] + normal[:, None] * away[None, :, None]) / step).floor().long()
    within = ((at >= 0) & (at < torch.tensor(shape, device=device)[:, None, None])).all(0)
    at, value = at[:, within], value[None].expand(len(away), -1)[within]
    if not len(value):
        return None
    low, high = at.amin(1), at.amax(1) + 1
    z, y, x = at - low[:, None]
    deep, high, wide = (high - low).tolist()
    box = torch.zeros(deep * high * wide, dtype=torch.uint8, device=device)
    box.scatter_reduce_(0, (z * high + y) * wide + x, value, "amax")  # where several pixels meet, the one with most ink
    return low.cpu().numpy(), box.view(deep, high, wide).cpu().numpy()


def placed(datasets, first):
    """The levels of a scan from `first` on, numbered from 0, each with its size and place in the frame of the scan."""
    out, finest = [], None
    for entry in sorted(datasets, key=lambda s: int(s["path"])):
        moves = {m["type"]: m[m["type"]] for m in entry["coordinateTransformations"]}
        scale = moves["scale"]
        finest = finest or scale
        half = [(a - b) / 2 for a, b in zip(scale, finest)]  # a voxel is the mean of eight finer ones, and lies between
        middle = moves.get("translation") or half
        moves = [dict(type="scale", scale=scale), dict(type="translation", translation=middle)]
        if int(entry["path"]) >= first:
            out.append(dict(path=str(int(entry["path"]) - first), coordinateTransformations=moves))
    return out


def paint(reading, surfaces, out, root, level, um, coarser=1, layers=2, threads=8, device=None, say=print):
    """Writes the volume. surfaces: as they lie in the scan that was read, at `level` of its resolutions, um: the size
    of a voxel there. coarser: the volume begins this many levels further. layers: voxels above and below the sheet.
    """
    out, step, first = Path(out), 2**coarser, level + coarser
    if out.exists() and any(out.iterdir()):  # the ink of two readings would be mixed
        raise SystemExit(f"{out} is not empty: give a new folder")
    try:
        shape = Files(f"{root}/{first}/").shape
    except FileNotFoundError:
        raise SystemExit(f"{root} has no level {first}: give a smaller --coarser than {coarser}") from None
    old, new = (json.loads(read_file(f"{root}/{name}") or "{}") for name in (".zattrs", "zarr.json"))
    scales = old.get("multiscales") or new.get("attributes", {}).get("ome", {}).get("multiscales")
    if not scales:
        raise SystemExit(f'{root} does not say how its levels lie to each other: it has no "multiscales" in .zattrs')
    sets = placed(scales[0]["datasets"], first)
    levels = [Level(out / s["path"], [-(-n // 2**k) for n in shape]) for k, s in enumerate(sets)]
    scales = [dict(scales[0], datasets=sets, name="ink", version="0.4")]
    (out / ".zgroup").write_text(json.dumps(dict(zarr_format=2)))
    (out / ".zattrs").write_text(json.dumps(dict(multiscales=scales), indent=1))
    facts = dict(name=out.stem, type="vol", format="zarr", uuid=out.stem, voxelsize=um * step, min=0.0, max=255.0)
    facts.update(slices=shape[0], height=shape[1], width=shape[2])
    (out / "meta.json").write_text(json.dumps(facts))  # for VC3D

    device, jobs = device or ("cuda" if torch.cuda.is_available() else "cpu"), []
    for surface in surfaces:
        ink = Map(reading / surface.name / "ink")
        span = ink.edge / ink.about["pixels_per_node"]
        for row, column in ink.tiles():
            box = tuple(slice(int(k * span), int((k + 1) * span) + 2) for k in (row, column))
            height = surface.points[(*box, 2)][surface.there[box]]
            if len(height):
                jobs.append((float(height.min()), surface, ink, row, column))
    jobs.sort(key=lambda job: job[0])
    cubes, lock, locks = {}, threading.Lock(), defaultdict(threading.Lock)

    def one(job):
        _, surface, ink, row, column = job
        found = voxels(surface, ink, row, column, ink.about["um"] / um, step, layers, shape, device)
        if found is None:
            return
        low, box = found
        first, last = low // EDGE, (low + box.shape - 1) // EDGE
        for cube in np.ndindex(*(last - first + 1)):
            name = tuple((first + cube).tolist())
            corner = np.array(name) * EDGE
            a, b = np.maximum(corner, low), np.minimum(corner + EDGE, low + box.shape)
            part = box[tuple(map(slice, a - low, b - low))]
            if not part.any():
                continue
            with lock:
                held, own = cubes.setdefault(name, np.zeros((EDGE,) * 3, np.uint8)), locks[name]
            into = held[tuple(map(slice, a - corner, b - corner))]
            with own:
                np.maximum(into, part, out=into)

    done, height = 0, EDGE * step
    with ThreadPoolExecutor(threads) as pool:
        while done < len(jobs):
            until = jobs[done][0] + height
            batch = [job for job in jobs[done : done + 4096] if job[0] < until]
            list(pool.map(one, batch))
            done += len(batch)
            low = jobs[done][0] - (layers + 2) * step if done < len(jobs) else np.inf
            ready = [name for name in cubes if (name[0] + 1) * height <= low]
            list(pool.map(lambda name: levels[0].write(name, cubes.pop(name)), ready))
            say(f"{done} of {len(jobs)} tiles, {len(ready)} cubes written", flush=True)

        def halve(job):
            """One cube of the next level: the most ink of every two by two by two voxels."""
            name, fine, coarse = job
            whole = np.zeros((2 * EDGE,) * 3, np.uint8)
            for corner in np.ndindex(2, 2, 2):
                part = fine.read(tuple(2 * n + c for n, c in zip(name, corner)))
                if part is not None:
                    whole[tuple(slice(c * EDGE, (c + 1) * EDGE) for c in corner)] = part
            coarse.write(name, whole.reshape(EDGE, 2, EDGE, 2, EDGE, 2).max((1, 3, 5)))

        for fine, coarse in zip(levels, levels[1:]):
            names = sorted({tuple(n // 2 for n in cube) for cube in fine.cubes()})
            list(pool.map(halve, [(name, fine, coarse) for name in names]))
    return levels
