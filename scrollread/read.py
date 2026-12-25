"""Read the ink on many unrolled surfaces of one scroll in one go.

The surfaces are cut into tiles. Tiles that lie side by side in the scroll are worked on together, so that every cube
of the scan is fetched once and copied to the graphics card about once, although it holds a piece of many windings.
Each tile is one chunk of the output, so a run can be stopped and taken up again.
"""

import contextlib
import json
import queue
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import nets
from .maps import Map
from .scan import Atlas
from .surface import cubes_near, cut, prepared

Pass = namedtuple("Pass", "net depth order")  # depth: planes toward the axis; order: 1, or -1 for the control
Tile = namedtuple("Tile", "surface row column cells")  # row, column in tiles; cells: windows that hold papyrus
CELLS = 2  # windows along a tile
STRIDE = 512  # pixels from window to window
HALF = 2  # pixels of the reading for one of the maps


def tiles(surface, number, per, stride):
    """The tiles of a surface with anything to read. per: pixels from node to node."""

    def windows(nodes):
        rows, columns = np.nonzero(nodes)
        code = np.unique((rows * per / stride).astype(np.int64) * 100000 + (columns * per / stride).astype(np.int64))
        return zip((code // 100000).tolist(), (code % 100000).tolist())

    found = {}
    for row, column in windows(surface.wanted):
        found.setdefault((row // CELLS, column // CELLS), []).append((row % CELLS, column % CELLS))
    if surface.chosen is not None:
        near = {(row // CELLS, column // CELLS) for row, column in windows(surface.wanted & surface.chosen)}
        found = {place: found[place] for place in near}
    return [Tile(number, *place, inside) for place, inside in sorted(found.items())]


def morton(a, b):
    """Numbers that are close for places that are close."""
    out = 0
    for bit in range(16):
        out |= ((a >> bit) & 1) << (2 * bit + 1) | ((b >> bit) & 1) << (2 * bit)
    return out


def grouped(found, surfaces, per, stride, reach, scan, most, pool):
    """Tiles in an order in which neighbours in the scroll follow each other, cut into groups that share cubes.

    per: pixels from node to node, for every surface. most: cubes that a group may need. Gives [(tiles, cubes)].
    """

    def near(tile):
        surface, nodes = surfaces[tile.surface], per[tile.surface]
        span, margin = CELLS * stride / nodes, (nets.SIDE - stride) / 2 / nodes + 1  # nodes along a tile, and around it
        rows = slice(max(int(tile.row * span - margin), 0), int((tile.row + 1) * span + margin) + 1)
        columns = slice(max(int(tile.column * span - margin), 0), int((tile.column + 1) * span + margin) + 1)
        points, there = surface.points[rows, columns], surface.there[rows, columns]
        return points[there].mean(0), cubes_near(points, there, reach, scan)

    places, size = list(pool.map(near, found)), CELLS * stride * surfaces[0].step / per[0]  # voxels along a tile

    def place(k):
        x, y, z = places[k][0]
        return int(z // size), morton(int(y // size), int(x // size))

    groups, now, cubes = [], [], set()
    for k in sorted(range(len(found)), key=place):
        both = cubes | places[k][1]
        if now and len(both) > most:
            groups.append((now, sorted(cubes)))
            now, both = [], places[k][1]
        now.append(found[k])
        cubes = both
    if now:
        groups.append((now, sorted(cubes)))
    return groups


def bell(device):
    """How much the pixels of a window count where windows overlap: the middle most."""
    rise = torch.hann_window(nets.SIDE + 2, periodic=False, device=device)[1:-1]
    return torch.outer(rise, rise).clamp(min=0.002)


def halved(pictures):
    """[..., rows, columns] at half the size"""
    small = F.avg_pool2d(pictures.reshape(-1, 1, *pictures.shape[-2:]).float(), HALF)
    return small.reshape(*pictures.shape[:-2], *small.shape[-2:])


class Windows:
    """Collects windows from many tiles, so that the networks always work on full batches."""

    def __init__(self, networks, passes, planes, batch, join=None):
        self.networks, self.passes, self.batch, self.join = networks, passes, batch, join
        self.middle, self.waiting, self.done = planes.index(0), [], 0

    def add(self, stack, corner, take):
        """stack: [planes, rows, columns]. take: function that is given the result, [maps, rows, columns]."""
        self.waiting.append((stack, corner, take))
        if len(self.waiting) == self.batch:
            self.run()

    def run(self):
        if not self.waiting:
            return
        side, half, count = nets.SIDE, nets.PLANES // 2, len(self.waiting)
        blocks = torch.stack([stack[:, y : y + side, x : x + side] for stack, (y, x), _ in self.waiting])
        blocks = torch.cat([blocks, blocks[-1:].expand(self.batch - count, -1, -1, -1)])
        readings = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=blocks.is_cuda):
            grey = nets.histograms(blocks)
            for one in self.passes:
                planes = slice(self.middle + one.depth - half, self.middle + one.depth + half + 1)
                table, part = nets.tables(grey[:, planes].sum(1)), blocks[:, planes]
                part = part.flip(1) if one.order < 0 else part.contiguous()
                readings[one] = self.networks[one.net](part, table).float().clone()
            result = self.join(readings)[:, None] if self.join else torch.stack(list(readings.values()), 1)
        for (_, _, take), one in zip(self.waiting, result):
            take(one)
        self.done += count
        self.waiting = []


class Seams:
    """Joins neighbouring tiles. Windows reach over the rim of their tile, so a tile is held back until its neighbours
    are read too, and what their windows say about its rim is added. Without this every tile would show its edges.
    """

    def __init__(self, places, core, rim):
        """places: (surface, row, column) of all tiles to come. core, rim: pixels of the maps in and around a tile."""
        self.core, self.rim = core, rim
        self.lack = {p: {q for _, _, q in self.around(p)} for p in places}
        for near in self.lack.values():
            near.intersection_update(self.lack)
        self.waiting, self.gifts = {}, {}

    @staticmethod
    def around(place):
        surface, row, column = place
        return [(i, j, (surface, row + i, column + j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]

    def part(self, step):
        """Along one axis: the pixels of a tile with its rim that lie on the neighbour, and the same ones there."""
        core, rim = self.core, self.rim
        if step < 0:
            return slice(0, rim), slice(core - rim, core)
        return (slice(rim + core, core + 2 * rim), slice(0, rim)) if step else (slice(rim, rim + core), slice(0, core))

    def add(self, place, total=None, share=None, rest=None):
        """total: sums of readings times weights [maps, rows, columns], share: sums of weights, both with the rim.
        Leave them out for a tile that turned out to hold nothing. Gives what is complete now: [(place, maps, rest)],
        with NaN in the maps where there was no window.
        """
        if total is not None:
            middle = self.part(0)[0]
            own = [total[:, middle, middle].astype(np.float32), share[middle, middle].astype(np.float32), rest]
            for (rows, columns), more, weight in self.gifts.pop(place, []):
                own[0][:, rows, columns] += more
                own[1][rows, columns] += weight
            self.waiting[place] = own
            for i, j, other in self.around(place):
                if other not in self.lack:
                    continue
                (rows, there), (columns, along) = self.part(i), self.part(j)
                more, weight = total[:, rows, columns], share[rows, columns]
                if other in self.waiting:
                    self.waiting[other][0][:, there, along] += more
                    self.waiting[other][1][there, along] += weight
                else:
                    self.gifts.setdefault(other, []).append(((there, along), more.copy(), weight.copy()))
        else:
            self.gifts.pop(place, None)
            self.lack.pop(place, None)
        out = []
        for other in [place, *(q for _, _, q in self.around(place))]:
            self.lack.get(other, set()).discard(place)
            if other in self.waiting and not self.lack[other]:
                total, share, rest = self.waiting.pop(other)
                out.append((other, np.where(share > 0, total / np.maximum(share, 1e-4), np.nan), rest))
        return out


def read(scan, um, surfaces, signs, networks, passes, out, stride=STRIDE, most=2000, room=6000, join=None, **options):
    """Read surfaces (see surface.Surface) and write maps of 0 (nothing there) and 1 to 255 to the folder `out`.

    um: size of a voxel. signs: for each surface the factor that turns its normals to the side that is read, see
    surface.inward. networks: by name.
    join: function that makes the map "ink" from {pass: ink 0 to 1}; without it every pass gets a map of its own.
    most: cubes of a group of tiles, room: cubes on the graphics card at once, of 2 MB each.
    options: batch (windows at a time), quick (compile what runs on the graphics card), say (print), device ("cuda")
    """
    batch, quick, say = options.get("batch", 8), options.get("quick", True), options.get("say", print)
    device = options.get("device", "cuda")
    began, out, size, cuda = time.time(), Path(out), nets.UM / um, device != "cpu"
    margin, tall = (nets.SIDE - stride) // 2, CELLS * stride
    depths = [p.depth for p in passes]
    planes = list(range(min(0, *depths) - nets.PLANES // 2, max(0, *depths) + nets.PLANES // 2 + 1))
    reach = max(-planes[0], planes[-1]) * size + 10
    names = ["ink"] if join else [f"{p.net}{p.depth:+d}{'r' if p.order < 0 else ''}" for p in passes]
    maps, found = {}, []
    out.mkdir(parents=True, exist_ok=True)
    per = {number: surface.step / size for number, surface in enumerate(surfaces)}  # pixels from node to node
    for number, surface in enumerate(surfaces):
        if not (own := tiles(surface, number, per[number], stride)):
            continue
        shape = [int(np.ceil(n * per[number] / tall)) * tall // HALF for n in surface.there.shape]
        about = dict(surface=surface.name, um=nets.UM * HALF, pixels_per_node=per[number] / HALF)
        about.update(inward=signs[number], down=surface.down, nodes=list(surface.there.shape))
        about["passes"] = [list(one) for one in passes]
        maps[number] = {k: Map(out / surface.name / k, shape, tall // HALF, about) for k in (*names, "papyrus")}
        found += [t for t in own if not all(m.has(t.row, t.column) for m in maps[number].values())]
    say(f"{len(found)} tiles to read [{time.time() - began:.0f} s]", flush=True)
    pool, first = ThreadPoolExecutor(16), ThreadPoolExecutor(8)
    groups = grouped(found, surfaces, per, stride, reach, scan, min(most, scan.slots), pool) if found else []
    different = len(set().union(*(cubes for _, cubes in groups))) if groups else 0
    volume = different * scan.edge**3 / 1e9
    say(f"{len(groups)} groups, {volume:.0f} GB of the scan [{time.time() - began:.0f} s]", flush=True)
    scan.plan([cubes for _, cubes in groups])
    atlas = Atlas(scan, min(room, different), device, pool, quick)
    ready, finished = queue.Queue(2), threading.Semaphore(0)

    def box(tile):
        top, left = tile.row * tall, tile.column * tall
        return top - margin, top + tall + margin, left - margin, left + tall + margin

    def bring():
        """Fetches the scan ahead and puts it on the graphics card, one group after the other."""
        try:
            asked, used, stream = 0, [], torch.cuda.Stream() if cuda else None
            for number, (group, cubes) in enumerate(groups):
                while asked < len(groups) and asked < number + 8 and scan.ask(asked, number):
                    asked += 1
                if asked <= number:
                    raise MemoryError("the memory for the scan is smaller than one group; give it more")
                slots = scan.wait(number)
                pieces = [first.submit(prepared, surfaces[t.surface], signs[t.surface], box(t), size) for t in group]
                with torch.cuda.stream(stream) if cuda else contextlib.nullcontext():
                    while (view := atlas.bring(cubes, slots, used)) is None:
                        if not used:
                            raise MemoryError("a group needs more cubes than there is room for on the graphics card")
                        finished.acquire()  # until the oldest group in use is through
                        used.pop(0)
                    if cuda:
                        stream.synchronize()
                used.append(set(cubes))
                ready.put((group, view, pieces))
        except Exception as problem:
            ready.put((None, problem, None))

    threading.Thread(target=bring, daemon=True).start()
    windows = Windows(networks, passes, planes, batch, join)
    weight, writing, facts = bell(device), [], open(out / "tiles.jsonl", "a")
    leaving, count = [], [0, 0.0, 0]  # results on their way from the graphics card; pixels read, seconds waited, empty
    seams = Seams([t[:3] for t in found], tall // HALF, margin // HALF)

    def finish(tile, stack, papyrus, total, share):
        """All windows of a tile are read: off the graphics card with it."""
        core = slice(margin, margin + tall), slice(margin, margin + tall)
        middle = planes.index(0)
        sheet = halved(stack[(slice(middle - 1, middle + 2), *core)].float().mean(0)).clamp(min=1)
        sheet = torch.where(halved(papyrus[core]) > 0.99, sheet, 0).round().to(torch.uint8)
        leaving.append((tile, halved(total).half(), halved(share).half(), sheet))

    def leave(keep):
        """Write what is complete, all but the last `keep` tiles that the graphics card has finished."""
        while len(leaving) > keep:
            tile, *parts = leaving.pop(0)
            store(seams.add(tile[:3], *(p.cpu().numpy() for p in parts)))

    def store(complete):
        for place, pictures, sheet in complete:
            there, empty = sheet > 1, sheet == 1  # 1: a surface, but the scan holds nothing there
            there &= np.isfinite(pictures[0])
            sheet = np.where(there, sheet, 0).astype(np.uint8)
            pictures = np.where(there, np.clip(pictures, 0, 1) * 254 + 1, 0).round().astype(np.uint8)
            count[0] += int(there.sum())
            count[2] += int(empty.sum())
            strong = {k: round(float((p > 127).sum() / max(there.sum(), 1)), 5) for k, p in zip(names, pictures)}
            cm2 = round(float(there.sum()) * (nets.UM * HALF * 1e-4) ** 2, 4)
            line = dict(surface=surfaces[place[0]].name, row=place[1], column=place[2], cm2=cm2, strong=strong)
            facts.write(json.dumps(line) + "\n")
            writing.append(pool.submit(write, place, [*pictures, sheet]))
        while len(writing) > 256:
            writing.pop(0).result()

    def write(place, pictures):
        surface, row, column = place
        for name, picture in zip((*names, "papyrus"), pictures):
            maps[surface][name].write(row, column, picture)

    for number in range(len(groups)):
        start = time.time()
        while True:
            try:
                group, view, pieces = ready.get(timeout=20)
                break
            except queue.Empty:
                say(f"  the scan is on its way, {scan.fetched / 1e9:.1f} GB are here", flush=True)
        count[1] += time.time() - start
        if group is None:
            raise view
        for tile, piece in zip(group, pieces):
            piece = piece.result()
            if piece is None:
                store(seams.add(tile[:3]))
                continue
            stack, papyrus = cut(piece, size, planes, view)
            grey = stack[planes.index(0)][papyrus].median() if papyrus.any() else 128
            filled = torch.where(papyrus, stack, grey)  # holes look like papyrus of the usual brightness
            total = torch.zeros((len(names), *papyrus.shape), device=stack.device)
            share, left = torch.zeros(papyrus.shape, device=stack.device), [len(tile.cells)]

            def take(result, y, x, tile=tile, stack=stack, papyrus=papyrus, total=total, share=share, left=left):
                at = slice(y, y + nets.SIDE), slice(x, x + nets.SIDE)
                total[(slice(None), *at)] += result * weight
                share[at] += weight
                left[0] -= 1
                if not left[0]:
                    finish(tile, stack, papyrus, total, share)

            for row, column in tile.cells:
                corner = row * stride, column * stride
                windows.add(filled, corner, lambda result, take=take, corner=corner: take(result, *corner))
            leave(12)
        if number == len(groups) - 1:
            windows.run()
            leave(0)
        if cuda:
            torch.cuda.synchronize()
        finished.release()
        facts.flush()
        area, spent = count[0] * (nets.UM * HALF * 1e-4) ** 2, time.time() - began
        line = f"group {number + 1} of {len(groups)}: {area:.0f} cm2 in {spent:.0f} s, {scan.fetched / 1e9:.1f} GB "
        copied = atlas.copied * scan.edge**3 / 1e9
        say(line + f"fetched, {copied:.1f} GB copied, waited {count[1]:.0f} s", flush=True)
    for job in writing:
        job.result()
    facts.close()
    if count[2] > 0.01 * (count[0] + count[2]):
        say(f"careful: {count[2] / (count[0] + count[2]):.0%} of the surfaces lie where the scan is empty", flush=True)
    return count[0] * (nets.UM * HALF * 1e-4) ** 2
