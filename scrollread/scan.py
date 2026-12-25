"""A CT scan as cubes of voxels: fetched ahead over many connections, kept as long as a later step needs them.

`Scan` holds the cubes in memory, `Atlas` puts the ones of a group of tiles on the graphics card, where any point
between the voxels can be looked up.
"""

import base64
import bisect
import http.client
import importlib.util
import json
import mmap
import multiprocessing
import queue
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
TRIES = 10


def read_file(address, tries=5):
    """The bytes behind an address or path; None if there is no such file."""
    if "://" not in str(address):
        return Path(address).read_bytes() if Path(address).exists() else None
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(address, timeout=60).read()
        except urllib.error.HTTPError as problem:
            if problem.code == 404:
                return None
            error = problem
        except OSError as problem:
            error = problem
        time.sleep(0.5 * 2**attempt)
    raise OSError(f"cannot read {address}: {error}")


class Line:
    """One connection to the place where a scan is stored. Works for a folder too."""

    def __init__(self, root):
        self.root, self.place, self.open = root, urllib.parse.urlsplit(root), None

    def connect(self):
        """Straight to the server, or through the proxy that this computer is set to use."""
        kind = http.client.HTTPSConnection if self.place.scheme == "https" else http.client.HTTPConnection
        proxy = urllib.request.getproxies().get(self.place.scheme)
        if not proxy or urllib.request.proxy_bypass(self.place.hostname):
            return kind(self.place.netloc, timeout=60)
        proxy, headers = urllib.parse.urlsplit(proxy if "://" in proxy else f"//{proxy}"), {}
        if proxy.username:
            who = urllib.parse.unquote(f"{proxy.username}:{proxy.password or ''}")
            headers["Proxy-Authorization"] = "Basic " + base64.b64encode(who.encode()).decode()
        line = kind(proxy.hostname, proxy.port, timeout=60)
        line.set_tunnel(self.place.hostname, self.place.port, headers)
        return line

    def get(self, name, span=None):
        """The bytes of a file, None if there is none. span: (first, count), or (None, count) for the last ones."""
        if "://" not in self.root:
            file = Path(self.root + name)
            if not file.exists():
                if not Path(self.root).is_dir():  # a disk that is gone must not be taken for air
                    raise OSError(f"{self.root} is not there any more")
                return None
            with open(file, "rb") as data:
                if span is None:
                    return data.read()
                data.seek(-span[1] if span[0] is None else span[0], 2 if span[0] is None else 0)
                return data.read(span[1])
        self.open, wanted = self.open or self.connect(), {}
        if span:
            wanted["Range"] = f"bytes=-{span[1]}" if span[0] is None else f"bytes={span[0]}-{span[0] + span[1] - 1}"
        self.open.request("GET", self.place.path + name, headers=wanted)
        answer = self.open.getresponse()
        status, data = answer.status, answer.read()
        if status == 404:
            return None
        if status != (206 if span else 200):
            raise OSError(f"answer {status}")
        return data


def unpacker(codec):
    """The function that unpacks one piece of a scan. codec: its settings, as Zarr version 2 notes them, or None"""
    if codec is None:
        return lambda data: data
    if codec["id"] == "vc-delta3d":  # the format of the Vesuvius Challenge for its newest scans
        from vc_delta3d import Delta3D

        return Delta3D().decode
    import numcodecs

    return numcodecs.get_codec(codec).decode


class Files:
    """How the voxels of one resolution are stored, and how to get a cube of them.

    Zarr version 2 has a file for every cube. Version 3 may have many small cubes in one file with an index at its end
    ("shards"); then our cubes are put together from them.
    """

    def __init__(self, root, edge=128):
        self.root, old, new = root, read_file(root + ".zarray"), None
        if old is None:
            new = read_file(root + "zarr.json")
        if old is None and new is None:
            raise FileNotFoundError(f"{root} holds no Zarr array")
        meta = json.loads(old or new)
        self.shape, self.many, self.decode = tuple(meta["shape"]), new is not None, None
        if self.many:
            shard = meta["codecs"][0]
            inner = shard["configuration"]["codecs"] if shard["name"] == "sharding_indexed" else ()
            if len(meta["codecs"]) > 1 or len(inner) not in (1, 2) or inner[0]["name"] != "bytes":
                raise ValueError(f"{root}: of Zarr version 3 only volumes in shards can be read")
            if shard["configuration"].get("index_location", "end") != "end":
                raise ValueError(f"{root}: needs shards with the index at the end")
            pieces, whole = shard["configuration"]["chunk_shape"], meta["chunk_grid"]["configuration"]["chunk_shape"]
            self.codec, kind = dict(id=inner[1]["name"]) if len(inner) == 2 else None, meta["data_type"]
            self.piece, self.across = pieces[0], whole[0] // pieces[0]  # voxels along a small cube, these along a file
            self.edge = min(max(edge, self.piece), whole[0])  # a cube never reaches into the next file
            plain = set(pieces) == {self.piece} and set(whole) == {whole[0]} and not self.edge % self.piece
            self.lock, self.locks, self.indexes = threading.Lock(), {}, {}
        else:
            self.edge, self.between = meta["chunks"][0], meta.get("dimension_separator", ".")
            self.codec, kind = meta.get("compressor"), meta["dtype"]
            plain = set(meta["chunks"]) == {self.edge} and meta.get("order", "C") == "C" and not meta.get("filters")
        if not plain or len(self.shape) != 3 or np.dtype(kind) != np.uint8 or self.edge & (self.edge - 1):
            raise ValueError(
                f"{root}: needs 8-bit voxels in three dimensions, in cubic chunks of 32, 64, 128 or 256, in the order "
                f"of C and without filters; it has {json.dumps(meta)}"
            )
        if self.codec and self.codec["id"] == "vc-delta3d" and not importlib.util.find_spec("vc_delta3d"):
            raise ImportError(f"{root} is packed: pip install vc-delta3d, which needs Python 3.12 or later")

    def unpacked(self, data):
        """The voxels of a piece."""
        self.decode = self.decode or unpacker(self.codec)  # made in the process that uses it
        return np.frombuffer(self.decode(data), np.uint8)

    def cube(self, line, cube, out):
        """Writes the voxels of a cube to `out` (flat). Gives the number of bytes fetched; air is not stored."""
        if not self.many:
            data = line.get(self.between.join(map(str, cube)))
            out[:] = 0 if data is None else self.unpacked(data)
            return len(data or b"")
        side, out[:] = self.edge // self.piece, 0
        shard = tuple(k * side // self.across for k in cube)
        index = self.index(line, shard)
        if index is None:
            return 0
        voxels, total, name = out.reshape((self.edge,) * 3), 0, "c/" + "/".join(map(str, shard))
        top, row, first = (k * side % self.across for k in cube)
        for i in range(side):
            for j in range(side):
                runs = []  # small cubes that follow each other in the file are fetched together
                for k, (start, size) in enumerate(index[top + i, row + j, first : first + side].tolist()):
                    if start == 2**64 - 1:
                        continue
                    if runs and sum(runs[-1][-1][1:]) == start:
                        runs[-1].append((k, start, size))
                    else:
                        runs.append([(k, start, size)])
                for run in runs:
                    begin, count = run[0][1], sum(size for _, _, size in run)
                    data = line.get(name, (begin, count))
                    if data is None or len(data) != count:
                        raise OSError("a part of a file is missing")
                    total += count
                    for k, start, size in run:
                        small = self.unpacked(data[start - begin : start - begin + size]).reshape((self.piece,) * 3)
                        z, y, x = i * self.piece, j * self.piece, k * self.piece
                        voxels[z : z + self.piece, y : y + self.piece, x : x + self.piece] = small
        return total

    def index(self, line, shard):
        """Where the small cubes lie in a file: [z, y, x, (start, size)], None if there is no such file."""
        with self.lock:
            lock = self.locks.setdefault(shard, threading.Lock())
        with lock:
            if shard not in self.indexes:
                size = self.across**3 * 16
                data = line.get("c/" + "/".join(map(str, shard)), (None, size + 4))  # a check sum follows
                if data is not None and len(data) != size + 4:
                    raise OSError("the index of a file is not complete")
                shape = (self.across,) * 3 + (2,)
                self.indexes[shard] = None if data is None else np.frombuffer(data, "<u8", size // 8).reshape(shape)
            return self.indexes[shard]


def _fetch(jobs, done, room, files):
    """One connection: takes (slot, cube) from `jobs`, writes the voxels into room[slot] and reports the slot."""
    line = Line(files.root)
    while (job := jobs.get()) is not None:
        slot, cube = job
        for attempt in range(TRIES):
            try:
                done.put((slot, files.cube(line, cube, room[slot])))
                break
            except Exception as problem:  # a broken line: once more over a new one
                line.open, error = None, problem
                time.sleep(min(0.3 * 2**attempt, 10))
        else:
            done.put((slot, f"{files.root} {cube}: {error}"))


def _process(lines, *shared):
    threads = [threading.Thread(target=_fetch, args=shared, daemon=True) for _ in range(lines)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


class Scan:
    """One resolution of an OME-Zarr volume of 8-bit voxels (Zarr version 2, or version 3 with shards).

    memory: bytes for cubes. processes, lines: how many processes fetch, and over how many connections each
    (without fork, as on Windows, there is one process).
    """

    def __init__(self, root, level=0, memory=8e9, processes=8, lines=24):
        files = Files(f"{str(root).rstrip('/')}/{level}/")
        self.root, self.shape, self.edge = files.root, files.shape, files.edge
        self.grid = tuple(-(-n // self.edge) for n in self.shape)
        self.slots = max(int(memory / self.edge**3), 64)
        forked, size = sys.platform == "linux" and processes > 0, self.slots * self.edge**3
        try:  # forked processes share the memory of an mmap
            self.room = np.frombuffer(mmap.mmap(-1, size), np.uint8) if forked else np.empty(size, np.uint8)
        except (MemoryError, OSError) as problem:
            raise MemoryError(f"no {size / 1e9:.0f} GB of memory for the scan: try less with --memory") from problem
        self.room = self.room.reshape(self.slots, -1)
        if forked:
            fork = multiprocessing.get_context("fork")
            self.jobs, self.done, self.lines = fork.Queue(), fork.Queue(), processes * lines
            self.jobs.cancel_join_thread()  # else Python waits at its end until somebody has taken every job
            work = lines, self.jobs, self.done, self.room, files
            self.workers = [fork.Process(target=_process, args=work, daemon=True) for _ in range(processes)]
        else:
            self.jobs, self.done, self.lines = queue.Queue(), queue.Queue(), max(lines, 32)
            work = self.jobs, self.done, self.room, files
            self.workers = [threading.Thread(target=_fetch, args=work, daemon=True) for _ in range(self.lines)]
        for worker in self.workers:
            worker.start()
        self.where, self.coming, self.free, self.fetched = {}, set(), list(range(self.slots)), 0
        self.uses, self.order = {}, []

    def close(self):
        for _ in range(self.lines):
            self.jobs.put(None)

    def plan(self, groups):
        """Tell in which order groups of cubes will be needed: groups[i] is a list of cubes (z, y, x)."""
        self.uses, self.order = {}, groups
        for i, group in enumerate(groups):
            for cube in group:
                self.uses.setdefault(cube, []).append(i)

    def ask(self, i, now):
        """Begin to fetch group i while group `now` is in use. False if there is no room for it yet."""
        new = [cube for cube in self.order[i] if cube not in self.where]
        lack = len(new) - len(self.free)
        if lack > 0:

            def next_use(cube):
                uses = self.uses.get(cube, [])
                k = bisect.bisect_left(uses, now)
                return uses[k] if k < len(uses) else len(self.order)

            idle = [(next_use(cube), cube) for cube, slot in self.where.items() if slot not in self.coming]
            idle = sorted((entry for entry in idle if entry[0] > i), reverse=True)
            if len(idle) < lack:
                return False
            for _, cube in idle[:lack]:  # those that are needed again last, or not at all
                self.free.append(self.where.pop(cube))
        for cube in new:
            slot = self.where[cube] = self.free.pop()
            self.coming.add(slot)
            self.jobs.put((slot, cube))
        return True

    def wait(self, i):
        """The slots of group i, once all of it is here."""
        slots = [self.where[cube] for cube in self.order[i]]
        while not self.coming.isdisjoint(slots):
            try:
                slot, size = self.done.get(timeout=30)
            except queue.Empty:
                if all(worker.is_alive() for worker in self.workers):
                    continue
                raise MemoryError("a process that fetches the scan was ended, perhaps for lack of memory") from None
            if isinstance(size, str):
                raise OSError(f"could not fetch a part of the scan in {TRIES} tries: {size}")
            self.coming.discard(slot)
            self.fetched += size
        return slots


def _look_up(voxels, table, wide, deep, edge, z, y, x, nz, ny, nx, offset):
    """Trilinear grey values at points moved by `offset` along their normals, as 8-bit numbers from 1 to 255."""
    z, y, x = z + offset * nz, y + offset * ny, x + offset * nx
    shift, mask = edge.bit_length() - 1, edge - 1
    i, j, k = z.long(), y.long(), x.long()
    u, v, w = z - i, y - j, x - k
    out = 0
    for a in (0, 1):
        p = i + a
        for b in (0, 1):
            q = j + b
            for c in (0, 1):
                r = k + c
                cube = table[(p >> shift) * wide + (q >> shift) * deep + (r >> shift)] << (3 * shift)
                place = cube + (((p & mask) << (2 * shift)) + ((q & mask) << shift) + (r & mask))
                share = (u if a else 1 - u) * (v if b else 1 - v) * (w if c else 1 - w)
                out = out + voxels[place].float() * share
    return (out + 0.5).clamp(1, 255).to(torch.uint8)


class View:
    """The cubes of one group on the graphics card. `planes` gives the scan along a piece of surface."""

    def __init__(self, atlas, table):
        self.voxels, self.table, self.look_up = atlas.voxels, table, atlas.look_up
        self.edge, self.shape, self.device = atlas.edge, atlas.scan.shape, atlas.voxels.device
        grid = atlas.scan.grid
        self.wide, self.deep = grid[1] * grid[2], grid[2]

    def holds(self, place):
        """Which of these points [xyz, n] lie in the scan"""
        end = torch.tensor(self.shape[::-1], device=place.device)[:, None] - 1
        return ((place >= 0) & (place <= end)).all(0)

    def planes(self, place, normal, offsets):
        """place, normal: [xyz, n]. Gives 8-bit values [offsets, n]; for points outside the scan those at its rim."""
        nx, ny, nz = normal
        reach = max(abs(o) for o in offsets) + 2
        x, y, z = (one.clamp(reach, size - 2 - reach) for one, size in zip(place, self.shape[::-1]))
        fixed = self.voxels, self.table, self.wide, self.deep, self.edge, z, y, x, nz, ny, nx
        return torch.stack([self.look_up(*fixed, torch.tensor(float(o), device=self.device)) for o in offsets])


class Atlas:
    """Room for cubes on the graphics card. What the next group shares with the ones in use is not copied again."""

    def __init__(self, scan, most, device="cuda", pool=None, quick=True):
        size = scan.edge**3
        self.scan, self.edge, self.most = scan, scan.edge, most
        self.voxels = torch.zeros((most + 1) * size, dtype=torch.uint8, device=device)  # the first cube stays empty
        if self.voxels.is_cuda:  # cubes are copied in another stream; it must not overtake the emptying (AMD, Windows)
            torch.cuda.synchronize()
        self.where, self.free, self.copied = {}, list(range(1, most + 1)), 0
        self.look_up = torch.compile(_look_up) if quick else _look_up
        self.pool = pool or ThreadPoolExecutor(8)
        batch = max(256 * 128**3 // size, 1)  # half a gigabyte
        self.wait = torch.empty((batch, size), dtype=torch.uint8, pin_memory=str(device).startswith("cuda"))

    def bring(self, cubes, slots, used):
        """Copy the cubes of a group from the slots of the scan. used: sets of cubes that must stay."""
        new = [(cube, slot) for cube, slot in zip(cubes, slots) if cube not in self.where]
        keep = set(cubes).union(*used)
        for cube in [c for c in self.where if c not in keep] if len(new) > len(self.free) else ():
            self.free.append(self.where.pop(cube))
        if len(new) > len(self.free):
            return None
        size, view, step = self.edge**3, self.wait.numpy(), len(self.wait)
        for first in range(0, len(new), step):
            part = new[first : first + step]
            list(self.pool.map(lambda k: np.copyto(view[k], self.scan.room[part[k][1]]), range(len(part))))
            there = [self.free.pop() for _ in part]
            index = torch.tensor(there, device=self.voxels.device)
            self.voxels.view(-1, size).index_copy_(0, index, self.wait[: len(part)].to(self.voxels.device))
            self.where.update((cube, place) for (cube, _), place in zip(part, there))
        self.copied += len(new)
        table = np.zeros(self.scan.grid, np.int64)
        table[tuple(np.array(cubes).T)] = [self.where[cube] for cube in cubes]
        return View(self, torch.from_numpy(table.reshape(-1)).to(self.voxels.device))
