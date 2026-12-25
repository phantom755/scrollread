"""Which parts of the automatic windings have a published hand-made segment on the same sheet?

usage: published.py <scroll> <windings folder> <out folder>
Writes published.npz: for every winding (by name) the number of the segment that passes each node, -1 = none.
"""

import re
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scrollread import cli, score
from scrollread.scan import BUCKET, read_file
from scrollread.surface import Surface


def listing(prefix, folders=True):
    """The folders (or all files) under a prefix of the bucket."""
    out, token = [], None
    while True:
        ask = {"list-type": "2", "prefix": prefix} | ({"delimiter": "/"} if folders else {})
        ask |= {"continuation-token": token} if token else {}
        page = read_file(BUCKET + "?" + urllib.parse.urlencode(ask)).decode()
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]*)<" if folders else r"<Key>([^<]*)<", page)
        more = re.search(r"<NextContinuationToken>([^<]*)<", page)
        if not more:
            return out
        token = more[1]


def fetched(scroll, out, only=()):
    """The meshes of all published segments on the scan that is read, as tifxyz folders: {name: folder}.
    only: parts of names that are wanted.
    """
    volume = Path(cli.SCROLLS[scroll]["scan"]).name.split("-")[0]
    segments = [s for s in listing(f"{scroll}/segments/") if not s.endswith("/raw/")]
    segments = [s for s in segments if not only or any(o in s for o in only)]

    def one(segment):
        name = segment.rstrip("/").split("/")[-1]
        found = [m for m in listing(segment + "mesh/") if f"-on-{volume}-" in m and "-t2" not in m]
        if not found:
            return name, None
        folder = out / "published" / name
        folder.mkdir(parents=True, exist_ok=True)
        for file in ("meta.json", "x.tif", "y.tif", "z.tif"):
            if not (folder / file).exists():
                (folder / file).write_bytes(read_file(BUCKET + found[0] + file))
        return name, folder

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, segments))


if __name__ == "__main__":
    scroll, windings, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    meshes = fetched(scroll, out)
    print("no mesh on this scan:", [n for n, f in meshes.items() if f is None])
    surfaces = cli.load(windings)
    level = 2 ** cli.SCROLLS[scroll]["level"]
    grids = {s.name: np.full(s.there.shape, -1, np.int16) for s in surfaces}
    names = [n for n, f in meshes.items() if f is not None]
    for k, name in enumerate(names):
        segment = Surface(meshes[name], scale=1 / level)
        every = max(1, int(4 / segment.step))
        points = segment.points[::every, ::every]
        points = points[segment.there[::every, ::every]] - (0.5 - 0.5 / level)
        number, row, column, away = score.locate(points, surfaces, near=9.0)
        good = number >= 0
        for n in np.unique(number[good]):
            here, grid = number == n, grids[surfaces[n].name]
            grid[
                np.round(row[here]).astype(int).clip(0, grid.shape[0] - 1),
                np.round(column[here]).astype(int).clip(0, grid.shape[1] - 1),
            ] = k
        found, count = np.unique(number[good], return_counts=True)
        order = np.argsort(-count)[:6]
        area = segment.there.sum() * (segment.step * cli.SCROLLS[scroll]["um"] * 1e-4) ** 2
        print(
            f"{name}: {area:.0f} cm2, on a winding {good.mean():.0%}:",
            ", ".join(f"{surfaces[found[i]].name} {count[i] / len(points):.0%}" for i in order),
            flush=True,
        )
    np.savez_compressed(out / "published.npz", names=np.array(names), **grids)
    for s in surfaces:
        share = (grids[s.name] >= 0)[s.there]
        if share.mean() > 0.02:
            print(s.name, f"{s.area(cli.SCROLLS[scroll]['um']):.0f} cm2, published {share.mean():.0%}")
