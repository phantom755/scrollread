"""How well is published text read on the automatic windings, and how well on the published surfaces themselves?

The labels were drawn on hand-made segments. Every labelled point is a point of the scan, so the reading of whichever
automatic winding passes there can be judged by it. Labels: for PHerc. 1447 those of Y. Nader on Hugging Face, for the
others those of the Vesuvius Challenge team in the open-data bucket.

usage: known.py <scroll> <windings folder> <models folder> <out folder> [--passes argus-v3:0,rectina-m6:4]
                [--window 640:512] [--um 8.64] [--segments part of a name,...] [--slow] [--automatic]
Writes <name>-scores.jsonl and, for every segment, <name>-<segment>.npz with pictures of it in its own frame.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import labels
import numpy as np
import tifffile
from published import fetched

from scrollread import cli, nets
from scrollread import read as rd
from scrollread import score as sc
from scrollread.maps import Map
from scrollread.move import Move
from scrollread.scan import BUCKET, Scan, read_file
from scrollread.surface import Surface, axis_of, inward

NADER = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/main/"


def nader(segment, folder):
    """w058 or w060 of PHerc. 1447: (name, folder of the mesh, ink, judged, None). These labels have the frame of the
    fine mesh in the folder "intermediate"; the coarse one beside it was flattened anew.
    """
    name, folder, out = segment[-4:], folder / "published" / f"{segment}-fine", []
    folder.mkdir(parents=True, exist_ok=True)
    for file in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not (folder / file).exists():
            data = read_file(f"{BUCKET}PHerc1447/segments/{segment}/mesh/intermediate/tifxyz_flattened/{file}")
            if file == "meta.json":
                (folder / file).write_bytes(data)
            else:  # these are packed in a way that not every reader knows
                tifffile.imwrite(
                    folder / file, cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_UNCHANGED).astype("f4")
                )
    for kind in ("inklabels", "mask"):
        a = cv2.imdecode(np.frombuffer(read_file(f"{NADER}{name}/labels/{kind}.png"), "u1"), cv2.IMREAD_UNCHANGED)
        out.append(a if a.ndim == 2 else a[..., :3].max(2))
    return segment, folder, out[0] > 127, out[1] > 0, None


def known(scroll, out, only=()):
    """The labelled segments: [(name, folder of the mesh, ink, judged, held out)]."""
    if scroll == "PHerc1447":
        return [nader(n, out) for n in ("20260928183143-w058", "20260928183144-w060")]
    meshes = fetched(scroll, out, only)
    volume = Path(cli.SCROLLS[scroll]["scan"]).name.split("-")[0]
    found = labels.labelled(scroll, volume)
    return [(n, meshes[n], *labels.label(found[n])) for n in found if meshes.get(n)]


def mark(surface, row, column):
    """These places of the surface are wanted (besides those that were wanted before)."""
    if surface.wanted is surface.there:
        surface.wanted = np.zeros_like(surface.there)
    height, width = surface.there.shape
    row, column = np.round(row).astype(int).clip(0, height - 1), np.round(column).astype(int).clip(0, width - 1)
    surface.wanted[row, column] = True


class Segment:
    """A labelled segment: its surface and, for a grid of places in its flat picture, points of the scan."""

    def __init__(self, name, folder, ink, judged, held, level, every=3):
        self.name = name
        self.surface = Surface(folder, scale=1 / 2**level)
        shift = 0.5 - 0.5 / 2**level
        self.surface.points = self.surface.points - np.float32(shift)
        self.surface.name = f"published-{name}"
        # the smallest box that holds all judged pixels, with some room around it
        rows, columns = np.nonzero(judged.any(1))[0], np.nonzero(judged.any(0))[0]
        room, (height, width) = 150, judged.shape
        box = (
            max(rows[0] - room, 0),
            min(rows[-1] + room, height),
            max(columns[0] - room, 0),
            min(columns[-1] + room, width),
        )
        self.rows, self.columns = np.arange(box[0], box[1], every), np.arange(box[2], box[3], every)
        pick = lambda a: a[self.rows[:, None], self.columns[None]]
        self.ink, self.judged = pick(ink), pick(judged)
        self.held = pick(held) if held is not None else None
        # node (0, 0) lies on pixel (0, 0) of the full picture; the label has the resolution of the scan that is read
        y, x = (self.rows + shift) / self.surface.step, (self.columns + shift) / self.surface.step
        self.y, self.x = np.meshgrid(y, x, indexing="ij")
        a, b = self.y.astype(np.float32), self.x.astype(np.float32)
        points = np.where(self.surface.there[..., None], self.surface.points, np.nan)
        self.points = np.stack(
            [cv2.remap(points[..., k], b, a, cv2.INTER_LINEAR, borderValue=np.nan) for k in range(3)], -1
        )
        self.there = np.isfinite(self.points).all(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scroll")
    parser.add_argument("windings", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--passes", default="argus-v3:0,rectina-m6:4")
    parser.add_argument("--window", default="640:512")
    parser.add_argument("--um", type=float, default=8.64)
    parser.add_argument("--segments", default="")
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--automatic", action="store_true", help="only the automatic windings")
    parser.add_argument("--memory", type=float, default=16)
    parser.add_argument("--cubes", type=int, default=4500, help="cubes of the scan on the graphics card, 2 MB each")
    parser.add_argument("--batch", type=int, help="windows that are read at a time: 8, with --slow 4")
    parser.add_argument("--name", default="known")
    parser.add_argument(
        "--scan", help="another scan of the scroll: a name in scrolls.json, or address,level,size of the voxels"
    )
    parser.add_argument("--move", type=Path, help="how the surfaces are taken to that scan, see scrollread.move")
    asked = parser.parse_args()
    nets.SIDE, stride = map(int, asked.window.split(":"))
    nets.UM = asked.um
    passes, scroll = [cli.parse_pass(p) for p in asked.passes.split(",")], cli.SCROLLS[asked.scroll]
    if asked.scan and "," in asked.scan:
        place, level, um = asked.scan.split(",")
        cli.SCROLLS["asked"] = dict(scan=place, level=int(level), um=float(um))
        root, level, um = cli.scan_of("asked")
    else:
        root, level, um = cli.scan_of(asked.scroll, asked.scan)
    scan = Scan(root, level, memory=asked.memory * 1e9)
    everything = cli.load(asked.windings)
    axis, segments = axis_of(everything, scroll.get("axis")), []
    for name, folder, ink, judged, held in known(asked.scroll, asked.out, [s for s in asked.segments.split(",") if s]):
        segment = Segment(name, folder, ink, judged, held, scroll["level"])
        there = segment.there
        found = sc.locate(segment.points[there], everything)
        number, row, column, away = (np.full(there.shape, fill, float) for fill in (-1, 0, 0, np.inf))
        for picture, values in zip((number, row, column, away), found):
            picture[there] = values
        segment.on = number.astype(int), row, column
        passed = number >= 0
        for k in np.unique(number[passed]).astype(int):
            here = number == k
            mark(everything[k], row[here], column[here])
        mark(segment.surface, segment.y[there], segment.x[there])
        inside = segment.judged & there
        share = {
            everything[k].name: round(float((number[inside] == k).mean()), 3)
            for k in np.unique(number[inside & passed]).astype(int)
        }
        segment.facts = dict(
            scroll=asked.scroll,
            segment=name,
            cm2=round(float(inside.sum()) * (3 * scroll["um"] * 1e-4) ** 2, 2),
            ink=round(float(segment.ink[inside].mean()), 3),
            passed=round(float(passed[inside].mean()), 3),  # share of the labelled places where a winding passes
            away=round(float(np.median(away[inside & passed])), 2) if passed[inside].any() else None,
            windings=dict(sorted(share.items(), key=lambda s: -s[1])[:4]),
        )
        print(segment.facts, flush=True)
        segments.append(segment)
    used = [s for s in everything if s.wanted is not s.there]
    sides = inward(used, axis)[0], [inward([segment.surface], axis)[0] for segment in segments]
    if asked.move:
        move = Move.load(asked.move)
        for surface in everything + [segment.surface for segment in segments]:
            move.surface(surface, scroll["um"] / um)
    quick = not asked.slow and nets.compiles()
    networks = {n: nets.load(asked.models / f"{n}.pth", quick=quick) for n in dict.fromkeys(p.net for p in passes)}
    options = dict(stride=stride, most=asked.cubes // 3, room=asked.cubes, join=cli.mean_of_odds, quick=quick)
    options.update(batch=asked.batch or (8 if quick else 4))
    folder, start = asked.out / f"{asked.name}-automatic", time.time()
    shutil.rmtree(folder, ignore_errors=True)
    area = rd.read(scan, um, used, sides[0], networks, passes, folder, **options)
    print(f"automatic windings: {area:.0f} cm2 read in {time.time() - start:.0f} s", flush=True)
    maps = {k: Map(folder / s.name / "ink") for k, s in enumerate(everything) if any(s is u for u in used)}
    if not asked.automatic:
        mine = asked.out / f"{asked.name}-published"
        shutil.rmtree(mine, ignore_errors=True)
        for segment, side in zip(segments, sides[1]):
            rd.read(scan, um, [segment.surface], side, networks, passes, mine, **options)
    with open(asked.out / f"{asked.name}-scores.jsonl", "a") as file:
        for segment in segments:
            number, row, column = segment.on
            pictures = {
                "automatic": sc.looked_up(maps, number.ravel(), row.ravel(), column.ravel()).reshape(number.shape)
            }
            if not asked.automatic:
                own = Map(mine / segment.surface.name / "ink")
                where = np.where(segment.there, 0, -1).ravel()
                pictures["published"] = sc.looked_up([own], where, segment.y.ravel(), segment.x.ravel()).reshape(
                    number.shape
                )
            whole = segment.judged & segment.there
            both = np.all([p > 0 for p in pictures.values()], 0) & whole  # what every method has read
            facts = dict(
                segment.facts,
                passes=asked.passes,
                window=asked.window,
                um=asked.um,
                compared=round(float(both.sum() / max(whole.sum(), 1)), 3),
            )
            parts = [("", both), (" everywhere", whole)]  # everywhere: ink where nothing was read counts as missed
            if segment.held is not None:
                parts.append((" held out", both & segment.held))
            for part, here in parts:
                if not here.any():
                    continue
                for kind, picture in pictures.items():
                    roc, ap, false = sc.measure(picture[here] / 255, segment.ink[here])
                    facts[kind + part] = dict(ap=round(ap, 4), roc=round(roc, 4), false80=round(false, 4))
            print(json.dumps(facts), flush=True)
            file.write(json.dumps(facts) + "\n")
            np.savez_compressed(
                asked.out / f"{asked.name}-{segment.name}.npz", ink=segment.ink, judged=segment.judged, **pictures
            )
    scan.close()
