"""Places where a reading looks like writing: rows of dark, thin shapes of the size of letters on clean papyrus.

As a control the same is looked for along the scroll, where nobody wrote: in the picture with its rows and columns
exchanged. Where both give about the same number of places, the reading shows no text that this simple search can find.
That does not mean that there is none.
"""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import tifffile
from scipy import ndimage

from . import pictures as pic
from .maps import Map

EVERY = 8  # pixels of the reading for one pixel of the small maps
TILTS = np.radians(np.arange(-8, 8.1, 1))


def shapes(small, mm, strong=0.6):
    """Letter-sized dark shapes: [n, (row, column, height, width, clearness)] in millimetres. mm: size of a pixel."""
    value, there = np.clip((small.astype(np.float32) - 1) / 254, 0, 1), small > 0
    dark = (value > strong) & there
    closed = ndimage.binary_closing(np.pad(dark, 4), np.ones((3, 3)))[4:-4, 4:-4]
    found, count = ndimage.label(closed, np.ones((3, 3)))
    if not count:
        return np.zeros((0, 5))
    index, boxes = np.arange(1, count + 1), ndimage.find_objects(found)
    height, width = (np.array([b[k].stop - b[k].start for b in boxes]) * mm for k in (0, 1))
    area = ndimage.sum_labels(dark, found, index) * mm**2
    inside = ndimage.distance_transform_edt(np.pad(closed, 1))[1:-1, 1:-1] * mm
    thick = 2 * ndimage.maximum(inside, found, index)
    good = (height > 1.3) & (height < 5.5) & (width > 0.6) & (width < 9) & (area > 0.6) & (thick < 1.6)
    room, out = int(1.2 / mm), []
    for k in np.nonzero(good)[0]:
        rows, columns = boxes[k]
        box = tuple(slice(max(side.start - room, 0), side.stop + room) for side in (rows, columns))
        around = there[box] & (found[box] != k + 1)
        doubt = (value[box][around] > 0.4).mean() if around.sum() > 20 else 1  # half-dark papyrus around the shape
        fill = area[k] / (height[k] * width[k])  # a blot fills its box, a letter does not
        clear = np.clip(1.2 - 2.2 * doubt, 0, 1) * np.clip(2 - 2 * fill, 0, 1)
        y, x = ndimage.center_of_mass(found[box] == k + 1)
        out.append(((box[0].start + y) * mm, (box[1].start + x) * mm, height[k], width[k], clear))
    return np.array(out).reshape(-1, 5)


def rows_of(found, reach=14.0, near=0.7):
    """For every shape the best straight row through it: (sum of the clearness of its members, its members)."""
    best, (y, x, clear) = [], found[:, [0, 1, 4]].T
    for k in range(len(found)):
        close = np.nonzero((np.abs(x - x[k]) < reach) & (np.abs(y - y[k]) < 0.7 + reach * 0.15))[0]
        top = 0.0, ()
        for tilt in TILTS:
            on = close[np.abs(y[close] - y[k] - np.tan(tilt) * (x[close] - x[k])) < near]
            taken = []
            for m in on[np.argsort(-clear[on])]:  # one shape for every 1.8 mm along the row
                if all(abs(x[m] - x[n]) > 1.8 for n in taken):
                    taken.append(m)
            if clear[taken].sum() > top[0]:
                top = float(clear[taken].sum()), tuple(map(int, taken))
        best.append(top)
    return best


def places(small, mm, side=11.0):
    """Places with rows of shapes, best first. The score sums up the rows within `side` millimetres of the place."""
    found = shapes(small, mm)
    if len(found) < 3:
        return []
    row, out, used = rows_of(found), [], np.zeros(len(found), bool)
    for k in np.argsort([-r[0] for r in row]):
        if used[k] or row[k][0] < 1.5:
            continue
        near = (np.abs(found[:, 0] - found[k, 0]) < side) & (np.abs(found[:, 1] - found[k, 1]) < side)
        lines, seen = [], set()
        for m in sorted(np.nonzero(near)[0], key=lambda m: -row[m][0]):
            fresh = [n for n in row[m][1] if n not in seen and near[n]]
            if len(fresh) >= 3:
                lines.append(sum(found[n, 4] for n in fresh))
                seen.update(row[m][1])
        used |= near
        middle = dict(zip(("row", "column"), (found[k, :2] / mm).astype(int).tolist()))
        out.append(dict(score=round(float(sum(lines)), 2), lines=len(lines), **middle))
    return sorted(out, key=lambda p: -p["score"])


def _places(job):
    return places(*job)


def point(folder, row, column, reach=20):
    """The point of the scan (x, y, z) at a node of a surface, or at the nearest node that has one."""
    box = slice(max(row - reach, 0), row + reach + 1), slice(max(column - reach, 0), column + reach + 1)
    x, y, z = (tifffile.imread(folder / f"{axis}.tif")[box] for axis in "xyz")
    rows, columns = np.nonzero((x > 0) & (y > 0) & (z > 0))
    if not len(rows):
        return None
    k = np.hypot(rows + box[0].start - row, columns + box[1].start - column).argmin()
    return [round(float(axis[rows[k], columns[k]]), 1) for axis in (x, y, z)]


def search(reading, out, spiral, count=48, half=13.0, surfaces=None):
    """Searches all windings of a reading. Writes places.json and sheets with pictures of the best ones.

    In places.json row and column are nodes of the surface. With the folder of the surfaces, the points of the scan
    (x, y, z in voxels) are added for the places that are drawn.
    """
    names = sorted((f.name for f in reading.iterdir() if (f / "ink").is_dir()), key=lambda n: (len(n), n))
    with ThreadPoolExecutor(12) as pool:
        small = dict(zip(names, pool.map(lambda n: Map(reading / n / "ink").read(every=EVERY), names)))
    mm = Map(reading / names[0] / "ink").about["um"] * EVERY / 1000
    with ProcessPoolExecutor(8) as pool:
        jobs = [(small[n], mm) for n in names] + [(np.ascontiguousarray(small[n].T), mm) for n in names]
        results = list(pool.map(_places, jobs, chunksize=4))
    found = [dict(winding=n, **p) for n, ps in zip(names, results) for p in ps]
    found.sort(key=lambda p: -p["score"])
    control = [p["score"] for ps in results[len(names) :] for p in ps]
    for least in (4, 5, 6, 8):
        first, second = sum(p["score"] >= least for p in found), sum(s >= least for s in control)
        print(f"score of {least} or more: {first} places, and {second} in the control along the scroll")
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for k, p in enumerate(found):
        per = Map(reading / p["winding"] / "ink").about["pixels_per_node"] / EVERY
        listed.append(dict(p, row=round(p["row"] / per), column=round(p["column"] / per)))
        if surfaces and k < count:
            folder = surfaces if (surfaces / "x.tif").exists() else surfaces / p["winding"]
            listed[-1]["xyz"] = point(folder, listed[-1]["row"], listed[-1]["column"])
    (out / "places.json").write_text("[\n" + ",\n".join(map(json.dumps, listed)) + "\n]\n")
    half, sheets = int(half / mm), []
    for k, p in enumerate(found[:count]):
        part = np.pad(small[p["winding"]], half)[p["row"] : p["row"] + 2 * half, p["column"] : p["column"] + 2 * half]
        order = pic.turned(Map(reading / p["winding"] / "ink").about, spiral)
        part = cv2.resize(pic.drawn(part, part, order, plain=True), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        sheets.append((f"{k + 1}: {p['winding']}, {p['score']:.1f}", part))
    for k, page in enumerate(pic.packed(sheets, 1960, 1520)):
        pic.save(out / f"places-{k + 1:02d}.png", page)
    return listed
