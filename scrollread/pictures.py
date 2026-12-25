"""Pictures of what was read, turned the way the text is read: dark ink on light papyrus."""

from pathlib import Path

import cv2
import numpy as np

from .maps import Map


def turned(about, spiral):
    """The rows and columns of the grid of a surface (see read.read for `about`) in the order in which the text is read.

    The writing is on the side that faces the axis. The grid of some surfaces is a mirror image when it is seen from
    there: those whose normals, as the grid turns, point to the axis. The end of the scroll that is the top follows from
    the sense in which the spiral runs outward: with "ACW" it is the one where z is low, with "CW" where it is high.
    This fits all published labels.
    """
    rows = about.get("down", 1) * (-1 if spiral == "CW" else 1)
    return slice(None, None, rows), slice(None, None, -rows if about["inward"] > 0 else rows)


def even(papyrus, width=24):
    """Papyrus with its slow changes of brightness taken off, 0 to 1."""
    there = (papyrus > 0).astype(np.float32)
    if not there.any():
        return there
    share = cv2.GaussianBlur(there, (0, 0), width)
    light = cv2.GaussianBlur(papyrus.astype(np.float32), (0, 0), width) / np.maximum(share, 1e-3)
    fine = (papyrus - light) * there
    spread = np.percentile(np.abs(fine[there > 0]), 95) + 1e-6
    return np.where(there > 0, np.clip(0.75 + 0.25 * fine / spread, 0, 1), 0)


def drawn(ink, papyrus, order, plain=False):
    """One picture of a map of ink (0 = not read) and of the papyrus. order: see `turned`. plain: the ink alone."""
    there = ink > 0
    dark = np.clip((ink.astype(np.float32) - 1) / 254, 0, 1)
    dark = np.clip((dark - 0.2) / 0.6, 0, 1)
    if plain:
        grey = np.where(there, 235 * (1 - dark), 255)
        out = np.repeat(grey[..., None], 3, 2)
    else:
        light = even(papyrus)[..., None]
        paper = np.array([190, 226, 244], np.float32) * (0.55 + 0.45 * light)  # blue, green, red
        out = paper * (1 - dark[..., None]) + np.array([18, 22, 28], np.float32) * dark[..., None]
        out = np.where(there[..., None], out, 255)
    return out.round().astype(np.uint8)[order]


def winding(folder, spiral, every=8, plain=False, name="ink"):
    """All that was read of a winding in one small picture."""
    ink, papyrus = Map(folder / name), Map(folder / "papyrus")
    return trimmed(drawn(ink.read(every=every), papyrus.read(every=every), turned(ink.about, spiral), plain))


def place(folder, spiral, row, column, size=30.0):
    """A part of a winding at full size: the ink on white beside the ink on papyrus, above a bar of one centimetre.

    row, column: the node of the surface in the middle. size: millimetres along each side.
    """
    maps = [Map(folder / name) for name in ("ink", "papyrus")]
    um, per = maps[0].about["um"], maps[0].about["pixels_per_node"]
    half, y, x = round(size * 500 / um), round(row * per), round(column * per)
    parts = [np.zeros((2 * half, 2 * half), np.uint8) for _ in maps]
    top, left = max(y - half, 0), max(x - half, 0)
    for one, part in zip(maps, parts):
        if y + half > top and x + half > left and top < one.shape[0] and left < one.shape[1]:
            read = one.read(top, y + half, left, x + half)
            part[top - y + half :, left - x + half :][: read.shape[0], : read.shape[1]] = read
    if not parts[0].any():
        raise SystemExit(
            f"nothing was read there; {folder.name} has rows to {maps[0].shape[0] / per:.0f} and columns to "
            f"{maps[0].shape[1] / per:.0f}"
        )
    order = turned(maps[0].about, spiral)
    both = np.concatenate([drawn(*parts, order, plain=True), drawn(*parts, order)], 1)
    foot = np.full((round(1000 / um), both.shape[1], 3), 255, np.uint8)
    foot[len(foot) // 3 : -(len(foot) // 3), 10 : 10 + round(10000 / um)] = 0
    return np.concatenate([both, foot])


def save(file, picture):
    """Writes a picture, with any characters in the path (which cv2.imwrite does not take on Windows)."""
    good, data = cv2.imencode(Path(file).suffix, picture)
    if not good:
        size = f"{picture.shape[1]} x {picture.shape[0]}"
        raise SystemExit(f"{file}: a picture of {size} pixels does not fit into this format, try .png")
    Path(file).write_bytes(data.tobytes())


def labelled(picture, text):
    """The picture with a line of text above it."""
    strip = np.full((26, max(picture.shape[1], 12 * len(text)), 3), 255, np.uint8)
    cv2.putText(strip, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    if picture.shape[1] < strip.shape[1]:
        picture = np.pad(picture, ((0, 0), (0, strip.shape[1] - picture.shape[1]), (0, 0)), constant_values=255)
    return np.concatenate([strip, picture])


def packed(pictures, wide=1500, tall=1500, gap=10):
    """Pictures side by side in rows on as few pages as this simple way allows. pictures: [(text, picture)]."""
    pages, page, x, y, row = [], np.full((tall, wide, 3), 255, np.uint8), 0, 0, 0
    for text, picture in pictures:
        one = labelled(picture, text)[:tall, :wide]
        if x and x + one.shape[1] > wide:
            x, y, row = 0, y + row + gap, 0
        if y + one.shape[0] > tall:
            pages.append(page)
            page, x, y, row = np.full((tall, wide, 3), 255, np.uint8), 0, 0, 0
        page[y : y + one.shape[0], x : x + one.shape[1]] = one
        x, row = x + one.shape[1] + gap, max(row, one.shape[0])
    pages.append(page)
    return pages


def trimmed(picture, rim=4):
    """Without the white rows and columns around it."""
    there = (picture < 250).any(2)
    rows, columns = np.nonzero(there.any(1))[0], np.nonzero(there.any(0))[0]
    if not len(rows):
        return picture[:1, :1]
    top, left = max(rows[0] - rim, 0), max(columns[0] - rim, 0)
    return picture[top : rows[-1] + rim, left : columns[-1] + rim]
