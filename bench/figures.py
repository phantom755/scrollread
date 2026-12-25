"""Pictures of published text beside several readings of it, from what known.py has written.

usage: figures.py <picture.png> --columns "title=name:kind" ... --rows "title=folder:segment" ...

name: the --name that known.py was given; kind: automatic or published (the surface). Every row shows the window (36 x
15 mm, or less) that holds the most labelled ink. Under each reading stands its average precision on the whole labelled
part of the segment, not only on the window.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scrollread import cli  # noqa: E402

EVERY = 3  # known.py looks at every third place of the full picture


def grey(ink):
    """A reading as a picture: white where nothing was read, light paper, dark ink (all of it from 0.8 on)."""
    dark = np.clip((ink.astype(np.float32) - 1) / 254, 0, 1)
    return np.where(ink > 0, 0.92 * (1 - np.clip((dark - 0.2) / 0.6, 0, 1)), 1.0)


def label(ink, judged):
    return np.where(ink & judged, 0.0, np.where(judged, 0.84, 0.96))


def window(ink, um, wide, high):
    """The part of this size, in millimetres, with the most ink."""
    mm = EVERY * um / 1000
    height, width = min(int(high / mm), ink.shape[0]), min(int(wide / mm), ink.shape[1])
    total = cv2.integral(ink.astype(np.float64))
    share = total[height:, width:] - total[:-height, width:] - total[height:, :-width] + total[:-height, :-width]
    row, column = np.unravel_index(share.argmax(), share.shape)
    return slice(row, row + height), slice(column, column + width)


def row_of(text):
    """title=folder:segment; the folder may begin with the letter of a drive"""
    title, rest = text.split("=", 1)
    folder, segment = rest.rsplit(":", 1)
    return title, Path(folder), segment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--columns", nargs="+", required=True)
    parser.add_argument("--rows", nargs="+", required=True)
    parser.add_argument("--size", type=float, nargs=2, default=(36, 15), metavar=("WIDE", "HIGH"), help="millimetres")
    parser.add_argument("--dpi", type=int, default=150)
    asked = parser.parse_args()
    columns = [c.rsplit("=", 1) for c in asked.columns]
    columns = [(title, *place.split(":")) for title, place in columns]
    rows, tall = [], []
    for title, folder, segment in map(row_of, asked.rows):
        held = {name: np.load(folder / f"{name}-{segment}.npz") for _, name, _ in columns}
        lines = {name: (folder / f"{name}-scores.jsonl").read_text().splitlines() for name in held}
        scores = {  # the last ones, if the measurement was repeated: known.py adds its lines at the end
            name: [s for s in map(json.loads, text) if s["segment"] == segment][-1] for name, text in lines.items()
        }
        first = next(iter(held.values()))
        ink, judged = first["ink"], first["judged"]
        assert all((h["ink"] == ink).all() for h in held.values())
        um = cli.SCROLLS[scores[columns[0][1]]["scroll"]]["um"]
        read = np.min([held[name][kind] for _, name, kind in columns], 0) > 0
        at = window(ink & judged & read, um, *asked.size)
        pictures = [label(ink[at], judged[at])] + [grey(held[name][kind][at]) for _, name, kind in columns]
        rows.append((title, pictures, [None] + [scores[name][kind]["ap"] for _, name, kind in columns], um))
        tall.append(pictures[0].shape[0] / pictures[0].shape[1])
    wide = 3.4
    figure, axes = plt.subplots(
        len(rows),
        len(columns) + 1,
        figsize=(wide * (len(columns) + 1), wide * sum(tall) + 0.32 * len(rows) + 0.35),
        gridspec_kw=dict(height_ratios=tall),
        layout="constrained",
        squeeze=False,
    )
    figure.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0, hspace=0)
    for line, (title, pictures, scores, um) in zip(axes, rows):
        for number, (axis, picture, score) in enumerate(zip(line, pictures, scores)):
            axis.imshow(picture, cmap="gray", vmin=0, vmax=1, interpolation="antialiased")
            axis.set_xticks([])
            axis.set_yticks([])
            for side in axis.spines.values():
                side.set_color("0.75")
            if number == 0:
                axis.set_ylabel(title, fontsize=11)
                height, width = picture.shape
                share, down = 10 / (EVERY * um / 1000) / width, -0.13 / (wide * height / width)
                bar = dict(transform=axis.transAxes, clip_on=False)
                axis.plot([0, share], [down] * 2, color="black", linewidth=2, solid_capstyle="butt", **bar)
                axis.text(share + 0.02, down, "1 cm", fontsize=9, va="center", **bar)
                axis.set_xlabel(" ", fontsize=9, labelpad=2)
            else:
                axis.set_xlabel(f"average precision {score:.3f}", fontsize=9, labelpad=2)
    for axis, title in zip(axes[0], ["published ink label", *(c[0] for c in columns)]):
        axis.set_title(title, fontsize=11)
    asked.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(asked.out, dpi=asked.dpi)
