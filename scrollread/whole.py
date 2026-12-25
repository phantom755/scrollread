"""The whole scroll in one picture, as it would lie unrolled: every winding goes on where the one before it ends."""

import cv2
import numpy as np

from .maps import Map
from .pictures import drawn, turned
from .score import locate


def laid_out(surfaces, orders, axis):
    """Where the windings lie on the unrolled scroll: (row, column) of the first node of each, in nodes.

    surfaces: in the order of the text. orders: the rows and columns of each as the text is read, see `turned`.
    axis: see surface.axis_of. Windings may overlap: those of sheetwalk begin on the sheet of the one before, a few
    millimetres before its end. There the two are laid over each other. Else the way around the axis from the end of
    one to the beginning of the next is left free, so that what is torn off leaves a gap.
    """

    def around(points):
        """Angle and distance of points as seen from the axis."""
        y, x = axis(points[..., 2])
        return np.arctan2(points[..., 1] - y, points[..., 0] - x), np.hypot(points[..., 1] - y, points[..., 0] - x)

    held, sense = [], 0.0
    for surface, order in zip(surfaces, orders):
        there, points = surface.there[order], surface.points[order]
        rows = np.nonzero(there.any(1))[0]
        first, last = there[rows].argmax(1), there.shape[1] - 1 - there[rows][:, ::-1].argmax(1)
        heights = np.array([np.median(points[r, there[r], 2]) for r in rows])
        held.append((rows, heights, first, last, points[rows, first], points[rows, last]))
        steps = np.diff(around(points[rows[:: 1 + len(rows) // 100]])[0], axis=1)
        sense += np.nansum((steps + np.pi) % (2 * np.pi) - np.pi)
    rise = np.median(np.concatenate([np.diff(heights) / np.diff(rows) for rows, heights, *_ in held]))  # for one row
    tops, across = np.array([np.median(heights / rise - rows) for rows, heights, *_ in held]), [0.0]
    tops = (tops - tops.min()).round().astype(int)
    for k in range(1, len(held)):
        (rows, _, _, end, _, left), (others, _, begin, _, right, _) = held[k - 1 : k + 1]
        before, width = surfaces[k - 1], surfaces[k - 1].there.shape[1]
        found, _, column, _ = locate(right, [before], near=0.12 * before.step)
        column = np.interp(column, np.arange(width), np.arange(width)[orders[k - 1][1]].argsort())
        on = (found >= 0) & (column > width / 2)  # its first half lies one turn further out, not on the same sheet
        _, a, b = np.intersect1d(rows + tops[k - 1], others + tops[k], return_indices=True)
        if on.sum() >= 10:
            across.append(across[-1] + float(np.median(column[on] - begin[on])))
        elif len(a):
            (start, far), (stop, near) = around(left[a]), around(right[b])
            turn = (np.sign(sense) * (stop - start) + np.pi / 2) % (2 * np.pi) - np.pi / 2  # may go back a little
            gap = turn * (far + near) / 2 / before.step
            across.append(across[-1] + float(np.median(end[a] + gap - begin[b])))
        else:
            across.append(across[-1] + width)
    return np.array([tops, across]).T - [0, min(across)]


def picture(reading, surfaces, spiral, axis, every=32, wide=1600, plain=False):
    """All windings side by side in the order in which the text runs, the outermost first, broken into lines like the
    text of a page. The name of a winding stands below its beginning.

    surfaces: the windings from the innermost outward. axis: see surface.axis_of. every: pixels of the reading for one
    of the picture. wide: pixels in a line
    """
    surfaces, parts = surfaces[::-1], []
    inks = [Map(reading / surface.name / "ink") for surface in surfaces]
    orders = [turned(ink.about, spiral) for ink in inks]
    for surface, ink, order, at in zip(surfaces, inks, orders, laid_out(surfaces, orders, axis)):
        per = ink.about["pixels_per_node"] / every
        box = tuple(slice(0, round(n * per)) for n in surface.there.shape)
        papyrus = Map(reading / surface.name / "papyrus")
        part = drawn(ink.read(every=every)[box], papyrus.read(every=every)[box], order, plain)
        parts.append((surface.name, *(round(k * per) for k in at), part))
    high = max(y + part.shape[0] for _, y, _, part in parts)
    lines, foot = -(-max(x + part.shape[1] for _, _, x, part in parts) // wide), 24
    out, free = np.full((high + foot, lines * wide, 3), 255, np.uint8), 0
    for name, y, x, part in parts:
        place = out[y : y + part.shape[0], x : x + part.shape[1]]
        np.minimum(place, part, out=place)  # where two overlap, white does not cover ink
        x = min(x, (x // wide + 1) * wide - 9 * len(name))  # not over the end of a line
        if x >= free:  # there is no room for the names of the narrow innermost windings
            cv2.putText(out, name, (x, high + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1, cv2.LINE_AA)
            free = x + 9 * len(name)
    return np.concatenate(np.split(out, lines, axis=1))
