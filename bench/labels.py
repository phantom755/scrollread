"""The published ink labels in the open-data bucket: pictures in Zarr version 3, one file with an index at its end."""

import json
import re

import numcodecs
import numpy as np
from published import listing

from scrollread.scan import BUCKET, read_file


def picture(root):
    """A 2D uint8 array of Zarr version 3 (sharded, blosc), as these labels are stored."""
    meta = json.loads(read_file(root + "zarr.json"))
    shape, outer = meta["shape"], meta["chunk_grid"]["configuration"]["chunk_shape"]
    shard = meta["codecs"][0]
    assert shard["name"] == "sharding_indexed" and meta["data_type"] == "uint8", meta
    inner = shard["configuration"]["chunk_shape"]
    out, blosc = np.full(shape, meta["fill_value"], np.uint8), numcodecs.Blosc()
    grid = [o // i for o, i in zip(outer, inner)]
    size = grid[0] * grid[1] * 16 + 4  # offset and length of every piece, and a check sum
    for top in range(0, shape[0], outer[0]):
        for left in range(0, shape[1], outer[1]):
            data = read_file(f"{root}c/{top // outer[0]}/{left // outer[1]}")
            if data is None:
                continue
            index = np.frombuffer(data[-size:-4], "<u8").reshape(*grid, 2)
            for i, j in np.argwhere(index[..., 0] != 2**64 - 1):
                offset, length = map(int, index[i, j])
                piece = np.frombuffer(blosc.decode(data[offset : offset + length]), np.uint8).reshape(inner)
                a, b = top + i * inner[0], left + j * inner[1]
                height, width = min(inner[0], shape[0] - a), min(inner[1], shape[1] - b)
                if height > 0 and width > 0:
                    out[a : a + height, b : b + width] = piece[:height, :width]
    return out


def labelled(scroll, volume):
    """Segments with labels drawn on this scan: {name: folder with inklabels.zarr and supervision.zarr}."""
    out = {}
    for segment in listing(f"{scroll}/segments/"):
        for kind in listing(segment + "ink-labels/"):
            if volume in kind:
                newest = sorted(listing(kind))[-1]
                out[segment.rstrip("/").split("/")[-1]] = newest
    return out


def label(folder, level=2):
    """ink, judged, held out (None if there is no such part) at a level of the pyramid."""
    names = {re.sub(r"\.zarr/$", "", f.split("/")[-2] + "/") for f in listing(folder)}
    get = lambda name: picture(f"{BUCKET}{folder}{name}.zarr/{level}/") > 0 if name in names else None
    return get("inklabels"), get("supervision"), get("validation")
