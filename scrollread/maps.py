"""Pictures that are written piece by piece: 2D arrays in the Zarr format (version 2), one file per tile."""

import json
import os
from pathlib import Path

import numcodecs
import numpy as np
import tifffile

CODEC = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.NOSHUFFLE)


class Map:
    """An 8-bit picture on disk. Pieces that were never written are 0."""

    def __init__(self, folder, shape=None, edge=None, about=None):
        self.folder = Path(folder)
        if shape is not None and not (self.folder / ".zarray").exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            meta = dict(zarr_format=2, shape=list(shape), chunks=[edge, edge], dtype="|u1", order="C", fill_value=0)
            meta.update(filters=None, compressor=CODEC.get_config(), dimension_separator=".")
            (self.folder / ".zattrs").write_text(json.dumps(about or {}))
            (self.folder / ".zarray").write_text(json.dumps(meta))
        meta = json.loads((self.folder / ".zarray").read_text())
        self.shape, self.edge = tuple(meta["shape"]), meta["chunks"][0]
        self.about = json.loads((self.folder / ".zattrs").read_text())
        wanted = shape and (tuple(shape), edge, json.loads(json.dumps(about or {})))
        if wanted and wanted != (self.shape, self.edge, self.about):
            raise ValueError(f"{self.folder} holds another surface, or one that was read in another way")

    def has(self, row, column):
        return (self.folder / f"{row}.{column}").exists()

    def write(self, row, column, picture):
        part = self.folder / f"{row}.{column}.part"
        part.write_bytes(CODEC.encode(np.ascontiguousarray(picture)))
        os.replace(part, self.folder / f"{row}.{column}")

    def tiles(self):
        """(row, column) of all pieces that were written."""
        names = (f.name for f in self.folder.iterdir() if f.name[0] != "." and not f.name.endswith(".part"))
        return sorted(tuple(map(int, name.split("."))) for name in names)

    def tile(self, row, column):
        file = self.folder / f"{row}.{column}"
        try:
            return np.frombuffer(CODEC.decode(file.read_bytes()), np.uint8).reshape(self.edge, self.edge)
        except (RuntimeError, ValueError):
            raise ValueError(f"{file} is damaged: delete it and run `scrollread read` again") from None

    def read(self, top=0, bottom=None, left=0, right=None, every=1):
        """A part of the picture, every n-th pixel (n must divide the edge of the tiles), averaged."""
        edge = self.edge
        bottom, right = min(bottom or self.shape[0], self.shape[0]), min(right or self.shape[1], self.shape[1])
        if every == 1:
            out = np.zeros((bottom - top, right - left), np.uint8)
            for row in range(top // edge, -(-bottom // edge)):
                for column in range(left // edge, -(-right // edge)):
                    if not self.has(row, column):
                        continue
                    data = self.tile(row, column)
                    a, b = max(top, row * edge), min(bottom, (row + 1) * edge)
                    c, d = max(left, column * edge), min(right, (column + 1) * edge)
                    inside = slice(a - row * edge, b - row * edge), slice(c - column * edge, d - column * edge)
                    out[a - top : b - top, c - left : d - left] = data[inside]
            return out
        out = np.zeros((self.shape[0] // every, self.shape[1] // every), np.uint8)
        small = edge // every
        for row, column in self.tiles():
            data = self.tile(row, column).astype(np.float32)
            there = data > 0
            pieces = data.reshape(small, every, small, every).sum((1, 3))
            weight = there.reshape(small, every, small, every).sum((1, 3))
            picture = np.where(weight > every * every / 2, pieces / np.maximum(weight, 1), 0).round().astype(np.uint8)
            out[row * small : (row + 1) * small, column * small : (column + 1) * small] = picture
        return out

    def tiff(self, file):
        """The whole picture as one TIFF that covers the grid of the surface: node (r, c) lies at pixel (r, c) times
        pixels_per_node. This is the frame in which the readings of the Vesuvius Challenge's segments are published.
        """
        rows, columns = self.shape
        if "nodes" in self.about:
            per = self.about["pixels_per_node"]
            rows, columns = (min(round(n * per), m) for n, m in zip(self.about["nodes"], self.shape))
        options = dict(tile=(512, 512), compression="deflate", predictor=True, bigtiff=True)
        options.update(resolution=(1e4 / self.about["um"],) * 2, resolutionunit="CENTIMETER")
        tifffile.imwrite(file, self.read(0, rows, 0, columns), **options)
