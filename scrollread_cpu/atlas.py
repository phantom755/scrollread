"""CPU-only cache for active CT blocks. Avoid the extra staging area for device transfer."""

import numpy as np
import torch
from scrollread.scan import View

from .sampling import planes


class LocalView(View):
    planes = planes


class LocalAtlas:
    """Copy directly into stable output slots. Do not alias the read-ahead scan buffer."""

    def __init__(self, scan, most, device="cpu", pool=None, quick=False):
        if torch.device(device).type != "cpu" or quick or most < 0:
            raise ValueError(
                "A local atlas requires CPU, no compilation, and a nonnegative size"
            )
        self.scan, self.edge, self.most = scan, int(scan.edge), int(most)
        size = self.edge**3
        self.voxels = torch.empty(
            (self.most + 1) * size, device="cpu", dtype=torch.uint8
        )
        self._chunks = self.voxels.numpy().reshape(-1, size)
        self._chunks[0].fill(0)
        self._free = list(range(1, self.most + 1))
        self._resident = {}
        self.pool = pool
        self.copied = 0
        self.look_up = None

    def bring(self, cubes, slots, used):
        # Retain the precise slots a previously issued view may still refer to.
        if len(cubes) != len(slots) or len(set(cubes)) != len(cubes):
            raise ValueError("Expected a unique list of cubes with matching slots")
        missing = [
            (c, s) for c, s in zip(cubes, slots, strict=True) if c not in self._resident
        ]
        if len(missing) > len(self._free):
            reserved = set(cubes).union(*used)
            evict = [c for c in self._resident if c not in reserved]
            if len(missing) > len(self._free) + len(evict):
                return None
            for c in evict[: len(missing) - len(self._free)]:
                self._free.append(self._resident.pop(c))
        copies = [(c, s, self._free[-i - 1]) for i, (c, s) in enumerate(missing)]

        def place(record):
            _, source, dest = record
            np.copyto(self._chunks[dest], self.scan.room[source])

        if self.pool:
            list(self.pool.map(place, copies))
        else:
            for item in copies:
                place(item)
        for c, _, dest in copies:
            self._free.pop()
            self._resident[c] = dest
        self.copied += len(copies)
        indices = np.zeros(self.scan.grid, np.int64)
        if len(cubes):
            indices[tuple(np.asarray(cubes).T)] = [self._resident[c] for c in cubes]
        return LocalView(self, torch.from_numpy(indices.ravel()))
