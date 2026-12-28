"""Check the CPU sampler against ScrollRead, including corners of sparse Zarr chunks."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
from scrollread import scan

from scrollread_cpu import configure
from scrollread_cpu.atlas import LocalAtlas
from scrollread_cpu.sampling import planes


def views(edge, seed):
    rng = np.random.default_rng(seed)
    grid = (3, 4, 3)
    numbers = rng.permutation(36) + 1
    numbers[4::5] = 0
    voxels = rng.integers(256, size=(37, edge**3), dtype=np.uint8)
    voxels[0].fill(0)
    info = SimpleNamespace(
        grid=grid, shape=tuple(n * edge - 5 for n in grid), edge=edge, room=voxels
    )
    obj = SimpleNamespace(
        scan=info,
        voxels=torch.from_numpy(voxels.reshape(-1)),
        edge=edge,
        look_up=scan._look_up,
    )
    return scan.View(obj, torch.from_numpy(numbers.astype(np.int64)))


class Sampler(unittest.TestCase):
    def test_planes(self):
        for edge in [32, 64, 128]:
            view = views(edge, 771)
            rng = np.random.default_rng(42 + edge)
            n = 20013
            p = rng.uniform(-20, max(view.shape) + 20, (3, n)).astype("f")
            q = np.array(
                np.meshgrid(
                    *[
                        [
                            step * edge + t
                            for step in [1, 2]
                            for t in [0.0, 0.001, -0.001, 0.5, -0.5, -1.0]
                        ]
                    ]
                    * 3
                )
            ).reshape(3, -1)
            p[:, : q.shape[1]] = q
            normal = rng.normal(size=(3, n)).astype("f")
            normal /= np.linalg.norm(normal, axis=0)
            normal[:, ::9] = np.array([[1], [0], [0]])
            offsets = [o * 8.64 / 9.362 for o in range(-8, 13)]
            a, b = torch.from_numpy(p), torch.from_numpy(normal)
            gold = view.planes(a, b, offsets)
            local = planes(view, a, b, offsets)
            np.testing.assert_array_equal(local.numpy(), gold.numpy())
            with self.assertRaises(ValueError):
                a[0, 0] = np.nan
                planes(view, a, b, offsets)
            print("verified", edge, "edge", gold.numel(), "samples")

    def test_cache(self):
        rng = np.random.default_rng(7)
        grid = (2, 2, 3)
        info = SimpleNamespace(
            grid=grid,
            shape=tuple(n * 32 for n in grid),
            edge=32,
            room=rng.integers(1, 256, size=(12, 32**3), dtype=np.uint8),
        )
        cubes = list(np.ndindex(grid))
        gold = info.room.copy()
        with ThreadPoolExecutor(2) as pool:
            atlas = LocalAtlas(info, 5, pool=pool)

            def ensure(view, keys):
                rows = view.voxels.numpy().reshape(-1, 32**3)
                for k, slot in enumerate(view.table.numpy()):
                    if k in keys:
                        np.testing.assert_array_equal(rows[slot], gold[k])
                    else:
                        self.assertEqual(slot, 0)
                self.assertFalse(rows[0].any())

            x = atlas.bring(cubes[:3], range(3), [])
            info.room[:3].fill(0)
            y = atlas.bring(cubes[1:5], range(1, 5), [cubes[:3]])
            ensure(x, [0, 1, 2])
            ensure(y, [1, 2, 3, 4])
            self.assertEqual(atlas.copied, 5)
            self.assertIsNone(atlas.bring(cubes[3:7], range(3, 7), [cubes[1:5]]))
            ensure(y, [1, 2, 3, 4])
            z = atlas.bring(cubes[3:7], range(3, 7), [])
            ensure(z, [3, 4, 5, 6])
            self.assertEqual(atlas.copied, 7)
            with self.assertRaises(ValueError):
                atlas.bring([cubes[0]] * 2, [0, 0], [])


if __name__ == "__main__":
    configure(4)
    unittest.main(verbosity=2)
