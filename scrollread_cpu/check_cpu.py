"""No data or checkpoint downloads. Unit tests for the FP32 path."""

import unittest

import torch
from scrollread import nets

from scrollread_cpu import _norm, configure, histograms, kernels, load, session


class CPU(unittest.TestCase):
    def test_histograms_and_grey_values(self):
        rng = torch.Generator().manual_seed(11)
        for b, d, y, x in [(1, 17, 128, 96), (2, 21, 16, 32), (1, 23, 32, 16)]:
            values = torch.randint(
                0, 256, (b, d, y, x), dtype=torch.uint8, generator=rng
            ).transpose(2, 3)
            if b > 1:
                values[0].fill_(120)
            reference = nets.histograms(values)
            self.assertTrue(torch.equal(reference, histograms(values)))
            tables = nets.tables(reference.sum(1))
            right = tables.gather(1, values.reshape(b, -1).long()).view_as(values)
            self.assertTrue(torch.equal(kernels.scale(values, tables), right))
        with self.assertRaises(ValueError):
            histograms(torch.zeros(1, 17, 8, 8))
        with self.assertRaises(ValueError):
            kernels.scale(values, tables.double())

    @torch.inference_mode()
    def test_projection(self):
        rng = torch.Generator().manual_seed(19)
        for b, h, w in [(1, 32, 32), (2, 33, 17), (1, 2, 3)]:
            features = torch.randn((b, 17, h, w, 16), generator=rng).permute(
                0, 4, 1, 2, 3
            )
            a = torch.randn(b, 1, 17, h, w, generator=rng).softmax(2)
            correct = torch.cat([(features * a).sum(2), features.amax(2)], 1)
            measured = kernels.reduce_depth(features, a)
            torch.testing.assert_close(measured, correct, rtol=1e-5, atol=1e-6)
            self.assertTrue(measured.is_contiguous(memory_format=torch.channels_last))
            with self.assertRaises(ValueError):
                kernels.reduce_depth(features[:, :14], a)

    @torch.inference_mode()
    def test_norm(self):
        norm = nets.Norm(torch.nn.InstanceNorm3d(16, affine=True))
        rng = torch.Generator().manual_seed(55)
        for offset, gain in [(0.0, 1.0), (10.0, 0.0), (3.0, 1.0e-7), (20.0, 2.0)]:
            x = (
                torch.randn((2, 17, 32, 32, 16), generator=rng) * gain + offset
            ).permute(0, 4, 1, 2, 3)
            saved = x.clone()
            torch.testing.assert_close(_norm(norm, x), norm(x), rtol=1e-6, atol=1e-6)
            self.assertTrue(torch.equal(x, saved))

    def test_restore(self):
        before = nets.load, nets.histograms, torch.get_num_threads()
        with self.assertRaisesRegex(ValueError, "marker"), session(2):
            self.assertIs(nets.load, load)
            self.assertIs(nets.histograms, histograms)
            with self.assertRaises(RuntimeError), session(2):
                self.fail("Nested sessions need a guard")
            raise ValueError("marker")
        self.assertEqual((nets.load, nets.histograms, torch.get_num_threads()), before)
        with self.assertRaises(ValueError):
            configure(99)
        with self.assertRaises(ValueError):
            load(None, device="cuda")


if __name__ == "__main__":
    configure(4)
    unittest.main(verbosity=2)
