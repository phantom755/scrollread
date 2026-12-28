"""Optional CPU inference for the 17-plane, 16-feature ScrollRead release."""

from contextlib import contextmanager
from types import MethodType

import numba
import numpy as np
import torch
from scrollread import nets
from torch import nn

from . import kernels
from .kernels import histograms

__all__ = ["configure", "histograms", "load", "session"]

# Keep a reference to the original loader while the CLI uses the local one.
_original_load = nets.load


def configure(threads=8):
    """Set the process and Numba worker limits. Run in a dedicated process."""
    if not (
        isinstance(threads, int)
        and 1 <= threads <= min(8, numba.config.NUMBA_NUM_THREADS)
    ):
        raise ValueError("Use 1 to 8 threads, within the NUMBA_NUM_THREADS limit")
    torch.set_num_threads(threads)
    numba.set_num_threads(threads)


def _conv(self, x):
    return torch.mkldnn_convolution(
        x, self.weight, self.bias, self.padding, self.stride, self.dilation, self.groups
    )


# Chunked double-precision moments leave the features in channels-last order.
# For almost constant channels the subtraction is ill-conditioned. Fall back
# to the published variance kernel for the whole layer in that case.
def _norm(self, x):
    if x.dtype != torch.float32 or x.device.type != "cpu" or torch.is_grad_enabled():
        return nets.Norm.forward(self, x)
    b, c = x.shape[:2]
    order = (0, *range(2, x.ndim), 1)
    z = x.permute(order)
    if not z.is_contiguous():
        return nets.Norm.forward(self, x)
    data = z.view(b, -1, c).numpy()
    sums = kernels.partial_stats(data).sum(1)
    mu = sums[:, 0, :] / data.shape[1]
    second = sums[:, 1, :] / data.shape[1]
    var = second - mu**2
    if np.any(var <= 2e-9 * second):
        return nets.Norm.forward(self, x)
    shape = (b, c) + (1,) * (x.ndim - 2)
    mean = torch.from_numpy(mu.astype("f")).view(shape)
    variance = torch.from_numpy(var.astype("f")).view(shape)
    kshape = (1, c) + (1,) * (x.ndim - 2)
    scale = self.weight.view(kshape) / (variance + self.eps).sqrt()
    return torch.addcmul(self.bias.view(kshape) - mean * scale, x, scale)


class _Local(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    @torch.inference_mode()
    def forward(self, x, table):
        if (
            self.training
            or x.ndim != 4
            or x.shape[1] != 17
            or x.shape[2] % 32
            or x.shape[3] % 32
            or torch.is_autocast_enabled("cpu")
        ):
            raise ValueError(
                "Expected an eval reader and 17 planes aligned to multiples of 32, without autocast"
            )
        v = kernels.scale(x, table)
        h = self.net.stem(v[:, None])
        attention = self.net.attention(h).float().softmax(2)
        flat = kernels.reduce_depth(h, attention)
        del h, attention
        return self.net.flat(flat)[:, 0].float().sigmoid()


def load(file, device="cpu", quick=False):
    """Load an independent inference-only copy. No checkpoint writes."""
    if torch.device(device).type != "cpu" or quick:
        raise ValueError("This backend only handles uncompiled CPU inference")
    if (
        nets.PLANES != 17
        or not torch.backends.mkldnn.is_available()
        or not torch.backends.mkldnn.enabled
        or not callable(getattr(torch, "mkldnn_convolution", None))
    ):
        raise RuntimeError(
            "Requires ScrollRead's 17-plane networks and a PyTorch build with oneDNN"
        )
    model = _original_load(file, "cpu", False)
    body = model.net
    if body.attention.in_channels != 16 or body.attention.out_channels != 1:
        raise RuntimeError("Unexpected ScrollRead architecture")
    for mod in body.modules():
        if isinstance(mod, nets.Norm):
            mod.forward = MethodType(_norm, mod)
        elif isinstance(mod, (nn.Conv2d, nn.Conv3d)):
            if mod.padding_mode != "zeros" or isinstance(mod.padding, str):
                raise RuntimeError("Unsupported convolution padding")
            mod.forward = MethodType(_conv, mod)
    return _Local(body).eval()


@contextmanager
def session(threads=8, *, sampling=True):
    """Use ScrollRead's ordinary CLI inside an isolated CPU-only process.

    Temporarily binds its loader and histogram function. Do not use this
    context in a service sharing the global ScrollRead module across requests.
    """
    if nets.load is not _original_load:
        raise RuntimeError("Another reader override is already active")
    old_t, old_n = torch.get_num_threads(), numba.get_num_threads()
    from scrollread import read as reading

    from .atlas import LocalAtlas

    old_atlas = reading.Atlas
    old_hist = nets.histograms
    try:
        configure(threads)
        nets.load, nets.histograms = load, histograms
        if sampling:
            reading.Atlas = LocalAtlas
        yield
    finally:
        reading.Atlas = old_atlas
        nets.load, nets.histograms = _original_load, old_hist
        torch.set_num_threads(old_t)
        numba.set_num_threads(old_n)
