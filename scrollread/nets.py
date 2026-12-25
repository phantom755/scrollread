"""The open ink detectors that are used, and the scaling of the grey values that they were trained with.

  argus-v3    https://huggingface.co/ruiconte/argus-v3 (MIT)
  rectina-m6  https://huggingface.co/evilaliv3/rectina (m6, MIT)
Both are the network of the Vesuvius Challenge team's ink_9um models: a small 3D stem that weighs 17 planes, then a
residual U-Net on the flat picture. Only the weights are read, as plain data; nothing in the files can run.
"""

import importlib.util

import numpy as np
import torch
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
from torch import nn

SIDE, PLANES = 640, 17  # pixels and planes of one reading
UM = 8.64  # micrometres per pixel and plane


def unet():
    return ResidualEncoderUNet(
        input_channels=32,
        n_stages=6,
        features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv2d,
        kernel_sizes=[[3, 3]] * 6,
        strides=[[1, 1]] + [[2, 2]] * 5,
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        num_classes=1,
        n_conv_per_stage_decoder=[1] * 5,
        conv_bias=True,
        norm_op=nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )


class Reader(nn.Module):
    """grey values [batch, planes, rows, columns], scaled -> ink as log odds [batch, rows, columns]"""

    NAMES = (
        ("network.shared_encoder.", "flat.encoder."),
        ("network.shared_decoder.", "flat.decoder."),
        ("network.task_heads.ink.", "flat.decoder.seg_layers.4."),
        ("depth_fusion.features.", "stem."),
        ("depth_fusion.attention_logits.", "attention."),
    )

    def __init__(self, file):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01, True),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01, True),
        )
        self.attention = nn.Conv3d(16, 1, 1)
        self.flat = unet()
        stored, own = torch.load(file, weights_only=True, map_location="cpu", mmap=True)["model"], {}
        for name, value in stored.items():
            for old, new in self.NAMES:
                name = name.replace(old, new)
            own[name] = value
            if name.startswith("flat.encoder."):  # the decoder holds the encoder a second time
                own[name.replace("flat.encoder.", "flat.decoder.encoder.")] = value
        missing, extra = self.load_state_dict(own, strict=False)
        unused = [k for k in missing if k.startswith("flat.decoder.seg_layers.") and ".4." not in k]
        if extra or len(unused) != len(missing):
            raise ValueError(f"{file} is not a network of this kind: {extra[:3]} {missing[:3]}")

    def forward(self, x):
        features = self.stem(x[:, None])
        share = self.attention(features).float().softmax(2).to(features.dtype)
        flat = torch.cat([(share * features).sum(2), features.amax(2)], 1)
        return self.flat(flat.contiguous(memory_format=torch.channels_last))[:, 0].float()


class Norm(nn.Module):
    """The same as InstanceNorm2d and InstanceNorm3d with a scale and a shift, but quicker where channels come last."""

    def __init__(self, old):
        super().__init__()
        self.weight, self.bias, self.eps = old.weight, old.bias, old.eps

    def forward(self, x):
        over = tuple(range(2, x.dim()))
        shape = (1, -1) + (1,) * len(over)
        variance, mean = torch.var_mean(x.float(), over, unbiased=False, keepdim=True)
        scale = self.weight.view(shape) / (variance + self.eps).sqrt()
        return torch.addcmul((self.bias.view(shape) - mean * scale).to(x.dtype), x, scale.to(x.dtype))


class Scaled(nn.Module):
    """A reader that takes 8-bit planes and, for each block, the table that scales its grey values."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, planes, table):
        flat = planes.reshape(len(planes), -1).long()
        return self.net(table.gather(1, flat).reshape(planes.shape)).sigmoid()


def compiles():
    """Whether PyTorch can compile networks for the graphics card here. That takes Triton, which Windows lacks."""
    return importlib.util.find_spec("triton") is not None


def load(file, device="cuda", quick=True):
    """A network from its file of weights. quick: compiled, which takes a minute or two at the first run."""
    net = Reader(file)
    for part in list(net.modules()):
        for name, child in list(part.named_children()):
            if isinstance(child, (nn.InstanceNorm2d, nn.InstanceNorm3d)):
                setattr(part, name, Norm(child))
    net = Scaled(net).eval().requires_grad_(False).to(device)
    net.net.flat.to(memory_format=torch.channels_last)
    net.net.stem.to(memory_format=torch.channels_last_3d)
    return torch.compile(net, mode="max-autotune-no-cudagraphs") if quick else net


def histograms(blocks):
    """How often each grey value comes in every plane of 8-bit blocks [batch, planes, rows, columns]."""
    count, planes = blocks.shape[:2]
    first = torch.arange(count * planes, device=blocks.device).view(count, planes, 1) * 256
    codes = blocks.reshape(count, planes, -1).long() + first
    return torch.bincount(codes.view(-1), minlength=count * planes * 256).view(count, planes, 256)


def tables(histogram):
    """For every block the table of its scaled grey values: by its own median and spread, without its darkest and
    brightest hundredth. histogram: [batch, 256]. This is how the readers were trained, and exact for 8-bit values.
    """
    count, device, size = len(histogram), histogram.device, int(histogram[0].sum())
    grey = torch.arange(256, device=device, dtype=torch.float64).expand(count, 256)

    def quantile(values, histogram, share):
        below, place = histogram.cumsum(1), share * (size - 1)
        first, second = int(np.floor(place)), int(np.ceil(place))
        rank = lambda k: torch.searchsorted(below, torch.full((count, 1), k + 1, device=device)).clamp(max=255)
        lower, upper = values.gather(1, rank(first)), values.gather(1, rank(second))
        return lower + (upper - lower) * (place - first)

    low, middle, high = (quantile(grey, histogram, share) for share in (0.01, 0.5, 0.99))
    held = torch.minimum(torch.maximum(grey, low), high)
    away = (held - middle).abs()
    order = away.argsort(1)
    spread = 1.4826 * quantile(away.gather(1, order), histogram.gather(1, order), 0.5)
    mean = (grey * histogram).sum(1, True) / size
    deviation = (((grey - mean) ** 2 * histogram).sum(1, True) / size).sqrt()
    spread = torch.where(spread < 1e-6, deviation.clamp(min=1e-3), spread)
    return ((held - middle) / spread).float()
