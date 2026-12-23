"""Segmentation networks.

Every model takes a grey image between 0 and 1, shaped (batch, 1, H, W), and returns five channels at the same
resolution: logits for soil, bedrock, sand and big rock, and one extra logit for "out of range" (sky, the rover
itself, or ground further than 30 metres). Normalisation happens inside the model, so Python and the browser
cannot disagree about it.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models as tv

TERRAIN = 4
CHANNELS = TERRAIN + 1
ENCODERS = ("scratch", "resnet18", "mobilenet_v3_large", "segformer_b0")


def conv(inp: int, out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True)
    )


class Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = conv(channels, channels)
        self.second = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.second(self.first(x)))


class ScratchEncoder(nn.Module):
    """Five levels, each at half the resolution of the previous one."""

    def __init__(self, width: int = 24) -> None:
        super().__init__()
        self.channels = [width, width * 2, width * 4, width * 8, width * 10]
        levels, previous = [], 3
        for channels in self.channels:
            levels.append(nn.Sequential(conv(previous, channels, stride=2), Residual(channels)))
            previous = channels
        self.levels = nn.ModuleList(levels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for level in self.levels:
            x = level(x)
            features.append(x)
        return features


class ResNetEncoder(nn.Module):
    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        net = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.channels = [64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        features = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features


class MobileNetEncoder(nn.Module):
    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        net = tv.mobilenet_v3_large(weights=tv.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        blocks = net.features
        self.stages = nn.ModuleList([blocks[:2], blocks[2:4], blocks[4:7], blocks[7:13], blocks[13:16]])
        self.channels = [16, 24, 40, 112, 160]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class UNet(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: tuple[int, ...] = (128, 96, 64, 48), dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        channels = encoder.channels
        blocks, previous = [], channels[-1]
        for skip, out in zip(reversed(channels[:-1]), decoder, strict=True):
            blocks.append(nn.Sequential(conv(previous + skip, out), conv(out, out)))
            previous = out
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(previous, CHANNELS, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *skips, x = self.encoder(x)
        for block, skip in zip(self.decoder, reversed(skips), strict=True):
            x = block(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), skip], dim=1))
        return F.interpolate(self.head(x), scale_factor=2.0, mode="bilinear", align_corners=False)


class SegFormer(nn.Module):
    """SegFormer-B0 with a new head. The pretrained weights have their own licence: check it before sharing them."""

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=CHANNELS)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(num_labels=CHANNELS))
        self.encoder = self.net.segformer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(self.net(x).logits, scale_factor=4.0, mode="bilinear", align_corners=False)


class Segmenter(nn.Module):
    def __init__(self, name: str = "scratch", pretrained: bool = True) -> None:
        super().__init__()
        if name == "scratch":
            self.net: nn.Module = UNet(ScratchEncoder())
        elif name == "resnet18":
            self.net = UNet(ResNetEncoder(pretrained))
        elif name == "mobilenet_v3_large":
            self.net = UNet(MobileNetEncoder(pretrained))
        elif name == "segformer_b0":
            self.net = SegFormer(pretrained)
        else:
            raise ValueError(f"unknown model {name!r}, choose one of {ENCODERS}")
        self.name = name
        self.pretrained = pretrained and name != "scratch"

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Rover photos range from almost black to washed out, so each one is standardised on its own. The result
        # has the scale that networks pretrained on ImageNet expect.
        mean = image.mean(dim=(2, 3), keepdim=True)
        std = (image - mean).square().mean(dim=(2, 3), keepdim=True).add(1e-5).sqrt()
        return self.net(((image - mean) / std).expand(-1, 3, -1, -1))

    def encoder_parameters(self) -> list[nn.Parameter]:
        return list(self.net.encoder.parameters())

    def decoder_parameters(self) -> list[nn.Parameter]:
        encoder = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in encoder]


def decode(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Class map (0-3, or 4 when out of range) and confidence between 0 and 1."""
    probability = logits[:, :TERRAIN].softmax(dim=1)
    confidence, terrain = probability.max(dim=1)
    out = logits[:, TERRAIN].sigmoid()
    is_out = out > 0.5
    return torch.where(is_out, TERRAIN, terrain), torch.where(is_out, out, confidence)
