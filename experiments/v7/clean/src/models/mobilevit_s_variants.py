"""Ablate channel attention and multi-scale spatial filtering after MobileViT fusion."""

from __future__ import annotations

import math

import torch
from torch import nn

from .mobilevit_s import MobileViTS
from .coordinate_attention import CoordinateAttention


VARIANTS = {
    "v1": "mobilevit_s",
    "v2": "mobilevit_s_se",
    "v3": "mobilevit_s_ms",
    "v4": "mobilevit_s_ms_se",
    "v6": "mobilevit_s_v6",
    "v7": "mobilevit_s_v7",
}


class SqueezeExcitation(nn.Module):
    """Reweight the fused local/global channels for each image, reduction ratio 8."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 8
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class MultiScaleResidual(nn.Module):
    """Retain the input and add a correction from parallel depthwise filters."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.context = None  # V7 adds its 7x7 branch after the shared layers are initialized.
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.wide = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.project = nn.Sequential(
            nn.BatchNorm2d(channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        response = self.local(x) + self.wide(x)
        if self.context is not None:
            response = response + self.context(x)
        return x + self.project(response)


class ResidualCoordinateAttention(nn.Module):
    """Keep a direct path around the two directional gates."""
    def __init__(self, channels):
        super().__init__()
        self.ca = CoordinateAttention(channels, channels, reduction=16)

    def forward(self, x):
        return x + self.ca(x)


class MobileViTSVariant(MobileViTS):
    """Same timm backbone, head and Grad-CAM interface as the archived baseline."""

    def __init__(self, model_name: str, num_classes: int = 6, dropout: float = 0.2) -> None:
        if model_name not in (VARIANTS["v2"], VARIANTS["v3"], VARIANTS["v4"], VARIANTS["v6"], VARIANTS["v7"]):
            raise ValueError(f"Unknown MobileViT-S variant: {model_name}")
        super().__init__(num_classes=num_classes, dropout=dropout)
        self.use_v7 = model_name == VARIANTS["v7"]
        self.cross_stage = self.use_v7 or model_name == VARIANTS["v6"]
        stages = self.backbone.stages
        # Initialize shared components in the same order for each paired seed.
        # Preserve the post-backbone RNG state for the rest of the experiment.
        channels = (96, 128, 160)
        with torch.random.fork_rng(devices=[]):
            ms = [MultiScaleResidual(c) for c in channels]
            se = [SqueezeExcitation(c) for c in channels]
        for i, c in enumerate(channels):
            stage = stages[i + 2]
            fusion = getattr(stage[-1], "conv_fusion", None)
            if getattr(getattr(fusion, "conv", None), "out_channels", None) != c:
                raise RuntimeError("Unexpected MobileViT-S fusion layout. Use timm==1.0.32.")
            if self.cross_stage or model_name in (VARIANTS["v3"], VARIANTS["v4"]):
                stage.add_module("ms", ms[i])
            if self.cross_stage or model_name in (VARIANTS["v2"], VARIANTS["v4"]):
                stage.add_module("se", se[i])

            if self.cross_stage:
                stage.add_module("coord", ResidualCoordinateAttention(c))
        if self.cross_stage:
            self.fusion = nn.Sequential(
                nn.LayerNorm(2*sum(channels)),
                nn.Linear(2*sum(channels), 640, bias=False),
                nn.BatchNorm1d(640),
            )

        if self.use_v7:
            # Shared tensors and the post-init RNG match V6 for the same seed.
            with torch.random.fork_rng(devices=[]):
                for stage, c in zip(list(stages)[2:5], channels):
                    stage.ms.context = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
                self.gate = nn.Linear(2 * sum(channels), 640)
                # Start exactly at V6's fusion gain, then learn per-image, per-feature gates.
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, math.log(0.35 / 0.65))

    def extract_features(self, images):
        if not self.cross_stage:
            return super().extract_features(images)
        net = self.backbone
        x = net.stem(images)
        pooled = []
        for idx, stage in enumerate(net.stages):
            x = stage(x)
            if idx >= 2:
                var, mean = torch.var_mean(x.float(), dim=(2, 3), unbiased=False)
                pooled.extend([mean, (var + 1e-5).sqrt()])
        deep = net.head.global_pool(net.final_conv(x)).flatten(1)
        features = torch.cat(pooled, dim=1)
        gain = torch.sigmoid(self.gate(features)) if self.use_v7 else 0.35
        return deep + gain * self.fusion(features)

    def forward(self, images):
        if not self.cross_stage:
            return super().forward(images)
        head = self.backbone.head
        return head.fc(head.drop(self.extract_features(images)))
