"""Ablate channel attention and multi-scale spatial filtering after MobileViT fusion."""

from __future__ import annotations

import torch
from torch import nn
from timm.layers import DropPath

from .mobilevit_s import MobileViTS
from .rep_ms_dw import RepMSDW
from .coordinate_attention import CoordinateAttention


VARIANTS = {
    "v1": "mobilevit_s",
    "v2": "mobilevit_s_se",
    "v3": "mobilevit_s_ms",
    "v4": "mobilevit_s_ms_se",
    "v8": "mobilevit_s_v8",
    "v9": "mobilevit_s_v9",
}


class BlurPool(nn.Module):
    """Fixed channelwise low-pass filter, then 2x subsampling. No learned weights."""
    def __init__(self, channels, taps):
        super().__init__()
        kernel = torch.tensor(taps, dtype=torch.float32)
        kernel = torch.outer(kernel, kernel)
        self.radius = len(taps) // 2
        self.channels = channels
        self.register_buffer('kernel', (kernel/kernel.sum())[None,None].repeat(channels,1,1,1))

    def forward(self, x):
        x = torch.nn.functional.pad(x, (self.radius,)*4, mode='reflect')
        return torch.nn.functional.conv2d(x, self.kernel.to(x.dtype), stride=2, groups=self.channels)


def anti_alias(layer, taps, channels):
    conv = layer.conv
    if conv.stride != (2, 2) or conv.out_channels != channels or conv.padding != (1, 1):
        raise RuntimeError('Unexpected downsampling layer. Check timm 1.0.32.')
    conv.stride = (1, 1)
    return nn.Sequential(layer, BlurPool(channels, taps))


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
    """Retain the input and add a correction from two depthwise receptive fields."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rep = None
        self.drop_path = nn.Identity()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.wide = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.project = nn.Sequential(
            nn.BatchNorm2d(channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels),
        )

    def enable_repmsdw(self):
        """Retain the paired, randomly initialized 3x3/5x5 weights and the V6 projection."""
        if self.rep is not None:
            return
        self.rep = RepMSDW(self.local.in_channels, stride=1, use_activation=False)
        self.rep.branch_3x3[0] = self.local
        self.rep.branch_5x5[0] = self.wide
        del self.local, self.wide

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep BN + SiLU in project instead of introducing a second activation.
        response = self.rep(x) if self.rep is not None else self.local(x) + self.wide(x)
        return x + self.drop_path(self.project(response))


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
        if model_name not in (VARIANTS["v2"], VARIANTS["v3"], VARIANTS["v4"], VARIANTS["v8"], VARIANTS["v9"]):
            raise ValueError(f"Unknown MobileViT-S variant: {model_name}")
        super().__init__(num_classes=num_classes, dropout=dropout)
        self.use_v9 = model_name in (VARIANTS["v8"], VARIANTS["v9"])
        stages = self.backbone.stages
        if self.use_v9:
            # Apply the stronger filter only at the first downsampling.
            self.backbone.stem = anti_alias(self.backbone.stem, (1,4,6,4,1), 16)
            for idx, channels in enumerate((128,256,384,512), start=1):
                block = stages[idx][0]
                block.conv2_kxk = anti_alias(block.conv2_kxk, (1,2,1), channels)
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
            if self.use_v9 or model_name in (VARIANTS["v3"], VARIANTS["v4"]):
                stage.add_module("ms", ms[i])
            if self.use_v9 or model_name in (VARIANTS["v2"], VARIANTS["v4"]):
                stage.add_module("se", se[i])

            if self.use_v9:
                stage.add_module("coord", ResidualCoordinateAttention(c))
        if self.use_v9:
            self.fusion = nn.Sequential(
                nn.LayerNorm(2*sum(channels)),
                nn.Linear(2*sum(channels), 640, bias=False),
                nn.BatchNorm1d(640),
            )

            # Add the new branches after all shared tensors have been initialized.
            with torch.random.fork_rng(devices=[]):
                for idx in (2, 3, 4):
                    stages[idx].ms.enable_repmsdw()
                    if model_name == VARIANTS["v9"]:
                        stages[idx].ms.drop_path = DropPath(0.05, scale_by_keep=True)

    def switch_to_deploy(self):
        """Fuse a separate eval copy only. Keep both deployment and original results."""
        if not self.use_v9 or self.training:
            raise RuntimeError("Call eval() on a V9 copy before fusion")
        for idx in (2, 3, 4):
            self.backbone.stages[idx].ms.rep.switch_to_deploy()
        return self.eval()

    def extract_features(self, images):
        if not self.use_v9:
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
        return deep + 0.35 * self.fusion(torch.cat(pooled, dim=1))

    def forward(self, images):
        if not self.use_v9:
            return super().forward(images)
        head = self.backbone.head
        return head.fc(head.drop(self.extract_features(images)))
