"""
PResidualUNet3D (Pruned 3D Residual U-Net) Feature-Extractor Backbone.

Every backbone takes a (B, 1, 128, 128, 128) volume, returns a stride-4
feature map (B, out_channels, 32, 32, 32), and exposes `out_channels`.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock3D(nn.Module):
    """
    3D Residual block with InstanceNorm3d + LeakyReLU (robust to batch sizes 2-4).
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class PResidualUNet3D(nn.Module):
    """
    Pruned 3D Residual U-Net feature extractor (128^3 -> 32^3).
    Stops decoding at stride 4 (32^3) and exposes `self.out_channels`.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 24):
        super().__init__()
        c1 = base_channels        # 24
        c2 = base_channels * 2    # 48
        c3 = base_channels * 4    # 96
        c4 = base_channels * 8    # 192
        c5 = base_channels * 12   # 288
        self.out_channels = c3

        # Encoder
        self.stem = ResidualBlock3D(in_channels, c1, stride=1)     # 128^3
        self.enc1 = ResidualBlock3D(c1, c2, stride=2)              # 64^3
        self.enc2 = ResidualBlock3D(c2, c3, stride=2)              # 32^3
        self.enc3 = ResidualBlock3D(c3, c4, stride=2)              # 16^3
        self.bottleneck = nn.Sequential(
            ResidualBlock3D(c4, c5, stride=2),                     # 8^3
            ResidualBlock3D(c5, c5, stride=1),
        )

        # Pruned Decoder (stops at 32^3)
        self.up3 = nn.ConvTranspose3d(c5, c4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock3D(c4 + c4, c4, stride=1)         # 16^3

        self.up2 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock3D(c3 + c3, c3, stride=1)         # 32^3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, 128, 128, 128) float32 input volume
        Returns:
            d2: (B, out_channels, 32, 32, 32) stride-4 feature map
        """
        e0 = self.stem(x)          # 128^3
        e1 = self.enc1(e0)         # 64^3
        e2 = self.enc2(e1)         # 32^3
        e3 = self.enc3(e2)         # 16^3
        b = self.bottleneck(e3)    # 8^3

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        return d2
