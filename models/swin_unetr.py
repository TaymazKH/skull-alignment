"""
Pruned SwinUNETR (Hierarchical 3D Shifted-Window Transformer) Feature-Extractor Backbone.

Wraps MONAI's 3D SwinUNETR encoder-decoder pyramid, stopping at stride 4 (32^3)
with `out_channels = feature_size * 2` (96 channels when feature_size=48) to feed
directly into the shared ABRMHead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR


class PSwinUNETR3D(nn.Module):
    """
    Pruned 3D SwinUNETR feature extractor (128^3 -> 32^3).
    Exposes `self.out_channels` for compatibility with `ABRMDetector`.
    """

    def __init__(
            self,
            in_channels: int = 1,
            feature_size: int = 48,
            depths: tuple[int, int, int, int] = (2, 2, 2, 2),
            num_heads: tuple[int, int, int, int] = (3, 6, 12, 24),
            drop_rate: float = 0.0,
            attn_drop_rate: float = 0.0,
            dropout_path_rate: float = 0.0,
            use_checkpoint: bool = False,
    ):
        super().__init__()
        if feature_size % 12 != 0:
            raise ValueError(f"feature_size must be divisible by 12, got {feature_size}.")

        self.feature_size = int(feature_size)
        self.out_channels = self.feature_size * 2  # 96 when feature_size=48

        net = SwinUNETR(
            in_channels=in_channels,
            out_channels=self.out_channels,
            depths=depths,
            num_heads=num_heads,
            feature_size=self.feature_size,
            norm_name="instance",
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
            normalize=True,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
        )

        # Keep hierarchical SwinViT encoder + stride-32..stride-4 decoder path
        # MONAI SwinUNETR skip mapping:
        #   hidden_states[1] (32^3, 2C) -> encoder3 -> enc2
        #   hidden_states[2] (16^3, 4C) -> encoder4 -> enc3
        #   hidden_states[3] ( 8^3, 8C) -> passed directly into decoder5
        #   hidden_states[4] ( 4^3,16C) -> encoder10 -> dec4
        self.swinViT = net.swinViT
        self.normalize = net.normalize
        self.encoder3 = net.encoder3    # 32^3 -> feature_size * 2 (96)
        self.encoder4 = net.encoder4    # 16^3 -> feature_size * 4 (192)
        self.encoder10 = net.encoder10  #  4^3 -> feature_size * 16 (768)

        self.decoder5 = net.decoder5    #  4^3 ->  8^3
        self.decoder4 = net.decoder4    #  8^3 -> 16^3
        self.decoder3 = net.decoder3    # 16^3 -> 32^3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, 128, 128, 128) float32 input volume
        Returns:
            dec1: (B, out_channels, 32, 32, 32) stride-4 feature map
        """
        hidden_states = self.swinViT(x, self.normalize)
        enc2 = self.encoder3(hidden_states[1])        # (B, 2C, 32, 32, 32)
        enc3 = self.encoder4(hidden_states[2])        # (B, 4C, 16, 16, 16)
        dec4 = self.encoder10(hidden_states[4])       # (B, 16C, 4, 4, 4)

        dec3 = self.decoder5(dec4, hidden_states[3])  # (B, 8C,  8,  8,  8)
        dec2 = self.decoder4(dec3, enc3)              # (B, 4C, 16, 16, 16)
        dec1 = self.decoder3(dec2, enc2)              # (B, 2C, 32, 32, 32)
        return dec1
