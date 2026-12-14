"""
Pruned UNETR (Isotropic 3D Vision Transformer) Feature-Extractor Backbone.

Wraps MONAI's 3D UNETR ViT encoder and progressive transposed-conv skip blocks,
stopping at stride 4 (32^3) with `out_channels = feature_size * 4` (64 channels
when feature_size=16) to feed directly into the shared ABRMHead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import UNETR


class PUNETR3D(nn.Module):
    """
    Pruned 3D UNETR feature extractor (128^3 -> 32^3).
    Exposes `self.out_channels` for compatibility with `ABRMDetector`.
    """

    def __init__(
        self,
        in_channels: int = 1,
        img_size: tuple[int, int, int] = (128, 128, 128),
        feature_size: int = 16,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_heads: int = 12,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.feature_size = int(feature_size)
        self.hidden_size = int(hidden_size)
        self.out_channels = self.feature_size * 4  # 64 when feature_size=16

        net = UNETR(
            in_channels=in_channels,
            out_channels=self.out_channels,
            img_size=img_size,
            feature_size=self.feature_size,
            hidden_size=self.hidden_size,
            mlp_dim=mlp_dim,
            num_heads=num_heads,
            proj_type="conv",
            norm_name="instance",
            res_block=True,
            dropout_rate=dropout_rate,
            spatial_dims=3,
        )

        # MONAI 1.5.0 instantiates ViT blocks with unused cross-attention modules by default;
        # remove them so every registered parameter sits on the active self-attention path.
        for block in net.vit.blocks:
            block.with_cross_attention = False
            if hasattr(block, "cross_attn"):
                del block.cross_attn
            if hasattr(block, "norm_cross_attn"):
                del block.norm_cross_attn

        # Keep ViT encoder, projection helper, and stride-16..stride-4 skip/decoder blocks.
        # MONAI UNETR skip mapping (16^3 patches on 128^3 -> 8^3 token grid):
        #   hidden_states_out[5] (Layer 6)  -> encoder3 -> enc3 (32^3, 4 * feature_size)
        #   hidden_states_out[8] (Layer 9)  -> encoder4 -> enc4 (16^3, 8 * feature_size)
        #   vit_out              (Layer 12) -> dec4             ( 8^3, hidden_size)
        self.vit = net.vit
        self.proj_feat = net.proj_feat
        self.encoder3 = net.encoder3
        self.encoder4 = net.encoder4
        self.decoder5 = net.decoder5
        self.decoder4 = net.decoder4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, 128, 128, 128) float32 input volume
        Returns:
            dec2: (B, out_channels, 32, 32, 32) stride-4 feature map
        """
        vit_out, hidden_states_out = self.vit(x)

        enc3 = self.encoder3(self.proj_feat(hidden_states_out[5]))  # (B, 4C, 32, 32, 32)
        enc4 = self.encoder4(self.proj_feat(hidden_states_out[8]))  # (B, 8C, 16, 16, 16)
        dec4 = self.proj_feat(vit_out)                              # (B, hidden_size, 8, 8, 8)

        dec3 = self.decoder5(dec4, enc4)                            # (B, 8C, 16, 16, 16)
        dec2 = self.decoder4(dec3, enc3)                            # (B, 4C, 32, 32, 32)
        return dec2
