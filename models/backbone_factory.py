from __future__ import annotations

import torch.nn as nn

from models.presidualunet3d import PResidualUNet3D
from models.swin_unetr import PSwinUNETR3D
from models.unetr import PUNETR3D


def build_backbone(name: str, **kwargs) -> nn.Module:
    name = name.strip().lower()
    if name == "presidualunet3d":
        return PResidualUNet3D(
            in_channels=1,
            base_channels=kwargs.get("base_channels", 24)
        )
    if name == "swinunetr":
        feature_size = int(kwargs.get("feature_size", 48))
        use_checkpoint = bool(kwargs.get("use_checkpoint", False))
        return PSwinUNETR3D(
            in_channels=1,
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
            drop_rate=float(kwargs.get("drop_rate", 0.0)),
            attn_drop_rate=float(kwargs.get("attn_drop_rate", 0.0)),
            dropout_path_rate=float(kwargs.get("dropout_path_rate", 0.0)),
        )
    if name == "unetr":
        feature_size = int(kwargs.get("feature_size", 16))
        return PUNETR3D(
            in_channels=1,
            img_size=(128, 128, 128),
            feature_size=feature_size,
        )
    raise ValueError(f"Unknown backbone '{name}'. Currently available: 'presidualunet3d', 'swinunetr', 'unetr'.")
