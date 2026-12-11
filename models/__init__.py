import torch.nn as nn

from models.presidualunet3d import PResidualUNet3D


def build_backbone(name: str, base_channels: int = 24) -> nn.Module:
    name = name.lower()
    if name == "presidualunet3d":
        return PResidualUNet3D(in_channels=1, base_channels=base_channels)
    raise ValueError(f"Unknown backbone '{name}'. Currently available: presidualunet3d")
