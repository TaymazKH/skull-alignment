"""
Sanity check for ABRMDetector and PSwinUNETR3D via performing a single
network pass with a small batch.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.mmld_dataset import MMLDDataset
from models.abrm import ABRMDetector, ABRMTargetAndLoss, decode_abrm_predictions
from models.swin_unetr import PSwinUNETR3D


def run_sanity_check(manifest_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"ABRM DETECTOR AND PRUNED SWIN-UNETR SANITY CHECK - Device: {device}")
    print("=" * 72)

    ds = MMLDDataset(manifest_path, split="train", aug_mode="so3_train", max_angle_deg=90.0)
    loader = DataLoader(ds, batch_size=2, shuffle=True, num_workers=0)
    batch = next(iter(loader))

    vols = batch["volume"].to(device)
    lms_128 = batch["landmarks_128_vox"].to(device)
    valid_mask = batch["valid_mask"].to(device)
    sp_128 = batch["spacing_128_mm"].to(device)

    radii = (0.75, 1.0, 1.25, 1.5)
    backbone = PSwinUNETR3D(in_channels=1, feature_size=48)
    model = ABRMDetector(backbone=backbone, num_landmarks=14, anchor_radii=radii).to(device)
    criterion = ABRMTargetAndLoss(anchor_radii=radii, hard_neg_k=256).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model trainable params : {n_params / 1e6:.2f} M")

    # AMP forward + backward pass
    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        pred_offsets, pred_logits = model(vols)
        loss_out = criterion(pred_offsets, pred_logits, lms_128, valid_mask)

    loss_out.total_loss.backward()

    # Check finite gradients across ALL trainable parameters (verifies no unused decoder layers)
    missing_grads = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert len(missing_grads) == 0, f"Parameters missing gradients: {missing_grads}"

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(torch.isfinite(torch.tensor(grad_norms))), "Non-finite gradients!"

    # Test decoder
    decoded = decode_abrm_predictions(
        pred_offsets, pred_logits, anchor_radii=radii, top_m=16, spacing_128_mm=sp_128
    )

    mem_str = (
        f"{torch.cuda.max_memory_allocated(device) / (1024 ** 3):.2f} GB"
        if device.type == "cuda"
        else "N/A (CPU)"
    )

    print(f"Input volume shape     : {tuple(vols.shape)}")
    print(f"Pred offsets shape     : {tuple(pred_offsets.shape)}")
    print(f"Pred logits shape      : {tuple(pred_logits.shape)}")
    print(f"Positive anchor cells  : {loss_out.num_pos_anchors}")
    print(
        f"Initial losses         : total={loss_out.total_loss.item():.4f} | "
        f"J_reg={loss_out.j_reg.item():.4f} | J_cl1={loss_out.j_cl1_pos.item():.4f} | "
        f"J_cl2(OHNM)={loss_out.j_cl2_ohnm.item():.4f} | J_cl3(bg)={loss_out.j_cl3_bg.item():.4f}"
    )
    print(f"Decoded mm shape       : {tuple(decoded['pred_mm'].shape)}")
    print(f"Peak GPU VRAM (B=2)    : {mem_str}")
    print("=" * 72)
    print("SANITY CHECK PASSED.")
    print("=" * 72)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sanity check ABRMDetector and PSwinUNETR3D.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("./data_manifests/manifest.json"),
        help="Path to the manifest json file.",
    )
    args = parser.parse_args()

    run_sanity_check(args.manifest)
