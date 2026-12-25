"""
Controlled Training Script for ABRMDetector.

See :func:`parse_args` for training hyperparameters.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.mmld_dataset import MMLDDataset
from data.transforms_3d import resample_batch_on_gpu
from models.abrm import ABRMDetector, ABRMTargetAndLoss, decode_abrm_predictions
from models.backbone_factory import build_backbone


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loader(
        model: nn.Module,
        criterion: ABRMTargetAndLoss,
        loader: DataLoader,
        device: torch.device,
        anchor_radii: tuple[float, ...],
        top_m: int = 16,
        conf_thresh: float = 0.5,
) -> dict[str, float]:
    """
    Computes validation loss, MRE (mm), SDR (2.0/2.5/3.0/4.0 mm), and detection F1.
    """
    model.eval()
    total_loss_sum = 0.0
    n_batches = 0

    all_errors_mm: list[np.ndarray] = []
    tp = 0
    fp = 0
    fn = 0

    for batch in loader:
        vols = resample_batch_on_gpu(batch, device=device)
        lms_128 = batch["landmarks_128_vox"].to(device, non_blocking=True)
        lms_rot_mm = batch["landmarks_rot_mm"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        sp_128 = batch["spacing_128_mm"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            pred_offsets, pred_logits = model(vols)
            loss_out = criterion(pred_offsets, pred_logits, lms_128, valid_mask)

        total_loss_sum += float(loss_out.total_loss.item())
        n_batches += 1

        decoded = decode_abrm_predictions(
            pred_offsets=pred_offsets.float(),
            pred_logits=pred_logits.float(),
            anchor_radii=anchor_radii,
            top_m=top_m,
            spacing_128_mm=sp_128,
        )
        pred_mm = decoded["pred_mm"]  # (B, 14, 3)
        conf = decoded["confidence"]  # (B, 14)

        # Radial error in physical mm for valid landmarks
        radial_err = torch.linalg.norm(pred_mm - lms_rot_mm, dim=-1)  # (B, 14)
        valid_errs = radial_err[valid_mask].cpu().numpy()
        if valid_errs.size > 0:
            all_errors_mm.append(valid_errs)

        # Landmark existence F1 (comparing confidence >= conf_thresh vs valid_mask)
        pred_present = conf >= conf_thresh
        tp += int((pred_present & valid_mask).sum().item())
        fp += int((pred_present & (~valid_mask)).sum().item())
        fn += int(((~pred_present) & valid_mask).sum().item())

    errs = np.concatenate(all_errors_mm, axis=0) if all_errors_mm else np.array([0.0])
    mre = float(np.mean(errs))
    sd_err = float(np.std(errs))
    median_err = float(np.median(errs))
    sdr_20 = float(np.mean(errs <= 2.0) * 100.0)
    sdr_25 = float(np.mean(errs <= 2.5) * 100.0)
    sdr_30 = float(np.mean(errs <= 3.0) * 100.0)
    sdr_40 = float(np.mean(errs <= 4.0) * 100.0)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-8)

    return {
        "val_loss": total_loss_sum / max(n_batches, 1),
        "mre_mm": mre,
        "sd_mm": sd_err,
        "median_mm": median_err,
        "sdr_2.0mm": sdr_20,
        "sdr_2.5mm": sdr_25,
        "sdr_3.0mm": sdr_30,
        "sdr_4.0mm": sdr_40,
        "det_precision": precision * 100.0,
        "det_recall": recall * 100.0,
        "det_f1": f1 * 100.0,
    }


def train(args: argparse.Namespace):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    anchor_radii = tuple(float(r) for r in args.anchor_radii)

    # Save exact run configuration for reproducibility
    config_dict = vars(args).copy()
    config_dict["anchor_radii"] = list(anchor_radii)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, default=str)

    # Datasets & Loaders
    train_ds = MMLDDataset(
        manifest_path=args.manifest,
        split="train",
        aug_mode=args.aug_mode,
        max_angle_deg=args.max_angle_deg,
        max_translate_mm=args.max_translate_mm,
        seed=args.seed,
        defer_resampling=True
    )
    # Validation split matches training pose regime (upright for baseline model, SO(3) for tilted model)
    val_aug_mode = "none" if args.aug_mode == "none" else "so3_fixed"
    val_ds = MMLDDataset(
        manifest_path=args.manifest,
        split="val",
        aug_mode=val_aug_mode,
        max_angle_deg=args.max_angle_deg,
        max_translate_mm=args.max_translate_mm,
        seed=args.seed,
        defer_resampling=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0) and (not args.curriculum),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0) and (not args.curriculum),
    )

    backbone = build_backbone(
        args.backbone,
        base_channels=args.base_channels,
        use_checkpoint=args.use_checkpoint,
        drop_rate=args.drop_rate,
        attn_drop_rate=args.attn_drop_rate,
        dropout_path_rate=args.dropout_path_rate,
    )
    model = ABRMDetector(
        backbone=backbone,
        num_landmarks=14,
        anchor_radii=anchor_radii,
    ).to(device)

    if args.init_ckpt is not None:
        with torch.serialization.safe_globals([pathlib.PosixPath]):
            ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Warm-started model weights from {args.init_ckpt}")

    criterion = ABRMTargetAndLoss(
        anchor_radii=anchor_radii,
        hard_neg_k=args.hard_neg_k,
        lambda_reg=args.lambda_reg,
        lambda_hn=args.lambda_hn,
        lambda_res=args.lambda_res,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Linear warmup + cosine decay across epochs
    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(args.warmup_epochs, 1))
        progress = (epoch - args.warmup_epochs) / float(
            max(args.epochs - args.warmup_epochs, 1)
        )
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    history_path = run_dir / "history.csv"
    csv_fields = [
        "epoch",
        "lr",
        "max_angle_deg",
        "train_loss",
        "train_j_reg",
        "train_j_cl1",
        "train_j_cl2",
        "train_j_cl3",
        "val_loss",
        "mre_mm",
        "sd_mm",
        "median_mm",
        "sdr_2.0mm",
        "sdr_2.5mm",
        "sdr_3.0mm",
        "sdr_4.0mm",
        "det_f1",
        "epoch_sec",
    ]
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    best_mre = float("inf")
    best_epoch = -1

    print("=" * 84)
    print(
        f"STARTING RUN: {args.run_name} | backbone={args.backbone} | "
        f"aug={args.aug_mode} (max_angle={args.max_angle_deg} deg) | "
        f"epochs={args.epochs} | batch_size={args.batch_size} | device={device}"
    )
    print("=" * 84)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()

        loss_sum = 0.0
        reg_sum = 0.0
        cl1_sum = 0.0
        cl2_sum = 0.0
        cl3_sum = 0.0
        steps = 0

        if args.curriculum and args.aug_mode == "so3_train":
            start_angle = max(args.max_angle_deg / 6.0, 0.0)
            end_angle = max(args.max_angle_deg, 0.0)
            ramp_frac = min(epoch / max(1, int(0.6 * args.epochs)), 1.0)
            train_ds.max_angle_deg = start_angle + (end_angle - start_angle) * ramp_frac

        # if args.curriculum and args.aug_mode == "so3_train":
        #     frac = epoch / max(1, args.epochs)
        #     if frac <= 0.25:
        #         train_ds.max_angle_deg = max(args.max_angle_deg / 6.0, 0.0)
        #     elif frac <= 0.55:
        #         train_ds.max_angle_deg = max(args.max_angle_deg / 2.0, 0.0)
        #     else:
        #         train_ds.max_angle_deg = max(args.max_angle_deg, 0.0)

        accum_steps = max(int(args.grad_accum_steps), 1)
        num_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader):
            vols = resample_batch_on_gpu(batch, device=device)
            lms_128 = batch["landmarks_128_vox"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)

            # Scale loss by micro-batch group size so gradients match true batch mean
            group_start = (step_idx // accum_steps) * accum_steps
            group_size = min(accum_steps, num_batches - group_start)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred_offsets, pred_logits = model(vols)
                loss_out = criterion(pred_offsets, pred_logits, lms_128, valid_mask)
                scaled_loss = loss_out.total_loss / float(group_size)

            scaler.scale(scaled_loss).backward()

            is_step_boundary = ((step_idx + 1) % accum_steps == 0) or ((step_idx + 1) == num_batches)
            if is_step_boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss_out.total_loss.item())
            reg_sum += float(loss_out.j_reg.item())
            cl1_sum += float(loss_out.j_cl1_pos.item())
            cl2_sum += float(loss_out.j_cl2_ohnm.item())
            cl3_sum += float(loss_out.j_cl3_bg.item())
            steps += 1

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_metrics = evaluate_loader(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            anchor_radii=anchor_radii,
            top_m=args.top_m,
        )
        elapsed = time.time() - t0

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "max_angle_deg": round(train_ds.max_angle_deg, 3),
            "train_loss": round(loss_sum / steps, 5),
            "train_j_reg": round(reg_sum / steps, 5),
            "train_j_cl1": round(cl1_sum / steps, 5),
            "train_j_cl2": round(cl2_sum / steps, 5),
            "train_j_cl3": round(cl3_sum / steps, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "mre_mm": round(val_metrics["mre_mm"], 3),
            "sd_mm": round(val_metrics["sd_mm"], 3),
            "median_mm": round(val_metrics["median_mm"], 3),
            "sdr_2.0mm": round(val_metrics["sdr_2.0mm"], 2),
            "sdr_2.5mm": round(val_metrics["sdr_2.5mm"], 2),
            "sdr_3.0mm": round(val_metrics["sdr_3.0mm"], 2),
            "sdr_4.0mm": round(val_metrics["sdr_4.0mm"], 2),
            "det_f1": round(val_metrics["det_f1"], 2),
            "epoch_sec": round(elapsed, 1),
        }
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow(row)

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
            "config": config_dict,
        }
        torch.save(ckpt_payload, run_dir / "last_checkpoint.pt")

        is_best = val_metrics["mre_mm"] < best_mre
        if is_best:
            best_mre = val_metrics["mre_mm"]
            best_epoch = epoch
            torch.save(ckpt_payload, run_dir / "best_checkpoint.pt")

        star = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:03d}/{args.epochs:03d} ({elapsed:4.1f}s) | "
            f"TrLoss={row['train_loss']:.4f} (reg={row['train_j_reg']:.3f}, cl1={row['train_j_cl1']:.3f}) | "
            f"ValMRE={row['mre_mm']:.2f}±{row['sd_mm']:.2f}mm (Med={row['median_mm']:.2f}) | "
            f"SDR@2/3/4mm={row['sdr_2.0mm']:.1f}/{row['sdr_3.0mm']:.1f}/{row['sdr_4.0mm']:.1f}% | "
            f"F1={row['det_f1']:.1f}%{star}"
        )

    print("=" * 84)
    print(f"FINISHED {args.run_name} | Best Val MRE: {best_mre:.3f} mm at Epoch {best_epoch}")
    print(f"Saved best checkpoint -> {run_dir / 'best_checkpoint.pt'}")
    print("=" * 84)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ABRMDetector on MMLD whole-skull dataset.")

    # general
    p.add_argument("--run-name", type=str, required=True, help="e.g. run01_upright_baseline")
    p.add_argument("--manifest", type=Path, default=Path("./data_manifests/manifest.json"))
    p.add_argument("--output-dir", type=Path, default=Path("./experiments"))
    p.add_argument("--init-ckpt", type=Path, default=None, help="Warm-start model weights from checkpoint")

    # backbone-related
    p.add_argument("--backbone", type=str, default="presidualunet3d", choices=["presidualunet3d", "swinunetr", "unetr"])
    p.add_argument("--base-channels", type=int, default=24)
    p.add_argument("--grad-accum-steps", type=int, default=1,
                   help="Accumulate gradients over N micro-batches before optimizer.step() to be used with low batch size in SwinUNETR")
    p.add_argument("--use-checkpoint", action="store_true",
                   help="Enable gradient checkpointing in SwinUNETR to cut peak VRAM ~45%%")
    p.add_argument("--drop-rate", type=float, default=0.0)
    p.add_argument("--attn-drop-rate", type=float, default=0.0)
    p.add_argument("--dropout-path-rate", type=float, default=0.0)

    # data augmentation
    p.add_argument("--aug-mode", type=str, default="so3_train", choices=["none", "so3_train"])
    p.add_argument("--max-angle-deg", type=float, default=90.0)
    p.add_argument("--max-translate-mm", type=float, default=15.0)

    # training strategies
    p.add_argument("--curriculum", action="store_true", help="Ramp max_angle_deg from 16% -> 100% over training")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)

    # ABRM head
    p.add_argument("--anchor-radii", type=float, nargs="+", default=[0.75, 1.0, 1.25, 1.5])
    p.add_argument("--hard-neg-k", type=int, default=256)
    p.add_argument("--lambda-reg", type=float, default=1.0)
    p.add_argument("--lambda-hn", type=float, default=0.2)
    p.add_argument("--lambda-res", type=float, default=0.001)
    p.add_argument("--top-m", type=int, default=16)

    # misc
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
