"""
Side-by-Side Validation Evaluator for Checkpoints.

Evaluates a saved checkpoint on:
  1. Upright validation scans (aug_mode="none")
  2. SE(3) transformed validation scans (aug_mode="so3_fixed", max_angle_deg=90.0)
and prints MRE (mm), Median Error, SDR @ 2.0/2.5/3.0/4.0 mm, Detection F1,
and per-landmark MRE across all 14 anatomical landmarks.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.mmld_dataset import MMLDDataset
from data.transforms_3d import resample_batch_on_gpu
from models.abrm import ABRMDetector, decode_abrm_predictions
from models.backbone_factory import build_backbone


@torch.no_grad()
def evaluate_checkpoint(
        ckpt_path: Path,
        manifest_path: Path,
        split: str,
        aug_mode: str,
        max_angle_deg: float = 90.0,
        max_translate_mm: float = 15.0,
        top_m: int = 16,
        conf_thresh: float = 0.5,
        seed: int = 42,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    backbone_name = cfg.get("backbone", "presidualunet3d")
    base_channels = int(cfg.get("base_channels", 24))
    anchor_radii = tuple(float(r) for r in cfg.get("anchor_radii", (0.75, 1.0, 1.25, 1.5)))

    backbone = build_backbone(backbone_name, base_channels=base_channels)
    model = ABRMDetector(
        backbone=backbone, num_landmarks=14, anchor_radii=anchor_radii
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = MMLDDataset(
        manifest_path=manifest_path,
        split=split,
        aug_mode=aug_mode,
        max_angle_deg=max_angle_deg,
        max_translate_mm=max_translate_mm,
        seed=seed,
        defer_resampling=True
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)

    per_landmark_errs: list[list[float]] = [[] for _ in range(14)]
    all_errs: list[float] = []
    tp = fp = fn = 0

    for batch in loader:
        vols = resample_batch_on_gpu(batch, device=device)
        lms_rot_mm = batch["landmarks_rot_mm"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        sp_128 = batch["spacing_128_mm"].to(device)

        pred_offsets, pred_logits = model(vols)
        decoded = decode_abrm_predictions(
            pred_offsets=pred_offsets,
            pred_logits=pred_logits,
            anchor_radii=anchor_radii,
            top_m=top_m,
            spacing_128_mm=sp_128,
        )
        pred_mm = decoded["pred_mm"]
        conf = decoded["confidence"]

        radial_err = torch.linalg.norm(pred_mm - lms_rot_mm, dim=-1).cpu().numpy()
        valid_np = valid_mask.cpu().numpy()
        pred_present = (conf >= conf_thresh).cpu().numpy()

        for b in range(vols.shape[0]):
            for k in range(14):
                if valid_np[b, k]:
                    err_val = float(radial_err[b, k])
                    all_errs.append(err_val)
                    per_landmark_errs[k].append(err_val)
                    if pred_present[b, k]:
                        tp += 1
                    else:
                        fn += 1
                else:
                    if pred_present[b, k]:
                        fp += 1

    errs = np.array(all_errs, dtype=np.float64)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-8)

    per_lm_summary = {
        f"L{k:02d}": round(float(np.mean(per_landmark_errs[k])), 2)
        if per_landmark_errs[k]
        else None
        for k in range(14)
    }

    return {
        "checkpoint": str(ckpt_path),
        "epoch": ckpt["epoch"],
        "backbone": backbone_name,
        "split": split,
        "aug_mode": aug_mode,
        "max_angle_deg": max_angle_deg if aug_mode != "none" else 0.0,
        "mre_mm": round(float(np.mean(errs)), 3),
        "sd_mm": round(float(np.std(errs)), 3),
        "median_mm": round(float(np.median(errs)), 3),
        "sdr_2.0mm": round(float(np.mean(errs <= 2.0) * 100.0), 2),
        "sdr_2.5mm": round(float(np.mean(errs <= 2.5) * 100.0), 2),
        "sdr_3.0mm": round(float(np.mean(errs <= 3.0) * 100.0), 2),
        "sdr_4.0mm": round(float(np.mean(errs <= 4.0) * 100.0), 2),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "f1_pct": round(f1 * 100.0, 2),
        "per_landmark_mre_mm": per_lm_summary,
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate checkpoints on upright & tilted val.")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint")
    p.add_argument("--manifest", type=Path, default=Path("./data_manifests/manifest.json"))
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--max-angle-deg", type=float, default=90.0)
    p.add_argument("--top-m", type=int, default=16)
    p.add_argument("--save-json", action="store_true")
    args = p.parse_args()

    res_upright = evaluate_checkpoint(
        ckpt_path=args.ckpt,
        manifest_path=args.manifest,
        split=args.split,
        aug_mode="none",
        top_m=args.top_m,
    )
    res_tilted = evaluate_checkpoint(
        ckpt_path=args.ckpt,
        manifest_path=args.manifest,
        split=args.split,
        aug_mode="so3_fixed",
        max_angle_deg=args.max_angle_deg,
        top_m=args.top_m,
    )

    print("=" * 84)
    print(f"LANDMARK DETECTION EVALUATION: {args.ckpt} (Epoch {res_upright['epoch']})")
    print("=" * 84)
    for label, r in [("UPRIGHT (0 deg)", res_upright), (f"TILTED (0-{args.max_angle_deg:.0f} deg)", res_tilted)]:
        print(f"\n[{label}]")
        print(f"  MRE ± SD        : {r['mre_mm']:.3f} ± {r['sd_mm']:.3f} mm (Median: {r['median_mm']:.3f} mm)")
        print(
            f"  SDR @ 2/2.5/3/4 : {r['sdr_2.0mm']:.2f}% / {r['sdr_2.5mm']:.2f}% / "
            f"{r['sdr_3.0mm']:.2f}% / {r['sdr_4.0mm']:.2f}%"
        )
        print(f"  Detection P/R/F1: {r['precision_pct']:.2f}% / {r['recall_pct']:.2f}% / {r['f1_pct']:.2f}%")
        print(f"  Per-landmark MRE: {r['per_landmark_mre_mm']}")

    if args.save_json:
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        report_path = args.ckpt.parent / f"eval_detect_{args.split}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({"upright": res_upright, "tilted": res_tilted}, f, indent=2)
        print(f"\nSaved JSON report -> {report_path}")


if __name__ == "__main__":
    main()
