"""
End-to-End 6-DoF Rigid Skull Alignment Evaluation.

Evaluates predicted landmarks from a trained ABRM checkpoint across the
validation scans (Upright 0 deg and Tilted 0-90 deg so3_fixed), reporting:
  - Geodesic Rotation Error (Delta-theta, deg)
  - Translation Error (Delta-t, mm)
  - Target Registration Error (TRE, mm)
  - RANSAC inlier statistics & fallback rate
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from alignment.kabsch_ransac import (
    compute_tre_mm,
    kabsch_svd,
    ransac_kabsch,
    resample_native_volume_to_canonical,
    rotation_geodesic_deg,
)
from data.mmld_dataset import MMLDDataset
from data.transforms_3d import resample_batch_on_gpu
from models.abrm import ABRMDetector, decode_abrm_predictions
from models.backbone_factory import build_backbone


def _voxel128_to_physical_mm(
        coords_128_vox: np.ndarray,
        native_shape: np.ndarray,
        native_spacing_mm: np.ndarray,
        target_shape: tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """
    Exact inverse of MMLDDataset's align_corners=True 128^3 voxel projection.
    """
    src_shape = np.asarray(native_shape, dtype=np.float64)
    tgt_shape = np.asarray(target_shape, dtype=np.float64)
    inv_scale_vox = np.maximum(src_shape - 1.0, 1.0) / (tgt_shape - 1.0)
    u_rot_src = coords_128_vox * inv_scale_vox[None, :]
    return u_rot_src * native_spacing_mm[None, :]


@torch.no_grad()
def evaluate_alignment_regime(
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device,
        anchor_radii: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
        top_m: int = 8,
        ransac_thresh_mm: float = 5.0,
        ransac_trials: int = 500,
) -> dict[str, float]:
    model.eval()

    raw_ang_errs, raw_trans_errs, raw_cent_errs, raw_tres = [], [], [], []
    ran_ang_errs, ran_trans_errs, ran_cent_errs, ran_tres = [], [], [], []
    inlier_counts, fallback_flags = [], []

    for batch in loader:
        # 1. Resample the entire batch on GPU -> (B, 1, 128, 128, 128)
        volumes = resample_batch_on_gpu(batch, device=device)
        B = volumes.shape[0]

        # 2. Forward pass -> (pred_offsets, pred_logits)
        pred_offsets, pred_logits = model(volumes)

        # 3. Decode using your existing probability-weighted ABRM decoder
        decoded = decode_abrm_predictions(
            pred_offsets=pred_offsets,
            pred_logits=pred_logits,
            anchor_radii=anchor_radii,
            top_m=top_m,
            spacing_128_mm=batch["spacing_128_mm"].to(device),
        )
        pred_vox_batch = decoded["pred_128_vox"].cpu().numpy()

        # 4. Unpack ground-truth metadata and solve Kabsch / RANSAC per scan
        for b in range(B):
            gt_vox = batch["landmarks_128_vox"][b].cpu().numpy()
            valid = batch["valid_mask"][b].cpu().numpy().astype(bool)
            native_shape = batch["native_shape"][b].cpu().numpy()
            native_sp = batch["native_spacing_mm"][b].cpu().numpy()

            P_gt_mm = batch["landmarks_rot_mm"][b].cpu().numpy().astype(np.float64)
            Q_canon_mm = batch["landmarks_can_mm"][b].cpu().numpy().astype(np.float64)
            c_mm = batch["center_mm"][b].cpu().numpy().astype(np.float64)
            R_gt_inv = batch["R_inv_gt"][b].cpu().numpy().astype(np.float64)
            t_gt_inv_centered = batch["t_inv_gt_mm"][b].cpu().numpy().astype(np.float64)

            # Convert center-pivoted t_inv_gt_mm to (0,0,0)-origin translation matching kabsch_svd:
            # p_can = R_inv @ (p_rot - c) + c + t_inv_centered
            #       = R_inv @ p_rot + [(I - R_inv) @ c + t_inv_centered]
            t_gt_origin = (np.eye(3) - R_gt_inv) @ c_mm + t_gt_inv_centered
            P_pred_mm = _voxel128_to_physical_mm(pred_vox_batch[b], native_shape, native_sp)

            p_gt_centroid = np.mean(P_gt_mm[valid], axis=0)
            q_gt_centroid = np.mean(Q_canon_mm[valid], axis=0)

            # A. Raw Kabsch (all valid landmarks)
            R_raw, t_raw = kabsch_svd(P_pred_mm[valid], Q_canon_mm[valid])
            raw_ang_errs.append(rotation_geodesic_deg(R_raw, R_gt_inv))
            raw_trans_errs.append(float(np.linalg.norm(t_raw - t_gt_origin)))
            raw_cent_errs.append(float(np.linalg.norm((R_raw @ p_gt_centroid + t_raw) - q_gt_centroid)))
            raw_tres.append(compute_tre_mm(R_raw, t_raw, P_gt_mm, Q_canon_mm, valid_mask=valid))

            # B. RANSAC-Filtered Kabsch
            res = ransac_kabsch(
                P_pred_mm,
                Q_canon_mm,
                valid_mask=valid,
                inlier_threshold_mm=ransac_thresh_mm,
                max_trials=ransac_trials,
                min_inliers=4,
            )
            ran_ang_errs.append(rotation_geodesic_deg(res.R, R_gt_inv))
            ran_trans_errs.append(float(np.linalg.norm(res.t - t_gt_origin)))
            ran_cent_errs.append(float(np.linalg.norm((res.R @ p_gt_centroid + res.t) - q_gt_centroid)))
            ran_tres.append(compute_tre_mm(res.R, res.t, P_gt_mm, Q_canon_mm, valid_mask=valid))
            inlier_counts.append(res.num_inliers)
            fallback_flags.append(float(res.used_fallback))

    def _stats(arr: list[float]) -> tuple[float, float, float]:
        a = np.asarray(arr, dtype=np.float64)
        return float(np.mean(a)), float(np.std(a)), float(np.median(a))

    raw_ang_m, raw_ang_s, raw_ang_med = _stats(raw_ang_errs)
    raw_tr_m, raw_tr_s, raw_tr_med = _stats(raw_trans_errs)
    raw_cent_m, raw_cent_s, raw_cent_med = _stats(raw_cent_errs)
    raw_tre_m, raw_tre_s, raw_tre_med = _stats(raw_tres)

    ran_ang_m, ran_ang_s, ran_ang_med = _stats(ran_ang_errs)
    ran_tr_m, ran_tr_s, ran_tr_med = _stats(ran_trans_errs)
    ran_cent_m, ran_cent_s, ran_cent_med = _stats(ran_cent_errs)
    ran_tre_m, ran_tre_s, ran_tre_med = _stats(ran_tres)

    return {
        "raw_rot_deg_mean": raw_ang_m,
        "raw_rot_deg_std": raw_ang_s,
        "raw_rot_deg_med": raw_ang_med,
        "raw_trans_mm_mean": raw_tr_m,
        "raw_trans_mm_std": raw_tr_s,
        "raw_trans_mm_med": raw_tr_med,
        "raw_cent_trans_mm_mean": raw_cent_m,
        "raw_cent_trans_mm_std": raw_cent_s,
        "raw_cent_trans_mm_med": raw_cent_med,
        "raw_tre_mm_mean": raw_tre_m,
        "raw_tre_mm_std": raw_tre_s,
        "raw_tre_mm_med": raw_tre_med,
        "ransac_rot_deg_mean": ran_ang_m,
        "ransac_rot_deg_std": ran_ang_s,
        "ransac_rot_deg_med": ran_ang_med,
        "ransac_trans_mm_mean": ran_tr_m,
        "ransac_trans_mm_std": ran_tr_s,
        "ransac_trans_mm_med": ran_tr_med,
        "ransac_cent_trans_mm_mean": ran_cent_m,
        "ransac_cent_trans_mm_std": ran_cent_s,
        "ransac_cent_trans_mm_med": ran_cent_med,
        "ransac_tre_mm_mean": ran_tre_m,
        "ransac_tre_mm_std": ran_tre_s,
        "ransac_tre_mm_med": ran_tre_med,
        "mean_inliers": float(np.mean(inlier_counts)),
        "fallback_rate_pct": float(100.0 * np.mean(fallback_flags)),
    }


def main():
    p = argparse.ArgumentParser(description="End-to-End 6-DoF Alignment Evaluation")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to trained checkpoint")
    p.add_argument("--manifest", type=Path, default=Path("./data_manifests/manifest.json"))
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--backbone", type=str, default=None, choices=["presidualunet3d", "swinunetr", "unetr"])
    p.add_argument("--base-channels", type=int, default=None)
    p.add_argument("--anchor-radii", type=float, nargs="+", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--top-m", type=int, default=16)
    p.add_argument("--ransac-thresh-mm", type=float, default=5.0)
    p.add_argument("--ransac-trials", type=int, default=500)
    p.add_argument("--verify-native-resampling", action="store_true", help="Benchmark 512x512x256 inverse resampling")
    p.add_argument("--save-json", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.serialization.safe_globals([pathlib.PosixPath]):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)

    ckpt_cfg = ckpt.get("config", {})
    backbone_name = args.backbone or ckpt_cfg.get("backbone", "presidualunet3d")
    base_channels = int(args.base_channels if args.base_channels is not None else ckpt_cfg.get("base_channels", 24))
    raw_radii = args.anchor_radii if args.anchor_radii is not None else ckpt_cfg.get("anchor_radii",
                                                                                     (0.75, 1.0, 1.25, 1.5))
    anchor_radii = tuple(float(r) for r in raw_radii)

    backbone = build_backbone(backbone_name, base_channels=base_channels)
    model = ABRMDetector(
        backbone=backbone,
        num_landmarks=14,
        anchor_radii=anchor_radii,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    print("=" * 88)
    print(f"6-DoF ALIGNMENT EVALUATION: {args.ckpt} (Epoch {ckpt.get('epoch', '?')})")
    print(f"RANSAC threshold: {args.ransac_thresh_mm:.1f} mm | Trials: {args.ransac_trials} | top_m: {args.top_m}")
    print("=" * 88)

    results = {}
    for label, mode in [("UPRIGHT (0 deg)", "none"), ("TILTED (0-90 deg)", "so3_fixed")]:
        ds = MMLDDataset(
            manifest_path=args.manifest,
            split=args.split,
            aug_mode=mode,
            max_angle_deg=90.0,
            max_translate_mm=15.0,
            defer_resampling=True,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2
        )
        metrics = evaluate_alignment_regime(
            model,
            loader,
            device=device,
            anchor_radii=anchor_radii,
            top_m=args.top_m,
            ransac_thresh_mm=args.ransac_thresh_mm,
            ransac_trials=args.ransac_trials,
        )
        results[mode] = metrics

        print(f"\n[{label}]")
        print(
            f"  Raw Kabsch    -> Δθ: {metrics['raw_rot_deg_mean']:.2f}±{metrics['raw_rot_deg_std']:.2f}° "
            f"(Med {metrics['raw_rot_deg_med']:.2f}°) | "
            f"Δt_orig: {metrics['raw_trans_mm_mean']:.2f}±{metrics['raw_trans_mm_std']:.2f} mm | "
            f"Δt_cent: {metrics['raw_cent_trans_mm_mean']:.2f}±{metrics['raw_cent_trans_mm_std']:.2f} mm | "
            f"TRE: {metrics['raw_tre_mm_mean']:.2f}±{metrics['raw_tre_mm_std']:.2f} mm (Med {metrics['raw_tre_mm_med']:.2f})"
        )
        print(
            f"  RANSAC-Kabsch -> Δθ: {metrics['ransac_rot_deg_mean']:.2f}±{metrics['ransac_rot_deg_std']:.2f}° "
            f"(Med {metrics['ransac_rot_deg_med']:.2f}°) | "
            f"Δt_orig: {metrics['ransac_trans_mm_mean']:.2f}±{metrics['ransac_trans_mm_std']:.2f} mm | "
            f"Δt_cent: {metrics['ransac_cent_trans_mm_mean']:.2f}±{metrics['ransac_cent_trans_mm_std']:.2f} mm | "
            f"TRE: {metrics['ransac_tre_mm_mean']:.2f}±{metrics['ransac_tre_mm_std']:.2f} mm (Med {metrics['ransac_tre_mm_med']:.2f})"
        )
        print(
            f"  Consensus     -> Mean Inliers: {metrics['mean_inliers']:.2f} / ~12.6 | "
            f"Fallback Rate: {metrics['fallback_rate_pct']:.1f}%"
        )

    if args.verify_native_resampling:
        t0 = time.perf_counter()
        dummy_native = np.full((512, 512, 256), -1000.0, dtype=np.float32)
        dummy_native[256, 256, 128] = 1200.0
        sp_native = np.array([0.488, 0.488, 0.625], dtype=np.float64)
        R_test = np.eye(3)
        t_test = np.array([5.0, -3.5, 8.0], dtype=np.float64)
        restored = resample_native_volume_to_canonical(dummy_native, sp_native, R_test, t_test, order=1)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[NATIVE 512x512x256 RESAMPLING CHECK]")
        print(f"  Output shape: {restored.shape} | Dtype: {restored.dtype} | Latency: {dt_ms:.1f} ms")

    if args.save_json:
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        report_path = args.ckpt.parent / f"eval_align_{args.split}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved alignment evaluation -> {report_path}")


if __name__ == "__main__":
    main()
