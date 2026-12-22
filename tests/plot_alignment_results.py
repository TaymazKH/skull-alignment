"""
Visual Diagnostic Plotter: Upright vs. Tilted vs. Aligned 3D Skulls.

Runs the full data -> backbone model -> ABRM -> RANSAC-Kabsch alignment pipeline
using a saved checkpoint and renders a 3-row diagnostic figure:
  Row 1: Upright Canonical Scan (GT landmarks)
  Row 2: SO(3)-Tilted Scan (GT + Predicted landmarks + error lines)
  Row 3: Aligned Scan in Canonical Space (Canonical GT + Aligned Pred landmarks + residuals)

Visual design (no scikit-image required):
  - Depth-shaded 3D bone surface scatter with translucent layering
  - Dental-slab 2D projections (±slab_half voxels around landmark centroid)
"""

from __future__ import annotations

import argparse
import pathlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from alignment.kabsch_ransac import (
    compute_tre_mm,
    kabsch_svd,
    ransac_kabsch,
    resample_native_volume_to_canonical,
    rotation_geodesic_deg,
)
from data.mmld_dataset import MMLDDataset
from models.abrm import ABRMDetector, decode_abrm_predictions
from models.backbone_factory import build_backbone


# ---------------------------------------------------------------------------
# 1. Coordinate Conversion & Model Loading
# ---------------------------------------------------------------------------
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


def _physical_mm_to_voxel128(
        coords_mm: np.ndarray,
        native_shape: np.ndarray,
        native_spacing_mm: np.ndarray,
        target_shape: tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """
    Maps physical mm back into 128^3 voxel coordinates.
    """
    src_shape = np.asarray(native_shape, dtype=np.float64)
    tgt_shape = np.asarray(target_shape, dtype=np.float64)
    scale_vox = (tgt_shape - 1.0) / np.maximum(src_shape - 1.0, 1.0)
    u_src = coords_mm / native_spacing_mm[None, :]
    return u_src * scale_vox[None, :]


def load_model_from_checkpoint(
        ckpt_path: Path,
        device: torch.device,
        backbone_override: str | None = None,
        base_channels_override: int | None = None,
        anchor_radii_override: list[float] | None = None,
) -> tuple[ABRMDetector, dict, tuple[float, ...]]:
    """
    Loads backbone + ABRMDetector matching evaluate_alignment.py.
    """
    with torch.serialization.safe_globals([pathlib.PosixPath]):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    cfg = ckpt.get("config", {})
    backbone_name = backbone_override or cfg.get("backbone", "presidualunet3d")
    base_channels = int(
        base_channels_override if base_channels_override is not None else cfg.get("base_channels", 24)
    )
    raw_radii = (
        anchor_radii_override
        if anchor_radii_override is not None
        else cfg.get("anchor_radii", (0.75, 1.0, 1.25, 1.5))
    )
    anchor_radii = tuple(float(r) for r in raw_radii)

    backbone = build_backbone(backbone_name, base_channels=base_channels)
    model = ABRMDetector(
        backbone=backbone,
        num_landmarks=14,
        anchor_radii=anchor_radii,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, anchor_radii


# ---------------------------------------------------------------------------
# 2. Pure-NumPy 3D Surface Scatter & Dental-Slab 2D Projection Helpers
# ---------------------------------------------------------------------------
def plot_skull_3d(
        ax,
        vol_128: np.ndarray,
        bone_thresh: float = 0.35,
        max_points: int = 12000,
        elev: float = 18.0,
        azim: float = -55.0,
):
    """
    Extracts outer/high-contrast bone voxels using a lightweight 6-neighbor
    surface filter (pure NumPy, no skimage) so the 3D skull looks crisp and hollow.
    """
    mask = vol_128 >= bone_thresh
    # Keep only surface voxels that border at least one empty voxel
    eroded = (
        mask[1:-1, 1:-1, 1:-1]
        & mask[:-2, 1:-1, 1:-1]
        & mask[2:, 1:-1, 1:-1]
        & mask[1:-1, :-2, 1:-1]
        & mask[1:-1, 2:, 1:-1]
        & mask[1:-1, 1:-1, :-2]
        & mask[1:-1, 1:-1, 2:]
    )
    surface = mask.copy()
    surface[1:-1, 1:-1, 1:-1] &= ~eroded

    coords = np.argwhere(surface)
    if coords.shape[0] > max_points:
        idx = np.random.default_rng(0).choice(coords.shape[0], size=max_points, replace=False)
        coords = coords[idx]

    if coords.shape[0] > 0:
        intensities = vol_128[coords[:, 0], coords[:, 1], coords[:, 2]]
        # Light depth-based shading from Y/Z coordinates for clearer 3D form
        depth = 0.65 * (coords[:, 1] / 127.0) + 0.35 * (coords[:, 2] / 127.0)
        shade = np.clip(0.55 * intensities + 0.45 * depth, 0.0, 1.0)
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            c=shade,
            cmap="bone",
            s=1.4,
            alpha=0.18,
            depthshade=False,
        )

    ax.set_xlim(0, 127)
    ax.set_ylim(0, 127)
    ax.set_zlim(0, 127)
    ax.view_init(elev=elev, azim=azim)


def make_landmark_slab(
        vol_128: np.ndarray,
        axis: int,
        min_idx: float,
        max_idx: float,
        pad: int = 6,
) -> np.ndarray:
    """
    Computes a contrast-enhanced slab projection spanning [min_idx - pad, max_idx + pad]
    along `axis` so every landmark (and its immediate surrounding anatomy) is included.
    Keeps the full 128x128 FOV.
    """
    lo = max(0, int(np.floor(min_idx)) - pad)
    hi = min(128, int(np.ceil(max_idx)) + pad + 1)

    if axis == 2:
        slab = vol_128[:, :, lo:hi]
    elif axis == 1:
        slab = vol_128[:, lo:hi, :]
    else:
        slab = vol_128[lo:hi, :, :]

    proj = 0.65 * np.max(slab, axis=axis) + 0.35 * np.mean(slab, axis=axis)
    return proj.T  # Transpose so horizontal=ax_h, vertical=ax_v


# ---------------------------------------------------------------------------
# 3. Main 3-Row Diagnostic Figure Renderer
# ---------------------------------------------------------------------------
def render_alignment_figure(
        sample_id: str,
        upright_vol: np.ndarray,
        upright_gt_vox: np.ndarray,
        tilted_vol: np.ndarray,
        tilted_gt_vox: np.ndarray,
        tilted_pred_vox: np.ndarray,
        aligned_vol: np.ndarray,
        aligned_pred_vox: np.ndarray,
        valid_mask: np.ndarray,
        pred_present: np.ndarray,
        angle_deg: float,
        d_theta: float,
        tre_mm: float,
        mre_tilted_mm: float,
        n_inliers: int,
        save_path: Path,
        bone_thresh: float = 0.35,
        slab_pad: int = 6,
        marker_size: float = 24.0,
):
    cmap_lm = plt.get_cmap("tab20")
    fig = plt.figure(figsize=(22, 16), dpi=180)
    n_valid = int(valid_mask.sum())

    fig.suptitle(
        f"Sample '{sample_id}' ({n_valid}/14 valid) | Tilt: {angle_deg:.1f}° | "
        f"Tilted MRE: {mre_tilted_mm:.2f} mm | Alignment Δθ: {d_theta:.2f}° | "
        f"TRE: {tre_mm:.2f} mm | Inliers: {n_inliers}/{n_valid}",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    row_specs = [
        (
            "1. UPRIGHT (Canonical 0°)\nGT Landmarks (○)",
            upright_vol,
            upright_gt_vox,
            None,
        ),
        (
            f"2. TILTED ({angle_deg:.1f}°)\nGT (○) vs Pred (✕)",
            tilted_vol,
            tilted_gt_vox,
            tilted_pred_vox,
        ),
        (
            f"3. ALIGNED (Δθ={d_theta:.2f}°, TRE={tre_mm:.2f} mm)\nCanonical GT (○) vs Aligned Pred (✕)",
            aligned_vol,
            upright_gt_vox,
            aligned_pred_vox,
        ),
    ]

    for row_idx, (row_title, vol, gt_vox, pred_vox) in enumerate(row_specs):
        valid_indices = np.where(valid_mask)[0]

        # Span from the furthest landmark coordinates (including predictions when shown)
        pts_for_bounds = [gt_vox[valid_indices]]
        if pred_vox is not None:
            pred_active = [k for k in valid_indices if pred_present[k]]
            if pred_active:
                pts_for_bounds.append(pred_vox[pred_active])

        if pts_for_bounds:
            all_pts = np.concatenate(pts_for_bounds, axis=0)
            min_coords = all_pts.min(axis=0)
            max_coords = all_pts.max(axis=0)
        else:
            min_coords = np.array([64.0, 64.0, 64.0])
            max_coords = np.array([64.0, 64.0, 64.0])

        # --- Column 1: Surface-Filtered 3D Bone Render ---
        ax3d = fig.add_subplot(3, 4, row_idx * 4 + 1, projection="3d")
        plot_skull_3d(ax3d, vol, bone_thresh=bone_thresh)

        for k in valid_indices:
            color = cmap_lm(k % 20)
            gx, gy, gz = gt_vox[k]
            ax3d.scatter(
                [gx], [gy], [gz],
                color=color, marker="o", s=marker_size,
                edgecolors="black", linewidths=0.4, zorder=10,
            )

            if pred_vox is not None and pred_present[k]:
                px, py, pz = pred_vox[k]
                ax3d.scatter(
                    [px], [py], [pz],
                    color=color, marker="x", s=marker_size * 1.25,
                    linewidths=0.95, zorder=11,
                )

        ax3d.set_xlabel("X (L-R)", fontsize=8)
        ax3d.set_ylabel("Y (P-A)", fontsize=8)
        ax3d.set_zlabel("Z (I-S)", fontsize=8)
        ax3d.set_title(row_title, fontsize=10, fontweight="bold")

        # --- Columns 2–4: Full-FOV Orthogonal Slab Projections ---
        slab_configs = [
            (
                f"Axial Slab (span +{slab_pad} vox)",
                make_landmark_slab(vol, axis=2, min_idx=min_coords[2], max_idx=max_coords[2], pad=slab_pad),
                (0, 1),
            ),
            (
                f"Coronal Slab (span +{slab_pad} vox)",
                make_landmark_slab(vol, axis=1, min_idx=min_coords[1], max_idx=max_coords[1], pad=slab_pad),
                (0, 2),
            ),
            (
                f"Sagittal Slab (span +{slab_pad} vox)",
                make_landmark_slab(vol, axis=0, min_idx=min_coords[0], max_idx=max_coords[0], pad=slab_pad),
                (1, 2),
            ),
        ]

        for col_offset, (title, img_2d, (ax_h, ax_v)) in enumerate(slab_configs):
            ax = fig.add_subplot(3, 4, row_idx * 4 + 2 + col_offset)
            vmax = float(np.percentile(img_2d, 99.5)) if np.max(img_2d) > 0 else 1.0
            ax.imshow(img_2d, cmap="bone", origin="lower", vmin=0.0, vmax=max(vmax, 0.25))

            for k in valid_indices:
                color = cmap_lm(k % 20)
                gh, gv = gt_vox[k, ax_h], gt_vox[k, ax_v]
                ax.scatter(
                    [gh], [gv],
                    color=color, marker="o", s=marker_size,
                    edgecolors="white", linewidths=0.45, zorder=6,
                )

                if pred_vox is not None and pred_present[k]:
                    ph, pv = pred_vox[k, ax_h], pred_vox[k, ax_v]
                    ax.scatter(
                        [ph], [pv],
                        color=color, marker="x", s=marker_size * 1.25,
                        linewidths=0.95, zorder=7,
                    )

            ax.set_xlim(0, 127)
            ax.set_ylim(0, 127)
            ax.set_title(title, fontsize=9)
            ax.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Visual diagnostic plotter for upright, tilted, and aligned 3D skulls."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to trained model checkpoint (.pt).")
    parser.add_argument("--manifest", type=Path, default=Path("./data_manifests/manifest.json"))
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--backbone", type=str, default=None, choices=["presidualunet3d", "swinunetr", "unetr"])
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--anchor-radii", type=float, nargs="+", default=None)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-angle-deg", type=float, default=90.0)
    parser.add_argument("--max-translate-mm", type=float, default=15.0)
    parser.add_argument("--conf-thresh", type=float, default=0.5)
    parser.add_argument("--top-m", type=int, default=16)
    parser.add_argument("--ransac-thresh-mm", type=float, default=5.0)
    parser.add_argument("--ransac-trials", type=int, default=500)
    parser.add_argument("--bone-thresh", type=float, default=0.35)
    parser.add_argument("--marker-size", type=float, default=24.0, help="Size of GT circle and Pred cross markers.")
    parser.add_argument("--slab-pad", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("./visuals/alignment_plots"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {args.ckpt} on {device}")
    model, cfg, anchor_radii = load_model_from_checkpoint(
        args.ckpt,
        device=device,
        backbone_override=args.backbone,
        base_channels_override=args.base_channels,
        anchor_radii_override=args.anchor_radii,
    )

    ds_upright = MMLDDataset(manifest_path=args.manifest, split=args.split, aug_mode="none")
    ds_tilted = MMLDDataset(
        manifest_path=args.manifest,
        split=args.split,
        aug_mode="so3_fixed",
        max_angle_deg=args.max_angle_deg,
        max_translate_mm=args.max_translate_mm,
        seed=args.seed,
    )

    n_to_plot = min(args.num_samples, len(ds_upright))
    indices = np.linspace(0, len(ds_upright) - 1, num=n_to_plot, dtype=int).tolist()

    with torch.no_grad():
        for idx in indices:
            up_item = ds_upright[idx]
            rot_item = ds_tilted[idx]
            sid = up_item["sample_id"]
            angle_deg = float(rot_item["angle_deg"].item())

            vol_t = rot_item["volume"].unsqueeze(0).to(device)
            sp_128_t = rot_item["spacing_128_mm"].unsqueeze(0).to(device)
            sp_128_mm = rot_item["spacing_128_mm"].numpy().astype(np.float64)
            native_shape = rot_item["native_shape"].numpy()
            native_sp = rot_item["native_spacing_mm"].numpy()
            valid_mask = rot_item["valid_mask"].numpy().astype(bool)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred_offsets, pred_logits = model(vol_t)

            decoded = decode_abrm_predictions(
                pred_offsets=pred_offsets,
                pred_logits=pred_logits,
                anchor_radii=anchor_radii,
                top_m=args.top_m,
                spacing_128_mm=sp_128_t,
            )
            pred_vox = decoded["pred_128_vox"][0].float().cpu().numpy()  # (14, 3)

            # Use confidence if returned by decode_abrm_predictions; otherwise default to all present
            if "pred_conf" in decoded:
                pred_conf = decoded["pred_conf"][0].float().cpu().numpy()
                pred_present = pred_conf >= args.conf_thresh
            elif "conf" in decoded:
                pred_conf = decoded["conf"][0].float().cpu().numpy()
                pred_present = pred_conf >= args.conf_thresh
            else:
                pred_present = np.ones(pred_vox.shape[0], dtype=bool)

            up_gt_vox = up_item["landmarks_128_vox"].numpy()
            rot_gt_vox = rot_item["landmarks_128_vox"].numpy()

            # Physical mm coordinates matching evaluate_alignment.py
            P_gt_mm = rot_item["landmarks_rot_mm"].numpy().astype(np.float64)
            Q_canon_mm = rot_item["landmarks_can_mm"].numpy().astype(np.float64)
            R_gt_inv = rot_item["R_inv_gt"].numpy().astype(np.float64)
            P_pred_mm = _voxel128_to_physical_mm(pred_vox, native_shape, native_sp)

            errs_mm = np.linalg.norm(P_pred_mm[valid_mask] - P_gt_mm[valid_mask], axis=1)
            mre_tilted = float(errs_mm.mean()) if errs_mm.size > 0 else float("nan")

            # Align predicted tilted landmarks -> canonical template using RANSAC-Kabsch
            active = valid_mask & pred_present
            if int(active.sum()) >= 3:
                res = ransac_kabsch(
                    P_pred_mm,
                    Q_canon_mm,
                    valid_mask=active,
                    inlier_threshold_mm=args.ransac_thresh_mm,
                    max_trials=args.ransac_trials,
                    min_inliers=4,
                )
                R_pred, t_pred, n_inliers = res.R, res.t, res.num_inliers
            else:
                R_pred, t_pred = kabsch_svd(P_pred_mm[valid_mask], Q_canon_mm[valid_mask])
                n_inliers = int(valid_mask.sum())

            d_theta = rotation_geodesic_deg(R_pred, R_gt_inv)
            tre_mm = compute_tre_mm(R_pred, t_pred, P_gt_mm, Q_canon_mm, valid_mask=valid_mask)

            # Aligned predicted landmarks back in 128^3 voxel space
            aligned_pred_mm = (P_pred_mm @ R_pred.T) + t_pred
            aligned_pred_vox = _physical_mm_to_voxel128(aligned_pred_mm, native_shape, native_sp)

            # Resample the tilted 128^3 volume into canonical space using your repo's helper
            aligned_vol = resample_native_volume_to_canonical(
                rot_item["volume"][0].numpy(),
                spacing_mm=sp_128_mm,
                R_to_canonical=R_pred,
                t_to_canonical_mm=t_pred,
                cval=0.0,
                order=1,
            )

            backbone_tag = args.backbone or cfg.get("backbone", "model")
            save_path = args.out_dir / f"{args.split}_{idx:03d}_{sid}_{backbone_tag}_rot{int(round(angle_deg))}deg.png"
            render_alignment_figure(
                sample_id=sid,
                upright_vol=up_item["volume"][0].numpy(),
                upright_gt_vox=up_gt_vox,
                tilted_vol=rot_item["volume"][0].numpy(),
                tilted_gt_vox=rot_gt_vox,
                tilted_pred_vox=pred_vox,
                aligned_vol=aligned_vol,
                aligned_pred_vox=aligned_pred_vox,
                valid_mask=valid_mask,
                pred_present=pred_present,
                angle_deg=angle_deg,
                d_theta=d_theta,
                tre_mm=tre_mm,
                mre_tilted_mm=mre_tilted,
                n_inliers=n_inliers,
                save_path=save_path,
                bone_thresh=args.bone_thresh,
                slab_pad=args.slab_pad,
                marker_size=args.marker_size,
            )
            print(
                f"  [Saved] {save_path} | angle={angle_deg:.1f}° | "
                f"MRE={mre_tilted:.2f} mm | Δθ={d_theta:.2f}° | TRE={tre_mm:.2f} mm"
            )

    print("Done.")


if __name__ == "__main__":
    main()
