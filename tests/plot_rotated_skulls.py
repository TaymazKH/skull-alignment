"""
Visual Verification of SO(3)-Rotated 3D Skulls and Transformed Landmarks.

Generates side-by-side 3D bone point-cloud renders + orthogonal Maximum Intensity
Projection (MIP) overlays comparing upright vs. synthetically rotated 128^3
scans from MMLDDataset, confirming that valid landmarks stay locked onto their
exact dental anatomy after 3D rotation and translation.

Optionally exports rotated volumes (.nrrd) + Slicer fiducials (.mrk.json) for
interactive inspection in 3D Slicer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless server-safe backend

import matplotlib.pyplot as plt
import nrrd
import numpy as np

from data.mmld_dataset import MMLDDataset


def extract_bone_point_cloud(
        vol_128: np.ndarray,
        intensity_thresh: float = 0.35,
        max_points: int = 8000,
        rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts a subsampled 3D bone surface point cloud from a normalized [0, 1]
    128^3 volume for fast, clean Matplotlib 3D rendering.
    """
    coords = np.argwhere(vol_128 >= intensity_thresh)
    if coords.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    intensities = vol_128[coords[:, 0], coords[:, 1], coords[:, 2]]
    if coords.shape[0] > max_points:
        gen = rng if rng is not None else np.random.default_rng(0)
        idx = gen.choice(coords.shape[0], size=max_points, replace=False)
        coords = coords[idx]
        intensities = intensities[idx]

    return coords.astype(np.float32), intensities.astype(np.float32)


# not tested. todo: test
def export_to_slicer(
        out_dir: Path,
        prefix: str,
        vol_128: np.ndarray,
        landmarks_128_vox: np.ndarray,
        valid_mask: np.ndarray,
        spacing_128_mm: np.ndarray,
):
    """
    Exports a 128^3 volume (.nrrd) and 3D Slicer Markups JSON (.mrk.json) in LPS
    physical coordinates so the rotated skull + landmarks can be opened directly
    in 3D Slicer.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_uint8 = np.clip(np.round(vol_128 * 255.0), 0, 255).astype(np.uint8)
    header = {
        "space": "left-posterior-superior",
        "space directions": np.diag(spacing_128_mm).tolist(),
        "space origin": [0.0, 0.0, 0.0],
    }
    nrrd_path = out_dir / f"{prefix}_vol128.nrrd"
    nrrd.write(str(nrrd_path), vol_uint8, header=header)

    control_points = []
    for k in range(landmarks_128_vox.shape[0]):
        if not valid_mask[k]:
            continue
        pos_mm = (landmarks_128_vox[k] * spacing_128_mm).tolist()
        control_points.append(
            {
                "id": str(k + 1),
                "label": f"L{k:02d}",
                "position": [round(float(c), 3) for c in pos_mm],
                "orientation": [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                "selected": True,
                "locked": True,
                "visibility": True,
                "positionStatus": "defined",
            }
        )

    mrk_payload = {
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [
            {
                "type": "Fiducial",
                "coordinateSystem": "LPS",
                "locked": True,
                "controlPoints": control_points,
            }
        ],
    }
    mrk_path = out_dir / f"{prefix}_landmarks.mrk.json"
    with open(mrk_path, "w", encoding="utf-8") as f:
        json.dump(mrk_payload, f, indent=2)


def render_comparison_figure(
        upright_item: dict,
        rotated_item: dict,
        save_path: Path,
        bone_thresh: float = 0.35,
):
    """
    Plots a 2x4 diagnostic grid with radiological orientation and fanned-out
    leader-line landmark labels so densely packed teeth indices remain legible.
    """
    rng = np.random.default_rng(42)
    cmap_lm = plt.get_cmap("tab20")

    fig = plt.figure(figsize=(22, 11), dpi=180)
    sample_id = upright_item["sample_id"]
    angle_deg = float(rotated_item["angle_deg"].item())
    t_mm = rotated_item["t_forward_gt_mm"].numpy()
    valid_mask = upright_item["valid_mask"].numpy()
    n_valid = int(valid_mask.sum())

    fig.suptitle(
        f"Sample '{sample_id}' ({n_valid}/14 valid landmarks) - "
        f"Upright vs. SO(3) Rotated (Angle = {angle_deg:.1f}°, "
        f"Shift = [{t_mm[0]:.1f}, {t_mm[1]:.1f}, {t_mm[2]:.1f}] mm)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    rows = [
        ("UPRIGHT (Canonical 0.0°)", upright_item),
        (f"ROTATED ({angle_deg:.1f}°)", rotated_item),
    ]

    for row_idx, (row_title, item) in enumerate(rows):
        vol = item["volume"][0].numpy()  # (X, Y, Z) = (128, 128, 128)
        lms = item["landmarks_128_vox"].numpy()  # (14, 3)
        valid_indices = np.where(valid_mask)[0]

        # 1. 3D Bone Point Cloud + Landmark Scatter
        ax3d = fig.add_subplot(2, 4, row_idx * 4 + 1, projection="3d")
        pts, ints = extract_bone_point_cloud(
            vol, intensity_thresh=bone_thresh, max_points=6500, rng=rng
        )
        if pts.shape[0] > 0:
            ax3d.scatter(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                c=ints,
                cmap="bone",
                s=1.0,
                alpha=0.12,
                depthshade=False,
            )

        for k in valid_indices:
            x, y, z = lms[k]
            color = cmap_lm(k % 20)
            ax3d.scatter([x], [y], [z], color=color, s=36, edgecolors="black", linewidths=0.5, zorder=10)

        ax3d.set_xlim(0, 127)
        ax3d.set_ylim(0, 127)
        ax3d.set_zlim(0, 127)
        ax3d.set_xlabel("X (L-R)", fontsize=8)
        ax3d.set_ylabel("Y (P-A)", fontsize=8)
        ax3d.set_zlabel("Z (I-S)", fontsize=8)
        ax3d.view_init(elev=20, azim=-55)
        ax3d.set_title(f"{row_title}\n3D Skull + Landmarks", fontsize=10, fontweight="bold")

        # 2. Orthogonal MIPs transposed (.T) so horizontal=ax_h, vertical=ax_v:
        #    - Axial:    X horizontal, Y vertical (nose points up/down, ears left/right)
        #    - Coronal:  X horizontal, Z vertical (head upright)
        #    - Sagittal: Y horizontal, Z vertical (head upright in profile)
        mip_configs = [
            ("Axial MIP (X horiz, Y vert)", np.max(vol, axis=2).T, (0, 1)),
            ("Coronal MIP (X horiz, Z vert)", np.max(vol, axis=1).T, (0, 2)),
            ("Sagittal MIP (Y horiz, Z vert)", np.max(vol, axis=0).T, (1, 2)),
        ]

        for col_offset, (mip_title, mip_img, (ax_h, ax_v)) in enumerate(mip_configs):
            ax = fig.add_subplot(2, 4, row_idx * 4 + 2 + col_offset)
            ax.imshow(mip_img, cmap="gray", origin="lower", vmin=0.0, vmax=1.0)

            # Compute 2D centroid of valid landmarks in this projection to fan labels outward
            pts_2d = np.array([[lms[k, ax_h], lms[k, ax_v]] for k in valid_indices])
            center_2d = pts_2d.mean(axis=0) if len(pts_2d) > 0 else np.array([64.0, 64.0])

            for idx_order, k in enumerate(valid_indices):
                ch = lms[k, ax_h]
                cv = lms[k, ax_v]
                color = cmap_lm(k % 20)

                ax.scatter(
                    [ch],
                    [cv],
                    color=color,
                    s=28,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=6,
                )

                # Push label radially outward from dental arch center with alternating radius
                vec = np.array([ch, cv]) - center_2d
                norm = np.linalg.norm(vec)
                unit = vec / norm if norm > 1e-3 else np.array([1.0, 0.0])
                # Small angular jitter so upper/lower jaw neighbors separate cleanly
                jitter_angle = 0.28 if (idx_order % 2 == 0) else -0.28
                c_a, s_a = np.cos(jitter_angle), np.sin(jitter_angle)
                rot_unit = np.array([c_a * unit[0] - s_a * unit[1], s_a * unit[0] + c_a * unit[1]])

                push_dist = 16.0 if (idx_order % 2 == 0) else 25.0
                text_h = np.clip(ch + rot_unit[0] * push_dist, 4.0, 122.0)
                text_v = np.clip(cv + rot_unit[1] * push_dist, 4.0, 122.0)

                ax.annotate(
                    f"{k}",
                    xy=(ch, cv),
                    xytext=(text_h, text_v),
                    color="yellow",
                    fontsize=7,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.12", fc="black", ec=color, alpha=0.65, lw=0.7),
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.85),
                    zorder=7,
                )

            ax.set_xlim(0, 127)
            ax.set_ylim(0, 127)
            ax.set_title(mip_title, fontsize=9)
            ax.tick_params(labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot 3D skull and landmark alignment before and after SO(3) rotation."
    )
    parser.add_argument("--manifest", type=Path, default=Path("./data_manifests/manifest.json"))
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-angle-deg", type=float, default=90.0)
    parser.add_argument("--max-translate-mm", type=float, default=15.0)
    parser.add_argument("--bone-thresh", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("./visuals/rotated_skulls"))
    parser.add_argument(
        "--export-slicer",
        action="store_true",
        help="Also export .nrrd and .mrk.json files for opening in 3D Slicer",
    )
    args = parser.parse_args()

    ds_upright = MMLDDataset(
        manifest_path=args.manifest,
        split=args.split,
        aug_mode="none",
    )
    ds_rotated = MMLDDataset(
        manifest_path=args.manifest,
        split=args.split,
        aug_mode="so3_fixed",
        max_angle_deg=args.max_angle_deg,
        max_translate_mm=args.max_translate_mm,
        seed=args.seed,
    )

    n_to_plot = min(args.num_samples, len(ds_upright))
    # Pick evenly spaced indices across the split
    indices = np.linspace(0, len(ds_upright) - 1, num=n_to_plot, dtype=int).tolist()

    print(f"Rendering {n_to_plot} upright vs. SO(3)-rotated 3D verification plots.")

    for idx in indices:
        up_item = ds_upright[idx]
        rot_item = ds_rotated[idx]
        sid = up_item["sample_id"]
        angle = float(rot_item["angle_deg"].item())

        png_path = args.out_dir / f"{args.split}_{idx:03d}_{sid}_rot{int(round(angle))}deg.png"
        render_comparison_figure(
            upright_item=up_item,
            rotated_item=rot_item,
            save_path=png_path,
            bone_thresh=args.bone_thresh,
        )
        print(f"  [Saved] {png_path} (angle={angle:.1f}°)")

        if args.export_slicer:
            slicer_dir = args.out_dir / "slicer_exports"
            export_to_slicer(
                out_dir=slicer_dir,
                prefix=f"{sid}_upright",
                vol_128=up_item["volume"][0].numpy(),
                landmarks_128_vox=up_item["landmarks_128_vox"].numpy(),
                valid_mask=up_item["valid_mask"].numpy(),
                spacing_128_mm=up_item["spacing_128_mm"].numpy(),
            )
            export_to_slicer(
                out_dir=slicer_dir,
                prefix=f"{sid}_rot{int(round(angle))}deg",
                vol_128=rot_item["volume"][0].numpy(),
                landmarks_128_vox=rot_item["landmarks_128_vox"].numpy(),
                valid_mask=rot_item["valid_mask"].numpy(),
                spacing_128_mm=rot_item["spacing_128_mm"].numpy(),
            )

    print("Done.")


if __name__ == "__main__":
    main()
