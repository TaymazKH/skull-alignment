"""
- Canonical reference template builder {q_i}_{i=1}^{14} via Generalized Procrustes
  Alignment (GPA) strictly on the `train` split (zero val/test leakage).
- PyTorch MMLDDataset with whole-skull 128^3 resampling, validity masking,
  and on-the-fly SO(3) rotation + translation augmentation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nrrd
import numpy as np
import torch
from torch.utils.data import Dataset

from data.transforms_3d import RigidTransform3D, apply_rigid_and_resample_volume, sample_rigid_transform


def kabsch_align_partial(
        source_mm: np.ndarray,
        target_mm: np.ndarray,
        valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed-form Kabsch SVD aligning `source_mm` -> `target_mm` using only
    indices where `valid_mask` is True.
    Returns (R, t) such that: target_approx = (source - src_mean) @ R.T + tgt_mean.
    """
    idx = np.where(valid_mask)[0]
    if len(idx) < 3:
        raise ValueError(f"Need at least 3 valid landmarks for Kabsch, got {len(idx)}")

    P = source_mm[idx]
    Q = target_mm[idx]

    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    P_c = P - p_mean
    Q_c = Q - q_mean

    H = P_c.T @ Q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = q_mean - R @ p_mean
    return R, t


def build_canonical_template(
        manifest_path: Path,
        save_path: Path | None = None,
        n_gpa_iters: int = 5,
) -> dict[str, Any]:
    """
    Constructs the canonical upright anatomical landmark template {q_i}_{i=1}^{14}
    in centered physical millimeter (mm) space using ONLY `train` scans.

    Why Generalized Procrustes (GPA) over raw voxel averaging:
    - Raw scans have varying voxel spacings (0.36 - 1.05 mm) and mixed FOV shapes
      ((512, 512, 256) vs (128, 128, 64)), shifting raw voxel origins.
    - Centering each scan's valid landmarks in mm and running 5 GPA iterations
      removes scan-to-scan translation/slight head tilt bias while preserving true
      inter-landmark anatomical geometry in millimeters.
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    dataset_root = Path(manifest["dataset_root"])
    train_samples = [s for s in manifest["samples"] if s["split"] == "train"]
    if not train_samples:
        raise RuntimeError("No training samples found in manifest.")

    all_pts_mm: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []

    for s in train_samples:
        lbl = np.load(dataset_root / s["label_relpath"]).astype(np.float64)
        sp = np.load(dataset_root / s["spacing_relpath"]).astype(np.float64)
        mask = np.asarray(s["valid_mask"], dtype=bool)

        pts_mm = lbl * sp[None, :]
        # Center by each scan's own valid centroid so cropped vs full scans align
        valid_centroid = pts_mm[mask].mean(axis=0)
        pts_centered = pts_mm - valid_centroid
        pts_centered[~mask] = 0.0

        all_pts_mm.append(pts_centered)
        all_masks.append(mask)

    pts_stack = np.stack(all_pts_mm, axis=0)  # (N_train, 14, 3)
    mask_stack = np.stack(all_masks, axis=0)  # (N_train, 14)

    # Initialize template from scan with all 14 valid landmarks (or max valid)
    best_init_idx = int(np.argmax(mask_stack.sum(axis=1)))
    template = pts_stack[best_init_idx].copy()
    template -= template[mask_stack[best_init_idx]].mean(axis=0)

    # Iterative Generalized Procrustes refinement
    for _ in range(n_gpa_iters):
        aligned_accum = np.zeros_like(template)
        counts = np.zeros((template.shape[0], 1), dtype=np.float64)

        for i in range(len(pts_stack)):
            m = mask_stack[i]
            R, t = kabsch_align_partial(pts_stack[i], template, m)
            aligned_i = pts_stack[i] @ R.T + t
            aligned_accum[m] += aligned_i[m]
            counts[m] += 1.0

        template = aligned_accum / np.maximum(counts, 1.0)
        # Re-center template at origin (0, 0, 0) mm
        template -= template.mean(axis=0)

    # Compute per-landmark std across aligned training scans (anatomical variance)
    residuals = []
    for i in range(len(pts_stack)):
        m = mask_stack[i]
        R, t = kabsch_align_partial(pts_stack[i], template, m)
        diff = np.linalg.norm((pts_stack[i] @ R.T + t) - template, axis=1)
        diff[~m] = np.nan
        residuals.append(diff)
    per_landmark_std_mm = np.nanstd(np.stack(residuals, axis=0), axis=0)

    result = {
        "num_train_scans_used": len(train_samples),
        "template_mm": template.tolist(),
        "per_landmark_std_mm": [round(float(x), 3) for x in per_landmark_std_mm],
        "valid_counts_per_landmark": mask_stack.sum(axis=0).astype(int).tolist(),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    return result


class MMLDDataset(Dataset):
    """
    PyTorch Dataset for 3D Skull Landmark Detection & Rigid Alignment.

    Supports three modes via `aug_mode`:
      - "none"      : Upright scan resampled to target_shape (baseline / clean eval)
      - "so3_train" : Random on-the-fly SO(3) rotation + translation per __getitem__
      - "so3_fixed" : Deterministic seeded SO(3) rotation per scan index (reproducible
                      val/test benchmarks and 0-90 deg angular stress tests)
    """

    def __init__(
            self,
            manifest_path: Path | str,
            split: str,
            target_shape: tuple[int, int, int] = (128, 128, 128),
            aug_mode: str = "none",
            max_angle_deg: float = 180.0,
            max_translate_mm: float = 15.0,
            seed: int = 42,
            cache_dir: Path | str | None = Path("/dev/shm/mmld_cache"),
            defer_resampling: bool = False
    ):
        if split not in ("train", "val", "test", "test_cropped_ood"):
            raise ValueError(f"Invalid split '{split}'. Expected train/val/test/test_cropped_ood.")
        if aug_mode not in ("none", "so3_train", "so3_fixed"):
            raise ValueError(f"Invalid aug_mode '{aug_mode}'.")

        self.manifest_path = Path(manifest_path)
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.dataset_root = Path(manifest["dataset_root"])
        self.samples = [s for s in manifest["samples"] if s["split"] == split]
        self.split = split
        self.target_shape = target_shape
        self.aug_mode = aug_mode
        self.max_angle_deg = float(max_angle_deg)
        self.max_translate_mm = float(max_translate_mm)
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.defer_resampling = bool(defer_resampling)

    def __len__(self) -> int:
        return len(self.samples)

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.aug_mode == "so3_fixed":
            # Deterministic per (seed, split, idx) for exact reproducibility across models
            split_offset = {"train": 0, "val": 100_000, "test": 200_000}[self.split]
            return np.random.default_rng(self.seed + split_offset + idx)

        # Random per call during training (compatible with multi-worker DataLoader)
        worker_info = torch.utils.data.get_worker_info()
        worker_seed = worker_info.seed if worker_info is not None else np.random.SeedSequence().entropy
        return np.random.default_rng(worker_seed)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.samples[index]
        vol_path = self.dataset_root / rec["volume_relpath"]
        lbl_path = self.dataset_root / rec["label_relpath"]
        sp_path = self.dataset_root / rec["spacing_relpath"]

        cached_npy = (
            self.cache_dir / f"{self.split}_{rec['sample_id']}.npy"
            if self.cache_dir is not None
            else None
        )
        if cached_npy is not None and cached_npy.is_file():
            volume = np.load(cached_npy, mmap_mode="r")    # (Sx, Sy, Sz), dtype: uint8
        else:
            volume, _ = nrrd.read(str(vol_path))

        labels_vox = np.load(lbl_path).astype(np.float64)  # (14, 3)
        spacing_mm = np.load(sp_path).astype(np.float64)   # (3,)
        valid_mask = np.asarray(rec["valid_mask"], dtype=bool)

        src_shape = np.asarray(volume.shape, dtype=np.float64)
        tgt_shape = np.asarray(self.target_shape, dtype=np.float64)

        # Convert valid landmarks to physical mm in native scan space
        pts_can_mm = labels_vox * spacing_mm[None, :]
        pts_can_mm[~valid_mask] = 0.0

        if self.aug_mode == "none":
            transform: RigidTransform3D | None = None
            pts_rot_mm = pts_can_mm.copy()
            R_gt = np.eye(3, dtype=np.float64)
            t_gt_mm = np.zeros(3, dtype=np.float64)
            R_inv_gt = np.eye(3, dtype=np.float64)
            t_inv_gt_mm = np.zeros(3, dtype=np.float64)
            center_mm = 0.5 * (src_shape - 1.0) * spacing_mm
            angle_deg = 0.0
        else:
            rng = self._get_rng(index)
            transform = sample_rigid_transform(
                shape_vox=tuple(int(x) for x in volume.shape),
                spacing_mm=spacing_mm,
                rng=rng,
                max_angle_deg=self.max_angle_deg,
                max_translate_mm=self.max_translate_mm,
            )
            pts_rot_mm = transform.apply_to_points_mm(pts_can_mm)
            pts_rot_mm[~valid_mask] = 0.0
            R_gt = transform.R
            t_gt_mm = transform.t_mm
            R_inv_gt, t_inv_gt_mm = transform.inverse_params
            center_mm = transform.center_mm
            angle_deg = transform.angle_deg

        # Map rotated mm coordinates into 128^3 voxel index space [0, 127]
        # Note: align_corners=True maps u_src in [0, S-1] to u_128 = u_src * (T-1)/(S-1)
        scale_vox = (tgt_shape - 1.0) / np.maximum(src_shape - 1.0, 1.0)
        u_rot_src = pts_rot_mm / spacing_mm[None, :]
        landmarks_128_vox = u_rot_src * scale_vox[None, :]
        landmarks_128_vox[~valid_mask] = -1.0

        spacing_128_mm = spacing_mm * (src_shape / tgt_shape)

        out: dict[str, Any] = {
            "sample_id": rec["sample_id"],
            "landmarks_128_vox": torch.from_numpy(landmarks_128_vox).float(),  # (14, 3)
            "landmarks_rot_mm": torch.from_numpy(pts_rot_mm).float(),          # (14, 3)
            "landmarks_can_mm": torch.from_numpy(pts_can_mm).float(),          # (14, 3)
            "valid_mask": torch.from_numpy(valid_mask).bool(),                 # (14,)
            "native_shape": torch.tensor(volume.shape, dtype=torch.long),      # (3,)
            "native_spacing_mm": torch.from_numpy(spacing_mm).float(),         # (3,)
            "spacing_128_mm": torch.from_numpy(spacing_128_mm).float(),        # (3,)
            "center_mm": torch.from_numpy(center_mm).float(),                  # (3,)
            "R_forward_gt": torch.from_numpy(R_gt).float(),                    # (3, 3)
            "t_forward_gt_mm": torch.from_numpy(t_gt_mm).float(),              # (3,)
            "R_inv_gt": torch.from_numpy(R_inv_gt).float(),                    # (3, 3)
            "t_inv_gt_mm": torch.from_numpy(t_inv_gt_mm).float(),              # (3,)
            "angle_deg": torch.tensor(angle_deg, dtype=torch.float32),
        }

        if self.defer_resampling:
            # Hand raw uint8 array to main process for fast batched GPU grid_sample
            out["raw_volume"] = torch.from_numpy(np.array(volume, copy=True))
        else:
            vol_128, _ = apply_rigid_and_resample_volume(
                volume=volume,
                spacing_mm=spacing_mm,
                transform=transform,
                target_shape=self.target_shape,
                device="cpu",
            )
            out["volume"] = vol_128                                            # (1, 128, 128, 128) float32 in [0, 1]

        return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build canonical template.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("./data_manifests/manifest.json"),
        help="Path to the manifest json file",
    )
    parser.add_argument(
        "--template-out",
        type=Path,
        default=Path("./data_manifests/canonical_template.json"),
        help="Path to write the template json file",
    )
    args = parser.parse_args()

    print("Building canonical template...")
    _ = build_canonical_template(args.manifest, args.template_out)
    print("Done.")
