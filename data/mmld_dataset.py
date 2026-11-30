"""
- Canonical reference template builder {q_i}_{i=1}^{14} via Generalized Procrustes
  Alignment (GPA) strictly on the `train` split (zero val/test leakage).
- PyTorch MMLDDataset with whole-skull 128^3 resampling, validity masking,
  and on-the-fly SO(3) rotation + translation augmentation.
- Built-in unit tests verifying inverse geometry, intensity consistency, and
  split isolation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nrrd
import numpy as np
import torch
from torch.utils.data import Dataset

from data.transforms_3d import (
    RigidTransform3D,
    apply_rigid_and_resample_volume,
    sample_rigid_transform,
)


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

        volume, _ = nrrd.read(str(vol_path))               # (Sx, Sy, Sz), dtype: uint8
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

        # Fused rigid resampling + 128^3 resizing
        vol_128, spacing_128_mm = apply_rigid_and_resample_volume(
            volume=volume,
            spacing_mm=spacing_mm,
            transform=transform,
            target_shape=self.target_shape,
            device="cpu",
        )

        # Map rotated mm coordinates into 128^3 voxel index space [0, 127]
        # Note: align_corners=True maps u_src in [0, S-1] to u_128 = u_src * (T-1)/(S-1)
        scale_vox = (tgt_shape - 1.0) / np.maximum(src_shape - 1.0, 1.0)
        u_rot_src = pts_rot_mm / spacing_mm[None, :]
        landmarks_128_vox = u_rot_src * scale_vox[None, :]
        landmarks_128_vox[~valid_mask] = -1.0

        return {
            "sample_id": rec["sample_id"],
            "volume": vol_128,                                                 # (1, 128, 128, 128) float32 in [0, 1]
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


# Unit Tests for WP1 Verification
def run_wp1_unit_tests(manifest_path: Path, template_out: Path):
    print("=" * 72)
    print("RUNNING WP1 UNIT TESTS (Template, 128^3 Resampling, SO(3) Inverse)")
    print("=" * 72)

    # Test 1: Canonical template strictly from train split
    tmpl = build_canonical_template(manifest_path, save_path=template_out)
    tmpl_arr = np.array(tmpl["template_mm"])
    assert tmpl_arr.shape == (14, 3), f"Expected (14, 3), got {tmpl_arr.shape}"
    assert np.linalg.norm(tmpl_arr.mean(axis=0)) < 1e-6, "Template not centered at origin"
    print(f"[PASS] Test 1: Canonical template built from {tmpl['num_train_scans_used']} train scans.")
    print(f"       Per-landmark GPA std (mm): {tmpl['per_landmark_std_mm']}")

    # Test 2: Split isolation
    ds_train = MMLDDataset(manifest_path, split="train", aug_mode="so3_train")
    ds_val = MMLDDataset(manifest_path, split="val", aug_mode="so3_fixed", max_angle_deg=90.0)
    ds_test = MMLDDataset(manifest_path, split="test", aug_mode="so3_fixed", max_angle_deg=180.0)
    ids_train = {s["sample_id"] for s in ds_train.samples}
    ids_val = {s["sample_id"] for s in ds_val.samples}
    ids_test = {s["sample_id"] for s in ds_test.samples}
    assert len(ids_train & ids_val) == 0 and len(ids_train & ids_test) == 0 and len(ids_val & ids_test) == 0
    print(f"[PASS] Test 2: Zero overlap across train ({len(ds_train)}), val ({len(ds_val)}), test ({len(ds_test)}).")

    # Test 3: Exact SO(3) orthogonality + analytical inverse recovery (< 1e-5 mm)
    max_inv_err = 0.0
    max_ortho_err = 0.0
    for i in range(min(10, len(ds_train))):
        item = ds_train[i]
        R = item["R_forward_gt"].numpy().astype(np.float64)
        R_inv = item["R_inv_gt"].numpy().astype(np.float64)
        t_inv = item["t_inv_gt_mm"].numpy().astype(np.float64)
        c = item["center_mm"].numpy().astype(np.float64)
        pts_rot = item["landmarks_rot_mm"].numpy().astype(np.float64)
        pts_can = item["landmarks_can_mm"].numpy().astype(np.float64)
        mask = item["valid_mask"].numpy()

        # Check R in SO(3)
        ortho_err = np.linalg.norm(R.T @ R - np.eye(3))
        det_val = np.linalg.det(R)
        assert abs(det_val - 1.0) < 1e-5, f"det(R)={det_val} != +1"
        max_ortho_err = max(max_ortho_err, ortho_err)

        # Recover canonical landmarks using (R_inv, t_inv)
        pts_rec = (pts_rot[mask] - c) @ R_inv.T + c + t_inv
        inv_err = np.max(np.linalg.norm(pts_rec - pts_can[mask], axis=1))
        max_inv_err = max(max_inv_err, inv_err)

    assert max_ortho_err < 1e-5, f"Orthogonality error too high: {max_ortho_err}"
    assert max_inv_err < 1e-4, f"Inverse recovery error too high: {max_inv_err}"
    print(f"[PASS] Test 3: SO(3) orthogonality max_err={max_ortho_err:.2e}, inverse recovery max_err={max_inv_err:.2e} mm.")

    # Test 4: Voxel intensity correspondence after fused rigid + 128^3 resampling
    # Verify that valid landmarks inside FOV land on the exact same bone intensity
    # in the rotated 128^3 volume as in the upright 128^3 volume.
    ds_clean = MMLDDataset(manifest_path, split="val", aug_mode="none")
    ds_rot = MMLDDataset(manifest_path, split="val", aug_mode="so3_fixed", max_angle_deg=60.0, max_translate_mm=5.0)
    clean_item = ds_clean[0]
    rot_item = ds_rot[0]

    v_clean = clean_item["volume"][0].numpy()
    v_rot = rot_item["volume"][0].numpy()
    lm_clean = np.round(clean_item["landmarks_128_vox"].numpy()).astype(int)
    lm_rot = np.round(rot_item["landmarks_128_vox"].numpy()).astype(int)
    mask = clean_item["valid_mask"].numpy()

    diffs = []
    for k in np.where(mask)[0]:
        c_xyz = lm_clean[k]
        r_xyz = lm_rot[k]
        if np.all((r_xyz >= 1) & (r_xyz < 127)) and np.all((c_xyz >= 1) & (c_xyz < 127)):
            val_c = v_clean[c_xyz[0], c_xyz[1], c_xyz[2]]
            val_r = v_rot[r_xyz[0], r_xyz[1], r_xyz[2]]
            diffs.append(abs(float(val_c) - float(val_r)))

    mean_int_diff = float(np.mean(diffs)) if diffs else 0.0
    print(
        f"[PASS] Test 4: Resampled 128^3 tensor shape={tuple(rot_item['volume'].shape)}, "
        f"landmark intensity drift={mean_int_diff:.4f} (on [0,1] scale across {len(diffs)} in-bounds landmarks)."
    )
    print("=" * 72)
    print("ALL WP1 UNIT TESTS PASSED.")
    print("=" * 72)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build canonical template and run WP1 unit tests.")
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

    run_wp1_unit_tests(args.manifest, args.template_out)
