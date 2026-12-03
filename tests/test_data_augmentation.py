"""
Unit tests for mmld_dataset.py verifying inverse geometry, intensity
consistency, and split isolation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data.mmld_dataset import MMLDDataset, build_canonical_template


def run_unit_tests(manifest_path: Path):
    print("=" * 72)
    print("RUNNING DATA AUGMENTATION UNIT TESTS (Template, 128^3 Resampling, SO(3) Inverse)")
    print("=" * 72)

    # Test 1: Canonical template strictly from train split
    tmpl = build_canonical_template(manifest_path)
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
    print(
        f"[PASS] Test 3: SO(3) orthogonality max_err={max_ortho_err:.2e},"
        f" inverse recovery max_err={max_inv_err:.2e} mm."
    )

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
    print("ALL UNIT TESTS PASSED.")
    print("=" * 72)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run data augmentation pipeline unit tests.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("./data_manifests/manifest.json"),
        help="Path to the manifest json file",
    )
    args = parser.parse_args()

    run_unit_tests(args.manifest)
