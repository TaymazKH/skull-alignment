"""
Unit tests verifying Kabsch SVD, determinant reflection guard, RANSAC outlier
rejection under left-right molar swaps, and native-resolution volume resampling.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from alignment.kabsch_ransac import (
    compute_tre_mm,
    kabsch_svd,
    ransac_kabsch,
    resample_native_volume_to_canonical,
    rotation_geodesic_deg,
)


def _sample_dental_arch(seed: int = 0) -> np.ndarray:
    """
    Creates a realistic 14-point bilateral 3D dental arch in mm.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(-0.75 * np.pi, 0.75 * np.pi, 14)
    x = 28.0 * np.sin(angles) + rng.normal(0, 0.5, size=14)
    y = 34.0 * np.cos(angles) + rng.normal(0, 0.5, size=14)
    z = np.where(np.arange(14) < 7, 12.0, -12.0) + rng.normal(0, 0.5, size=14)
    return np.stack([x, y, z], axis=1)


def test_exact_so3_recovery():
    Q_canon = _sample_dental_arch(seed=1)
    R_fwd = Rotation.from_euler("zyx", [65.0, -40.0, 25.0], degrees=True).as_matrix()
    t_fwd = np.array([14.2, -9.8, 11.5], dtype=np.float64)

    # Tilted coordinates: P_tilted = R_fwd @ Q_canon + t_fwd
    P_tilted = (Q_canon @ R_fwd.T) + t_fwd

    # Ground-truth inverse mapping P_tilted -> Q_canon
    R_gt_inv = R_fwd.T
    t_gt_inv = -R_fwd.T @ t_fwd

    R_est, t_est = kabsch_svd(P_tilted, Q_canon)
    assert np.isclose(np.linalg.det(R_est), 1.0, atol=1e-9), "det(R) must equal +1"
    assert rotation_geodesic_deg(R_est, R_gt_inv) < 1e-6
    assert np.linalg.norm(t_est - t_gt_inv) < 1e-6
    assert compute_tre_mm(R_est, t_est, P_tilted, Q_canon) < 1e-6


def test_reflection_guard():
    Q = _sample_dental_arch(seed=2)
    # Deliberately mirror across X axis (improper reflection, det = -1)
    P_mirrored = Q.copy()
    P_mirrored[:, 0] *= -1.0

    R_est, _ = kabsch_svd(P_mirrored, Q)
    assert np.isclose(np.linalg.det(R_est), 1.0, atol=1e-9), "Reflection guard failed: det(R) != +1"


def test_ransac_under_bilateral_molar_swaps():
    Q_canon = _sample_dental_arch(seed=3)
    R_fwd = Rotation.from_euler("zyx", [78.0, 32.0, -51.0], degrees=True).as_matrix()
    t_fwd = np.array([-12.0, 18.5, -7.3], dtype=np.float64)

    R_gt_inv = R_fwd.T
    t_gt_inv = -R_fwd.T @ t_fwd

    rng = np.random.default_rng(99)
    P_pred = (Q_canon @ R_fwd.T) + t_fwd + rng.normal(0.0, 1.2, size=Q_canon.shape)

    # Inject 3 severe left-right bilateral molar swaps (~65 mm outlier jumps)
    P_pred[0], P_pred[6] = P_pred[6].copy(), P_pred[0].copy()
    P_pred[13] += np.array([62.0, -15.0, 8.0])

    # Naive Kabsch degrades severely under bilateral swaps compared to RANSAC
    R_naive, t_naive = kabsch_svd(P_pred, Q_canon)
    naive_ang_err = rotation_geodesic_deg(R_naive, R_gt_inv)
    assert naive_ang_err > 10.0, f"Expected naive Kabsch to degrade on swaps, got {naive_ang_err:.2f} deg"

    # RANSAC-Kabsch rejects the 3 swaps and recovers < 2.5 deg rotation error
    res = ransac_kabsch(P_pred, Q_canon, inlier_threshold_mm=4.5, max_trials=500, seed=42)
    ransac_ang_err = rotation_geodesic_deg(res.R, R_gt_inv)
    ransac_tre = compute_tre_mm(res.R, res.t, (Q_canon @ R_fwd.T) + t_fwd, Q_canon)

    assert not res.used_fallback
    assert res.num_inliers == 11
    assert ransac_ang_err < 2.5, f"RANSAC angular error too high: {ransac_ang_err:.2f} deg"
    assert ransac_ang_err < 0.25 * naive_ang_err
    assert ransac_tre < 2.0, f"RANSAC TRE too high: {ransac_tre:.2f} mm"


def test_native_volume_resampling_shape_and_alignment():
    vol = np.full((64, 64, 48), -1000.0, dtype=np.float32)
    sp = np.array([0.5, 0.5, 0.8], dtype=np.float64)

    # Place a bright fiducial marker at canonical voxel (32, 32, 24) -> phys (16.0, 16.0, 19.2)
    vol[32, 32, 24] = 1500.0
    p_canon = np.array([32.0, 32.0, 24.0]) * sp

    # Shift volume by +5 voxels along Z -> tilted phys coord is +4.0 mm along Z
    vol_shifted = np.roll(vol, shift=5, axis=2)
    R_to_canon = np.eye(3)
    t_to_canon = np.array([0.0, 0.0, -4.0])

    vol_restored = resample_native_volume_to_canonical(vol_shifted, sp, R_to_canon, t_to_canon, order=1)
    assert vol_restored.shape == vol.shape
    peak_ijk = np.unravel_index(np.argmax(vol_restored), vol_restored.shape)
    assert peak_ijk == (32, 32, 24), f"Expected restored peak at (32,32,24), got {peak_ijk}"


if __name__ == "__main__":
    test_exact_so3_recovery()
    test_reflection_guard()
    test_ransac_under_bilateral_molar_swaps()
    test_native_volume_resampling_shape_and_alignment()
    print("ALL KABSCH + RANSAC + RESAMPLING UNIT TESTS PASSED!")
