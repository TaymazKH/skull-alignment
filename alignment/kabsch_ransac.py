"""
Closed-form Kabsch SVD rigid registration and RANSAC outlier-rejection solver
for 3D skull landmark alignment in physical millimeter space.

Given predicted tilted landmarks P = {p_hat_i} and canonical template landmarks
Q = {q_i}, solves for the rigid transform T = (R, t) in SE(3) that maps
tilted coordinates back into canonical upright space:
    q_hat_i = R @ p_hat_i + t,   with R in SO(3) (R^T R = I, det(R) = +1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import affine_transform


@dataclass
class RigidAlignmentResult:
    R: np.ndarray            # (3, 3) float64 proper rotation matrix, det(R) = +1
    t: np.ndarray            # (3,) float64 translation vector in mm
    inlier_mask: np.ndarray  # (N,) bool mask over input points
    num_inliers: int         # Count of inliers in final fit
    fit_residual_mm: float   # Mean Euclidean residual (mm) on inlier set
    used_fallback: bool      # True if RANSAC had < min_inliers and fell back to all valid points


def kabsch_svd(
        source_pts: np.ndarray,
        target_pts: np.ndarray,
        weights: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed-form Kabsch SVD solver finding R in SO(3) and t in R^3 minimizing:
        sum_i w_i * || (R @ source_pts[i] + t) - target_pts[i] ||^2

    Args:
        source_pts: (N, 3) array in physical mm (e.g., predicted tilted landmarks).
        target_pts: (N, 3) array in physical mm (e.g., canonical template landmarks).
        weights: Optional (N,) non-negative weights.

    Returns:
        R: (3, 3) float64 proper rotation matrix with det(R) == +1.
        t: (3,) float64 translation vector in mm.
    """
    P = np.asarray(source_pts, dtype=np.float64)
    Q = np.asarray(target_pts, dtype=np.float64)

    if P.ndim != 2 or Q.ndim != 2 or P.shape != Q.shape or P.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) point arrays, got {P.shape} and {Q.shape}")
    if P.shape[0] < 3:
        raise ValueError(f"Kabsch SVD requires at least 3 non-collinear points, got {P.shape[0]}")

    if weights is None:
        w = np.ones(P.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (P.shape[0],) or np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("Invalid non-negative weight vector for Kabsch SVD")

    w_sum = np.sum(w)
    w_norm = w / w_sum

    # Weighted centroids
    p_bar = np.sum(P * w_norm[:, None], axis=0)
    q_bar = np.sum(Q * w_norm[:, None], axis=0)

    # Centered coordinates
    P_c = P - p_bar
    Q_c = Q - q_bar

    # 3x3 cross-covariance matrix H = P_c^T W Q_c
    H = (P_c * w_norm[:, None]).T @ Q_c
    U, _S, Vt = np.linalg.svd(H)

    # Proper rotation guard: enforce det(R) = +1 (prevent improper reflection)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = q_bar - R @ p_bar

    return R, t


def _is_collinear_triplet(pts: np.ndarray, area_tol_mm2: float = 1e-3) -> bool:
    """
    Rejects degenerate 3-point samples whose triangle area is near zero.
    """
    v1 = pts[1] - pts[0]
    v2 = pts[2] - pts[0]
    area = 0.5 * np.linalg.norm(np.cross(v1, v2))
    return bool(area < area_tol_mm2)


def ransac_kabsch(
        source_pts: np.ndarray,
        target_pts: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        inlier_threshold_mm: float = 5.0,
        max_trials: int = 500,
        min_inliers: int = 4,
        seed: int = 42,
) -> RigidAlignmentResult:
    """
    RANSAC-filtered Kabsch SVD registration over valid matched landmark pairs.

    Samples minimal triplets (k = 3), computes candidate (R, t), scores consensus
    inliers within `inlier_threshold_mm`, and refits Kabsch SVD over all consensus
    inliers. If fewer than `min_inliers` are found, falls back cleanly to a
    full-set Kabsch SVD over all valid landmarks.
    """
    P_all = np.asarray(source_pts, dtype=np.float64)
    Q_all = np.asarray(target_pts, dtype=np.float64)
    N = P_all.shape[0]

    if valid_mask is None:
        v_mask = np.ones(N, dtype=bool)
    else:
        v_mask = np.asarray(valid_mask, dtype=bool)

    valid_idx = np.flatnonzero(v_mask)
    if valid_idx.size < 3:
        raise ValueError(f"Need at least 3 valid landmarks for registration, got {valid_idx.size}")

    P = P_all[valid_idx]
    Q = Q_all[valid_idx]
    M = P.shape[0]

    rng = np.random.default_rng(seed)

    best_inliers_local = np.zeros(M, dtype=bool)
    best_count = -1
    best_inlier_err = float("inf")

    # Exhaustive check if M is very small (e.g., M <= 6 -> C(6,3) = 20 triplets)
    if M <= 6:
        triplets = [
            (i, j, k)
            for i in range(M - 2)
            for j in range(i + 1, M - 1)
            for k in range(j + 1, M)
        ]
    else:
        triplets = [tuple(rng.choice(M, size=3, replace=False)) for _ in range(max_trials)]

    for idx_trip in triplets:
        sub = list(idx_trip)
        if _is_collinear_triplet(P[sub]) or _is_collinear_triplet(Q[sub]):
            continue

        R_cand, t_cand = kabsch_svd(P[sub], Q[sub])
        transformed = (P @ R_cand.T) + t_cand
        residuals = np.linalg.norm(transformed - Q, axis=1)
        inliers = residuals <= inlier_threshold_mm
        count = int(np.sum(inliers))

        if count > 0:
            mean_err = float(np.mean(residuals[inliers]))
        else:
            mean_err = float("inf")

        if (count > best_count) or (count == best_count and mean_err < best_inlier_err):
            best_count = count
            best_inlier_err = mean_err
            best_inliers_local = inliers

    # Refit on consensus inliers if >= min_inliers; otherwise fallback to all valid points
    if best_count >= min_inliers:
        R_final, t_final = kabsch_svd(P[best_inliers_local], Q[best_inliers_local])
        final_transformed = (P @ R_final.T) + t_final
        final_residuals = np.linalg.norm(final_transformed - Q, axis=1)
        final_inliers_local = final_residuals <= inlier_threshold_mm

        # Ensure at least min_inliers remain after refit
        if int(np.sum(final_inliers_local)) >= min_inliers:
            R_final, t_final = kabsch_svd(P[final_inliers_local], Q[final_inliers_local])
            final_transformed = (P @ R_final.T) + t_final
            final_residuals = np.linalg.norm(final_transformed - Q, axis=1)
        else:
            final_inliers_local = best_inliers_local

        used_fallback = False
        inlier_mask_global = np.zeros(N, dtype=bool)
        inlier_mask_global[valid_idx[final_inliers_local]] = True
        fit_res = float(np.mean(final_residuals[final_inliers_local]))
    else:
        R_final, t_final = kabsch_svd(P, Q)
        final_transformed = (P @ R_final.T) + t_final
        final_residuals = np.linalg.norm(final_transformed - Q, axis=1)
        used_fallback = True
        inlier_mask_global = v_mask.copy()
        fit_res = float(np.mean(final_residuals))

    return RigidAlignmentResult(
        R=R_final,
        t=t_final,
        inlier_mask=inlier_mask_global,
        num_inliers=int(np.sum(inlier_mask_global)),
        fit_residual_mm=fit_res,
        used_fallback=used_fallback,
    )


def rotation_geodesic_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """
    Geodesic angular error in degrees between two SO(3) rotation matrices.
    """
    R_diff = np.asarray(R_est, dtype=np.float64) @ np.asarray(R_gt, dtype=np.float64).T
    cos_theta = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def compute_tre_mm(
        R_est: np.ndarray,
        t_est: np.ndarray,
        gt_tilted_pts: np.ndarray,
        gt_canonical_pts: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
) -> float:
    """
    Target Registration Error (TRE in mm): mean Euclidean distance after applying
    estimated (R_est, t_est) to ground-truth tilted landmarks vs. ground-truth
    canonical landmarks.
    """
    P_gt = np.asarray(gt_tilted_pts, dtype=np.float64)
    Q_gt = np.asarray(gt_canonical_pts, dtype=np.float64)
    if valid_mask is not None:
        v = np.asarray(valid_mask, dtype=bool)
        P_gt = P_gt[v]
        Q_gt = Q_gt[v]
    aligned = (P_gt @ R_est.T) + t_est
    return float(np.mean(np.linalg.norm(aligned - Q_gt, axis=1)))


def resample_native_volume_to_canonical(
        volume: np.ndarray,
        spacing_mm: np.ndarray,
        R_to_canonical: np.ndarray,
        t_to_canonical_mm: np.ndarray,
        cval: float = -1000.0,
        order: int = 1,
) -> np.ndarray:
    """
    Applies the recovered rigid alignment transform (x_canon = R @ x_tilted + t)
    to resample a native-resolution 3D CT scan (e.g., 512x512x256) back into
    canonical upright voxel space using inverse mapping.

    Physical coordinate convention:
        x_phys = ijk * spacing_mm
    Inverse mapping (canonical voxel j_canon -> tilted voxel i_tilted):
        x_canon = j_canon * spacing_mm
        x_tilted = R^T @ (x_canon - t)
        i_tilted = diag(1 / spacing_mm) @ R^T @ diag(spacing_mm) @ j_canon
                   - diag(1 / spacing_mm) @ R^T @ t
    """
    vol = np.asarray(volume)
    sp = np.asarray(spacing_mm, dtype=np.float64)
    R = np.asarray(R_to_canonical, dtype=np.float64)
    t = np.asarray(t_to_canonical_mm, dtype=np.float64)

    inv_sp = 1.0 / sp
    M_vox = (inv_sp[:, None] * R.T) * sp[None, :]
    offset_vox = -inv_sp * (R.T @ t)

    return affine_transform(
        vol,
        matrix=M_vox,
        offset=offset_vox,
        output_shape=vol.shape,
        order=order,
        mode="constant",
        cval=cval,
        prefilter=(order > 1),
    )
