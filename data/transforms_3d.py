"""
Rigid 3D SE(3) / SO(3) transformations and anisotropic-aware resampling
for 3D skull CT volumes and anatomical landmarks.

Convention:
- All rigid transforms (R, t) operate in centered PHYSICAL MILLIMETER (mm) space:
      p_rot_mm = R @ (p_mm - center_mm) + center_mm + t_mm
  Operating in mm space guarantees that rotating an anisotropic scan
  (e.g. 0.488 x 0.488 x 1.0 mm) is a true rigid body motion without shear.
- Inverse transform restoring p_rot_mm back to canonical p_mm:
      p_rec_mm = R^T @ (p_rot_mm - center_mm - t_mm) + center_mm
               = R_inv @ (p_rot_mm - center_mm) + center_mm + t_inv
  where R_inv = R^T and t_inv = -R^T @ t_mm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class RigidTransform3D:
    """
    Stores a 3D rigid body transformation in centered physical mm space.
    """

    R: np.ndarray          # (3, 3) float64 orthogonal matrix, det(R) = +1
    t_mm: np.ndarray       # (3,) float64 translation in mm
    center_mm: np.ndarray  # (3,) float64 rotation pivot in mm
    angle_deg: float       # Geodesic rotation angle in degrees [0, 180]

    def apply_to_points_mm(self, pts_mm: np.ndarray) -> np.ndarray:
        """
        Forward transform: p_rot = R @ (p - c) + c + t.
        """
        pts = np.asarray(pts_mm, dtype=np.float64)
        return (pts - self.center_mm) @ self.R.T + self.center_mm + self.t_mm

    def invert_points_mm(self, pts_rot_mm: np.ndarray) -> np.ndarray:
        """
        Exact analytical inverse: p = R^T @ (p_rot - c - t) + c.
        """
        pts = np.asarray(pts_rot_mm, dtype=np.float64)
        return (pts - self.center_mm - self.t_mm) @ self.R + self.center_mm

    @property
    def inverse_params(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (R_inv, t_inv) such that p = R_inv @ (p_rot - c) + c + t_inv.
        """
        R_inv = self.R.T
        t_inv = -R_inv @ self.t_mm
        return R_inv, t_inv


def sample_random_so3_matrix(
        rng: np.random.Generator,
        max_angle_deg: float = 180.0,
) -> tuple[np.ndarray, float]:
    """
    Sample a rotation matrix R in SO(3).
    - If max_angle_deg >= 180.0: uniform Haar measure over SO(3) via Shoemake's
      quaternion method.
    - If max_angle_deg < 180.0: uniformly sampled unit axis + angle in
      [0, max_angle_deg] (used for curriculum training and 0-90 deg stress tests).
    """
    if max_angle_deg >= 180.0:
        # Uniform unit quaternion (Shoemake 1992)
        u1, u2, u3 = rng.random(3)
        q0 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
        q1 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
        q2 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
        q3 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
        theta = 2.0 * math.acos(np.clip(abs(q0), -1.0, 1.0))
        angle_deg = math.degrees(theta)
    else:
        # Random unit axis on S^2 + angle in [0, max_angle_deg]
        vec = rng.normal(size=3)
        norm = np.linalg.norm(vec)
        while norm < 1e-8:
            vec = rng.normal(size=3)
            norm = np.linalg.norm(vec)
        axis = vec / norm
        angle_deg = float(rng.uniform(0.0, max_angle_deg))
        half = math.radians(angle_deg) * 0.5
        q0 = math.cos(half)
        q1, q2, q3 = axis * math.sin(half)

    # Quaternion (q0=w, q1=x, q2=y, q3=z) -> 3x3 rotation matrix
    R = np.array(
        [
            [1.0 - 2.0 * (q2 * q2 + q3 * q3), 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q1 * q3 + q0 * q2)],
            [2.0 * (q1 * q2 + q0 * q3), 1.0 - 2.0 * (q1 * q1 + q3 * q3), 2.0 * (q2 * q3 - q0 * q1)],
            [2.0 * (q1 * q3 - q0 * q2), 2.0 * (q2 * q3 + q0 * q1), 1.0 - 2.0 * (q1 * q1 + q2 * q2)],
        ],
        dtype=np.float64,
    )
    return R, angle_deg


def sample_rigid_transform(
        shape_vox: tuple[int, int, int],
        spacing_mm: np.ndarray,
        rng: np.random.Generator,
        max_angle_deg: float = 180.0,
        max_translate_mm: float = 15.0,
) -> RigidTransform3D:
    """
    Sample a random 6-DoF rigid transform centered at the volume's physical midpoint.
    """
    shape_arr = np.asarray(shape_vox, dtype=np.float64)
    sp = np.asarray(spacing_mm, dtype=np.float64)
    center_mm = 0.5 * (shape_arr - 1.0) * sp

    R, angle_deg = sample_random_so3_matrix(rng, max_angle_deg=max_angle_deg)
    t_mm = rng.uniform(-max_translate_mm, max_translate_mm, size=3).astype(np.float64)
    return RigidTransform3D(R=R, t_mm=t_mm, center_mm=center_mm, angle_deg=angle_deg)


def apply_rigid_and_resample_volume(
        volume: np.ndarray,
        spacing_mm: np.ndarray,
        transform: RigidTransform3D | None,
        target_shape: tuple[int, int, int] = (128, 128, 128),
        device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Fuses rigid SE(3) resampling and whole-skull resizing to `target_shape`
    into a SINGLE trilinear interpolation step (avoiding double-blurring).

    How inverse mapping works for PyTorch grid_sample:
    - Target voxel coordinate u_tgt in [0, T-1] maps to canonical target grid
      voxel u_can = u_tgt * (S - 1) / (T - 1), and physical mm p_rot = u_can * sp.
    - To pull intensity from the input volume, we invert the forward transform:
          p_src = R^T @ (p_rot - c - t) + c
          u_src = p_src / sp
    - Finally normalize u_src in [0, S-1] to [-1, 1] for align_corners=True,
      reversing (x, y, z) -> (z, y, x) as required by 5D grid_sample.

    Returns:
        vol_out: float32 tensor of shape (1, Tx, Ty, Tz) normalized to [0.0, 1.0]
        target_spacing_mm: (3,) float64 effective voxel spacing of `target_shape`
    """
    src_shape = np.asarray(volume.shape, dtype=np.float64)
    tgt_shape = np.asarray(target_shape, dtype=np.float64)
    sp = np.asarray(spacing_mm, dtype=np.float64)

    # Effective spacing after scaling (Sx, Sy, Sz) -> (Tx, Ty, Tz)
    target_spacing_mm = sp * (src_shape / tgt_shape)

    # Normalize uint8 [0, 255] -> float32 [0.0, 1.0]
    vol_t = torch.from_numpy(np.ascontiguousarray(volume)).to(device=device, dtype=torch.float32)
    vol_t = (vol_t / 255.0).unsqueeze(0).unsqueeze(0)  # (1, 1, Sx, Sy, Sz)

    if transform is None:
        vol_resized = F.interpolate(
            vol_t,
            size=tuple(int(x) for x in target_shape),
            mode="trilinear",
            align_corners=True,
        )
        return vol_resized.squeeze(0), target_spacing_mm

    # Build target coordinate grid in source-voxel units
    axes = [
        torch.linspace(0.0, float(src_shape[d] - 1.0), int(tgt_shape[d]), device=device, dtype=torch.float32)
        for d in range(3)
    ]
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    # Physical mm coordinates on the rotated output grid: (N, 3)
    pts_rot_mm = torch.stack(
        [
            gx * float(sp[0]),
            gy * float(sp[1]),
            gz * float(sp[2]),
        ],
        dim=-1,
    ).reshape(-1, 3)

    R_t = torch.from_numpy(transform.R).to(device=device, dtype=torch.float32)
    t_t = torch.from_numpy(transform.t_mm).to(device=device, dtype=torch.float32)
    c_t = torch.from_numpy(transform.center_mm).to(device=device, dtype=torch.float32)
    sp_t = torch.from_numpy(sp).to(device=device, dtype=torch.float32)
    denom_t = torch.from_numpy(src_shape - 1.0).to(device=device, dtype=torch.float32)

    # Inverse map: p_src = (p_rot - c - t) @ R + c
    pts_src_mm = (pts_rot_mm - c_t - t_t) @ R_t + c_t
    u_src = pts_src_mm / sp_t

    # Normalize [0, S-1] -> [-1, 1] for align_corners=True
    norm_xyz = 2.0 * (u_src / denom_t) - 1.0
    # grid_sample expects last dim ordered (z, y, x) for (N, C, X, Y, Z)
    grid_zyx = norm_xyz[:, [2, 1, 0]].reshape(
        1, int(tgt_shape[0]), int(tgt_shape[1]), int(tgt_shape[2]), 3
    )

    # Background outside CT field-of-view is air (0.0 after [1000, 2000] HU bone windowing)
    sampled = F.grid_sample(
        vol_t,
        grid_zyx,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled.squeeze(0), target_spacing_mm


@torch.no_grad()
def resample_batch_on_gpu(
        batch: dict[str, torch.Tensor],
        device: torch.device,
        target_shape: tuple[int, int, int] = (128, 128, 128),
) -> torch.Tensor:
    """
    Runs fused SE(3) rigid warping + 128^3 trilinear resampling on CUDA
    for a collated batch of raw uint8 volumes.
    """
    raw_vols = batch["raw_volume"].to(device, non_blocking=True)  # (B, Sx, Sy, Sz) uint8
    B, Sx, Sy, Sz = raw_vols.shape
    Tx, Ty, Tz = target_shape

    vols_f32 = raw_vols.to(dtype=torch.float32).unsqueeze(1) / 255.0  # (B, 1, Sx, Sy, Sz)

    # Fast path when entire batch is upright (angle_deg == 0 and zero translation)
    if torch.all(batch["angle_deg"] == 0) and torch.all(batch["t_forward_gt_mm"] == 0):
        return F.interpolate(
            vols_f32, size=target_shape, mode="trilinear", align_corners=True
        )

    sp = batch["native_spacing_mm"].to(device, dtype=torch.float32)  # (B, 3)
    R = batch["R_forward_gt"].to(device, dtype=torch.float32)        # (B, 3, 3)
    t = batch["t_forward_gt_mm"].to(device, dtype=torch.float32)     # (B, 3)
    c = batch["center_mm"].to(device, dtype=torch.float32)           # (B, 3)

    ax_x = torch.linspace(0.0, float(Sx - 1), Tx, device=device, dtype=torch.float32)
    ax_y = torch.linspace(0.0, float(Sy - 1), Ty, device=device, dtype=torch.float32)
    ax_z = torch.linspace(0.0, float(Sz - 1), Tz, device=device, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(ax_x, ax_y, ax_z, indexing="ij")
    base_vox = torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)   # (1, N, 3)

    pts_rot_mm = base_vox * sp.unsqueeze(1)                          # (B, N, 3)
    shifted = pts_rot_mm - c.unsqueeze(1) - t.unsqueeze(1)           # (B, N, 3)
    pts_src_mm = torch.bmm(shifted, R) + c.unsqueeze(1)              # (B, N, 3)
    u_src = pts_src_mm / sp.unsqueeze(1)

    denom = torch.tensor([Sx - 1.0, Sy - 1.0, Sz - 1.0], device=device, dtype=torch.float32)
    norm_xyz = 2.0 * (u_src / denom.view(1, 1, 3)) - 1.0
    grid_zyx = norm_xyz[..., [2, 1, 0]].reshape(B, Tx, Ty, Tz, 3)

    return F.grid_sample(
        vols_f32,
        grid_zyx,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
