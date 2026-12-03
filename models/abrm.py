"""
Shared Anchor Ball Regression Model (ABRM) prediction head,detector wrapper,
multi-radius anchor-ball target generator, composite OHNM loss, and
physical-mm coordinate decoder.

Reused identically across all backbones:
  - PResidualUNet3D (3D CNN)
  - UNETR & SwinUNETR (MONAI 3D Vision Transformers)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Shared Anchor-Ball Head and Detector Wrapper
# ---------------------------------------------------------------------------
class ABRMHead(nn.Module):
    """
    Converts a 3D backbone feature map (B, in_channels, Gx, Gy, Gz)
    into multi-radius anchor-ball offsets and landmark presence logits.
    """

    def __init__(
            self,
            in_channels: int,
            num_landmarks: int = 14,
            anchor_radii: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
    ):
        super().__init__()
        self.num_landmarks = int(num_landmarks)
        self.anchor_radii = tuple(float(r) for r in anchor_radii)
        self.num_radii = len(self.anchor_radii)

        out_channels = self.num_radii * (3 + self.num_landmarks)
        self.head = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(in_channels, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=True),
        )

        # Initialize classification bias near -3.0 so initial sigmoid probs ~0.05
        # preventing huge initial background BCE spikes before OHNM warms up.
        with torch.no_grad():
            final_conv: nn.Conv3d = self.head[-1]  # type: ignore[assignment]
            nn.init.zeros_(final_conv.bias)
            for l_idx in range(self.num_radii):
                cls_start = l_idx * (3 + self.num_landmarks) + 3
                cls_end = cls_start + self.num_landmarks
                final_conv.bias[cls_start:cls_end].fill_(-3.0)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: (B, C, Gx, Gy, Gz) feature map from any 3D backbone
        Returns:
            pred_offsets: (B, L, 3, Gx, Gy, Gz) normalized 3D offset predictions
            pred_logits:  (B, L, K, Gx, Gy, Gz) raw landmark presence logits
        """
        raw = self.head(features)
        B, _, Gx, Gy, Gz = raw.shape
        reshaped = raw.view(B, self.num_radii, 3 + self.num_landmarks, Gx, Gy, Gz)
        pred_offsets = reshaped[:, :, :3, ...]
        pred_logits = reshaped[:, :, 3:, ...]
        return pred_offsets, pred_logits


class ABRMDetector(nn.Module):
    """
    Unified detector pairing any stride-4 3D backbone with the shared ABRMHead.
    """

    def __init__(
            self,
            backbone: nn.Module,
            num_landmarks: int = 14,
            anchor_radii: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
    ):
        super().__init__()
        if not hasattr(backbone, "out_channels"):
            raise AttributeError("Backbone must define an `out_channels` integer attribute.")
        self.backbone = backbone
        self.head = ABRMHead(
            in_channels=int(backbone.out_channels),
            num_landmarks=num_landmarks,
            anchor_radii=anchor_radii,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.head(features)


# ---------------------------------------------------------------------------
# Vectorized Multi-Radius Anchor-Ball Target Generator & Composite Loss
# ---------------------------------------------------------------------------
@dataclass
class ABRMLossOutput:
    total_loss: torch.Tensor
    j_reg: torch.Tensor
    j_cl1_pos: torch.Tensor
    j_cl2_ohnm: torch.Tensor
    j_cl3_bg: torch.Tensor
    num_pos_anchors: int


class ABRMTargetAndLoss(nn.Module):
    """
    Generates multi-radius 3D anchor-ball ground-truth targets on the fly
    and computes the composite ABRM loss while strictly masking invalid
    (missing-tooth) landmarks.

    Composite Loss:
        J_total = lambda_reg * J_reg
                + J_cl^(1)
                + lambda_hn * J_cl^(2)
                + lambda_res * J_cl^(3)
    """

    def __init__(
            self,
            anchor_radii: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
            grid_stride: int = 4,
            hard_neg_k: int = 256,
            lambda_reg: float = 1.0,
            lambda_hn: float = 0.2,
            lambda_res: float = 0.001,
    ):
        super().__init__()
        self.anchor_radii = tuple(float(r) for r in anchor_radii)
        self.num_radii = len(self.anchor_radii)
        self.grid_stride = float(grid_stride)
        self.hard_neg_k = int(hard_neg_k)
        self.lambda_reg = float(lambda_reg)
        self.lambda_hn = float(lambda_hn)
        self.lambda_res = float(lambda_res)

    @torch.no_grad()
    def build_targets(
            self,
            landmarks_128_vox: torch.Tensor,
            valid_mask: torch.Tensor,
            grid_shape: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            landmarks_128_vox: (B, K, 3) ground-truth coordinates in [0, 127]
            valid_mask:        (B, K) bool mask (True = present tooth, False = missing sentinel)
            grid_shape:        (Gx, Gy, Gz), e.g., (32, 32, 32)

        Returns:
            pos_cls_target: (B, L, K, Gx, Gy, Gz) float32 binary mask of positive cells
            pos_reg_mask:   (B, L, Gx, Gy, Gz) bool mask where at least 1 valid landmark is active
            target_offsets: (B, L, 3, Gx, Gy, Gz) float32 normalized offset (lm_grid - cell_center) / r_l
        """
        device = landmarks_128_vox.device
        B, K, _ = landmarks_128_vox.shape
        Gx, Gy, Gz = grid_shape

        # Cell centers in 128^3 voxel space: (i + 0.5) * stride, or in grid units: (i + 0.5)
        gx = torch.arange(Gx, device=device, dtype=torch.float32) + 0.5
        gy = torch.arange(Gy, device=device, dtype=torch.float32) + 0.5
        gz = torch.arange(Gz, device=device, dtype=torch.float32) + 0.5
        cx, cy, cz = torch.meshgrid(gx, gy, gz, indexing="ij")
        # cell_centers: (1, 1, Gx, Gy, Gz, 3) in grid units [0.5 .. 31.5]
        cell_centers = torch.stack([cx, cy, cz], dim=-1).view(1, 1, Gx, Gy, Gz, 3)

        # Convert landmarks from 128^3 voxel coordinates to 32^3 grid units
        lm_grid = (landmarks_128_vox.float() / self.grid_stride).view(B, K, 1, 1, 1, 3)

        # Vector from cell center to landmark: (B, K, Gx, Gy, Gz, 3)
        delta = lm_grid - cell_centers
        dist = torch.linalg.norm(delta, dim=-1)  # (B, K, Gx, Gy, Gz)

        # Mask out invalid (missing) landmarks by setting distance to +inf
        invalid_expanded = (~valid_mask).view(B, K, 1, 1, 1)
        dist = dist.masked_fill(invalid_expanded, float("inf"))

        pos_cls_list = []
        pos_reg_list = []
        target_off_list = []

        # Nearest valid landmark per cell for unambiguous offset assignment
        min_dist, nearest_k = torch.min(dist, dim=1)  # (B, Gx, Gy, Gz)
        gather_idx = nearest_k.view(B, 1, Gx, Gy, Gz, 1).expand(B, 1, Gx, Gy, Gz, 3)
        nearest_delta = torch.gather(delta, dim=1, index=gather_idx).squeeze(1)  # (B, Gx, Gy, Gz, 3)

        for r_val in self.anchor_radii:
            # Classification positive: every valid landmark within radius r_val
            pos_cls_r = (dist <= r_val).float()  # (B, K, Gx, Gy, Gz)
            # Regression positive: cells within r_val of at least one valid landmark
            pos_reg_r = min_dist <= r_val  # (B, Gx, Gy, Gz)
            # Normalized offset target in [-1, 1] scale
            norm_off_r = (nearest_delta / r_val).permute(0, 4, 1, 2, 3)  # (B, 3, Gx, Gy, Gz)
            norm_off_r = norm_off_r * pos_reg_r.unsqueeze(1).float()

            pos_cls_list.append(pos_cls_r)
            pos_reg_list.append(pos_reg_r)
            target_off_list.append(norm_off_r)

        pos_cls_target = torch.stack(pos_cls_list, dim=1)     # (B, L, K, Gx, Gy, Gz)
        pos_reg_mask = torch.stack(pos_reg_list, dim=1)       # (B, L, Gx, Gy, Gz)
        target_offsets = torch.stack(target_off_list, dim=1)  # (B, L, 3, Gx, Gy, Gz)
        return pos_cls_target, pos_reg_mask, target_offsets

    def forward(
            self,
            pred_offsets: torch.Tensor,
            pred_logits: torch.Tensor,
            landmarks_128_vox: torch.Tensor,
            valid_mask: torch.Tensor,
    ) -> ABRMLossOutput:
        """
        Computes J_reg + J_cl^(1) + lambda_hn * J_cl^(2) + lambda_res * J_cl^(3).
        """
        B, L, K, Gx, Gy, Gz = pred_logits.shape
        pos_cls_target, pos_reg_mask, target_offsets = self.build_targets(
            landmarks_128_vox=landmarks_128_vox,
            valid_mask=valid_mask,
            grid_shape=(Gx, Gy, Gz),
        )

        # 1. J_reg: Smooth-L1 regression loss on positive anchor cells
        reg_mask_3 = pos_reg_mask.unsqueeze(2).expand_as(pred_offsets)  # (B, L, 3, Gx, Gy, Gz)
        num_reg_elems = reg_mask_3.sum().clamp(min=1)
        reg_diff = F.smooth_l1_loss(pred_offsets, target_offsets, reduction="none", beta=0.25)
        j_reg = (reg_diff * reg_mask_3.float()).sum() / num_reg_elems

        # 2. Classification BCE matrix restricted to valid landmarks only
        valid_k_mask = valid_mask.view(B, 1, K, 1, 1, 1).expand_as(pred_logits)
        bce_all = F.binary_cross_entropy_with_logits(
            pred_logits, pos_cls_target, reduction="none"
        )

        # Positive entries: valid landmark AND inside anchor radius
        pos_mask = valid_k_mask & (pos_cls_target > 0.5)
        # Negative entries: valid landmark AND outside anchor radius
        neg_mask = valid_k_mask & (~pos_mask)

        # J_cl^(1): Positive anchor classification BCE
        num_pos = int(pos_mask.sum().item())
        if num_pos > 0:
            j_cl1_pos = bce_all[pos_mask].mean()
        else:
            j_cl1_pos = pred_logits.sum() * 0.0

        # J_cl^(2) (OHNM top-H hard negatives) & J_cl^(3) (background restriction)
        j_cl2_list = []
        j_cl3_list = []
        for b in range(B):
            neg_losses_b = bce_all[b][neg_mask[b]]
            if neg_losses_b.numel() == 0:
                continue

            # Sort negative losses descending to extract top-H hardest negatives
            k_hard = min(self.hard_neg_k, neg_losses_b.numel())
            hard_vals, _ = torch.topk(neg_losses_b, k=k_hard, largest=True)
            j_cl2_list.append(hard_vals.mean())

            # Background restriction over all negative valid entries
            j_cl3_list.append(neg_losses_b.mean())

        j_cl2_ohnm = torch.stack(j_cl2_list).mean() if j_cl2_list else (pred_logits.sum() * 0.0)
        j_cl3_bg = torch.stack(j_cl3_list).mean() if j_cl3_list else (pred_logits.sum() * 0.0)

        total_loss = (
                self.lambda_reg * j_reg
                + j_cl1_pos
                + self.lambda_hn * j_cl2_ohnm
                + self.lambda_res * j_cl3_bg
        )

        return ABRMLossOutput(
            total_loss=total_loss,
            j_reg=j_reg.detach(),
            j_cl1_pos=j_cl1_pos.detach(),
            j_cl2_ohnm=j_cl2_ohnm.detach(),
            j_cl3_bg=j_cl3_bg.detach(),
            num_pos_anchors=num_pos,
        )


# ---------------------------------------------------------------------------
# Inference Coordinate Decoder (Anchor Votes -> Physical mm Coordinates)
# ---------------------------------------------------------------------------
@torch.no_grad()
def decode_abrm_predictions(
        pred_offsets: torch.Tensor,
        pred_logits: torch.Tensor,
        anchor_radii: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
        grid_stride: int = 4,
        top_m: int = 16,
        spacing_128_mm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Decodes ABRM network outputs into continuous 3D landmark coordinates.

    For each sample b and landmark k:
      1. Flattens all L * Gx * Gy * Gz candidate anchor cells and takes the
         top-M highest sigmoid probabilities p_{b, k, m}.
      2. Reconstructs each candidate's 128^3 voxel position:
             u_128 = (cell_center_grid + pred_offset * r_l) * grid_stride
      3. Computes probability-weighted consensus coordinate across the top-M votes.
      4. Optionally converts to physical mm via `spacing_128_mm`.

    Returns:
        dict with:
          - "pred_128_vox": (B, K, 3) predicted coordinates in 128^3 voxel space
          - "pred_mm":      (B, K, 3) predicted coordinates in physical mm (if spacing given)
          - "confidence":   (B, K) max anchor probability per landmark in [0, 1]
    """
    device = pred_logits.device
    B, L, K, Gx, Gy, Gz = pred_logits.shape
    probs = torch.sigmoid(pred_logits)  # (B, L, K, Gx, Gy, Gz)

    # Grid cell centers: (1, 1, Gx, Gy, Gz, 3)
    gx = torch.arange(Gx, device=device, dtype=torch.float32) + 0.5
    gy = torch.arange(Gy, device=device, dtype=torch.float32) + 0.5
    gz = torch.arange(Gz, device=device, dtype=torch.float32) + 0.5
    cx, cy, cz = torch.meshgrid(gx, gy, gz, indexing="ij")
    centers = torch.stack([cx, cy, cz], dim=-1).view(1, 1, Gx, Gy, Gz, 3)

    radii_t = torch.tensor(anchor_radii, device=device, dtype=torch.float32).view(1, L, 1, 1, 1, 1)

    # Reconstruct candidate coordinates in 128^3 voxel space: (B, L, Gx, Gy, Gz, 3)
    offsets_perm = pred_offsets.permute(0, 1, 3, 4, 5, 2)  # (B, L, Gx, Gy, Gz, 3)
    cand_coords_128 = (centers + offsets_perm * radii_t) * float(grid_stride)

    # Flatten spatial + radius axes -> N_cand = L * Gx * Gy * Gz
    n_cand = L * Gx * Gy * Gz
    cand_coords_flat = cand_coords_128.reshape(B, n_cand, 3)  # (B, N_cand, 3)
    probs_flat = probs.permute(0, 2, 1, 3, 4, 5).reshape(B, K, n_cand)  # (B, K, N_cand)

    m_eff = min(top_m, n_cand)
    top_probs, top_idx = torch.topk(probs_flat, k=m_eff, dim=-1)  # (B, K, M)
    confidence = top_probs[:, :, 0]  # (B, K) highest single-anchor probability

    # Gather top-M candidate 3D coordinates: (B, K, M, 3)
    gather_idx = top_idx.unsqueeze(-1).expand(B, K, m_eff, 3)
    coords_expanded = cand_coords_flat.unsqueeze(1).expand(B, K, n_cand, 3)
    top_coords = torch.gather(coords_expanded, dim=2, index=gather_idx)

    # Probability-weighted vote fusion
    weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    pred_128_vox = (top_coords * weights.unsqueeze(-1)).sum(dim=2)  # (B, K, 3)

    out: dict[str, torch.Tensor] = {
        "pred_128_vox": pred_128_vox,
        "confidence": confidence,
    }
    if spacing_128_mm is not None:
        out["pred_mm"] = pred_128_vox * spacing_128_mm.unsqueeze(1)
    return out
