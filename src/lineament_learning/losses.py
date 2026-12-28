"""
Topology-Preserving Loss Functions for Sparse 1D Geological Lineament Detection.

Addresses the severe class imbalance (0.5%-3% fault pixels) and thin-line fragmentation
that breaks standard binary cross-entropy:
- Masked Binary Focal Loss (focuses gradients on hard boundary/fault pixels)
- Masked Soft Tversky / Dice Loss (controls false-negative vs false-positive tradeoff)
- Soft-clDice Loss (Shit et al. CVPR 2021 — differentiable morphological skeletonization
  that explicitly preserves 1D fault continuity & topology)
- Masked Axial Strike-Orientation Loss on (cos 2*theta, sin 2*theta)
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Differentiable morphological skeletonization for 1D linear structures."""
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftCLDiceLoss(nn.Module):
    """Differentiable Centerline Dice (clDice) loss preserving 1D lineament topology."""

    def __init__(self, iters: int = 3, smooth: float = 1.0):
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        tgts = targets.float()
        if valid_mask is not None:
            m = valid_mask.float()
            probs = probs * m
            tgts = tgts * m

        skel_pred = soft_skeletonize(probs, self.iters)
        skel_true = soft_skeletonize(tgts, self.iters)

        tprec = (torch.sum(skel_pred * tgts) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_true * probs) + self.smooth) / (torch.sum(skel_true) + self.smooth)
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens + 1e-8)
        return 1.0 - cl_dice


class MaskedFocalTverskyLoss(nn.Module):
    """Combines masked Focal BCE + soft Tversky loss for sparse lineament masks."""

    def __init__(
        self,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits_f = logits.float()
        tgts = targets.float()
        probs = torch.sigmoid(logits_f)

        bce = F.binary_cross_entropy_with_logits(logits_f, tgts, reduction="none")
        pt = probs * tgts + (1.0 - probs) * (1.0 - tgts)
        alpha_t = self.focal_alpha * tgts + (1.0 - self.focal_alpha) * (1.0 - tgts)
        focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.focal_gamma) * bce

        if valid_mask is not None:
            m = valid_mask.float()
            focal_loss = (focal * m).sum() / m.sum().clamp(min=1.0)
            p_m = probs * m
            t_m = tgts * m
        else:
            focal_loss = focal.mean()
            p_m, t_m = probs, tgts

        tp = (p_m * t_m).sum()
        fp = (p_m * (1.0 - t_m)).sum()
        fn = ((1.0 - p_m) * t_m).sum()
        tversky = (tp + self.smooth) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.smooth)
        return focal_loss, 1.0 - tversky


class LineamentMultiTaskLoss(nn.Module):
    """
    Joint multi-task loss for LineamentResUNet:
        L = w_focal * Focal + w_tversky * Tversky + w_cldice * SoftCLDice + w_orient * AxialOrient
    """

    def __init__(
        self,
        w_focal: float = 1.0,
        w_tversky: float = 1.0,
        w_cldice: float = 0.5,
        w_orient: float = 0.3,
        cldice_iters: int = 3,
    ):
        super().__init__()
        self.w_focal = w_focal
        self.w_tversky = w_tversky
        self.w_cldice = w_cldice
        self.w_orient = w_orient
        self.focal_tversky = MaskedFocalTverskyLoss()
        self.cldice = SoftCLDiceLoss(iters=cldice_iters)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_mask: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        target_orient_rad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"]
        l_focal, l_tversky = self.focal_tversky(logits, target_mask, valid_mask)
        l_cl = self.cldice(logits, target_mask, valid_mask) if self.w_cldice > 0 else logits.new_tensor(0.0)

        total = self.w_focal * l_focal + self.w_tversky * l_tversky + self.w_cldice * l_cl

        l_orient = logits.new_tensor(0.0)
        if (
            self.w_orient > 0
            and "orientation" in outputs
            and target_orient_rad is not None
        ):
            pred_vec = outputs["orientation"].float()  # (B, 2, H, W) unit vector
            # Axial target vector (cos 2*theta, sin 2*theta) -> 180-deg periodic!
            t2 = 2.0 * target_orient_rad.float()
            tgt_vec = torch.cat([torch.cos(t2), torch.sin(t2)], dim=1)
            pos_mask = target_mask.float() > 0.5
            if valid_mask is not None:
                pos_mask = pos_mask & (valid_mask > 0.5)
            if pos_mask.any():
                cos_sim = (pred_vec * tgt_vec).sum(dim=1, keepdim=True)  # in [-1, 1]
                l_orient = (1.0 - cos_sim[pos_mask]).mean()
                total = total + self.w_orient * l_orient

        components = {
            "total": float(total.detach().item()),
            "focal": float(l_focal.detach().item()),
            "tversky": float(l_tversky.detach().item()),
            "cldice": float(l_cl.detach().item()),
            "orient": float(l_orient.detach().item()),
        }
        return total, components
