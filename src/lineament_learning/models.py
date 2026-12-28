"""
Modern PyTorch Architectures for Dense Lineament Segmentation & Strike Estimation.

Key improvements over legacy 2018 RotateNet & broken TF UNet:
1. True dense HxW segmentation (LineamentResUNet) — ~100x faster than 45x45 sliding-window
   classification and captures long-range crustal fault continuity.
2. Explicit F.interpolate size alignment on every decoder skip connection — NEVER crashes
   on odd spatial dimensions (like window_size=45) unlike legacy TF UNet.
3. Squeeze-and-Excitation (SE) channel attention + multi-scale dilated bottleneck (ASPP-lite)
   to adaptively weight magnetics/gravity/DEM derivatives and bridge linear structures.
4. Continuous axial orientation head predicting (cos 2*theta, sin 2*theta), eliminating the
   6 brittle discrete angle models from RotateLearning.py and the 0/180 deg wrap discontinuity.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for multi-layer geophysical stacks."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResSEBlock(nn.Module):
    """Residual conv block with GroupNorm/BatchNorm, SiLU, Dropout2d, and SE attention."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0, dilation: int = 1):
        super().__init__()
        groups = min(8, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.se = SEBlock(out_ch)
        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.shortcut(x))


class DilatedContextBottleneck(nn.Module):
    """Multi-scale dilated context module (ASPP-lite) for long-range linear fault continuity."""

    def __init__(self, channels: int):
        super().__init__()
        branch_ch = max(16, channels // 4)
        self.b1 = nn.Sequential(nn.Conv2d(channels, branch_ch, 1, bias=False), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(channels, branch_ch, 3, padding=2, dilation=2, bias=False), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(channels, branch_ch, 3, padding=4, dilation=4, bias=False), nn.SiLU(inplace=True))
        self.b4 = nn.Sequential(nn.Conv2d(channels, branch_ch, 3, padding=6, dilation=6, bias=False), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * 4, channels, 1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return x + self.fuse(feats)


class LineamentResUNet(nn.Module):
    """
    Dense Multi-Task Residual Attention U-Net for Geophysical Lineament Mapping.

    Inputs:
        x: (B, C_in, H, W) normalized geophysical layers + structural derivatives + valid mask
    Outputs dict:
        - 'logits': (B, 1, H, W) raw lineament segmentation logits (use sigmoid for probabilities)
        - 'orientation': (B, 2, H, W) unit-normalized axial strike field (cos 2*theta, sin 2*theta)
                         when predict_orientation=True
    """

    def __init__(
        self,
        in_channels: int = 8,
        base_channels: int = 32,
        dropout: float = 0.1,
        predict_orientation: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.predict_orientation = predict_orientation

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        # Encoder
        self.enc1 = ResSEBlock(in_channels, c1, dropout=dropout * 0.5)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResSEBlock(c1, c2, dropout=dropout * 0.5)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResSEBlock(c2, c3, dropout=dropout)
        self.pool3 = nn.MaxPool2d(2)

        # Multi-scale bottleneck
        self.bottleneck = nn.Sequential(
            ResSEBlock(c3, c4, dropout=dropout),
            DilatedContextBottleneck(c4),
        )

        # Decoder (uses explicit size-matched F.interpolate so odd H/W never fail)
        self.dec3 = ResSEBlock(c4 + c3, c3, dropout=dropout * 0.5)
        self.dec2 = ResSEBlock(c3 + c2, c2, dropout=dropout * 0.5)
        self.dec1 = ResSEBlock(c2 + c1, c1, dropout=0.0)

        # Output heads (kept in linear logit space for AMP stability)
        self.seg_head = nn.Conv2d(c1, 1, kernel_size=1)
        if predict_orientation:
            self.orient_head = nn.Sequential(
                nn.Conv2d(c1, c1 // 2, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c1 // 2, 2, kernel_size=1),
            )
        else:
            self.orient_head = None

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out: Dict[str, torch.Tensor] = {"logits": self.seg_head(d1)}
        if self.orient_head is not None:
            raw_vec = self.orient_head(d1)
            out["orientation"] = F.normalize(raw_vec, dim=1, eps=1e-6)
        return out


class RotateNetTorch(nn.Module):
    """Clean PyTorch port of Amin Aghaee's original patch classifier for benchmarking."""

    def __init__(self, in_channels: int = 8, window_size: int = 45, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=0),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        flat_dim = 8 * (window_size - 2) * (window_size - 2)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 300),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(300, 300),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(300, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.conv(x))
