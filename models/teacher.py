"""
Teacher Network  T_θ  (Phase 0 — Offline Pre-training).

U-Net-style encoder-decoder trained once offline on (mask → trust-map) pairs
produced by the Gudhi topology engine.

Outputs
-------
T_star : (B, 1, H, W)  predicted spatial trust map ∈ [0,1]
F_T    : (B, df, H, W) penultimate decoder feature map for KD supervision
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unet import UNet, UpBlock, ResBlock, ConvBnRelu


class TopologyTeacher(nn.Module):
    """
    Dedicated teacher U-Net.

    Accepts a segmentation probability map (K channels) as input,
    processes it through a U-Net encoder-decoder, and outputs:
      - a spatial trust map T* ∈ [0,1]^{H×W}
      - a penultimate feature map F^T ∈ R^{df×H×W}

    Parameters
    ----------
    in_ch   : int  Input channels = K (number of segmentation classes).
    base_ch : int  U-Net base channel width.
    df      : int  Output feature dimension (default 128).
    """

    def __init__(self, in_ch: int = 4, base_ch: int = 32, df: int = 128):
        super().__init__()
        b = base_ch
        self.df = df

        # ── Encoder ──────────────────────────────────────────────────────
        self.enc0 = ResBlock(in_ch, b)
        self.enc1 = nn.Sequential(nn.MaxPool2d(2), ResBlock(b,   b*2))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), ResBlock(b*2, b*4))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), ResBlock(b*4, b*8))
        self.bot  = nn.Sequential(nn.MaxPool2d(2), ResBlock(b*8, b*16))

        # ── Decoder ──────────────────────────────────────────────────────
        self.dec3 = UpBlock(b*16, b*8,  b*8)
        self.dec2 = UpBlock(b*8,  b*4,  b*4)
        self.dec1 = UpBlock(b*4,  b*2,  b*2)
        self.dec0 = UpBlock(b*2,  b,    b)

        # Penultimate feature projection → df channels (F^T)
        self.feat_proj = nn.Conv2d(b, df, 1, bias=False)

        # Trust map head
        self.trust_head = nn.Sequential(
            nn.Conv2d(df, 1, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, seg_prob: torch.Tensor):
        """
        Parameters
        ----------
        seg_prob : (B, K, H, W)  softmax segmentation probabilities

        Returns
        -------
        T_star : (B, 1, H, W)   topology trust map target ∈ [0,1]
        F_T    : (B, df, H, W)  penultimate feature map for KD
        """
        s0 = self.enc0(seg_prob)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        bn = self.bot(s3)

        d3 = self.dec3(bn, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        h  = self.dec0(d1, s0)

        F_T    = self.feat_proj(h)         # (B, df, H, W)
        T_star = self.trust_head(F_T)      # (B, 1,  H, W)

        return T_star, F_T


# ---------------------------------------------------------------------------
# Teacher training loss  (pixel-wise BCE + MSE)
# ---------------------------------------------------------------------------

class TeacherLoss(nn.Module):
    """
    Simple pixel-wise MSE between predicted and GT trust maps.
    (GT trust maps come from precomputed Gudhi topology labels.)
    """

    def forward(self, T_pred: torch.Tensor,
                       T_gt:   torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        T_pred : (B, 1, H, W)
        T_gt   : (B, 1, H, W)  ∈ [0,1], from Gudhi pixel-level error density

        Returns
        -------
        scalar loss
        """
        return F.mse_loss(T_pred, T_gt)
