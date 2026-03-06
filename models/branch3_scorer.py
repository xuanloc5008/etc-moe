"""
Branch 3 — Spatial Trust Map  (Student Scorer)  +  Three-Level KD Loss.

Student architecture
--------------------
h_i ∈ R^{C×H×W}
  → W_τ^(1): 3×3 conv (C → K2=64) + ReLU  → F^S ∈ R^{64×H×W}
  → W_τ^(2): 3×3 conv (64 → 1)    + σ     → T_i ∈ [0,1]^{H×W}

Intermediate feature map F^S is exposed for Level-2 KD alignment.

Three-level KD loss
-------------------
L_KD = α·L_resp  +  β·L_feat  +  γ·L_rel
         (1.0)          (0.5)         (0.5)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Student Scorer
# ---------------------------------------------------------------------------

class SpatialScorerStudent(nn.Module):
    """
    Lightweight two-layer convolutional topology trust head.

    Parameters
    ----------
    in_ch   : int  Feature channels C from shared encoder.
    mid_ch  : int  Intermediate channels K2 (default 64).
    df      : int  Feature dim for KD alignment (default 128 to match Teacher).
    """

    def __init__(self, in_ch: int, mid_ch: int = 64, df: int = 128):
        super().__init__()
        self.conv1  = nn.Conv2d(in_ch,  mid_ch, 3, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(mid_ch)
        self.conv2  = nn.Conv2d(mid_ch, 1,      3, padding=1, bias=True)

        # 1×1 adaptor  φ: K2 → df  (for Level-2 KD feature alignment)
        self.adaptor = nn.Conv2d(mid_ch, df, 1, bias=False)

        self.mid_ch = mid_ch
        self.df     = df

    def forward(self, h: torch.Tensor):
        """
        Parameters
        ----------
        h : (B, C, H, W)

        Returns
        -------
        T_i   : (B, 1, H, W)  spatial trust map ∈ [0,1]
        F_S   : (B, df, H, W) adapted intermediate features for KD
        T_bar : (B,)          spatial mean trust score for gate routing
        """
        # First layer: 3×3 conv + BN + ReLU
        feat = F.relu(self.bn1(self.conv1(h)))    # (B, K2, H, W)  = F^S (pre-adaptor)

        # Adapted features for KD Level 2
        F_S  = self.adaptor(feat)                  # (B, df, H, W)

        # Second layer: 3×3 conv + sigmoid → trust map
        logit = self.conv2(feat)                   # (B, 1,  H, W)
        T_i   = torch.sigmoid(logit)               # (B, 1,  H, W)

        # Spatial mean for gate routing  T̄_i = (1/HW)·Σ_j T_i(x_j)
        T_bar = T_i.mean(dim=[1, 2, 3])            # (B,)

        return T_i, F_S, T_bar


# ---------------------------------------------------------------------------
# Three-Level KD Loss
# ---------------------------------------------------------------------------

class KDLoss(nn.Module):
    """
    Three-level Knowledge Distillation loss.

    Level 1 — Response  : pixel-wise MSE between T_i and T*_i
    Level 2 — Feature   : Frobenius alignment of adapted F^S and F^T
    Level 3 — Relational: pairwise distance preservation via Huber loss

    Parameters
    ----------
    alpha, beta, gamma : float  Loss weights (1.0, 0.5, 0.5 by default).
    """

    def __init__(self,
                 alpha: float = 1.0,
                 beta:  float = 0.5,
                 gamma: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma

    def forward(self,
                T_i   : torch.Tensor,   # (B, 1, H, W)  Student trust map
                T_star: torch.Tensor,   # (B, 1, H, W)  Teacher target trust map
                F_S   : torch.Tensor,   # (B, df, H, W) adapted Student features
                F_T   : torch.Tensor,   # (B, df, H, W) frozen Teacher features
               ) -> torch.Tensor:

        L_resp = self._response_loss(T_i, T_star)
        L_feat = self._feature_loss(F_S, F_T)
        L_rel  = self._relational_loss(F_S, F_T)

        return (self.alpha * L_resp
                + self.beta  * L_feat
                + self.gamma * L_rel)

    # -- Level 1 --------------------------------------------------------
    @staticmethod
    def _response_loss(T_i: torch.Tensor,
                       T_star: torch.Tensor) -> torch.Tensor:
        """
        Pixel-wise MSE normalised by B·H·W.
        L_resp = (1/BHW) Σ_i Σ_j (T_i(x_j) - T*_i(x_j))²
        """
        return F.mse_loss(T_i, T_star, reduction='mean')

    # -- Level 2 --------------------------------------------------------
    @staticmethod
    def _feature_loss(F_S: torch.Tensor,
                      F_T: torch.Tensor) -> torch.Tensor:
        """
        Frobenius norm alignment:
        L_feat = (1/B) Σ_i ‖F^S_i - F^T_i‖_F²

        Frobenius norm² of a (df,H,W) tensor = sum of squared elements.
        """
        diff = F_S - F_T                                  # (B, df, H, W)
        # Frobenius² per sample, then average over batch
        return diff.pow(2).sum(dim=[1, 2, 3]).mean()

    # -- Level 3 --------------------------------------------------------
    @staticmethod
    def _relational_loss(F_S: torch.Tensor,
                         F_T: torch.Tensor,
                         delta: float = 1.0) -> torch.Tensor:
        """
        Pairwise relational Huber loss.

        For each pair (i, j) in the batch:
          ℓ( ‖F^S_i - F^S_j‖_F / μ^S,  ‖F^T_i - F^T_j‖_F / μ^T )

        where μ^(·) is the mean pairwise Frobenius distance (scale normalisation).
        delta controls the Huber threshold.
        """
        B = F_S.shape[0]
        if B < 2:
            return F_S.new_zeros(1).squeeze()

        # Flatten spatial dims: (B, df*H*W)
        fS = F_S.flatten(1)    # (B, df*H*W)
        fT = F_T.flatten(1)    # (B, df*H*W)

        # Pairwise Frobenius distances via broadcasted subtraction
        # (B, B) upper-triangle only for efficiency
        dS = torch.cdist(fS, fS, p=2)   # (B, B)
        dT = torch.cdist(fT, fT, p=2)   # (B, B)

        # Upper-triangle indices (excluding diagonal)
        idx = torch.triu_indices(B, B, offset=1)
        dS_pairs = dS[idx[0], idx[1]]   # (N_pairs,)
        dT_pairs = dT[idx[0], idx[1]]   # (N_pairs,)

        # Scale-invariant normalisation
        mu_S = dS_pairs.mean().clamp(min=1e-8)
        mu_T = dT_pairs.mean().clamp(min=1e-8)

        ratio_S = dS_pairs / mu_S   # (N_pairs,)
        ratio_T = dT_pairs / mu_T   # (N_pairs,)

        # Huber loss between normalised ratios
        return F.huber_loss(ratio_S, ratio_T, delta=delta, reduction='mean')
