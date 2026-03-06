"""
ETC-Gate — Triple-Check Routing.

Gate equation (Eq. gate_mah):
  g_i = softmax_i [ h_φ(x)_i · S_i^{Mah}(x) · (1 - u_i(x)) · T̄_i(x) ]

Final prediction (Eq. final):
  ŷ(x_j) = Σ_i g_i · T_i(x_j) · ŷ_i(x_j)
            ──────────────────────────────────
            Σ_i g_i · T_i(x_j)

where T_i(x_j) is the full spatial trust map (pixel-level modulation).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ETCGate(nn.Module):
    """
    Parameters
    ----------
    n_experts : int  Number of expert sub-networks N.
    in_ch     : int  Feature channels from encoder (for raw logit h_φ).
    """

    def __init__(self, n_experts: int, in_ch: int):
        super().__init__()
        self.N = n_experts
        # Learned raw logit: global average pool → linear → N scalars
        self.h_phi = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, n_experts, bias=True),
        )

    def compute_weights(self,
                        h       : torch.Tensor,    # (B, C, H, W) pooling input
                        S_mah   : torch.Tensor,    # (B, N) Mahalanobis score per expert
                        one_minus_u: torch.Tensor, # (B, N) evidence score per expert
                        T_bar   : torch.Tensor,    # (B, N) mean topology score per expert
                        ) -> torch.Tensor:
        """
        Compute routing weights g_i.

        Returns
        -------
        g : (B, N)  softmax routing weights
        """
        # Raw learned logit: (B, N)
        raw = self.h_phi(h)                              # (B, N)

        # Multiplicative modulation: AND-gate
        # Any one factor → 0 annihilates the expert's weight
        modulated = raw * S_mah * one_minus_u * T_bar   # (B, N)

        g = F.softmax(modulated, dim=1)                  # (B, N)
        return g

    @staticmethod
    def aggregate(g        : torch.Tensor,   # (B, N)
                  T_maps   : torch.Tensor,   # (B, N, 1, H, W) spatial trust maps
                  seg_preds: torch.Tensor,   # (B, N, K, H, W) expert seg predictions
                  ) -> torch.Tensor:
        """
        Spatially-modulated final prediction (Eq. final).

        ŷ(x_j) = Σ_i g_i · T_i(x_j) · ŷ_i(x_j)
                 ─────────────────────────────────
                 Σ_i g_i · T_i(x_j)

        Parameters
        ----------
        g         : (B, N)
        T_maps    : (B, N, 1, H, W)   spatial trust maps
        seg_preds : (B, N, K, H, W)   expert softmax probabilities

        Returns
        -------
        y_hat : (B, K, H, W)  final fused prediction
        """
        # Reshape g to (B, N, 1, 1, 1) for broadcasting
        g_w = g.view(*g.shape, 1, 1, 1)              # (B, N, 1, 1, 1)

        # Pixel-wise weights: g_i · T_i(x_j)
        weights = g_w * T_maps                        # (B, N, 1, H, W)

        # Weighted sum of expert predictions
        # (B, N, 1, H, W) * (B, N, K, H, W) → broadcast over K
        numerator   = (weights * seg_preds).sum(dim=1)   # (B, K, H, W)
        denominator = weights.sum(dim=1)                  # (B, 1, H, W)

        y_hat = numerator / (denominator + 1e-8)          # (B, K, H, W)
        return y_hat


# ---------------------------------------------------------------------------
# Composite quality score  Q_i  (for Memory Bank update gating)
# ---------------------------------------------------------------------------

def composite_quality(S_mah      : torch.Tensor,   # (B,) or (B, N)
                      one_minus_u: torch.Tensor,
                      T_bar      : torch.Tensor,
                      ) -> torch.Tensor:
    """
    Q_i = S_i^{Mah} · (1 - u_i) · T̄_i  ∈ [0,1]

    Used as the gate criterion for online Memory Bank updates and
    uncertainty-triggered review flags.
    """
    return (S_mah * one_minus_u * T_bar).clamp(0.0, 1.0)
