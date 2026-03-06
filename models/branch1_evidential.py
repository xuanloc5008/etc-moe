"""
Branch 1 — Evidential Head.

Takes the shared feature map h_i ∈ R^{C×H×W} and produces:
  alpha  : Dirichlet concentration parameters (B, K, H, W), all > 1
  p_hat  : expected class probabilities        (B, K, H, W)
  u      : per-image vacuity scalar            (B,)
  y_hat  : hard segmentation mask              (B, H, W)  (argmax)
"""

import torch
import torch.nn as nn


class EvidentialHead(nn.Module):
    """
    1×1 conv  →  Softplus + 1  →  Dirichlet α parameters.

    Parameters
    ----------
    in_ch : int   Feature channels from the shared encoder (= base_ch).
    K     : int   Number of segmentation classes.
    """

    def __init__(self, in_ch: int, K: int = 4):
        super().__init__()
        self.K = K
        # 1×1 conv projects C feature channels → K logit channels
        self.conv = nn.Conv2d(in_ch, K, kernel_size=1, bias=True)

    def forward(self, h: torch.Tensor):
        """
        Parameters
        ----------
        h : (B, C, H, W)  shared feature map from U-Net decoder

        Returns
        -------
        alpha  : (B, K, H, W)  Dirichlet concentrations, all > 1
        p_hat  : (B, K, H, W)  expected class probabilities
        u      : (B,)          image-level vacuity ∈ (0, 1]
        y_hat  : (B, H, W)     argmax segmentation mask
        """
        # Step 1 — project to K channels and apply Softplus + 1
        # Softplus ensures positivity; +1 ensures α > 1 (Dirichlet prior interior)
        logits = self.conv(h)                        # (B, K, H, W)
        alpha  = torch.nn.functional.softplus(logits) + 1.0   # (B, K, H, W), > 1

        # Step 2 — expected class probability = Dirichlet mean
        # p_hat_c = α_c / S,  S = Σ_c α_c  (total evidence)
        S      = alpha.sum(dim=1, keepdim=True)      # (B, 1, H, W)
        p_hat  = alpha / S                           # (B, K, H, W)

        # Step 3 — image-level vacuity
        # u_i = K / mean_spatial(S)
        # Spatially average concentrations first (matching proposal Eq. u_i)
        alpha_bar = alpha.mean(dim=[2, 3])           # (B, K)  spatially averaged
        S_bar     = alpha_bar.sum(dim=1)             # (B,)    total averaged evidence
        u         = self.K / S_bar                  # (B,)    ∈ (0, 1]
        u         = u.clamp(max=1.0)

        # Step 4 — hard mask
        y_hat = p_hat.argmax(dim=1)                  # (B, H, W)

        return alpha, p_hat, u, y_hat


# ---------------------------------------------------------------------------
# Evidential Segmentation Loss  L_Seg
# ---------------------------------------------------------------------------

class EvidentialLoss(nn.Module):
    """
    Expected MSE under Dirichlet + KL evidence-suppression regulariser.

    L_Seg = Σ_j Σ_c [ (y_jc - p_hat_ic)²  +  Var[p_hat_ic] ]
          + λ_KL · KL[ Dir(α̃_i) || Dir(1) ]

    where α̃_i zeroes out evidence for the correct class
    (forces network to not accumulate wrong-class evidence).
    """

    def __init__(self, K: int = 4, lambda_kl: float = 0.0):
        super().__init__()
        self.K         = K
        self.lambda_kl = lambda_kl   # annealed externally via set_lambda_kl()

    def set_lambda_kl(self, val: float):
        self.lambda_kl = val

    def forward(self,
                alpha : torch.Tensor,   # (B, K, H, W)
                y_oh  : torch.Tensor,   # (B, K, H, W) one-hot ground truth
               ) -> torch.Tensor:
        """
        Parameters
        ----------
        alpha : Dirichlet concentrations, > 1
        y_oh  : one-hot ground truth labels, float

        Returns
        -------
        scalar loss
        """
        K = self.K
        B = alpha.shape[0]

        S     = alpha.sum(dim=1, keepdim=True)       # (B,1,H,W)
        p_hat = alpha / S                            # (B,K,H,W)

        # ── (A) Expected MSE ──────────────────────────────────────────────
        # Term (Ia-left): squared prediction error
        sq_err = (y_oh - p_hat).pow(2)               # (B,K,H,W)

        # Term (Ia-right): Dirichlet variance = p(1-p)/(S+1)
        var    = (p_hat * (1.0 - p_hat)) / (S + 1.0) # (B,K,H,W)

        mse = (sq_err + var).sum(dim=1).mean()        # scalar

        # ── (B) KL evidence-suppression regulariser ───────────────────────
        # Vacated Dirichlet: zero out evidence for the GT class
        # α̃_ic = 1  if c == y_j  else  α_ic
        alpha_tilde = 1.0 + (1.0 - y_oh) * (alpha - 1.0)  # (B,K,H,W)

        kl = self._kl_dirichlet_uniform(alpha_tilde)  # scalar

        return mse + self.lambda_kl * kl

    @staticmethod
    def _kl_dirichlet_uniform(alpha: torch.Tensor) -> torch.Tensor:
        """
        KL[ Dir(alpha) || Dir(1) ]  summed over classes, averaged over batch+space.
        Closed form:
          KL = lgamma(S) - Σ lgamma(α_c) - lgamma(K)
             + Σ (α_c - 1)·[ψ(α_c) - ψ(S)]
        where ψ is the digamma function and S = Σ α_c.
        """
        K   = alpha.shape[1]
        S   = alpha.sum(dim=1, keepdim=True)

        kl  = (torch.lgamma(S)
               - torch.lgamma(alpha).sum(dim=1, keepdim=True)
               - torch.lgamma(torch.tensor(float(K), device=alpha.device))
               + ((alpha - 1.0) *
                  (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1, keepdim=True))

        return kl.mean()
