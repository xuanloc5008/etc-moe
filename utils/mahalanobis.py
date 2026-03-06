"""
Mahalanobis Distance Gate Signal  S_i^{Mah}.

Replaces cosine similarity in the ETC-Gate to detect statistically
anomalous feature codes that lie off the training distribution manifold
but are angularly aligned with a valid prototype (smooth contrast shift).

S_i^{Mah}(x) = exp( -½ (z_i - μ_{c*})ᵀ Σ⁻¹ (z_i - μ_{c*}) ) ∈ (0,1]

Implementation
--------------
1. `fit(z_list, c_list)` — called once after training to compute μ_c, Σ.
2. `score(z, c_star)`    — called at each forward pass to compute S_i^{Mah}.
3. `save / load`         — persist statistics to disk.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class MahalanobisScorer(nn.Module):
    """
    Parameters
    ----------
    dim       : int    Latent code dimension d (default 128).
    n_classes : int    Number of segmentation classes K.
    eta       : float  Covariance regularisation (default 1e-4).
    tied      : bool   Use tied (shared) covariance across classes (default True).
                       More stable when K*d >> N_train.
    """

    def __init__(self,
                 dim       : int   = 128,
                 n_classes : int   = 4,
                 eta       : float = 1e-4,
                 tied      : bool  = True):
        super().__init__()
        self.dim       = dim
        self.K         = n_classes
        self.eta       = eta
        self.tied      = tied
        self._fitted   = False

        # Stored statistics (registered as buffers so they move with .to(device))
        # Class-conditional means: (K, d)
        self.register_buffer('mu',      torch.zeros(n_classes, dim))
        # Inverse covariance: (d, d) — tied across classes
        self.register_buffer('sigma_inv', torch.eye(dim))

    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit(self, z_list: list, c_list: list):
        """
        Compute class-conditional statistics from training embeddings.

        Parameters
        ----------
        z_list : list of (N_i, d) tensors  — latent codes per class
        c_list : list of int                — class labels (0..K-1)
        """
        d   = self.dim
        device = self.mu.device

        # Class-conditional means
        class_z = {c: [] for c in range(self.K)}
        for z, c in zip(z_list, c_list):
            if isinstance(c, torch.Tensor):
                c = int(c.item())
            class_z[c].append(z)

        for c in range(self.K):
            if len(class_z[c]) > 0:
                zc = torch.cat(class_z[c], dim=0).to(device)   # (N_c, d)
                self.mu[c] = zc.mean(dim=0)

        # Tied covariance: Σ = (1/K) Σ_c Cov_c
        Sigma = torch.zeros(d, d, device=device)
        for c in range(self.K):
            if len(class_z[c]) > 0:
                zc   = torch.cat(class_z[c], dim=0).to(device)
                diff = zc - self.mu[c].unsqueeze(0)             # (N_c, d)
                Sigma += (diff.T @ diff) / max(len(zc) - 1, 1)

        if not self.tied:
            pass   # per-class covariance would go here
        else:
            Sigma /= self.K

        # Regularise and invert
        Sigma += self.eta * torch.eye(d, device=device)
        self.sigma_inv = torch.linalg.inv(Sigma)
        self._fitted   = True

    # ------------------------------------------------------------------
    def forward(self,
                z      : torch.Tensor,   # (B, d)  latent codes
                c_star : torch.Tensor,   # (B,)    predicted class (argmax)
               ) -> torch.Tensor:
        """
        Compute S_i^{Mah} for a batch.

        Returns
        -------
        S_mah : (B,) ∈ (0, 1]
        """
        if not self._fitted:
            # Not yet fitted — return neutral score of 1.0 (no suppression)
            return z.new_ones(z.shape[0])

        B   = z.shape[0]
        mu  = self.mu[c_star]                    # (B, d)
        diff = z - mu                            # (B, d)

        # Mahalanobis distance² = diff · Σ⁻¹ · diffᵀ  (per sample)
        # Efficient: (diff @ Σ⁻¹) · diff  element-wise, summed over d
        mah_sq = (diff @ self.sigma_inv * diff).sum(dim=1)  # (B,)

        # Map to (0,1]: S = exp(-½ · mah²)
        S_mah  = torch.exp(-0.5 * mah_sq)       # (B,) ∈ (0,1]

        return S_mah.clamp(min=1e-6, max=1.0)

    # ------------------------------------------------------------------
    def save(self, path: str):
        torch.save({'mu': self.mu,
                    'sigma_inv': self.sigma_inv,
                    'fitted': self._fitted}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location='cpu')
        self.mu        = ckpt['mu']
        self.sigma_inv = ckpt['sigma_inv']
        self._fitted   = ckpt['fitted']
