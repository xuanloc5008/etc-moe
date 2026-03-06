"""
Branch 2 — Contrastive Projector  +  Topo-NCE Loss.

Architecture
------------
GAP(h_i)  →  W1(C→256) + ReLU  →  W2(256→128)  →  z_i ∈ R^128

The domain similarity score S_i = cosine(z_i, z⁺_nearest) ∈ [0,1]
is computed here and returned for the ETC-Gate.

Topo-NCE
--------
L_TC = -log  exp(sim(z_i, z⁺)/κ)
             ──────────────────────────────────────────────────────────
             exp(sim(z_i, z⁺)/κ) + Σ_m I_TDA(z_m⁻)·exp(sim(z_i,z_m⁻)/κ)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.memory_bank import MemoryBank


class ContrastiveProjector(nn.Module):
    """
    Two-layer MLP projector.

    Parameters
    ----------
    in_ch     : int   Feature channels from shared encoder (base_ch).
    hidden_d  : int   Hidden layer dimension d' (default 256).
    proj_d    : int   Output latent code dimension d (default 128).
    """

    def __init__(self, in_ch: int, hidden_d: int = 256, proj_d: int = 128):
        super().__init__()
        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.mlp  = nn.Sequential(
            nn.Linear(in_ch, hidden_d),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_d, proj_d),
        )
        self.proj_d = proj_d

    def forward(self, h: torch.Tensor):
        """
        Parameters
        ----------
        h : (B, C, H, W)

        Returns
        -------
        z : (B, proj_d)  L2-normalised latent code
        """
        x = self.gap(h).flatten(1)   # (B, C)
        z = self.mlp(x)              # (B, d)
        z = F.normalize(z, dim=1)    # unit sphere
        return z


# ---------------------------------------------------------------------------
# Domain similarity score  S_i
# ---------------------------------------------------------------------------

def domain_similarity_score(z: torch.Tensor,
                             bank: MemoryBank,
                             ) -> torch.Tensor:
    """
    Cosine similarity to the nearest valid Memory Bank prototype.

    Parameters
    ----------
    z    : (B, d)  current latent codes (already L2-normalised)
    bank : MemoryBank

    Returns
    -------
    S_i : (B,) ∈ [0,1]
    """
    _, sim = bank.nearest_positive(z)   # (B,)
    return sim                          # already clipped to [0,1] in MemoryBank


# ---------------------------------------------------------------------------
# Topo-NCE Loss  L_TC
# ---------------------------------------------------------------------------

class TopoNCELoss(nn.Module):
    """
    Topology-aware contrastive loss.

    Negative set = Memory Bank blacklist  (I_TDA = 1 entries only).
    Falls back gracefully when the blacklist is empty (returns 0.0).

    Parameters
    ----------
    temperature : float  κ (default 0.1)
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.kappa = temperature

    def forward(self,
                z_query   : torch.Tensor,   # (B, d) query codes
                z_pos     : torch.Tensor,   # (B, d) nearest positive prototype
                bank      : MemoryBank,
               ) -> torch.Tensor:
        """
        Parameters
        ----------
        z_query : (B, d)  current expert latent codes
        z_pos   : (B, d)  nearest valid prototype (from memory_bank.nearest_positive)
        bank    : MemoryBank

        Returns
        -------
        scalar loss
        """
        # ── Positive similarity ───────────────────────────────────────────
        # sim(z_i, z⁺) / κ  →  (B,)
        pos_sim = (z_query * z_pos).sum(dim=1) / self.kappa   # (B,)
        pos_exp = pos_sim.exp()                                 # (B,)

        # ── Negative similarities ─────────────────────────────────────────
        z_neg   = bank.get_negatives()   # (N⁻, d) or None

        if z_neg is None or z_neg.shape[0] == 0:
            # No negatives yet (early training) — return a positive-pull-only loss
            # L = -log(exp(pos)/(exp(pos)+eps))  ≈  0  when negatives absent
            loss = -pos_sim.mean()
            return loss.clamp(min=0.0)

        # sim(z_i, z_m⁻) for all m  →  (B, N⁻)
        neg_sim = (z_query @ z_neg.T) / self.kappa   # (B, N⁻)
        neg_exp = neg_sim.exp().sum(dim=1)            # (B,)

        # ── InfoNCE log-ratio ─────────────────────────────────────────────
        # L = -log[ exp(pos) / (exp(pos) + Σ exp(neg)) ]
        denom = pos_exp + neg_exp           # (B,)
        loss  = -torch.log(pos_exp / (denom + 1e-8))   # (B,)

        return loss.mean()
