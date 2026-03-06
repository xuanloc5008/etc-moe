"""
Memory Bank  (MoCo-style FIFO queue).

Stores M=4096 latent codes with per-entry topology flags.
  flag = 0  →  valid prototype  (z⁺ ∈ M⁺)
  flag = 1  →  blacklisted code (z⁻ ∈ M⁻, topologically erroneous)

Operations
----------
enqueue(z, flags)           – add a batch of codes; oldest entries dequeued
get_positives()             – return all z⁺ (flag == 0)
get_negatives()             – return all z⁻ (flag == 1)
nearest_positive(z_query)   – cosine nearest-neighbour in M⁺
momentum_update(z_new, Q)   – online bank update (Section 4.6 Ext. B)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryBank(nn.Module):
    """
    Parameters
    ----------
    size : int   Number of entries M (default 4096).
    dim  : int   Latent code dimension d (default 128).
    """

    def __init__(self, size: int = 4096, dim: int = 128,
                 momentum: float = 0.999, quality_threshold: float = 0.8):
        super().__init__()
        self.size      = size
        self.dim       = dim
        self.momentum  = momentum
        self.theta_Q   = quality_threshold

        # Circular buffer — stored as (size, dim) normalised codes
        self.register_buffer('bank',  torch.randn(size, dim))
        self.register_buffer('flags', torch.zeros(size, dtype=torch.long))  # 0=valid,1=bad
        self.register_buffer('ptr',   torch.zeros(1,    dtype=torch.long))

        # L2-normalise the initial random entries
        self.bank = F.normalize(self.bank, dim=1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def enqueue(self, z: torch.Tensor, flags: torch.Tensor):
        """
        Parameters
        ----------
        z     : (N, d)  batch of latent codes (will be L2-normalised)
        flags : (N,)    topology flags  {0, 1}
        """
        z = F.normalize(z, dim=1)
        N = z.shape[0]
        ptr = int(self.ptr)

        # Wrap-around write
        if ptr + N <= self.size:
            self.bank[ptr:ptr+N]  = z
            self.flags[ptr:ptr+N] = flags
        else:
            tail = self.size - ptr
            self.bank[ptr:]   = z[:tail]
            self.flags[ptr:]  = flags[:tail]
            rest = N - tail
            self.bank[:rest]  = z[tail:]
            self.flags[:rest] = flags[tail:]

        self.ptr[0] = (ptr + N) % self.size

    # ------------------------------------------------------------------
    @torch.no_grad()
    def get_positives(self):
        """Returns (N⁺, d) valid prototypes."""
        mask = (self.flags == 0)
        if mask.sum() == 0:
            # fallback: return all entries to avoid empty tensor errors
            return self.bank
        return self.bank[mask]

    @torch.no_grad()
    def get_negatives(self):
        """Returns (N⁻, d) blacklisted codes."""
        mask = (self.flags == 1)
        if mask.sum() == 0:
            return None
        return self.bank[mask]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def nearest_positive(self, z_query: torch.Tensor) -> torch.Tensor:
        """
        Cosine nearest-neighbour search in M⁺.

        Parameters
        ----------
        z_query : (B, d)

        Returns
        -------
        z_pos : (B, d)  nearest positive prototype for each query
        sim   : (B,)    cosine similarity to nearest prototype
        """
        z_q   = F.normalize(z_query, dim=1)          # (B, d)
        z_pos = self.get_positives()                  # (N⁺, d)

        # Cosine similarity matrix
        sims  = z_q @ z_pos.T                         # (B, N⁺)
        idx   = sims.argmax(dim=1)                    # (B,)
        best  = z_pos[idx]                            # (B, d)
        sim   = sims.gather(1, idx.unsqueeze(1)).squeeze(1)  # (B,)

        return best, sim.clamp(min=0.0)   # clip to [0,1]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def momentum_update(self,
                        z_new  : torch.Tensor,   # (B, d)
                        Q      : torch.Tensor,   # (B,) composite quality score
                       ):
        """
        Online prototype update (Eq. bank_update in proposal).
        Only entries with Q_i > theta_Q update their nearest positive prototype.

        z^(m) ← μ · z^(m)  +  (1-μ) · z_new    if Q_i > θ_Q
        """
        z_new = F.normalize(z_new, dim=1)
        z_pos = self.get_positives()               # (N⁺, d)
        mask  = (Q > self.theta_Q)                 # (B,) bool

        if mask.sum() == 0:
            return

        z_accepted = z_new[mask]                   # (N_acc, d)
        sims   = z_accepted @ z_pos.T              # (N_acc, N⁺)
        idx    = sims.argmax(dim=1)                # (N_acc,) → index in z_pos

        # Map z_pos indices back to full bank indices
        pos_indices = (self.flags == 0).nonzero(as_tuple=True)[0]  # (N⁺,)
        bank_idx    = pos_indices[idx]             # (N_acc,) → bank row indices

        # Momentum update (in-place)
        mu = self.momentum
        self.bank[bank_idx] = (mu * self.bank[bank_idx]
                               + (1 - mu) * z_accepted)
        # Re-normalise updated entries
        self.bank[bank_idx] = F.normalize(self.bank[bank_idx], dim=1)
