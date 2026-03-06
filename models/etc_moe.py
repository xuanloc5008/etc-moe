"""
ETC-MoE  —  Full model assembly.

Architecture
------------
N expert sub-networks, each containing:
  ├── UNet encoder-decoder  (independent weights per expert)
  ├── Branch 1: EvidentialHead    → alpha, p_hat, u, y_hat
  ├── Branch 2: ContrastiveProjector → z
  └── Branch 3: SpatialScorerStudent → T_i, F_S, T_bar

Shared:
  ├── MemoryBank     (shared across all experts)
  ├── MahalanobisScorer
  └── ETCGate

Forward pass returns a dict of all intermediate outputs needed for
loss computation, evaluation, and gate analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unet               import UNet
from models.branch1_evidential  import EvidentialHead
from models.branch2_projector   import ContrastiveProjector, domain_similarity_score
from models.branch3_scorer      import SpatialScorerStudent
from models.gate                import ETCGate, composite_quality
from utils.memory_bank          import MemoryBank
from utils.mahalanobis          import MahalanobisScorer


class ETCMoE(nn.Module):
    """
    Parameters
    ----------
    n_experts   : int   Number of expert sub-networks (default 3).
    in_ch       : int   Input image channels (1 for grey-scale MRI).
    K           : int   Segmentation classes.
    base_ch     : int   U-Net base channel width.
    proj_d      : int   Projector output dimension d.
    bank_size   : int   Memory Bank capacity M.
    df          : int   KD feature dimension (must match Teacher).
    """

    def __init__(self,
                 n_experts : int = 3,
                 in_ch     : int = 1,
                 K         : int = 4,
                 base_ch   : int = 32,
                 proj_d    : int = 128,
                 bank_size : int = 4096,
                 df        : int = 128):
        super().__init__()

        self.N       = n_experts
        self.K       = K
        self.base_ch = base_ch

        # ── Per-expert modules ────────────────────────────────────────────
        self.encoders   = nn.ModuleList([
            UNet(in_ch=in_ch, out_ch=K, base_ch=base_ch)
            for _ in range(n_experts)
        ])
        self.evidential = nn.ModuleList([
            EvidentialHead(in_ch=base_ch, K=K)
            for _ in range(n_experts)
        ])
        self.projectors = nn.ModuleList([
            ContrastiveProjector(in_ch=base_ch, proj_d=proj_d)
            for _ in range(n_experts)
        ])
        self.scorers    = nn.ModuleList([
            SpatialScorerStudent(in_ch=base_ch, df=df)
            for _ in range(n_experts)
        ])

        # ── Shared modules ────────────────────────────────────────────────
        self.bank   = MemoryBank(size=bank_size, dim=proj_d)
        self.maha   = MahalanobisScorer(dim=proj_d, n_classes=K)
        self.gate   = ETCGate(n_experts=n_experts, in_ch=base_ch)

    # ------------------------------------------------------------------
    def forward(self,
                x        : torch.Tensor,           # (B, 1, H, W)
                T_teacher: torch.Tensor = None,    # (B, 1, H, W) trust map from Teacher
                F_teacher: torch.Tensor = None,    # (B, df, H, W) Teacher features
                phase    : int = 1,                # training phase {1,2,3}
               ) -> dict:
        """
        Parameters
        ----------
        x          : input image batch
        T_teacher  : Teacher trust map target (required in phase 2+)
        F_teacher  : Teacher feature map (required in phase 2+)
        phase      : controls which outputs are computed
                     1 = only Branch 1 active
                     2 = Branches 1+2+3 active, Gate frozen
                     3 = all active, Gate trainable

        Returns
        -------
        out : dict with keys:
              'y_hat'       (B, K, H, W)  final fused prediction
              'alpha'       list of N × (B, K, H, W)
              'p_hat'       list of N × (B, K, H, W)
              'u'           list of N × (B,)
              'z'           list of N × (B, d)       [phase 2+]
              'T_i'         list of N × (B, 1, H, W) [phase 2+]
              'T_bar'       list of N × (B,)          [phase 2+]
              'F_S'         list of N × (B, df, H, W) [phase 2+]
              'S_mah'       (B, N)                    [phase 2+]
              'g'           (B, N)                    [phase 3]
              'seg_preds'   (B, N, K, H, W)
        """
        B, _, H, W = x.shape

        alpha_list  = []
        p_hat_list  = []
        u_list      = []
        z_list      = []
        T_i_list    = []
        T_bar_list  = []
        F_S_list    = []
        h_list      = []      # feature maps for gate h_phi
        y_hat_list  = []      # per-expert softmax predictions

        for i in range(self.N):
            # ── Branch 1 ────────────────────────────────────────────────
            _, h, _ = self.encoders[i](x)               # (B, base_ch, H, W)
            alpha, p_hat, u, y_hat_i = self.evidential[i](h)

            alpha_list.append(alpha)
            p_hat_list.append(p_hat)
            u_list.append(u)
            h_list.append(h)
            y_hat_list.append(p_hat)   # use soft probabilities for fusion

            # ── Branch 2 & 3 (phase 2+) ─────────────────────────────────
            if phase >= 2:
                z = self.projectors[i](h)               # (B, d)
                T_i, F_S, T_bar = self.scorers[i](h)

                z_list.append(z)
                T_i_list.append(T_i)
                T_bar_list.append(T_bar)
                F_S_list.append(F_S)
            else:
                z_list.append(None)
                T_i_list.append(torch.ones(B, 1, H, W, device=x.device))
                T_bar_list.append(torch.ones(B, device=x.device))
                F_S_list.append(None)

        # ── Gate signals ─────────────────────────────────────────────────
        # Mahalanobis scores: (B, N)
        S_mah_list = []
        for i in range(self.N):
            if phase >= 2 and z_list[i] is not None:
                c_star = p_hat_list[i].mean(dim=[2,3]).argmax(dim=1)  # (B,)
                s = self.maha(z_list[i], c_star)
            else:
                s = torch.ones(B, device=x.device)
            S_mah_list.append(s)

        S_mah_t    = torch.stack(S_mah_list,  dim=1)   # (B, N)
        u_t        = torch.stack(u_list,       dim=1)   # (B, N)
        T_bar_t    = torch.stack(T_bar_list,  dim=1)   # (B, N)
        one_min_u  = (1.0 - u_t).clamp(min=0.0)        # (B, N)

        # Use first expert's h for the gate's raw logit h_phi
        h_for_gate = h_list[0]

        if phase >= 3:
            g = self.gate.compute_weights(h_for_gate,
                                          S_mah_t,
                                          one_min_u,
                                          T_bar_t)       # (B, N)
        else:
            # Gate frozen during phases 1 and 2 — uniform routing
            g = torch.ones(B, self.N, device=x.device) / self.N

        # ── Final spatially-modulated prediction ─────────────────────────
        T_maps    = torch.stack(T_i_list,  dim=1)       # (B, N, 1, H, W)
        seg_preds = torch.stack(y_hat_list, dim=1)      # (B, N, K, H, W)

        y_hat = ETCGate.aggregate(g, T_maps, seg_preds) # (B, K, H, W)

        return {
            'y_hat'     : y_hat,
            'alpha'     : alpha_list,
            'p_hat'     : p_hat_list,
            'u'         : u_list,
            'z'         : z_list,
            'T_i'       : T_i_list,
            'T_bar'     : T_bar_list,
            'F_S'       : F_S_list,
            'S_mah'     : S_mah_t,
            'g'         : g,
            'seg_preds' : seg_preds,
            'one_min_u' : one_min_u,
            'T_bar_t'   : T_bar_t,
        }

    # ------------------------------------------------------------------
    def freeze_branches(self, branch_ids: list):
        """Freeze specific component groups. branch_ids: subset of [1,2,3,'gate']"""
        for bid in branch_ids:
            if bid == 1:
                params = list(self.evidential.parameters()) + \
                         list(self.encoders.parameters())
            elif bid == 2:
                params = list(self.projectors.parameters())
            elif bid == 3:
                params = list(self.scorers.parameters())
            elif bid == 'gate':
                params = list(self.gate.parameters())
            else:
                continue
            for p in params:
                p.requires_grad_(False)

    def unfreeze_branches(self, branch_ids: list):
        """Unfreeze specific component groups."""
        for bid in branch_ids:
            if bid == 1:
                params = list(self.evidential.parameters()) + \
                         list(self.encoders.parameters())
            elif bid == 2:
                params = list(self.projectors.parameters())
            elif bid == 3:
                params = list(self.scorers.parameters())
            elif bid == 'gate':
                params = list(self.gate.parameters())
            else:
                continue
            for p in params:
                p.requires_grad_(True)
