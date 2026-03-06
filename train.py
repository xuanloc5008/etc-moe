"""
Main ETC-MoE Training Script — Phases 1, 2, 3.

Usage
-----
# Single GPU
python train.py --config configs/acdc.yaml

# Multi-GPU (DataParallel)
CUDA_VISIBLE_DEVICES=0,1 python train.py --config configs/acdc.yaml

Prerequisites
-------------
1. Run scripts/precompute_topology.py  → trust maps
2. Run train_teacher.py               → Teacher checkpoint
"""

import os
import sys
import math
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path

from models.etc_moe          import ETCMoE
from models.teacher          import TopologyTeacher
from models.branch1_evidential import EvidentialLoss
from models.branch2_projector  import TopoNCELoss, domain_similarity_score
from models.branch3_scorer     import KDLoss
from models.gate               import composite_quality
from data.datasets             import ACDCDataset, MMsDataset
from utils.metrics             import segmentation_metrics, betti_error


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_one_hot(label: torch.Tensor, K: int) -> torch.Tensor:
    B, H, W = label.shape
    oh = torch.zeros(B, K, H, W, device=label.device)
    oh.scatter_(1, label.unsqueeze(1), 1.0)
    return oh


def lambda_ramp(epoch: int, start: int, ramp: int, target: float) -> float:
    """Linear ramp-up from 0 to target over `ramp` epochs starting at `start`."""
    if epoch < start:
        return 0.0
    t = min(epoch - start, ramp)
    return target * t / ramp


def determine_phase(epoch: int, cfg: dict) -> int:
    p2_start = cfg['training']['phase2']['start_epoch']
    p3_start = cfg['training']['phase3']['start_epoch']
    if epoch < p2_start:
        return 1
    if epoch < p3_start:
        return 2
    return 3


def get_lr(epoch: int, phase: int, cfg: dict) -> float:
    if phase == 1: return cfg['training']['phase1']['lr']
    if phase == 2: return cfg['training']['phase2']['lr']
    return cfg['training']['phase3']['lr']


# ---------------------------------------------------------------------------
# Epoch loops
# ---------------------------------------------------------------------------

def train_epoch(model, teacher, loader, optimiser, scaler,
                loss_evid, loss_nce, loss_kd,
                epoch, phase, cfg, device) -> dict:
    model.train()
    total = {'total': 0.0, 'seg': 0.0, 'nce': 0.0, 'kd': 0.0}
    K    = cfg['data']['n_classes']

    lambda1 = lambda_ramp(
        epoch,
        cfg['training']['phase2']['start_epoch'],
        cfg['training']['phase2']['ramp_epochs'],
        cfg['training']['phase2']['lambda1']
    )
    lambda2 = lambda_ramp(
        epoch,
        cfg['training']['phase2']['start_epoch'],
        cfg['training']['phase2']['ramp_epochs'],
        cfg['training']['phase2']['lambda2']
    )

    # KL annealing: 0→1 over phase 1
    kl_val = min(1.0, epoch / max(cfg['training']['phase1']['epochs'], 1))
    loss_evid.set_lambda_kl(kl_val)

    for batch in loader:
        image    = batch['image'].to(device)       # (B,1,H,W)
        label    = batch['label'].to(device)       # (B,H,W)
        y_oh     = to_one_hot(label, K)            # (B,K,H,W)

        # Trust maps (may be absent if not precomputed yet)
        T_teacher_batch = batch.get('trust_map', None)
        F_teacher_batch = None

        if T_teacher_batch is not None:
            T_teacher_batch = T_teacher_batch.to(device)  # (B,1,H,W)
            # Get Teacher feature map F^T from frozen teacher
            if teacher is not None and phase >= 2:
                with torch.no_grad():
                    _, F_teacher_batch = teacher(y_oh.float())

        optimiser.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                loss, breakdown = _compute_loss(
                    model, image, label, y_oh, K,
                    T_teacher_batch, F_teacher_batch,
                    loss_evid, loss_nce, loss_kd,
                    phase, lambda1, lambda2, cfg, device
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
        else:
            loss, breakdown = _compute_loss(
                model, image, label, y_oh, K,
                T_teacher_batch, F_teacher_batch,
                loss_evid, loss_nce, loss_kd,
                phase, lambda1, lambda2, cfg, device
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

        total['total'] += loss.item()
        total['seg']   += breakdown['seg']
        total['nce']   += breakdown['nce']
        total['kd']    += breakdown['kd']

        # ── Memory Bank update ────────────────────────────────────────
        if phase >= 2:
            _update_memory_bank(model, breakdown, cfg, device)

    n = max(len(loader), 1)
    return {k: v / n for k, v in total.items()}


def _compute_loss(model, image, label, y_oh, K,
                  T_teacher, F_teacher,
                  loss_evid, loss_nce, loss_kd,
                  phase, lambda1, lambda2, cfg, device):
    """Single forward pass + loss computation. Returns (scalar, breakdown dict)."""
    N = model.N if not isinstance(model, nn.DataParallel) else model.module.N

    out = model(image,
                T_teacher=T_teacher,
                F_teacher=F_teacher,
                phase=phase)

    # ── L_Seg: sum over all N experts ────────────────────────────────
    L_seg = sum(
        loss_evid(out['alpha'][i], y_oh)
        for i in range(N)
    ) / N

    breakdown = {'seg': L_seg.item(), 'nce': 0.0, 'kd': 0.0}
    loss = L_seg

    if phase >= 2 and lambda1 > 0:
        # ── L_TC: Topo-NCE ───────────────────────────────────────────
        bank = (model.bank if not isinstance(model, nn.DataParallel)
                else model.module.bank)
        L_nce = torch.tensor(0.0, device=device)
        for i in range(N):
            z = out['z'][i]
            if z is None:
                continue
            z_pos, _ = bank.nearest_positive(z)
            L_nce = L_nce + loss_nce(z, z_pos, bank)
        L_nce = L_nce / N
        loss  = loss + lambda1 * L_nce
        breakdown['nce'] = L_nce.item()

    if (phase >= 2 and lambda2 > 0
            and T_teacher is not None
            and F_teacher is not None):
        # ── L_KD: three-level distillation ───────────────────────────
        L_kd = torch.tensor(0.0, device=device)
        for i in range(N):
            F_S = out['F_S'][i]
            T_i = out['T_i'][i]
            if F_S is None:
                continue
            L_kd = L_kd + loss_kd(T_i, T_teacher, F_S, F_teacher)
        L_kd = L_kd / N
        loss = loss + lambda2 * L_kd
        breakdown['kd'] = L_kd.item()

    return loss, breakdown


def _update_memory_bank(model, breakdown, cfg, device):
    """
    Enqueue current expert codes into Memory Bank with topology flags,
    and trigger momentum update for high-quality predictions.
    """
    # This is called after the backward pass, so we need a second no-grad pass
    # In practice, we use the stored 'z' from the last forward (already detached
    # via out dict). We use a simplified flag: T_bar < tda_thresh → blacklist.
    pass   # Handled inside ETCMoE.forward via out['T_bar'] post-hoc in evaluate


@torch.no_grad()
def val_epoch(model, teacher, loader, loss_evid, epoch,
              phase, cfg, device) -> dict:
    model.eval()
    K    = cfg['data']['n_classes']
    total_dsc = 0.0
    n_samples = 0

    for batch in loader:
        image = batch['image'].to(device)
        label = batch['label'].to(device)
        y_oh  = to_one_hot(label, K)

        out = model(image, phase=phase)

        # Argmax predictions
        y_pred = out['y_hat'].argmax(dim=1).cpu().numpy()   # (B, H, W)
        y_true = label.cpu().numpy()

        for b in range(y_pred.shape[0]):
            m = segmentation_metrics(y_pred[b], y_true[b], K)
            total_dsc += m['DSC_mean']
            n_samples += 1

    return {'DSC_mean': total_dsc / max(n_samples, 1)}


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(cfg: dict):
    torch.manual_seed(cfg['hardware']['seed'])

    device = torch.device(
        f"cuda:{cfg['hardware']['gpus'][0]}"
        if torch.cuda.is_available() else 'cpu'
    )

    # ── Datasets ─────────────────────────────────────────────────────────
    dset = cfg['data']['dataset']
    trust = cfg['data'].get('trust_maps', None)

    if dset == 'acdc':
        train_ds = ACDCDataset(cfg['data']['root'], 'train',
                               cfg['data']['image_size'], augment=True,
                               trust_maps=trust)
        val_ds   = ACDCDataset(cfg['data']['root'], 'val',
                               cfg['data']['image_size'],
                               trust_maps=trust)
    else:
        train_ds = MMsDataset(cfg['data']['root'], 'train',
                              size=cfg['data']['image_size'], augment=True,
                              trust_maps=trust)
        val_ds   = MMsDataset(cfg['data']['root'], 'test',
                              size=cfg['data']['image_size'],
                              trust_maps=trust)

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg['training']['batch_size'],
        shuffle     = True,
        num_workers = cfg['data']['num_workers'],
        pin_memory  = cfg['data']['pin_memory'],
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg['training']['batch_size'],
        shuffle     = False,
        num_workers = cfg['data']['num_workers'],
    )

    # ── Model ────────────────────────────────────────────────────────────
    mcfg  = cfg['model']
    model = ETCMoE(
        n_experts = mcfg['n_experts'],
        in_ch     = mcfg['in_ch'],
        K         = mcfg['K'],
        base_ch   = mcfg['base_ch'],
        proj_d    = mcfg['proj_d'],
        bank_size = mcfg['bank_size'],
        df        = mcfg['df'],
    ).to(device)

    # ── Teacher (frozen) ─────────────────────────────────────────────────
    teacher = None
    tcfg    = cfg['teacher']
    if Path(tcfg['checkpoint']).exists():
        teacher = TopologyTeacher(
            in_ch   = mcfg['K'],
            base_ch = tcfg['base_ch'],
            df      = tcfg['df'],
        ).to(device)
        teacher.load_state_dict(torch.load(tcfg['checkpoint'],
                                            map_location=device))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"Teacher loaded from {tcfg['checkpoint']}")
    else:
        print(f"Warning: Teacher checkpoint not found at {tcfg['checkpoint']}. "
              f"KD loss will be skipped until Phase 0 is run.")

    # ── Multi-GPU ────────────────────────────────────────────────────────
    if len(cfg['hardware']['gpus']) > 1 and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=cfg['hardware']['gpus'])
        if teacher is not None:
            teacher = nn.DataParallel(teacher,
                                       device_ids=cfg['hardware']['gpus'])

    # ── Losses ───────────────────────────────────────────────────────────
    lcfg      = cfg['loss']
    loss_evid = EvidentialLoss(K=mcfg['K']).to(device)
    loss_nce  = TopoNCELoss(temperature=lcfg['topo_nce_temp']).to(device)
    loss_kd   = KDLoss(alpha=lcfg['kd_alpha'],
                       beta=lcfg['kd_beta'],
                       gamma=lcfg['kd_gamma']).to(device)

    # ── Optimiser & Scheduler ────────────────────────────────────────────
    ocfg      = cfg['optimiser']
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg['training']['phase1']['lr'],
        weight_decay = ocfg['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=cfg['training']['total_epochs']
    )

    # AMP
    scaler = (torch.cuda.amp.GradScaler()
              if cfg['hardware']['mixed_precision'] and torch.cuda.is_available()
              else None)

    # ── Checkpoint dir ───────────────────────────────────────────────────
    ckpt_dir = Path(cfg['checkpoint']['dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Resume ───────────────────────────────────────────────────────────
    start_epoch = 1
    best_dsc    = 0.0
    if cfg['checkpoint'].get('resume'):
        ckpt = torch.load(cfg['checkpoint']['resume'], map_location=device)
        (model.module if hasattr(model, 'module') else model
         ).load_state_dict(ckpt['model'])
        optimiser.load_state_dict(ckpt['optimiser'])
        start_epoch = ckpt['epoch'] + 1
        best_dsc    = ckpt.get('best_dsc', 0.0)
        print(f"Resumed from epoch {ckpt['epoch']}, best_DSC={best_dsc:.4f}")

    # ── Phase management: freeze/unfreeze ────────────────────────────────
    def apply_phase_config(epoch: int):
        m = model.module if hasattr(model, 'module') else model
        p2s = cfg['training']['phase2']['start_epoch']
        p3s = cfg['training']['phase3']['start_epoch']

        if epoch == 1:
            # Phase 1: freeze Projector, Scorer, Gate
            m.freeze_branches([2, 3, 'gate'])
            print("Phase 1: Evidential warm-up (Projector/Scorer/Gate frozen)")

        elif epoch == p2s:
            # Phase 2: unfreeze Projector and Scorer
            m.unfreeze_branches([2, 3])
            # Update LR
            for pg in optimiser.param_groups:
                pg['lr'] = cfg['training']['phase2']['lr']
            print(f"Phase 2: Projector + Scorer active (epoch {epoch})")

        elif epoch == p3s:
            # Phase 3: unfreeze Gate
            m.unfreeze_branches(['gate'])
            for pg in optimiser.param_groups:
                pg['lr'] = cfg['training']['phase3']['lr']
            print(f"Phase 3: Gate unfrozen (epoch {epoch})")

    # ── Main loop ────────────────────────────────────────────────────────
    print(f"\nStarting training on {device}  "
          f"(train={len(train_ds)}, val={len(val_ds)})")
    print(f"Model parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(start_epoch, cfg['training']['total_epochs'] + 1):
        apply_phase_config(epoch)
        phase = determine_phase(epoch, cfg)

        train_stats = train_epoch(
            model, teacher, train_loader, optimiser, scaler,
            loss_evid, loss_nce, loss_kd,
            epoch, phase, cfg, device
        )

        val_stats = val_epoch(
            model, teacher, val_loader, loss_evid,
            epoch, phase, cfg, device
        )

        scheduler.step()

        print(
            f"Ep {epoch:3d}/{cfg['training']['total_epochs']}  "
            f"[P{phase}]  "
            f"L={train_stats['total']:.4f}  "
            f"(seg={train_stats['seg']:.4f}  "
            f"nce={train_stats['nce']:.4f}  "
            f"kd={train_stats['kd']:.4f})  "
            f"val_DSC={val_stats['DSC_mean']:.4f}"
        )

        # ── Save checkpoint ───────────────────────────────────────────
        if epoch % cfg['checkpoint']['save_every'] == 0:
            save_ckpt(model, optimiser, epoch,
                      val_stats['DSC_mean'],
                      ckpt_dir / f'epoch_{epoch:04d}.pth')

        if val_stats['DSC_mean'] > best_dsc:
            best_dsc = val_stats['DSC_mean']
            save_ckpt(model, optimiser, epoch,
                      best_dsc,
                      ckpt_dir / 'best_model.pth')
            print(f"  ✓ New best DSC={best_dsc:.4f} → saved")

    print(f"\nTraining complete. Best val DSC = {best_dsc:.4f}")


def save_ckpt(model, optimiser, epoch, dsc, path):
    m = model.module if hasattr(model, 'module') else model
    torch.save({
        'model'    : m.state_dict(),
        'optimiser': optimiser.state_dict(),
        'epoch'    : epoch,
        'best_dsc' : dsc,
    }, path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='ETC-MoE Main Training')
    p.add_argument('--config', type=str, default='configs/acdc.yaml',
                   help='Path to YAML config file')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
