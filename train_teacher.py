"""
Phase 0 — Offline Teacher Pre-training.

Usage
-----
python train_teacher.py --config configs/acdc.yaml

Steps
-----
1. Load precomputed trust maps from trust_maps/ directory.
   (These must be generated first via scripts/precompute_topology.py)
2. Train TopologyTeacher T_θ to predict T*(x_j) from segmentation probability maps.
3. Save checkpoint used by Phase 2 of main training.
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from models.teacher   import TopologyTeacher, TeacherLoss
from data.datasets    import ACDCDataset, MMsDataset


# ---------------------------------------------------------------------------
# One-hot encoding helper
# ---------------------------------------------------------------------------
def to_one_hot(label: torch.Tensor, K: int) -> torch.Tensor:
    """label: (B,H,W) int64  →  (B,K,H,W) float32"""
    B, H, W = label.shape
    oh = torch.zeros(B, K, H, W, device=label.device, dtype=torch.float32)
    oh.scatter_(1, label.unsqueeze(1), 1.0)
    return oh


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_teacher(cfg: dict):
    device = torch.device(
        f"cuda:{cfg['hardware']['gpus'][0]}"
        if torch.cuda.is_available() else 'cpu'
    )

    # ── Dataset ──────────────────────────────────────────────────────────
    dset = cfg['data']['dataset']
    trust_maps = cfg['data'].get('trust_maps', None)

    if dset == 'acdc':
        train_ds = ACDCDataset(cfg['data']['root'], split='train',
                               size=cfg['data']['image_size'],
                               augment=True, trust_maps=trust_maps)
        val_ds   = ACDCDataset(cfg['data']['root'], split='val',
                               size=cfg['data']['image_size'],
                               trust_maps=trust_maps)
    else:
        train_ds = MMsDataset(cfg['data']['root'], split='train',
                              size=cfg['data']['image_size'],
                              augment=True, trust_maps=trust_maps)
        val_ds   = MMsDataset(cfg['data']['root'], split='test',
                              size=cfg['data']['image_size'],
                              trust_maps=trust_maps)

    # Filter to samples that have trust maps
    train_ds.samples = [s for s in train_ds.samples
                        if _has_trust_map(s, trust_maps, cfg['data']['image_size'])]
    val_ds.samples   = [s for s in val_ds.samples
                        if _has_trust_map(s, trust_maps, cfg['data']['image_size'])]

    print(f"Teacher training samples: {len(train_ds)}, val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg['teacher']['batch_size'],
                              shuffle=True,
                              num_workers=cfg['data']['num_workers'],
                              pin_memory=cfg['data']['pin_memory'])
    val_loader   = DataLoader(val_ds,   batch_size=cfg['teacher']['batch_size'],
                              shuffle=False,
                              num_workers=cfg['data']['num_workers'])

    # ── Model ────────────────────────────────────────────────────────────
    K   = cfg['data']['n_classes']
    tcfg = cfg['teacher']
    model = TopologyTeacher(in_ch=K,
                             base_ch=tcfg['base_ch'],
                             df=tcfg['df']).to(device)

    # Multi-GPU
    if len(cfg['hardware']['gpus']) > 1 and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model,
                                device_ids=cfg['hardware']['gpus'])

    criterion = TeacherLoss()
    optimiser = torch.optim.AdamW(model.parameters(),
                                   lr=tcfg['lr'],
                                   weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=tcfg['epochs'])

    # AMP scaler
    scaler = (torch.cuda.amp.GradScaler()
              if cfg['hardware']['mixed_precision'] and torch.cuda.is_available()
              else None)

    ckpt_dir = Path(cfg['checkpoint']['dir'])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val  = float('inf')

    # ── Training ─────────────────────────────────────────────────────────
    for epoch in range(1, tcfg['epochs'] + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            image    = batch['image'].to(device)         # (B,1,H,W)
            label    = batch['label'].to(device)         # (B,H,W)
            trust_gt = batch.get('trust_map', None)

            if trust_gt is None:
                continue
            trust_gt = trust_gt.to(device)               # (B,1,H,W)

            # Convert label to soft seg probabilities (one-hot as proxy)
            seg_prob = to_one_hot(label, K).float()      # (B,K,H,W)

            optimiser.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    T_pred, _ = model(seg_prob)
                    loss = criterion(T_pred, trust_gt)
                scaler.scale(loss).backward()
                scaler.step(optimiser)
                scaler.update()
            else:
                T_pred, _ = model(seg_prob)
                loss = criterion(T_pred, trust_gt)
                loss.backward()
                optimiser.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / max(len(train_loader), 1)

        # ── Validation ───────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                trust_gt = batch.get('trust_map', None)
                if trust_gt is None:
                    continue
                label    = batch['label'].to(device)
                trust_gt = trust_gt.to(device)
                seg_prob = to_one_hot(label, K).float()
                T_pred, _ = model(seg_prob)
                val_loss += criterion(T_pred, trust_gt).item()

        val_loss /= max(len(val_loader), 1)
        print(f"[Teacher] Epoch {epoch:3d}/{tcfg['epochs']}  "
              f"train_loss={avg_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            save_model = (model.module if hasattr(model, 'module') else model)
            torch.save(save_model.state_dict(), tcfg['checkpoint'])
            print(f"  ✓ Saved best teacher → {tcfg['checkpoint']}")

    print(f"\nTeacher training complete. Best val_loss={best_val:.4f}")
    print(f"Checkpoint: {tcfg['checkpoint']}")


def _has_trust_map(sample: dict, trust_root: str, size: int) -> bool:
    """Check whether a precomputed trust map exists for this sample."""
    if trust_root is None:
        return False
    tp = Path(trust_root)
    # Try ACDC naming
    name = sample.get('patient', sample.get('name', ''))
    z    = sample.get('slice_z', 0)
    frame= sample.get('frame', 0)
    p1 = tp / f"{name}_frame{frame:02d}_z{z}_trust.npy"
    p2 = tp / f"{name}_z{z}_trust.npy"
    return p1.exists() or p2.exists()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Phase 0: Teacher Pre-training')
    p.add_argument('--config', type=str, default='configs/acdc.yaml')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg['hardware']['seed'])
    train_teacher(cfg)
