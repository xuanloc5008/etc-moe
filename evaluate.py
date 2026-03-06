"""
ETC-MoE Evaluation Script.

Usage
-----
python evaluate.py --config configs/acdc.yaml \
                   --checkpoint checkpoints/acdc/best_model.pth \
                   --scenario 1

Scenarios
---------
1  In-distribution (ACDC test)
2  Cross-vendor     (M&Ms)
3  Zero-shot OOD    (M&Ms-2)
5  Corruption       (ACDC + synthetic noise)
6  Smooth contrast  (ACDC + contrast shift α)
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from collections import defaultdict

from models.etc_moe  import ETCMoE
from data.datasets   import ACDCDataset, MMsDataset
from utils.metrics   import (
    segmentation_metrics, betti_error, ftvp,
    expected_calibration_error, risk_coverage_curve,
    vacuity_dsc_correlation, ef_mae, bland_altman,
    cohen_kappa_ef, compute_lvef, segmentation_to_volume,
    mahalanobis_threshold_coverage, relative_dsc_drop
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_one_hot(label: torch.Tensor, K: int) -> torch.Tensor:
    B, H, W = label.shape
    oh = torch.zeros(B, K, H, W, device=label.device)
    oh.scatter_(1, label.unsqueeze(1), 1.0)
    return oh


@torch.no_grad()
def run_inference(model, loader, device, K: int) -> list:
    """Run model over loader. Returns list of per-sample result dicts."""
    model.eval()
    results = []

    for batch in loader:
        image = batch['image'].to(device)    # (B,1,H,W)
        label = batch['label'].to(device)    # (B,H,W)

        out = model(image, phase=3)

        B = image.shape[0]
        y_pred  = out['y_hat'].argmax(dim=1).cpu().numpy()   # (B,H,W)
        y_true  = label.cpu().numpy()
        u_vals  = torch.stack(out['u'], dim=1).mean(dim=1).cpu().numpy()  # (B,)
        S_mah   = out['S_mah'].mean(dim=1).cpu().numpy()                  # (B,)
        T_bar   = out['T_bar_t'].mean(dim=1).cpu().numpy()                # (B,)
        g_vals  = out['g'].cpu().numpy()                                   # (B,N)

        for b in range(B):
            r = {
                'pred'    : y_pred[b],
                'gt'      : y_true[b],
                'vacuity' : float(u_vals[b]),
                'S_mah'   : float(S_mah[b]),
                'T_bar'   : float(T_bar[b]),
                'g'       : g_vals[b],
                'vendor'  : batch.get('vendor', ['Unknown']*B)[b] if isinstance(
                    batch.get('vendor', 'Unknown'), (list, tuple)) else
                    batch.get('vendor', 'Unknown'),
                'patient' : batch.get('patient', ['?']*B)[b] if isinstance(
                    batch.get('patient', '?'), (list, tuple)) else
                    batch.get('patient', '?'),
                'phase'   : batch.get('phase', ['?']*B)[b] if isinstance(
                    batch.get('phase', '?'), (list, tuple)) else
                    batch.get('phase', '?'),
            }
            results.append(r)

    return results


# ---------------------------------------------------------------------------
# Per-scenario evaluation
# ---------------------------------------------------------------------------

def evaluate_scenario1(model, cfg, device):
    """Scenario 1: In-distribution baseline (ACDC test)."""
    print("\n=== Scenario 1: In-Distribution (ACDC test) ===")
    ds = ACDCDataset(cfg['data']['root'], 'test',
                     cfg['data']['image_size'])
    loader = DataLoader(ds, batch_size=4, shuffle=False,
                        num_workers=cfg['data']['num_workers'])

    results = run_inference(model, loader, device, cfg['data']['n_classes'])
    aggregate_and_print(results, cfg['data']['n_classes'], label="ACDC test")


def evaluate_scenario2(model, cfg, device):
    """Scenario 2: Cross-vendor generalisation (M&Ms)."""
    print("\n=== Scenario 2: Cross-Vendor (M&Ms) ===")
    K = cfg['data']['n_classes']

    all_results    = []
    vendor_results = defaultdict(list)

    ds = MMsDataset(cfg['data']['root'].replace('ACDC', 'MMs'),
                    split='test', size=cfg['data']['image_size'])
    loader = DataLoader(ds, batch_size=4, shuffle=False,
                        num_workers=cfg['data']['num_workers'])

    results = run_inference(model, loader, device, K)

    for r in results:
        metrics = segmentation_metrics(r['pred'], r['gt'], K)
        be      = betti_error(r['pred'], r['gt'], K)
        r.update(metrics)
        r.update(be)
        all_results.append(r)
        vendor_results[r['vendor']].append(r)

    print(f"Overall DSC_mean: {np.mean([r['DSC_mean'] for r in all_results]):.4f}")
    for v, vr in sorted(vendor_results.items()):
        dsc_v = np.mean([r['DSC_mean'] for r in vr])
        be_v  = np.mean([r['betti_mean'] for r in vr
                          if not np.isnan(r['betti_mean'])])
        print(f"  Vendor {v}: DSC={dsc_v:.4f}  Δβ={be_v:.3f}  (n={len(vr)})")


def evaluate_scenario5(model, cfg, device):
    """Scenario 5: Synthetic corruption robustness."""
    print("\n=== Scenario 5: Synthetic Corruption ===")
    K = cfg['data']['n_classes']
    ds = ACDCDataset(cfg['data']['root'], 'test', cfg['data']['image_size'])

    CORRUPTION_TYPES = {
        'gaussian_noise': [0.05, 0.15, 0.30],
        'intensity_shift': [0.1, 0.3, 0.5],
    }

    for corr_type, severities in CORRUPTION_TYPES.items():
        for sev in severities:
            loader = DataLoader(
                CorruptedDataset(ds, corr_type, sev),
                batch_size=4, shuffle=False,
                num_workers=0,
            )
            results = run_inference(model, loader, device, K)

            all_dsc = []
            all_u   = []
            for r in results:
                m = segmentation_metrics(r['pred'], r['gt'], K)
                all_dsc.append(m['DSC_mean'])
                all_u.append(r['vacuity'])

            # Risk-Coverage analysis
            _, _, aurc = risk_coverage_curve(
                np.array(all_u), 1.0 - np.array(all_dsc)
            )
            rho = vacuity_dsc_correlation(
                np.array(all_u), np.array(all_dsc)
            )
            print(f"  {corr_type} σ={sev:.2f}:  "
                  f"DSC={np.mean(all_dsc):.4f}  "
                  f"u_mean={np.mean(all_u):.3f}  "
                  f"AURC={aurc:.4f}  ρ={rho:.3f}")


def evaluate_scenario6(model, cfg, device):
    """Scenario 6: Smooth contrast shift (Mahalanobis validation)."""
    print("\n=== Scenario 6: Smooth Contrast Shift ===")
    K = cfg['data']['n_classes']
    ds = ACDCDataset(cfg['data']['root'], 'test', cfg['data']['image_size'])

    for alpha in [0.0, 0.2, 0.5, 0.8]:
        loader = DataLoader(
            ContrastShiftDataset(ds, alpha),
            batch_size=4, shuffle=False, num_workers=0,
        )
        results = run_inference(model, loader, device, K)

        all_dsc  = []
        all_mah  = []
        for r in results:
            m = segmentation_metrics(r['pred'], r['gt'], K)
            all_dsc.append(m['DSC_mean'])
            all_mah.append(r['S_mah'])

        # Mahalanobis Threshold Coverage at fixed delta = 0.5
        mtc = mahalanobis_threshold_coverage(np.array(all_mah), delta_M=0.5)
        print(f"  α={alpha:.1f}: DSC={np.mean(all_dsc):.4f}  "
              f"S_mah={np.mean(all_mah):.3f}  MTC={mtc:.3f}")


# ---------------------------------------------------------------------------
# Aggregation and printing
# ---------------------------------------------------------------------------

def aggregate_and_print(results: list, K: int, label: str = ''):
    """Compute all Category I-III metrics and print summary."""
    all_dsc, all_hd, all_asd = [], [], []
    all_betti = []
    all_u     = []
    all_conf  = []
    all_acc   = []

    for r in results:
        m  = segmentation_metrics(r['pred'], r['gt'], K)
        be = betti_error(r['pred'], r['gt'], K)

        all_dsc.append(m['DSC_mean'])
        if not np.isnan(m['HD95_mean']): all_hd.append(m['HD95_mean'])
        if not np.isnan(m['ASD_mean']):  all_asd.append(m['ASD_mean'])
        if not np.isnan(be['betti_mean']): all_betti.append(be['betti_mean'])
        all_u.append(r['vacuity'])
        all_conf.append(1.0 - r['vacuity'])
        all_acc.append(float(m['DSC_mean'] > 0.8))

    # Category I
    print(f"\n{label}  (n={len(results)})")
    print(f"  DSC  = {np.mean(all_dsc):.4f} ± {np.std(all_dsc):.4f}")
    print(f"  HD95 = {np.mean(all_hd):.2f}mm  ASD = {np.mean(all_asd):.2f}mm")

    # Category II
    ftvp_val = ftvp([{'betti_mean': b} for b in all_betti])
    print(f"  Δβ   = {np.mean(all_betti):.3f}   FTVP = {ftvp_val:.4f}")

    # Category III
    ece_val = expected_calibration_error(
        np.array(all_conf), np.array(all_acc)
    )
    _, _, aurc_val = risk_coverage_curve(
        np.array(all_u), 1.0 - np.array(all_dsc)
    )
    rho_val = vacuity_dsc_correlation(
        np.array(all_u), np.array(all_dsc)
    )
    print(f"  ECE  = {ece_val:.4f}   AURC = {aurc_val:.4f}   ρ_u,DSC = {rho_val:.3f}")


# ---------------------------------------------------------------------------
# Corrupted & contrast-shifted wrapper datasets
# ---------------------------------------------------------------------------

class CorruptedDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, corr_type: str, severity: float):
        self.base    = base_ds
        self.corr    = corr_type
        self.sev     = severity

    def __len__(self): return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        img  = item['image'].numpy().squeeze()   # (H, W)

        if self.corr == 'gaussian_noise':
            noise = np.random.normal(0, self.sev, img.shape).astype(np.float32)
            img   = np.clip(img + noise, 0.0, 1.0)
        elif self.corr == 'intensity_shift':
            img   = np.clip(img + self.sev * (np.random.rand() - 0.5), 0.0, 1.0)
        elif self.corr == 'motion_blur':
            from scipy.ndimage import gaussian_filter
            img = gaussian_filter(img, sigma=self.sev).astype(np.float32)

        item['image'] = torch.from_numpy(img).unsqueeze(0)
        return item


class ContrastShiftDataset(torch.utils.data.Dataset):
    def __init__(self, base_ds, alpha: float):
        self.base  = base_ds
        self.alpha = alpha

    def __len__(self): return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        img  = item['image'].numpy().squeeze()
        # x' = (1-α)x + α(1-x)
        img_shifted = (1 - self.alpha) * img + self.alpha * (1.0 - img)
        item['image'] = torch.from_numpy(img_shifted.astype(np.float32)).unsqueeze(0)
        return item


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_model(cfg: dict, checkpoint: str, device: torch.device) -> ETCMoE:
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

    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def parse_args():
    p = argparse.ArgumentParser(description='ETC-MoE Evaluation')
    p.add_argument('--config',     type=str, required=True)
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--scenario',   type=int, default=1,
                   choices=[1, 2, 3, 5, 6],
                   help='Test scenario (1=ID, 2=cross-vendor, 5=corruption, 6=contrast)')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(
        f"cuda:{cfg['hardware']['gpus'][0]}"
        if torch.cuda.is_available() else 'cpu'
    )

    model = load_model(cfg, args.checkpoint, device)

    SCENARIO_FN = {
        1: evaluate_scenario1,
        2: evaluate_scenario2,
        5: evaluate_scenario5,
        6: evaluate_scenario6,
    }

    fn = SCENARIO_FN.get(args.scenario)
    if fn is None:
        print(f"Scenario {args.scenario} not yet implemented.")
    else:
        fn(model, cfg, device)
