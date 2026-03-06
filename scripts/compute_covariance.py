"""
scripts/compute_covariance.py

After Phase 3 training is complete, run this script once to estimate the
class-conditional covariance Σ_c used by the Mahalanobis gate.

Usage
-----
python scripts/compute_covariance.py \
    --config configs/acdc.yaml \
    --checkpoint checkpoints/acdc/best_model.pth \
    --output checkpoints/acdc/mahalanobis.pth
"""

import sys
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.etc_moe    import ETCMoE
from data.datasets     import ACDCDataset, MMsDataset
from utils.mahalanobis import MahalanobisScorer


def main():
    parser = argparse.ArgumentParser(
        description='Offline Mahalanobis covariance estimation'
    )
    parser.add_argument('--config',     required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output',     required=True,
                        help='Path to save MahalanobisScorer state (.pth)')
    parser.add_argument('--split', default='train')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    K      = cfg['data']['n_classes']

    # ── Load model ───────────────────────────────────────────────────────
    mcfg  = cfg['model']
    model = ETCMoE(
        n_experts = mcfg['n_experts'],
        in_ch     = mcfg['in_ch'],
        K         = K,
        base_ch   = mcfg['base_ch'],
        proj_d    = mcfg['proj_d'],
        bank_size = mcfg['bank_size'],
        df        = mcfg['df'],
    ).to(device)

    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()

    # ── Dataset ──────────────────────────────────────────────────────────
    if cfg['data']['dataset'] == 'acdc':
        ds = ACDCDataset(cfg['data']['root'], args.split,
                          cfg['data']['image_size'])
    else:
        ds = MMsDataset(cfg['data']['root'], args.split,
                         size=cfg['data']['image_size'])

    loader = DataLoader(ds, batch_size=8, shuffle=False,
                        num_workers=cfg['data']['num_workers'])

    # ── Collect embeddings ───────────────────────────────────────────────
    print(f"Collecting embeddings from {len(ds)} samples...")
    z_all = []       # list of (d,) tensors
    c_all = []       # list of int class labels

    with torch.no_grad():
        for batch in loader:
            image = batch['image'].to(device)
            label = batch['label'].to(device)

            out = model(image, phase=2)   # phase 2 computes z

            for i in range(model.N):
                z = out['z'][i]
                if z is None:
                    continue
                # Dominant predicted class for each sample
                p_mean = out['p_hat'][i].mean(dim=[2, 3])   # (B, K)
                c_star = p_mean.argmax(dim=1)                # (B,)

                for b in range(z.shape[0]):
                    z_all.append(z[b].cpu())
                    c_all.append(int(c_star[b].item()))

    print(f"Collected {len(z_all)} embedding vectors.")

    # ── Fit Mahalanobis scorer ───────────────────────────────────────────
    maha = MahalanobisScorer(
        dim       = mcfg['proj_d'],
        n_classes = K,
    )

    # Group by class
    z_by_class  = [[] for _ in range(K)]
    for z, c in zip(z_all, c_all):
        z_by_class[c].append(z.unsqueeze(0))

    z_list_fit = [torch.cat(zc, dim=0) if zc else torch.zeros(0, mcfg['proj_d'])
                  for zc in z_by_class]

    maha.fit(z_list_fit, list(range(K)))
    maha.save(args.output)

    print(f"Mahalanobis scorer saved to: {args.output}")
    print("To use, load at inference time:")
    print(f"  model.maha.load('{args.output}')")


if __name__ == '__main__':
    main()
