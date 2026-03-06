# ETC-MoE — Implementation

**Evidential-Topo-Contrastive Mixture of Experts** for robust cardiac MRI segmentation.

---

## Repository Structure

```
etc_moe/
├── train.py                          # Main training (Phases 1–3)
├── train_teacher.py                  # Phase 0: offline Teacher pre-training
├── evaluate.py                       # Evaluation (all 8 scenarios)
│
├── models/
│   ├── unet.py                       # Shared U-Net encoder-decoder
│   ├── branch1_evidential.py         # Branch 1: Evidential Head + L_Seg
│   ├── branch2_projector.py          # Branch 2: Contrastive Projector + Topo-NCE
│   ├── branch3_scorer.py             # Branch 3: Spatial Scorer Student + KD loss
│   ├── teacher.py                    # Topology Teacher (Phase 0)
│   ├── gate.py                       # ETC-Gate + spatially-modulated prediction
│   └── etc_moe.py                    # Full ETC-MoE assembly
│
├── utils/
│   ├── memory_bank.py                # FIFO Memory Bank with topology flags
│   ├── mahalanobis.py                # Mahalanobis distance gate signal
│   ├── topology.py                   # Gudhi Betti computation + trust maps
│   └── metrics.py                    # All 12 evaluation metrics (5 categories)
│
├── data/
│   └── datasets.py                   # ACDC + M&Ms datasets + augmentations
│
├── configs/
│   ├── acdc.yaml                     # ACDC training config
│   └── mms.yaml                      # M&Ms training config
│
├── scripts/
│   ├── precompute_topology.py        # Offline Gudhi trust-map generation
│   └── compute_covariance.py         # Offline Mahalanobis covariance estimation
│
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run Order

### Step 1 — Precompute Topology Trust Maps (Phase 0 prerequisite)

Run once offline before any training. Uses Gudhi to generate pixel-level trust
maps T*(x_j) = 1 - ε_j for all training masks.

```bash
python scripts/precompute_topology.py \
    --dataset acdc \
    --root /data/ACDC \
    --output /data/ACDC/trust_maps \
    --split train \
    --workers 8
```

Update `configs/acdc.yaml` → `data.trust_maps` to point to this output directory.

---

### Step 2 — Train the Teacher (Phase 0)

Train the frozen topology Teacher T_θ once offline.

```bash
python train_teacher.py --config configs/acdc.yaml
```

Checkpoint saved to `checkpoints/teacher_acdc.pth` (path in config).

---

### Step 3 — Main Training (Phases 1–3)

```bash
# Single GPU
python train.py --config configs/acdc.yaml

# Multi-GPU (e.g. 2×)
CUDA_VISIBLE_DEVICES=0,1 python train.py --config configs/acdc.yaml
```

**Phase 1** (epochs 1–50): Evidential warm-up. Projector/Scorer/Gate frozen.  
**Phase 2** (epochs 51–150): Projector + Scorer active. KD supervised by frozen Teacher.  
**Phase 3** (epochs 151–300): Gate unfrozen. Full end-to-end training.

Best checkpoint saved to `checkpoints/acdc/best_model.pth`.

---

### Step 4 — Compute Mahalanobis Covariance (post-training)

After Phase 3, estimate the class-conditional covariance for the Mahalanobis gate.

```bash
python scripts/compute_covariance.py \
    --config configs/acdc.yaml \
    --checkpoint checkpoints/acdc/best_model.pth \
    --output checkpoints/acdc/mahalanobis.pth
```

---

### Step 5 — Evaluation

```bash
# Scenario 1: In-distribution
python evaluate.py --config configs/acdc.yaml \
    --checkpoint checkpoints/acdc/best_model.pth --scenario 1

# Scenario 2: Cross-vendor (M&Ms)
python evaluate.py --config configs/mms.yaml \
    --checkpoint checkpoints/mms/best_model.pth --scenario 2

# Scenario 5: Synthetic corruption
python evaluate.py --config configs/acdc.yaml \
    --checkpoint checkpoints/acdc/best_model.pth --scenario 5

# Scenario 6: Smooth contrast shift (Mahalanobis validation)
python evaluate.py --config configs/acdc.yaml \
    --checkpoint checkpoints/acdc/best_model.pth --scenario 6
```

---

## Key Hyperparameters

| Parameter | Value | Location |
|---|---|---|
| Experts N | 3 | `model.n_experts` |
| U-Net base channels | 32 | `model.base_ch` |
| Latent dim d | 128 | `model.proj_d` |
| Memory Bank size M | 4096 | `model.bank_size` |
| Topo-NCE temperature κ | 0.1 | `loss.topo_nce_temp` |
| KD weights α,β,γ | 1.0, 0.5, 0.5 | `loss.kd_*` |
| Bank momentum μ | 0.999 | `memory_bank.momentum` |
| Quality threshold θ_Q | 0.8 | `memory_bank.quality_thresh` |
| λ1 (Topo-NCE) | 0.5 | `training.phase2.lambda1` |
| λ2 (KD) | 0.3 | `training.phase2.lambda2` |

---

## Notes

- ACDC labels: 0=background, 1=RV, 2=Myo, 3=LV
- Trust maps must be precomputed before Teacher or main training
- The Mahalanobis scorer is inactive until `compute_covariance.py` has been run;
  it defaults to a neutral score of 1.0 if not fitted
- For ablation variants, modify the `freeze_branches()` calls in `train.py`
  or pass `phase=` argument to `model.forward()` directly
