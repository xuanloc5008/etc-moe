"""
scripts/precompute_topology.py

Offline (Phase 0 prerequisite):
  Scan all training segmentation masks → compute spatial trust maps T* → save as .npy

Run BEFORE train_teacher.py.

Usage
-----
python scripts/precompute_topology.py \
    --dataset acdc \
    --root /data/ACDC \
    --output /data/ACDC/trust_maps \
    --split train \
    --workers 8

Output
------
One .npy file per (patient, frame, slice_z) tuple:
  {output}/{patient}_frame{frame:02d}_z{z}_trust.npy
  Values ∈ [0,1], shape (H, W), dtype float32.
"""

import os
import argparse
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.datasets   import load_nifti_volume, preprocess_mask
from utils.topology  import compute_all_class_trust_maps


def process_sample(args_tuple):
    """Worker function: compute trust map for one (mask_path, slices) set."""
    mask_path, patient, frame, output_dir, img_size, n_classes = args_tuple
    output_dir = Path(output_dir)

    try:
        mask_vol = load_nifti_volume(mask_path)   # (H, W, Z) or (H, W)
        n_slices = mask_vol.shape[2] if mask_vol.ndim == 3 else 1
        saved    = 0

        for z in range(n_slices):
            out_path = output_dir / f"{patient}_frame{frame:02d}_z{z}_trust.npy"
            if out_path.exists():
                saved += 1
                continue

            if mask_vol.ndim == 3:
                mask_slice = mask_vol[:, :, z].astype(np.int32)
            else:
                mask_slice = mask_vol.astype(np.int32)

            mask_slice = preprocess_mask(mask_slice, img_size)
            trust_map  = compute_all_class_trust_maps(mask_slice, n_classes)

            np.save(str(out_path), trust_map)
            saved += 1

        return f"OK {patient} frame{frame:02d} ({n_slices} slices)"

    except Exception as e:
        return f"ERROR {patient} frame{frame}: {e}"


def collect_acdc_samples(root: str, split: str) -> list:
    """Return list of (mask_path, patient, frame) tuples for ACDC."""
    root_p = Path(root)
    subdir = 'training' if split in ('train', 'val') else 'testing'
    samples = []

    patient_range = range(1, 101) if split == 'train' else range(101, 151)

    for pid in patient_range:
        pname = f'patient{pid:03d}'
        pdir  = root_p / subdir / pname
        if not pdir.exists():
            continue

        # Read Info.cfg for ED/ES frames
        cfg_path = pdir / 'Info.cfg'
        ed, es   = 1, 2
        if cfg_path.exists():
            with open(cfg_path) as f:
                for line in f:
                    if line.startswith('ED:'):
                        try: ed = int(line.split(':')[1].strip())
                        except: pass
                    elif line.startswith('ES:'):
                        try: es = int(line.split(':')[1].strip())
                        except: pass

        for frame in [ed, es]:
            gt = pdir / f'{pname}_frame{frame:02d}_gt.nii.gz'
            if gt.exists():
                samples.append((str(gt), pname, frame))

    return samples


def collect_mms_samples(root: str, split: str) -> list:
    """Return list of (mask_path, name, 0) tuples for M&Ms."""
    subdir = 'Training/Labeled' if split == 'train' else 'Testing'
    data_dir = Path(root) / subdir
    samples  = []

    for gt_path in sorted(data_dir.glob('*_gt.nii.gz')):
        name = gt_path.stem.replace('.nii', '').replace('_gt', '')
        samples.append((str(gt_path), name, 0))

    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Offline Gudhi topology trust-map precomputation'
    )
    parser.add_argument('--dataset',  choices=['acdc', 'mms'], required=True)
    parser.add_argument('--root',     required=True, help='Dataset root directory')
    parser.add_argument('--output',   required=True, help='Output directory for .npy files')
    parser.add_argument('--split',    default='train',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--workers',  type=int, default=4)
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--n_classes',type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect samples
    if args.dataset == 'acdc':
        samples = collect_acdc_samples(args.root, args.split)
    else:
        samples = collect_mms_samples(args.root, args.split)

    print(f"Found {len(samples)} mask files to process.")

    # Build argument tuples for worker
    work_items = [
        (mask_path, patient, frame, str(out_dir), args.img_size, args.n_classes)
        for mask_path, patient, frame in samples
    ]

    # Parallel processing
    n_done  = 0
    n_error = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_sample, item): item
                   for item in work_items}
        for fut in as_completed(futures):
            result = fut.result()
            if result.startswith('ERROR'):
                print(f"  ✗ {result}")
                n_error += 1
            else:
                n_done += 1
                if n_done % 10 == 0:
                    print(f"  {n_done}/{len(work_items)} processed...")

    print(f"\nDone. {n_done} OK, {n_error} errors.")
    print(f"Trust maps saved to: {out_dir}")


if __name__ == '__main__':
    main()
