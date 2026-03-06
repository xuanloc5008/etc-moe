"""
Dataset loaders for ACDC and M&Ms.

Expected directory layout
--------------------------
ACDC/
  training/
    patient001/
      patient001_frame01.nii.gz        # ED image
      patient001_frame01_gt.nii.gz     # ED label
      patient001_frame12.nii.gz        # ES image
      patient001_frame12_gt.nii.gz     # ES label
      Info.cfg                         # metadata (ED/ES frame, pathology)
  testing/
    ...

MMs/
  Training/
    Labeled/
      *.nii.gz  (images)
      *_gt.nii.gz (labels)
    Unlabeled/
      ...
  Testing/
    ...
  mnms_dataset_info.csv   # columns: External code, Vendor, Centre, ...

Trust map directory (precomputed, optional):
  <dataset_root>/trust_maps/<patient_id>_<frame>_trust.npy
"""

import os
import re
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import nibabel as nib


# ---------------------------------------------------------------------------
# Shared preprocessing
# ---------------------------------------------------------------------------

def load_nifti_slice(path: str) -> np.ndarray:
    """Load a NIfTI file and return first slice as (H, W) float32."""
    vol = nib.load(path).get_fdata().astype(np.float32)
    if vol.ndim == 3:
        # Take middle slice if 3D volume (z is last dim in NIfTI)
        mid = vol.shape[2] // 2
        return vol[:, :, mid]
    return vol


def load_nifti_volume(path: str) -> np.ndarray:
    """Load full NIfTI volume as (H, W, Z) float32."""
    return nib.load(path).get_fdata().astype(np.float32)


def normalise_intensity(image: np.ndarray,
                         percentile_lo: float = 1.0,
                         percentile_hi: float = 99.0) -> np.ndarray:
    """Percentile-clip and min-max normalise to [0, 1]."""
    lo = np.percentile(image, percentile_lo)
    hi = np.percentile(image, percentile_hi)
    image = np.clip(image, lo, hi)
    if hi - lo < 1e-6:
        return np.zeros_like(image)
    return (image - lo) / (hi - lo)


def centre_crop_pad(image: np.ndarray, size: int = 224) -> np.ndarray:
    """Crop or pad to (size, size)."""
    H, W = image.shape
    # Pad if smaller
    ph = max(0, size - H)
    pw = max(0, size - W)
    if ph > 0 or pw > 0:
        image = np.pad(image, [(ph//2, ph - ph//2),
                                (pw//2, pw - pw//2)], mode='constant')
    H, W = image.shape
    # Crop if larger
    sh = (H - size) // 2
    sw = (W - size) // 2
    return image[sh:sh+size, sw:sw+size]


def preprocess_image(image: np.ndarray, size: int = 224) -> np.ndarray:
    image = normalise_intensity(image)
    image = centre_crop_pad(image, size)
    return image


def preprocess_mask(mask: np.ndarray, size: int = 224) -> np.ndarray:
    mask = centre_crop_pad(mask.astype(np.int32), size)
    return mask.astype(np.int64)


# ---------------------------------------------------------------------------
# ACDC Dataset
# ---------------------------------------------------------------------------

class ACDCDataset(Dataset):
    """
    ACDC cardiac MRI segmentation dataset.

    Yields per-slice samples at ED and ES phases.

    Parameters
    ----------
    root         : path to ACDC/ directory
    split        : 'train' | 'val' | 'test'
    size         : spatial size after centre crop/pad
    augment      : apply random augmentations (training only)
    trust_maps   : path to precomputed trust maps directory (optional)
    """

    PATHOLOGY_MAP = {
        'NOR': 0, 'DCM': 1, 'HCM': 2, 'MINF': 3, 'RV': 4
    }
    N_CLASSES = 4   # background, RV, Myo, LV

    def __init__(self,
                 root       : str,
                 split      : str = 'train',
                 size       : int = 224,
                 augment    : bool = False,
                 trust_maps : Optional[str] = None):

        self.root        = Path(root)
        self.size        = size
        self.augment     = augment
        self.trust_maps  = Path(trust_maps) if trust_maps else None
        self.samples     = []   # list of dicts

        # Official ACDC split (patient IDs 1-100 train, 101-150 test)
        if split == 'train':
            patient_ids = list(range(1, 91))    # 90 train
        elif split == 'val':
            patient_ids = list(range(91, 101))  # 10 val
        else:
            patient_ids = list(range(101, 151)) # 50 test

        subdir = 'training' if split in ('train', 'val') else 'testing'
        patient_dir = self.root / subdir

        for pid in patient_ids:
            pname = f'patient{pid:03d}'
            ppath = patient_dir / pname
            if not ppath.exists():
                continue

            # Read Info.cfg to get ED/ES frame indices
            info = self._read_info(ppath / 'Info.cfg')
            ed_frame = info.get('ED', 1)
            es_frame = info.get('ES', 2)

            for frame, phase in [(ed_frame, 'ED'), (es_frame, 'ES')]:
                img_path = ppath / f'{pname}_frame{frame:02d}.nii.gz'
                gt_path  = ppath / f'{pname}_frame{frame:02d}_gt.nii.gz'

                if img_path.exists() and gt_path.exists():
                    # Load volume slices
                    vol  = load_nifti_volume(str(img_path))    # (H, W, Z)
                    mask = load_nifti_volume(str(gt_path))     # (H, W, Z)
                    n_slices = vol.shape[2]

                    for z in range(n_slices):
                        self.samples.append({
                            'patient'  : pname,
                            'frame'    : frame,
                            'phase'    : phase,
                            'slice_z'  : z,
                            'img_path' : str(img_path),
                            'gt_path'  : str(gt_path),
                            'pathology': info.get('Group', 'NOR'),
                        })

    @staticmethod
    def _read_info(cfg_path: Path) -> dict:
        info = {}
        if not cfg_path.exists():
            return info
        with open(cfg_path) as f:
            for line in f:
                if ':' in line:
                    k, v = line.strip().split(':', 1)
                    k, v = k.strip(), v.strip()
                    if k in ('ED', 'ES'):
                        try:
                            info[k] = int(v)
                        except ValueError:
                            pass
                    else:
                        info[k] = v
        return info

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s   = self.samples[idx]
        vol = load_nifti_volume(s['img_path'])[:, :, s['slice_z']]  # (H,W)
        msk = load_nifti_volume(s['gt_path'])[:, :, s['slice_z']]   # (H,W)

        image = preprocess_image(vol,  self.size)  # (H,W) float32 ∈ [0,1]
        label = preprocess_mask(msk,   self.size)  # (H,W) int64

        if self.augment:
            image, label = random_augment(image, label)

        # Load precomputed trust map if available
        trust = None
        if self.trust_maps is not None:
            tm_path = (self.trust_maps /
                       f"{s['patient']}_frame{s['frame']:02d}_z{s['slice_z']}_trust.npy")
            if tm_path.exists():
                trust = np.load(str(tm_path)).astype(np.float32)
                trust = centre_crop_pad(trust, self.size)

        # Convert to tensors
        img_t   = torch.from_numpy(image).unsqueeze(0)   # (1, H, W)
        label_t = torch.from_numpy(label)                 # (H, W)

        out = {'image': img_t, 'label': label_t,
               'patient': s['patient'], 'phase': s['phase'],
               'slice_z': s['slice_z']}

        if trust is not None:
            out['trust_map'] = torch.from_numpy(trust).unsqueeze(0)  # (1,H,W)

        return out


# ---------------------------------------------------------------------------
# M&Ms Dataset
# ---------------------------------------------------------------------------

class MMsDataset(Dataset):
    """
    Multi-Centre, Multi-Vendor Cardiac Segmentation (M&Ms) dataset.

    Parameters
    ----------
    root       : path to MMs/ directory
    split      : 'train' | 'test'
    vendor     : None (all vendors) or list of vendor strings ['A','B','C','D']
    size       : spatial size
    augment    : random augmentation flag
    trust_maps : path to precomputed trust maps
    """

    VENDOR_MAP = {'A': 0, 'B': 1, 'C': 2, 'D': 3,
                  'Siemens': 0, 'Philips': 1, 'GE': 2, 'Canon': 3}
    N_CLASSES  = 4

    def __init__(self,
                 root      : str,
                 split     : str = 'train',
                 vendor    : Optional[List[str]] = None,
                 size      : int = 224,
                 augment   : bool = False,
                 trust_maps: Optional[str] = None):

        self.root       = Path(root)
        self.size       = size
        self.augment    = augment
        self.trust_maps = Path(trust_maps) if trust_maps else None
        self.samples    = []

        # Load CSV info
        csv_path = self.root / 'mnms_dataset_info.csv'
        vendor_map = {}
        if csv_path.exists():
            import csv
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    code = row.get('External code', row.get('Code', ''))
                    v    = row.get('Vendor', row.get('vendor', ''))
                    vendor_map[code] = v

        # Walk training or testing directories
        subdir = 'Training/Labeled' if split == 'train' else 'Testing'
        data_dir = self.root / subdir
        if not data_dir.exists():
            # Try flat structure
            data_dir = self.root / split.capitalize()

        for img_path in sorted(data_dir.glob('*.nii.gz')):
            name = img_path.stem.replace('.nii', '')
            if '_gt' in name or '_sa_gt' in name:
                continue

            # Find corresponding GT
            gt_path = img_path.parent / (name + '_gt.nii.gz')
            if not gt_path.exists():
                gt_path = img_path.parent / (name + '_sa_gt.nii.gz')
            if not gt_path.exists():
                continue

            v = vendor_map.get(name, 'Unknown')
            if vendor is not None and v not in vendor and \
               v not in [str(x) for x in vendor]:
                continue

            vol  = load_nifti_volume(str(img_path))
            n_sl = vol.shape[2] if vol.ndim == 3 else 1
            for z in range(n_sl):
                self.samples.append({
                    'name'    : name,
                    'vendor'  : v,
                    'img_path': str(img_path),
                    'gt_path' : str(gt_path),
                    'slice_z' : z,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s   = self.samples[idx]
        vol = load_nifti_volume(s['img_path'])
        msk = load_nifti_volume(s['gt_path'])

        z     = s['slice_z']
        image = vol[:, :, z] if vol.ndim == 3 else vol
        label = msk[:, :, z] if msk.ndim == 3 else msk

        image = preprocess_image(image, self.size)
        label = preprocess_mask(label,  self.size)

        if self.augment:
            image, label = random_augment(image, label)

        trust = None
        if self.trust_maps is not None:
            tm_path = self.trust_maps / f"{s['name']}_z{z}_trust.npy"
            if tm_path.exists():
                trust = centre_crop_pad(
                    np.load(str(tm_path)).astype(np.float32), self.size)

        img_t   = torch.from_numpy(image).unsqueeze(0)
        label_t = torch.from_numpy(label)

        out = {'image': img_t, 'label': label_t,
               'vendor': s['vendor'], 'name': s['name'], 'slice_z': z}
        if trust is not None:
            out['trust_map'] = torch.from_numpy(trust).unsqueeze(0)

        return out


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------

def random_augment(image: np.ndarray,
                   label: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    In-place random augmentations for training:
    - Random horizontal flip
    - Random vertical flip
    - Random 90° rotation
    - Random intensity jitter (image only)
    """
    # Horizontal flip
    if np.random.rand() > 0.5:
        image = np.fliplr(image).copy()
        label = np.fliplr(label).copy()

    # Vertical flip
    if np.random.rand() > 0.5:
        image = np.flipud(image).copy()
        label = np.flipud(label).copy()

    # 90° rotation (k ∈ {0,1,2,3})
    k = np.random.randint(0, 4)
    if k > 0:
        image = np.rot90(image, k).copy()
        label = np.rot90(label, k).copy()

    # Intensity jitter: additive + multiplicative
    if np.random.rand() > 0.5:
        alpha = 1.0 + 0.15 * (np.random.rand() - 0.5)   # ×[0.925, 1.075]
        beta  = 0.05 * (np.random.rand() - 0.5)          # +[-0.025, 0.025]
        image = np.clip(alpha * image + beta, 0.0, 1.0)

    return image, label
