"""
Evaluation metrics — all five categories from the proposal.

Category I   : DSC, HD95, ASD
Category II  : Betti error (Δβ), FTVP
Category III : ECE, AURC, Vacuity-DSC Pearson ρ
Category IV  : ΔDSCdomain, LDCS, MTC
Category V   : LVEF MAE, Bland-Altman, Cohen's κ_EF
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import distance_transform_edt


# ===========================================================================
# Category I — Segmentation Accuracy
# ===========================================================================

def dice_score(pred: np.ndarray, gt: np.ndarray,
               smooth: float = 1e-6) -> float:
    """
    DSC = 2|pred ∩ gt| / (|pred| + |gt|)

    Parameters
    ----------
    pred, gt : (H, W) binary integer arrays
    """
    inter = (pred & gt).sum()
    union = pred.sum() + gt.sum()
    return (2.0 * inter + smooth) / (union + smooth)


def hausdorff_95(pred: np.ndarray, gt: np.ndarray,
                 voxel_spacing: Tuple = (1.0, 1.0)) -> float:
    """
    95th-percentile Hausdorff distance in mm.

    Parameters
    ----------
    pred, gt       : (H, W) binary arrays
    voxel_spacing  : (dy, dx) in mm
    """
    if pred.sum() == 0 or gt.sum() == 0:
        return float('nan')

    # Get boundary points
    pred_pts = np.column_stack(np.where(pred > 0))
    gt_pts   = np.column_stack(np.where(gt   > 0))

    # Scale by voxel spacing
    scale = np.array(voxel_spacing)
    pred_pts = pred_pts * scale
    gt_pts   = gt_pts   * scale

    # Pairwise distances via broadcast
    from scipy.spatial import cKDTree
    tree_gt   = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    d_pred_to_gt, _ = tree_gt.query(pred_pts)
    d_gt_to_pred, _ = tree_pred.query(gt_pts)

    return float(max(
        np.percentile(d_pred_to_gt, 95),
        np.percentile(d_gt_to_pred, 95),
    ))


def average_surface_distance(pred: np.ndarray, gt: np.ndarray,
                              voxel_spacing: Tuple = (1.0, 1.0)) -> float:
    """
    ASD = symmetric mean surface distance in mm.
    """
    if pred.sum() == 0 or gt.sum() == 0:
        return float('nan')

    from scipy.spatial import cKDTree
    scale    = np.array(voxel_spacing)
    pred_pts = np.column_stack(np.where(pred > 0)) * scale
    gt_pts   = np.column_stack(np.where(gt   > 0)) * scale

    tree_gt   = cKDTree(gt_pts)
    tree_pred = cKDTree(pred_pts)

    d_p2g, _ = tree_gt.query(pred_pts)
    d_g2p, _ = tree_pred.query(gt_pts)

    return float(0.5 * (d_p2g.mean() + d_g2p.mean()))


def segmentation_metrics(pred_mask: np.ndarray,
                          gt_mask  : np.ndarray,
                          n_classes: int = 4,
                          voxel_spacing: Tuple = (1.5, 1.5)
                          ) -> Dict[str, float]:
    """
    Compute DSC, HD95, ASD per foreground class and return mean.

    Returns dict with keys like 'DSC_LV', 'HD95_Myo', 'ASD_mean', etc.
    """
    class_names = {1: 'RV', 2: 'Myo', 3: 'LV'}
    results = {}
    dsc_vals, hd_vals, asd_vals = [], [], []

    for c, name in class_names.items():
        p = (pred_mask == c).astype(bool)
        g = (gt_mask   == c).astype(bool)

        dsc = dice_score(p, g)
        hd  = hausdorff_95(p, g, voxel_spacing)
        asd = average_surface_distance(p, g, voxel_spacing)

        results[f'DSC_{name}']  = dsc
        results[f'HD95_{name}'] = hd
        results[f'ASD_{name}']  = asd

        dsc_vals.append(dsc)
        if not np.isnan(hd):  hd_vals.append(hd)
        if not np.isnan(asd): asd_vals.append(asd)

    results['DSC_mean']  = float(np.mean(dsc_vals))
    results['HD95_mean'] = float(np.mean(hd_vals))  if hd_vals  else float('nan')
    results['ASD_mean']  = float(np.mean(asd_vals)) if asd_vals else float('nan')
    return results


# ===========================================================================
# Category II — Topological Correctness
# ===========================================================================

def betti_error(pred_mask: np.ndarray,
                gt_mask  : np.ndarray,
                n_classes: int = 4) -> Dict[str, float]:
    """
    Δβ = |β₀(ŷ) - β₀*| + |β₁(ŷ) - β₁*|  per class.

    Returns dict {'betti_error_RV': ..., 'betti_error_Myo': ...,
                  'betti_error_LV': ..., 'betti_error_mean': ...}
    """
    from utils.topology import betti_error_metric
    errors = betti_error_metric(pred_mask, n_classes)
    class_names = {1: 'RV', 2: 'Myo', 3: 'LV'}
    result = {}
    vals   = []
    for c, name in class_names.items():
        v = errors.get(c, float('nan'))
        result[f'betti_{name}'] = v
        if not np.isnan(v):
            vals.append(v)
    result['betti_mean'] = float(np.mean(vals)) if vals else float('nan')
    return result


def ftvp(betti_errors: List[Dict]) -> float:
    """
    Fraction of Topologically Valid Predictions.
    A prediction is valid iff Δβ = 0 for ALL classes simultaneously.

    Parameters
    ----------
    betti_errors : list of per-sample dicts from betti_error()
    """
    valid = sum(1 for e in betti_errors
                if e.get('betti_mean', 1.0) == 0.0)
    return valid / max(len(betti_errors), 1)


# ===========================================================================
# Category III — Uncertainty Calibration
# ===========================================================================

def expected_calibration_error(confidences: np.ndarray,
                                accuracies : np.ndarray,
                                n_bins     : int = 15) -> float:
    """
    ECE = Σ_b (|B_b|/N) · |avg_conf(B_b) - avg_acc(B_b)|

    Parameters
    ----------
    confidences : (N,)  predicted max probability per sample
    accuracies  : (N,)  binary correctness (0 or 1) per sample
    """
    N    = len(confidences)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece  = 0.0

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        avg_conf = confidences[mask].mean()
        avg_acc  = accuracies[mask].mean()
        ece     += (mask.sum() / N) * abs(avg_conf - avg_acc)

    return float(ece)


def risk_coverage_curve(vacuities: np.ndarray,
                         errors   : np.ndarray,
                         n_thresholds: int = 100
                         ) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Sweep vacuity threshold θ to produce Risk-Coverage curve.

    Parameters
    ----------
    vacuities : (N,)  per-sample vacuity u_i
    errors    : (N,)  per-sample 1 - DSC

    Returns
    -------
    coverages : (T,)  fraction of cases retained at each θ
    risks     : (T,)  mean error on retained cases
    aurc      : float  area under risk-coverage curve
    """
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    coverages  = []
    risks      = []

    for theta in thresholds:
        retained = vacuities <= theta
        cov  = retained.mean()
        risk = errors[retained].mean() if retained.sum() > 0 else 0.0
        coverages.append(cov)
        risks.append(risk)

    coverages = np.array(coverages)
    risks     = np.array(risks)
    aurc      = float(np.trapz(risks, coverages))

    return coverages, risks, aurc


def vacuity_dsc_correlation(vacuities: np.ndarray,
                             dsc_scores: np.ndarray) -> float:
    """Pearson ρ between per-sample vacuity and 1-DSC (higher ρ = better triage)."""
    errors = 1.0 - dsc_scores
    if np.std(vacuities) < 1e-8 or np.std(errors) < 1e-8:
        return 0.0
    return float(np.corrcoef(vacuities, errors)[0, 1])


# ===========================================================================
# Category IV — Domain Robustness
# ===========================================================================

def relative_dsc_drop(dsc_id: float, dsc_ood: float) -> float:
    """ΔDSC = DSC_ID - DSC_OOD"""
    return float(dsc_id - dsc_ood)


def mahalanobis_threshold_coverage(S_mah: np.ndarray,
                                    delta_M: float) -> float:
    """
    MTC = fraction of OOD samples with S_i^{Mah} < δ_M.
    """
    return float((S_mah < delta_M).mean())


# ===========================================================================
# Category V — Clinical Endpoints
# ===========================================================================

def compute_lvef(ed_volume_ml: float, es_volume_ml: float) -> float:
    """EF = (EDV - ESV) / EDV  (in %)"""
    if ed_volume_ml < 1e-6:
        return float('nan')
    return 100.0 * (ed_volume_ml - es_volume_ml) / ed_volume_ml


def segmentation_to_volume(mask: np.ndarray,
                            voxel_spacing_mm: Tuple = (1.5, 1.5),
                            slice_thickness_mm: float = 8.0) -> float:
    """
    Simpson's method: volume = Σ_slice (area_slice * slice_thickness)
    For 2D single-slice: volume = area * slice_thickness

    Parameters
    ----------
    mask              : (H, W) binary array
    voxel_spacing_mm  : (dy, dx)
    slice_thickness_mm: z resolution

    Returns
    -------
    volume in mL
    """
    pixel_area_mm2 = voxel_spacing_mm[0] * voxel_spacing_mm[1]
    area_mm2       = mask.sum() * pixel_area_mm2
    volume_mm3     = area_mm2 * slice_thickness_mm
    return volume_mm3 / 1000.0   # convert mm³ → mL


def ef_mae(pred_ef: np.ndarray, gt_ef: np.ndarray) -> float:
    """MAE_EF = (1/N) Σ |EF_i^pred - EF_i^GT|"""
    return float(np.abs(pred_ef - gt_ef).mean())


def bland_altman(pred_ef: np.ndarray,
                 gt_ef  : np.ndarray
                 ) -> Dict[str, float]:
    """
    Bland-Altman analysis:
    Returns mean bias d̄, standard deviation σ_d, 95% limits of agreement.
    """
    diff  = pred_ef - gt_ef
    d_bar = diff.mean()
    sigma = diff.std()
    loa_lo = d_bar - 1.96 * sigma
    loa_hi = d_bar + 1.96 * sigma
    return {
        'bias'   : float(d_bar),
        'sigma'  : float(sigma),
        'loa_lo' : float(loa_lo),
        'loa_hi' : float(loa_hi),
    }


def ef_category(ef_val: float) -> int:
    """
    0 = severely reduced (<30%)
    1 = reduced          (30-50%)
    2 = preserved        (>50%)
    """
    if ef_val < 30.0:  return 0
    if ef_val < 50.0:  return 1
    return 2


def cohen_kappa_ef(pred_ef: np.ndarray, gt_ef: np.ndarray) -> float:
    """
    Cohen's κ for EF three-category concordance.
    κ = (p_o - p_e) / (1 - p_e)
    """
    pred_cat = np.array([ef_category(v) for v in pred_ef])
    gt_cat   = np.array([ef_category(v) for v in gt_ef])

    N    = len(pred_cat)
    cats = [0, 1, 2]
    p_o  = (pred_cat == gt_cat).mean()

    # Expected agreement by chance
    p_e = sum(
        ((pred_cat == c).sum() / N) * ((gt_cat == c).sum() / N)
        for c in cats
    )

    if abs(1.0 - p_e) < 1e-8:
        return 1.0
    return float((p_o - p_e) / (1.0 - p_e))


# ===========================================================================
# Master per-sample evaluation
# ===========================================================================

def evaluate_sample(pred_mask   : np.ndarray,
                    gt_mask     : np.ndarray,
                    vacuity     : float,
                    n_classes   : int = 4,
                    voxel_spacing: Tuple = (1.5, 1.5)) -> Dict:
    """
    Run all metrics for a single sample.  Returns a flat dict of floats.
    """
    out = {}
    out.update(segmentation_metrics(pred_mask, gt_mask, n_classes, voxel_spacing))
    out.update(betti_error(pred_mask, gt_mask, n_classes))
    out['vacuity'] = float(vacuity)
    return out
