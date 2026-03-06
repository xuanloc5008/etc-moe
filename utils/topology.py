"""
Topology utilities — Gudhi-based Betti number computation and spatial localisation.

Used in Phase 0 (offline Teacher pre-training) to produce:
  - Global Betti penalty Ψ_exact
  - Pixel-level topology error density ε_j ∈ [0,1]
  - Spatial trust map target T*(x_j) = 1 - ε_j

All functions are CPU-only (Gudhi does not support GPU).
Run once offline via scripts/precompute_topology.py.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Dict


# ---------------------------------------------------------------------------
# Betti number computation
# ---------------------------------------------------------------------------

def compute_betti_numbers(mask: np.ndarray,
                          class_id: int) -> Tuple[int, int]:
    """
    Compute (β₀, β₁) for a single binary class mask using Gudhi cubical complex.

    Parameters
    ----------
    mask     : (H, W) binary numpy array for one segmentation class
    class_id : int  (unused here but kept for logging)

    Returns
    -------
    b0 : int  number of connected components
    b1 : int  number of independent loops/holes
    """
    try:
        import gudhi
    except ImportError:
        raise ImportError("Gudhi required for topology computation. "
                          "Install with: pip install gudhi")

    # Build cubical complex from binary mask
    # Invert so background = high filtration value (components = foreground)
    cc = gudhi.CubicalComplex(
        dimensions=list(mask.shape),
        top_dimensional_cells=(1.0 - mask.astype(float)).flatten().tolist()
    )
    cc.compute_persistence()

    b0 = cc.betti_numbers()[0]
    b1 = cc.betti_numbers()[1] if len(cc.betti_numbers()) > 1 else 0

    return int(b0), int(b1)


def betti_penalty(mask     : np.ndarray,
                  class_id : int,
                  b0_star  : int,
                  b1_star  : int) -> float:
    """
    Ψ_exact = max(0, β₀ - β₀*) + max(0, β₁ - β₁*)

    Returns scalar penalty (0 = topologically correct).
    """
    b0, b1 = compute_betti_numbers(mask, class_id)
    return max(0, b0 - b0_star) + max(0, b1 - b1_star)


# ---------------------------------------------------------------------------
# Spatial violation localisation
# ---------------------------------------------------------------------------

def localise_topology_violations(mask     : np.ndarray,
                                  b0_star  : int,
                                  b1_star  : int,
                                  ) -> np.ndarray:
    """
    Produce pixel-level topology error density ε ∈ [0,1]^{H×W}.

    Strategy
    --------
    1. Compute connected components via scipy.
    2. Mark pixels belonging to "excess" components (beyond b0*) as violations.
    3. Compute distance transform from violation centres → smooth density field.
    4. Similarly for holes (β₁ violations) using binary fill + XOR.

    Parameters
    ----------
    mask    : (H, W) binary numpy array
    b0_star : expected number of connected components
    b1_star : expected number of holes

    Returns
    -------
    epsilon : (H, W) float32 array ∈ [0,1]
              epsilon[j] > 0 → pixel j participates in a topological violation
    """
    from scipy import ndimage

    H, W    = mask.shape
    epsilon = np.zeros((H, W), dtype=np.float32)

    # ── β₀ violations: excess connected components ────────────────────
    labelled, n_comp = ndimage.label(mask)
    if n_comp > b0_star:
        # Sort components by size (ascending) — smallest are the "spurious" ones
        comp_sizes = np.array([
            (labelled == c).sum() for c in range(1, n_comp + 1)
        ])
        sorted_idx = np.argsort(comp_sizes)   # smallest first
        n_excess   = n_comp - b0_star

        violation_mask = np.zeros((H, W), dtype=bool)
        for k in range(n_excess):
            comp_label = sorted_idx[k] + 1    # 1-indexed
            violation_mask |= (labelled == comp_label)

        # Distance-based density: 1.0 at violation pixels, decays outward
        dist = ndimage.distance_transform_edt(~violation_mask)
        # Normalise: density = 1 within violation, decays over ~5 px radius
        density = np.clip(1.0 - dist / 5.0, 0.0, 1.0)
        epsilon = np.maximum(epsilon, density)

    # ── β₁ violations: holes ─────────────────────────────────────────
    # Fill holes in the mask; XOR with original → region of filled holes
    filled   = ndimage.binary_fill_holes(mask)
    holes    = filled & ~mask                     # (H,W) bool: hole interiors

    labelled_holes, n_holes = ndimage.label(holes)
    if n_holes > b1_star:
        n_excess_holes = n_holes - b1_star
        hole_sizes = np.array([
            (labelled_holes == c).sum() for c in range(1, n_holes + 1)
        ])
        sorted_h = np.argsort(hole_sizes)

        hole_violation = np.zeros((H, W), dtype=bool)
        for k in range(n_excess_holes):
            hl = sorted_h[k] + 1
            hole_violation |= (labelled_holes == hl)

        dist_h  = ndimage.distance_transform_edt(~hole_violation)
        density_h = np.clip(1.0 - dist_h / 5.0, 0.0, 1.0)
        epsilon   = np.maximum(epsilon, density_h)

    return epsilon.astype(np.float32)


def make_trust_map(mask     : np.ndarray,
                   b0_star  : int,
                   b1_star  : int) -> np.ndarray:
    """
    T*(x_j) = 1 - ε_j   (Eq. truemap_target in proposal)

    Returns (H, W) float32 ∈ [0,1].
    """
    epsilon = localise_topology_violations(mask, b0_star, b1_star)
    return (1.0 - epsilon).astype(np.float32)


# ---------------------------------------------------------------------------
# Expected Betti numbers per anatomy class
# ---------------------------------------------------------------------------

# ACDC / M&Ms class definitions:
#   0 = background, 1 = RV, 2 = Myo, 3 = LV
BETTI_TARGETS = {
    0: {'b0': 1, 'b1': 0},   # background (not used for topology eval)
    1: {'b0': 1, 'b1': 0},   # RV cavity
    2: {'b0': 1, 'b1': 1},   # Myocardium (ring shape → 1 hole)
    3: {'b0': 1, 'b1': 0},   # LV cavity
}


def compute_all_class_trust_maps(seg_mask: np.ndarray,
                                  n_classes: int = 4,
                                  ) -> np.ndarray:
    """
    Produce a (H, W) trust map aggregated across all foreground classes.
    Trust at each pixel = min over class trust maps (any violation → low trust).

    Parameters
    ----------
    seg_mask : (H, W) integer label map (0..K-1)

    Returns
    -------
    trust_map : (H, W) float32 ∈ [0,1]
    """
    H, W = seg_mask.shape
    trust_map = np.ones((H, W), dtype=np.float32)

    for c in range(1, n_classes):   # skip background
        if c not in BETTI_TARGETS:
            continue
        binary = (seg_mask == c).astype(np.uint8)
        if binary.sum() == 0:
            continue
        b0 = BETTI_TARGETS[c]['b0']
        b1 = BETTI_TARGETS[c]['b1']
        tm = make_trust_map(binary, b0, b1)
        trust_map = np.minimum(trust_map, tm)

    return trust_map


# ---------------------------------------------------------------------------
# Betti error metric (for evaluation)
# ---------------------------------------------------------------------------

def betti_error_metric(pred_mask: np.ndarray,
                       n_classes: int = 4) -> Dict[int, float]:
    """
    Compute Δβ = |β₀(ŷ) - β₀*| + |β₁(ŷ) - β₁*|  per class.

    Returns dict {class_id: delta_beta}.
    """
    errors = {}
    for c in range(1, n_classes):
        if c not in BETTI_TARGETS:
            continue
        binary = (pred_mask == c).astype(np.uint8)
        if binary.sum() == 0:
            errors[c] = float(BETTI_TARGETS[c]['b0'] + BETTI_TARGETS[c]['b1'])
            continue
        b0, b1 = compute_betti_numbers(binary, c)
        b0s = BETTI_TARGETS[c]['b0']
        b1s = BETTI_TARGETS[c]['b1']
        errors[c] = abs(b0 - b0s) + abs(b1 - b1s)
    return errors
