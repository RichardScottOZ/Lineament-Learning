"""
Structural-Geology Evaluation Metrics for Lineament Detection.

Replaces misleading pixel accuracy (which hits 98% by predicting all zeros!) with:
1. Buffer-Tolerant Lineament Precision / Recall / F1 (within +/- r pixels tolerance)
2. Symmetric Chamfer Distance (mean pixel offset between predicted & ground-truth faults)
3. Strike-Azimuth Rose-Diagram Similarity (length-weighted 0-180 deg trend agreement)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import distance_transform_edt

from .vectorize import LineamentFeature


def compute_buffer_lineament_metrics(
    pred_prob: np.ndarray,
    gt_mask: np.ndarray,
    eval_mask: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    buffer_px: int = 3,
) -> Dict[str, float]:
    """
    Compute buffer-tolerant lineament Precision, Recall, F1, IoU, and Symmetric Chamfer Distance.

    A predicted fault pixel counts as True Positive if it lies within `buffer_px` Euclidean
    pixels of any ground-truth fault pixel; a GT pixel counts as recalled if within `buffer_px`
    of any predicted fault pixel.
    """
    pred_bin = np.asarray(pred_prob, dtype=np.float32) >= threshold
    gt_bin = np.asarray(gt_mask, dtype=np.float32) > 0.5

    if eval_mask is not None:
        em = np.asarray(eval_mask, dtype=bool)
        pred_bin = pred_bin & em
        gt_bin = gt_bin & em

    n_pred = int(pred_bin.sum())
    n_gt = int(gt_bin.sum())

    if n_pred == 0 and n_gt == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_dice": 1.0, "chamfer_px": 0.0, "pred_px": 0, "gt_px": 0}
    if n_pred == 0 or n_gt == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_dice": 0.0, "chamfer_px": float("inf"), "pred_px": n_pred, "gt_px": n_gt}

    dist_to_gt = distance_transform_edt(~gt_bin)
    dist_to_pred = distance_transform_edt(~pred_bin)

    tp_prec = int((dist_to_gt[pred_bin] <= buffer_px).sum())
    tp_rec = int((dist_to_pred[gt_bin] <= buffer_px).sum())

    precision = tp_prec / n_pred
    recall = tp_rec / n_gt
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    exact_inter = int((pred_bin & gt_bin).sum())
    exact_dice = (2.0 * exact_inter) / (n_pred + n_gt)
    chamfer = 0.5 * (float(dist_to_gt[pred_bin].mean()) + float(dist_to_pred[gt_bin].mean()))

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "exact_dice": round(float(exact_dice), 4),
        "chamfer_px": round(float(chamfer), 3),
        "pred_px": n_pred,
        "gt_px": n_gt,
    }


def compute_strike_rose_histogram(
    features: List[LineamentFeature],
    n_bins: int = 18,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a length-weighted strike-azimuth rose histogram over [0, 180) degrees.
    Returns (bin_edges_deg, normalized_weights).
    """
    edges = np.linspace(0.0, 180.0, n_bins + 1)
    if not features:
        return edges, np.zeros(n_bins, dtype=np.float64)
    strikes = np.array([f.strike_deg % 180.0 for f in features], dtype=np.float64)
    weights = np.array([max(f.length_px, 1e-3) for f in features], dtype=np.float64)
    hist, _ = np.histogram(strikes, bins=edges, weights=weights)
    total = float(hist.sum())
    if total > 0:
        hist = hist / total
    return edges, hist


def compute_strike_rose_similarity(
    pred_features: List[LineamentFeature],
    gt_features: List[LineamentFeature],
    n_bins: int = 18,
) -> Dict[str, float]:
    """Compare length-weighted strike rose diagrams via cosine similarity & L1 overlap."""
    _, h_pred = compute_strike_rose_histogram(pred_features, n_bins=n_bins)
    _, h_gt = compute_strike_rose_histogram(gt_features, n_bins=n_bins)
    denom = float(np.linalg.norm(h_pred) * np.linalg.norm(h_gt))
    cos_sim = float(np.dot(h_pred, h_gt) / denom) if denom > 0 else 0.0
    hist_intersection = float(np.minimum(h_pred, h_gt).sum())
    return {
        "rose_cosine_sim": round(cos_sim, 4),
        "rose_intersection": round(hist_intersection, 4),
        "n_pred_lineaments": len(pred_features),
        "n_gt_lineaments": len(gt_features),
    }
