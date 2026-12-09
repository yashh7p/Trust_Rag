"""Calibration evaluation utilities across dataset partitions."""
from __future__ import annotations

import logging
from typing import Sequence
import numpy as np
import pandas as pd

from member_b.calibration import compute_ece, compute_brier_score, compute_nll

logger = logging.getLogger(__name__)


def evaluate_calibration_metrics(
    y_true_indices: Sequence[int],
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute ECE, multi-class Brier score, and NLL from true class indices and predicted probabilities.
    
    Args:
        y_true_indices: 1D array-like of true class integer indices (0..C-1).
        probabilities: 2D array of shape (N, C) containing predicted class probabilities.
        n_bins: Number of confidence bins for ECE calculation.
    """
    probs = np.asarray(probabilities, dtype=float)
    y_true = np.asarray(y_true_indices, dtype=int)

    if len(y_true) == 0 or probs.size == 0:
        return {"ece": 0.0, "brier": 0.0, "nll": 0.0}

    # Normalize if needed
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    probs = probs / row_sums

    ece = compute_ece(probs, y_true, n_bins=n_bins)
    brier = compute_brier_score(probs, y_true)
    nll = compute_nll(probs, y_true)

    return {
        "ece": float(ece),
        "brier": float(brier),
        "nll": float(nll),
    }


def compute_reliability_bins(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    n_bins: int = 10,
) -> list[dict[str, float]]:
    """Compute empirical accuracy vs mean confidence across equal-width confidence bins."""
    confs = np.asarray(confidences, dtype=float)
    corr = np.asarray(correctness, dtype=float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    results = []

    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = (confs >= low) & (confs <= high) if i == n_bins - 1 else (confs >= low) & (confs < high)
        n_samples = int(np.sum(mask))
        if n_samples > 0:
            mean_conf = float(np.mean(confs[mask]))
            acc = float(np.mean(corr[mask]))
        else:
            mean_conf = float((low + high) / 2.0)
            acc = 0.0

        results.append({
            "bin_idx": i,
            "bin_lower": float(low),
            "bin_upper": float(high),
            "n_samples": n_samples,
            "mean_confidence": mean_conf,
            "accuracy": acc,
            "gap": float(abs(acc - mean_conf)) if n_samples > 0 else 0.0,
        })

    return results

