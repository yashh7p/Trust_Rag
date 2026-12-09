"""Uncertainty and out-of-distribution (OOD) indicators.

Computes normalized predictive entropy and margin indicators.
Documents explicitly that these metrics are estimates, not proof of factual falsity.
"""
from __future__ import annotations

import numpy as np


def compute_prediction_entropy(probs: Sequence[float] | np.ndarray) -> float:
    """Compute Shannon entropy normalized by log(3) for 3-class NLI:
    
    H_norm = - sum(p * log(p)) / log(3) in range [0.0, 1.0]
    Higher entropy indicates higher uncertainty / ambiguity.
    """
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 1e-12, 1.0)
    p = p / np.sum(p)
    raw_entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(len(p))
    return float(raw_entropy / max_entropy) if max_entropy > 0 else 0.0


def estimate_ood_signal(scores: dict[str, float]) -> dict:
    """Estimate OOD / uncertainty signal from NLI output scores.

    Notice: This indicator is an estimate of verifier uncertainty,
    not conclusive proof that the premise or claim is factually false.
    """
    prob_vals = [float(scores.get(k, 0.0)) for k in ("contradiction", "entailment", "neutral")]
    entropy = compute_prediction_entropy(prob_vals)

    sorted_p = sorted(prob_vals, reverse=True)
    margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else 1.0

    # High entropy (> 0.75) and low margin (< 0.20) indicate high uncertainty / likely OOD
    is_uncertain = (entropy > 0.75) or (margin < 0.20)

    return {
        "normalized_entropy": round(entropy, 4),
        "confidence_margin": round(margin, 4),
        "uncertainty_level": "high" if is_uncertain else ("moderate" if entropy > 0.50 else "low"),
        "is_ood_estimate": is_uncertain,
        "disclaimer": "Uncertainty estimate only; not proof of falsity.",
    }

