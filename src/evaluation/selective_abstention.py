"""Selective classification, coverage analysis, and threshold sensitivity curves."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_risk_coverage_curve(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
    threshold_steps: int = 20,
) -> dict:
    """Compute risk vs. coverage curve across confidence thresholds.

    - Coverage: |{claims with conf >= tau}| / N_total
    - Selective Risk: |{incorrect predictions among covered}| / |covered|
    """
    y_true_arr = np.asarray([str(y).strip().lower() for y in y_true])
    y_pred_arr = np.asarray([str(y).strip().lower() for y in y_pred])
    conf_arr = np.asarray(confidences, dtype=float)

    n_total = len(y_true_arr)
    if n_total == 0:
        return {"thresholds": [], "coverages": [], "risks": []}

    thresholds = np.linspace(0.0, 1.0, threshold_steps)
    coverages = []
    risks = []

    for tau in thresholds:
        covered_mask = conf_arr >= tau
        n_covered = np.sum(covered_mask)

        if n_covered == 0:
            coverage = 0.0
            risk = 0.0
        else:
            coverage = float(n_covered / n_total)
            covered_trues = y_true_arr[covered_mask]
            covered_preds = y_pred_arr[covered_mask]
            errors = np.sum(covered_trues != covered_preds)
            risk = float(errors / n_covered)

        coverages.append(round(coverage, 4))
        risks.append(round(risk, 4))

    return {
        "thresholds": [round(float(t), 3) for t in thresholds],
        "coverages": coverages,
        "risks": risks,
    }


def sweep_threshold_sensitivity(
    y_true: list[str],
    y_pred: list[str],
    confidences: list[float],
) -> pd.DataFrame:
    """Tabular threshold sensitivity analysis."""
    curve = compute_risk_coverage_curve(y_true, y_pred, confidences, threshold_steps=11)
    df = pd.DataFrame({
        "Confidence Threshold (tau)": curve["thresholds"],
        "Coverage": [f"{c:.1%}" for c in curve["coverages"]],
        "Selective Risk (Error Rate)": [f"{r:.1%}" for r in curve["risks"]],
    })
    return df

