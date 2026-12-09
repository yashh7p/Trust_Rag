"""Unit tests for evaluation modules: cross-dataset, OOD, selective abstention, error analysis."""
import pandas as pd
import pytest
from unittest.mock import MagicMock

from src.evaluation.ood_detection import compute_prediction_entropy, estimate_ood_signal
from src.evaluation.selective_abstention import compute_risk_coverage_curve, sweep_threshold_sensitivity
from src.evaluation.error_analysis import extract_error_cases
from src.evaluation.calibration_eval import evaluate_calibration_metrics, compute_reliability_bins



def test_compute_prediction_entropy():
    # Uniform distribution has maximum normalized entropy (1.0)
    uniform = [1/3, 1/3, 1/3]
    h_max = compute_prediction_entropy(uniform)
    assert pytest.approx(h_max, abs=1e-3) == 1.0

    # Sharp distribution has low entropy
    sharp = [0.98, 0.01, 0.01]
    h_low = compute_prediction_entropy(sharp)
    assert h_low < 0.20


def test_estimate_ood_signal():
    # Ambiguous scores -> high uncertainty
    ambiguous = {"entailment": 0.35, "contradiction": 0.33, "neutral": 0.32}
    signal = estimate_ood_signal(ambiguous)
    assert signal["uncertainty_level"] == "high"
    assert signal["is_ood_estimate"] is True

    # Decisive scores -> low uncertainty
    decisive = {"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03}
    sig_low = estimate_ood_signal(decisive)
    assert sig_low["uncertainty_level"] == "low"
    assert sig_low["is_ood_estimate"] is False


def test_selective_abstention_curve():
    y_true = ["supported", "contradicted", "insufficient", "supported"]
    y_pred = ["supported", "contradicted", "supported", "supported"]
    confs = [0.90, 0.85, 0.70, 0.95]

    curve = compute_risk_coverage_curve(y_true, y_pred, confs, threshold_steps=5)
    assert len(curve["thresholds"]) == 5
    assert len(curve["coverages"]) == 5
    assert len(curve["risks"]) == 5

    table = sweep_threshold_sensitivity(y_true, y_pred, confs)
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 11


def test_error_analysis():
    df = pd.DataFrame([
        {"example_id": "1", "true_label": "contradicted", "predicted_label": "supported"},  # False acceptance
        {"example_id": "2", "true_label": "supported", "predicted_label": "contradicted"},    # False rejection
        {"example_id": "3", "true_label": "supported", "predicted_label": "supported"},       # Correct
    ])
    cases = extract_error_cases(df)
    assert len(cases["all_errors"]) == 2
    assert len(cases["false_acceptances"]) == 1
    assert cases["false_acceptances"].iloc[0]["example_id"] == "1"
    assert len(cases["false_rejections"]) == 1
    assert cases["false_rejections"].iloc[0]["example_id"] == "2"


def test_calibration_evaluation():
    import numpy as np
    # 3 classes: 0, 1, 2
    y_true = [0, 1, 2, 0]
    probs = np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
        [0.2, 0.2, 0.6],
        [0.9, 0.05, 0.05],
    ])
    metrics = evaluate_calibration_metrics(y_true, probs, n_bins=5)
    assert "ece" in metrics
    assert "brier" in metrics
    assert "nll" in metrics
    assert 0.0 <= metrics["ece"] <= 1.0

    bins = compute_reliability_bins(
        confidences=[0.8, 0.7, 0.6, 0.9],
        correctness=[True, True, True, True],
        n_bins=5,
    )
    assert len(bins) == 5
    assert bins[4]["n_samples"] >= 1


