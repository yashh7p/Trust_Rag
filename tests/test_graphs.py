"""Unit tests for automatic output graphs and evaluation graphs."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.graphs.claim_graphs import (
    plot_claim_confidences,
    plot_category_distribution,
    plot_evidence_distribution,
    plot_model_agreement,
    plot_individual_model_comparison,
)
from src.graphs.evaluation_graphs import (
    plot_model_comparison_bars,
    plot_confusion_matrix,
    plot_risk_coverage,
    plot_reliability_diagram,
    plot_dataset_wise_comparison,
)
from src.graphs.export_utils import figure_to_png_bytes, figure_to_pdf_bytes


@pytest.fixture
def sample_verification_results():
    return [
        {
            "claim_id": "C1",
            "claim": "The deadline is 15 November 2026.",
            "status": "supported",
            "action": "state",
            "confidence": 0.88,
            "supporting_passages": ["chunk_1"],
            "contradicting_passages": [],
            "candidate_evidence": [{"chunk_id": "chunk_1", "text": "Notice says deadline 15 Nov."}],
        },
        {
            "claim_id": "C2",
            "claim": "The fee is 500 rupees.",
            "status": "contradicted",
            "action": "withhold",
            "confidence": 0.92,
            "supporting_passages": [],
            "contradicting_passages": ["chunk_2"],
            "candidate_evidence": [{"chunk_id": "chunk_2", "text": "Fee is 1500 rupees."}],
        },
        {
            "claim_id": "C3",
            "claim": "Sports exemptions apply automatically.",
            "status": "insufficient",
            "action": "withhold",
            "confidence": 0.45,
            "supporting_passages": [],
            "contradicting_passages": [],
            "candidate_evidence": [{"chunk_id": "chunk_3", "text": "Attendance is 75%."}],
        },
        {
            "claim_id": "C4",
            "claim": "The proposal date is 20 November.",
            "status": "conflicting",
            "action": "caveat",
            "confidence": 0.74,
            "supporting_passages": ["chunk_4"],
            "contradicting_passages": ["chunk_5"],
            "candidate_evidence": [{"chunk_id": "chunk_4", "text": "Notice A says 20 Nov."}, {"chunk_id": "chunk_5", "text": "Notice B says 15 Nov."}],
        },
    ]


def test_claim_confidences_with_data(sample_verification_results):
    fig = plot_claim_confidences(sample_verification_results)
    assert isinstance(fig, plt.Figure)
    png_bytes = figure_to_png_bytes(fig)
    assert len(png_bytes) > 0
    plt.close(fig)


def test_claim_confidences_empty():
    fig = plot_claim_confidences([])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_category_distribution_with_data(sample_verification_results):
    fig = plot_category_distribution(sample_verification_results)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_category_distribution_empty():
    fig = plot_category_distribution([])
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_evidence_distribution_with_data(sample_verification_results):
    fig = plot_evidence_distribution(sample_verification_results)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_model_agreement_and_comparison(sample_verification_results):
    proposed_results = [
        dict(r, confidence=r["confidence"] + 0.05, status=r["status"])
        for r in sample_verification_results
    ]
    # change one status for disagreement
    proposed_results[2]["status"] = "contradicted"

    fig_agree = plot_model_agreement(sample_verification_results, proposed_results)
    assert isinstance(fig_agree, plt.Figure)
    plt.close(fig_agree)

    fig_comp = plot_individual_model_comparison(sample_verification_results, proposed_results)
    assert isinstance(fig_comp, plt.Figure)
    pdf_bytes = figure_to_pdf_bytes(fig_comp)
    assert len(pdf_bytes) > 0
    plt.close(fig_comp)


def test_evaluation_graphs():
    models_data = {
        "Baseline": {"accuracy": 0.85, "macro_precision": 0.82, "macro_recall": 0.80, "macro_f1": 0.81},
        "Project Model": {"accuracy": 0.90, "macro_precision": 0.88, "macro_recall": 0.87, "macro_f1": 0.875},
    }
    fig_bars = plot_model_comparison_bars(models_data)
    assert isinstance(fig_bars, plt.Figure)
    plt.close(fig_bars)

    cm = [[10, 1, 0, 0], [0, 12, 1, 0], [1, 0, 8, 2], [0, 1, 1, 9]]
    labels = ["supported", "contradicted", "insufficient", "conflicting"]
    fig_cm = plot_confusion_matrix(cm, labels)
    assert isinstance(fig_cm, plt.Figure)
    plt.close(fig_cm)

    fig_rc = plot_risk_coverage([0.2, 0.4, 0.6, 0.8, 1.0], [0.02, 0.04, 0.07, 0.12, 0.18])
    assert isinstance(fig_rc, plt.Figure)
    plt.close(fig_rc)

    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.9, 0.0], [0.4, 0.3, 0.3]])
    y_true = np.array([0, 1, 0])
    fig_rel = plot_reliability_diagram(probs, y_true, n_bins=5)
    assert isinstance(fig_rel, plt.Figure)
    plt.close(fig_rel)

    ds_metrics = {
        "SciFact": {"accuracy": 0.88, "macro_f1": 0.86},
        "FEVER": {"accuracy": 0.84, "macro_f1": 0.83},
    }
    fig_ds = plot_dataset_wise_comparison(ds_metrics)
    assert isinstance(fig_ds, plt.Figure)
    plt.close(fig_ds)

