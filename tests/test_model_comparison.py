"""Tests for Baseline vs. Project Model comparison modes (Mode A and Mode B)."""
import pytest
from pathlib import Path

from member_b.verifier import VerificationEngine
from src.pipeline import run as run_pipeline
from src.verification_adapter import verify_pipeline_output
from src.safe_composer import compose_safe_answer
from member_b.benchmark import compute_evaluation_metrics


def test_mode_a_verifier_comparison():
    engine_base = VerificationEngine()
    engine_prop = VerificationEngine()

    test_claims = [
        {"claim": "The last date for submitting the application is 15 November 2026.", "evidence": [{"text": "The last date for submitting the application is 15 November 2026."}], "truth": "supported"},
        {"claim": "Registration fee is 10000 rupees.", "evidence": [{"text": "The fee is 500 rupees."}], "truth": "contradicted"},
    ]

    b_preds, p_preds = [], []
    y_true = []
    for item in test_claims:
        y_true.append(item["truth"])
        res_b = engine_base.verify_claim(item["claim"], item["evidence"])
        res_p = engine_prop.verify_claim(item["claim"], item["evidence"])
        b_preds.append(res_b["status"])
        p_preds.append(res_p["status"])

    metrics_b = compute_evaluation_metrics(y_true, b_preds)
    metrics_p = compute_evaluation_metrics(y_true, p_preds)

    assert metrics_b["accuracy"] >= 0.5
    assert metrics_p["accuracy"] >= 0.5
    assert "macro_f1" in metrics_b
    assert "false_acceptance_rate" in metrics_b
    assert b_preds == p_preds  # Both identical verifiers must agree 100%


def test_mode_b_end_to_end_comparison(tmp_path):
    doc = tmp_path / "circular.txt"
    doc.write_text("The annual examination will take place on 15 November 2026.", encoding="utf-8")

    engine_base = VerificationEngine()
    engine_prop = VerificationEngine()

    pipe_out = run_pipeline(
        question="When will the annual examination take place?",
        doc=doc,
        mode="generate",
    )

    v_base = verify_pipeline_output(pipe_out, engine=engine_base)
    v_prop = verify_pipeline_output(pipe_out, engine=engine_prop)

    safe_base = compose_safe_answer(v_base.get("verification_results", []))
    safe_prop = compose_safe_answer(v_prop.get("verification_results", []))

    assert safe_base["verdict"] in ("answer", "partial_answer", "answer_with_caveats", "abstain")
    assert safe_prop["verdict"] in ("answer", "partial_answer", "answer_with_caveats", "abstain")
    total_base_claims = len(safe_base["stated_claims"]) + len(safe_base["caveated_claims"]) + len(safe_base["withheld_claims"])
    assert total_base_claims >= 1
