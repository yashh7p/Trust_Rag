"""Tests for >500MB upload limits, multi-file ingestion, and batched inference."""
from __future__ import annotations

import io
from pathlib import Path
import time

from src.config import SETTINGS
from src.ingestion import load_documents
from src.pipeline import run as run_pipeline


def _named_txt(name: str, text: str) -> io.BytesIO:
    buf = io.BytesIO(text.encode("utf-8"))
    buf.name = name
    return buf


def test_upload_limit_exceeds_500mb():
    assert SETTINGS.max_upload_size_bytes > 500 * 1024 * 1024
    assert SETTINGS.max_upload_size_bytes == 1024 * 1024 * 1024
    toml_text = Path(".streamlit/config.toml").read_text(encoding="utf-8")
    assert "maxUploadSize = 1024" in toml_text


def test_multi_file_concurrent_ingestion_and_pipeline():
    docs = [
        _named_txt("policy_a.txt", "The application deadline is May 15, 2026."),
        _named_txt("policy_b.txt", "The non-refundable application fee is 75 dollars."),
        _named_txt("policy_c.txt", "Official transcripts are required from all institutions."),
    ]
    loaded = load_documents(docs)
    assert [d["source"] for d in loaded] == ["policy_a.txt", "policy_b.txt", "policy_c.txt"]

    result = run_pipeline(
        question="What is the application deadline and fee?",
        doc=docs,
        mode="generate",
    )
    assert "policy_a.txt" in result["source"]
    assert "policy_b.txt" in result["source"]
    assert "policy_c.txt" in result["source"]
    assert result["metadata"]["chunk_count"] >= 3


def test_batched_verifier_matches_single_claim():
    from member_b.verifier import VerificationEngine

    class StubNLI:
        def __init__(self):
            self.calls = 0

        def predict_pairs(self, pairs):
            self.calls += 1
            out = []
            for premise, hypothesis in pairs:
                if "May 15" in premise and "May 15" in hypothesis:
                    scores = {"entailment": 0.92, "contradiction": 0.03, "neutral": 0.05}
                elif "75" in premise and "75" in hypothesis:
                    scores = {"entailment": 0.90, "contradiction": 0.04, "neutral": 0.06}
                else:
                    scores = {"entailment": 0.10, "contradiction": 0.10, "neutral": 0.80}
                out.append({
                    "prediction": max(scores, key=scores.get),
                    "scores": scores,
                    "logits": [0.0, 1.0, 0.0],
                })
            return out

    class StubTok:
        name_or_path = "stub-tok"

        def encode(self, text, add_special_tokens=False):
            return text.split()

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(ids)

    nli = StubNLI()
    eng = VerificationEngine(nli=nli, tokenizer=StubTok())
    items = [
        ("The deadline is May 15.", [{"chunk_id": "c1", "text": "The deadline is May 15, 2026."}]),
        ("The fee is 75 dollars.", [{"chunk_id": "c2", "text": "The fee is 75 dollars."}]),
    ]
    batch_res = eng.verify_claims_batch(items)
    assert nli.calls == 1  # single batched NLI call for both claims
    assert len(batch_res) == 2
    assert batch_res[0]["status"] == "supported"
    assert batch_res[1]["status"] == "supported"


def test_chunk_document_merges_paragraphs_to_chunk_size():
    from src.chunking import chunk_document

    # 10 short paragraphs of 20 words each (200 words total)
    sections = [
        {"source": "report.docx", "page": None, "paragraph": i + 1, "text": " ".join([f"w{i}_{j}" for j in range(20)])}
        for i in range(10)
    ]
    chunks_50 = chunk_document(sections, chunk_size=50, overlap=10)
    chunks_150 = chunk_document(sections, chunk_size=150, overlap=20)
    assert len(chunks_50) > len(chunks_150)
    assert chunks_150[0]["word_count"] == 150


def test_multi_document_skips_corrupt_file_with_warning():
    bad_docx = io.BytesIO(b"not a valid zip or docx")
    bad_docx.name = "broken.docx"
    good_txt = _named_txt("valid.txt", "The project submission deadline is December 20, 2026.")

    result = run_pipeline(
        question="What is the project submission deadline?",
        doc=[bad_docx, good_txt],
        mode="generate",
    )
    assert "valid.txt" in result["source"]
    assert any("Skipped 'broken.docx'" in w for w in result["warnings"])
    assert "December 20, 2026" in result["raw_answer"]


def test_plot_individual_model_comparison_handles_zero_confidence():
    import matplotlib.pyplot as plt
    from src.graphs.claim_graphs import plot_individual_model_comparison

    base = [{"claim_id": "C1", "confidence": 0.64, "status": "conflicting"}]
    prop = [{"claim_id": "C1", "confidence": 0.0, "status": "insufficient"}]
    fig = plot_individual_model_comparison(base, prop)
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert "0.64" in texts
    assert "0.00" in texts
    plt.close(fig)
