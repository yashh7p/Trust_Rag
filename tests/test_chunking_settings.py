"""Tests for user-adjustable chunking controls and retrieval configurations."""
import pytest
from src.chunking import chunk_text, chunk_document
from src.pipeline import run as run_pipeline
from src.retrieval import retrieve_with_meta


def test_chunking_size_and_overlap_variations():
    text = "word " * 300  # 300 words
    chunks_100 = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks_100) > 1
    assert chunks_100[0]["word_count"] == 100

    chunks_50 = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks_50) > len(chunks_100)
    assert chunks_50[0]["word_count"] == 50


def test_invalid_overlap_rejection():
    with pytest.raises(ValueError, match="Require chunk_size > overlap >= 0"):
        chunk_text("test text", chunk_size=100, overlap=100)

    with pytest.raises(ValueError, match="Require chunk_size > overlap >= 0"):
        chunk_text("test text", chunk_size=100, overlap=120)

    with pytest.raises(ValueError, match="Require chunk_size > overlap >= 0"):
        chunk_text("test text", chunk_size=100, overlap=-5)


def test_chunking_settings_in_pipeline(tmp_path):
    doc = tmp_path / "policy.txt"
    doc.write_text("Sentence one with important facts. " * 30, encoding="utf-8")

    out_1 = run_pipeline(
        question="What facts exist?",
        doc=doc,
        chunk_size=50,
        chunk_overlap=10,
    )
    assert out_1["metadata"]["chunk_size_words"] == 50
    assert out_1["metadata"]["chunk_overlap_words"] == 10

    out_2 = run_pipeline(
        question="What facts exist?",
        doc=doc,
        chunk_size=150,
        chunk_overlap=20,
    )
    assert out_2["metadata"]["chunk_size_words"] == 150
    # Larger chunk size produces fewer chunks
    assert out_1["metadata"]["chunk_count"] > out_2["metadata"]["chunk_count"]


def test_retrieval_method_selection():
    chunks = [
        {"chunk_id": "c1", "text": "Annual registration deadline is 15 November 2026.", "source": "doc"},
        {"chunk_id": "c2", "text": "Late submissions will incur a fine of 500 rupees.", "source": "doc"},
    ]

    # Test TF-IDF method explicitly
    res_tfidf = retrieve_with_meta("deadline 15 November", chunks, top_k=2, method="tfidf")
    assert len(res_tfidf) > 0
    assert res_tfidf[0]["retrieval_method"] == "tfidf"

    # Test top-k constraint
    res_top1 = retrieve_with_meta("deadline", chunks, top_k=1, method="tfidf")
    assert len(res_top1) == 1

    # Test min_threshold
    res_thresh = retrieve_with_meta("unrelated astronauts in space", chunks, top_k=2, method="tfidf", min_threshold=0.99)
    assert len(res_thresh) >= 1  # Fallback keeps top match if all below threshold

