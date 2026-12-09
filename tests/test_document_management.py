"""Tests for document upload, multi-document ingestion, and error handling."""
import pytest
from io import BytesIO
from pathlib import Path

from src.ingestion import load_document, DocumentIngestionError
from src.pipeline import run as run_pipeline
from src.config import SETTINGS


def test_txt_single_document_ingestion(tmp_path):
    p = tmp_path / "sample.txt"
    p.write_text("Paragraph one about policy.\n\nParagraph two with facts.", encoding="utf-8")
    doc = load_document(p)
    assert doc["file_type"] == "txt"
    assert len(doc["sections"]) == 2
    assert doc["sections"][0]["paragraph"] == 1
    assert doc["sections"][1]["paragraph"] == 2


def test_empty_document_rejection(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("   \n\n   ", encoding="utf-8")
    with pytest.raises(DocumentIngestionError, match="empty after text cleaning"):
        load_document(p)


def test_unsupported_file_type_rejection(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("a,b,c", encoding="utf-8")
    with pytest.raises(DocumentIngestionError, match="Unsupported file type"):
        load_document(p)


def test_multi_document_pipeline_integration(tmp_path):
    doc1 = tmp_path / "notice1.txt"
    doc1.write_text("The annual examination will begin on 10 May 2026.", encoding="utf-8")

    doc2 = tmp_path / "notice2.txt"
    doc2.write_text("Registration fees must be paid before 1 May 2026.", encoding="utf-8")

    output = run_pipeline(
        question="When does the exam begin?",
        doc=[doc1, doc2],
        mode="generate",
    )
    assert "notice1.txt" in output["source"]
    assert "notice2.txt" in output["source"]
    assert output["metadata"]["chunk_count"] >= 2
    # Verify provenance across sections
    chunk_sources = {c["source"] for c in output["chunks"]}
    assert "notice1.txt" in chunk_sources
    assert "notice2.txt" in chunk_sources


def test_file_size_limit_rejection(monkeypatch):
    import dataclasses
    import src.ingestion as ing_mod
    mock_settings = dataclasses.replace(SETTINGS, max_upload_size_bytes=100)
    monkeypatch.setattr(ing_mod, "SETTINGS", mock_settings)
    huge_payload = BytesIO(b"x" * 200)
    huge_payload.name = "huge.txt"
    with pytest.raises(DocumentIngestionError, match="exceeds maximum allowed file size"):
        load_document(huge_payload)


def test_corrupted_pdf_rejection():
    fake_pdf = BytesIO(b"not a valid pdf content header")
    fake_pdf.name = "broken.pdf"
    with pytest.raises(DocumentIngestionError, match="Could not parse PDF"):
        load_document(fake_pdf)
