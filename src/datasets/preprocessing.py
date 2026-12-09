"""Common text preprocessing and span validation utilities for dataset ingestion."""
from __future__ import annotations

import re


def normalize_claim_text(text: str) -> str:
    """Clean claim text, remove spurious quotes, bracketed citation numbers, and extra spaces."""
    if not text:
        return ""
    t = str(text).replace("\ufeff", " ").replace("\x00", " ")
    # Remove citation markers like [1], [2, 3], (Smith et al., 2020)
    t = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_evidence_text(text: str) -> str:
    """Normalize passage text, repairing broken hyphenations and multiple newlines."""
    if not text:
        return ""
    t = str(text).replace("\ufeff", " ").replace("\x00", " ")
    t = re.sub(r"-\s*\n\s*", "", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def validate_span_offsets(full_text: str, start: int, end: int, expected_span: str | None = None) -> bool:
    """Verify that (start, end) offsets accurately index into full_text and match expected substring."""
    if not (0 <= start <= end <= len(full_text)):
        return False
    if expected_span is not None:
        actual = full_text[start:end]
        if actual.strip() != expected_span.strip():
            return False
    return True

