"""Explicit and validated label mappings between research datasets and application verification statuses.

Prevents silent label corruption and documents semantic boundary distinctions:
- FEVER 3-class (SUPPORTS, REFUTES, NOT ENOUGH INFO)
- SciFact 2/3-class (SUPPORT, CONTRADICT, NOINFO)
- RAGTruth hallucination spans (Evident Conflict, Subtle Conflict, Baseless Info)
- FActScore atomic fact support (Supported vs. Not Supported)
"""
from __future__ import annotations

from typing import Any

# Canonical application verification label space
APPLICATION_VERIFICATION_LABELS = ("supported", "contradicted", "insufficient", "conflicting")

# FEVER mapping
FEVER_TO_APP_MAP = {
    "supports": "supported",
    "refutes": "contradicted",
    "not enough info": "insufficient",
    "not_enough_info": "insufficient",
}

# SciFact mapping
SCIFACT_TO_APP_MAP = {
    "support": "supported",
    "contradict": "contradicted",
    "noinfo": "insufficient",
    "not_enough_info": "insufficient",
}


def map_fever_label(raw_label: str) -> str:
    """Map FEVER label to application verification label.
    
    Raises ValueError for unrecognized or unlabelled records.
    """
    clean = str(raw_label).strip().lower()
    if clean in FEVER_TO_APP_MAP:
        return FEVER_TO_APP_MAP[clean]
    raise ValueError(f"Unrecognized FEVER label {raw_label!r}. Allowed: {list(FEVER_TO_APP_MAP.keys())}")


def map_scifact_label(raw_label: str) -> str:
    """Map SciFact label to application verification label.
    
    Raises ValueError for unrecognized or unlabelled records.
    """
    clean = str(raw_label).strip().lower()
    if clean in SCIFACT_TO_APP_MAP:
        return SCIFACT_TO_APP_MAP[clean]
    raise ValueError(f"Unrecognized SciFact label {raw_label!r}. Allowed: {list(SCIFACT_TO_APP_MAP.keys())}")


def map_nli_score_to_status(scores: dict[str, float], entail_thresh: float = 0.60, contra_thresh: float = 0.60) -> str:
    """Translate raw 3-class NLI probabilities (entailment, contradiction, neutral) to verification status."""
    e = float(scores.get("entailment", 0.0))
    c = float(scores.get("contradiction", 0.0))
    n = float(scores.get("neutral", 0.0))

    if e >= entail_thresh and c >= contra_thresh:
        return "conflicting"
    elif e >= entail_thresh:
        return "supported"
    elif c >= contra_thresh:
        return "contradicted"
    else:
        return "insufficient"

