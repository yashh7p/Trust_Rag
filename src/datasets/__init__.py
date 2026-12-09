"""Modular dataset integration layer for RAGTruth, SciFact, FEVER, and FActScore."""
from .base_dataset import BaseDatasetLoader, DatasetRecord, DatasetStats
from .label_mapping import (
    APPLICATION_VERIFICATION_LABELS,
    FEVER_TO_APP_MAP,
    SCIFACT_TO_APP_MAP,
    map_fever_label,
    map_scifact_label,
    map_nli_score_to_status,
)
from .preprocessing import normalize_claim_text, normalize_evidence_text, validate_span_offsets
from .dataset_validation import check_split_leakage, detect_duplicate_records, validate_records_integrity
from .scifact_loader import SciFactLoader
from .fever_loader import FEVERLoader
from .ragtruth_loader import RAGTruthLoader
from .factscore_adapter import FActScoreAdapter, FActScoreResult, AtomicFact
from .dataset_registry import get_dataset_loader, list_available_datasets, LOADER_REGISTRY

__all__ = [
    "BaseDatasetLoader",
    "DatasetRecord",
    "DatasetStats",
    "APPLICATION_VERIFICATION_LABELS",
    "FEVER_TO_APP_MAP",
    "SCIFACT_TO_APP_MAP",
    "map_fever_label",
    "map_scifact_label",
    "map_nli_score_to_status",
    "normalize_claim_text",
    "normalize_evidence_text",
    "validate_span_offsets",
    "check_split_leakage",
    "detect_duplicate_records",
    "validate_records_integrity",
    "SciFactLoader",
    "FEVERLoader",
    "RAGTruthLoader",
    "FActScoreAdapter",
    "FActScoreResult",
    "AtomicFact",
    "get_dataset_loader",
    "list_available_datasets",
    "LOADER_REGISTRY",
]

