"""Abstract base loader and common data containers for external datasets."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
import json


@dataclass
class DatasetRecord:
    """Normalized evaluation or training record."""
    example_id: str
    claim: str
    evidence_passages: list[dict]  # list of {"chunk_id": str, "text": str, "source": str, "page": int|None}
    true_label: str  # supported, contradicted, insufficient, or conflicting (or raw string)
    dataset_name: str
    split: str = "test"  # train, dev, validation, test
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "claim": self.claim,
            "evidence_passages": self.evidence_passages,
            "true_label": self.true_label,
            "dataset_name": self.dataset_name,
            "split": self.split,
            "metadata": self.metadata,
        }


@dataclass
class DatasetStats:
    """Statistical summary of a loaded dataset partition."""
    dataset_name: str
    split: str
    total_records: int
    label_distribution: dict[str, int]
    missing_records: int = 0
    malformed_records: int = 0
    duplicate_records: int = 0
    avg_passages_per_claim: float = 0.0
    source_version: str = "1.0"


class BaseDatasetLoader(ABC):
    """Abstract base class for all dataset loaders."""

    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir or "data/external")

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the dataset (e.g. 'scifact', 'fever', 'ragtruth', 'factscore')."""
        pass

    @abstractmethod
    def load(self, split: str = "test", limit: int | None = None) -> list[DatasetRecord]:
        """Load and normalize records for a given split."""
        pass

    @abstractmethod
    def validate_schema(self, raw_record: dict) -> bool:
        """Check if an individual record complies with the expected dataset schema."""
        pass

    @abstractmethod
    def get_stats(self, split: str = "test") -> DatasetStats:
        """Calculate and return dataset statistics."""
        pass

