"""Registry for discovering, instantiating, and caching dataset loaders."""
from __future__ import annotations

from pathlib import Path
from typing import Type

from .base_dataset import BaseDatasetLoader
from .scifact_loader import SciFactLoader
from .fever_loader import FEVERLoader
from .ragtruth_loader import RAGTruthLoader
from .factscore_adapter import FActScoreAdapter

LOADER_REGISTRY: dict[str, Type[BaseDatasetLoader]] = {
    "scifact": SciFactLoader,
    "fever": FEVERLoader,
    "ragtruth": RAGTruthLoader,
    "factscore": FActScoreAdapter,
}


def get_dataset_loader(dataset_name: str, data_dir: str | Path | None = None) -> BaseDatasetLoader:
    """Retrieve an instantiated loader for the specified dataset."""
    key = str(dataset_name).strip().lower()
    if key not in LOADER_REGISTRY:
        raise KeyError(f"Unknown dataset '{dataset_name}'. Available: {list(LOADER_REGISTRY.keys())}")
    loader_cls = LOADER_REGISTRY[key]
    return loader_cls(data_dir=data_dir)


def list_available_datasets() -> list[str]:
    """List all registered dataset keys."""
    return list(LOADER_REGISTRY.keys())

