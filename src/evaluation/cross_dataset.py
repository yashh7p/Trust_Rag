"""Cross-dataset evaluation protocol testing generalization across unseen domains."""
from __future__ import annotations

import logging
from typing import Sequence
import pandas as pd

from src.datasets.base_dataset import BaseDatasetLoader, DatasetRecord
from src.datasets.dataset_registry import get_dataset_loader
from member_b.benchmark import compute_evaluation_metrics, LABELS
from member_b.verifier import VerificationEngine

logger = logging.getLogger(__name__)


def evaluate_cross_dataset(
    source_dataset: str,
    target_dataset: str,
    engine: VerificationEngine,
    target_split: str = "dev",
    limit: int | None = 50,
) -> dict:
    """Evaluate a verifier on an out-of-domain target dataset."""
    target_loader = get_dataset_loader(target_dataset)
    target_records = target_loader.load(split=target_split, limit=limit)

    if not target_records:
        return {"error": f"No records loaded from target dataset {target_dataset}"}

    y_true = []
    y_pred = []
    actions = []
    latencies = []
    import time

    for r in target_records:
        # SciFact and FEVER labels are compatible (supported, contradicted, insufficient)
        if r.true_label not in LABELS:
            continue

        passages = r.evidence_passages
        t0 = time.perf_counter()
        res = engine.verify_claim(r.claim, passages)
        latency = (time.perf_counter() - t0) * 1000.0

        y_true.append(r.true_label)
        y_pred.append(res["status"])
        actions.append(res["action"])
        latencies.append(latency)

    metrics = compute_evaluation_metrics(y_true, y_pred, actions=actions)
    metrics["source_domain"] = source_dataset
    metrics["target_domain"] = target_dataset
    metrics["target_split"] = target_split
    metrics["avg_latency_ms"] = float(pd.Series(latencies).mean()) if latencies else 0.0

    return metrics

