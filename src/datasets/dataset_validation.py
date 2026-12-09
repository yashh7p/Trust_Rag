"""Dataset validation layer checking schemas, split segregation, and duplicate claims."""
from __future__ import annotations

import hashlib
from typing import Sequence
from .base_dataset import DatasetRecord, DatasetStats


def check_split_leakage(train_records: Sequence[DatasetRecord], test_records: Sequence[DatasetRecord]) -> list[str]:
    """Verify that no claims or premise-hypothesis pairs leak from training into test partitions."""
    train_claims = {r.claim.strip().lower() for r in train_records}
    leaked = []
    for r in test_records:
        c = r.claim.strip().lower()
        if c in train_claims:
            leaked.append(r.example_id)
    return leaked


def detect_duplicate_records(records: Sequence[DatasetRecord]) -> list[tuple[str, str]]:
    """Detect pairs of records with identical claim and evidence text."""
    seen: dict[str, str] = {}
    duplicates = []
    for r in records:
        ev_concat = " ".join(p.get("text", "") for p in r.evidence_passages)
        key = hashlib.sha256(f"{r.claim.strip().lower()}||{ev_concat.strip().lower()}".encode("utf-8")).hexdigest()
        if key in seen:
            duplicates.append((seen[key], r.example_id))
        else:
            seen[key] = r.example_id
    return duplicates


def validate_records_integrity(records: Sequence[DatasetRecord], dataset_name: str, split: str) -> DatasetStats:
    """Validate records against basic integrity rules and return structured statistics."""
    missing = 0
    malformed = 0
    label_dist: dict[str, int] = {}
    total_passages = 0

    for r in records:
        if not r.claim or not r.claim.strip():
            missing += 1
            continue
        if not r.true_label:
            malformed += 1
            continue

        lbl = str(r.true_label).strip().lower()
        label_dist[lbl] = label_dist.get(lbl, 0) + 1
        total_passages += len(r.evidence_passages)

    duplicates = detect_duplicate_records(records)
    avg_passages = (total_passages / len(records)) if records else 0.0

    return DatasetStats(
        dataset_name=dataset_name,
        split=split,
        total_records=len(records),
        label_distribution=label_dist,
        missing_records=missing,
        malformed_records=malformed,
        duplicate_records=len(duplicates),
        avg_passages_per_claim=avg_passages,
    )

