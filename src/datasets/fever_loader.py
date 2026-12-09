"""FEVER (Fact Extraction and VERification) dataset loader.

Supports:
- train.jsonl / dev.jsonl / shared_task_dev.jsonl
- Labels: SUPPORTS, REFUTES, NOT ENOUGH INFO
- Evidence sentence extraction
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .base_dataset import BaseDatasetLoader, DatasetRecord, DatasetStats
from .label_mapping import map_fever_label
from .preprocessing import normalize_claim_text, normalize_evidence_text
from .dataset_validation import validate_records_integrity


class FEVERLoader(BaseDatasetLoader):
    """Loader for the FEVER benchmark dataset."""

    @property
    def name(self) -> str:
        return "fever"

    def validate_schema(self, raw_record: dict) -> bool:
        """Validate FEVER JSONL record structure."""
        if not isinstance(raw_record, dict):
            return False
        has_id = "id" in raw_record or "example_id" in raw_record
        has_claim = "claim" in raw_record or "question" in raw_record
        has_label = "label" in raw_record or "golden_answers" in raw_record or "true_label" in raw_record
        return bool(has_id and has_claim and has_label)


    def load(self, split: str = "dev", limit: int | None = None) -> list[DatasetRecord]:
        """Load FEVER records for a given partition."""
        possible_filenames = [
            f"fever/{split}.jsonl",
            f"fever/shared_task_{split}.jsonl",
            f"fever/paper_{split}.jsonl",
            f"{split}.jsonl",
        ]
        file_path = None
        for fn in possible_filenames:
            candidate = self.data_dir / fn
            if candidate.exists():
                file_path = candidate
                break

        if not file_path:
            return []

        records = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                if not self.validate_schema(raw):
                    continue

                rec_id = raw.get("id") or raw.get("example_id")
                ex_id = f"fever_{rec_id}"
                raw_claim = raw.get("claim") or raw.get("question") or ""
                claim = normalize_claim_text(raw_claim)
                
                raw_label = raw.get("label")
                if not raw_label and isinstance(raw.get("golden_answers"), list) and raw["golden_answers"]:
                    raw_label = raw["golden_answers"][0]
                raw_label = str(raw_label or "").strip()


                try:
                    true_label = map_fever_label(raw_label)
                except ValueError:
                    continue

                # Evidence parsing
                passages = []
                raw_evidence = raw.get("evidence", [])
                evidence_text = raw.get("evidence_text") or raw.get("evidence_sentence")

                if evidence_text:
                    passages.append({
                        "chunk_id": f"fever_ev_{raw['id']}",
                        "text": normalize_evidence_text(evidence_text),
                        "source": f"FEVER Document {raw.get('source', '')}".strip(),
                        "page": None,
                    })
                elif isinstance(raw_evidence, list):
                    # Standard nested FEVER evidence structure: [[annotation_id, ev_id, wiki_url, line_no]]
                    for item_set in raw_evidence:
                        if isinstance(item_set, list):
                            for ev in item_set:
                                if isinstance(ev, list) and len(ev) >= 4:
                                    wiki_url = ev[2]
                                    line_no = ev[3]
                                    if wiki_url is not None:
                                        passages.append({
                                            "chunk_id": f"wiki_{wiki_url}_{line_no}",
                                            "text": f"Wikipedia: {wiki_url.replace('_', ' ')} (Line {line_no})",
                                            "source": wiki_url,
                                            "page": line_no,
                                        })

                record = DatasetRecord(
                    example_id=ex_id,
                    claim=claim,
                    evidence_passages=passages,
                    true_label=true_label,
                    dataset_name="fever",
                    split=split,
                    metadata={"raw_label": raw_label},
                )
                records.append(record)

                if limit and len(records) >= limit:
                    break

        return records

    def get_stats(self, split: str = "dev") -> DatasetStats:
        records = self.load(split=split)
        return validate_records_integrity(records, dataset_name="fever", split=split)

