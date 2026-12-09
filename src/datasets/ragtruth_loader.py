"""RAGTruth dataset loader (Particle Media).

Evaluates RAG hallucination at both response-level and span-level.
Files:
- response.jsonl: response text, prompt, source_id, hallucination spans (start/end offsets, type)
- source_info.jsonl: retrieved source text corresponding to source_id
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .base_dataset import BaseDatasetLoader, DatasetRecord, DatasetStats
from .preprocessing import normalize_evidence_text, validate_span_offsets
from .dataset_validation import validate_records_integrity


class RAGTruthLoader(BaseDatasetLoader):
    """Loader for the RAGTruth benchmark."""

    @property
    def name(self) -> str:
        return "ragtruth"

    def _load_sources(self, source_info_path: Path) -> dict[str, dict]:
        sources = {}
        if not source_info_path.exists():
            return sources
        with open(source_info_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                sid = str(item.get("source_id", item.get("id", "")))
                sources[sid] = {
                    "source_id": sid,
                    "source_text": item.get("source_text") or item.get("text", ""),
                    "source_title": item.get("source_title", item.get("title", "")),
                }
        return sources

    def validate_schema(self, raw_record: dict) -> bool:
        return isinstance(raw_record, dict) and "response" in raw_record

    def load(self, split: str = "test", limit: int | None = None) -> list[DatasetRecord]:
        """Load RAGTruth responses with joined source passages and span annotations."""
        response_file = self.data_dir / "ragtruth" / "response.jsonl"
        source_file = self.data_dir / "ragtruth" / "source_info.jsonl"

        if not response_file.exists():
            response_file = self.data_dir / "response.jsonl"
            source_file = self.data_dir / "source_info.jsonl"

        if not response_file.exists():
            return []

        sources = self._load_sources(source_file)
        records = []

        with open(response_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                if not self.validate_schema(raw):
                    continue

                rec_split = str(raw.get("split", "test")).lower()
                if split and rec_split != split.lower():
                    continue

                ex_id = f"ragtruth_{raw.get('id', raw.get('prompt_id', len(records)+1))}"
                response_text = str(raw.get("response", ""))
                source_id = str(raw.get("source_id", ""))

                source_data = sources.get(source_id, {})
                source_text = source_data.get("source_text", "")
                source_title = source_data.get("source_title", "")

                passages = []
                if source_text:
                    passages.append({
                        "chunk_id": f"source_{source_id}",
                        "text": normalize_evidence_text(source_text),
                        "source": source_title or f"Source {source_id}",
                        "page": None,
                    })

                # Hallucination spans
                spans = raw.get("labels", raw.get("hallucination_spans", []))
                has_hallucination = bool(spans)
                true_label = "hallucinatory" if has_hallucination else "non_hallucinatory"

                record = DatasetRecord(
                    example_id=ex_id,
                    claim=response_text,
                    evidence_passages=passages,
                    true_label=true_label,
                    dataset_name="ragtruth",
                    split=rec_split,
                    metadata={
                        "source_id": source_id,
                        "spans": spans,
                        "task_type": raw.get("task_type", "summary"),
                        "model": raw.get("model", ""),
                    },
                )
                records.append(record)

                if limit and len(records) >= limit:
                    break

        return records

    def get_stats(self, split: str = "test") -> DatasetStats:
        records = self.load(split=split)
        return validate_records_integrity(records, dataset_name="ragtruth", split=split)

