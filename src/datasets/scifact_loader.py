"""SciFact scientific claim verification dataset loader (Allen Institute for AI).

Official schema:
- Claims JSONL (claims_train.jsonl / claims_dev.jsonl): id, claim, evidence, cited_doc_ids
- Corpus JSONL (corpus.jsonl): doc_id, title, abstract (list of sentence strings)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .base_dataset import BaseDatasetLoader, DatasetRecord, DatasetStats
from .label_mapping import map_scifact_label
from .preprocessing import normalize_claim_text, normalize_evidence_text
from .dataset_validation import validate_records_integrity


class SciFactLoader(BaseDatasetLoader):
    """Loader for the SciFact scientific claim verification benchmark."""

    @property
    def name(self) -> str:
        return "scifact"

    def _load_corpus(self, corpus_path: Path) -> dict[int, dict]:
        """Load corpus.jsonl into a dictionary keyed by doc_id."""
        corpus = {}
        if not corpus_path.exists():
            return corpus
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                doc_id = int(item.get("doc_id", item.get("id", 0)))
                corpus[doc_id] = {
                    "title": item.get("title", ""),
                    "abstract": item.get("abstract", []),
                }
        return corpus

    def validate_schema(self, raw_record: dict) -> bool:
        """Validate SciFact raw claim record."""
        return isinstance(raw_record, dict) and "id" in raw_record and "claim" in raw_record

    def load(self, split: str = "dev", limit: int | None = None) -> list[DatasetRecord]:
        """Load SciFact claims and link with abstract sentences from corpus."""
        claims_file = self.data_dir / "scifact" / f"claims_{split}.jsonl"
        corpus_file = self.data_dir / "scifact" / "corpus.jsonl"

        if not claims_file.exists():
            # Check fallback in data/scifact or directly in data_dir
            claims_file = self.data_dir / f"claims_{split}.jsonl"
            corpus_file = self.data_dir / "corpus.jsonl"

        if not claims_file.exists():
            return []

        corpus = self._load_corpus(corpus_file)
        records = []

        with open(claims_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                if not self.validate_schema(raw):
                    continue

                ex_id = f"scifact_{raw['id']}"
                claim = normalize_claim_text(raw["claim"])
                raw_ev = raw.get("evidence", {})

                passages = []
                assigned_label = "insufficient"

                if isinstance(raw_ev, dict) and raw_ev:
                    for doc_id_str, ev_items in raw_ev.items():
                        doc_id = int(doc_id_str)
                        doc_info = corpus.get(doc_id, {})
                        abstract_sentences = doc_info.get("abstract", [])
                        title = doc_info.get("title", "")

                        for item in ev_items:
                            label_str = item.get("label", "")
                            if label_str:
                                try:
                                    assigned_label = map_scifact_label(label_str)
                                except ValueError:
                                    assigned_label = "insufficient"

                            sentences_idx = item.get("sentences", [])
                            selected_texts = [
                                abstract_sentences[i] for i in sentences_idx
                                if 0 <= i < len(abstract_sentences)
                            ]
                            if not selected_texts and abstract_sentences:
                                selected_texts = abstract_sentences
                            p_text = " ".join(selected_texts) if selected_texts else title

                            if p_text:
                                passages.append({
                                    "chunk_id": f"scifact_doc_{doc_id}",
                                    "text": normalize_evidence_text(p_text),
                                    "source": f"SciFact Doc {doc_id}: {title}" if title else f"SciFact Doc {doc_id}",
                                    "page": None,
                                })
                elif not raw_ev:
                    # Claims without evidence in dev set are NOT ENOUGH INFO / insufficient
                    assigned_label = "insufficient"
                    cited_ids = raw.get("cited_doc_ids", [])
                    for c_id in cited_ids[:2]:
                        doc_info = corpus.get(int(c_id), {})
                        if doc_info.get("abstract"):
                            passages.append({
                                "chunk_id": f"scifact_doc_{c_id}",
                                "text": normalize_evidence_text(" ".join(doc_info["abstract"])),
                                "source": f"SciFact Doc {c_id}: {doc_info.get('title', '')}",
                                "page": None,
                            })

                record = DatasetRecord(
                    example_id=ex_id,
                    claim=claim,
                    evidence_passages=passages,
                    true_label=assigned_label,
                    dataset_name="scifact",
                    split=split,
                    metadata={"doc_ids": list(raw_ev.keys()) if isinstance(raw_ev, dict) else []},
                )
                records.append(record)

                if limit and len(records) >= limit:
                    break

        return records

    def get_stats(self, split: str = "dev") -> DatasetStats:
        records = self.load(split=split)
        return validate_records_integrity(records, dataset_name="scifact", split=split)
