"""FActScore (Fine-grained Atomic Fact Verification) Adapter.

Decomposes text into atomic factual propositions and computes factual precision:
    Factual Precision = (Supported Atomic Facts) / (Total Atomic Facts)

Keeps factual precision isolated from 3-class NLI metrics.
No paid external API required by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import re

from src.claim_extraction import split_sentences, split_compound_clause
from .base_dataset import BaseDatasetLoader, DatasetRecord, DatasetStats
from .dataset_validation import validate_records_integrity


@dataclass
class AtomicFact:
    fact_id: str
    text: str
    is_supported: bool = False
    evidence: str | None = None
    confidence: float = 0.0


@dataclass
class FActScoreResult:
    topic: str
    total_atomic_facts: int
    supported_facts: int
    factual_precision: float
    facts: list[AtomicFact]


class FActScoreAdapter(BaseDatasetLoader):
    """Adapter for fine-grained factual precision benchmarking."""

    @property
    def name(self) -> str:
        return "factscore"

    def decompose_into_atomic_facts(self, text: str) -> list[str]:
        """Decompose text into atomic factual propositions using deterministic linguistic rules."""
        sentences = split_sentences(text)
        atomic_facts = []
        conjunction_pat = re.compile(r",\s+(?:and|but|while|whereas|who|which)\s+", re.IGNORECASE)

        for s in sentences:
            clauses = split_compound_clause(s)
            if len(clauses) == 1 and conjunction_pat.search(s):
                # Split on conjunctions
                parts = conjunction_pat.split(s)
                if all(len(p.split()) >= 3 for p in parts):
                    clauses = [p.strip(" \t\n.,;") + "." for p in parts if p.strip()]

            for c in clauses:
                clean_c = c.strip(" \t\n-•")
                if len(clean_c) >= 5 and clean_c not in atomic_facts:
                    atomic_facts.append(clean_c)
        return atomic_facts

    def evaluate_generation(self, topic: str, generation_text: str, knowledge_sources: Sequence[str], verifier_engine=None) -> FActScoreResult:
        """Evaluate generation against knowledge sources using local NLI verifier without external paid APIs."""
        atomic_strings = self.decompose_into_atomic_facts(generation_text)
        facts = []
        supported_count = 0

        passages = [{"chunk_id": f"ref_{i+1}", "text": p} for i, p in enumerate(knowledge_sources)]

        for i, atom in enumerate(atomic_strings):
            fid = f"atom_{i+1}"
            if verifier_engine is not None and passages:
                res = verifier_engine.verify_claim(atom, passages)
                is_supp = (res.get("status") == "supported")
                conf = float(res.get("confidence", 0.0))
                ev = res.get("reason", "")
            else:
                # Lexical token overlap heuristic if no verifier supplied
                atom_tokens = set(re.findall(r"\w+", atom.lower()))
                all_tokens = set(re.findall(r"\w+", " ".join(knowledge_sources).lower()))
                overlap = len(atom_tokens & all_tokens) / max(1, len(atom_tokens))
                is_supp = overlap >= 0.70
                conf = float(overlap)
                ev = f"Token overlap: {overlap:.2f}"

            if is_supp:
                supported_count += 1

            facts.append(AtomicFact(
                fact_id=fid,
                text=atom,
                is_supported=is_supp,
                evidence=ev,
                confidence=conf,
            ))

        total = len(facts)
        precision = (supported_count / total) if total > 0 else 0.0

        return FActScoreResult(
            topic=topic,
            total_atomic_facts=total,
            supported_facts=supported_count,
            factual_precision=precision,
            facts=facts,
        )

    def validate_schema(self, raw_record: dict) -> bool:
        return isinstance(raw_record, dict) and ("topic" in raw_record or "claim" in raw_record)

    def load(self, split: str = "test", limit: int | None = None) -> list[DatasetRecord]:
        """Load benchmark evaluation records if JSONL files exist."""
        path = self.data_dir / "factscore" / f"{split}.jsonl"
        if not path.exists():
            return []

        records = []
        import json
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                raw = json.loads(line)
                ex_id = f"factscore_{len(records)+1}"
                topic = raw.get("topic", "")
                text = raw.get("generation") or raw.get("text", "")
                sources = raw.get("knowledge", [])
                passages = [{"chunk_id": f"ks_{idx+1}", "text": s} for idx, s in enumerate(sources)]

                record = DatasetRecord(
                    example_id=ex_id,
                    claim=text,
                    evidence_passages=passages,
                    true_label="factscore_eval",
                    dataset_name="factscore",
                    split=split,
                    metadata={"topic": topic},
                )
                records.append(record)
                if limit and len(records) >= limit:
                    break
        return records

    def get_stats(self, split: str = "test") -> DatasetStats:
        records = self.load(split=split)
        return validate_records_integrity(records, dataset_name="factscore", split=split)
