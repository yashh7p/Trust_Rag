"""Data collation and batch formatting for cross-encoder NLI fine-tuning."""
from __future__ import annotations

from typing import Sequence
import torch

from src.datasets.base_dataset import DatasetRecord

# Canonical label mapping matching cross-encoder/nli-deberta-v3-base
NLI_LABEL_TO_ID = {
    "contradiction": 0,
    "contradicted": 0,
    "entailment": 1,
    "supported": 1,
    "neutral": 2,
    "insufficient": 2,
}


def prepare_training_pairs(records: Sequence[DatasetRecord]) -> tuple[list[tuple[str, str]], list[int]]:
    """Convert DatasetRecord objects into (premise, hypothesis) pairs and integer class labels.

    Evidence is always the premise (first) and the claim is the hypothesis (second).
    """
    pairs = []
    labels = []

    for r in records:
        claim_hypothesis = str(r.claim or "").strip()
        lbl_str = str(r.true_label or "").strip().lower()

        if lbl_str not in NLI_LABEL_TO_ID:
            continue
        label_id = NLI_LABEL_TO_ID[lbl_str]

        evidence_texts = [p.get("text", "").strip() for p in r.evidence_passages if p.get("text")]
        if not evidence_texts and label_id == 2:  # insufficient / neutral without evidence
            evidence_texts = ["No direct evidence passage was identified for this statement in the corpus."]

        for ev_premise in evidence_texts:
            if ev_premise and claim_hypothesis:
                pairs.append((ev_premise, claim_hypothesis))
                labels.append(label_id)

    return pairs, labels


class CrossEncoderDataCollator:
    """Collates (premise, hypothesis) string pairs into tokenized PyTorch tensors."""

    def __init__(self, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[tuple[str, str, int]]) -> dict[str, torch.Tensor]:
        premises = [b[0] for b in batch]
        hypotheses = [b[1] for b in batch]
        labels = [b[2] for b in batch]

        encoded = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

