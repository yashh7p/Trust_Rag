"""Unit tests for the modular dataset integration layer."""
import pytest
from pathlib import Path

from src.datasets.base_dataset import DatasetRecord
from src.datasets.label_mapping import (
    map_fever_label,
    map_scifact_label,
    map_nli_score_to_status,
)
from src.datasets.preprocessing import (
    normalize_claim_text,
    normalize_evidence_text,
    validate_span_offsets,
)
from src.datasets.dataset_validation import (
    check_split_leakage,
    detect_duplicate_records,
    validate_records_integrity,
)
from src.datasets.scifact_loader import SciFactLoader
from src.datasets.fever_loader import FEVERLoader
from src.datasets.ragtruth_loader import RAGTruthLoader
from src.datasets.factscore_adapter import FActScoreAdapter
from src.datasets.dataset_registry import get_dataset_loader, list_available_datasets


@pytest.fixture
def fixtures_dir():
    return Path("data/external")


def test_label_mappings():
    # FEVER
    assert map_fever_label("SUPPORTS") == "supported"
    assert map_fever_label("REFUTES") == "contradicted"
    assert map_fever_label("NOT ENOUGH INFO") == "insufficient"
    with pytest.raises(ValueError):
        map_fever_label("UNKNOWN_LABEL")

    # SciFact
    assert map_scifact_label("SUPPORT") == "supported"
    assert map_scifact_label("CONTRADICT") == "contradicted"
    assert map_scifact_label("NOINFO") == "insufficient"
    with pytest.raises(ValueError):
        map_scifact_label("BOGUS")


def test_nli_score_to_status_mapping():
    assert map_nli_score_to_status({"entailment": 0.85, "contradiction": 0.05, "neutral": 0.10}) == "supported"
    assert map_nli_score_to_status({"entailment": 0.05, "contradiction": 0.88, "neutral": 0.07}) == "contradicted"
    assert map_nli_score_to_status({"entailment": 0.70, "contradiction": 0.65, "neutral": 0.05}) == "conflicting"
    assert map_nli_score_to_status({"entailment": 0.30, "contradiction": 0.20, "neutral": 0.50}) == "insufficient"


def test_preprocessing_and_spans():
    raw_claim = "  The study showed [1, 2] that temperature rose.\ufeff "
    clean_claim = normalize_claim_text(raw_claim)
    assert clean_claim == "The study showed that temperature rose."

    text = "The quick brown fox jumps over the lazy dog."
    assert validate_span_offsets(text, 4, 19, "quick brown fox") is True
    assert validate_span_offsets(text, 4, 19, "wrong text") is False
    assert validate_span_offsets(text, -1, 10) is False


def test_dataset_validation_leakage_and_duplicates():
    r1 = DatasetRecord("1", "Water boils at 100C.", [{"text": "ev1"}], "supported", "test_ds")
    r2 = DatasetRecord("2", "Water boils at 100C.", [{"text": "ev2"}], "supported", "test_ds")
    r3 = DatasetRecord("3", "Different claim.", [{"text": "ev3"}], "supported", "test_ds")

    # Check leakage
    leaked = check_split_leakage([r1], [r2])
    assert leaked == ["2"]

    # Check duplicates
    r4 = DatasetRecord("4", "Water boils at 100C.", [{"text": "ev1"}], "supported", "test_ds")
    dups = detect_duplicate_records([r1, r4])
    assert len(dups) == 1
    assert dups[0] == ("1", "4")


def test_scifact_loader(fixtures_dir):
    loader = SciFactLoader(data_dir=fixtures_dir)
    records = loader.load(split="dev")
    assert len(records) >= 3

    # Check that abstract sentences were correctly linked
    r_supported = [r for r in records if r.true_label == "supported"]
    assert len(r_supported) >= 1
    assert len(r_supported[0].evidence_passages) >= 1
    assert "SciFact Doc" in r_supported[0].evidence_passages[0]["source"] or "Palivizumab" in r_supported[0].evidence_passages[0]["source"]

    stats = loader.get_stats(split="dev")
    assert stats.total_records >= 3
    assert "supported" in stats.label_distribution
    assert "contradicted" in stats.label_distribution



def test_fever_loader(fixtures_dir):
    loader = FEVERLoader(data_dir=fixtures_dir)
    records = loader.load(split="dev")
    assert len(records) >= 3

    labels = {r.true_label for r in records}
    assert "supported" in labels
    assert "contradicted" in labels
    assert "insufficient" in labels


def test_ragtruth_loader(fixtures_dir):
    loader = RAGTruthLoader(data_dir=fixtures_dir)
    records = loader.load(split="test")
    assert len(records) >= 2

    hallucinating = [r for r in records if r.true_label == "hallucinatory"]
    assert len(hallucinating) >= 1
    assert len(hallucinating[0].metadata["spans"]) >= 1
    assert len(hallucinating[0].evidence_passages) >= 1
    assert "Context Document" in hallucinating[0].evidence_passages[0]["source"] or "Payment Guidelines" in hallucinating[0].evidence_passages[0]["source"]



def test_factscore_adapter():
    adapter = FActScoreAdapter()
    text = "Dr. Alice Smith is a computer scientist at Stanford University, and she won the Turing Award in 2024."
    facts = adapter.decompose_into_atomic_facts(text)
    assert len(facts) >= 2

    sources = ["Alice Smith is a professor of computer science at Stanford University."]
    res = adapter.evaluate_generation(
        topic="Alice Smith",
        generation_text=text,
        knowledge_sources=sources,
    )
    assert res.total_atomic_facts >= 2
    assert 0.0 <= res.factual_precision <= 1.0


def test_dataset_registry():
    available = list_available_datasets()
    assert "scifact" in available
    assert "fever" in available
    assert "ragtruth" in available
    assert "factscore" in available

    loader = get_dataset_loader("scifact")
    assert isinstance(loader, SciFactLoader)

    with pytest.raises(KeyError):
        get_dataset_loader("non_existent_dataset")

