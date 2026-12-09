# Dataset Integration Guide

This guide describes the dataset architecture and integration standards for the four official research benchmarks integrated into **Evidence Review**: **RAGTruth**, **SciFact**, **FEVER**, and **FActScore**.

---

## 1. Overview of Integrated Datasets

| Dataset | Domain | Evaluation Paradigm | Target Schema / Classes | Official Source |
|---|---|---|---|---|
| **RAGTruth** | Multi-domain (News, QA, Summarization) | Span-level hallucination detection & response grading | `Evident Conflict`, `Baseless Info`, `Subtle Conflict` | [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth) |
| **SciFact** | Scientific literature (biomedicine) | 3-class NLI claim verification with rationale extraction | `SUPPORT`, `CONTRADICT`, `NOT ENOUGH INFO` | [allenai/scifact](https://github.com/allenai/scifact) |
| **FEVER** | Wikipedia-style factual claims | 3-class NLI claim verification with sentence evidence | `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO` | [FEVER Project](https://fever.ai/dataset/fever.html) |
| **FActScore** | Biographical & long-form generations | Atomic factual decomposition & precision scoring | Atomic propositions $\to$ binary support ratio | [shmsw25/FActScore](https://github.com/shmsw25/FActScore) |

---

## 2. Directory Layout & Fixture Storage

Datasets are loaded from `data/external/` by default, configured via the `DATASETS_DIR` environment variable:

```
data/external/
├── scifact/
│   ├── claims_train.jsonl
│   ├── claims_dev.jsonl
│   └── corpus.jsonl
├── fever/
│   ├── train.jsonl
│   └── dev.jsonl
├── ragtruth/
│   ├── response.jsonl
│   └── source_info.jsonl
└── factscore/
    └── sample_generations.jsonl
```

### Mock / Fixture Generation for CI
For air-gapped environments and automated testing, mock fixtures can be generated with:

```bash
python scripts/download_datasets.py --fixtures-only
```

---

## 3. Dataset Specifications & Loaders

### A. SciFact (`src/datasets/scifact_loader.py`)
- **Loader Class**: `SciFactLoader`
- **Mechanism**: Reads claim records from `claims_{split}.jsonl` and joins cited corpus abstracts from `corpus.jsonl` using `doc_id`.
- **Evidence Extraction**: When evidence sentence indices (`sentences`) are annotated, only the cited rationale sentences are extracted. If unannotated, the full abstract is utilized.
- **Label Mapping**:
  - `SUPPORT` $\to$ `supported`
  - `CONTRADICT` $\to$ `contradicted`
  - `NOT_ENOUGH_INFO` $\to$ `insufficient`
- **Partitions**: `train` (809 claims), `dev` (300 claims), `test` (unlabelled blind test set).
  - *Integrity Note*: Blind test sets without ground-truth labels are never used for evaluation metrics.

### B. FEVER (`src/datasets/fever_loader.py`)
- **Loader Class**: `FEVERLoader`
- **Mechanism**: Reads standard FEVER JSONL records. Parses complex nested evidence structures (`[annotation_id, evidence_id, wikipedia_title, sentence_id]`).
- **Label Mapping**:
  - `SUPPORTS` $\to$ `supported`
  - `REFUTES` $\to$ `contradicted`
  - `NOT ENOUGH INFO` $\to$ `insufficient`
- **Integrity Rule**: `NOT ENOUGH INFO` examples lacking evidence passages are flagged with metadata `empty_evidence=True`. The system does not treat empty passages as valid neutral evidence.

### C. RAGTruth (`src/datasets/ragtruth_loader.py`)
- **Loader Class**: `RAGTruthLoader`
- **Mechanism**: Joins `response.jsonl` records with `source_info.jsonl` on `source_id`.
- **Span Annotations**: Preserves `hallucination_spans` with exact character offsets (`[start, end]`) and error categories (`Evident Conflict`, `Baseless Info`, `Subtle Conflict`).
- **Evaluation Paradigm**: RAGTruth is evaluated via span-level precision, recall, and overlap against reference passages rather than forced into 3-class NLI.

### D. FActScore (`src/datasets/factscore_adapter.py`)
- **Adapter Class**: `FActScoreAdapter`
- **Decomposition**: Decomposes long-form generated answers into atomic propositional facts using syntactical boundaries, punctuation, and coordinating conjunctions.
- **Scoring**:
  $$\text{FActScore} = \frac{\sum_{i=1}^N \mathbb{I}(\text{fact}_i \text{ supported by source})}{N}$$
- **Independence**: Atomic fact precision is evaluated and reported separately from sentence-level cross-encoder classification metrics.

---

## 4. Dataset Registry & Usage

All loaders are accessed through a unified registry interface:

```python
from src.datasets import get_dataset_loader, list_available_datasets

# List all registered loaders
print(list_available_datasets())  # ['scifact', 'fever', 'ragtruth', 'factscore']

# Load dev records from SciFact
loader = get_dataset_loader("scifact")
records = loader.load(split="dev", limit=50)

for record in records:
    print(record.claim)
    print(record.evidence_passages)
    print(record.true_label)
```

---

## 5. Partition Integrity & Leakage Prevention

The integration layer enforces strict data segregation:
- **No Test Leakage**: Validation tests (`src/datasets/dataset_validation.py`) check for overlap between `train`, `dev`, and held-out test splits.
- **Segregated Demo Files**: Synthetic demo documents in `data/demo/` are strictly separated from external benchmark data.
- **Deterministic Preprocessing**: Text whitespace and unicode normalization are applied uniformly across all datasets via `src/datasets/preprocessing.py`.

