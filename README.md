---
title: Evidence Review
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Evidence Review — Document Intelligence & Claim Verification

Evidence Review is an institutional document intelligence and automated claim verification system. It pairs multi-document ingestion and hybrid retrieval with natural language inference (NLI) cross-encoders, multi-passage evidence aggregation, deterministic date/numeric conflict detection, temperature-scaled calibration, fine-tuning pipelines, empirical benchmarking across official datasets (RAGTruth, SciFact, FEVER, FActScore), and conservative safe answer composition.

---

## 1. Modular Architecture

The application is structured into four cooperating layers:

- **Member A (`src/`)**: Multi-format document ingestion (PDF, DOCX, TXT), sectioning and adjustable sliding-window chunking (50–1000 words, 0–200 overlap), configurable retrieval (hybrid BM25/TF-IDF, dense MiniLM, or lexical only), extractive answer generation with offline abstention, and factual claim decomposition.
- **Member B (`member_b/`)**: Token windowing, DeBERTa-v3 NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`), multi-passage evidence pooling, deterministic numeric and date conflict detection, temperature-scaling calibration ($T = 2.6888$), and empirical benchmarking.
- **Research & Machine Learning Extensions (`src/datasets/`, `src/training/`, `src/evaluation/`, `src/graphs/`)**:
  - **Dataset Layer**: Official loaders and adapters for RAGTruth, SciFact, FEVER, and FActScore with strict train/dev/test split isolation.
  - **Fine-Tuning Pipeline**: Cross-encoder fine-tuning with AdamW optimizer, warmup, checkpoint versioning (`CheckpointManager`), and CLI/UI runners.
  - **Dual-Mode Comparison**: Mode A (verifier isolation) and Mode B (end-to-end RAG) side-by-side performance benchmarking.
  - **Advanced Evaluation**: Cross-dataset generalization, OOD uncertainty detection via prediction entropy, selective abstention with risk-coverage curves, and diagnostic error analysis.
  - **Analytical Graphs**: Automatic post-verification confidence charts, category donuts, evidence distribution, and model agreement plots.
- **Member C (`src/ui/`, `app.py`, `src/safe_composer.py`)**: Professional light-theme UI, 8 dedicated pages across User and Research workspaces, active model switcher, multi-document management, and multi-format audit trail exports (CSV, Excel, JSON, PNG).

### Module Map

```
trustworthy_rag/
├── app.py                         # Master Streamlit application router (8 pages)
├── src/
│   ├── ingestion.py               # PDF/DOCX/TXT parsers with multi-file support
│   ├── chunking.py                # Configurable sliding window chunker (size & overlap)
│   ├── retrieval.py               # Configurable hybrid BM25/TF-IDF + dense MiniLM retrieval
│   ├── answer_generation.py       # Extractive fallback with explicit no-evidence status
│   ├── claim_extraction.py        # Factual propositional claim extractor
│   ├── pipeline.py                # End-to-end multi-doc ingestion-to-claim orchestration
│   ├── verification_adapter.py    # Bridge between Member A and Member B verifier
│   ├── safe_composer.py           # Conservative decision policy & answer composer
│   ├── datasets/                  # Modular research dataset integration layer
│   │   ├── base_dataset.py        # BaseDatasetLoader ABC and DatasetRecord schema
│   │   ├── scifact_loader.py      # SciFact loader with corpus abstract linking
│   │   ├── fever_loader.py        # FEVER loader with sentence rationale parsing
│   │   ├── ragtruth_loader.py     # RAGTruth span-level hallucination loader
│   │   ├── factscore_adapter.py   # Atomic factual decomposition & precision scorer
│   │   ├── dataset_registry.py    # Loader registry & discovery
│   │   ├── dataset_validation.py  # Split leakage and integrity validation
│   │   ├── label_mapping.py       # Taxonomy alignment & mapping
│   │   └── preprocessing.py       # Whitespace & offset normalizer
│   ├── training/                  # Model fine-tuning framework
│   │   ├── trainer.py             # PyTorch CrossEncoderTrainer with early stopping
│   │   ├── training_config.py     # TrainingConfig schema & persistence
│   │   ├── data_collator.py       # CrossEncoderDataCollator
│   │   └── checkpoint_manager.py  # CheckpointManager with versioned metadata
│   ├── evaluation/                # Advanced empirical evaluation
│   │   ├── cross_dataset.py       # Cross-dataset transfer evaluation
│   │   ├── ood_detection.py       # Prediction entropy & uncertainty signals
│   │   ├── selective_abstention.py# Risk-coverage curves & threshold sweeps
│   │   ├── calibration_eval.py    # ECE, Brier, NLL & reliability diagrams
│   │   └── error_analysis.py      # False acceptance/rejection diagnostics
│   ├── graphs/                    # Matplotlib analytical visualizations
│   │   ├── claim_graphs.py        # Confidence, category, evidence, agreement charts
│   │   ├── evaluation_graphs.py   # Comparison bars, confusion matrix, risk-coverage
│   │   └── export_utils.py        # PNG & PDF figure export utilities
│   └── ui/                        # Modular Streamlit views & design system
│       ├── styles.py              # Design system tokens and CSS rules
│       ├── components.py          # Badges, citations, empty states, safe tables, exports
│       ├── view_dashboard.py      # Page 1: System Dashboard
│       ├── view_review.py         # Page 2: Document Review & Automatic Graphs
│       ├── view_compare.py        # Page 3: Dual-Mode Model Comparison
│       ├── view_demo.py           # Page 4: Interactive Demo Centre
│       ├── view_methodology.py    # Page 5: Methodology & Mathematical Formulas
│       ├── view_datasets.py       # Page 6: Dataset Management & Inspection
│       ├── view_training.py       # Page 7: Model Fine-Tuning View
│       └── view_evaluation.py     # Page 8: Research Evaluation (7 tabs)
├── member_b/
│   ├── nli_model.py               # DeBERTa-v3 cross-encoder wrapper & checkpoint loader
│   ├── windowing.py               # 128-token sliding window tokenizer
│   ├── aggregation.py             # Multi-passage evidence pooling logic
│   ├── numeric_checks.py          # Contextual numeric and date discrepancy parser
│   ├── decision_policy.py         # 4-status to 3-action mapping rules
│   ├── calibration.py             # ECE, Brier, NLL metrics & temperature fitting
│   ├── benchmark.py               # Multi-passage benchmark evaluator
│   ├── experiments.py             # 5-baseline controlled experiment runner
│   ├── relevance.py               # Sentence-Transformers cosine similarity gate
│   ├── data/                      # Segregated calibration & multi-passage evaluation sets
│   └── results/                   # Benchmark artifacts & smoke test records
├── scripts/
│   ├── download_datasets.py       # Dataset downloader & mock fixture generator
│   └── train_project_model.py     # Standalone CLI training script
├── tests/                         # Unit, integration, dataset, graph, & training tests
└── member_b/tests/                # Member B verifier & numeric check tests
```

---

## 2. Installation & Environment Setup

Python 3.12 (specifically 3.12.10) is recommended.

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install core application dependencies
python -m pip install -r requirements.txt

# 3. Install verification & NLI dependencies
python -m pip install -r requirements-verification.txt

# 4. Optional: Install training and development dependencies
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-dev.txt
```

### Pre-cached Model Weights
The repository supports air-gapped / offline execution by pre-caching the HuggingFace model checkpoints:
- Cross-encoder: `cross-encoder/nli-deberta-v3-base`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`

To run in offline mode:
```bash
set HF_HUB_OFFLINE=1
```

---

## 3. Running the Application

Launch the Streamlit interface:

```bash
run_app.bat
# Or directly:
.venv\Scripts\python.exe -m streamlit run app.py
```

The application is organized into **two workspaces across eight pages**:

### User Workspace
1. **Dashboard**: High-level system overview, engine specifications, quick metrics, and workspace navigation.
2. **Document Review**: Multi-document upload, adjustable chunking (size & overlap) and retrieval controls (hybrid/dense/lexical, top-$k$, threshold), factual claim verification, safe answer composition, automatic analytical graphs, and multi-format audit exports (CSV, Excel, JSON).
3. **Compare Models**: Dual-mode side-by-side comparison between the pretrained DeBERTa baseline and fine-tuned project checkpoints (Mode A: verifier isolation; Mode B: end-to-end RAG pipeline).
4. **Demo Centre**: Interactive verification scenarios highlighting numeric discrepancies, missing facts, and conflicting administrative circulars.
5. **Methodology**: Mathematical specifications, NLI decision matrices, temperature scaling equations, and documented boundaries.

### Research & Training Workspace
6. **Dataset Management**: Inspect and validate integrated benchmarks (SciFact, FEVER, RAGTruth, FActScore), examine label distributions, and preview records.
7. **Model Training**: Configure hyperparameters and launch cross-encoder fine-tuning runs with live progress metrics and automated checkpoint versioning.
8. **Research Evaluation**: 7-tab empirical benchmark workspace featuring 4-class confusion matrices, 5 controlled baseline ablations, cross-dataset transfer evaluation, diagnostic error analysis, threshold sweeps, calibration reports ($T=2.6888$), and prediction audit trails.

---

## 4. Running the Test Harness

Execute all **132+ passing tests** across both suites:

```bash
run_tests.bat
```

To run the suites individually:

```bash
# Core pipeline, datasets, graphs, training, evaluation, UI, and integration tests (118 tests)
.venv\Scripts\python.exe -m pytest tests -q

# Member B verifier, numeric checks, and relevance tests (14 tests)
set PYTHONPATH=member_b
.venv\Scripts\python.exe -m pytest member_b\tests -q
```

---

## 5. Verification Policy & Decision Matrix

| Verification Status | NLI & Evidence Condition | Safe Policy Action | Composed Answer Behavior |
|---|---|---|---|
| **Supported** | Max Entailment $\ge 0.50$ and Contradiction $< 0.50$; zero numeric mismatches. | **State** | Asserted normally with exact page/paragraph provenance citations. |
| **Contradicted** | Max Contradiction $\ge 0.50$ or contextual date/numeric mismatch. | **Withhold** | Suppressed entirely with an explicit contradiction reason provided. |
| **Conflicting** | Multiple authentic passages directly disagree on a fact or date. | **Caveat** | Reported with an explicit caveat alerting the user to the institutional disagreement. |
| **Insufficient** | Neither entailment nor contradiction meets confidence thresholds. | **Withhold** | Withheld due to lack of ground truth support. |

---

## 6. Comprehensive Documentation Guides

For in-depth technical documentation, refer to the accompanying guides:
- [DATASET_GUIDE.md](DATASET_GUIDE.md): Schema specifications, label mappings, and loader usage for RAGTruth, SciFact, FEVER, and FActScore.
- [TRAINING_GUIDE.md](TRAINING_GUIDE.md): Cross-encoder fine-tuning workflow, hyperparameter reference, and checkpoint management.
- [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md): Evaluation methodologies (Mode A vs Mode B), safety metrics, selective abstention, and calibration.
- [MODEL_CARD.md](MODEL_CARD.md): Technical specifications, intended uses, biases, and safety boundaries for verification models.
- [CHANGELOG.md](CHANGELOG.md): Detailed record of all upgrades and architectural enhancements.
