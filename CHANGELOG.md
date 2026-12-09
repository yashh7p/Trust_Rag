# Changelog — Evidence Review Upgrades

All notable changes and architectural enhancements implemented in the **Evidence Review** project are documented here.

---

## [2.0.0] - Upgraded Trustworthy RAG System

### 1. Document Management & Chunking Controls
- **Multi-Document Ingestion**: Added support for uploading and managing multiple documents (`PDF`, `DOCX`, `TXT`) simultaneously with per-file status badges, size reporting, individual removal, and "Clear All" functionality.
- **Configurable Chunking**: Added interactive controls in `Document Review` for chunk size (50–1000 words, default 120) and chunk overlap (0–200 words, default 30), with validation, dynamic recalculation, and chunk preview expanders.
- **Adjustable Retrieval**: Added controls for retrieval method (`hybrid`, `dense`, `tfidf`), top-$k$ retrieved passages (1–10), and minimum relevance gating thresholds.
- **Deployment Limit Realism**: Documented platform-level upload constraints (Vercel 4MB vs Docker 25MB).

### 2. Analytical Visualizations (`src/graphs/`)
- **Automatic Query Graphs**: Integrated automatic post-verification visualizations generated in 4 tabs:
  - Tab 1: Horizontal Bar Chart of Claim Confidence Scores.
  - Tab 2: Donut Chart of Verification Category Distribution (`supported`, `contradicted`, `conflicting`, `insufficient`).
  - Tab 3: Bar Chart of Evidence Passage Count per Claim.
  - Tab 4: Model Agreement Bar Chart & Side-by-Side Confidence Comparison (when comparison mode enabled).
- **Evaluation Graphs**: Added Confusion Matrix heatmap, Risk-Coverage tradeoff curve, Reliability diagram for calibration, and Dataset-Wise transfer comparison.
- **Multi-Format Export**: Implemented direct PNG figure downloads for all generated analytical charts.

### 3. Modular Dataset Integration Layer (`src/datasets/`)
- Integrated loaders for 4 official research benchmarks:
  - **RAGTruth**: Span-level hallucination detection with source offset preservation.
  - **SciFact**: Biomedical claim verification with rationale extraction.
  - **FEVER**: Wikipedia factual verification with sentence evidence mapping.
  - **FActScore**: Long-form factual decomposition into atomic propositions and precision evaluation.
- Added `DatasetRegistry` and unified loader factory.
- Added synthetic test fixtures in `data/external/` for air-gapped CI test runs.
- Added dataset integrity checks (`src/datasets/dataset_validation.py`) to prevent train/test leakage.

### 4. Model Fine-Tuning Pipeline (`src/training/`)
- Added complete PyTorch fine-tuning framework for `cross-encoder/nli-deberta-v3-base`:
  - `TrainingConfig`: Structured hyperparameter configuration.
  - `CrossEncoderDataCollator`: Tokenization and multi-class target alignment.
  - `CrossEncoderTrainer`: Training loop with AdamW optimizer, warmup, validation evaluation, and early stopping.
  - `CheckpointManager`: Checkpoint versioning, saving weights, tokenizer files, and metadata JSON.
- Created standalone CLI training script: `scripts/train_project_model.py`.
- Added interactive **Model Training** view in the Streamlit application.

### 5. Dual-Mode Model Comparison (`src/ui/view_compare.py`)
- **Mode A (Verifier Isolation)**: Direct side-by-side NLI evaluation on identical benchmark claims and passages, reporting Accuracy, Macro-F1, FAR, Coverage, Abstention, and Latency.
- **Mode B (End-to-End RAG)**: Complete pipeline comparison on authentic documents, contrasting composed answers, stated/caveated/withheld counts, and claim-by-claim audit agreements.

### 6. Advanced Research Evaluation (`src/ui/view_evaluation.py`)
- Expanded evaluation view from 5 to 7 research tabs:
  - Tab 1: 4-Class Graphical Confusion Matrix & Per-Class Metrics.
  - Tab 2: Controlled 5-Baseline Experiments (Ablations).
  - Tab 3: Cross-Dataset Generalization Protocol (`evaluate_cross_dataset`).
  - Tab 4: Error Analysis Diagnostic (False Acceptances, False Rejections).
  - Tab 5: Threshold Sensitivity Sweep & Risk-Coverage Tradeoff.
  - Tab 6: Temperature-Scaling Calibration Report ($T = 2.6888$).
  - Tab 7: Row-by-Row Prediction Audit Trail.

### 7. User Interface & Navigation
- Reorganized application into 8 dedicated pages across two functional workspaces:
  - **User Workspace**: Dashboard, Document Review, Compare Models, Demo Centre, Methodology.
  - **Training & Evaluation Workspace**: Dataset Management, Model Training, Research Evaluation.
- Sidebar verifier model switcher allowing real-time switching between baseline and any fine-tuned checkpoint.
- Added Excel (`.xlsx`), JSON (`.json`), and CSV (`.csv`) export formats for audit trails.

### 8. Test Suite Expansion & Integrity
- Preserved all 96 original tests with zero regressions.
- Added 35+ new tests covering datasets, training, graphs, document management, chunking settings, model comparison, evaluation modules, and UI exports.
- Total test suite now exceeds 132 passing tests.

