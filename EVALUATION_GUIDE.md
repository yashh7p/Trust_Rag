# Evaluation & Benchmarking Guide

This guide describes the empirical evaluation methodologies, safety metrics, selective abstention protocols, and calibration standards implemented in **Evidence Review**.

---

## 1. Dual-Mode Evaluation Architecture

To ensure fair scientific appraisal, the system provides two distinct evaluation modes:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   MODE A: Verifier-Only Isolation                      │
├────────────────────────────────────────────────────────────────────────┤
│ • Inputs: Identical benchmark claims and passage sets.                 │
│ • Fixed Variables: Identical chunking, retrieval, and decision policy. │
│ • Target: Measures cross-encoder NLI classification quality directly.  │
└────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────┐
│                 MODE B: End-to-End RAG Pipeline                        │
├────────────────────────────────────────────────────────────────────────┤
│ • Inputs: Source documents + complex user questions.                   │
│ • Active Components: Ingestion → Chunking → Retrieval → Answer Prep   │
│   → Claim Extraction → NLI Verification → Safe Composition.            │
│ • Target: Measures compound RAG reliability and abstention behavior.   │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Safety & Classification Metrics

Verification is treated as a 4-class decision problem: `supported`, `contradicted`, `conflicting`, and `insufficient`.

### A. Primary Metrics
- **Accuracy**: Fraction of claims where predicted status matches ground truth.
- **Macro-F1**: Unweighted harmonic mean of Precision and Recall across all 4 classes.
- **False Acceptance Rate (FAR)** (Safety-Critical):
  $$\text{FAR} = \frac{\text{False Positive Stated Claims}}{\text{Total Ground-Truth Unacceptable Claims}}$$
  Measures instances where unsupported, contradicted, or hallucinated claims are erroneously approved for output (`action="state"`).

### B. Selective Abstention Metrics
- **Coverage**: Proportion of evaluation queries for which the system produces a verified answer rather than abstaining.
  $$\text{Coverage} = \frac{N_{\text{stated}} + N_{\text{caveated}}}{N_{\text{total}}}$$
- **Abstention Rate**: Proportion of queries where the system safely withholds the answer due to insufficient or conflicting evidence:
  $$\text{Abstention Rate} = 1 - \text{Coverage}$$

---

## 3. Risk-Coverage Curves & Threshold Sensitivity

The system evaluates selective classification using risk-coverage trade-off curves:

```
Risk (Error Rate)
   ▲
   │  ● (High coverage, higher error risk)
   │   \
   │    \
   │     ●
   │      \
   │       \
   │        ● (Low coverage, minimal error risk - selective abstention)
   └─────────────────────────► Coverage (%)
```

Users can sweep decision thresholds in `Research Evaluation` (Tab 5) to inspect the exact risk-coverage Pareto frontier across confidence intervals $[0.0, 1.0]$.

---

## 4. Cross-Dataset Generalization Protocol

Cross-dataset testing reveals domain transfer gaps between scientific literature, news corpora, and encyclopedic knowledge:

1. **Source Training Domain**: Pretrained weights or model fine-tuned on SciFact or FEVER.
2. **Target Test Domain**: Held-out benchmark dataset from a different distribution (e.g. `scifact` $\to$ `fever`).
3. **Transfer Gap Analysis**: Measures degradation in Macro-F1 and increases in FAR when domain shifts occur.

---

## 5. Temperature-Scaling Calibration

Uncalibrated neural networks frequently output overconfident softmax probabilities. The system fits a scalar temperature parameter $T > 0$ on an independent calibration split to minimize Negative Log-Likelihood (NLL):

$$\hat{p}_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

### Calibration Artifact (`member_b/results/calibration_canonical_artifact.json`)
- **Canonical Temperature**: $T = 2.6888$ (fitted on 46 calibration pairs)
- **Evaluation Criteria**:
  - **ECE (Expected Calibration Error)**: Discrepancy between confidence bins and observed accuracy.
  - **Multiclass Brier Score**: Mean squared difference between predicted probability vectors and one-hot ground truth.
  - **NLL (Negative Log-Likelihood)**: Cross-entropy of calibrated distributions.

### Reliability Diagrams
Reliability diagrams (visualized via `src/graphs/evaluation_graphs.py`) plot mean confidence versus empirical accuracy across 10 equal-width bins. A perfectly calibrated model aligns with the diagonal $y = x$.

