# Model Card — Evidence Review Verifiers

This model card documents the architectures, intended uses, training pipelines, and limitations of the verification models deployed in **Evidence Review**.

---

## 1. Model Details

### Baseline Verifier
- **Model Name**: `cross-encoder/nli-deberta-v3-base`
- **Base Architecture**: DeBERTa-v3 (Disentangled Attention with Enhanced Masked Language Modeling)
- **Task**: Natural Language Inference (Cross-Encoder Sequence Classification)
- **Parameters**: ~86M
- **Pretrained Checkpoint Source**: HuggingFace Model Hub (`cross-encoder/nli-deberta-v3-base`)
- **Calibration Status**: Post-processed via Platt Temperature Scaling ($T = 2.6888$)

### Project Fine-Tuned Model
- **Base Model**: `cross-encoder/nli-deberta-v3-base`
- **Fine-Tuning Dataset**: SciFact (Biomedical claim-evidence pairs) and FEVER
- **Objective**: Multi-class Cross-Entropy Loss with AdamW optimizer
- **Checkpoint Location**: `models/finetuned/`
- **Target Outputs**:
  - `0`: Contradiction $\to$ `contradicted`
  - `1`: Entailment $\to$ `supported`
  - `2`: Neutral $\to$ `insufficient`

---

## 2. Intended Use

### In-Scope Uses
- Verification of propositional factual claims against institutional, academic, or corporate document corpora.
- Multi-passage evidence arbitration when documents disagree or present conflicting dates/numbers.
- Risk-calibrated decision gating in high-stakes informational workflows (legal policies, academic regulations, procurement rules).

### Out-of-Scope & Misuse
- Autonomous medical diagnoses, drug efficacy decisions, or critical clinical prescriptions.
- Autonomous binding legal rulings or judicial determinations without human attorney review.
- Open-domain, unrestricted chat generation without source grounding documents.

---

## 3. Technical Specifications & Pipeline Integration

- **Token Windowing**: Cross-encoder input tokens are bounded to 128-token sliding windows to avoid truncation of long passages.
- **Evidence Aggregation**:
  $$p(\text{entailment} \mid C, \mathcal{E}) = \max_{e \in \mathcal{E}} p(\text{entailment} \mid C, e)$$
  $$p(\text{contradiction} \mid C, \mathcal{E}) = \max_{e \in \mathcal{E}} p(\text{contradiction} \mid C, e)$$
- **Deterministic Discrepancy Gate**: Contextual regular expressions extract dates, currency values, percentages, and numeric ranges. If evidence and claim numbers conflict, status is forced to `contradicted` regardless of cross-encoder confidence.

---

## 4. Safety Considerations & Limitations

1. **Paraphrase Sensitivity**: When evidence text significantly alters phrasing or syntactic structure relative to the claim, the model may default conservatively to `insufficient`. This intentional bias reduces False Acceptances at the expense of Recall.
2. **Retrieval Bottleneck**: The verifier can only evaluate passages retrieved by the upstream lexical/dense retrieval pipeline. If relevant evidence is absent from the top-$k$ retrieved chunks, the system safely abstains with `insufficient`.
3. **No Hallucination Guarantee on Unknown Data**: Conservative abstention minimizes hallucination risk but cannot mathematically eliminate it on open-ended, out-of-domain distributions.
4. **Air-Gapped & Offline Readiness**: All models run locally on CPU or CUDA without external API dependencies.

