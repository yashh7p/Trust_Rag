# Model Fine-Tuning Guide

This guide details the fine-tuning architecture, hyperparameter configuration, and checkpoint management system for **Evidence Review**.

---

## 1. Fine-Tuning Architecture

The project fine-tunes a cross-encoder NLI architecture based on `cross-encoder/nli-deberta-v3-base`.

```
                    [Claim + Evidence Pair]
                              │
                              ▼
            ┌───────────────────────────────────┐
            │   AutoTokenizer (max_length=256)  │
            └───────────────────────────────────┘
                              │
                              ▼
            ┌───────────────────────────────────┐
            │   AutoModelForSequenceClassification│
            │   (3 NLI classes: Contradiction,   │
            │    Entailment, Neutral)           │
            └───────────────────────────────────┘
                              │
                              ▼
                   Cross-Entropy Loss (AdamW)
                              │
                              ▼
                  CheckpointManager (Metadata)
```

### Class Label Mapping
Cross-encoder sequence classification maps NLI categories to target IDs:
- Class `0`: `contradiction` $\to$ maps to application status `contradicted`
- Class `1`: `entailment` $\to$ maps to application status `supported`
- Class `2`: `neutral` $\to$ maps to application status `insufficient`

---

## 2. Training via CLI

The standalone training script `scripts/train_project_model.py` executes full fine-tuning runs from the command line:

```bash
# Basic run with defaults (SciFact dataset, 3 epochs)
python scripts/train_project_model.py --dataset scifact --epochs 3 --lr 2e-5

# Advanced run with custom hyperparameters
python scripts/train_project_model.py \
    --dataset scifact \
    --epochs 5 \
    --batch-size 8 \
    --lr 1.5e-5 \
    --warmup-ratio 0.1 \
    --output-dir models/finetuned/project_model_v2 \
    --early-stopping 2
```

### CLI Arguments
| Argument | Type | Default | Description |
|---|---|---|---|
| `--dataset` | str | `scifact` | Benchmark dataset (`scifact`, `fever`, or `all`) |
| `--base-model` | str | `cross-encoder/nli-deberta-v3-base` | Base pretrained HuggingFace model |
| `--epochs` | int | `3` | Maximum training epochs |
| `--batch-size` | int | `8` | Per-device training batch size |
| `--lr` | float | `2e-5` | Peak AdamW learning rate |
| `--weight-decay` | float | `0.01` | AdamW weight decay coefficient |
| `--warmup-ratio` | float | `0.1` | Fraction of steps for linear warmup |
| `--max-length` | int | `256` | Maximum tokenized sequence length |
| `--output-dir` | str | `models/finetuned` | Destination root for checkpoints |
| `--early-stopping` | int | `2` | Patience epochs before early stopping |

---

## 3. Training via Streamlit UI

1. Open the **Model Training** page from the sidebar navigation.
2. Select the training dataset (e.g. `scifact` or `fever`).
3. Adjust hyperparameters using the visual sliders (epochs, batch size, learning rate).
4. Click **Start Model Fine-Tuning**.
5. Live progress bars display epoch-by-epoch loss, validation accuracy, and Macro-F1.
6. The resulting checkpoint is saved directly to `models/finetuned/` and automatically registered in the sidebar model dropdown.

---

## 4. Checkpoint Management

Checkpoints are managed by `src/training/checkpoint_manager.py`.

### Checkpoint Directory Structure
Each saved checkpoint contains the complete model weights, tokenizer configuration, and an audit metadata JSON:

```
models/finetuned/checkpoint-project_model_v1-epoch1/
├── config.json
├── model.safetensors
├── tokenizer_config.json
├── vocab.json
├── merges.txt
└── checkpoint_metadata.json
```

### Checkpoint Metadata Schema (`checkpoint_metadata.json`)
```json
{
  "checkpoint_name": "checkpoint-project_model_v1-epoch1",
  "base_model": "cross-encoder/nli-deberta-v3-base",
  "created_at": "2026-11-15T15:30:00Z",
  "dataset": "scifact",
  "epoch": 1,
  "train_loss": 0.4215,
  "val_accuracy": 0.885,
  "val_macro_f1": 0.879,
  "hyperparameters": {
    "learning_rate": 2e-5,
    "batch_size": 8,
    "weight_decay": 0.01,
    "max_length": 256
  }
}
```

---

## 5. Activating Checkpoints

Fine-tuned checkpoints can be activated in two ways:
1. **Interactive UI**: Select the checkpoint from the **Active Model** dropdown in the Streamlit sidebar.
2. **Environment Variable**: Set `FINETUNED_MODEL_PATH` in `.env`:
   ```bash
   FINETUNED_MODEL_PATH=models/finetuned/checkpoint-project_model_v1-epoch1
   ACTIVE_MODEL=finetuned
   ```
3. **Verification Engine API**:
   ```python
   from member_b.verifier import VerificationEngine

   engine = VerificationEngine(
       model_name="models/finetuned/checkpoint-project_model_v1-epoch1",
       calibration_file="member_b/results/calibration_canonical_artifact.json",
   )
   ```

