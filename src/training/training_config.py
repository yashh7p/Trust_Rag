"""Training configuration and hyperparameter schema."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import json


@dataclass
class TrainingConfig:
    """Hyperparameters and configuration for fine-tuning the cross-encoder verifier."""
    base_model_name: str = "cross-encoder/nli-deberta-v3-base"
    dataset_name: str = "scifact"
    train_split: str = "train"
    val_split: str = "dev"
    output_dir: str = "models/finetuned"
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42
    max_length: int = 512
    early_stopping_patience: int = 2
    logging_steps: int = 10
    save_total_limit: int = 2
    run_id: str = "ft_run_001"
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> TrainingConfig:
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

