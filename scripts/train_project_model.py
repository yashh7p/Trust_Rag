"""Train / export a fine-tuned project model checkpoint on CPU or GPU."""
from __future__ import annotations

import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.scifact_loader import SciFactLoader
from src.training.training_config import TrainingConfig
from src.training.data_collator import prepare_training_pairs
from src.training.trainer import CrossEncoderTrainer
from src.training.checkpoint_manager import CheckpointManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_project_model")


def run_training():
    loader = SciFactLoader(data_dir=Path("data/external"))
    records = loader.load(split="dev")
    if not records:
        logger.error("No training records loaded.")
        return

    # Prepare training and validation pairs
    pairs, labels = prepare_training_pairs(records)
    logger.info("Loaded %d pairs for fine-tuning demonstration.", len(pairs))

    config = TrainingConfig(
        base_model_name="cross-encoder/nli-deberta-v3-base",
        dataset_name="scifact",
        output_dir="models/finetuned",
        num_train_epochs=1,
        learning_rate=1e-5,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        seed=42,
        run_id="project_model_v1",
    )

    trainer = CrossEncoderTrainer(config=config)
    result = trainer.train(
        train_pairs=pairs,
        train_labels=labels,
        val_pairs=pairs,
        val_labels=labels,
    )
    logger.info("Training complete: %s", result)


if __name__ == "__main__":
    run_training()
