"""Cross-encoder fine-tuning engine with validation metrics and early stopping."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import random
from typing import Callable, Sequence
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sklearn.metrics import f1_score, accuracy_score
from .training_config import TrainingConfig
from .data_collator import prepare_training_pairs, CrossEncoderDataCollator
from .checkpoint_manager import CheckpointManager, CheckpointMetadata

logger = logging.getLogger(__name__)


class PairDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], labels: list[int]):
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, int]:
        return self.pairs[idx][0], self.pairs[idx][1], self.labels[idx]


class CrossEncoderTrainer:
    """Fine-tunes a cross-encoder NLI model with CPU-safety and metric tracking."""

    def __init__(
        self,
        config: TrainingConfig | None = None,
        checkpoint_manager: CheckpointManager | None = None,
    ):
        self.config = config or TrainingConfig()
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(self.config.output_dir)
        self.history: list[dict] = []

    def set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(
        self,
        train_pairs: list[tuple[str, str]],
        train_labels: list[int],
        val_pairs: list[tuple[str, str]],
        val_labels: list[int],
        progress_callback: Callable[[dict], None] | None = None,
    ) -> dict:
        """Run training loop across epochs with validation and early stopping."""
        self.set_seed(self.config.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Initializing training on device: %s", device)

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.config.base_model_name,
            num_labels=3,
        )
        model.to(device)

        collator = CrossEncoderDataCollator(tokenizer, max_length=self.config.max_length)
        train_dataset = PairDataset(train_pairs, train_labels)
        val_dataset = PairDataset(val_pairs, val_labels)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.per_device_train_batch_size,
            shuffle=True,
            collate_fn=collator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=collator,
        )

        optimizer = AdamW(model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        criterion = torch.nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        best_checkpoint_path = None
        patience_counter = 0
        global_step = 0

        for epoch in range(1, self.config.num_train_epochs + 1):
            model.train()
            running_loss = 0.0

            for batch in train_loader:
                global_step += 1
                optimizer.zero_grad()

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_type_ids = batch.get("token_type_ids")
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(device)
                labels = batch["labels"].to(device)

                kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
                if token_type_ids is not None:
                    kwargs["token_type_ids"] = token_type_ids

                outputs = model(**kwargs)
                logits = outputs.logits
                loss = criterion(logits, labels)

                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            train_loss = running_loss / max(1, len(train_loader))

            # Validation evaluation
            model.eval()
            val_loss_total = 0.0
            all_preds = []
            all_trues = []

            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    token_type_ids = batch.get("token_type_ids")
                    if token_type_ids is not None:
                        token_type_ids = token_type_ids.to(device)
                    labels = batch["labels"].to(device)

                    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
                    if token_type_ids is not None:
                        kwargs["token_type_ids"] = token_type_ids

                    outputs = model(**kwargs)
                    loss = criterion(outputs.logits, labels)
                    val_loss_total += loss.item()

                    preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
                    all_preds.extend(preds)
                    all_trues.extend(labels.cpu().numpy())

            val_loss = val_loss_total / max(1, len(val_loader))
            val_acc = float(accuracy_score(all_trues, all_preds)) if all_trues else 0.0
            val_macro_f1 = float(f1_score(all_trues, all_preds, average="macro", zero_division=0)) if all_trues else 0.0

            step_record = {
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_macro_f1, 4),
            }
            self.history.append(step_record)
            if progress_callback:
                progress_callback(step_record)

            logger.info("Epoch %d: train_loss=%.4f, val_loss=%.4f, val_macro_f1=%.4f", epoch, train_loss, val_loss, val_macro_f1)

            # Checkpoint saving & Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                ckpt_name = f"checkpoint-{self.config.run_id}-epoch{epoch}"
                meta = CheckpointMetadata(
                    run_id=self.config.run_id,
                    checkpoint_name=ckpt_name,
                    base_model=self.config.base_model_name,
                    dataset_name=self.config.dataset_name,
                    epoch=epoch,
                    step=global_step,
                    val_loss=val_loss,
                    val_macro_f1=val_macro_f1,
                    seed=self.config.seed,
                    saved_at=datetime.now(timezone.utc).isoformat(),
                    parameters=self.config.to_dict(),
                )
                best_checkpoint_path = self.checkpoint_manager.save_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    checkpoint_name=ckpt_name,
                    metadata=meta,
                )
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break

        return {
            "run_id": self.config.run_id,
            "best_checkpoint": str(best_checkpoint_path),
            "best_val_loss": round(best_val_loss, 4),
            "history": self.history,
        }

