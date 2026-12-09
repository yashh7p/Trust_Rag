"""Checkpoint management, discovery, and metadata persistence."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


@dataclass
class CheckpointMetadata:
    run_id: str
    checkpoint_name: str
    base_model: str
    dataset_name: str
    epoch: int
    step: int
    val_loss: float
    val_macro_f1: float
    seed: int
    saved_at: str
    parameters: dict

    def to_dict(self) -> dict:
        return asdict(self)


class CheckpointManager:
    """Manages fine-tuned model checkpoints and metadata discovery."""

    def __init__(self, checkpoints_dir: str | Path = "models/finetuned"):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model: Any,
        tokenizer: Any,
        checkpoint_name: str,
        metadata: CheckpointMetadata,
    ) -> Path:
        """Save a checkpoint directory with model weights, tokenizer, and metadata."""
        dest = self.checkpoints_dir / checkpoint_name
        dest.mkdir(parents=True, exist_ok=True)

        # Save model and tokenizer
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(str(dest))
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(dest))

        # Save metadata JSON
        meta_file = dest / "checkpoint_metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2)

        return dest

    def list_checkpoints(self) -> list[dict]:
        """Discover all valid checkpoints with saved metadata."""
        checkpoints = []
        if not self.checkpoints_dir.exists():
            return checkpoints

        for sub in self.checkpoints_dir.iterdir():
            if sub.is_dir():
                meta_file = sub / "checkpoint_metadata.json"
                if meta_file.exists():
                    try:
                        with open(meta_file, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                        checkpoints.append({
                            "name": sub.name,
                            "path": str(sub),
                            "metadata": meta,
                        })
                    except Exception:
                        pass
        return sorted(checkpoints, key=lambda c: c["metadata"].get("saved_at", ""), reverse=True)

    def get_latest_checkpoint(self) -> str | None:
        """Return the path to the most recent fine-tuned checkpoint if one exists."""
        ckpts = self.list_checkpoints()
        if ckpts:
            return ckpts[0]["path"]
        return None

