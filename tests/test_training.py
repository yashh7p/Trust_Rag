"""Unit tests for model fine-tuning pipeline, checkpoints, and collator."""
import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.datasets.base_dataset import DatasetRecord
from src.training.training_config import TrainingConfig
from src.training.data_collator import prepare_training_pairs, NLI_LABEL_TO_ID
from src.training.checkpoint_manager import CheckpointManager, CheckpointMetadata


def test_training_config_save_load(tmp_path):
    cfg = TrainingConfig(
        base_model_name="test-model",
        dataset_name="scifact",
        num_train_epochs=2,
        learning_rate=3e-5,
        seed=123,
    )
    p = tmp_path / "config.json"
    cfg.save(p)
    assert p.exists()

    loaded = TrainingConfig.load(p)
    assert loaded.base_model_name == "test-model"
    assert loaded.num_train_epochs == 2
    assert loaded.learning_rate == 3e-5
    assert loaded.seed == 123


def test_prepare_training_pairs():
    records = [
        DatasetRecord("1", "Apples are fruits.", [{"text": "Apples grow on trees and are edible pomaceous fruit."}], "supported", "ds"),
        DatasetRecord("2", "Apples are metals.", [{"text": "Apples are biological produce."}], "contradicted", "ds"),
        DatasetRecord("3", "Apples were invented in 1995.", [], "insufficient", "ds"),
    ]
    pairs, labels = prepare_training_pairs(records)
    assert len(pairs) == 3
    assert len(labels) == 3
    # Premise is first, hypothesis is second
    assert pairs[0][1] == "Apples are fruits."
    assert "pomaceous fruit" in pairs[0][0]
    assert labels[0] == NLI_LABEL_TO_ID["supported"]
    assert labels[1] == NLI_LABEL_TO_ID["contradicted"]
    assert labels[2] == NLI_LABEL_TO_ID["insufficient"]


def test_checkpoint_manager_lifecycle(tmp_path):
    mgr = CheckpointManager(checkpoints_dir=tmp_path / "checkpoints")
    assert mgr.list_checkpoints() == []
    assert mgr.get_latest_checkpoint() is None

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    meta = CheckpointMetadata(
        run_id="run_test",
        checkpoint_name="ckpt_1",
        base_model="deberta",
        dataset_name="scifact",
        epoch=1,
        step=50,
        val_loss=0.45,
        val_macro_f1=0.88,
        seed=42,
        saved_at="2026-11-15T10:00:00Z",
        parameters={"lr": 2e-5},
    )

    ckpt_path = mgr.save_checkpoint(mock_model, mock_tokenizer, "ckpt_1", meta)
    assert ckpt_path.exists()
    assert (ckpt_path / "checkpoint_metadata.json").exists()

    ckpts = mgr.list_checkpoints()
    assert len(ckpts) == 1
    assert ckpts[0]["name"] == "ckpt_1"
    assert ckpts[0]["metadata"]["val_macro_f1"] == 0.88
    assert mgr.get_latest_checkpoint() == str(ckpt_path)

