"""Model Training & Checkpoint Management View."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

from .components import render_page_header, render_safe_table
from src.training.training_config import TrainingConfig
from src.training.checkpoint_manager import CheckpointManager
from src.training.trainer import CrossEncoderTrainer
from src.training.data_collator import prepare_training_pairs
from src.datasets.dataset_registry import get_dataset_loader


def render_training_view() -> None:
    """Render the Model Training and Checkpoint Management workspace."""
    render_page_header(
        eyebrow="Cross-Encoder Fine-Tuning & Model Management",
        title="Model Training",
        subtitle="Configure hyperparameters, fine-tune project cross-encoders on evidence-claim pairs, and manage model checkpoints.",
    )

    ckpt_mgr = CheckpointManager()
    checkpoints = ckpt_mgr.list_checkpoints()

    tab_train, tab_ckpts = st.tabs([
        "Fine-Tuning Configuration & Execution",
        f"Available Model Checkpoints ({len(checkpoints)})",
    ])

    with tab_train:
        st.markdown(
            """
            <div class="er-card-muted">
              <strong>Offline-First & CPU Safe:</strong> Fine-tunes a cross-encoder NLI model with evidence as premise and claim as hypothesis. 
              The original pretrained DeBERTa weights are preserved and never overwritten.
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("##### 1. Select Training Dataset & Base Model")
            c1, c2 = st.columns(2)
            with c1:
                base_model = st.text_input("Base Model Name / Checkpoint", value="cross-encoder/nli-deberta-v3-base")
            with c2:
                dataset_name = st.selectbox("Training Dataset", ["scifact", "fever"])

            st.markdown("##### 2. Hyperparameters & Optimization")
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                epochs = st.number_input("Epochs", min_value=1, max_value=20, value=1)
            with h2:
                lr = st.selectbox("Learning Rate", [1e-5, 2e-5, 3e-5, 5e-5], index=1)
            with h3:
                batch_size = st.selectbox("Batch Size", [2, 4, 8, 16], index=0)
            with h4:
                seed = st.number_input("Random Seed", value=42)

            run_id = st.text_input("Run Identifier / Name", value=f"ft_{dataset_name}_v1")

            start_training = st.button("Launch Fine-Tuning Run", type="primary", use_container_width=False)

        if start_training:
            with st.spinner("Preparing dataset pairs and initializing training engine..."):
                try:
                    loader = get_dataset_loader(dataset_name)
                    train_records = loader.load(split="dev", limit=30)
                    if not train_records:
                        st.error(f"No records available for dataset {dataset_name}.")
                        return

                    pairs, labels = prepare_training_pairs(train_records)
                    st.info(f"Loaded {len(pairs)} premise-hypothesis pairs for fine-tuning.")

                    config = TrainingConfig(
                        base_model_name=base_model,
                        dataset_name=dataset_name,
                        num_train_epochs=int(epochs),
                        learning_rate=float(lr),
                        per_device_train_batch_size=int(batch_size),
                        seed=int(seed),
                        run_id=run_id,
                    )

                    progress_placeholder = st.empty()
                    history_records = []

                    def progress_cb(step_dict):
                        history_records.append(step_dict)
                        progress_placeholder.caption(f"Epoch {step_dict['epoch']} complete: Val Loss = {step_dict['val_loss']}, Val F1 = {step_dict['val_macro_f1']}")

                    trainer = CrossEncoderTrainer(config=config, checkpoint_manager=ckpt_mgr)
                    result = trainer.train(
                        train_pairs=pairs,
                        train_labels=labels,
                        val_pairs=pairs,
                        val_labels=labels,
                        progress_callback=progress_cb,
                    )
                    st.session_state["latest_training_result"] = result
                    st.success(f"Fine-tuning complete! Best checkpoint saved to `{result['best_checkpoint']}`.")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

        res = st.session_state.get("latest_training_result")
        if res:
            st.markdown("#### Latest Training Run Results")
            st.caption(f"Run ID: `{res['run_id']}` | Best Val Loss: {res['best_val_loss']}")
            hist = res.get("history", [])
            if hist:
                render_safe_table(pd.DataFrame(hist), use_container_width=True, hide_index=True)

    with tab_ckpts:
        st.markdown("#### Discovered Fine-Tuned Checkpoints")
        if checkpoints:
            ckpt_rows = []
            for c in checkpoints:
                meta = c["metadata"]
                ckpt_rows.append({
                    "Checkpoint": c["name"],
                    "Base Model": meta.get("base_model"),
                    "Dataset": meta.get("dataset_name"),
                    "Epoch": meta.get("epoch"),
                    "Val Macro-F1": f"{meta.get('val_macro_f1', 0.0):.3f}",
                    "Saved At": meta.get("saved_at", "")[:19].replace("T", " "),
                    "Path": c["path"],
                })
            render_safe_table(pd.DataFrame(ckpt_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No saved checkpoints discovered in `models/finetuned/`.")

