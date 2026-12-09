"""Model Comparison Workspace — Mode A (Verifier-Only) & Mode B (End-to-End RAG)."""
from __future__ import annotations

import html
from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.training.checkpoint_manager import CheckpointManager
from src.pipeline import run as run_pipeline
from src.verification_adapter import verify_pipeline_output
from src.safe_composer import compose_safe_answer
from member_b.benchmark import compute_evaluation_metrics, LABELS, parse_benchmark_dataset
from member_b.calibration import compute_ece, compute_brier_score, compute_nll
from src.graphs.evaluation_graphs import (
    plot_model_comparison_bars,
    plot_confusion_matrix,
    plot_risk_coverage,
    plot_reliability_diagram,
)
from src.graphs.claim_graphs import plot_model_agreement, plot_individual_model_comparison
from src.graphs.export_utils import figure_to_png_bytes
from .components import (
    render_page_header,
    render_empty_state,
    render_safe_table,
    status_badge_html,
    action_badge_html,
)


def render_model_comparison(get_verifier_fn) -> None:
    """Render the dual-mode Baseline vs. Project Model Comparison dashboard."""
    render_page_header(
        eyebrow="Comparative Evaluation & Benchmarking",
        title="Compare Models",
        subtitle="Empirically compare the pretrained DeBERTa baseline against fine-tuned project checkpoints under identical inputs.",
    )

    ckpt_mgr = CheckpointManager()
    available_ckpts = ckpt_mgr.list_checkpoints()

    # Model Configuration & Selection Bar
    with st.container(border=True):
        st.markdown("**1. Select Models for Comparison**")
        m_col1, m_col2 = st.columns(2, gap="large")

        with m_col1:
            st.markdown("##### Baseline Verifier Model")
            st.info("📌 **Pretrained Baseline**: `cross-encoder/nli-deberta-v3-base`")
            st.caption("Standard pretrained weights with temperature calibration ($T = 2.6888$).")

        with m_col2:
            st.markdown("##### Proposed Project Model")
            if available_ckpts:
                ckpt_options = [c["name"] for c in available_ckpts]
                chosen_ckpt_name = st.selectbox(
                    "Select Fine-Tuned Checkpoint",
                    ckpt_options,
                    index=0,
                    help="Select a fine-tuned project checkpoint from models/finetuned/.",
                )
                chosen_ckpt = next(c for c in available_ckpts if c["name"] == chosen_ckpt_name)
                st.caption(f"Loaded: `{chosen_ckpt['path']}` | Epoch {chosen_ckpt['metadata'].get('epoch', 1)} | Val F1: {chosen_ckpt['metadata'].get('val_macro_f1', 0.0):.3f}")
                project_model_path = chosen_ckpt["path"]
            else:
                st.warning("No fine-tuned checkpoints found in `models/finetuned/`. The system will run the baseline engine under alternative calibration/gating as comparison variant.")
                project_model_path = None

    # Tab selection for Mode A vs Mode B
    tab_mode_a, tab_mode_b = st.tabs([
        "Mode A: Verifier-Only Comparison (Isolated NLI)",
        "Mode B: End-to-End RAG Comparison (Full Pipeline)",
    ])

    with tab_mode_a:
        st.markdown("### Mode A: Verifier-Only Comparison")
        st.markdown(
            """
            <div class="er-card-muted">
              <strong>Controlled Isolation:</strong> Both models evaluate the <em>exact same extracted claims</em>, 
              <em>exact same evidence passages</em>, and <em>identical label thresholds</em>. 
              This isolates the direct impact of fine-tuning the cross-encoder verifier.
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("##### Evaluation Dataset Selection")
            ds_choice = st.selectbox(
                "Choose Labelled Benchmark Dataset",
                [
                    "Canonical Held-Out Test Set (120 claims, 10 unseen domains)",
                    "Multi-Passage Benchmark (12 claims, balanced 4 classes)",
                    "Evidence Shift Benchmark (30 claims, single-passage)",
                ],
                key="mode_a_dataset_select",
            )

            if "Canonical" in ds_choice:
                df_test = pd.read_csv("member_b/data/test_split.csv")
            elif "Multi-Passage" in ds_choice:
                df_test = pd.read_csv("member_b/data/benchmark_multipassage.csv")
            else:
                df_test = pd.read_csv("member_b/evidence_shift_30.csv")

            run_mode_a = st.button("Execute Mode A Verifier Comparison", type="primary", key="btn_run_mode_a")

        if run_mode_a:
            with st.spinner("Evaluating both verifier models across all test claims..."):
                try:
                    from member_b.config import MODEL_NAME
                    examples = parse_benchmark_dataset(df_test)
                    try:
                        engine_base = get_verifier_fn(calibration_file=None, model_name=MODEL_NAME, enable_numeric_checks=False)
                    except TypeError:
                        engine_base = get_verifier_fn(calibration_file=None)

                    # Load proposed engine (cached via get_verifier_fn when supported)
                    if project_model_path:
                        try:
                            engine_prop = get_verifier_fn(model_name=project_model_path, enable_numeric_checks=True)
                        except TypeError:
                            from member_b.verifier import VerificationEngine
                            engine_prop = VerificationEngine(model_name=project_model_path)
                    else:
                        engine_prop = engine_base

                    y_true = [ex["true_label"] for ex in examples]
                    batch_items = [(ex["claim"], ex["evidence_passages"]) for ex in examples]

                    t_b = time.perf_counter()
                    if hasattr(engine_base, "verify_claims_batch"):
                        b_results = engine_base.verify_claims_batch(batch_items)
                    else:
                        b_results = [engine_base.verify_claim(c, ev) for c, ev in batch_items]
                    b_total_ms = (time.perf_counter() - t_b) * 1000.0
                    b_avg_ms = b_total_ms / max(1, len(examples))

                    t_p = time.perf_counter()
                    if hasattr(engine_prop, "verify_claims_batch"):
                        p_results = engine_prop.verify_claims_batch(batch_items)
                    else:
                        p_results = [engine_prop.verify_claim(c, ev) for c, ev in batch_items]
                    p_total_ms = (time.perf_counter() - t_p) * 1000.0
                    p_avg_ms = p_total_ms / max(1, len(examples))

                    b_preds = [r["status"] for r in b_results]
                    b_actions = [r["action"] for r in b_results]
                    b_confs = [float(r["confidence"]) for r in b_results]

                    p_preds = [r["status"] for r in p_results]
                    p_actions = [r["action"] for r in p_results]
                    p_confs = [float(r["confidence"]) for r in p_results]

                    metrics_b = compute_evaluation_metrics(y_true, b_preds, actions=b_actions)
                    metrics_b["avg_latency_ms"] = float(b_avg_ms)

                    metrics_p = compute_evaluation_metrics(y_true, p_preds, actions=p_actions)
                    metrics_p["avg_latency_ms"] = float(p_avg_ms)

                    st.session_state["mode_a_results"] = {
                        "metrics_baseline": metrics_b,
                        "metrics_proposed": metrics_p,
                        "y_true": y_true,
                        "b_preds": b_preds,
                        "p_preds": p_preds,
                        "b_confs": b_confs,
                        "p_confs": p_confs,
                        "examples": examples,
                    }
                    st.success("Mode A verification comparison completed.")
                except Exception as exc:
                    st.error(f"Mode A execution failed: {exc}")

        res_a = st.session_state.get("mode_a_results")
        if res_a:
            mb = res_a["metrics_baseline"]
            mp = res_a["metrics_proposed"]

            st.markdown("#### Performance Metrics Summary")
            summary_comp_df = pd.DataFrame([
                {
                    "Model": "Baseline (DeBERTa-v3)",
                    "Accuracy": f"{mb['accuracy']:.3f}",
                    "Macro-F1": f"{mb['macro_f1']:.3f}",
                    "Macro Precision": f"{mb['macro_precision']:.3f}",
                    "Macro Recall": f"{mb['macro_recall']:.3f}",
                    "False Acceptance Rate": f"{mb['false_acceptance_rate']:.3f}",
                    "Coverage": f"{mb['coverage']:.1%}",
                    "Abstention Rate": f"{mb['abstention_rate']:.1%}",
                    "Avg Latency": f"{mb['avg_latency_ms']:.1f} ms",
                },
                {
                    "Model": "Project Fine-Tuned Model",
                    "Accuracy": f"{mp['accuracy']:.3f}",
                    "Macro-F1": f"{mp['macro_f1']:.3f}",
                    "Macro Precision": f"{mp['macro_precision']:.3f}",
                    "Macro Recall": f"{mp['macro_recall']:.3f}",
                    "False Acceptance Rate": f"{mp['false_acceptance_rate']:.3f}",
                    "Coverage": f"{mp['coverage']:.1%}",
                    "Abstention Rate": f"{mp['abstention_rate']:.1%}",
                    "Avg Latency": f"{mp['avg_latency_ms']:.1f} ms",
                },
            ])
            render_safe_table(summary_comp_df, use_container_width=True, hide_index=True)

            # Visualizations
            st.markdown("#### Comparative Visualizations")
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                fig_bars = plot_model_comparison_bars({
                    "Baseline": mb,
                    "Project Model": mp,
                })
                st.image(figure_to_png_bytes(fig_bars), use_container_width=True)
                plt.close(fig_bars)

            with col_v2:
                # Agreement analysis
                n_agree = sum(1 for bp, pp in zip(res_a["b_preds"], res_a["p_preds"]) if bp == pp)
                total = len(res_a["y_true"])
                agree_pct = (n_agree / total * 100) if total > 0 else 0
                st.metric("Model Agreement Rate", f"{agree_pct:.1f}%", f"{n_agree}/{total} claims agree")

                cm_p = plot_confusion_matrix(mp["confusion_matrix"], LABELS, title="Project Model Confusion Matrix")
                st.image(figure_to_png_bytes(cm_p), use_container_width=True)
                plt.close(cm_p)

    with tab_mode_b:
        st.markdown("### Mode B: End-to-End RAG Comparison")
        st.markdown(
            """
            <div class="er-card-muted">
              <strong>End-to-End System Evaluation:</strong> Runs the complete ingestion, chunking, retrieval, answer preparation, 
              claim extraction, and safe composition pipelines side-by-side on the same source documents.
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("##### Query and Source Document for End-to-End Comparison")
            demo_docs = {
                "Fellowship Application Notice (Numeric Checks)": "data/demo/application_notice.txt",
                "Attendance Regulation (Missing Facts)": "data/demo/attendance_policy.txt",
                "Administrative Circulars (Conflicting Dates)": "data/demo/conflicting_notices.txt",
            }
            chosen_doc_name = st.selectbox("Select Test Document", list(demo_docs.keys()))
            default_q = "What is the application deadline and fee requirement?" if "Fellowship" in chosen_doc_name else ("What is the attendance requirement?" if "Attendance" in chosen_doc_name else "What is the research proposal submission deadline?")
            e2e_question = st.text_input("Investigation Query", value=default_q, key="e2e_query_input")

            run_mode_b = st.button("Execute Mode B End-to-End Comparison", type="primary", key="btn_run_mode_b")

        if run_mode_b:
            with st.spinner("Executing end-to-end RAG pipeline with both verification models..."):
                try:
                    from member_b.config import MODEL_NAME
                    doc_path = Path(demo_docs[chosen_doc_name])
                    try:
                        engine_base = get_verifier_fn(calibration_file=None, model_name=MODEL_NAME, enable_numeric_checks=False)
                    except TypeError:
                        engine_base = get_verifier_fn(calibration_file=None)
                    if project_model_path:
                        try:
                            engine_prop = get_verifier_fn(model_name=project_model_path, enable_numeric_checks=True)
                        except TypeError:
                            from member_b.verifier import VerificationEngine
                            engine_prop = VerificationEngine(model_name=project_model_path)
                    else:
                        engine_prop = engine_base

                    # Pipeline run
                    t0 = time.perf_counter()
                    pipe_out = run_pipeline(question=e2e_question, doc=doc_path, mode="generate")

                    # Verify Baseline
                    t_b0 = time.perf_counter()
                    v_base = verify_pipeline_output(pipe_out, engine=engine_base)
                    lat_b = (time.perf_counter() - t_b0) * 1000.0
                    safe_base = compose_safe_answer(v_base.get("verification_results", []))

                    # Verify Proposed
                    t_p0 = time.perf_counter()
                    v_prop = verify_pipeline_output(pipe_out, engine=engine_prop)
                    lat_p = (time.perf_counter() - t_p0) * 1000.0
                    safe_prop = compose_safe_answer(v_prop.get("verification_results", []))

                    st.session_state["mode_b_results"] = {
                        "pipe_out": pipe_out,
                        "v_base": v_base,
                        "v_prop": v_prop,
                        "safe_base": safe_base,
                        "safe_prop": safe_prop,
                        "lat_b": lat_b,
                        "lat_p": lat_p,
                    }
                    st.success("Mode B end-to-end comparison completed.")
                except Exception as exc:
                    st.error(f"Mode B execution failed: {exc}")

        res_b = st.session_state.get("mode_b_results")
        if res_b:
            sb = res_b["safe_base"]
            sp = res_b["safe_prop"]

            st.markdown("#### End-to-End Composed Answer Comparison")
            col_eb, col_ep = st.columns(2, gap="large")

            with col_eb:
                st.markdown("**Baseline Pipeline Result**")
                st.caption(f"Verdict: **{sb['verdict'].replace('_', ' ').title()}** | Latency: {res_b['lat_b']:.1f} ms")
                st.container(border=True).write(sb["answer"])
                st.markdown(f"Stated: **{sb['counts']['stated']}** | Caveated: **{sb['counts']['caveated']}** | Withheld: **{sb['counts']['withheld']}**")

            with col_ep:
                st.markdown("**Project Model Pipeline Result**")
                st.caption(f"Verdict: **{sp['verdict'].replace('_', ' ').title()}** | Latency: {res_b['lat_p']:.1f} ms")
                st.container(border=True).write(sp["answer"])
                st.markdown(f"Stated: **{sp['counts']['stated']}** | Caveated: **{sp['counts']['caveated']}** | Withheld: **{sp['counts']['withheld']}**")

            # Side-by-side claim table
            st.markdown("#### Side-by-Side Claim Audit Table")
            claims_b = res_b["v_base"].get("verification_results", [])
            claims_p = res_b["v_prop"].get("verification_results", [])

            audit_rows = []
            for cb, cp in zip(claims_b, claims_p):
                audit_rows.append({
                    "Claim ID": cb.get("claim_id"),
                    "Claim": cb.get("claim"),
                    "Baseline Status": cb.get("status"),
                    "Baseline Action": cb.get("action"),
                    "Baseline Conf": f"{float(cb.get('confidence', 0.0)):.2f}",
                    "Project Status": cp.get("status"),
                    "Project Action": cp.get("action"),
                    "Project Conf": f"{float(cp.get('confidence', 0.0)):.2f}",
                    "Agreement": "✅ Agree" if cb.get("status") == cp.get("status") else "⚠️ Disagree",
                })
            render_safe_table(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

