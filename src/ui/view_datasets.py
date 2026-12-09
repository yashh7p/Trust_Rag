"""Datasets Management View — Inspection, Validation & Statistics."""
from __future__ import annotations

import html
import json
from pathlib import Path
import pandas as pd
import streamlit as st

from .components import render_page_header, render_safe_table
from src.datasets.dataset_registry import get_dataset_loader, list_available_datasets


def render_datasets_view() -> None:
    """Render the Dataset Management and Inspection workspace."""
    render_page_header(
        eyebrow="Research Resources & Benchmark Sets",
        title="Dataset Management",
        subtitle="Inspect, validate, and explore official benchmark datasets: RAGTruth, SciFact, FEVER, and FActScore.",
    )

    available = list_available_datasets()
    col_sel, col_sync = st.columns([3, 1], gap="medium")
    with col_sel:
        chosen_ds = st.selectbox("Select Research Dataset", available, format_func=lambda s: s.upper())
    with col_sync:
        st.write("")
        st.write("")
        sync_btn = st.button("🔄 Sync Datasets from Web", use_container_width=True, help="Download or refresh official benchmarks (SciFact from AllenAI S3, FEVER, RAGTruth, FActScore from Hugging Face).")

    if sync_btn:
        with st.spinner("Downloading authentic research datasets from official repositories..."):
            try:
                from scripts.download_datasets import main as run_download
                run_download()
                st.success("Official benchmark datasets synced and loaded successfully!")
            except Exception as exc:
                st.error(f"Dataset sync failed: {exc}")

    try:
        loader = get_dataset_loader(chosen_ds)
    except Exception as exc:
        st.error(f"Error loading {chosen_ds}: {exc}")
        return

    descriptions = {
        "scifact": "Scientific claim verification benchmark (Allen Institute for AI). Contains expert-verified biomedical claims paired with research abstracts from PubMed/CORD-19 and sentence rationales.",
        "fever": "Fact Extraction and VERification benchmark (fever.ai / FlashRAG). Contains claims verified against Wikipedia with SUPPORTS, REFUTES, and NOT ENOUGH INFO annotations.",
        "ragtruth": "Hallucination evaluation benchmark (Particle Media / wandb). Contains RAG responses with character-level hallucination span annotations across summarization and QA tasks.",
        "factscore": "Fine-grained Atomic Fact Verification framework (dskar / FActScore). Decomposes long-form model generation into atomic facts and evaluates precision against reference corpora.",
    }

    with st.container(border=True):
        st.markdown(f"#### {chosen_ds.upper()}")
        st.write(descriptions.get(chosen_ds, "Research benchmark dataset."))

        col_s1, col_s2, col_s3 = st.columns([1, 1, 2])
        with col_s1:
            split = st.selectbox("Partition Split", ["dev", "train", "test"], index=0)
        with col_s2:
            limit = st.number_input("Max Records to Preview", min_value=5, max_value=500, value=25, step=10)
        with col_s3:
            search_query = st.text_input("Filter Claims by Keyword", placeholder="Search claim text...", help="Filter preview records matching this text.")

        records = loader.load(split=split, limit=limit)
        stats = loader.get_stats(split=split)

    # Statistics display
    st.markdown("---")
    st.markdown("#### Dataset Statistics & Health")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Partition Records", stats.total_records)
    c2.metric("Duplicate Records", stats.duplicate_records)
    c3.metric("Missing Evidence Records", stats.missing_records)
    c4.metric("Avg Passages/Claim", f"{stats.avg_passages_per_claim:.1f}")

    col_dist, col_pie = st.columns([1, 1], gap="medium")
    with col_dist:
        st.markdown("**Label Distribution:**")
        dist_df = pd.DataFrame([{"Class": k.title(), "Count": v} for k, v in stats.label_distribution.items()])
        render_safe_table(dist_df, use_container_width=True, hide_index=True)

    with col_pie:
        if stats.label_distribution:
            import matplotlib.pyplot as plt
            from src.graphs.export_utils import figure_to_png_bytes
            fig, ax = plt.subplots(figsize=(4.4, 2.8), dpi=120, layout="constrained")
            colors = ["#22c55e", "#ef4444", "#94a3b8", "#f59e0b"]
            ax.pie(
                list(stats.label_distribution.values()),
                labels=[k.title() for k in stats.label_distribution.keys()],
                autopct="%1.1f%%",
                startangle=140,
                colors=colors[:len(stats.label_distribution)],
                textprops={"fontsize": 8},
            )
            ax.axis("equal")
            st.image(figure_to_png_bytes(fig), use_container_width=False)
            plt.close(fig)

    # Full-width records preview
    st.markdown("---")
    st.markdown(f"#### Record Browser ({len(records)} loaded in '{split}' split)")

    if records:
        filtered = records
        if search_query.strip():
            q = search_query.strip().lower()

            def _matches(rec) -> bool:
                if q in rec.claim.lower():
                    return True
                if q in rec.example_id.lower():
                    return True
                if q in str(rec.true_label).lower():
                    return True
                # Match metadata keys and string values (e.g. task_type, model, topic)
                for k, v in (rec.metadata or {}).items():
                    if q in str(k).lower() or q in str(v).lower():
                        return True
                # Match evidence passages text or source
                for p in rec.evidence_passages:
                    if q in p.get("text", "").lower() or q in str(p.get("source", "")).lower():
                        return True
                return False

            filtered = [r for r in records if _matches(r)]
            st.caption(f"Showing {len(filtered)} matching records for query: `{search_query}`")

        if not filtered:
            st.info(f"No records match query '{search_query}'. Try clearing or broadening the filter keywords.")
        else:
            prev_rows = []
            for r in filtered:
                ev_count = len(r.evidence_passages)
                ev_preview = r.evidence_passages[0]["text"][:120] + "..." if ev_count > 0 else "(no evidence passages)"
                # Extract clean metadata summary
                meta_parts = []
                for k, v in (r.metadata or {}).items():
                    if k in ("spans", "raw_label") or isinstance(v, (list, dict)):
                        continue
                    meta_parts.append(f"{k}: {v}")
                meta_str = " | ".join(meta_parts) if meta_parts else "-"

                prev_rows.append({
                    "Example ID": r.example_id,
                    "Claim / Response": r.claim,
                    "True Label": r.true_label.title(),
                    "Passages": ev_count,
                    "Metadata": meta_str,
                    "Evidence Preview": ev_preview,
                })
            
            preview_df = pd.DataFrame(prev_rows)
            render_safe_table(preview_df, use_container_width=True, hide_index=True, max_rows=50)

            # Download button for loaded records
            st.download_button(
                f"Download {chosen_ds.upper()} ({split}) Preview CSV",
                data=preview_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{chosen_ds}_{split}_preview.csv",
                mime="text/csv",
            )
    else:
        st.warning(f"No records found for {chosen_ds.upper()} in split '{split}'.")
        st.info("Click **'🔄 Sync Datasets from Web'** above to download the official dataset partition directly from the research repository.")

