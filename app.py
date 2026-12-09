"""Evidence Review — Document Intelligence & Claim Verification.

Master Streamlit application. Orchestrates Member A ingestion/retrieval,
Member B NLI verification, and Member C safe composition.
"""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.ui.styles import CUSTOM_CSS
from src.ui.view_dashboard import render_dashboard
from src.ui.view_review import render_document_review
from src.ui.view_compare import render_model_comparison
from src.ui.view_evaluation import render_research_evaluation
from src.ui.view_training import render_training_view
from src.ui.view_datasets import render_datasets_view
from src.ui.view_demo import render_demo_centre
from src.ui.view_methodology import render_methodology
from src.training.checkpoint_manager import CheckpointManager


# Configure page metadata
st.set_page_config(
    page_title="Evidence Review — Document Intelligence & Claim Verification",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply unified design system styles
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _get_verifier(model_name: str | None = None, calibration_file: str | None = None):
    """Load Member B VerificationEngine lazily with optional custom checkpoint and calibration."""
    from member_b.verifier import VerificationEngine
    from member_b.config import MODEL_NAME

    target_model = model_name or MODEL_NAME
    default_artifact = Path("member_b/results/calibration_canonical_artifact.json")
    cal_path = calibration_file if (calibration_file and Path(calibration_file).exists()) else (str(default_artifact) if default_artifact.exists() else None)
    try:
        return VerificationEngine(model_name=target_model, calibration_file=cal_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize VerificationEngine ({target_model}): {exc}. "
            "Ensure model weights are pre-downloaded or network access is enabled."
        ) from exc


PAGES = [
    # User Workspace
    "Dashboard",
    "Document Review",
    "Compare Models",
    "Demo Centre",
    "Methodology",
    # Training & Evaluation Workspace
    "Dataset Management",
    "Model Training",
    "Research Evaluation",
]

# Direct deep-link navigation support
raw_url_page = str(st.query_params.get("page", "")).replace("+", " ").replace("%20", " ").strip()
default_index = PAGES.index(raw_url_page) if raw_url_page in PAGES else 1  # Default to Document Review if unspecified

# Sidebar Navigation
with st.sidebar:
    st.markdown("### Evidence Review")
    st.caption("Document Intelligence & Claim Verification")
    st.markdown("---")

    st.markdown("**Workspace Navigation**")
    selected_page = st.radio(
        "Workspace Navigation",
        PAGES,
        index=default_index,
        label_visibility="collapsed",
        key="main_navigation_radio",
    )

    st.markdown("---")
    st.markdown("**Active Verifier Model**")
    ckpt_mgr = CheckpointManager()
    ckpts = ckpt_mgr.list_checkpoints()
    model_choices = ["Baseline (cross-encoder/nli-deberta-v3-base)"] + [f"Fine-Tuned: {c['name']}" for c in ckpts]
    selected_model_label = st.selectbox(
        "Active Model",
        model_choices,
        index=0,
        label_visibility="collapsed",
        help="Select the active verifier model used across review and demonstration workflows.",
    )

    if selected_model_label.startswith("Fine-Tuned: "):
        chosen_ckpt_name = selected_model_label.replace("Fine-Tuned: ", "").strip()
        matched_ckpt = next((c for c in ckpts if c["name"] == chosen_ckpt_name), None)
        active_model_path = matched_ckpt["path"] if matched_ckpt else None
    else:
        active_model_path = None

    st.markdown("---")
    st.markdown("**Engine Specifications**")
    st.caption("• Architecture: Hybrid RAG + Cross-Encoder NLI")
    st.caption(f"• Active Model: `{Path(active_model_path).name if active_model_path else 'DeBERTa-v3 Baseline'}`")
    st.caption("• Ingestion: PyMuPDF, python-docx, TXT (No OCR)")
    st.caption("• Environment: Offline Execution Ready")
    st.caption("• Automated Tests: 96+ Passing")


def verifier_factory(calibration_file: str | None = None):
    return _get_verifier(model_name=active_model_path, calibration_file=calibration_file)


# Route to selected view
if selected_page == "Dashboard":
    render_dashboard()
elif selected_page == "Document Review":
    render_document_review(get_verifier_fn=verifier_factory)
elif selected_page == "Compare Models":
    render_model_comparison(get_verifier_fn=verifier_factory)
elif selected_page == "Research Evaluation":
    render_research_evaluation(get_verifier_fn=verifier_factory)
elif selected_page == "Dataset Management":
    render_datasets_view()
elif selected_page == "Model Training":
    render_training_view()
elif selected_page == "Demo Centre":
    render_demo_centre(get_verifier_fn=verifier_factory)
elif selected_page == "Methodology":
    render_methodology()
