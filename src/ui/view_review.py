"""Document Review View — Ingestion, Claim Extraction, Verification & Automatic Graphs."""
from __future__ import annotations

import html
from pathlib import Path
import time
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.config import SETTINGS
from src.pipeline import run as run_pipeline
from src.safe_composer import compose_safe_answer
from src.verification_adapter import verify_pipeline_output
from src.graphs.claim_graphs import (
    plot_claim_confidences,
    plot_category_distribution,
    plot_evidence_distribution,
    plot_model_agreement,
    plot_individual_model_comparison,
)
from src.graphs.export_utils import figure_to_png_bytes, figure_to_pdf_bytes
from .components import (
    render_page_header,
    render_empty_state,
    status_badge_html,
    action_badge_html,
    format_citation,
    generate_audit_csv,
    generate_audit_json,
    generate_audit_excel,
    render_safe_table,
)


def render_document_review(get_verifier_fn) -> None:
    """Render the primary Document Review workspace."""
    render_page_header(
        eyebrow="Document Intelligence & Claim Verification",
        title="Document Review",
        subtitle="Ingest complex regulatory or institutional documents, extract factual claims, verify groundedness with NLI cross-encoders, and inspect automatic analytical graphs.",
    )

    # Maintain multi-document store and widget reset state in session state
    if "uploaded_doc_store" not in st.session_state:
        st.session_state["uploaded_doc_store"] = {}
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "removed_doc_ids" not in st.session_state:
        st.session_state["removed_doc_ids"] = set()

    max_upload_mb = SETTINGS.max_upload_size_bytes / (1024 * 1024)
    max_upload_mb_str = f"{max_upload_mb:.0f}" if max_upload_mb.is_integer() else f"{max_upload_mb:.1f}"

    # 1. Document Upload & Management Section
    with st.container(border=True):
        st.markdown("**1. Document Upload & Document Management**")
        upload_col1, upload_col2 = st.columns([3, 1], gap="medium")

        with upload_col1:
            uploaded_files = st.file_uploader(
                f"Select documents (PDF, TXT, DOCX — up to {max_upload_mb_str} MB per file)",
                type=["pdf", "txt", "docx"],
                accept_multiple_files=True,
                key=f"doc_uploader_{st.session_state['uploader_key']}",
                help="Text-based documents only. Multiple files can be uploaded at once.",
            )

        with upload_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("Clear All Documents", use_container_width=True):
                st.session_state["uploaded_doc_store"] = {}
                st.session_state["removed_doc_ids"] = set()
                st.session_state["uploader_key"] += 1
                st.session_state.pop("pipeline_output", None)
                st.session_state.pop("verified_output", None)
                st.session_state.pop("alt_verified_output", None)
                st.session_state.pop("prep_latency_s", None)
                st.session_state.pop("verify_latency_s", None)
                st.rerun()

        # Update document store (ignoring files explicitly removed in this uploader batch)
        if uploaded_files:
            removed_ids = st.session_state["removed_doc_ids"]
            for f in uploaded_files:
                fid = getattr(f, "file_id", f.name)
                if fid in removed_ids:
                    continue
                if f.size > SETTINGS.max_upload_size_bytes:
                    st.error(f"File '{f.name}' ({f.size / (1024*1024):.1f} MB) exceeds maximum allowed limit of {max_upload_mb_str} MB.")
                else:
                    st.session_state["uploaded_doc_store"][f.name] = f

        # Display active documents list with individual removal
        doc_store = st.session_state["uploaded_doc_store"]
        if doc_store:
            total_mb = sum(getattr(f, "size", 0) for f in doc_store.values()) / (1024 * 1024)
            st.markdown(f"**Loaded Documents ({len(doc_store)} active • {total_mb:.2f} MB total):**")
            cols_btn = st.columns(min(len(doc_store), 4))
            for idx, (doc_name, doc_file) in enumerate(list(doc_store.items())):
                sz_mb = doc_file.size / (1024 * 1024)
                c_idx = idx % len(cols_btn)
                with cols_btn[c_idx]:
                    st.caption(f"📄 `{doc_name}` ({sz_mb:.2f} MB)")
                    if st.button("Remove", key=f"remove_doc_{idx}_{doc_name}", help=f"Remove {doc_name}"):
                        removed_f = doc_store.pop(doc_name, None)
                        if removed_f is not None:
                            st.session_state["removed_doc_ids"].add(getattr(removed_f, "file_id", doc_name))
                        st.session_state.pop("pipeline_output", None)
                        st.session_state.pop("verified_output", None)
                        st.session_state.pop("alt_verified_output", None)
                        st.rerun()
        else:
            st.caption("No documents currently loaded. Upload one or more documents above to begin.")

        st.caption(
            "🔒 **In-Memory Session Privacy**: Uploaded documents and verification states are processed in memory and never written to permanent disk."
        )

    # 2. Configurable Chunking & Retrieval Controls
    with st.container(border=True):
        st.markdown("**2. Adjustable Chunking & Retrieval Configuration**")
        cfg_col1, cfg_col2 = st.columns(2, gap="large")

        with cfg_col1:
            st.markdown("##### Chunking Controls")
            chunk_size = st.slider(
                "Chunk Size (words)",
                min_value=50,
                max_value=1000,
                value=int(SETTINGS.chunk_size_words),
                step=10,
                help="Determines the target length of individual text chunks extracted from documents.",
            )
            max_allowed_overlap = min(200, chunk_size - 10)
            chunk_overlap = st.slider(
                "Chunk Overlap (words)",
                min_value=0,
                max_value=max_allowed_overlap,
                value=min(int(SETTINGS.chunk_overlap_words), max_allowed_overlap),
                step=5,
                help="Word overlap between successive chunks to preserve contextual boundary information.",
            )
            if chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be strictly smaller than chunk size.")

        with cfg_col2:
            st.markdown("##### Retrieval Controls")
            retrieval_method_label = st.selectbox(
                "Retrieval Algorithm",
                [
                    "Hybrid (BM25/TF-IDF + MiniLM Dense Embeddings)",
                    "Lexical (BM25 / TF-IDF)",
                    "Dense Semantic (MiniLM Cosine Similarity)",
                ],
                index=0,
                help="Choose between lexical keyword matching, dense neural embeddings, or combined hybrid scoring.",
            )
            method_map = {
                "Hybrid (BM25/TF-IDF + MiniLM Dense Embeddings)": "hybrid",
                "Lexical (BM25 / TF-IDF)": "tfidf",
                "Dense Semantic (MiniLM Cosine Similarity)": "dense",
            }
            retrieval_method = method_map[retrieval_method_label]

            k_col, thresh_col = st.columns(2)
            with k_col:
                top_k = st.slider(
                    "Top-k Passages",
                    min_value=1,
                    max_value=10,
                    value=int(SETTINGS.retrieval_default_k),
                    help="Number of candidate evidence passages to retrieve per query or claim.",
                )
            with thresh_col:
                min_retrieval_thresh = st.slider(
                    "Min Relevance Gate",
                    min_value=0.0,
                    max_value=0.80,
                    value=0.0,
                    step=0.05,
                    help="Filter candidate chunks scoring below this threshold.",
                )

    # 3. Investigation Query & Answer Mode
    with st.container(border=True):
        st.markdown("**3. Query & Answer Audit**")
        question = st.text_input(
            "Query or Investigation Question",
            placeholder="e.g., What is the application deadline and fee requirement?",
            help="The question used to retrieve relevant evidence passages from the document.",
        )

        mode_label = st.radio(
            "Answer Input Mode",
            ["Generate from document", "Paste an answer to audit", "Known-bad answer demonstration"],
            horizontal=True,
            help="'Generate from document' uses extractive retrieval. 'Paste an answer' lets you audit external model answers without configuring an external LLM.",
        )
        mode_map = {
            "Generate from document": "generate",
            "Paste an answer to audit": "manual",
            "Known-bad answer demonstration": "demo_bad",
        }
        mode = mode_map[mode_label]

        supplied_answer = None
        if mode != "generate":
            prompt_label = "Paste the answer to be decomposed and audited" if mode == "manual" else "Paste the deliberately faulty / ungrounded answer"
            supplied_answer = st.text_area(
                prompt_label,
                height=110,
                placeholder="Enter factual statements to verify...",
            )

        submit_disabled = (not doc_store) or (not question.strip()) or (chunk_overlap >= chunk_size)
        btn_col, _ = st.columns([1, 3])
        with btn_col:
            submitted = st.button("Prepare Answer & Claims", type="primary", disabled=submit_disabled, use_container_width=True)

    if submitted:
        if mode != "generate" and not (supplied_answer or "").strip():
            st.error("Please supply an answer text before proceeding.")
        else:
            with st.spinner("Processing document, dividing chunks, executing retrieval, and extracting claims..."):
                try:
                    docs_to_run = list(doc_store.values())
                    doc_arg = docs_to_run[0] if len(docs_to_run) == 1 else docs_to_run

                    t_prep = time.perf_counter()
                    output = run_pipeline(
                        question=question,
                        doc=doc_arg,
                        answer=supplied_answer,
                        mode=mode,
                        top_k=top_k,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        retrieval_method=retrieval_method,
                        retrieval_min_threshold=min_retrieval_thresh,
                    )
                    prep_elapsed = time.perf_counter() - t_prep
                    st.session_state["pipeline_output"] = output
                    st.session_state["prep_latency_s"] = prep_elapsed
                    st.session_state.pop("verified_output", None)
                    st.success(f"Prepared {len(output.get('claims', []))} claim(s) from {len(doc_store)} document(s) ({output.get('metadata', {}).get('chunk_count', 0)} chunks generated in {prep_elapsed:.2f}s).")
                except Exception as exc:
                    st.error(f"Pipeline execution failed: {exc}")

    output = st.session_state.get("pipeline_output")
    if not output:
        render_empty_state(
            title="No Active Query Output",
            description="Upload one or more documents above, set chunking and retrieval options, and enter a question to extract verifiable claims.",
            hint=f"Supports multiple PDF, TXT, and DOCX files up to {max_upload_mb_str} MB each. You can also run pre-configured scenarios in the Demo Centre.",
        )
        return

    # 4. Pipeline Decomposition & Chunk Preview View
    st.markdown("---")
    st.markdown("**4. Extracted Claims & Retrieved Context**")

    left_col, right_col = st.columns([1, 1], gap="large")
    with left_col:
        st.markdown("**Raw Answer**")
        st.container(border=True).write(output.get("raw_answer", ""))
        st.caption(f"Source(s): `{output.get('source')}` | Chunks Indexed: {output.get('metadata', {}).get('chunk_count', 0)} | Chunk Size: {output.get('metadata', {}).get('chunk_size_words', 120)} words")

    with right_col:
        st.markdown("**Extracted Factual Claims**")
        claims_list = output.get("claims", [])
        if claims_list:
            for c in claims_list:
                st.markdown(f"**`{c['claim_id']}`** · {c['claim']}")
        else:
            if output.get("answer_status") == "no_evidence":
                st.info("The document contains no evidence to answer this query. The query will be evaluated directly as a hypothesis claim when you click **'Verify Claims with Cross-Encoder'** below.")
            else:
                st.warning("No discrete factual claims were extracted from the answer. Click **'Verify Claims with Cross-Encoder'** below to test the query directly against the evidence.")


    # Chunk preview expander
    chunks = output.get("chunks", [])
    if chunks:
        with st.expander(f"Inspect Generated Chunks ({len(chunks)} total chunks created)", expanded=False):
            st.caption(f"Configured Chunk Size: {output.get('metadata', {}).get('chunk_size_words')} words | Overlap: {output.get('metadata', {}).get('chunk_overlap_words')} words")
            for c in chunks[:5]:
                cite = f"Page {c.get('page')}" if c.get('page') is not None else f"Paragraph {c.get('paragraph', 1)}"
                st.markdown(f"**Chunk `{c.get('chunk_id')}`** · <span class='er-citation-tag'>{cite}</span> · `{c.get('source')}` ({c.get('word_count')} words)", unsafe_allow_html=True)
                st.markdown(f"<div class='er-card-muted' style='font-size:0.84rem;'>{html.escape(c.get('text', ''))}</div>", unsafe_allow_html=True)
            if len(chunks) > 5:
                st.caption(f"... and {len(chunks) - 5} more chunks.")

    retrieved_passages = output.get("retrieved_passages", [])
    with st.expander(f"Retrieved Evidence Chunks ({len(retrieved_passages)})", expanded=False):
        if retrieved_passages and max((float(p.get("score", 0.0)) for p in retrieved_passages), default=0.0) <= 0.0:
            st.info("No passage matched your query keywords/semantics (all retrieval scores are 0.000). These unmatched fallback chunks will be excluded from claim verification.")
        for p in retrieved_passages:
            citation = format_citation(p)
            meth = p.get("retrieval_method", "retrieval")
            st.markdown(f"<span class='er-citation-tag'>{html.escape(citation)}</span> · **Score {p.get('score', 0.0):.3f}** · <em>{html.escape(meth)}</em>", unsafe_allow_html=True)
            st.markdown(f"<div class='er-evidence-box'>{html.escape(p.get('text', ''))}</div>", unsafe_allow_html=True)

    warnings = output.get("warnings", [])
    if warnings:
        with st.expander(f"Pipeline Diagnostic Notices ({len(warnings)})", expanded=False):
            for w in warnings:
                st.caption(f"• {w}")

    # 5. Verification Execution Controls
    st.markdown("---")
    st.markdown("**5. Claim Verification Controls**")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 1])
    with ctrl_col1:
        enable_relevance = st.checkbox(
            "Apply Relevance Gating",
            value=True,
            help="Filters out irrelevant passages (semantic similarity < 0.30) before cross-encoder scoring so unrelated text does not trigger false contradictions.",
        )
    with ctrl_col2:
        use_calibration = st.checkbox(
            "Enable Temperature Calibration",
            value=True,
            help="Applies fitted temperature scaling to raw cross-encoder logits.",
        )
    with ctrl_col3:
        compare_baseline_mode = st.checkbox(
            "Compare Baseline vs. Project Model",
            value=False,
            help="Run both models to automatically produce agreement and model comparison charts.",
        )

    verify_btn = st.button(
        "Verify Claims with Cross-Encoder",
        type="primary",
        disabled=False,
        use_container_width=False,
        help="Execute DeBERTa-v3 cross-encoder inference to verify groundedness against retrieved passages.",
    )

    if verify_btn:
        with st.spinner("Executing DeBERTa-v3 cross-encoder inference and numeric conflict checks..."):
            try:
                cal_path = "member_b/results/calibration_canonical_artifact.json" if use_calibration else None
                engine = get_verifier_fn(calibration_file=cal_path)

                # If no discrete claims were extracted from document (e.g. no evidence found),
                # formulate the user's question as a hypothesis claim so the cross-encoder
                # can explicitly test groundedness against the retrieved document context.
                target_output = dict(output)
                if not target_output.get("verification_inputs"):
                    q = target_output.get("question", "").strip() or "User Inquiry"
                    passages = target_output.get("retrieved_passages", [])
                    # Only treat passages with positive retrieval signal (> 0.0) as candidate evidence;
                    # zero-score fallback chunks must not trigger spurious NLI contradictions/conflicts.
                    relevant_passages = [p for p in passages if float(p.get("score", 0.0)) > 0.0]
                    evidence = [
                        {
                            "chunk_id": p.get("chunk_id"),
                            "text": p.get("text", ""),
                            "page": p.get("page"),
                            "source": p.get("source"),
                            "score": float(p.get("score", 0.0)),
                            "paragraph": p.get("paragraph"),
                        }
                        for p in relevant_passages
                    ]
                    target_output["verification_inputs"] = [{
                        "claim_id": "C1 (Hypothesis)",
                        "claim": q,
                        "text": q,
                        "evidence": evidence,
                        "passages": [p.get("text", "") for p in relevant_passages],
                        "passage_refs": [],
                    }]

                t_verify = time.perf_counter()
                verified = verify_pipeline_output(
                    target_output,
                    engine=engine,
                    enable_relevance_gate=enable_relevance,
                )
                verify_elapsed = time.perf_counter() - t_verify
                st.session_state["verified_output"] = verified
                st.session_state["verify_latency_s"] = verify_elapsed

                if compare_baseline_mode:
                    # Compare genuine Baseline (uncalibrated pretrained DeBERTa, no numeric/relevance guards)
                    # against the Proposed Project Model (fine-tuned checkpoint + calibration + guards).
                    from member_b.config import MODEL_NAME
                    from src.training.checkpoint_manager import CheckpointManager

                    try:
                        baseline_eng = get_verifier_fn(
                            calibration_file=None,
                            model_name=MODEL_NAME,
                            enable_numeric_checks=False,
                        )
                    except TypeError:
                        baseline_eng = get_verifier_fn(calibration_file=None)
                    baseline_verified = verify_pipeline_output(
                        target_output,
                        engine=baseline_eng,
                        enable_relevance_gate=False,
                    )

                    ckpts = CheckpointManager().list_checkpoints()
                    preferred_ckpt = next(
                        (c for c in ckpts if "project_model" in c["name"].lower()),
                        ckpts[0] if ckpts else None,
                    )
                    if preferred_ckpt:
                        try:
                            proposed_eng = get_verifier_fn(
                                calibration_file="member_b/results/calibration_canonical_artifact.json",
                                model_name=preferred_ckpt["path"],
                                enable_numeric_checks=True,
                            )
                        except TypeError:
                            proposed_eng = engine
                    else:
                        proposed_eng = engine
                    proposed_verified = verify_pipeline_output(
                        target_output,
                        engine=proposed_eng,
                        enable_relevance_gate=True,
                    )
                    st.session_state["baseline_compare_output"] = baseline_verified
                    st.session_state["proposed_compare_output"] = proposed_verified
                    st.session_state["alt_verified_output"] = baseline_verified
                else:
                    st.session_state.pop("baseline_compare_output", None)
                    st.session_state.pop("proposed_compare_output", None)
                    st.session_state.pop("alt_verified_output", None)

                st.success(f"Claim verification completed in {verify_elapsed:.2f}s.")
            except Exception as exc:
                st.error(f"Verification execution failed: {exc}")


    verified = st.session_state.get("verified_output")
    if not verified:
        return

    results = verified.get("verification_results", [])
    safe = compose_safe_answer(results)

    # 6. Verification Findings & Trust Summary
    st.markdown("---")
    st.markdown("**6. Verification Findings & Trust Summary**")

    counts = {
        "supported": sum(1 for r in results if r.get("status") == "supported"),
        "contradicted": sum(1 for r in results if r.get("status") == "contradicted"),
        "conflicting": sum(1 for r in results if r.get("status") == "conflicting"),
        "insufficient": sum(1 for r in results if r.get("status") == "insufficient"),
    }
    total_claims = len(results)
    trust_pct = (counts["supported"] / total_claims * 100.0) if total_claims else 0.0
    verdict_short_map = {
        "answer": "Verified",
        "answer_with_caveats": "Caveats",
        "partial_answer": "Partial",
        "partial_answer_with_caveats": "Partial*",
        "abstain": "Abstain",
    }
    raw_verdict = safe["verdict"]
    verdict_display = verdict_short_map.get(raw_verdict, raw_verdict.replace("_", " ").title())
    prep_s = st.session_state.get("prep_latency_s")
    ver_s = st.session_state.get("verify_latency_s")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Supported", counts["supported"])
    m2.metric("Contradicted", counts["contradicted"])
    m3.metric("Conflicting", counts["conflicting"])
    m4.metric("Insufficient", counts["insufficient"])
    m5.metric("Trust Score", f"{trust_pct:.0f}%")
    m6.metric("Policy Verdict", verdict_display, help=f"Full policy decision: {raw_verdict.replace('_', ' ').title()}")
    if prep_s is not None or ver_s is not None:
        timing_parts = []
        if prep_s is not None:
            timing_parts.append(f"Prep & Retrieval: **{prep_s:.2f}s**")
        if ver_s is not None:
            timing_parts.append(f"NLI Verification: **{ver_s:.2f}s**")
        st.caption(" · ".join(timing_parts) + f" · Claims Audited: **{total_claims}**")

    # 7. Claim-Level Findings Cards
    st.markdown("**Detailed Claim Findings**")
    for item in results:
        status = item.get("status", "insufficient")
        action = item.get("action", "withhold")
        conf = float(item.get("confidence", 0.0))
        claim_id = item.get("claim_id", "Claim")

        with st.container(border=True):
            header_col1, header_col2 = st.columns([3, 1])
            with header_col1:
                st.markdown(
                    f"**`{claim_id}`** · {status_badge_html(status)} &nbsp; {action_badge_html(action)}",
                    unsafe_allow_html=True,
                )
            with header_col2:
                conf_label = "Calibrated Probability" if verified.get("is_calibrated") else "Confidence Score"
                st.markdown(f"<div style='text-align:right; font-size:0.8rem; color:#64748b;'>{conf_label}: <strong>{conf:.3f}</strong></div>", unsafe_allow_html=True)

            st.markdown(f"**Claim:** {item.get('claim', '')}")
            if item.get("reason"):
                st.caption(f"Analysis: {item.get('reason')}")

            evidence_rows = item.get("evidence") or []
            if evidence_rows:
                st.markdown("<div style='font-size:0.8rem; font-weight:600; color:#475569; margin-top:6px;'>Grounding Evidence:</div>", unsafe_allow_html=True)
                for ev in evidence_rows:
                    cite = format_citation(ev)
                    src = ev.get("source") or "Document"
                    rel = ev.get("relation", "evidence").title()
                    box_class = "er-evidence-box-contradict" if rel.lower() == "contradiction" else "er-evidence-box"
                    st.markdown(
                        f"""
                        <div class='{box_class}'>
                          <span class='er-citation-tag'>{html.escape(cite)}</span> &nbsp;
                          <strong>{html.escape(src)}</strong> · <em>{html.escape(rel)}</em><br>
                          {html.escape(ev.get('text', ''))}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No decisive NLI evidence window met the threshold. Candidate passages preserved for review:")
                for cand in item.get("candidate_evidence", [])[:2]:
                    cite = format_citation(cand)
                    st.markdown(f"<span class='er-citation-tag'>{html.escape(cite)}</span> · <em>Candidate passage</em>", unsafe_allow_html=True)
                    st.markdown(f"<div class='er-evidence-box'>{html.escape(cand.get('text', ''))}</div>", unsafe_allow_html=True)

    # 8. Verified Safe Answer Composition
    st.markdown("---")
    st.markdown("**7. Verified Safe Answer Composition**")

    before_col, after_col = st.columns(2, gap="large")
    with before_col:
        st.markdown("**Original Unverified Answer**")
        st.container(border=True).write(output.get("raw_answer", ""))
        if safe["withheld_claims"]:
            st.markdown("<div style='font-size:0.8rem; font-weight:600; color:#991b1b; margin-top:6px;'>Withheld / Disqualified Statements:</div>", unsafe_allow_html=True)
            for w in safe["withheld_claims"]:
                st.markdown(f"<del style='color:#b91c1c; font-size:0.88rem;'>{html.escape(w['claim'])}</del>", unsafe_allow_html=True)

    with after_col:
        st.markdown("**Conservative Verified Answer**")
        st.container(border=True).write(safe["answer"])
        st.caption(f"Composer Decision: **{safe['verdict'].replace('_', ' ').title()}**")

    # 9. Automatic Result Graphs
    st.markdown("---")
    st.markdown(f"**8. Output Visualizations (Generated from {len(results)} Extracted Claims)**")
    st.caption("Valid output-based charts computed directly from the current query result. Does not fabricate reference-grounded accuracy metrics.")

    tab_g1, tab_g2, tab_g3, tab_g4 = st.tabs([
        "Graph 1: Claim Confidence",
        "Graph 2: Category Distribution",
        "Graph 3: Evidence Distribution",
        "Graphs 4 & 5: Model Comparison",
    ])

    with tab_g1:
        st.markdown("##### Graph 1: Claim-Wise Confidence Scores")
        fig1 = plot_claim_confidences(results)
        g1_png = figure_to_png_bytes(fig1)
        st.image(g1_png, use_container_width=True)
        col_d1, col_t1 = st.columns([1, 2])
        with col_d1:
            st.download_button(
                "Download Chart (PNG)",
                data=g1_png,
                file_name="claim_confidences.png",
                mime="image/png",
                key="dl_g1_png",
            )
        with col_t1:
            with st.expander("View Data Table for Graph 1", expanded=False):
                g1_df = pd.DataFrame([
                    {"Claim ID": r.get("claim_id"), "Claim": r.get("claim"), "Status": r.get("status"), "Confidence": r.get("confidence")}
                    for r in results
                ])
                render_safe_table(g1_df, use_container_width=True, hide_index=True)
        plt.close(fig1)

    with tab_g2:
        st.markdown("##### Graph 2: Verification Status Category Distribution")
        fig2 = plot_category_distribution(results)
        g2_png = figure_to_png_bytes(fig2)
        st.image(g2_png, use_container_width=True)
        col_d2, col_t2 = st.columns([1, 2])
        with col_d2:
            st.download_button(
                "Download Chart (PNG)",
                data=g2_png,
                file_name="category_distribution.png",
                mime="image/png",
                key="dl_g2_png",
            )
        with col_t2:
            with st.expander("View Data Table for Graph 2", expanded=False):
                g2_df = pd.DataFrame([{"Category": k.title(), "Count": v} for k, v in counts.items()])
                render_safe_table(g2_df, use_container_width=True, hide_index=True)
        plt.close(fig2)

    with tab_g3:
        st.markdown("##### Graph 3: Evidence Passage Distribution")
        fig3 = plot_evidence_distribution(results)
        g3_png = figure_to_png_bytes(fig3)
        st.image(g3_png, use_container_width=True)
        col_d3, col_t3 = st.columns([1, 2])
        with col_d3:
            st.download_button(
                "Download Chart (PNG)",
                data=g3_png,
                file_name="evidence_distribution.png",
                mime="image/png",
                key="dl_g3_png",
            )
        with col_t3:
            with st.expander("View Data Table for Graph 3", expanded=False):
                g3_df = pd.DataFrame([
                    {
                        "Claim ID": r.get("claim_id"),
                        "Supporting Passages": len(r.get("supporting_passages", [])),
                        "Contradicting Passages": len(r.get("contradicting_passages", [])),
                        "Candidate Passages": len(r.get("candidate_evidence", [])) or len(r.get("evidence", [])),
                    }
                    for r in results
                ])
                render_safe_table(g3_df, use_container_width=True, hide_index=True)
        plt.close(fig3)

    with tab_g4:
        st.markdown("##### Graphs 4 & 5: Baseline vs. Proposed Project Model Comparison")
        base_cmp = st.session_state.get("baseline_compare_output")
        prop_cmp = st.session_state.get("proposed_compare_output")
        alt_verified = st.session_state.get("alt_verified_output")
        if base_cmp and prop_cmp:
            base_results = base_cmp.get("verification_results", [])
            prop_results = prop_cmp.get("verification_results", [])
        elif alt_verified:
            base_results = alt_verified.get("verification_results", [])
            prop_results = results
        else:
            base_results = []
            prop_results = []

        if base_results and prop_results:
            st.caption("Comparing **Baseline** (`cross-encoder/nli-deberta-v3-base`, uncalibrated, no guards) vs. **Proposed Project Model** (Fine-tuned checkpoint, temperature-calibrated, with numeric & relevance guards).")
            n_cmp = min(len(base_results), len(prop_results))
            base_supp = sum(1 for r in base_results[:n_cmp] if r.get("status") == "supported")
            prop_supp = sum(1 for r in prop_results[:n_cmp] if r.get("status") == "supported")
            agree_cnt = sum(1 for b, p in zip(base_results[:n_cmp], prop_results[:n_cmp]) if b.get("status") == p.get("status"))
            mean_base_conf = sum(float(r.get("confidence", 0.0)) for r in base_results[:n_cmp]) / max(1, n_cmp)
            mean_prop_conf = sum(float(r.get("confidence", 0.0)) for r in prop_results[:n_cmp]) / max(1, n_cmp)
            kc1, kc2, kc3, kc4 = st.columns(4)
            kc1.metric("Baseline Supported", f"{base_supp}/{n_cmp}")
            kc2.metric("Project Model Supported", f"{prop_supp}/{n_cmp}", f"{prop_supp - base_supp:+d} vs baseline")
            kc3.metric("Status Agreement", f"{(agree_cnt / max(1, n_cmp)) * 100:.1f}%", f"{agree_cnt}/{n_cmp} claims")
            kc4.metric("Avg Confidence Delta", f"{mean_prop_conf:.3f}", f"{mean_prop_conf - mean_base_conf:+.3f} vs baseline")
            col_g4, col_g5 = st.columns(2)
            with col_g4:
                st.markdown("**Graph 4: Model Agreement Analysis**")
                fig4 = plot_model_agreement(base_results, prop_results)
                g4_png = figure_to_png_bytes(fig4)
                st.image(g4_png, use_container_width=True)
                st.download_button("Download Graph 4 (PNG)", g4_png, "model_agreement.png", "image/png", key="dl_g4")
                plt.close(fig4)
            with col_g5:
                st.markdown("**Graph 5: Side-by-Side Per-Claim Confidence**")
                fig5 = plot_individual_model_comparison(base_results, prop_results)
                g5_png = figure_to_png_bytes(fig5)
                st.image(g5_png, use_container_width=True)
                st.download_button("Download Graph 5 (PNG)", g5_png, "model_comparison.png", "image/png", key="dl_g5")
                plt.close(fig5)
        else:
            st.info("Check 'Compare Baseline vs. Project Model' under Verification Controls and re-verify to generate model agreement and per-claim comparison graphs.")

    # 10. Audit Trail Export
    st.markdown("---")
    st.markdown("**Export Audit Records & Results**")
    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        st.download_button(
            "Download Audit Trail CSV",
            data=generate_audit_csv(results),
            file_name="evidence_review_audit.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col2:
        excel_bytes = generate_audit_excel(results)
        if excel_bytes:
            st.download_button(
                "Download Audit Trail Excel (.xlsx)",
                data=excel_bytes,
                file_name="evidence_review_audit.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        else:
            st.caption("Excel export requires openpyxl.")
    with exp_col3:
        st.download_button(
            "Download Audit Records JSON",
            data=generate_audit_json(
                results,
                metadata={
                    "query": output.get("question", ""),
                    "verdict": safe.get("verdict", ""),
                },
            ),
            file_name="evidence_review_audit.json",
            mime="application/json",
            use_container_width=True,
        )


