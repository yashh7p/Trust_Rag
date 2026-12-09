"""End-to-end document-to-claim pipeline (Member A replacement implementation)."""
from __future__ import annotations

import logging
from typing import Any

from .cache import MemoryCache, stable_hash
from .chunking import chunk_document
from .claim_extraction import extract_claims
from .config import SETTINGS
from .ingestion import DocumentIngestionError, load_document, load_documents
from .retrieval import retrieve_with_meta
from .answer_generation import generate_answer, generate_answer_with_meta

logger = logging.getLogger(__name__)
_PIPELINE_CACHE = MemoryCache(max_items=SETTINGS.cache_max_items, ttl_seconds=SETTINGS.cache_ttl_seconds)


def _document_info(doc: Any) -> dict:
    if isinstance(doc, (list, tuple)):
        # Multi-document processing (ingest raw docs concurrently; skip individual corrupt/empty files if others succeed)
        raw_indices = [i for i, d in enumerate(doc) if not (isinstance(d, dict) and isinstance(d.get("sections"), list))]
        allow_skip = len(doc) > 1
        loaded_raw = load_documents([doc[i] for i in raw_indices], skip_errors=allow_skip) if raw_indices else []
        loaded_map = dict(zip(raw_indices, loaded_raw))

        all_sections = []
        all_warnings = []
        sources = []
        file_types = set()
        skipped_errors = []
        for i, d in enumerate(doc):
            sub_info = loaded_map[i] if i in loaded_map else _document_info(d)
            if sub_info.get("_skipped"):
                msg = f"Skipped '{sub_info.get('source', 'document')}': {sub_info.get('error', 'unreadable')}"
                all_warnings.append(msg)
                skipped_errors.append(msg)
                continue
            all_sections.extend(sub_info.get("sections") or [])
            all_warnings.extend(sub_info.get("warnings") or [])
            src = sub_info.get("source", "document")
            if src not in sources:
                sources.append(src)
            ft = sub_info.get("file_type")
            if ft:
                file_types.add(ft)
        if not all_sections and skipped_errors:
            raise DocumentIngestionError("; ".join(skipped_errors))
        return {
            "source": ", ".join(sources) if sources else "multi_document",
            "file_type": "/".join(sorted(file_types)) if file_types else "multi",
            "sections": all_sections,
            "warnings": all_warnings,
            "text": "\n\n".join(s.get("text", "") for s in all_sections),
        }
    if isinstance(doc, dict) and isinstance(doc.get("sections"), list):
        return doc
    return load_document(doc)


def _passage_ref(passage: dict) -> dict:
    return {
        "source": passage.get("source"),
        "page": passage.get("page"),
        "paragraph": passage.get("paragraph"),
        "chunk_id": passage.get("chunk_id"),
        "score": float(passage.get("score", 0.0)),
    }


def run(
    question: str,
    doc: Any,
    answer: str | None = None,
    mode: str = "generate",
    top_k: int = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    retrieval_method: str | None = None,
    retrieval_min_threshold: float = 0.0,
) -> dict:
    """Run ingestion → chunking → retrieval → answer → claim extraction.

    `doc` may be a filesystem path, uploaded file-like object, bytes,
    already-ingested document dictionary, or a list/tuple of these.
    The result is deliberately verification-engine agnostic and includes a normalized per-claim contract.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    doc_info = _document_info(doc)
    sections = doc_info.get("sections") or []
    if not sections:
        raise ValueError("The supplied document contains no usable text sections")

    actual_chunk_size = int(chunk_size or SETTINGS.chunk_size_words)
    actual_overlap = int(chunk_overlap if chunk_overlap is not None else SETTINGS.chunk_overlap_words)
    if actual_overlap >= actual_chunk_size:
        raise ValueError(f"chunk_overlap ({actual_overlap}) must be strictly smaller than chunk_size ({actual_chunk_size})")

    cache_key = stable_hash(
        "chunks-v2", actual_chunk_size, actual_overlap,
        doc_info.get("source", "unknown"),
        *(section.get("text", "") for section in sections),
    )
    chunks = _PIPELINE_CACHE.get_or_compute(
        cache_key,
        lambda: chunk_document(
            sections,
            chunk_size=actual_chunk_size,
            overlap=actual_overlap,
        ),
    )
    if not chunks:
        raise ValueError("Document text could not be divided into retrieval chunks")

    question_passages = retrieve_with_meta(
        question,
        chunks,
        top_k=top_k,
        method=retrieval_method,
        min_threshold=retrieval_min_threshold,
    )
    answer_meta = generate_answer_with_meta(
        question=question,
        passages=question_passages,
        answer=answer,
        mode=mode,
    )
    raw_answer = answer_meta["answer"]
    has_evidence = answer_meta.get("has_evidence", True)
    answer_status = answer_meta.get("status", "ok")

    if not has_evidence or answer_status == "no_evidence":
        claim_texts = []
    else:
        claim_texts = extract_claims(
            raw_answer,
            question=question,
            passages=question_passages,
        )

    claims = []
    verification_inputs = []
    for index, claim_text in enumerate(claim_texts, start=1):
        claim_id = f"C{index}"
        claim_passages = retrieve_with_meta(
            claim_text,
            chunks,
            top_k=top_k,
            method=retrieval_method,
            min_threshold=retrieval_min_threshold,
        )
        # If the claim itself is too short or retrieval has no lexical signal,
        # preserve the question-level evidence as a conservative fallback.
        if not claim_passages or max((p.get("score", 0.0) for p in claim_passages), default=0.0) <= 0:
            claim_passages = question_passages
        evidence = [
            {
                "chunk_id": passage.get("chunk_id"),
                "text": passage.get("text", ""),
                "page": passage.get("page"),
                "source": passage.get("source", doc_info.get("source")),
                "score": float(passage.get("score", 0.0)),
                "paragraph": passage.get("paragraph"),
            }
            for passage in claim_passages
        ]
        claim_object = {"claim_id": claim_id, "claim": claim_text, "text": claim_text}
        claims.append(claim_object)
        verification_inputs.append({
            "claim_id": claim_id,
            "claim": claim_text,
            "text": claim_text,
            "evidence": evidence,
            "passages": [item["text"] for item in evidence],
            "passage_refs": [_passage_ref(item) for item in claim_passages],
        })

    warnings = list(doc_info.get("warnings") or [])
    if not has_evidence or answer_status == "no_evidence":
        warnings.append("Document evidence did not contain information addressing this question. Offline generation produced an explanatory abstention message; no verification claims were submitted.")
    if mode in {"demo_bad", "demo-bad-answer", "demo_bad_answer"}:
        warnings.append("Known-bad answer mode was selected. The supplied answer is deliberately untrusted demo input.")
    if (retrieval_method == "tfidf" or not SETTINGS.enable_embeddings) and retrieval_method not in ("dense", "hybrid"):
        warnings.append("Retrieval is using lexical/TF-IDF scoring.")

    return {
        "question": question.strip(),
        "source": doc_info.get("source", "unknown"),
        "file_type": doc_info.get("file_type"),
        "mode": mode,
        "answer": raw_answer,
        "raw_answer": raw_answer,
        "answer_status": answer_status,
        "has_evidence": has_evidence,
        "claims": claims,
        "chunks": chunks,
        "retrieved_passages": question_passages,
        "verification_inputs": verification_inputs,
        "verification_results": [],
        "warnings": warnings,
        "metadata": {
            "chunk_count": len(chunks),
            "chunk_size_words": actual_chunk_size,
            "chunk_overlap_words": actual_overlap,
            "claim_count": len(claims),
            "top_k": int(top_k or SETTINGS.retrieval_default_k),
            "retrieval_method": retrieval_method or ("hybrid" if SETTINGS.enable_embeddings else "tfidf"),
            "retrieval_methods": sorted({p.get("retrieval_method", "tfidf") for p in question_passages}),
            "external_llm_enabled": SETTINGS.enable_external_llm,
            "embeddings_enabled": SETTINGS.enable_embeddings,
        },
    }



def clear_pipeline_cache() -> None:
    _PIPELINE_CACHE.clear()
