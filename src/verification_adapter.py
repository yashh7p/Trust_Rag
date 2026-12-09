"""Adapter between Member A's pipeline contract and Member B's verifier."""
from __future__ import annotations

from functools import lru_cache
from typing import Any
from .config import SETTINGS


def create_verification_engine(**kwargs):
    """Import Member B lazily so ingestion/UI work without model dependencies."""
    try:
        from member_b.verifier import VerificationEngine
    except ImportError as exc:
        raise RuntimeError(
            "Member B's verifier package or its dependencies are unavailable. "
            "Install the full requirements and ensure member_b/ is on the project path."
        ) from exc
    return VerificationEngine(**kwargs)


def create_relevance_checker(**kwargs):
    """Import Member B relevance checker lazily."""
    try:
        from member_b.relevance import RelevanceChecker
    except ImportError as exc:
        raise RuntimeError(
            "Member B's relevance checker is unavailable. "
            "Ensure sentence-transformers is installed."
        ) from exc
    return RelevanceChecker(**kwargs)


@lru_cache(maxsize=4)
def _cached_relevance_checker(model_name: str, threshold: float):
    return create_relevance_checker(model_name=model_name, threshold=threshold)


def _normalize_evidence_item(item: dict) -> list[dict]:
    evidence = item.get("evidence")
    if evidence is None:
        refs = item.get("passage_refs", [])
        passages = item.get("passages", [])
        evidence = []
        for index, passage in enumerate(passages):
            ref = refs[index] if index < len(refs) else {}
            evidence.append({
                "chunk_id": ref.get("chunk_id", f"chunk_{index+1}"),
                "text": passage,
                "page": ref.get("page"),
                "source": ref.get("source"),
                "paragraph": ref.get("paragraph"),
            })
    return evidence or []


def verify_pipeline_output(pipeline_output: dict, engine=None,
                           enable_relevance_gate: bool | None = None,
                           relevance_checker=None) -> dict:
    """Verify each claim against its own retrieved evidence, with optional relevance gating."""
    if not isinstance(pipeline_output, dict):
        raise TypeError("pipeline_output must be a dictionary returned by src.pipeline.run")
    verifier = engine or create_verification_engine()

    gate_enabled = SETTINGS.enable_relevance_gate if enable_relevance_gate is None else bool(enable_relevance_gate)
    checker = None
    if gate_enabled:
        checker = relevance_checker or _cached_relevance_checker(
            SETTINGS.relevance_model,
            float(SETTINGS.relevance_threshold),
        )

    raw_items = list(pipeline_output.get("verification_inputs", []))
    prepared_items = []
    for idx, item in enumerate(raw_items):
        claim = item.get("claim") or item.get("text") or ""
        evidence = _normalize_evidence_item(item)
        prepared_items.append((item.get("claim_id", f"C{idx+1}"), claim, evidence))

    # Batch relevance gating across all claims if checker supports check_batch
    filtered_evidence_list = []
    filtered_out_list = []
    scores_list = []
    if gate_enabled and checker is not None:
        if callable(getattr(type(checker), "check_batch", None)):
            all_rel_pairs = []
            pair_slices = []
            for _, claim, evidence in prepared_items:
                start = len(all_rel_pairs)
                for p in evidence:
                    p_text = p.get("text", "") if isinstance(p, dict) else str(p)
                    all_rel_pairs.append((claim, p_text))
                pair_slices.append((start, len(all_rel_pairs)))
            all_rel_checks = checker.check_batch(all_rel_pairs) if all_rel_pairs else []
            for (_, _, evidence), (start, end) in zip(prepared_items, pair_slices):
                filtered_to_use, filtered_out, scores = [], [], []
                for p, chk in zip(evidence, all_rel_checks[start:end]):
                    sim = float(chk.get("similarity", 0.0))
                    is_rel = bool(chk.get("is_relevant", False))
                    chunk_id = p.get("chunk_id") if isinstance(p, dict) else "unknown_chunk"
                    scores.append({"chunk_id": chunk_id, "similarity": sim, "is_relevant": is_rel})
                    if is_rel:
                        filtered_to_use.append(p)
                    else:
                        filtered_out.append(p)
                filtered_evidence_list.append(filtered_to_use)
                filtered_out_list.append(filtered_out)
                scores_list.append(scores)
        else:
            for _, claim, evidence in prepared_items:
                filtered_to_use, filtered_out, scores = [], [], []
                for p in evidence:
                    p_text = p.get("text", "") if isinstance(p, dict) else str(p)
                    chk = checker.check(claim, p_text)
                    sim = float(chk.get("similarity", 0.0))
                    is_rel = bool(chk.get("is_relevant", False))
                    chunk_id = p.get("chunk_id") if isinstance(p, dict) else "unknown_chunk"
                    scores.append({"chunk_id": chunk_id, "similarity": sim, "is_relevant": is_rel})
                    if is_rel:
                        filtered_to_use.append(p)
                    else:
                        filtered_out.append(p)
                filtered_evidence_list.append(filtered_to_use)
                filtered_out_list.append(filtered_out)
                scores_list.append(scores)
    else:
        for _, _, evidence in prepared_items:
            filtered_evidence_list.append(evidence)
            filtered_out_list.append([])
            scores_list.append([])

    # Batch NLI verification across all claims when supported
    if prepared_items and callable(getattr(type(verifier), "verify_claims_batch", None)):
        batch_results = verifier.verify_claims_batch([
            (claim, ev) for (_, claim, _), ev in zip(prepared_items, filtered_evidence_list)
        ])
    else:
        batch_results = [
            verifier.verify_claim(claim, ev)
            for (_, claim, _), ev in zip(prepared_items, filtered_evidence_list)
        ]

    verified = []
    for (claim_id, claim, evidence), evidence_for_verifier, filtered_out, scores, result in zip(
        prepared_items, filtered_evidence_list, filtered_out_list, scores_list, batch_results
    ):
        result["claim_id"] = claim_id
        result["claim"] = claim
        result["candidate_evidence"] = evidence
        result["filtered_evidence"] = filtered_out
        result["relevance_filter_applied"] = gate_enabled
        result["relevance_scores"] = scores
        verified.append(result)

    output = dict(pipeline_output)
    output["verification_results"] = verified
    output["overall_verdict"] = summarize_verdict(verified)
    return output


def summarize_verdict(results: list[dict]) -> str:
    actions = [item.get("action") for item in results]
    if not actions or all(action == "withhold" for action in actions):
        return "abstain"
    has_caveat = any(a == "caveat" for a in actions)
    has_withhold = any(a == "withhold" for a in actions)
    has_state = any(a == "state" for a in actions)
    if has_state and not has_caveat and not has_withhold:
        return "answer"
    if has_state and has_caveat and not has_withhold:
        return "answer_with_caveats"
    if has_state and has_withhold and not has_caveat:
        return "partial_answer"
    if has_caveat and has_withhold:
        return "partial_answer_with_caveats"
    if has_caveat:
        return "answer_with_caveats"
    return "answer"
