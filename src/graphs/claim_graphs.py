"""Output-based visualizations generated automatically after answer verification.

Strictly visualizes real result records from user queries:
- Claim-wise confidence
- Verification category distribution
- Evidence passage distribution
- Baseline vs. Project model agreement
- Individual per-claim model comparison

Never fabricates reference-label metrics (accuracy, precision, recall, F1) for single queries.
"""
from __future__ import annotations

import io
from typing import Sequence
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

# Standard palette matching UI design tokens
STATUS_COLORS = {
    "supported": "#16a34a",     # green
    "contradicted": "#dc2626",  # red
    "conflicting": "#d97706",   # amber
    "insufficient": "#64748b",  # slate
}
DEFAULT_COLOR = "#3b82f6"      # blue


def _empty_figure(message: str) -> plt.Figure:
    """Return a clean fallback figure when no data is available."""
    fig, ax = plt.subplots(figsize=(6, 2.5), dpi=100)
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#64748b", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_claim_confidences(verification_results: Sequence[dict]) -> plt.Figure:
    """Graph 1: Bar chart displaying confidence scores for individual extracted claims."""
    if not verification_results:
        return _empty_figure("No claim verification records to display.")

    claim_ids = []
    confidences = []
    colors = []
    labels = []

    for idx, r in enumerate(verification_results):
        cid = r.get("claim_id") or f"C{idx+1}"
        conf = float(r.get("confidence", 0.0))
        status = str(r.get("status", "insufficient")).lower()
        color = STATUS_COLORS.get(status, DEFAULT_COLOR)

        claim_ids.append(cid)
        confidences.append(conf)
        colors.append(color)
        labels.append(status.title())

    fig, ax = plt.subplots(figsize=(max(6.5, len(claim_ids) * 1.1), 4.2), dpi=120, layout="constrained")
    bars = ax.bar(claim_ids, confidences, color=colors, width=0.52, edgecolor="#0f172a", linewidth=0.5)

    # Threshold guidelines
    ax.axhline(0.80, color="#16a34a", linestyle="--", linewidth=1.0, alpha=0.7, label="High Confidence (0.80)")
    ax.axhline(0.60, color="#d97706", linestyle=":", linewidth=1.0, alpha=0.7, label="Decision Threshold (0.60)")

    for bar, conf, lbl in zip(bars, confidences, labels):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.02, f"{conf:.2f}\n({lbl})",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0f172a")

    ax.set_ylim(0, 1.28)
    ax.set_ylabel("Confidence Score", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Extracted Claims", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_title(f"Claim-Wise Verification Confidence (N = {len(claim_ids)} claims)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    return fig


def plot_category_distribution(verification_results: Sequence[dict]) -> plt.Figure:
    """Graph 2: Distribution of verification statuses (Supported, Contradicted, Insufficient, Conflicting)."""
    if not verification_results:
        return _empty_figure("No verification categories to display.")

    categories = ["supported", "contradicted", "conflicting", "insufficient"]
    counts = {cat: 0 for cat in categories}
    for r in verification_results:
        s = str(r.get("status", "insufficient")).lower()
        if s in counts:
            counts[s] += 1
        else:
            counts["insufficient"] += 1

    active_cats = [c for c in categories]
    active_counts = [counts[c] for c in active_cats]
    colors = [STATUS_COLORS[c] for c in active_cats]
    display_names = [c.title() for c in active_cats]

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=120, layout="constrained")
    bars = ax.bar(display_names, active_counts, color=colors, width=0.5, edgecolor="#0f172a", linewidth=0.5)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height + 0.05, f"{int(height)}",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0f172a")

    max_count = max(active_counts) if active_counts else 1
    ax.set_ylim(0, max_count + 1.5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Count of Claims", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_title(f"Verification Category Distribution (Total = {len(verification_results)} claims)",
                 fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return fig


def plot_evidence_distribution(verification_results: Sequence[dict]) -> plt.Figure:
    """Graph 3: Evidence passages distribution per claim (supporting, contradicting, candidate)."""
    if not verification_results:
        return _empty_figure("No evidence records to display.")

    claim_ids = []
    n_supporting = []
    n_contradicting = []
    n_other = []

    for idx, r in enumerate(verification_results):
        cid = r.get("claim_id") or f"C{idx+1}"
        claim_ids.append(cid)

        supp = len(r.get("supporting_passages", []))
        contra = len(r.get("contradicting_passages", []))
        total_ev = len(r.get("candidate_evidence", [])) or len(r.get("evidence", []))
        other = max(0, total_ev - supp - contra)

        n_supporting.append(supp)
        n_contradicting.append(contra)
        n_other.append(other)

    x = np.arange(len(claim_ids))
    width = 0.55

    fig, ax = plt.subplots(figsize=(max(6.5, len(claim_ids) * 1.1), 4.2), dpi=120, layout="constrained")

    p1 = ax.bar(x, n_supporting, width, label="Supporting Evidence", color="#16a34a", edgecolor="#0f172a", linewidth=0.5)
    p2 = ax.bar(x, n_contradicting, width, bottom=n_supporting, label="Contradicting Evidence", color="#dc2626", edgecolor="#0f172a", linewidth=0.5)
    bottom_3 = np.array(n_supporting) + np.array(n_contradicting)
    p3 = ax.bar(x, n_other, width, bottom=bottom_3, label="Uncertain / Candidate", color="#94a3b8", edgecolor="#0f172a", linewidth=0.5)

    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Passage Count", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Claims", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(claim_ids)
    ax.set_title(f"Evidence Passage Distribution by Claim (N = {len(claim_ids)} claims)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return fig


def plot_model_agreement(baseline_results: Sequence[dict], proposed_results: Sequence[dict]) -> plt.Figure:
    """Graph 4: Visualizes agreement/disagreement between Baseline and Proposed models on identical claims."""
    if not baseline_results or not proposed_results:
        return _empty_figure("Requires both Baseline and Proposed model outputs to compute agreement.")

    n_claims = min(len(baseline_results), len(proposed_results))
    if n_claims == 0:
        return _empty_figure("No claims available for comparison.")

    agree_status = 0
    disagree_status = 0
    agree_action = 0
    disagree_action = 0

    for i in range(n_claims):
        b = baseline_results[i]
        p = proposed_results[i]
        if b.get("status") == p.get("status"):
            agree_status += 1
        else:
            disagree_status += 1

        if b.get("action") == p.get("action"):
            agree_action += 1
        else:
            disagree_action += 1

    labels = ["Status Agreement", "Policy Action Agreement"]
    agreed = [agree_status, agree_action]
    disagreed = [disagree_status, disagree_action]

    x = np.arange(len(labels))
    width = 0.45

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=120, layout="constrained")
    ax.bar(x - width/2, agreed, width, label="Agree", color="#2563eb", edgecolor="#0f172a", linewidth=0.5)
    ax.bar(x + width/2, disagreed, width, label="Disagree", color="#f97316", edgecolor="#0f172a", linewidth=0.5)

    for i in range(len(labels)):
        ax.text(x[i] - width/2, agreed[i] + 0.1, str(agreed[i]), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(x[i] + width/2, disagreed[i] + 0.1, str(disagreed[i]), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Claim Count", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, n_claims + 1.5)
    pct_status = (agree_status / n_claims * 100) if n_claims > 0 else 0
    ax.set_title(f"Model Agreement Analysis ({pct_status:.1f}% Status Agreement over {n_claims} claims)",
                 fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return fig


def plot_individual_model_comparison(baseline_results: Sequence[dict], proposed_results: Sequence[dict]) -> plt.Figure:
    """Graph 5: Side-by-side per-claim model predictions and confidence comparison."""
    if not baseline_results or not proposed_results:
        return _empty_figure("Requires both Baseline and Proposed model outputs.")

    n_claims = min(len(baseline_results), len(proposed_results))
    if n_claims == 0:
        return _empty_figure("No claims available for side-by-side comparison.")

    claim_ids = [baseline_results[i].get("claim_id", f"C{i+1}") for i in range(n_claims)]
    b_confs = [float(baseline_results[i].get("confidence", 0.0)) for i in range(n_claims)]
    p_confs = [float(proposed_results[i].get("confidence", 0.0)) for i in range(n_claims)]

    x = np.arange(len(claim_ids))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6.5, len(claim_ids) * 1.1), 4.2), dpi=120, layout="constrained")
    b_bars = ax.bar(x - width/2, b_confs, width, label="Baseline (DeBERTa)", color="#3b82f6", edgecolor="#0f172a", linewidth=0.5)
    p_bars = ax.bar(x + width/2, p_confs, width, label="Project Model", color="#8b5cf6", edgecolor="#0f172a", linewidth=0.5)

    for bar, conf in zip(b_bars, b_confs):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.02, f"{conf:.2f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e3a8a")
    for bar, conf in zip(p_bars, p_confs):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.02, f"{conf:.2f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold", color="#4c1d95")

    ax.set_ylabel("Confidence Score", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Claim", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(claim_ids)
    ax.set_ylim(0, 1.24)
    ax.set_title(f"Per-Claim Confidence Comparison: Baseline vs. Project Model (N = {n_claims})",
                 fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    return fig

