"""Evaluation visualizations for research benchmarks, model comparisons, and calibration."""
from __future__ import annotations

import io
from typing import Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _empty_figure(message: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 2.5), dpi=100)
    ax.text(0.5, 0.5, message, ha="center", va="center", color="#64748b", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_model_comparison_bars(models_data: dict[str, dict]) -> plt.Figure:
    """Grouped bar chart for Accuracy, Precision, Recall, and Macro-F1 across models."""
    if not models_data:
        return _empty_figure("No model comparison data to display.")

    model_names = list(models_data.keys())
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro-F1"]
    metric_keys = ["accuracy", "macro_precision", "macro_f1"]  # map dynamically

    values = {m: [] for m in metrics}
    for name in model_names:
        d = models_data[name]
        values["Accuracy"].append(float(d.get("accuracy", 0.0)))
        values["Macro Precision"].append(float(d.get("macro_precision", 0.0)))
        values["Macro Recall"].append(float(d.get("macro_recall", 0.0)))
        values["Macro-F1"].append(float(d.get("macro_f1", 0.0)))

    x = np.arange(len(model_names))
    width = 0.18
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

    fig, ax = plt.subplots(figsize=(max(6.5, len(model_names) * 1.8), 4.2), dpi=120)

    for i, (m_name, color) in enumerate(zip(metrics, colors)):
        offset = (i - 1.5) * width
        rects = ax.bar(x + offset, values[m_name], width, label=m_name, color=color, edgecolor="#0f172a", linewidth=0.5)
        for rect in rects:
            h = rect.get_height()
            if h > 0:
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.015, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=0)

    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_title("Model Verification Performance Comparison", fontsize=11, fontweight="bold", color="#0f172a", pad=12)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: list[list[int]] | np.ndarray, labels: list[str], title: str = "Confusion Matrix") -> plt.Figure:
    """Annotated confusion matrix visualization."""
    cm = np.asarray(cm, dtype=int)
    if cm.size == 0 or len(labels) == 0:
        return _empty_figure("Empty confusion matrix.")

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=120)
    cax = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

    display_labels = [str(l).title() for l in labels]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=8.5, fontweight="bold")
    ax.set_yticklabels(display_labels, fontsize=8.5, fontweight="bold")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > thresh else "#0f172a"
            ax.text(j, i, format(val, "d"), ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    ax.set_ylabel("True Ground Truth Label", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Predicted Verification Label", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    fig.tight_layout()
    return fig


def plot_risk_coverage(coverages: Sequence[float], risks: Sequence[float], title: str = "Risk-Coverage Tradeoff") -> plt.Figure:
    """Risk-Coverage curve for selective classification and abstention."""
    if not coverages or not risks:
        return _empty_figure("No risk-coverage data points available.")

    fig, ax = plt.subplots(figsize=(5.8, 3.8), dpi=120)
    ax.plot(coverages, risks, marker="o", color="#2563eb", linewidth=2.0, markersize=5, label="System Policy Curve")

    ax.set_xlabel("Coverage (Fraction of Claims Answered / Stated)", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_ylabel("Selective Risk (Error Rate on Answered Claims)", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, max(1.0, max(risks) * 1.1 if risks else 1.0))
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_reliability_diagram(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10, title: str = "Reliability Diagram") -> plt.Figure:
    """Reliability diagram showing confidence calibration vs empirical accuracy per bin."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(probs) == 0 or len(labels) == 0:
        return _empty_figure("No calibration data points to display.")

    confidences = np.max(probs, axis=1) if probs.ndim == 2 else probs
    predictions = np.argmax(probs, axis=1) if probs.ndim == 2 else (probs >= 0.5).astype(int)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs = []
    bin_accs = []
    bin_sizes = []

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (confidences >= low) & (confidences <= high if i == n_bins - 1 else confidences < high)
        if np.sum(in_bin) > 0:
            bin_confs.append(np.mean(confidences[in_bin]))
            bin_accs.append(np.mean(accuracies[in_bin]))
            bin_sizes.append(np.sum(in_bin))

    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=120)
    # Perfect calibration diagonal
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect Calibration")

    if bin_confs:
        ax.bar(bin_confs, bin_accs, width=1.0/n_bins * 0.7, alpha=0.7, color="#3b82f6", edgecolor="#1d4ed8", label="Outputs in Bin")
        ax.plot(bin_confs, bin_accs, marker="s", color="#1d4ed8", linewidth=1.5, label="Empirical Accuracy")

    ax.set_xlabel("Confidence Bin", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_ylabel("Empirical Accuracy", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_dataset_wise_comparison(dataset_metrics: dict[str, dict[str, float]]) -> plt.Figure:
    """Grouped bar chart showing performance across different datasets (e.g. SciFact, FEVER, canonical)."""
    if not dataset_metrics:
        return _empty_figure("No dataset metrics to compare.")

    datasets = list(dataset_metrics.keys())
    metric_keys = ["accuracy", "macro_f1"]
    metric_labels = ["Accuracy", "Macro-F1"]

    x = np.arange(len(datasets))
    width = 0.35

    acc_vals = [float(dataset_metrics[d].get("accuracy", 0.0)) for d in datasets]
    f1_vals = [float(dataset_metrics[d].get("macro_f1", 0.0)) for d in datasets]

    fig, ax = plt.subplots(figsize=(max(5.5, len(datasets) * 1.5), 3.8), dpi=120)
    r1 = ax.bar(x - width/2, acc_vals, width, label="Accuracy", color="#2563eb", edgecolor="#0f172a", linewidth=0.5)
    r2 = ax.bar(x + width/2, f1_vals, width, label="Macro-F1", color="#059669", edgecolor="#0f172a", linewidth=0.5)

    for r in r1:
        h = r.get_height()
        ax.text(r.get_x() + r.get_width()/2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    for r in r2:
        h = r.get_height()
        ax.text(r.get_x() + r.get_width()/2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Metric Score", fontsize=9, fontweight="bold", color="#1e293b")
    ax.set_title("Cross-Dataset Evaluation Metrics", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig

