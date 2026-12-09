"""Visualization module for Evidence Review."""
from .claim_graphs import (
    plot_claim_confidences,
    plot_category_distribution,
    plot_evidence_distribution,
    plot_model_agreement,
    plot_individual_model_comparison,
)
from .evaluation_graphs import (
    plot_model_comparison_bars,
    plot_confusion_matrix,
    plot_risk_coverage,
    plot_reliability_diagram,
    plot_dataset_wise_comparison,
)
from .export_utils import figure_to_png_bytes, figure_to_pdf_bytes

__all__ = [
    "plot_claim_confidences",
    "plot_category_distribution",
    "plot_evidence_distribution",
    "plot_model_agreement",
    "plot_individual_model_comparison",
    "plot_model_comparison_bars",
    "plot_confusion_matrix",
    "plot_risk_coverage",
    "plot_reliability_diagram",
    "plot_dataset_wise_comparison",
    "figure_to_png_bytes",
    "figure_to_pdf_bytes",
]

