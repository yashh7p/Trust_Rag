"""Cross-dataset evaluation, uncertainty detection, selective classification, calibration, and error analysis."""
from .cross_dataset import evaluate_cross_dataset
from .ood_detection import compute_prediction_entropy, estimate_ood_signal
from .selective_abstention import compute_risk_coverage_curve, sweep_threshold_sensitivity
from .error_analysis import extract_error_cases
from .calibration_eval import evaluate_calibration_metrics, compute_reliability_bins

__all__ = [
    "evaluate_cross_dataset",
    "compute_prediction_entropy",
    "estimate_ood_signal",
    "compute_risk_coverage_curve",
    "sweep_threshold_sensitivity",
    "extract_error_cases",
    "evaluate_calibration_metrics",
    "compute_reliability_bins",
]


