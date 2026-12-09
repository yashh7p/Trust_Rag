"""Error analysis utilities for identifying false acceptances, false rejections, and misclassifications."""
from __future__ import annotations

import pandas as pd


def extract_error_cases(
    predictions_df: pd.DataFrame,
    max_cases: int = 50,
) -> dict[str, pd.DataFrame]:
    """Breakdown evaluation errors into categorized subsets for diagnostic review.

    Categories:
    - False Acceptances: Ground truth is not supported, but predicted status is supported or action is state.
    - False Rejections: Ground truth is supported, but predicted as contradicted or insufficient.
    - Category Mismatches: Conflicting misidentified as supported/contradicted or vice-versa.
    """
    df = predictions_df.copy()
    true_col = "true_label" if "true_label" in df.columns else "true_status"
    pred_col = "predicted_label" if "predicted_label" in df.columns else "status"

    if true_col not in df.columns or pred_col not in df.columns:
        return {"all_errors": pd.DataFrame()}

    df["is_error"] = df[true_col].str.lower() != df[pred_col].str.lower()
    errors_df = df[df["is_error"]].copy()

    # False acceptances
    false_accepts = errors_df[
        (errors_df[true_col].str.lower() != "supported")
        & (errors_df[pred_col].str.lower() == "supported")
    ]

    # False rejections (abstentions)
    false_rejects = errors_df[
        (errors_df[true_col].str.lower() == "supported")
        & (errors_df[pred_col].str.lower().isin(["contradicted", "insufficient"]))
    ]

    return {
        "all_errors": errors_df.head(max_cases),
        "false_acceptances": false_accepts.head(max_cases),
        "false_rejections": false_rejects.head(max_cases),
    }

