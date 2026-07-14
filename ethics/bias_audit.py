"""
ethics/bias_audit.py
---------------------
Fairlearn-based bias audit for RAG system outputs.

Computes retrieval/scoring fairness across document sources (or any
other sensitive grouping attribute) using MetricFrame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate


def _mean_score(y_true, y_pred) -> float:
    """Mean retrieval score (used as the primary quality metric)."""
    return float(np.mean(y_pred))


def _score_std(y_true, y_pred) -> float:
    """Standard deviation of retrieval scores within the group."""
    return float(np.std(y_pred))


def run_audit(
    df: pd.DataFrame,
    sensitive_col: str = "source",
    score_col: str = "score",
) -> dict[str, Any]:
    """Run a Fairlearn MetricFrame audit on chunk-level retrieval data.

    Args:
        df:            DataFrame with at least ``sensitive_col`` and ``score_col``.
        sensitive_col: Column name used as the sensitive / grouping feature
                       (e.g., document source filename).
        score_col:     Column name containing the retrieval score (float).

    Returns:
        Dict with keys:
        - ``overall``      : dict of overall metrics
        - ``metric_frame`` : dict of per-group metrics
        - ``disparity``    : dict of min/max ratio and absolute differences
        - ``summary``      : human-readable summary string
    """
    if df.empty:
        return {"error": "Empty DataFrame provided."}

    if sensitive_col not in df.columns or score_col not in df.columns:
        return {
            "error": (
                f"Required columns missing. Need '{sensitive_col}' and '{score_col}'. "
                f"Got: {list(df.columns)}"
            )
        }

    # Dummy y_true (all 1s — we treat all retrieved chunks as "positive")
    y_true = np.ones(len(df))
    y_pred = df[score_col].fillna(0.0).values
    sensitive = df[sensitive_col].astype(str).values

    metrics = {
        "mean_score": _mean_score,
        "score_std": _score_std,
        "selection_rate": selection_rate,
    }

    mf = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=(y_pred > 0).astype(int),  # binary for selection_rate
        sensitive_features=sensitive,
    )

    # Also compute mean score per group using raw scores
    score_frame = MetricFrame(
        metrics={"mean_score": _mean_score, "score_std": _score_std},
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )

    per_group = score_frame.by_group.to_dict()
    overall = score_frame.overall.to_dict()

    # Disparity metrics
    group_means = score_frame.by_group["mean_score"]
    disparity = {
        "max_mean_score": float(group_means.max()),
        "min_mean_score": float(group_means.min()),
        "ratio": float(group_means.min() / group_means.max())
        if group_means.max() > 0
        else 0.0,
        "absolute_difference": float(group_means.max() - group_means.min()),
    }

    fair = disparity["ratio"] >= 0.8
    summary = (
        f"Audit result: {'✅ FAIR' if fair else '⚠️ POTENTIALLY BIASED'}. "
        f"Mean score ratio across sources: {disparity['ratio']:.2f} "
        f"(threshold: 0.80). "
        f"Highest-scoring source: {group_means.idxmax()!r} ({disparity['max_mean_score']:.3f}), "
        f"lowest: {group_means.idxmin()!r} ({disparity['min_mean_score']:.3f})."
    )

    return {
        "overall": overall,
        "metric_frame": per_group,
        "disparity": disparity,
        "summary": summary,
        "is_fair": fair,
    }
