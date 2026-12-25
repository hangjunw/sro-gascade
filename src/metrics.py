"""Curve-level metrics for count estimation and ordered grading."""

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def level_of(counts: Iterable[float], boundaries: Iterable[float]) -> np.ndarray:
    counts = np.asarray(list(counts), dtype=float)
    levels = np.zeros(len(counts), dtype=int)
    for boundary in boundaries:
        levels += (counts > float(boundary)).astype(int)
    return levels


def regression_metrics(true_count: np.ndarray, pred_count: np.ndarray) -> Dict[str, float]:
    true_count = np.asarray(true_count, dtype=float)
    pred_count = np.asarray(pred_count, dtype=float)
    true_log = np.log1p(true_count)
    pred_log = np.log1p(np.clip(pred_count, 0.0, None))
    return {
        "mae_log1p": float(np.mean(np.abs(true_log - pred_log))),
        "mae_count": float(np.mean(np.abs(true_count - pred_count))),
        "rmse_count": float(np.sqrt(np.mean((true_count - pred_count) ** 2))),
    }


def grading_metrics(true_level: np.ndarray, pred_level: np.ndarray) -> Dict[str, float]:
    true_level = np.asarray(true_level, dtype=int)
    pred_level = np.asarray(pred_level, dtype=int)
    labels = [0, 1, 2]
    return {
        "qwk": float(cohen_kappa_score(
            true_level, pred_level, labels=labels, weights="quadratic"
        )),
        "within_one_grade_rate": float(np.mean(np.abs(true_level - pred_level) <= 1)),
        "severe_grade_underestimation_rate": float(
            np.mean(pred_level[true_level == 2] < 2)
        ) if np.any(true_level == 2) else float("nan"),
        "three_class_accuracy": float(accuracy_score(true_level, pred_level)),
        "macro_f1": float(f1_score(
            true_level, pred_level, labels=labels, average="macro", zero_division=0
        )),
    }


def pool_subsequence_values(
    index: pd.DataFrame,
    values: np.ndarray,
    curve_ids: Iterable[str],
) -> pd.DataFrame:
    """Mean-pool subsequence values to one row per requested curve."""
    curve_ids = list(curve_ids)
    temp = pd.DataFrame({
        "curve_id": index["curve_id"].astype(str).to_numpy(),
        "value": np.asarray(values, dtype=float),
    })
    pooled = temp.groupby("curve_id", sort=False)["value"].mean()
    return pd.DataFrame({"curve_id": curve_ids, "value": pooled.reindex(curve_ids).to_numpy()})


def boundary_predictions(
    true_count: np.ndarray,
    pred_count: np.ndarray,
    boundaries: Tuple[float, float],
) -> Dict[str, float]:
    true_level = level_of(true_count, boundaries)
    pred_level = level_of(pred_count, boundaries)
    return grading_metrics(true_level, pred_level)
