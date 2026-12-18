"""Classification and ranking metrics used by all experiment modes."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


METRIC_NAMES = ["AUC", "AUPR", "F1", "Accuracy", "Recall", "Specificity", "Precision"]


def get_metrics(
    real_score: np.ndarray, predict_score: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """Return seven metrics using a threshold fixed before test evaluation."""
    labels = np.asarray(real_score).reshape(-1).astype(np.int64)
    scores = np.asarray(predict_score).reshape(-1).astype(np.float64)
    if labels.size == 0:
        return np.full(7, np.nan, dtype=np.float64)
    auc = roc_auc_score(labels, scores) if np.unique(labels).size == 2 else np.nan
    aupr = average_precision_score(labels, scores) if np.any(labels == 1) else np.nan
    predictions = (scores >= threshold).astype(np.int64)
    true_positive = np.sum((predictions == 1) & (labels == 1))
    true_negative = np.sum((predictions == 0) & (labels == 0))
    false_positive = np.sum((predictions == 1) & (labels == 0))
    specificity = true_negative / max(true_negative + false_positive, 1)
    return np.asarray(
        [
            auc,
            aupr,
            f1_score(labels, predictions, zero_division=0),
            accuracy_score(labels, predictions),
            recall_score(labels, predictions, zero_division=0),
            specificity,
            precision_score(labels, predictions, zero_division=0),
        ],
        dtype=np.float64,
    )


def curve_data(labels: np.ndarray, scores: np.ndarray) -> Dict[str, np.ndarray | float]:
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    if np.unique(labels).size == 2:
        fpr, tpr, _ = roc_curve(labels, scores)
        auc = roc_auc_score(labels, scores)
    else:
        fpr, tpr, auc = np.asarray([]), np.asarray([]), np.nan
    precision, recall, _ = precision_recall_curve(labels, scores)
    aupr = average_precision_score(labels, scores) if np.any(labels == 1) else np.nan
    return {"fpr": fpr, "tpr": tpr, "auc": auc, "precision": precision, "recall": recall, "aupr": aupr}


def ranking_metrics(
    association: np.ndarray,
    score_matrix: np.ndarray,
    evaluation_mask: np.ndarray,
    k_values: Iterable[int] = (10, 20),
    query_axis: str = "disease",
) -> Dict[str, float]:
    """Recall@K and MRR over candidates for each disease or microbe query."""
    association = np.asarray(association)
    score_matrix = np.asarray(score_matrix)
    evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
    if query_axis == "microbe":
        association = association.T
        score_matrix = score_matrix.T
        evaluation_mask = evaluation_mask.T
    elif query_axis != "disease":
        raise ValueError(f"query_axis must be 'disease' or 'microbe', got {query_axis}")
    k_values = tuple(sorted({int(k) for k in k_values if int(k) > 0}))
    recalls = {k: [] for k in k_values}
    reciprocal_ranks = []
    for disease in range(association.shape[1]):
        candidates = np.flatnonzero(evaluation_mask[:, disease])
        if candidates.size == 0:
            continue
        positives = association[candidates, disease] > 0
        positive_count = int(positives.sum())
        if positive_count == 0:
            continue
        order = np.argsort(-score_matrix[candidates, disease])
        ranked_positive = positives[order]
        positive_ranks = np.flatnonzero(ranked_positive) + 1
        reciprocal_ranks.append(1.0 / float(positive_ranks[0]))
        for k in k_values:
            recalls[k].append(float(ranked_positive[:k].sum()) / positive_count)
    result = {f"Recall@{k}": float(np.mean(values)) if values else np.nan for k, values in recalls.items()}
    result["MRR"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else np.nan
    return result
