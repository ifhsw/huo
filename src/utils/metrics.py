"""Image-level binary metrics used by calibration and competition evaluation."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _binary_array(values: Iterable[int], name: str) -> np.ndarray:
    array = np.asarray(list(values))
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional binary sequence")
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.int64)


def labels_from_probabilities(probabilities: Iterable[float], threshold: float) -> list[int]:
    """Apply an inclusive threshold to finite probabilities."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    array = np.asarray(list(probabilities), dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("probabilities must be a finite one-dimensional sequence")
    if ((array < 0.0) | (array > 1.0)).any():
        raise ValueError("probabilities must be between 0 and 1")
    return (array >= threshold).astype(np.int64).tolist()


def binary_metrics(targets: Iterable[int], predictions: Iterable[int]) -> dict[str, float | int]:
    """Calculate zero-division-safe metrics and confusion counts."""
    truth = _binary_array(targets, "targets")
    predicted = _binary_array(predictions, "predictions")
    if truth.shape != predicted.shape:
        raise ValueError("targets and predictions must have the same length")
    tp = int(np.sum((truth == 1) & (predicted == 1)))
    fp = int(np.sum((truth == 0) & (predicted == 1)))
    tn = int(np.sum((truth == 0) & (predicted == 0)))
    fn = int(np.sum((truth == 1) & (predicted == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / truth.size
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def probability_metrics(
    targets: Iterable[int], probabilities: Iterable[float], threshold: float
) -> dict[str, float | int]:
    """Threshold probabilities and calculate binary metrics."""
    return binary_metrics(targets, labels_from_probabilities(probabilities, threshold))

