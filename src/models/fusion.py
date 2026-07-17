"""Numerically stable detector-classifier probability fusion and calibration."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from src.utils.metrics import probability_metrics


def fuse_probabilities(
    detector_probabilities: Iterable[float],
    classifier_probabilities: Iterable[float],
    alpha: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Fuse two probability arrays by a weighted average in logit space."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must be between 0 and 0.5")
    detector = np.asarray(list(detector_probabilities), dtype=float)
    classifier = np.asarray(list(classifier_probabilities), dtype=float)
    if detector.shape != classifier.shape:
        raise ValueError("detector and classifier probabilities must have the same shape")
    if detector.ndim != 1 or detector.size == 0:
        raise ValueError("probability arrays must be non-empty and one-dimensional")
    if not np.isfinite(detector).all() or not np.isfinite(classifier).all():
        raise ValueError("probabilities must be finite")
    if ((detector < 0) | (detector > 1)).any() or ((classifier < 0) | (classifier > 1)).any():
        raise ValueError("probabilities must be between 0 and 1")
    detector = np.clip(detector, eps, 1.0 - eps)
    classifier = np.clip(classifier, eps, 1.0 - eps)
    logits = alpha * np.log(detector / (1.0 - detector)) + (1.0 - alpha) * np.log(
        classifier / (1.0 - classifier)
    )
    return 1.0 / (1.0 + np.exp(-logits))


def _candidate_rank(
    metrics: dict[str, float | int],
    threshold: float,
    alpha: float,
    objective: str,
    minimum_recall: float,
) -> tuple[float, float, float, float, float]:
    precision = float(metrics["precision"])
    recall = float(metrics["recall"])
    f1 = float(metrics["f1"])
    if objective == "f1":
        primary = f1
    elif objective == "precision_at_recall":
        primary = precision if recall >= minimum_recall else -1.0
    else:
        raise ValueError("objective must be 'f1' or 'precision_at_recall'")
    return primary, recall, precision, -abs(threshold - 0.5), -abs(alpha - 0.5)


def calibrate_fusion(
    detector_probabilities: Iterable[float],
    classifier_probabilities: Iterable[float],
    targets: Iterable[int],
    alphas: Sequence[float],
    thresholds: Sequence[float],
    objective: str = "f1",
    minimum_recall: float = 0.0,
) -> dict[str, object]:
    """Grid-search fusion alpha and classification threshold with stable tie-breaking."""
    detector = list(detector_probabilities)
    classifier = list(classifier_probabilities)
    truth = list(targets)
    if len(detector) != len(classifier) or len(detector) != len(truth) or not truth:
        raise ValueError("detector probabilities, classifier probabilities, and targets must align")
    if not alphas or not thresholds:
        raise ValueError("calibration grids cannot be empty")
    if not 0.0 <= minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be between 0 and 1")

    best_rank: tuple[float, float, float, float, float] | None = None
    best: dict[str, object] | None = None
    evaluated = 0
    for alpha_value in alphas:
        alpha = float(alpha_value)
        fused = fuse_probabilities(detector, classifier, alpha)
        for threshold_value in thresholds:
            threshold = float(threshold_value)
            metrics = probability_metrics(truth, fused, threshold)
            rank = _candidate_rank(metrics, threshold, alpha, objective, minimum_recall)
            evaluated += 1
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = {
                    "alpha": alpha,
                    "threshold": threshold,
                    "metrics": metrics,
                }
    if best is None or best_rank is None or best_rank[0] < 0:
        raise ValueError(
            f"no calibration candidate satisfies minimum recall {minimum_recall:.3f}"
        )
    best.update(
        {
            "objective": objective,
            "minimum_recall": float(minimum_recall),
            "evaluated_candidates": evaluated,
        }
    )
    return best


def numeric_grid(start: float, stop: float, step: float) -> list[float]:
    """Create an inclusive rounded floating-point grid."""
    if step <= 0 or stop < start:
        raise ValueError("grid requires stop >= start and a positive step")
    count = int(round((stop - start) / step))
    values = [round(start + index * step, 10) for index in range(count + 1)]
    if values[-1] < stop - 1e-9:
        values.append(float(stop))
    return values
