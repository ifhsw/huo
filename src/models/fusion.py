"""Numerically stable detector–classifier probability fusion and calibration.

Two fusion modes are supported:

1. **Legacy scalar** (``fuse_probabilities`` / ``calibrate_fusion``):
   weighted average in logit space with grid-searched alpha + threshold.

2. **Multi-dimensional LR** (``FusionLR`` / ``calibrate_fusion_lr``):
   logistic regression over a 10-D feature vector that captures box
   spatial distribution, confidence statistics, and global colour cues.
   This is the recommended mode — it can distinguish diffuse false
   positives (sunsets) from concentrated true fires.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.utils.metrics import probability_metrics


# ---------------------------------------------------------------------------
# Legacy scalar fusion (kept for backward compatibility)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Multi-dimensional LR fusion (Layer 2 — recommended)
# ---------------------------------------------------------------------------

# Feature names in order, for transparency
FEATURE_NAMES = [
    "p_det",               # 0  — max single-box confidence (all boxes)
    "p_cls",               # 1  — classifier probability (Layer-1 penalised)
    "p_cls_raw",           # 2  — classifier probability (before L1 penalty)
    "box_count_norm",      # 3  — normalised valid-box count (conf > 0.05)
    "spatial_entropy",     # 4  — box centre spatial entropy [0,1]
    "cluster_variance",    # 5  — joint x/y centre variance [0,1]
    "total_box_area_ratio",# 6  — sum of box areas / image area
    "mean_conf",           # 7  — mean confidence of valid boxes
    "std_conf",            # 8  — std of valid-box confidences
    "max_box_area_ratio",  # 9  — largest single box / image area
    "warm_color_ratio",    # 10 — Layer-1 global warm-pixel fraction
    "cls_x_warm",          # 11 — p_cls_raw × warm_color_ratio (large fire vs sunset)
]


class FusionLR:
    """Logistic-regression fusion model over a 10-D feature vector.

    Parameters
    ----------
    C: inverse L2 regularisation strength (default 1.0).
    class_weight: if ``'balanced'``, adjust weights inversely proportional
        to class frequencies.
    """

    def __init__(self, C: float = 1.0, class_weight: str | None = None) -> None:
        self.C = float(C)
        self.class_weight = class_weight
        self._coef: np.ndarray | None = None
        self._intercept: float = 0.0
        self._fitted = False

    @property
    def n_features(self) -> int:
        return len(FEATURE_NAMES)

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> FusionLR:
        """Train via scikit-learn LogisticRegression when available,
        otherwise fall back to a simple SGD implementation.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X must be (N, {self.n_features}), got {X.shape}")
        if y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("y must be binary (0/1)")

        # Normalise features to [0, 1] range for stable training
        self._x_min = X.min(axis=0)
        self._x_max = X.max(axis=0)
        denom = self._x_max - self._x_min
        denom[denom < 1e-8] = 1.0
        X_norm = (X - self._x_min) / denom

        try:
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(
                C=self.C,
                class_weight=self.class_weight,
                max_iter=2000,
                random_state=42,
            )
            clf.fit(X_norm, y)
            self._coef = clf.coef_[0].astype(np.float64)
            self._intercept = float(clf.intercept_[0])
        except ImportError:
            self._fit_sgd(X_norm, y)

        self._fitted = True
        return self

    def _fit_sgd(self, X: np.ndarray, y: np.ndarray) -> None:
        """Manual SGD fallback when sklearn is unavailable."""
        n_samples, n_features = X.shape
        pos_weight = max(1.0, (len(y) - y.sum()) / max(1.0, y.sum()))
        sample_weights = np.where(y == 1, pos_weight, 1.0)

        rng = np.random.RandomState(42)
        w = rng.randn(n_features) * 0.01
        b = 0.0
        lr = 0.1
        l2 = 1.0 / self.C

        for epoch in range(2000):
            idx = rng.permutation(n_samples)
            total_loss = 0.0
            for i in idx:
                xi = X[i]
                yi = y[i]
                sw = sample_weights[i]
                z = np.dot(w, xi) + b
                p = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))
                err = (p - yi) * sw
                w_grad = err * xi + l2 * w / n_samples
                b_grad = err
                w -= lr * w_grad
                b -= lr * b_grad
                total_loss += abs(err)
            lr *= 0.998
            if total_loss / n_samples < 1e-4:
                break

        self._coef = w
        self._intercept = b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fused probabilities for each row of *X*."""
        if not self._fitted:
            raise RuntimeError("FusionLR must be fit before predict_proba")
        X = np.asarray(X, dtype=np.float64)
        denom = self._x_max - self._x_min
        denom[denom < 1e-8] = 1.0
        X_norm = (X - self._x_min) / denom
        z = np.dot(X_norm, self._coef) + self._intercept
        return self._sigmoid(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions."""
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the fitted model."""
        if not self._fitted:
            raise RuntimeError("FusionLR must be fit before serialisation")
        return {
            "type": "FusionLR",
            "feature_names": FEATURE_NAMES,
            "coef": self._coef.tolist(),
            "intercept": self._intercept,
            "x_min": self._x_min.tolist(),
            "x_max": self._x_max.tolist(),
            "C": self.C,
            "class_weight": self.class_weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FusionLR:
        """Deserialise a previously saved model."""
        if data.get("type") != "FusionLR":
            raise ValueError("not a FusionLR serialisation")
        obj = cls(C=float(data.get("C", 1.0)), class_weight=data.get("class_weight"))
        obj._coef = np.asarray(data["coef"], dtype=np.float64)
        obj._intercept = float(data["intercept"])
        obj._x_min = np.asarray(data["x_min"], dtype=np.float64)
        obj._x_max = np.asarray(data["x_max"], dtype=np.float64)
        obj._fitted = True
        return obj

    @classmethod
    def load(cls, path: str | Path) -> FusionLR:
        """Load a FusionLR from a JSON file."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"FusionLR model not found: {source}")
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> Path:
        """Save the fitted model to a JSON file."""
        from src.utils.data import atomic_write_json
        return atomic_write_json(path, self.to_dict())


# ---------------------------------------------------------------------------
# LR calibration entry point
# ---------------------------------------------------------------------------


def calibrate_fusion_lr(
    features: Sequence[Sequence[float]],
    targets: Iterable[int],
    C: float = 1.0,
    class_weight: str | None = "balanced",
) -> dict[str, Any]:
    """Train a FusionLR on validation features and return the model + metrics.

    Parameters
    ----------
    features: (N, 10) list-of-lists — one row per validation image.
    targets: N binary ground-truth labels.
    C: inverse L2 regularisation strength.
    class_weight: ``"balanced"`` or None.

    Returns
    -------
    dict with keys: lr_model (FusionLR), threshold, metrics, …
    """
    X = np.asarray(list(features), dtype=np.float64)
    y = np.asarray(list(targets), dtype=np.float64)
    if X.shape[0] != y.shape[0] or X.shape[0] == 0:
        raise ValueError("features and targets must be non-empty and aligned")
    if X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"expected {len(FEATURE_NAMES)} features per row, got {X.shape[1]}"
        )

    model = FusionLR(C=C, class_weight=class_weight)
    model.fit(X, y)
    probs = model.predict_proba(X)

    # Search for the best threshold on validation set
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    for thr in np.linspace(0.1, 0.9, 81):
        m = probability_metrics(y, probs, float(thr))
        if float(m["f1"]) > best_f1:
            best_f1 = float(m["f1"])
            best_threshold = float(thr)
            best_metrics = dict(m)

    return {
        "fusion_type": "LR",
        "feature_names": FEATURE_NAMES,
        "threshold": best_threshold,
        "metrics": best_metrics,
        "evaluated_thresholds": 81,
        "lr_model": model,
    }
