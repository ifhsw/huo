"""Spatial distribution features extracted from YOLO detection boxes.

Used by the multi-dimensional LR fusion layer (Layer 2) to distinguish
diffuse false positives (sunsets) from concentrated true fires.

All features are normalised to [0, 1] for stable LR training.

Standard 8-D feature vector (from boxes alone, before adding Layer-1
colour features)::

    [p_det, box_count_norm, spatial_entropy, cluster_variance,
     total_box_area_ratio, mean_conf, std_conf, max_box_area_ratio]
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# Maximum box count for normalisation (counts above this saturate at 1.0)
_MAX_BOX_COUNT = 200.0


def _xyxy_center(box: Sequence[float]) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0


def _xyxy_area(box: Sequence[float]) -> float:
    w = float(box[2]) - float(box[0])
    h = float(box[3]) - float(box[1])
    return max(0.0, w) * max(0.0, h)


def _filter_boxes(
    boxes: Sequence[Sequence[float]],
    confidences: Sequence[float],
    conf_threshold: float = 0.2,
) -> tuple[list[list[float]], list[float]]:
    """Keep only boxes with confidence > *conf_threshold*."""
    filtered_boxes: list[list[float]] = []
    filtered_confs: list[float] = []
    for box, conf in zip(boxes, confidences):
        if float(conf) > conf_threshold:
            filtered_boxes.append(list(box))
            filtered_confs.append(float(conf))
    return filtered_boxes, filtered_confs


# ---------------------------------------------------------------------------
# Individual feature extractors
# ---------------------------------------------------------------------------


def max_confidence(confidences: Sequence[float]) -> float:
    """Highest single-box confidence (p_det).  Always in [0, 1]."""
    return float(max(confidences)) if confidences else 0.0


def box_count_norm(boxes: Sequence[Sequence[float]]) -> float:
    """Normalised detection count: min(1.0, count / _MAX_BOX_COUNT).

    Sunsets produce 100+ boxes → near 1.0.  Real fires produce 3–10 → < 0.05.
    """
    return min(1.0, float(len(boxes)) / _MAX_BOX_COUNT)


def spatial_entropy(
    boxes: Sequence[Sequence[float]], image_width: int = 1280, image_height: int = 720
) -> float:
    """Entropy of box centre distribution over an 8×8 grid (normalised to [0, 1]).

    High entropy → boxes scattered uniformly (sunset).
    Low entropy → boxes clustered in a few regions (real fire).
    """
    if not boxes:
        return 0.0
    grid_cols, grid_rows = 8, 8
    histogram = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    for box in boxes:
        cx, cy = _xyxy_center(box)
        col = min(grid_cols - 1, max(0, int(cx / max(1, image_width) * grid_cols)))
        row = min(grid_rows - 1, max(0, int(cy / max(1, image_height) * grid_rows)))
        histogram[row, col] += 1.0
    histogram /= max(1.0, histogram.sum())
    flat = histogram.ravel()
    entropy = -float(np.sum(flat[flat > 0] * np.log2(flat[flat > 0] + 1e-12)))
    return entropy / math.log2(grid_rows * grid_cols)


def cluster_variance(boxes: Sequence[Sequence[float]]) -> float:
    """Joint variance of box centre (x, y) coordinates, normalised.

    Low variance → boxes tightly clustered (real fire).
    High variance → boxes spread across the image (sunset).
    """
    if len(boxes) < 2:
        return 0.0
    centres = np.asarray([_xyxy_center(b) for b in boxes], dtype=np.float64)
    # Normalise coordinates to [0, 1]
    if centres.max() > 1.0:
        # Assume pixel coordinates — normalise by max extent
        norm = centres / (centres.max(axis=0) + 1e-8)
    else:
        norm = centres
    # Mean of per-dimension variances as a 0–1 value
    var_x = float(np.var(norm[:, 0]))
    var_y = float(np.var(norm[:, 1]))
    return min(1.0, (var_x + var_y) / 2.0 * 10.0)


def total_box_area_ratio(
    boxes: Sequence[Sequence[float]], image_width: int = 1280, image_height: int = 720
) -> float:
    """Total bounding-box area as a fraction of image area.  [0, 1].

    Sunsets: warm regions cover 40–70% of the frame → 0.4–0.7.
    Real fires: typically 5–25% → 0.05–0.25.
    """
    if not boxes:
        return 0.0
    image_area = float(image_width) * float(image_height)
    if image_area <= 0:
        return 0.0
    return min(1.0, sum(_xyxy_area(b) for b in boxes) / image_area)


def mean_confidence(confidences: Sequence[float]) -> float:
    """Mean confidence of valid boxes.  [0, 1]."""
    if not confidences:
        return 0.0
    return float(np.asarray(confidences, dtype=np.float64).mean())


def std_confidence(confidences: Sequence[float]) -> float:
    """Standard deviation of box confidences.  [0, 1].

    Sunsets: wide spread (many low-conf + a few high-conf boxes).
    Real fires: moderate spread.
    """
    if len(confidences) < 2:
        return 0.0
    return float(np.asarray(confidences, dtype=np.float64).std())


def max_box_area_ratio(
    boxes: Sequence[Sequence[float]], image_width: int = 1280, image_height: int = 720
) -> float:
    """Largest single-box area as a fraction of image area.  [0, 1]."""
    if not boxes:
        return 0.0
    image_area = float(image_width) * float(image_height)
    if image_area <= 0:
        return 0.0
    return min(1.0, max(_xyxy_area(b) for b in boxes) / image_area)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def feature_vector(
    boxes: Sequence[Sequence[float]],
    confidences: Sequence[float],
    image_width: int = 1280,
    image_height: int = 720,
    conf_threshold: float = 0.2,
) -> list[float]:
    """Return the standardised 8-D box feature vector for Layer-2 LR fusion.

    Parameters
    ----------
    boxes: list of [x1, y1, x2, y2] in pixel coordinates.
    confidences: per-box confidence values (same length as boxes).
    image_width, image_height: pixel dimensions of the source image.
    conf_threshold: minimum confidence for a box to be included in
        statistical features (box_count, mean_conf, std_conf, etc.).
        ``p_det`` (max) still uses ALL boxes.

    Returns
    -------
    list[float] — 8 features, all in [0, 1]:
        [p_det, box_count_norm, spatial_entropy, cluster_variance,
         total_box_area_ratio, mean_conf, std_conf, max_box_area_ratio]
    """
    valid_boxes, valid_confs = _filter_boxes(boxes, confidences, conf_threshold)

    return [
        max_confidence(confidences),                             # p_det (all boxes)
        box_count_norm(valid_boxes),                             # normalised count
        spatial_entropy(valid_boxes, image_width, image_height), # 0–1 entropy
        cluster_variance(valid_boxes),                           # 0–1 joint variance
        total_box_area_ratio(valid_boxes, image_width, image_height),  # area fraction
        mean_confidence(valid_confs),                            # mean of valid
        std_confidence(valid_confs),                             # std of valid
        max_box_area_ratio(valid_boxes, image_width, image_height),    # max single
    ]


def extract_box_features(
    boxes: Sequence[Sequence[float]],
    confidences: Sequence[float],
    image_width: int = 1280,
    image_height: int = 720,
    conf_threshold: float = 0.2,
) -> dict[str, float]:
    """Return the box feature vector as a named dict (for diagnostics)."""
    fv = feature_vector(boxes, confidences, image_width, image_height, conf_threshold)
    return {
        "p_det": fv[0],
        "box_count_norm": fv[1],
        "spatial_entropy": fv[2],
        "cluster_variance": fv[3],
        "total_box_area_ratio": fv[4],
        "mean_conf": fv[5],
        "std_conf": fv[6],
        "max_box_area_ratio": fv[7],
    }
