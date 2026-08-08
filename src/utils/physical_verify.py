r"""Per-box flame-physics verification — Layer 3 defence.

Each detection box is checked against four flame-specific physical
constraints.  Boxes that fail the minimum number of checks are discarded.

**Global fallback**: after all boxes are verified, if *no* box passes,
the image is classified as no-fire regardless of upstream scores.

Thresholds are read from ``configs/infer_config.yaml`` (layer3_physical
section) with sensible defaults.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Default thresholds (overridden by infer_config.yaml)
# ---------------------------------------------------------------------------

_DEFAULT_SAT_LAYERING = 0.25
_DEFAULT_BRIGHTNESS_GRAD = 0.30
_DEFAULT_EDGE_COMPLEXITY = 0.20
_DEFAULT_HIGHLIGHT_MIN = 0.03
_DEFAULT_HIGHLIGHT_MAX = 0.50
_DEFAULT_MIN_CHECKS = 2
_DEFAULT_GLOBAL_REQUIRE_VALID = True


def _load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return raw.get("layer3_physical", {})
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _crop_region(
    image_path: str | Path,
    xyxy: Sequence[float],
    margin: float = 0.05,
) -> np.ndarray | None:
    """Crop a padded region from an image.  Returns BGR numpy array or None."""
    import cv2

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    x1 = max(0, int(xyxy[0] - margin * w))
    y1 = max(0, int(xyxy[1] - margin * h))
    x2 = min(w, int(xyxy[2] + margin * w))
    y2 = min(h, int(xyxy[3] + margin * h))
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def _to_hsv(bgr: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _circle_pixels(cy: int, cx: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * r)))
    return (
        np.round(cy + r * np.sin(angles)).astype(int),
        np.round(cx + r * np.cos(angles)).astype(int),
    )


# ---------------------------------------------------------------------------
# Four flame physics checks
# ---------------------------------------------------------------------------


def saturation_layering(crop_bgr: np.ndarray) -> float:
    """Centre-vs-edge saturation contrast.  [0, 1].

    Real flames: core desaturated (white-hot), edge saturated (orange).
    Higher = more flame-like layering.
    """
    hsv = _to_hsv(crop_bgr)
    s = hsv[:, :, 1].astype(np.float64)
    h, w = s.shape
    if h < 6 or w < 6:
        return 0.0

    cy, cx = h // 2, w // 2
    r_inner = int(min(h, w) * 0.2)
    y1, y2 = max(0, cy - r_inner), min(h, cy + r_inner)
    x1, x2 = max(0, cx - r_inner), min(w, cx + r_inner)

    inner_s = s[y1:y2, x1:x2].mean() if y2 > y1 and x2 > x1 else 0.0
    outer_s = s.mean()
    if outer_s < 5:
        return 0.0
    ratio = max(0.0, 1.0 - inner_s / (outer_s + 1e-6))
    return float(np.clip(ratio, 0.0, 1.0))


def radial_brightness_gradient(crop_bgr: np.ndarray) -> float:
    """How sharply brightness falls from centre to edge.  [0, 1].

    Flame: steep drop (near 1.0).  Sun/sunset: gentle (near 0.0).
    """
    hsv = _to_hsv(crop_bgr)
    v = hsv[:, :, 2].astype(np.float64)
    h, w = v.shape
    if h < 10 or w < 10:
        return 0.0

    cy, cx = h // 2, w // 2
    max_radius = min(cy, cx, h - cy, w - cx)
    if max_radius < 5:
        return 0.0

    ring_values: list[float] = []
    for r_frac in np.linspace(0.05, 0.9, 8):
        r = int(max_radius * r_frac)
        if r < 2:
            continue
        y_idx, x_idx = _circle_pixels(cy, cx, r)
        valid = (y_idx >= 0) & (y_idx < h) & (x_idx >= 0) & (x_idx < w)
        if valid.any():
            ring_values.append(float(v[y_idx[valid], x_idx[valid]].mean()))

    if len(ring_values) < 3:
        return 0.0
    ring_arr = np.asarray(ring_values)
    ring_arr = (ring_arr - ring_arr.min()) / (ring_arr.max() - ring_arr.min() + 1e-6)
    grad = -np.diff(ring_arr).mean()
    return float(np.clip(grad * 3.0, 0.0, 1.0))


def edge_complexity(crop_bgr: np.ndarray) -> float:
    """Contour roughness / curvature variance.  [0, 1].

    Flame edges: jagged, high variance (near 1.0).
    Cloud/sun edges: smooth, low variance (near 0.0).
    """
    import cv2

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 10 or w < 10:
        return 0.0

    _, thresh = cv2.threshold(gray, int(gray.mean() * 1.2), 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        thresh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return 0.0

    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 10:
        return 0.0

    pts = largest.squeeze()
    if pts.ndim != 2 or pts.shape[0] < 5:
        return 0.0

    angles: list[float] = []
    for i in range(1, len(pts) - 1):
        v1 = pts[i].astype(np.float64) - pts[i - 1].astype(np.float64)
        v2 = pts[i + 1].astype(np.float64) - pts[i].astype(np.float64)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angles.append(float(math.acos(cos_a)))

    if not angles:
        return 0.0
    curvature_var = float(np.asarray(angles).var())
    return float(np.clip(curvature_var * 5.0, 0.0, 1.0))


def highlight_area_ratio(crop_bgr: np.ndarray) -> float:
    """Ratio of near-white pixels (the flame core) to box area.  [0, 1].

    Real flames: 0.03–0.50.  Full sun: > 0.50.  Cloud: < 0.03.
    """
    hsv = _to_hsv(crop_bgr)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    highlight = (v > 200) & (s < 60)
    return float(highlight.sum()) / max(1, highlight.size)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def verify_box(
    image_path: str | Path,
    xyxy: Sequence[float],
    config_path: str | Path | None = None,
) -> dict:
    """Run all four physical checks on a single detection box.

    Returns a dict with per-check scores, a ``passes`` boolean, and a
    ``checks_passed`` count.  A box passes when at least
    ``min_checks_passed`` checks exceed their thresholds.
    """
    cfg = _load_config(config_path)

    sat_thr = float(cfg.get("sat_layering_threshold", _DEFAULT_SAT_LAYERING))
    grad_thr = float(cfg.get("brightness_gradient_threshold", _DEFAULT_BRIGHTNESS_GRAD))
    edge_thr = float(cfg.get("edge_complexity_threshold", _DEFAULT_EDGE_COMPLEXITY))
    hl_min = float(cfg.get("highlight_ratio_min", _DEFAULT_HIGHLIGHT_MIN))
    hl_max = float(cfg.get("highlight_ratio_max", _DEFAULT_HIGHLIGHT_MAX))
    min_checks = int(cfg.get("min_checks_passed", _DEFAULT_MIN_CHECKS))

    crop = _crop_region(image_path, xyxy)
    if crop is None or crop.size == 0:
        return {
            "passes": False,
            "reason": "invalid_crop",
            "sat_layering": 0.0,
            "brightness_grad": 0.0,
            "edge_complexity": 0.0,
            "highlight_ratio": 0.0,
            "checks_passed": 0,
        }

    sat = saturation_layering(crop)
    grad = radial_brightness_gradient(crop)
    edge = edge_complexity(crop)
    hl = highlight_area_ratio(crop)

    checks = [
        sat > sat_thr,
        grad > grad_thr,
        edge > edge_thr,
        hl_min < hl < hl_max,
    ]
    passes = sum(checks) >= min_checks

    return {
        "passes": passes,
        "reason": "ok" if passes else "checks_failed",
        "sat_layering": round(sat, 4),
        "brightness_grad": round(grad, 4),
        "edge_complexity": round(edge, 4),
        "highlight_ratio": round(hl, 4),
        "checks_passed": sum(checks),
    }


def verify_all_boxes(
    image_path: str | Path,
    boxes: Sequence[Sequence[float]],
    config_path: str | Path | None = None,
) -> list[dict]:
    """Run physical verification on all boxes.  Returns per-box results."""
    return [verify_box(image_path, box, config_path) for box in boxes]


def global_fallback(
    per_box_results: list[dict],
    config_path: str | Path | None = None,
) -> bool:
    """Return True if the image should be classified as fire.

    Global rule: at least one box must pass physical verification.
    If no box passes, the image is no-fire regardless of upstream scores.
    """
    cfg = _load_config(config_path)
    require_valid = bool(cfg.get("global_require_valid_box", _DEFAULT_GLOBAL_REQUIRE_VALID))
    if not require_valid:
        return True  # global fallback disabled
    return any(r["passes"] for r in per_box_results)
