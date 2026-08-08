"""Global HSV colour analysis — Layer 1 defence against warm-colour false positives.

Detects images where warm hues (orange/red/yellow) cover a large,
uniform fraction of the frame — the signature of sunsets, not fires.

Returns a three-element result that drives two behaviours:

1. **Hard intercept**: when ``suspect`` is True AND ``warm_ratio`` exceeds
   the configured threshold, skip all downstream model inference and
   classify the image as 0 immediately.

2. **Soft penalty**: otherwise, multiply ``penalty`` into the classifier
   probability ``p_cls`` before fusion, and feed ``warm_ratio`` as the
   additional 9th / 10th feature to the LR fusion layer.

Thresholds are read from ``configs/infer_config.yaml`` with sensible
defaults when the file is absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Default thresholds (overridden by infer_config.yaml)
# ---------------------------------------------------------------------------

_DEFAULT_WARM_HUE_RANGES = [[0, 25], [155, 180]]
_DEFAULT_MIN_SATURATION = 30
_DEFAULT_MIN_VALUE = 40
_DEFAULT_SUSPECT_WARM_RATIO = 0.40
_DEFAULT_SUSPECT_UPPER_HALF_RATIO = 0.40
_DEFAULT_HARD_INTERCEPT_WARM_RATIO = 0.50
_DEFAULT_SCALE = 0.5


def _load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Layer-1 thresholds, falling back to defaults."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return raw.get("layer1_hsv", {})
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_hsv(path: str | Path, scale: float = 0.5) -> np.ndarray:
    """Load an image and return its HSV representation.

    *scale* < 1.0 downsamples for speed without affecting ratio statistics.
    """
    import cv2

    source = Path(path)
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"unable to read image: {source}")

    if scale < 1.0:
        h, w = bgr.shape[:2]
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)


def _warm_pixel_mask(
    hsv: np.ndarray,
    warm_ranges: list[list[int]] | None = None,
    min_sat: int = 30,
    min_val: int = 40,
) -> np.ndarray:
    """Boolean mask: pixels with warm hue AND non-trivial saturation + value."""
    ranges = warm_ranges if warm_ranges else _DEFAULT_WARM_HUE_RANGES
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    warm_hue = np.zeros_like(h, dtype=bool)
    for low, high in ranges:
        warm_hue |= (h >= low) & (h <= high)

    return warm_hue & (s > min_sat) & (v > min_val)


def warm_color_ratio(
    hsv: np.ndarray,
    warm_ranges: list[list[int]] | None = None,
    min_sat: int = 30,
    min_val: int = 40,
) -> float:
    """Fraction of image pixels that are warm-coloured.  [0, 1]."""
    mask = _warm_pixel_mask(hsv, warm_ranges, min_sat, min_val)
    return float(mask.sum()) / max(1, mask.size)


def warm_upper_half_ratio(
    hsv: np.ndarray,
    warm_ranges: list[list[int]] | None = None,
    min_sat: int = 30,
    min_val: int = 40,
) -> float:
    """Fraction of warm pixels that lie in the upper half of the image.  [0, 1]."""
    mask = _warm_pixel_mask(hsv, warm_ranges, min_sat, min_val)
    total = mask.sum()
    if total == 0:
        return 0.0
    mid_row = hsv.shape[0] // 2
    upper_count = mask[:mid_row, :].sum()
    return float(upper_count) / float(total)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_global_color(
    path: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full Layer-1 colour analysis on a single image.

    Parameters
    ----------
    path: image file path.
    config_path: optional path to ``infer_config.yaml``.

    Returns
    -------
    dict with keys:
        warm_ratio: float [0, 1] — fraction of warm pixels.
        suspect: bool — does this look like a sunset/dusk scene?
        hard_intercept: bool — should we skip model inference entirely?
        penalty: float [0, 1] — multiplier for p_cls.
    """
    cfg = _load_config(config_path)

    warm_ranges = cfg.get("warm_hue_ranges", _DEFAULT_WARM_HUE_RANGES)
    min_sat = int(cfg.get("min_saturation", _DEFAULT_MIN_SATURATION))
    min_val = int(cfg.get("min_value", _DEFAULT_MIN_VALUE))
    suspect_warm = float(cfg.get("suspect_warm_ratio", _DEFAULT_SUSPECT_WARM_RATIO))
    suspect_upper = float(cfg.get("suspect_upper_half_ratio", _DEFAULT_SUSPECT_UPPER_HALF_RATIO))
    hard_intercept_thr = float(
        cfg.get("hard_intercept_warm_ratio", _DEFAULT_HARD_INTERCEPT_WARM_RATIO)
    )
    scale = float(cfg.get("scale", _DEFAULT_SCALE))

    hsv = _load_hsv(path, scale=scale)
    warm = warm_color_ratio(hsv, warm_ranges, min_sat, min_val)
    upper = warm_upper_half_ratio(hsv, warm_ranges, min_sat, min_val)

    # Suspect: both warm ratio and upper-half concentration exceed thresholds
    suspect = bool(warm > suspect_warm and upper > suspect_upper)

    # Hard intercept: suspect AND very high warm coverage → skip models
    hard_intercept = bool(suspect and warm > hard_intercept_thr)

    # Penalty: scale from 1.0 (no penalty) down to 0.15 (extreme sunset)
    if not suspect:
        penalty = 1.0
    else:
        excess = min(1.0, (warm - suspect_warm) / (1.0 - suspect_warm))
        penalty = max(0.15, 1.0 - 0.85 * excess)

    return {
        "warm_ratio": round(warm, 4),
        "upper_half_ratio": round(upper, 4),
        "suspect": suspect,
        "hard_intercept": hard_intercept,
        "penalty": round(penalty, 4),
    }
