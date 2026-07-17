"""OpenCV drawing helpers for detector and fusion diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence


def draw_prediction(
    image_path: str | Path,
    output_path: str | Path,
    boxes: Sequence[Mapping[str, Any]],
    detector_probability: float,
    classifier_probability: float,
    fused_probability: float,
    label: int,
    line_width: int = 2,
) -> Path:
    """Draw fire boxes and a compact probability banner."""
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("visualization requires opencv-python, numpy, and Pillow") from exc
    source = Path(image_path)
    try:
        with Image.open(source) as pil_image:
            rgb_image = np.asarray(ImageOps.exif_transpose(pil_image).convert("RGB"))
        image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise RuntimeError(f"failed to read image with OpenCV: {source}")
    height, width = image.shape[:2]
    scale = max(0.5, min(width, height) / 900.0)
    thickness = max(1, int(line_width * scale))
    for box in boxes:
        x1, y1, x2, y2 = (int(round(value)) for value in box["xyxy"])
        confidence = float(box["confidence"])
        color = (36, 64, 220)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        caption = f"fire {confidence:.3f}"
        cv2.putText(
            image,
            caption,
            (max(0, x1), max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * scale,
            color,
            max(1, thickness),
            cv2.LINE_AA,
        )
    banner = (
        f"label={label}  detector={detector_probability:.3f}  "
        f"classifier={classifier_probability:.3f}  fused={fused_probability:.3f}"
    )
    font_scale = max(0.45, min(0.8, width / 1400.0))
    (text_width, text_height), baseline = cv2.getTextSize(
        banner, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness)
    )
    panel_width = min(width, text_width + 20)
    panel_height = text_height + baseline + 18
    cv2.rectangle(image, (0, 0), (panel_width, panel_height), (25, 25, 25), -1)
    cv2.putText(
        image,
        banner,
        (10, text_height + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (245, 245, 245),
        max(1, thickness),
        cv2.LINE_AA,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    extension = destination.suffix.lower() or ".jpg"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise RuntimeError(f"failed to write visualization: {destination}")
    destination.write_bytes(encoded.tobytes())
    return destination
