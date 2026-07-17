"""Save detector boxes and fusion probabilities on selected images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import discover_images, load_calibration, predict_probabilities
from src.models.fusion import fuse_probabilities
from src.utils.config import apply_overrides, load_config
from src.utils.metrics import labels_from_probabilities
from src.utils.visualization import draw_prediction


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize fire detections and fused decisions.")
    parser.add_argument("--config", default="configs/config.yaml", help="YAML configuration path")
    parser.add_argument("--input", required=True, help="Single image or image directory")
    parser.add_argument("--output-dir", default="outputs/visualizations", help="Rendered image directory")
    parser.add_argument("--max-images", type=int, help="Maximum number of images to render")
    parser.add_argument("--detector-weights", help="Override detector checkpoint")
    parser.add_argument("--classifier-weights", help="Override classifier checkpoint")
    parser.add_argument("--calibration", help="Override calibration JSON")
    parser.add_argument("--device", help="Override device")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path, project_root=PROJECT_ROOT)
    overrides: dict[str, Any] = {}
    for value, key in (
        (args.detector_weights, "inference.detector_weights"),
        (args.classifier_weights, "inference.classifier_weights"),
        (args.calibration, "inference.calibration_file"),
    ):
        if value:
            overrides[key] = str(Path(value).expanduser().resolve())
    if args.device:
        overrides["training.device"] = args.device
    config = apply_overrides(config, overrides)
    paths = discover_images(args.input, config["data"]["image_extensions"])
    limit = args.max_images or int(config.get("visualization", {}).get("max_images", 50))
    if limit <= 0:
        raise ValueError("max-images must be positive")
    paths = paths[:limit]
    detector, classifier, boxes = predict_probabilities(paths, config)
    calibration = load_calibration(config["inference"]["calibration_file"])
    fused = fuse_probabilities(detector, classifier, calibration["alpha"])
    labels = labels_from_probabilities(fused, calibration["threshold"])
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    rendered = []
    for path, detector_probability, classifier_probability, fused_probability, label, image_boxes in zip(
        paths, detector, classifier, fused, labels, boxes
    ):
        destination = output_dir / path.name
        draw_prediction(
            path,
            destination,
            image_boxes,
            detector_probability,
            classifier_probability,
            float(fused_probability),
            label,
            int(config.get("visualization", {}).get("line_width", 2)),
        )
        rendered.append(str(destination))
    print(json.dumps({"images": len(rendered), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
