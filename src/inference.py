"""Run detector-classifier fusion and write the exact competition JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.fusion import fuse_probabilities
from src.utils.config import apply_overrides, load_config
from src.utils.data import atomic_write_json
from src.utils.metrics import labels_from_probabilities


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def discover_images(path: str | Path, extensions: Sequence[str]) -> list[Path]:
    """Return one image or a non-recursive, filename-sorted image directory listing."""
    source = Path(path)
    allowed = {extension.lower() if extension.startswith(".") else f".{extension.lower()}" for extension in extensions}
    if source.is_file():
        if source.suffix.lower() not in allowed:
            raise ValueError(f"unsupported image extension: {source.suffix}")
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"input image path not found: {source}")
    images = sorted(
        (item for item in source.iterdir() if item.is_file() and item.suffix.lower() in allowed),
        key=lambda item: item.name,
    )
    if not images:
        raise ValueError(f"no supported images found in: {source}")
    names = [image.name for image in images]
    if len(names) != len(set(names)):
        raise ValueError("duplicate image basenames are not allowed")
    return images


def write_submission(path: str | Path, predictions: Mapping[str, int]) -> Path:
    """Write sorted filename-to-0/1 values with no extra fields."""
    for name, value in predictions.items():
        if not isinstance(name, str) or type(value) is not int or value not in (0, 1):
            raise ValueError("submission entries must be filename -> integer 0/1")
    normalized = {name: predictions[name] for name in sorted(predictions)}
    return atomic_write_json(path, normalized)


def load_calibration(path: str | Path) -> dict[str, float]:
    """Read and validate the two inference-critical calibration fields."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"calibration file not found: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    try:
        alpha = float(payload["alpha"])
        threshold = float(payload["threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("calibration file must contain numeric alpha and threshold") from exc
    if not 0.0 <= alpha <= 1.0 or not 0.0 <= threshold <= 1.0:
        raise ValueError("calibration alpha and threshold must be between 0 and 1")
    return {"alpha": alpha, "threshold": threshold}


def resolve_calibration(
    path: str | Path, alpha: float | None = None, threshold: float | None = None
) -> dict[str, float]:
    """Use explicit values when supplied and read only missing values from disk."""
    stored = load_calibration(path) if alpha is None or threshold is None else {}
    selected_alpha = float(stored["alpha"] if alpha is None else alpha)
    selected_threshold = float(stored["threshold"] if threshold is None else threshold)
    if not 0.0 <= selected_alpha <= 1.0 or not 0.0 <= selected_threshold <= 1.0:
        raise ValueError("calibration alpha and threshold must be between 0 and 1")
    return {"alpha": selected_alpha, "threshold": selected_threshold}


def format_box_details(
    coordinates: Sequence[Sequence[float]],
    confidences: Sequence[float],
    classes: Sequence[float | int],
) -> list[dict[str, Any]]:
    """Convert framework tensor values into JSON-safe detection records."""
    if not (len(coordinates) == len(confidences) == len(classes)):
        raise ValueError("box coordinates, confidences, and classes must align")
    return [
        {
            "xyxy": [float(value) for value in xyxy],
            "confidence": float(confidence),
            "class_id": int(class_id),
        }
        for xyxy, confidence, class_id in zip(coordinates, confidences, classes)
    ]


def _detector_probabilities(
    image_paths: Sequence[Path], config: Mapping[str, Any]
) -> tuple[list[float], list[list[dict[str, Any]]]]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("inference requires: pip install ultralytics") from exc
    weights = Path(config["inference"]["detector_weights"])
    if not weights.is_file():
        raise FileNotFoundError(f"detector checkpoint not found: {weights}")
    model = YOLO(str(weights))
    predict_args: dict[str, Any] = {
        "source": [str(path) for path in image_paths],
        "conf": float(config["inference"].get("detector_confidence_floor", 0.001)),
        "iou": float(config["inference"].get("detector_iou", 0.7)),
        "imgsz": int(config["detector"].get("imgsz", 640)),
        "verbose": False,
        "stream": False,
    }
    device = config["training"].get("device", "auto")
    if device not in (None, "auto"):
        predict_args["device"] = device
    results = model.predict(**predict_args)
    if len(results) != len(image_paths):
        raise RuntimeError("detector returned a different number of results than input images")
    probabilities: list[float] = []
    details: list[list[dict[str, Any]]] = []
    for result in results:
        boxes = result.boxes
        image_boxes: list[dict[str, Any]] = []
        if boxes is None or len(boxes) == 0:
            probabilities.append(0.0)
        else:
            confidences = boxes.conf.detach().cpu().tolist()
            coordinates = boxes.xyxy.detach().cpu().tolist()
            classes = boxes.cls.detach().cpu().tolist()
            probabilities.append(float(max(confidences)))
            image_boxes = format_box_details(coordinates, confidences, classes)
        details.append(image_boxes)
    return probabilities, details


def predict_probabilities(
    image_paths: Sequence[str | Path], config: Mapping[str, Any]
) -> tuple[list[float], list[float], list[list[dict[str, Any]]]]:
    """Load both branches once and return aligned probability arrays and boxes."""
    paths = [Path(path) for path in image_paths]
    if not paths:
        raise ValueError("at least one image is required")
    detector_probabilities, boxes = _detector_probabilities(paths, config)
    try:
        from src.models.classifier import load_classifier_checkpoint, predict_classifier
        from src.utils.reproducibility import resolve_device
    except ImportError as exc:
        raise RuntimeError("classifier inference requires torch and torchvision") from exc
    device = resolve_device(config["training"].get("device", "auto"))
    classifier, metadata = load_classifier_checkpoint(
        config["inference"]["classifier_weights"], device=device
    )
    image_size = int(metadata.get("image_size", config["classifier"].get("image_size", 224)))
    classifier_probabilities = predict_classifier(
        classifier,
        paths,
        image_size=image_size,
        device=device,
        batch_size=int(config["inference"].get("batch", 32)),
        workers=int(config["classifier"].get("workers", 0)),
    )
    return detector_probabilities, classifier_probabilities, boxes


def run_inference(
    input_path: str | Path,
    output_path: str | Path,
    config: Mapping[str, Any],
    alpha: float | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run inference and return both submission path and per-image diagnostic values."""
    image_paths = discover_images(input_path, config["data"]["image_extensions"])
    calibration = resolve_calibration(
        config["inference"]["calibration_file"], alpha=alpha, threshold=threshold
    )
    selected_alpha = calibration["alpha"]
    selected_threshold = calibration["threshold"]
    detector_probs, classifier_probs, boxes = predict_probabilities(image_paths, config)
    fused = fuse_probabilities(detector_probs, classifier_probs, selected_alpha)
    labels = labels_from_probabilities(fused, selected_threshold)
    submission = {path.name: label for path, label in zip(image_paths, labels)}
    destination = write_submission(output_path, submission)
    details = [
        {
            "filename": path.name,
            "detector_probability": detector_probability,
            "classifier_probability": classifier_probability,
            "fused_probability": float(fused_probability),
            "label": label,
            "boxes": image_boxes,
        }
        for path, detector_probability, classifier_probability, fused_probability, label, image_boxes in zip(
            image_paths, detector_probs, classifier_probs, fused, labels, boxes
        )
    ]
    return {
        "output_file": str(destination),
        "images": len(image_paths),
        "alpha": selected_alpha,
        "threshold": selected_threshold,
        "details": details,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the fire competition prediction JSON.")
    parser.add_argument("--config", default="configs/config.yaml", help="YAML configuration path")
    parser.add_argument("--input", help="Single image or image directory; defaults to configured test directory")
    parser.add_argument("--output", help="Output JSON; defaults to configured predictions.json")
    parser.add_argument("--detector-weights", help="Override detector best.pt")
    parser.add_argument("--classifier-weights", help="Override classifier best.pt")
    parser.add_argument("--calibration", help="Override calibration.json")
    parser.add_argument("--device", help="Override inference device")
    parser.add_argument("--alpha", type=float, help="Override calibrated fusion weight")
    parser.add_argument("--threshold", type=float, help="Override calibrated decision threshold")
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
    input_path = Path(args.input).expanduser().resolve() if args.input else Path(config["data"]["test_images"])
    output_path = Path(args.output).expanduser().resolve() if args.output else Path(config["inference"]["output_file"])
    result = run_inference(input_path, output_path, config, args.alpha, args.threshold)
    printable = {key: value for key, value in result.items() if key != "details"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
