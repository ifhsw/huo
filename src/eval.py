"""Evaluate box-level and competition image-level fire recognition metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import load_calibration, predict_probabilities
from src.models.fusion import calibrate_fusion, fuse_probabilities, numeric_grid
from src.utils.config import apply_overrides, load_config
from src.utils.data import atomic_write_json, load_image_labels
from src.utils.metrics import probability_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _evaluate_detection(config: Mapping[str, Any]) -> dict[str, float]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("box-level evaluation requires: pip install ultralytics") from exc
    weights = Path(config["inference"]["detector_weights"])
    dataset_yaml = Path(config["data"]["dataset_yaml"])
    if not weights.is_file() or not dataset_yaml.is_file():
        raise FileNotFoundError(f"detector weights or dataset YAML missing: {weights}, {dataset_yaml}")
    kwargs: dict[str, Any] = {
        "data": str(dataset_yaml),
        "imgsz": int(config["detector"].get("imgsz", 640)),
        "batch": int(config["detector"].get("batch", 16)),
        "conf": float(config["inference"].get("detector_confidence_floor", 0.001)),
        "iou": float(config["inference"].get("detector_iou", 0.7)),
        "plots": True,
        "project": str(Path(config["training"]["runs_dir"]) / "eval"),
        "name": "detector",
    }
    device = config["training"].get("device", "auto")
    if device not in (None, "auto"):
        kwargs["device"] = device
    result = YOLO(str(weights)).val(**kwargs)
    return {
        "precision": float(result.box.mp),
        "recall": float(result.box.mr),
        "map50": float(result.box.map50),
        "map50_95": float(result.box.map),
    }


def _save_plots(targets: list[int], fused: list[float], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix, precision_recall_curve
    except ImportError:
        return
    calibration = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    threshold = float(calibration["calibration"]["threshold"])
    predictions = [int(value >= threshold) for value in fused]
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_xticklabels(["No fire", "Fire"])
    axis.set_yticklabels(["No fire", "Fire"], rotation=0)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(targets, fused)
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    axis.plot(recall, precision, color="#c83f31", linewidth=2)
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "precision_recall_curve.png", dpi=180)
    plt.close(figure)


def evaluate(config: Mapping[str, Any], output_dir: str | Path, skip_detection: bool = False) -> dict[str, Any]:
    """Evaluate all three image-level branches and optional box-level metrics."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(config["data"]["split_manifest"]).read_text(encoding="utf-8"))
    filenames = list(manifest["val"])
    labels = load_image_labels(config["data"]["train_image_labels"])
    targets = [labels[name] for name in filenames]
    image_paths = [Path(config["data"]["train_images"]) / name for name in filenames]
    detector, classifier, _ = predict_probabilities(image_paths, config)
    calibration = load_calibration(config["inference"]["calibration_file"])
    fused_array = fuse_probabilities(detector, classifier, calibration["alpha"])
    fused = fused_array.tolist()
    calibration_config = config["calibration"]
    thresholds = numeric_grid(
        float(calibration_config.get("threshold_start", 0.05)),
        float(calibration_config.get("threshold_stop", 0.95)),
        float(calibration_config.get("threshold_step", 0.01)),
    )
    detector_only = calibrate_fusion(
        detector, classifier, targets, [1.0], thresholds, objective="f1"
    )
    classifier_only = calibrate_fusion(
        detector, classifier, targets, [0.0], thresholds, objective="f1"
    )
    report: dict[str, Any] = {
        "images": len(filenames),
        "calibration": calibration,
        "image_level": {
            "detector_only": detector_only,
            "classifier_only": classifier_only,
            "fusion": {
                "alpha": calibration["alpha"],
                "threshold": calibration["threshold"],
                "metrics": probability_metrics(targets, fused, calibration["threshold"]),
            },
        },
    }
    if not skip_detection:
        report["box_level"] = _evaluate_detection(config)
    atomic_write_json(destination / "metrics.json", report)
    with (destination / "per_image_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["filename", "target", "detector_probability", "classifier_probability", "fused_probability", "prediction"]
        )
        for name, target, detector_probability, classifier_probability, fused_probability in zip(
            filenames, targets, detector, classifier, fused
        ):
            writer.writerow(
                [
                    name,
                    target,
                    detector_probability,
                    classifier_probability,
                    fused_probability,
                    int(fused_probability >= calibration["threshold"]),
                ]
            )
    _save_plots(targets, fused, destination)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate fire detector and image-level fusion.")
    parser.add_argument("--config", default="configs/config.yaml", help="YAML configuration path")
    parser.add_argument("--output-dir", default="outputs/evaluation", help="Evaluation artifact directory")
    parser.add_argument("--detector-weights", help="Override detector checkpoint")
    parser.add_argument("--classifier-weights", help="Override classifier checkpoint")
    parser.add_argument("--calibration", help="Override calibration JSON")
    parser.add_argument("--device", help="Override evaluation device")
    parser.add_argument("--skip-detection-metrics", action="store_true", help="Skip Ultralytics box-level validation")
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
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    report = evaluate(config, output_dir, args.skip_detection_metrics)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

