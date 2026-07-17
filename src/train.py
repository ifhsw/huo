"""End-to-end staged training entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.fusion import calibrate_fusion, numeric_grid
from src.utils.config import apply_overrides, load_config
from src.utils.data import atomic_write_json, load_image_labels, prepare_data
from src.utils.reproducibility import seed_everything, write_run_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and calibrate the monitor-scene fire recognition system."
    )
    parser.add_argument("--config", default="configs/config.yaml", help="YAML configuration path")
    parser.add_argument(
        "--stage",
        choices=("prepare", "detector", "classifier", "calibrate", "all"),
        default="all",
        help="Pipeline stage to execute",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and split metadata without copying images")
    parser.add_argument("--resume", action="store_true", help="Resume supported training stages from last checkpoints")
    parser.add_argument("--train-images", help="Override training image directory")
    parser.add_argument("--train-coco", help="Override train_coco.json path")
    parser.add_argument("--train-image-labels", help="Override train_image.json path")
    parser.add_argument("--device", help="Override device, for example 0, cpu, or cuda:0")
    parser.add_argument("--seed", type=int, help="Override random seed")
    parser.add_argument("--detector-epochs", type=int, help="Override detector epochs")
    parser.add_argument("--classifier-epochs", type=int, help="Override classifier epochs")
    parser.add_argument("--batch", type=int, help="Override both detector and classifier batch sizes")
    parser.add_argument("--imgsz", type=int, help="Override detector image size")
    return parser


def _resolved_override(value: str | None) -> str | None:
    return str(Path(value).expanduser().resolve()) if value else None


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path, project_root=PROJECT_ROOT)
    overrides: dict[str, Any] = {}
    for argument, config_key in (
        (args.train_images, "data.train_images"),
        (args.train_coco, "data.train_coco"),
        (args.train_image_labels, "data.train_image_labels"),
    ):
        if argument:
            overrides[config_key] = _resolved_override(argument)
    if args.device:
        overrides["training.device"] = args.device
    if args.seed is not None:
        overrides["training.seed"] = args.seed
    if args.detector_epochs is not None:
        overrides["detector.epochs"] = args.detector_epochs
    if args.classifier_epochs is not None:
        overrides["classifier.epochs"] = args.classifier_epochs
    if args.batch is not None:
        overrides["detector.batch"] = args.batch
        overrides["classifier.batch"] = args.batch
    if args.imgsz is not None:
        overrides["detector.imgsz"] = args.imgsz
    return apply_overrides(config, overrides)


def train_detector(config: Mapping[str, Any], resume: bool = False) -> dict[str, Any]:
    """Run an Ultralytics detection training stage."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("detector training requires: pip install ultralytics") from exc

    detector = dict(config["detector"])
    training = config["training"]
    dataset_yaml = Path(config["data"]["dataset_yaml"])
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"prepared Ultralytics dataset YAML not found: {dataset_yaml}")
    project = Path(training["runs_dir"]) / "detect"
    name = str(detector.pop("run_name", "yolo_fire"))
    model_source = str(detector.pop("model", "yolov8s.pt"))
    last_checkpoint = project / name / "weights" / "last.pt"
    if resume:
        if not last_checkpoint.is_file():
            raise FileNotFoundError(f"detector resume checkpoint not found: {last_checkpoint}")
        model = YOLO(str(last_checkpoint))
        results = model.train(resume=True)
    else:
        model = YOLO(model_source)
        device = training.get("device", "auto")
        train_args = {
            "data": str(dataset_yaml),
            "project": str(project),
            "name": name,
            "seed": int(training.get("seed", 42)),
            "deterministic": bool(training.get("deterministic", True)),
            **detector,
        }
        if device not in (None, "auto"):
            train_args["device"] = device
        results = model.train(**train_args)
    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    run_dir = Path(save_dir) if save_dir is not None else project / name
    write_run_metadata(run_dir / "run_metadata.json", dict(config))
    return {
        "run_dir": str(run_dir),
        "best_checkpoint": str(run_dir / "weights" / "best.pt"),
        "results_type": type(results).__name__,
    }


def run_classifier(config: Mapping[str, Any], resume: bool = False) -> dict[str, Any]:
    try:
        from src.models.classifier import train_classifier
    except ImportError as exc:
        raise RuntimeError("classifier training requires torch and torchvision") from exc
    result = train_classifier(config, resume=resume)
    write_run_metadata(Path(result["run_dir"]) / "run_metadata.json", dict(config))
    return result


def run_calibration(config: Mapping[str, Any]) -> dict[str, Any]:
    """Predict the validation split and persist its best fusion parameters."""
    try:
        from src.inference import predict_probabilities
    except ImportError as exc:
        raise RuntimeError("calibration requires installed inference dependencies") from exc
    manifest = json.loads(Path(config["data"]["split_manifest"]).read_text(encoding="utf-8"))
    labels = load_image_labels(config["data"]["train_image_labels"])
    filenames = list(manifest["val"])
    image_paths = [Path(config["data"]["train_images"]) / name for name in filenames]
    detector_probs, classifier_probs, _ = predict_probabilities(image_paths, config)
    calibration = config["calibration"]
    result = calibrate_fusion(
        detector_probs,
        classifier_probs,
        [labels[name] for name in filenames],
        numeric_grid(
            float(calibration.get("alpha_start", 0.0)),
            float(calibration.get("alpha_stop", 1.0)),
            float(calibration.get("alpha_step", 0.05)),
        ),
        numeric_grid(
            float(calibration.get("threshold_start", 0.05)),
            float(calibration.get("threshold_stop", 0.95)),
            float(calibration.get("threshold_step", 0.01)),
        ),
        objective=str(calibration.get("objective", "f1")),
        minimum_recall=float(calibration.get("minimum_recall", 0.0)),
    )
    result.update(
        {
            "validation_images": len(filenames),
            "detector_weights": config["inference"]["detector_weights"],
            "classifier_weights": config["inference"]["classifier_weights"],
        }
    )
    destination = atomic_write_json(config["inference"]["calibration_file"], result)
    result["calibration_file"] = str(destination)
    return result


def execute(args: argparse.Namespace) -> dict[str, Any]:
    config = config_from_args(args)
    seed_everything(
        int(config["training"].get("seed", 42)),
        bool(config["training"].get("deterministic", True)),
    )
    results: dict[str, Any] = {}
    stages = ["prepare", "detector", "classifier", "calibrate"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "prepare":
            results[stage] = prepare_data(config, dry_run=args.dry_run)
            if args.dry_run:
                break
        elif stage == "detector":
            results[stage] = train_detector(config, resume=args.resume)
            config["inference"]["detector_weights"] = results[stage]["best_checkpoint"]
        elif stage == "classifier":
            results[stage] = run_classifier(config, resume=args.resume)
            config["inference"]["classifier_weights"] = results[stage]["best_checkpoint"]
        elif stage == "calibrate":
            results[stage] = run_calibration(config)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = execute(args)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
