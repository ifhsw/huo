"""Run detector–classifier fusion with 3-layer defence and write the competition JSON.

Pipeline
--------
Layer 1 — Global HSV pre-filter
    Detects sunset/dusk-like global warm-colour patterns and applies a
    penalty to the classifier probability *before* fusion.

Layer 2 — Multi-dimensional LR fusion (or legacy scalar fallback)
    Fuses detector box features, spatial statistics, and the (penalised)
    classifier score via a logistic regression model.

Layer 3 — Per-box physical verification
    Each surviving detection box is checked against flame-specific
    physics constraints (saturation layering, brightness gradient,
    edge complexity, highlight area ratio).  Boxes that fail all checks
    are discarded.  If no box survives, the image is classified as 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.fusion import FusionLR, fuse_probabilities
from src.utils.box_features import extract_box_features, feature_vector
from src.utils.color_analysis import analyze_global_color
from src.utils.config import apply_overrides, load_config
from src.utils.data import atomic_write_json
from src.utils.metrics import labels_from_probabilities, probability_metrics
from src.utils.physical_verify import verify_all_boxes


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Public helpers (used by eval.py / visualize.py)
# ---------------------------------------------------------------------------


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
    """Read and validate the two inference-critical calibration fields (legacy)."""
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


def load_fusion_model(path: str | Path) -> FusionLR | None:
    """Load an LR fusion model if the calibration file contains one."""
    source = Path(path)
    if not source.is_file():
        return None
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("fusion_type") == "LR":
        return FusionLR.from_dict(payload["lr_model"])
    return None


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


# ---------------------------------------------------------------------------
# Detector / classifier inference
# ---------------------------------------------------------------------------


def _detector_probabilities(
    image_paths: Sequence[Path], config: Mapping[str, Any], return_raw_boxes: bool = True
) -> tuple[list[float], list[list[dict[str, Any]]], list[list[list[float]]]]:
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
    raw_boxes: list[list[list[float]]] = []
    for result in results:
        boxes = result.boxes
        image_boxes: list[dict[str, Any]] = []
        image_raw: list[list[float]] = []
        if boxes is None or len(boxes) == 0:
            probabilities.append(0.0)
        else:
            confidences = boxes.conf.detach().cpu().tolist()
            coordinates = boxes.xyxy.detach().cpu().tolist()
            classes = boxes.cls.detach().cpu().tolist()
            probabilities.append(float(max(confidences)))
            image_boxes = format_box_details(coordinates, confidences, classes)
            image_raw = [list(xyxy) for xyxy in coordinates]
        details.append(image_boxes)
        raw_boxes.append(image_raw)
    return probabilities, details, raw_boxes


def predict_probabilities(
    image_paths: Sequence[str | Path], config: Mapping[str, Any]
) -> tuple[list[float], list[float], list[list[dict[str, Any]]]]:
    """Load both branches once and return aligned probability arrays and boxes."""
    paths = [Path(path) for path in image_paths]
    if not paths:
        raise ValueError("at least one image is required")
    detector_probabilities, boxes, _ = _detector_probabilities(paths, config)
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


# ---------------------------------------------------------------------------
# 3-Layer inference pipeline
# ---------------------------------------------------------------------------


INFER_CONFIG = PROJECT_ROOT / "configs" / "infer_config.yaml"


def run_inference(
    input_path: str | Path,
    output_path: str | Path,
    config: Mapping[str, Any],
    alpha: float | None = None,
    threshold: float | None = None,
    enable_layer3: bool = True,
    infer_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full 3-layer defence pipeline and write the submission JSON.

    Parameters
    ----------
    enable_layer3: if False, skip per-box physical verification.
    infer_config_path: path to infer_config.yaml (default: configs/infer_config.yaml).
    """
    ic_path = Path(infer_config_path) if infer_config_path else INFER_CONFIG
    if not ic_path.is_file():
        ic_path = None  # fall back to defaults

    image_paths = discover_images(input_path, config["data"]["image_extensions"])
    paths = [Path(p) for p in image_paths]

    # ------------------------------------------------------------------
    # Layer 1: Global HSV pre-filter (always runs; penalty applied after)
    # ------------------------------------------------------------------
    l1_results: list[dict[str, Any]] = []
    for path in paths:
        l1_results.append(analyze_global_color(path, config_path=ic_path))

    # ------------------------------------------------------------------
    # Run detector + classifier (always — L1 no longer skips inference)
    # ------------------------------------------------------------------
    dp, cp, bd = predict_probabilities(paths, config)
    detector_probs = list(dp)
    classifier_probs_raw = list(cp)
    boxes_details = list(bd)

    # Apply Layer-1 penalty to classifier probability
    classifier_probs_penalised = [
        cp[i] * l1_results[i]["penalty"] for i in range(len(paths))
    ]

    # ------------------------------------------------------------------
    # Hard-intercept removed.
    #   L1 penalty suppresses p_cls; L2 LR learns warm_ratio vs fire
    #   patterns; L3 provides final physical verification.
    #   Sunset: p_cls penalised heavily → LR gives low score.
    #   Large fire: many high-conf boxes → LR gives high score.
    # ------------------------------------------------------------------
    hard_intercepted: set[int] = set()  # kept as empty for compatibility

    # ------------------------------------------------------------------
    # Determine fusion mode: LR or legacy scalar
    # ------------------------------------------------------------------
    lr_model = load_fusion_model(config["inference"]["calibration_file"])
    use_lr = lr_model is not None

    if use_lr:
        # ---- Layer 2: Multi-dimensional LR fusion ----
        l2_features: list[list[float]] = []
        from PIL import Image

        for i, path in enumerate(paths):
            with Image.open(path) as im:
                w, h = im.size

            box_xyxy_list: list[list[float]] = []
            box_conf_list: list[float] = []
            for b in boxes_details[i]:
                box_xyxy_list.append(b["xyxy"])
                box_conf_list.append(b["confidence"])

            # Standardised 8-D box features (conf > 0.05 filtered internally):
            #   [p_det, box_count_norm, spatial_entropy, cluster_variance,
            #    total_box_area_ratio, mean_conf, std_conf, max_box_area_ratio]
            base = feature_vector(box_xyxy_list, box_conf_list, w, h,
                                  conf_threshold=0.05)
            # Build full 11-D vector matching FEATURE_NAMES order:
            #   p_det(0), p_cls(1), p_cls_raw(2), box_count(3), entropy(4),
            #   cluster_var(5), total_area(6), mean_conf(7), std_conf(8),
            #   max_box_area(9), warm_ratio(10)
            box_feats = [
                base[0],                              # p_det
                classifier_probs_penalised[i],         # p_cls (penalised)
                classifier_probs_raw[i],               # p_cls_raw
                base[1],                              # box_count_norm
                base[2],                              # spatial_entropy
                base[3],                              # cluster_variance
                base[4],                              # total_box_area_ratio
                base[5],                              # mean_conf
                base[6],                              # std_conf
                base[7],                              # max_box_area_ratio
                l1_results[i]["warm_ratio"],          # warm_color_ratio
                classifier_probs_raw[i] * l1_results[i]["warm_ratio"],  # cls_x_warm
            ]
            l2_features.append(box_feats)

        X = np.asarray(l2_features, dtype=np.float64)
        fused_probs_raw = lr_model.predict_proba(X).tolist()

        cal_payload = json.loads(
            Path(config["inference"]["calibration_file"]).read_text(encoding="utf-8")
        )
        thr = float(cal_payload.get("threshold", 0.65))
    else:
        # ---- Legacy scalar fusion ----
        if alpha is not None and threshold is not None:
            cal = {"alpha": alpha, "threshold": threshold}
        elif alpha is not None or threshold is not None:
            cal = resolve_calibration(
                config["inference"]["calibration_file"],
                alpha=alpha,
                threshold=threshold,
            )
        else:
            cal = load_calibration(config["inference"]["calibration_file"])
        thr = cal["threshold"]
        fused_probs_raw = fuse_probabilities(
            detector_probs, classifier_probs_penalised, cal["alpha"]
        ).tolist()

    # ------------------------------------------------------------------
    # Layer 3: Per-box physical verification + global fallback
    # ------------------------------------------------------------------
    from src.utils.physical_verify import global_fallback, verify_all_boxes

    l3_results: list[list[dict[str, Any]]] = []
    valid_box_counts: list[int] = []
    l3_image_pass: list[bool] = []

    if enable_layer3:
        for i, path in enumerate(paths):
            box_xyxy_list = [b["xyxy"] for b in boxes_details[i]]
            if not box_xyxy_list:
                l3_results.append([])
                valid_box_counts.append(0)
                l3_image_pass.append(True)  # no boxes → not suspicious
                continue
            per_box = verify_all_boxes(path, box_xyxy_list, config_path=ic_path)
            l3_results.append(per_box)
            valid_count = sum(1 for r in per_box if r["passes"])
            valid_box_counts.append(valid_count)
            l3_image_pass.append(global_fallback(per_box, config_path=ic_path))
    else:
        for bd in boxes_details:
            l3_results.append([])
            valid_box_counts.append(len(bd))
            l3_image_pass.append(True)

    # ------------------------------------------------------------------
    # Final decision
    # ------------------------------------------------------------------
    # Rule override: when EfficientNet is very confident about fire,
    # bypass the LR (which may not have seen this pattern in training).
    # Sunset: p_cls_raw=0.19 → not triggered.
    # Large fire: p_cls_raw=0.93 → triggered, trust classifier.
    # ------------------------------------------------------------------
    final_probs: list[float] = []
    labels: list[int] = []
    for i in range(len(paths)):
        fused = float(fused_probs_raw[i])
        # Classifier-override: if raw p_cls > 0.85 and boxes exist, trust it
        if classifier_probs_raw[i] > 0.85 and len(boxes_details[i]) > 0:
            fused = max(fused, 0.55)  # ensure above any reasonable threshold

        # L3 global fallback: if no box passes physical verification → 0
        if not l3_image_pass[i]:
            labels.append(0)
        else:
            labels.append(int(fused >= thr))
        final_probs.append(fused)

    submission = {path.name: label for path, label in zip(image_paths, labels)}
    destination = write_submission(output_path, submission)

    # ------------------------------------------------------------------
    # Build diagnostic output
    # ------------------------------------------------------------------
    details = []
    for idx, path in enumerate(image_paths):
        details.append(
            {
                "filename": path.name,
                "detector_probability": detector_probs[idx],
                "classifier_probability_raw": classifier_probs_raw[idx],
                "classifier_probability_penalised": classifier_probs_penalised[idx],
                "fused_probability": final_probs[idx],
                "label": labels[idx],
                "boxes": boxes_details[idx],
                "layer1": l1_results[idx],
                "layer1_hard_intercept": idx in hard_intercepted,
                "layer2_mode": "LR" if use_lr else "scalar",
                "layer3_boxes_verified": valid_box_counts[idx],
                "layer3_image_pass": l3_image_pass[idx],
            }
        )

    return {
        "output_file": str(destination),
        "images": len(image_paths),
        "hard_intercepted": len(hard_intercepted),
        "fusion_mode": "LR" if use_lr else "scalar",
        "threshold": thr,
        "layer3_enabled": enable_layer3,
        "details": details,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the fire competition prediction JSON.")
    parser.add_argument("--config", default="configs/config.yaml", help="YAML configuration path")
    parser.add_argument("--input", help="Single image or image directory; defaults to configured test directory")
    parser.add_argument("--output", help="Output JSON; defaults to configured predictions.json")
    parser.add_argument("--detector-weights", help="Override detector best.pt")
    parser.add_argument("--classifier-weights", help="Override classifier best.pt")
    parser.add_argument("--calibration", help="Override calibration.json")
    parser.add_argument("--device", help="Override inference device")
    parser.add_argument("--alpha", type=float, help="Override calibrated fusion weight (legacy mode)")
    parser.add_argument("--threshold", type=float, help="Override calibrated decision threshold")
    parser.add_argument("--no-layer3", action="store_true", help="Skip per-box physical verification")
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
    result = run_inference(
        input_path,
        output_path,
        config,
        args.alpha,
        args.threshold,
        enable_layer3=not args.no_layer3,
    )
    printable = {key: value for key, value in result.items() if key != "details"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
