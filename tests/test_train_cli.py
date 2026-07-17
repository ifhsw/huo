import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from src.train import build_parser, train_detector


def test_root_train_help_runs_without_importing_ml_frameworks():
    result = subprocess.run(
        [sys.executable, "train.py", "--help"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0
    assert "--stage" in result.stdout
    assert "prepare" in result.stdout


def test_train_parser_accepts_every_stage():
    parser = build_parser()

    assert parser.parse_args(["--stage", "prepare"]).stage == "prepare"
    assert parser.parse_args(["--stage", "detector"]).stage == "detector"
    assert parser.parse_args(["--stage", "classifier"]).stage == "classifier"
    assert parser.parse_args(["--stage", "calibrate"]).stage == "calibrate"
    assert parser.parse_args(["--stage", "all"]).stage == "all"


def test_train_parser_accepts_data_path_overrides():
    args = build_parser().parse_args(
        [
            "--stage",
            "prepare",
            "--train-images",
            "images",
            "--train-coco",
            "coco.json",
            "--train-image-labels",
            "labels.json",
            "--dry-run",
        ]
    )

    assert args.train_images == "images"
    assert args.train_coco == "coco.json"
    assert args.train_image_labels == "labels.json"
    assert args.dry_run is True


def test_train_detector_uses_ultralytics_actual_save_directory(tmp_path: Path, monkeypatch):
    dataset_yaml = tmp_path / "fire.yaml"
    dataset_yaml.write_text("names: {0: fire}\n", encoding="utf-8")
    actual_run = tmp_path / "runs/detect/yolo_fire2"

    class FakeYOLO:
        def __init__(self, source):
            self.source = source
            self.trainer = None

        def train(self, **kwargs):
            actual_run.mkdir(parents=True)
            self.trainer = SimpleNamespace(save_dir=actual_run)
            return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))
    config = {
        "data": {"dataset_yaml": str(dataset_yaml)},
        "detector": {"model": "yolov8s.pt", "run_name": "yolo_fire", "epochs": 1},
        "training": {
            "runs_dir": str(tmp_path / "runs"),
            "seed": 42,
            "deterministic": True,
            "device": "cpu",
        },
    }

    result = train_detector(config)

    assert result["run_dir"] == str(actual_run)
    assert result["best_checkpoint"] == str(actual_run / "weights/best.pt")
    assert (actual_run / "run_metadata.json").is_file()
