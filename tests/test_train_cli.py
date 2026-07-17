import subprocess
import sys

from src.train import build_parser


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
