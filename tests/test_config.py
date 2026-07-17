from pathlib import Path

import pytest

from src.utils.config import apply_overrides, load_config


BASE_CONFIG = """
data:
  train_images: data/train/images
  train_coco: data/train/annotations/train_coco.json
  train_image_labels: data/train/annotations/train_image.json
  test_images: data/test/images
  processed_dir: data/processed
detector: {}
classifier: {}
training: {}
calibration: {}
inference:
  output_file: outputs/predictions.json
"""


def test_load_config_resolves_project_relative_paths(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text(BASE_CONFIG, encoding="utf-8")

    loaded = load_config(config, project_root=tmp_path)

    assert loaded["data"]["train_images"] == str(tmp_path / "data/train/images")
    assert loaded["inference"]["output_file"] == str(tmp_path / "outputs/predictions.json")
    assert loaded["project_root"] == str(tmp_path)


def test_load_config_preserves_absolute_paths(tmp_path: Path):
    absolute = tmp_path / "images"
    config = tmp_path / "config.yaml"
    config.write_text(BASE_CONFIG.replace("data/train/images", absolute.as_posix()), encoding="utf-8")

    loaded = load_config(config, project_root=tmp_path)

    assert loaded["data"]["train_images"] == str(absolute)


def test_load_config_rejects_missing_sections(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text("data: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required section"):
        load_config(config, project_root=tmp_path)


def test_apply_overrides_updates_nested_values():
    config = {"training": {"seed": 42}, "detector": {"epochs": 100}}

    updated = apply_overrides(config, {"training.seed": 7, "detector.epochs": 5})

    assert updated["training"]["seed"] == 7
    assert updated["detector"]["epochs"] == 5
