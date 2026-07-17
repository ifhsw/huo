"""Configuration loading and command-line override helpers."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml


REQUIRED_SECTIONS = {
    "data",
    "detector",
    "classifier",
    "training",
    "calibration",
    "inference",
}

PATH_KEYS = {
    "train_images",
    "train_coco",
    "train_image_labels",
    "test_images",
    "processed_dir",
    "runs_dir",
    "outputs_dir",
    "split_manifest",
    "dataset_yaml",
    "detector_weights",
    "classifier_weights",
    "calibration_file",
    "output_file",
    "metrics_file",
}


def _resolve_paths(value: Any, root: Path, parent_key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_paths(item, root, key) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item, root, parent_key) for item in value]
    if parent_key in PATH_KEYS and isinstance(value, str) and value:
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (root / path).resolve())
    return value


def load_config(path: str | Path, project_root: str | Path | None = None) -> dict[str, Any]:
    """Load YAML, validate required sections, and resolve project paths."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"configuration file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    missing = sorted(REQUIRED_SECTIONS - raw.keys())
    if missing:
        raise ValueError(f"missing required section(s): {', '.join(missing)}")
    root = Path(project_root).expanduser().resolve() if project_root else config_path.parent.parent
    resolved = _resolve_paths(raw, root)
    resolved["project_root"] = str(root)
    resolved["config_path"] = str(config_path)
    return resolved


def apply_overrides(config: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep-copied config with dotted-key overrides applied."""
    result = copy.deepcopy(dict(config))
    for dotted_key, value in overrides.items():
        cursor = result
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            child = cursor.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"cannot override nested key below {part!r}")
            cursor = child
        cursor[parts[-1]] = value
    return result

