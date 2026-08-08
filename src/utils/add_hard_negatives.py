"""Add hard-negative images to the training dataset.

Integrates external images (sunsets, lights, reflections, etc.) as label=0
negative samples.  Updates both ``train_coco.json`` and ``train_image.json``,
copies images into the training directory, and backs up the original JSON files.

Usage::

    python -m src.utils.add_hard_negatives --source data/hard_negatives/
    python -m src.utils.add_hard_negatives --source data/hard_negatives/ --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import load_config
from src.utils.data import atomic_write_json, load_coco_annotations, load_image_labels

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _backup_json(path: str | Path) -> Path | None:
    """Create a ``.bak`` copy of *path* when it exists.  Returns the backup path."""
    source = Path(path)
    if not source.is_file():
        return None
    backup = source.with_suffix(source.suffix + ".bak")
    shutil.copy2(source, backup)
    return backup


def _scan_images(source_dir: str | Path, extensions: list[str]) -> list[Path]:
    """Return sorted, filtered image paths from *source_dir*."""
    directory = Path(source_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"source directory not found: {directory}")
    allowed = {
        (ext if ext.startswith(".") else f".{ext}").lower() for ext in extensions
    }
    paths = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in allowed
    )
    if not paths:
        raise ValueError(f"no images with supported extensions found in: {directory}")
    return paths


def _image_dimensions(path: str | Path) -> tuple[int, int]:
    """Return ``(width, height)`` of *path* with EXIF rotation applied."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    source = Path(path)
    try:
        with Image.open(source) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"unable to read image: {source}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid dimensions ({width}x{height}) in: {source}")
    return width, height


def add_hard_negatives(
    source_dir: str | Path,
    images_dir: str | Path,
    train_coco_path: str | Path,
    train_image_path: str | Path,
    extensions: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Integrate hard-negative images and return a summary dict.

    Parameters
    ----------
    source_dir:
        Directory containing hard-negative images to integrate.
    images_dir:
        Target training image directory (``data/images/``).
    train_coco_path:
        Path to ``train_coco.json``.
    train_image_path:
        Path to ``train_image.json``.
    extensions:
        Allowed image extensions (default: ``[".jpg", ".jpeg", ".png"]``).
    dry_run:
        When ``True``, validate and report without modifying files.
    """
    resolved_ext = list(extensions) if extensions else [".jpg", ".jpeg", ".png"]
    target_images = Path(images_dir)
    target_images.mkdir(parents=True, exist_ok=True)

    # -- load current state ---------------------------------------------------
    coco = load_coco_annotations(train_coco_path)
    labels = load_image_labels(train_image_path)

    existing_filenames: set[str] = {img["file_name"] for img in coco["images"]}
    if existing_filenames != set(labels):
        raise ValueError(
            "COCO images and image-label keys do not match; "
            "fix the dataset before adding hard negatives"
        )

    candidate_paths = _scan_images(source_dir, resolved_ext)
    max_image_id = max(img["id"] for img in coco["images"])

    # -- process candidates ---------------------------------------------------
    added: list[dict[str, Any]] = []
    skipped_duplicate: list[str] = []
    skipped_corrupt: list[str] = []

    for src_path in candidate_paths:
        filename = src_path.name

        if filename in existing_filenames:
            skipped_duplicate.append(filename)
            continue

        try:
            width, height = _image_dimensions(src_path)
        except ValueError:
            skipped_corrupt.append(filename)
            continue

        max_image_id += 1
        entry = {
            "id": max_image_id,
            "file_name": filename,
            "width": width,
            "height": height,
        }
        added.append(entry)
        existing_filenames.add(filename)

    if not added:
        return {
            "added": 0,
            "skipped_duplicate": len(skipped_duplicate),
            "skipped_corrupt": len(skipped_corrupt),
            "total_images_after": len(coco["images"]),
            "positive_ratio_after": sum(labels.values()) / len(labels),
            "dry_run": dry_run,
            "message": "no new images to add",
        }

    # -- apply (or dry-run) ---------------------------------------------------
    new_images = list(coco["images"])
    new_labels = dict(labels)
    for entry in added:
        new_images.append(
            {
                "height": entry["height"],
                "width": entry["width"],
                "id": entry["id"],
                "file_name": entry["file_name"],
            }
        )
        new_labels[entry["file_name"]] = 0

    if dry_run:
        return {
            "added": len(added),
            "skipped_duplicate": len(skipped_duplicate),
            "skipped_corrupt": len(skipped_corrupt),
            "new_filenames": [e["file_name"] for e in added],
            "total_images_after": len(new_images),
            "total_before": len(coco["images"]),
            "positive_ratio_before": sum(labels.values()) / len(labels),
            "positive_ratio_after": sum(new_labels.values()) / len(new_labels),
            "dry_run": True,
        }

    # -- backup original JSON files ------------------------------------------
    _backup_json(train_coco_path)
    _backup_json(train_image_path)

    # -- write updated JSON files ---------------------------------------------
    updated_coco = {
        "categories": coco["categories"],
        "images": new_images,
        "annotations": list(coco["annotations"]),
    }
    atomic_write_json(train_coco_path, updated_coco)
    atomic_write_json(train_image_path, new_labels)

    # -- copy images ----------------------------------------------------------
    for entry in added:
        src = Path(source_dir) / entry["file_name"]
        dst = target_images / entry["file_name"]
        shutil.copy2(src, dst)

    return {
        "added": len(added),
        "skipped_duplicate": len(skipped_duplicate),
        "skipped_corrupt": len(skipped_corrupt),
        "total_images_before": len(coco["images"]),
        "total_images_after": len(new_images),
        "positive_ratio_before": sum(labels.values()) / len(labels),
        "positive_ratio_after": sum(new_labels.values()) / len(new_labels),
        "dry_run": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add hard-negative images to the fire-detection training dataset."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Directory containing hard-negative images",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="YAML configuration path (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report without modifying any files",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating .bak copies of the original JSON files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config = load_config(config_path, project_root=PROJECT_ROOT)

    data_config = config["data"]

    # Monkey-patch: skip backup when --no-backup is used
    if args.no_backup:
        import src.utils.add_hard_negatives as _mod

        _mod._backup_json = lambda path: None  # type: ignore[assignment]

    result = add_hard_negatives(
        source_dir=args.source,
        images_dir=data_config["train_images"],
        train_coco_path=data_config["train_coco"],
        train_image_path=data_config["train_image_labels"],
        extensions=list(data_config.get("image_extensions", [])),
        dry_run=args.dry_run,
    )

    import json

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
