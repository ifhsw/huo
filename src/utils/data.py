"""Dataset validation, leakage-aware splitting, and format conversion."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml


_SEQUENCE_PATTERN = re.compile(r"^(.*?)[_-]?(\d+)$")


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON through a same-directory temporary file and atomic replace."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return destination


def load_image_labels(path: str | Path) -> dict[str, int]:
    """Load the competition's filename-to-integer-label JSON mapping."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"image-level annotation file not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("image labels must be a non-empty JSON object")
    labels: dict[str, int] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid image filename key: {name!r}")
        if type(value) is not int or value not in (0, 1):
            raise ValueError(f"invalid image label: {name!r} -> {value!r}; expected integer 0 or 1")
        labels[name] = value
    return labels


def load_coco_annotations(path: str | Path) -> dict[str, Any]:
    """Load a COCO annotation object and verify its required top-level lists."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("COCO annotation root must be an object")
    for section in ("images", "annotations", "categories"):
        if section not in raw or not isinstance(raw[section], list):
            raise ValueError(f"missing COCO section: {section}")
    return raw


def coco_box_to_yolo(
    bbox: Sequence[float], width: int | float, height: int | float
) -> tuple[float, float, float, float]:
    """Clip a COCO xywh box and return normalized YOLO xywh coordinates."""
    if len(bbox) != 4 or width <= 0 or height <= 0:
        raise ValueError("bounding box and image dimensions are invalid")
    x, y, box_width, box_height = map(float, bbox)
    if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
        raise ValueError("bounding box contains a non-finite value")
    x1, y1 = max(0.0, x), max(0.0, y)
    x2 = min(float(width), x + box_width)
    y2 = min(float(height), y + box_height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bounding box has no area after clipping")
    return (
        (x1 + x2) / 2.0 / float(width),
        (y1 + y2) / 2.0 / float(height),
        (x2 - x1) / float(width),
        (y2 - y1) / float(height),
    )


def validate_annotations(
    coco: Mapping[str, Any], labels: Mapping[str, int], images_dir: str | Path | None = None
) -> dict[str, Any]:
    """Validate cross-file identity, box references, labels, and optional image presence."""
    required = {"images", "annotations", "categories"}
    missing = sorted(required - coco.keys())
    if missing:
        raise ValueError(f"missing COCO section: {', '.join(missing)}")
    if len(coco["categories"]) != 1:
        raise ValueError("this project expects exactly one COCO category")

    image_by_id: dict[int, Mapping[str, Any]] = {}
    image_by_filename: dict[str, Mapping[str, Any]] = {}
    filenames: set[str] = set()
    for image in coco["images"]:
        try:
            image_id = int(image["id"])
            filename = str(image["file_name"])
            width = int(image["width"])
            height = int(image["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid COCO image record: {image!r}") from exc
        if image_id in image_by_id or filename in filenames:
            raise ValueError(f"duplicate COCO image id or filename: {image_id}, {filename}")
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid image dimensions for {filename}")
        image_by_id[image_id] = image
        image_by_filename[filename] = image
        filenames.add(filename)

    label_filenames = set(labels)
    if filenames != label_filenames:
        missing_labels = sorted(filenames - label_filenames)[:5]
        missing_coco = sorted(label_filenames - filenames)[:5]
        raise ValueError(
            "COCO and image-level filenames differ; "
            f"missing labels={missing_labels}, missing COCO images={missing_coco}"
        )

    valid_category_ids = {int(category["id"]) for category in coco["categories"]}
    images_with_boxes: set[int] = set()
    area_fractions: list[float] = []
    annotation_ids: set[int] = set()
    for annotation in coco["annotations"]:
        try:
            annotation_id = int(annotation["id"])
            image_id = int(annotation["image_id"])
            category_id = int(annotation["category_id"])
            bbox = annotation["bbox"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid COCO annotation: {annotation!r}") from exc
        if annotation_id in annotation_ids:
            raise ValueError(f"duplicate COCO annotation id: {annotation_id}")
        annotation_ids.add(annotation_id)
        if image_id not in image_by_id:
            raise ValueError(f"annotation {annotation_id} references missing image {image_id}")
        if category_id not in valid_category_ids:
            raise ValueError(f"annotation {annotation_id} references missing category {category_id}")
        image = image_by_id[image_id]
        _, _, normalized_width, normalized_height = coco_box_to_yolo(
            bbox, image["width"], image["height"]
        )
        images_with_boxes.add(image_id)
        area_fractions.append(normalized_width * normalized_height)

    for image_id, image in image_by_id.items():
        has_box = int(image_id in images_with_boxes)
        image_label = labels[str(image["file_name"])]
        if image_label != has_box:
            raise ValueError(
                f"image-level label disagrees with COCO box presence: {image['file_name']} "
                f"has label {image_label} and box state {has_box}"
            )

    if images_dir is not None:
        try:
            from PIL import Image, ImageOps, UnidentifiedImageError
        except ImportError as exc:
            raise RuntimeError("image validation requires Pillow") from exc
        directory = Path(images_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"training image directory not found: {directory}")
        missing_images = [name for name in sorted(filenames) if not (directory / name).is_file()]
        if missing_images:
            raise FileNotFoundError(f"missing {len(missing_images)} image(s), first: {missing_images[0]}")
        for name in sorted(filenames):
            path = directory / name
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image)
                    image.load()
                    expected = image_by_filename[name]
                    if image.size != (int(expected["width"]), int(expected["height"])):
                        raise ValueError(
                            f"image dimensions disagree with COCO for {name}: "
                            f"decoded={image.size}, COCO={(expected['width'], expected['height'])}"
                        )
            except ValueError:
                raise
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"unreadable image: {name}") from exc

    positives = sum(labels.values())
    areas = np.asarray(area_fractions, dtype=float)
    return {
        "images": len(image_by_id),
        "positive_images": positives,
        "negative_images": len(labels) - positives,
        "positive_ratio": positives / len(labels),
        "boxes": len(coco["annotations"]),
        "small_boxes_below_1pct": int(np.sum(areas < 0.01)) if areas.size else 0,
        "median_box_area_fraction": float(np.median(areas)) if areas.size else 0.0,
    }


def parse_sequence(filename: str) -> tuple[str, int | None]:
    """Return a stable source-sequence name and optional trailing frame number."""
    stem = Path(filename).stem
    match = _SEQUENCE_PATTERN.match(stem)
    if not match:
        return stem, None
    base = match.group(1).rstrip("_-") or stem
    return base, int(match.group(2))


def _make_sequence_blocks(
    labels: Mapping[str, int], chunk_size: int, whole_sequence_threshold: int
) -> list[list[str]]:
    sequences: dict[str, list[tuple[int | None, str]]] = defaultdict(list)
    for filename in labels:
        sequence, frame = parse_sequence(filename)
        sequences[sequence].append((frame, filename))
    blocks: list[list[str]] = []
    keep_whole_sequences = len(sequences) <= whole_sequence_threshold
    for sequence in sorted(sequences):
        ordered = sorted(
            sequences[sequence], key=lambda item: (item[0] is None, item[0] or 0, item[1])
        )
        names = [filename for _, filename in ordered]
        if keep_whole_sequences:
            blocks.append(names)
        else:
            blocks.extend(
                names[start : start + chunk_size] for start in range(0, len(names), chunk_size)
            )
    return blocks


def sequence_block_split(
    labels: Mapping[str, int],
    val_fraction: float = 0.2,
    chunk_size: int = 20,
    seed: int = 42,
    whole_sequence_threshold: int = 10,
) -> dict[str, list[str]]:
    """Split whole source sequences when few exist, otherwise assign contiguous blocks."""
    if not labels:
        raise ValueError("cannot split an empty label mapping")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if whole_sequence_threshold < 1:
        raise ValueError("whole_sequence_threshold must be positive")
    blocks = _make_sequence_blocks(labels, chunk_size, whole_sequence_threshold)
    if len(blocks) < 2:
        raise ValueError("at least two sequence blocks are required for train/validation split")

    target_count = len(labels) * val_fraction
    overall_rate = sum(labels.values()) / len(labels)
    random_generator = random.Random(seed)
    best: tuple[tuple[float, float, tuple[str, ...]], list[str]] | None = None
    for _ in range(max(512, len(blocks) * 32)):
        order = list(range(len(blocks)))
        random_generator.shuffle(order)
        selected: list[str] = []
        for block_index in order:
            if len(selected) >= target_count and selected:
                break
            selected.extend(blocks[block_index])
        selected = sorted(selected)
        selected_set = set(selected)
        train = sorted(set(labels) - selected_set)
        if not train or not selected:
            continue
        train_classes = {labels[name] for name in train}
        val_classes = {labels[name] for name in selected}
        if len(set(labels.values())) > 1 and (train_classes != {0, 1} or val_classes != {0, 1}):
            continue
        val_rate = sum(labels[name] for name in selected) / len(selected)
        score = (
            abs(len(selected) - target_count) / len(labels),
            abs(val_rate - overall_rate),
            tuple(selected),
        )
        if best is None or score < best[0]:
            best = (score, selected)
    if best is None:
        raise ValueError("unable to create a stratified sequence-block split")
    val = best[1]
    return {"train": sorted(set(labels) - set(val)), "val": val}


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _remove_stale_files(directory: Path, expected_relative_paths: set[str]) -> None:
    """Remove generated files not present in the current split manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.rglob("*"):
        if path.is_file() and path.relative_to(directory).as_posix() not in expected_relative_paths:
            path.unlink()


def prepare_yolo_dataset(
    coco: Mapping[str, Any],
    labels: Mapping[str, int],
    images_dir: str | Path,
    output_dir: str | Path,
    split: Mapping[str, Iterable[str]],
) -> Path:
    """Materialize an Ultralytics-compatible dataset without modifying source data."""
    source_images = Path(images_dir).resolve()
    destination = Path(output_dir).resolve()
    if source_images == destination or source_images.is_relative_to(destination) or destination.is_relative_to(source_images):
        raise ValueError("processed dataset directory must not overlap the source image directory")
    images_by_name = {str(image["file_name"]): image for image in coco["images"]}
    annotations_by_image: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    all_split_names: list[str] = []
    for subset in ("train", "val"):
        expected_images = {Path(name).as_posix() for name in split.get(subset, [])}
        expected_labels = {Path(name).with_suffix(".txt").as_posix() for name in split.get(subset, [])}
        _remove_stale_files(destination / "images" / subset, expected_images)
        _remove_stale_files(destination / "labels" / subset, expected_labels)
    for subset in ("train", "val"):
        names = sorted(split.get(subset, []))
        all_split_names.extend(names)
        for filename in names:
            if filename not in labels or filename not in images_by_name:
                raise ValueError(f"split references unknown image: {filename}")
            source = source_images / filename
            if not source.is_file():
                raise FileNotFoundError(f"training image not found: {source}")
            _link_or_copy(source, destination / "images" / subset / filename)
            image = images_by_name[filename]
            lines: list[str] = []
            for annotation in sorted(
                annotations_by_image[int(image["id"])], key=lambda item: int(item["id"])
            ):
                x, y, width, height = coco_box_to_yolo(
                    annotation["bbox"], image["width"], image["height"]
                )
                lines.append(f"0 {x:.8f} {y:.8f} {width:.8f} {height:.8f}")
            label_path = destination / "labels" / subset / Path(filename).with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    if len(all_split_names) != len(set(all_split_names)) or set(all_split_names) != set(labels):
        raise ValueError("train/validation split must contain every image exactly once")
    dataset_yaml = destination / "fire.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(destination.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "fire"},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return dataset_yaml


def split_manifest(labels: Mapping[str, int], split: Mapping[str, Sequence[str]], seed: int) -> dict[str, Any]:
    """Build a versioned, hashable manifest for reproducible downstream stages."""
    payload = {
        "version": 1,
        "seed": seed,
        "train": list(split["train"]),
        "val": list(split["val"]),
        "counts": {
            subset: {
                "images": len(split[subset]),
                "positive": sum(labels[name] for name in split[subset]),
                "negative": len(split[subset]) - sum(labels[name] for name in split[subset]),
            }
            for subset in ("train", "val")
        },
    }
    digest_source = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(digest_source).hexdigest()
    return payload


def prepare_data(config: Mapping[str, Any], dry_run: bool = False) -> dict[str, Any]:
    """Validate source metadata, create the split manifest, and optionally materialize YOLO data."""
    data_config = config["data"]
    labels = load_image_labels(data_config["train_image_labels"])
    coco = load_coco_annotations(data_config["train_coco"])
    summary = validate_annotations(coco, labels, data_config["train_images"])
    seed = int(config["training"].get("seed", 42))
    split = sequence_block_split(
        labels,
        val_fraction=float(data_config.get("val_fraction", 0.2)),
        chunk_size=int(data_config.get("sequence_chunk_size", 20)),
        seed=seed,
        whole_sequence_threshold=int(data_config.get("whole_sequence_threshold", 10)),
    )
    manifest = split_manifest(labels, split, seed)
    manifest_path = atomic_write_json(data_config["split_manifest"], manifest)
    dataset_yaml: Path | None = None
    if not dry_run:
        dataset_yaml = prepare_yolo_dataset(
            coco, labels, data_config["train_images"], data_config["processed_dir"], split
        )
    return {
        **summary,
        "train_images": len(split["train"]),
        "val_images": len(split["val"]),
        "manifest": str(manifest_path),
        "dataset_yaml": str(dataset_yaml) if dataset_yaml else None,
        "dry_run": dry_run,
    }


class FireImageDataset:
    """Manifest-backed binary image dataset used by the auxiliary classifier."""

    def __init__(
        self,
        images_dir: str | Path,
        labels: Mapping[str, int],
        filenames: Sequence[str],
        transform: Any = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels = dict(labels)
        self.filenames = list(filenames)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        from PIL import Image, ImageOps
        import torch

        filename = self.filenames[index]
        path = self.images_dir / filename
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                tensor = self.transform(image) if self.transform else image.copy()
        except Exception as exc:
            raise RuntimeError(f"failed to read image: {path}") from exc
        return tensor, torch.tensor(float(self.labels[filename]), dtype=torch.float32), filename


def build_classification_transforms(
    image_size: int, training: bool, autocontrast_probability: float = 0.35
):
    """Create classifier transforms with explicit light and scale augmentation."""
    from torchvision import transforms

    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    if training:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.05),
                transforms.RandomAutocontrast(p=autocontrast_probability),
                transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
