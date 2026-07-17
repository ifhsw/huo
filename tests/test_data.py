import json
from pathlib import Path

import pytest

from src.utils.data import (
    coco_box_to_yolo,
    load_coco_annotations,
    load_image_labels,
    prepare_yolo_dataset,
    sequence_block_split,
    validate_annotations,
)


def make_coco():
    return {
        "categories": [{"id": 0, "name": "fire"}],
        "images": [
            {"id": 1, "file_name": "camera_001.jpg", "width": 100, "height": 50},
            {"id": 2, "file_name": "camera_002.jpg", "width": 100, "height": 50},
        ],
        "annotations": [
            {"id": 1, "image_id": 2, "category_id": 0, "bbox": [10, 10, 20, 10], "area": 200}
        ],
    }


def test_load_image_labels_accepts_filename_mapping(tmp_path: Path):
    path = tmp_path / "labels.json"
    path.write_text('{"a.jpg": 0, "b.png": 1}', encoding="utf-8")

    assert load_image_labels(path) == {"a.jpg": 0, "b.png": 1}


@pytest.mark.parametrize("payload", [{"a.jpg": True}, {"a.jpg": 2}, [], {}])
def test_load_image_labels_rejects_invalid_payload(tmp_path: Path, payload):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_image_labels(path)


def test_load_coco_annotations_requires_standard_sections(tmp_path: Path):
    path = tmp_path / "coco.json"
    path.write_text('{"images": []}', encoding="utf-8")

    with pytest.raises(ValueError, match="missing COCO section"):
        load_coco_annotations(path)


def test_validate_annotations_reports_confirmed_counts():
    summary = validate_annotations(make_coco(), {"camera_001.jpg": 0, "camera_002.jpg": 1})

    assert summary["images"] == 2
    assert summary["positive_images"] == 1
    assert summary["negative_images"] == 1
    assert summary["boxes"] == 1


def test_validate_annotations_rejects_box_label_mismatch():
    with pytest.raises(ValueError, match="disagrees with COCO box presence"):
        validate_annotations(make_coco(), {"camera_001.jpg": 0, "camera_002.jpg": 0})


def test_validate_annotations_rejects_existing_but_corrupt_image(tmp_path: Path):
    for name in ("camera_001.jpg", "camera_002.jpg"):
        (tmp_path / name).write_bytes(b"not-an-image")

    with pytest.raises(ValueError, match="unreadable image.*camera_001.jpg"):
        validate_annotations(
            make_coco(), {"camera_001.jpg": 0, "camera_002.jpg": 1}, tmp_path
        )


def test_validate_annotations_applies_exif_orientation_before_size_check(tmp_path: Path):
    from PIL import Image

    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (10, 20), "red").save(tmp_path / "rotated.jpg", exif=exif)
    coco = {
        "categories": [{"id": 0, "name": "fire"}],
        "images": [{"id": 1, "file_name": "rotated.jpg", "width": 20, "height": 10}],
        "annotations": [],
    }

    summary = validate_annotations(coco, {"rotated.jpg": 0}, tmp_path)

    assert summary["images"] == 1


def test_coco_box_to_yolo_clips_to_image_bounds():
    result = coco_box_to_yolo([-10, 10, 30, 20], width=100, height=50)

    assert result == pytest.approx((0.1, 0.4, 0.2, 0.4))


def test_coco_box_to_yolo_rejects_empty_clipped_box():
    with pytest.raises(ValueError, match="no area"):
        coco_box_to_yolo([110, 10, 5, 5], width=100, height=50)


def test_sequence_block_split_is_reproducible_disjoint_and_stratified():
    labels = {
        **{f"camera_a_{index:03d}.jpg": index % 2 for index in range(12)},
        **{f"camera_b_{index:03d}.jpg": (index + 1) % 2 for index in range(12)},
    }

    first = sequence_block_split(labels, val_fraction=0.25, chunk_size=3, seed=7)
    second = sequence_block_split(labels, val_fraction=0.25, chunk_size=3, seed=7)

    assert first == second
    assert set(first["train"]).isdisjoint(first["val"])
    assert set(first["train"]) | set(first["val"]) == set(labels)
    assert {labels[name] for name in first["train"]} == {0, 1}
    assert {labels[name] for name in first["val"]} == {0, 1}


def test_sequence_block_split_keeps_whole_sequences_when_sources_are_few():
    labels = {
        **{f"camera_a_{index:03d}.jpg": index % 2 for index in range(12)},
        **{f"camera_b_{index:03d}.jpg": (index + 1) % 2 for index in range(12)},
    }

    split = sequence_block_split(
        labels, val_fraction=0.25, chunk_size=3, seed=7, whole_sequence_threshold=10
    )

    membership = {
        name: subset for subset in ("train", "val") for name in split[subset]
    }
    assert len({membership[f"camera_a_{index:03d}.jpg"] for index in range(12)}) == 1
    assert len({membership[f"camera_b_{index:03d}.jpg"] for index in range(12)}) == 1


def test_prepare_yolo_dataset_writes_empty_negative_label(tmp_path: Path):
    images = tmp_path / "source"
    images.mkdir()
    for name in ("camera_001.jpg", "camera_002.jpg"):
        (images / name).write_bytes(b"fake-image")
    split = {"train": ["camera_001.jpg"], "val": ["camera_002.jpg"]}

    yaml_path = prepare_yolo_dataset(
        make_coco(),
        {"camera_001.jpg": 0, "camera_002.jpg": 1},
        images,
        tmp_path / "processed",
        split,
    )

    assert (tmp_path / "processed/labels/train/camera_001.txt").read_text(encoding="utf-8") == ""
    positive = (tmp_path / "processed/labels/val/camera_002.txt").read_text(encoding="utf-8")
    assert positive.startswith("0 0.20000000 0.30000000")
    assert yaml_path.is_file()


def test_prepare_yolo_dataset_removes_files_from_previous_split(tmp_path: Path):
    images = tmp_path / "source"
    images.mkdir()
    for name in ("camera_001.jpg", "camera_002.jpg"):
        (images / name).write_bytes(b"fake-image")
    output = tmp_path / "processed"
    labels = {"camera_001.jpg": 0, "camera_002.jpg": 1}

    prepare_yolo_dataset(
        make_coco(), labels, images, output, {"train": ["camera_001.jpg"], "val": ["camera_002.jpg"]}
    )
    prepare_yolo_dataset(
        make_coco(), labels, images, output, {"train": ["camera_002.jpg"], "val": ["camera_001.jpg"]}
    )

    assert {path.name for path in (output / "images/train").glob("*")} == {"camera_002.jpg"}
    assert {path.name for path in (output / "images/val").glob("*")} == {"camera_001.jpg"}
    assert {path.name for path in (output / "labels/train").glob("*")} == {"camera_002.txt"}
    assert {path.name for path in (output / "labels/val").glob("*")} == {"camera_001.txt"}
