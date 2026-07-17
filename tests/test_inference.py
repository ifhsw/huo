import json
from pathlib import Path

import pytest

from src.inference import (
    discover_images,
    format_box_details,
    load_calibration,
    resolve_calibration,
    write_submission,
)


def test_write_submission_uses_sorted_filename_integer_mapping(tmp_path: Path):
    output = tmp_path / "predictions.json"

    write_submission(output, {"b.jpg": 1, "a.png": 0})

    parsed = json.loads(output.read_text(encoding="utf-8"))
    assert list(parsed) == ["a.png", "b.jpg"]
    assert parsed == {"a.png": 0, "b.jpg": 1}
    assert all(type(value) is int for value in parsed.values())


@pytest.mark.parametrize("bad", [{"a.jpg": True}, {"a.jpg": 2}, {1: 0}])
def test_write_submission_rejects_non_competition_values(tmp_path: Path, bad):
    with pytest.raises(ValueError, match="filename -> integer 0/1"):
        write_submission(tmp_path / "bad.json", bad)


def test_discover_images_supports_single_file_and_sorted_directory(tmp_path: Path):
    (tmp_path / "b.JPG").write_bytes(b"b")
    (tmp_path / "a.png").write_bytes(b"a")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    directory = discover_images(tmp_path, [".jpg", ".png"])
    single = discover_images(tmp_path / "b.JPG", [".jpg", ".png"])

    assert [path.name for path in directory] == ["a.png", "b.JPG"]
    assert single == [tmp_path / "b.JPG"]


def test_discover_images_rejects_empty_directory(tmp_path: Path):
    with pytest.raises(ValueError, match="no supported images"):
        discover_images(tmp_path, [".jpg"])


def test_load_calibration_requires_alpha_and_threshold(tmp_path: Path):
    path = tmp_path / "calibration.json"
    path.write_text('{"alpha": 0.4, "threshold": 0.6}', encoding="utf-8")

    assert load_calibration(path) == {"alpha": 0.4, "threshold": 0.6}

    path.write_text('{"alpha": 1.2, "threshold": 0.6}', encoding="utf-8")
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_calibration(path)


def test_format_box_details_converts_class_ids_to_integers():
    details = format_box_details([[1, 2, 3, 4]], [0.75], [0.0])

    assert details == [
        {"xyxy": [1.0, 2.0, 3.0, 4.0], "confidence": 0.75, "class_id": 0}
    ]
    assert type(details[0]["class_id"]) is int


def test_resolve_calibration_allows_complete_command_line_override(tmp_path: Path):
    missing = tmp_path / "missing.json"

    assert resolve_calibration(missing, alpha=0.25, threshold=0.7) == {
        "alpha": 0.25,
        "threshold": 0.7,
    }


def test_resolve_calibration_reads_only_non_overridden_value(tmp_path: Path):
    path = tmp_path / "calibration.json"
    path.write_text('{"alpha": 0.4, "threshold": 0.6}', encoding="utf-8")

    assert resolve_calibration(path, alpha=0.2, threshold=None) == {
        "alpha": 0.2,
        "threshold": 0.6,
    }
