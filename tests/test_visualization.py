from pathlib import Path

import pytest

pytest.importorskip("cv2")
from PIL import Image

from src.utils.visualization import draw_prediction


def test_draw_prediction_supports_unicode_windows_paths(tmp_path: Path):
    directory = tmp_path / "中文目录"
    directory.mkdir()
    source = directory / "火情图像.jpg"
    output = directory / "结果图像.jpg"
    Image.new("RGB", (120, 80), "white").save(source)

    result = draw_prediction(
        source,
        output,
        boxes=[],
        detector_probability=0.1,
        classifier_probability=0.2,
        fused_probability=0.15,
        label=0,
    )

    assert result == output
    assert output.is_file()
    assert output.stat().st_size > 0
