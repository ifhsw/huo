import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_valid_version_four_json():
    notebook = json.loads(
        (PROJECT_ROOT / "notebooks/data_exploration.ipynb").read_text(encoding="utf-8")
    )

    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 6
    assert any("validate_annotations" in "".join(cell.get("source", [])) for cell in notebook["cells"])


def test_requirements_include_requested_training_and_analysis_packages():
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()

    for package in (
        "torch",
        "ultralytics",
        "pycocotools",
        "opencv-python",
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "tqdm",
    ):
        assert package in requirements


def test_report_is_within_requested_approximate_chinese_length():
    report = (PROJECT_ROOT / "技术报告.md").read_text(encoding="utf-8")
    chinese_characters = len(re.findall(r"[\u4e00-\u9fff]", report))

    assert 3000 <= chinese_characters <= 5000
    for heading in ("摘要", "引言", "方法", "实验设计", "结果分析", "结论", "参考文献"):
        assert heading in report


def test_presentation_contains_every_requested_topic():
    outline = (PROJECT_ROOT / "答辩PPT.md").read_text(encoding="utf-8")

    for topic in ("赛题", "数据增强", "模型选型", "训练策略", "实验结果", "创新点", "部署", "总结"):
        assert topic in outline
