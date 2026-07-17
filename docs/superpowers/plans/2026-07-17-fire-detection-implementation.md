# Fire Detection Competition Project Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a directly runnable YOLOv8 detector plus image-classification auxiliary branch that trains, validates, calibrates, infers, visualizes, and writes the exact filename-to-0/1 competition JSON.

**Architecture:** Convert COCO boxes into an isolated YOLO dataset while a manifest-backed PyTorch classifier reads the same source images. Calibrate detector and classifier probabilities on a leakage-aware validation split, then use the saved calibration parameters for evaluation and submission inference.

**Tech Stack:** Python 3.10+, PyTorch, torchvision, Ultralytics, OpenCV, scikit-learn, PyYAML, pytest, Jupyter, matplotlib, seaborn.

---

## File Map

- `train.py`: root compatibility launcher.
- `configs/config.yaml`: all paths, hyperparameters, augmentation, calibration, and output settings.
- `src/train.py`: staged data preparation, detector training, classifier training, and calibration orchestration.
- `src/eval.py`: detection and image-level validation metrics.
- `src/inference.py`: single-image/directory inference and strict submission JSON writing.
- `src/visualize.py`: command-line prediction visualization.
- `src/models/classifier.py`: classifier model, focal loss, checkpoint helpers.
- `src/models/fusion.py`: probability fusion and calibration search.
- `src/utils/config.py`: YAML loading, deep overrides, project-relative path resolution.
- `src/utils/data.py`: JSON validation, sequence-block split, COCO conversion, datasets, transforms.
- `src/utils/metrics.py`: image-level confusion and metric calculations.
- `src/utils/reproducibility.py`: seed and runtime metadata helpers.
- `src/utils/visualization.py`: box and probability annotation helpers.
- `tests/`: CPU-only unit and CLI smoke tests.
- `notebooks/data_exploration.ipynb`: executable EDA using project utilities.
- `README.md`, `答辩PPT.md`, `技术报告.md`: user documentation and competition deliverables.

### Task 1: Project Configuration and Importable Skeleton

**Files:**
- Create: `configs/config.yaml`
- Create: `src/__init__.py`
- Create: `src/utils/__init__.py`
- Create: `src/utils/config.py`
- Create: `tests/test_config.py`
- Create: `pytest.ini`

- [ ] **Step 1: Write failing configuration tests**

```python
from pathlib import Path
from src.utils.config import load_config

def test_load_config_resolves_project_relative_paths(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text("data:\n  train_images: data/train/images\n", encoding="utf-8")
    loaded = load_config(config, project_root=tmp_path)
    assert loaded["data"]["train_images"] == str(tmp_path / "data/train/images")

def test_load_config_rejects_missing_sections(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text("data: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required section"):
        load_config(config, project_root=tmp_path)
```

- [ ] **Step 2: Run the tests and confirm RED**

Run: `pytest tests/test_config.py -q`
Expected: collection fails because `src.utils.config` does not exist.

- [ ] **Step 3: Implement configuration loading**

```python
PATH_KEYS = {"train_images", "train_coco", "train_image_labels", "test_images", "processed_dir", "runs_dir", "outputs_dir"}
REQUIRED_SECTIONS = {"data", "detector", "classifier", "training", "calibration", "inference"}

def load_config(path, project_root=None):
    config_path = Path(path).resolve()
    root = Path(project_root).resolve() if project_root else config_path.parent.parent
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    missing = sorted(REQUIRED_SECTIONS - data.keys())
    if missing:
        raise ValueError(f"missing required section(s): {', '.join(missing)}")
    _resolve_paths(data, root)
    data["project_root"] = str(root)
    return data
```

- [ ] **Step 4: Add the complete YAML defaults and package markers**

The YAML contains the confirmed `./data/...` defaults, `yolov8s.pt`, 640 image size, Mosaic/MixUp/HSV settings, EfficientNet-B0 settings, sequence chunk size, calibration objective, and output directories. Package marker files export only stable public helpers.

- [ ] **Step 5: Run tests and commit**

Run: `pytest tests/test_config.py -q`
Expected: `2 passed`.

Commit: `git commit -am "feat: add project configuration"` after adding new files.

### Task 2: Data Validation, Leakage-Aware Split, and YOLO Conversion

**Files:**
- Create: `src/utils/data.py`
- Create: `tests/test_data.py`

- [ ] **Step 1: Write failing tests for real input contracts**

```python
def test_load_image_labels_accepts_filename_mapping(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text('{"a.jpg": 0, "b.png": 1}', encoding="utf-8")
    assert load_image_labels(path) == {"a.jpg": 0, "b.png": 1}

def test_validate_annotations_rejects_box_label_mismatch(coco_fixture):
    labels = {"a.jpg": 0, "b.jpg": 0}
    with pytest.raises(ValueError, match="disagrees with COCO box presence"):
        validate_annotations(coco_fixture, labels)

def test_coco_box_to_yolo_clips_to_image_bounds():
    result = coco_box_to_yolo([-10, 10, 30, 20], width=100, height=50)
    assert result == pytest.approx((0.1, 0.4, 0.2, 0.4))

def test_sequence_block_split_is_reproducible_and_disjoint(sample_records):
    first = sequence_block_split(sample_records, val_fraction=0.25, chunk_size=2, seed=7)
    second = sequence_block_split(sample_records, val_fraction=0.25, chunk_size=2, seed=7)
    assert first == second
    assert set(first["train"]).isdisjoint(first["val"])
```

- [ ] **Step 2: Run tests and confirm RED**

Run: `pytest tests/test_data.py -q`
Expected: import failure because data helpers are absent.

- [ ] **Step 3: Implement parsing, validation, and conversion helpers**

```python
def load_image_labels(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("image labels must be a non-empty JSON object")
    labels = {}
    for name, value in raw.items():
        if not isinstance(name, str) or type(value) is not int or value not in (0, 1):
            raise ValueError(f"invalid image label: {name!r} -> {value!r}")
        labels[name] = value
    return labels

def coco_box_to_yolo(bbox, width, height):
    x, y, w, h = map(float, bbox)
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bounding box has no area after clipping")
    return ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)
```

Implement sequence parsing with a final-numeric-token regular expression, stable block grouping, deterministic candidate search that minimizes validation-size and positive-rate error, manifest hashing, hardlink/copy fallback, YOLO label writing, and Ultralytics dataset YAML writing.

- [ ] **Step 4: Implement classification Dataset and transforms**

`FireImageDataset` reads RGB images with Pillow, returns a transformed tensor, float label, and filename. Training transforms include resized crop, horizontal flip, color jitter, random autocontrast, and affine; validation transforms are deterministic.

- [ ] **Step 5: Run tests against synthetic and real metadata**

Run: `pytest tests/test_data.py -q`
Expected: all data tests pass.

Run: `python -m src.train --config configs/config.yaml --stage prepare --dry-run --train-images "D:/2026年人工智能/算法1数据/train/images" --train-coco "D:/2026年人工智能/算法1数据/train/train_coco.json" --train-image-labels "D:/2026年人工智能/算法1数据/train/train_image.json"`
Expected: summary reports 1100 images, 864 positive, 236 negative, 1445 boxes, and writes only processed metadata under the project.

- [ ] **Step 6: Commit**

Commit: `git commit -am "feat: validate and prepare competition data"` after adding new files.

### Task 3: Image Metrics, Fusion, and Calibration

**Files:**
- Create: `src/utils/metrics.py`
- Create: `src/models/__init__.py`
- Create: `src/models/fusion.py`
- Create: `tests/test_metrics.py`
- Create: `tests/test_fusion.py`

- [ ] **Step 1: Write failing metric and fusion tests**

```python
def test_binary_metrics_uses_zero_division_safe_values():
    metrics = binary_metrics([0, 0], [0, 0])
    assert metrics == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 1.0, "tp": 0, "fp": 0, "tn": 2, "fn": 0}

def test_fuse_probabilities_respects_endpoints():
    assert fuse_probabilities([0.8], [0.2], alpha=1.0)[0] == pytest.approx(0.8)
    assert fuse_probabilities([0.8], [0.2], alpha=0.0)[0] == pytest.approx(0.2)

def test_calibration_prefers_recall_then_precision_on_f1_tie():
    result = calibrate_fusion([0.9, 0.4], [0.9, 0.4], [1, 0], alphas=[0.5], thresholds=[0.3, 0.5])
    assert result["threshold"] == 0.5
```

- [ ] **Step 2: Run tests and confirm RED**

Run: `pytest tests/test_metrics.py tests/test_fusion.py -q`
Expected: import failures for missing modules.

- [ ] **Step 3: Implement safe metrics and logit fusion**

```python
def fuse_probabilities(detector_probs, classifier_probs, alpha, eps=1e-6):
    det = np.clip(np.asarray(detector_probs, dtype=float), eps, 1 - eps)
    cls = np.clip(np.asarray(classifier_probs, dtype=float), eps, 1 - eps)
    logits = alpha * np.log(det / (1 - det)) + (1 - alpha) * np.log(cls / (1 - cls))
    return 1 / (1 + np.exp(-logits))
```

Calibration enumerates configured alpha and threshold grids, calculates metrics, supports `f1` and `precision_at_recall`, applies deterministic tie-breaking, and returns JSON-serializable Python values.

- [ ] **Step 4: Run tests and commit**

Run: `pytest tests/test_metrics.py tests/test_fusion.py -q`
Expected: all metric and fusion tests pass.

Commit: `git commit -am "feat: add image metrics and probability calibration"` after adding new files.

### Task 4: Auxiliary Classifier and Training Loop

**Files:**
- Create: `src/models/classifier.py`
- Create: `tests/test_classifier.py`

- [ ] **Step 1: Write failing classifier tests**

```python
def test_binary_focal_loss_penalizes_wrong_confident_prediction_more():
    loss = BinaryFocalLoss(gamma=2.0)
    correct = loss(torch.tensor([5.0]), torch.tensor([1.0]))
    wrong = loss(torch.tensor([-5.0]), torch.tensor([1.0]))
    assert wrong > correct

def test_classifier_checkpoint_round_trip(tmp_path):
    model = build_classifier("efficientnet_b0", pretrained=False)
    path = tmp_path / "best.pt"
    save_classifier_checkpoint(path, model, {"epoch": 1, "best_f1": 0.7})
    restored, metadata = load_classifier_checkpoint(path, device="cpu")
    assert metadata["best_f1"] == 0.7
    assert type(restored) is type(model)
```

- [ ] **Step 2: Run tests and confirm RED**

Run: `pytest tests/test_classifier.py -q`
Expected: import failure because classifier module is absent.

- [ ] **Step 3: Implement focal loss, model factory, and checkpoints**

```python
class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", None if pos_weight is None else torch.as_tensor(float(pos_weight)))

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=self.pos_weight)
        probabilities = torch.sigmoid(logits)
        pt = probabilities * targets + (1 - probabilities) * (1 - targets)
        return (((1 - pt) ** self.gamma) * bce).mean()
```

The model factory replaces EfficientNet-B0's classifier with dropout plus one output. Training uses AdamW, cosine annealing, AMP where supported, gradient clipping, CSV logging, early stopping, and best/last checkpoints containing architecture and preprocessing metadata.

- [ ] **Step 4: Run tests and commit**

Run: `pytest tests/test_classifier.py -q`
Expected: all classifier tests pass without downloading weights.

Commit: `git commit -am "feat: add auxiliary image classifier"` after adding new files.

### Task 5: Staged Training Orchestration

**Files:**
- Create: `src/train.py`
- Create: `train.py`
- Create: `src/utils/reproducibility.py`
- Create: `tests/test_train_cli.py`

- [ ] **Step 1: Write failing CLI tests**

```python
def test_root_train_help_runs():
    result = subprocess.run([sys.executable, "train.py", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--stage" in result.stdout

def test_train_parser_accepts_required_stages():
    parser = build_parser()
    assert parser.parse_args(["--stage", "prepare"]).stage == "prepare"
    assert parser.parse_args(["--stage", "calibrate"]).stage == "calibrate"
```

- [ ] **Step 2: Run tests and confirm RED**

Run: `pytest tests/test_train_cli.py -q`
Expected: missing entry module or root launcher.

- [ ] **Step 3: Implement the staged orchestration**

`prepare` validates and converts data, `detector` calls `YOLO(model).train(...)`, `classifier` invokes the custom training loop, `calibrate` obtains both validation probability arrays and writes calibration JSON, and `all` runs them in that order. Heavy imports occur inside stages so `--help` works before GPU packages initialize.

The root launcher contains only:

```python
from src.train import main

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run CLI and unit tests**

Run: `pytest tests/test_train_cli.py -q`
Expected: all CLI tests pass.

Run: `python train.py --help`
Expected: exit 0 with stage and path override options.

- [ ] **Step 5: Commit**

Commit: `git commit -am "feat: orchestrate end-to-end training"` after adding new files.

### Task 6: Evaluation, Inference, Submission, and Visualization

**Files:**
- Create: `src/eval.py`
- Create: `src/inference.py`
- Create: `src/visualize.py`
- Create: `src/utils/visualization.py`
- Create: `tests/test_inference.py`
- Create: `tests/test_cli_smoke.py`

- [ ] **Step 1: Write failing submission and smoke tests**

```python
def test_write_submission_uses_filename_integer_mapping(tmp_path):
    output = tmp_path / "predictions.json"
    write_submission(output, {"b.jpg": 1, "a.png": 0})
    parsed = json.loads(output.read_text(encoding="utf-8"))
    assert list(parsed) == ["a.png", "b.jpg"]
    assert parsed == {"a.png": 0, "b.jpg": 1}
    assert all(type(value) is int for value in parsed.values())

@pytest.mark.parametrize("script", ["src/eval.py", "src/inference.py", "src/visualize.py"])
def test_script_help(script):
    result = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True)
    assert result.returncode == 0
```

- [ ] **Step 2: Run tests and confirm RED**

Run: `pytest tests/test_inference.py tests/test_cli_smoke.py -q`
Expected: missing modules and scripts.

- [ ] **Step 3: Implement shared prediction flow and strict JSON writer**

```python
def write_submission(path, predictions):
    normalized = {}
    for name in sorted(predictions):
        value = predictions[name]
        if not isinstance(name, str) or type(value) is not int or value not in (0, 1):
            raise ValueError("submission entries must be filename -> integer 0/1")
        normalized[name] = value
    atomic_write_json(path, normalized)
```

Inference discovers supported images, rejects duplicate basenames, loads detector/classifier/calibration once, batches classifier tensors, uses maximum fire confidence for detector probability, fuses probabilities, thresholds labels, and optionally returns per-image details for visualization.

- [ ] **Step 4: Implement evaluation and visualization commands**

Evaluation writes `metrics.json`, `per_image_predictions.csv`, a confusion matrix, and a PR curve. Visualization draws boxes and a compact probability panel with OpenCV and writes images to the configured output directory.

- [ ] **Step 5: Run tests and commit**

Run: `pytest tests/test_inference.py tests/test_cli_smoke.py -q`
Expected: all inference and smoke tests pass.

Commit: `git commit -am "feat: add evaluation inference and visualization"` after adding new files.

### Task 7: Notebook and User Documentation

**Files:**
- Create: `notebooks/data_exploration.ipynb`
- Create: `requirements.txt`
- Create: `README.md`
- Create: `答辩PPT.md`
- Create: `技术报告.md`
- Create: `.gitignore`

- [ ] **Step 1: Add requirements and ignore rules**

Requirements list torch, torchvision, ultralytics, pycocotools, opencv-python, Pillow, numpy, pandas, scikit-learn, PyYAML, matplotlib, seaborn, tqdm, tensorboard, jupyter, and pytest. Ignore rules exclude raw data, processed images, runs, outputs, caches, virtual environments, and model weights while retaining directory marker files.

- [ ] **Step 2: Create an executable EDA notebook**

The notebook imports project utilities after adding the project root to `sys.path`, loads configuration, validates annotations, plots class balance, box-area distribution, image-size distribution, per-image box counts, source-sequence counts, and displays representative positive/negative images.

- [ ] **Step 3: Write README with exact commands**

README documents Windows/Linux setup, data layout, editable configuration, `python train.py --config configs/config.yaml`, individual stages, resume behavior, evaluation, directory/single-image inference, strict JSON output, visualization, TensorRT export guidance, reproducibility, and troubleshooting.

- [ ] **Step 4: Write presentation outline and technical report**

The presentation outline includes every requested section and marks model-dependent numerical tables as pending measured experiments. The 3000-5000 Chinese-character report includes abstract, introduction, methods, experiment design, analysis, deployment, conclusion, and traceable references without inventing performance numbers.

- [ ] **Step 5: Validate documentation consistency and commit**

Run: `rg -n "python train.py|python src/eval.py|python src/inference.py|predictions.json" README.md 答辩PPT.md 技术报告.md`
Expected: commands and filenames appear consistently.

Commit: `git commit -am "docs: add usage presentation and technical report"` after adding new files.

### Task 8: Full Verification and Real-Data Preparation Smoke Test

**Files:**
- Modify only files implicated by failing verification.

- [ ] **Step 1: Run complete tests**

Run: `pytest -q`
Expected: zero failures and zero errors.

- [ ] **Step 2: Compile all Python sources**

Run: `python -m compileall -q src train.py tests`
Expected: exit code 0.

- [ ] **Step 3: Run CLI smoke tests**

Run: `python train.py --help`

Run: `python src/eval.py --help`

Run: `python src/inference.py --help`

Run: `python src/visualize.py --help`

Expected: every command exits 0.

- [ ] **Step 4: Run real-data metadata preparation**

Run the Task 2 real-data command using the supplied D-drive dataset paths. Confirm the summary contains exactly 1100 images, 864 positive, 236 negative, 1445 boxes, zero consistency errors, disjoint split filenames, and no writes under the original dataset directory.

- [ ] **Step 5: Audit requirements against the design**

Check every design completion criterion, inspect `git diff --check`, inspect `git status --short`, and search for `TODO`, `TBD`, placeholder metrics, hard-coded private dataset paths in executable defaults, and accidental model files.

- [ ] **Step 6: Request code review and resolve findings**

Review the implementation against this plan and the design document. Fix all Critical and Important findings with a new failing test before changing behavior.

- [ ] **Step 7: Final verification commit**

Repeat Steps 1-5 after review fixes. Commit only after all fresh checks succeed with message `test: verify complete fire detection project`.
