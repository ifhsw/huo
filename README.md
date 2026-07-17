# 监控场景火情识别算法

本项目用于“第二届浙江省大学生人工智能竞赛”算法挑战赛（一）。系统以 YOLOv8 火焰检测器为基础，增加 EfficientNet-B0 图像级辅助分支，并在验证集上校准两者的融合权重与二分类阈值。最终提交文件严格为“图像文件名 -> 0/1”的 JSON 对象。

## 1. 方法概览

- **检测分支**：`yolov8s.pt` COCO 预训练权重微调，负责火焰定位和小目标特征学习。
- **图像分支**：EfficientNet-B0 ImageNet 预训练权重微调，使用带类别权重的 Focal Loss。
- **数据增强**：检测分支启用 Mosaic、MixUp、HSV、缩放和平移；分类分支启用随机裁剪、颜色抖动、自动对比度和轻度仿射。
- **防止泄漏**：根据文件名识别连续帧来源；来源较少时整序列留出，来源较多时才使用连续时间块。
- **融合决策**：在 logit 空间融合检测最高置信度和分类概率，验证集搜索融合权重 `alpha` 与阈值。
- **主要指标**：图像级 Precision、Recall；同时输出 F1、Accuracy、混淆矩阵、PR 曲线和检测 mAP。

已核验训练数据包含 1100 张图像，其中 864 张有火、236 张无火，共 1445 个火焰框；1032 个框面积不足整图 1%。

## 2. 项目结构

```text
fire_detection_project/
├── configs/config.yaml              # 路径与超参数
├── notebooks/data_exploration.ipynb # 数据探索
├── src/
│   ├── train.py                     # 分阶段训练编排
│   ├── eval.py                      # 检测与图像级评估
│   ├── inference.py                 # 推理和提交 JSON
│   ├── visualize.py                 # 检测框可视化
│   ├── models/                      # 分类器、Focal Loss、融合校准
│   └── utils/                       # 配置、数据、指标、绘图
├── tests/                            # CPU 单元测试与 CLI 烟雾测试
├── train.py                          # 根目录兼容入口
├── requirements.txt
├── 答辩PPT.md
└── 技术报告.md
```

## 3. 环境配置

建议使用 Python 3.10 或 3.11。先根据 CUDA 版本从 [PyTorch 官网](https://pytorch.org/get-started/locally/)安装 PyTorch，再安装项目依赖；这样可避免 `pip` 误装不匹配的 CUDA 包。

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

检查 GPU：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 4. 数据准备

默认目录结构如下：

```text
data/
├── train/
│   ├── images/
│   └── annotations/
│       ├── train_coco.json
│       └── train_image.json
└── test/
    └── images/
```

`train_image.json` 和最终提交文件均为：

```json
{
  "xxx1.jpg": 0,
  "xxx2.jpg": 1
}
```

其中 `0` 表示无火，`1` 表示存在火情。项目会检查它与 COCO 中“该图是否有框”完全一致。

若数据不在默认路径，可修改 `configs/config.yaml`，也可从命令行覆盖：

```powershell
python train.py --stage prepare --dry-run `
  --train-images "D:\2026年人工智能\算法1数据\train\images" `
  --train-coco "D:\2026年人工智能\算法1数据\train\train_coco.json" `
  --train-image-labels "D:\2026年人工智能\算法1数据\train\train_image.json"
```

只校验和划分、不复制图片：

```bash
python train.py --config configs/config.yaml --stage prepare --dry-run
```

生成训练数据：

```bash
python train.py --config configs/config.yaml --stage prepare
```

生成内容位于 `data/processed/`。程序优先创建硬链接；源数据与项目跨磁盘时自动复制。原始数据目录不会被修改。划分清单固定写入 `split_manifest.json`，后续训练和评估共用同一划分。

## 5. 训练

完整流程：数据准备、检测训练、分类训练、融合校准。

```bash
python train.py --config configs/config.yaml
```

分阶段运行：

```bash
python train.py --config configs/config.yaml --stage detector
python train.py --config configs/config.yaml --stage classifier
python train.py --config configs/config.yaml --stage calibrate
```

常用命令行覆盖：

```bash
python train.py --stage all --device 0 --detector-epochs 150 --classifier-epochs 60 --batch 16 --imgsz 960
```

火焰框中小目标较多，显存允许时建议比较 `imgsz=640`、`960`、`1280`。不要直接以训练损失选择尺寸，应比较验证集图像级 Precision/Recall、mAP 和推理速度。

断点续训：

```bash
python train.py --stage detector --resume
python train.py --stage classifier --resume
```

检测日志保存在 `runs/detect/yolo_fire/`，分类日志保存在 `runs/classify/image_fire/`，校准结果保存在 `runs/calibration/calibration.json`。Ultralytics 会保存 `best.pt`、`last.pt`、损失曲线、mAP 曲线和验证可视化。

### 类别不平衡

本数据正样本多于负样本。分类分支根据训练划分计算 `negatives / positives` 作为正类权重，并限制在 `[0.25, 4.0]`，再结合 Focal Loss 抑制易样本主导。检测分支保留 Ultralytics 原生损失，避免修改内部 Trainer 造成版本耦合。

## 6. 验证

完整评估：

```bash
python src/eval.py --config configs/config.yaml --output-dir outputs/evaluation
```

只计算图像级指标，跳过较慢的检测 mAP：

```bash
python src/eval.py --skip-detection-metrics
```

输出包括：

- `outputs/evaluation/metrics.json`：检测、分类、融合指标；
- `per_image_predictions.csv`：逐图概率、标签和预测；
- `confusion_matrix.png`：图像级混淆矩阵；
- `precision_recall_curve.png`：图像级 PR 曲线；
- `runs/eval/detector/`：Ultralytics 框级验证结果。

默认校准目标是最大化 F1。若比赛更看重“不漏报”，可在配置中设置：

```yaml
calibration:
  objective: precision_at_recall
  minimum_recall: 0.95
```

此时程序会在 Recall 不低于 0.95 的候选中最大化 Precision。

## 7. 测试集推理与提交

对配置中的测试目录推理：

```bash
python src/inference.py --config configs/config.yaml
```

指定目录和输出文件：

```bash
python src/inference.py --input data/test/images --output outputs/predictions.json
```

单张图像：

```bash
python src/inference.py --input path/to/image.jpg --output outputs/single_prediction.json
```

最终 `predictions.json` 只包含排序后的文件名和整数 0/1，不包含概率、框或元数据。请在提交前检查：

```bash
python -c "import json; p=json.load(open('outputs/predictions.json', encoding='utf-8')); assert p and all(type(k) is str and type(v) is int and v in (0,1) for k,v in p.items()); print(len(p))"
```

## 8. 可视化

```bash
python src/visualize.py --input data/test/images --output-dir outputs/visualizations --max-images 50
```

每张结果图会显示检测框、最高检测概率、分类概率、融合概率和最终标签。该脚本不会改变提交 JSON。

## 9. Notebook

```bash
jupyter notebook notebooks/data_exploration.ipynb
```

Notebook 复用 `src.utils` 的解析逻辑，展示类别比例、图像尺寸、框面积占比、每图框数、序列来源和样本框。

## 10. 测试与代码检查

```bash
python -m pytest -q
python -m compileall -q src train.py tests
```

模型测试需要已安装 `torch` 和 `torchvision`；未安装时该组测试会明确显示 `skipped`，其他数据、指标、融合、提交和 CLI 测试仍会执行。

## 11. 部署建议

检测模型可导出 ONNX 或 TensorRT：

```bash
yolo export model=runs/detect/yolo_fire/weights/best.pt format=onnx imgsz=640 dynamic=True
yolo export model=runs/detect/yolo_fire/weights/best.pt format=engine imgsz=640 half=True
```

实际部署应同时导出分类分支，并在 C++/Python 服务中复现图像归一化、logit 融合和校准阈值。建议先在目标 GPU 上测量 P50/P95 延迟，再决定是否使用 `yolov8n`、FP16、INT8 或帧间隔采样。TensorRT INT8 必须使用具有代表性的监控画面做校准。

## 12. 常见问题

### 找不到 `best.pt`

先检查是否完成对应训练阶段，并确认 `configs/config.yaml` 中三个推理路径与实际 `runs/` 目录一致。

### Windows 多进程报错

项目入口已包含 `if __name__ == "__main__"`。若 Notebook 中仍出现问题，可将分类器 `workers` 暂设为 `0`。

### 预训练权重无法下载

联网环境首次运行会下载 `yolov8s.pt` 和 EfficientNet-B0 权重。离线时将权重放到本地并修改配置；分类器也可设置 `pretrained: false`，但通常会降低小数据集效果。

### Precision 高但 Recall 低

降低校准阈值，或改用 `precision_at_recall` 目标；同时检查小火苗和阴燃场景是否被分配到验证集，增加输入尺寸并适度提高检测召回。

### 验证指标异常偏高

不要改为普通随机逐图划分。当前 5 个来源序列采用整序列留出，训练/验证为 831/269，直接相邻帧不会跨集合。验证集正样本比例与总体存在差异，但比相邻帧泄漏得到的虚高指标更可信。所有对比实验必须复用同一清单。
