# 监控场景火情识别算法

本项目用于"第二届浙江省大学生人工智能竞赛"算法挑战赛（一）。系统以 YOLOv8 火焰检测器为基础，增加 EfficientNet-B0 图像级辅助分支，并通过**三层防线推理系统**消除夕阳/晚霞等暖色调误报。最终提交文件严格为"图像文件名 -> 0/1"的 JSON 对象。

## 1. 方法概览

- **第 1 层 — HSV 全局色彩分析**：统计全图暖色占比，对夕阳/晚霞类图像施加分类器惩罚
- **第 2 层 — 12 维 LR 融合**：Logistic Regression 融合检测框空间特征 + 分类器概率 + 暖色占比；含分类器覆盖规则（p_cls_raw > 0.85 时信任分类器）
- **第 3 层 — 逐框物理校验**：饱和度分层、亮度梯度、边缘复杂度、高光占比；全局兜底（无框通过 → 0）
- **检测分支**：`yolov8s.pt` COCO 预训练权重微调，负责火焰定位和小目标特征学习
- **图像分支**：EfficientNet-B0 ImageNet 预训练权重微调，使用带类别权重的 Focal Loss
- **难负例训练**：49 张真实夕阳照片加入训练集（共 1149 张），打破"暖色=火"的颜色捷径
- **防泄漏**：整序列优先划分，相邻帧不跨集合

### 主要指标

| 指标 | 数值 |
|---|---|
| 验证集 F1 | **0.962** |
| 验证集 Precision | **0.927** |
| 验证集 Recall | **1.000** |
| 验证集 FP | 14（原方案 23，↓39%） |
| 验证集 TN | 44（原方案 11，↑4倍） |
| 验证集 FN | 0 |

## 2. 项目结构

```text
fire_detection_project/
├── configs/
│   ├── config.yaml              # 路径与超参数
│   └── infer_config.yaml        # 三层防线推理阈值
├── data/
│   ├── images/                  # 1149 张训练图（含 49 张夕阳难负例）
│   ├── hard_negatives/          # 难负例暂存区
│   ├── train_coco.json          # COCO 目标检测标注
│   ├── train_image.json         # 图像级 0/1 标签
│   └── test/images/             # 测试图片
├── src/
│   ├── train.py                 # 分阶段训练编排
│   ├── eval.py                  # 检测与图像级评估
│   ├── inference.py             # 三层防线推理 + 提交 JSON
│   ├── visualize.py             # 检测框可视化
│   ├── models/
│   │   ├── classifier.py        # EfficientNet-B0 + Focal Loss
│   │   └── fusion.py            # 12 维 LR 融合 + 校准
│   └── utils/
│       ├── box_features.py      # YOLO 框 → 8 维空间特征
│       ├── color_analysis.py    # 第 1 层：HSV 暖色分析
│       ├── physical_verify.py   # 第 3 层：火焰物理校验
│       ├── add_hard_negatives.py# 难负例集成工具
│       ├── config.py            # YAML 配置加载
│       ├── data.py              # COCO 转换、序列划分
│       ├── metrics.py           # 图像级指标
│       └── reproducibility.py   # 种子固定
├── tests/                        # 58 个 CPU 单元测试
├── train.py                      # 根目录兼容入口
├── requirements.txt
├── 技术报告.md
├── 答辩PPT.md
├── 项目结构.md
└── README.md
```

## 3. 环境配置

建议使用 Python 3.10 或 3.11。先根据 CUDA 版本从 [PyTorch 官网](https://pytorch.org/get-started/locally/)安装 PyTorch，再安装项目依赖。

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

默认目录结构：

```text
data/
├── images/          # 训练图片
├── train_coco.json  # COCO 标注
├── train_image.json # 图像级标签 {"文件名": 0/1}
└── test/
    └── images/      # 测试图片
```

### 添加难负例（可选）

将夕阳/晚霞等易误报图片放入 `data/hard_negatives/`，然后：

```bash
# 预览
python -m src.utils.add_hard_negatives --source data/hard_negatives/ --dry-run

# 正式集成
python -m src.utils.add_hard_negatives --source data/hard_negatives/
```

### 生成训练数据

```bash
# 只校验不写文件
python train.py --stage prepare --dry-run

# 正式生成
python train.py --stage prepare
```

生成内容位于 `data/processed/`。原始数据目录不会被修改。

## 5. 训练

完整流程：数据准备、检测训练、分类训练、LR 融合校准。

```bash
python train.py --stage all --lr-fusion
```

分阶段运行：

```bash
python train.py --stage detector
python train.py --stage classifier
python train.py --stage calibrate --lr-fusion
```

常用覆盖：

```bash
python train.py --stage all --lr-fusion --device 0 --detector-epochs 150 --batch 16 --imgsz 960
```

## 6. 评估

```bash
# 完整评估
python src/eval.py --output-dir outputs/evaluation

# 只算图像级指标
python src/eval.py --skip-detection-metrics
```

输出：`metrics.json`、`per_image_predictions.csv`、`confusion_matrix.png`、`precision_recall_curve.png`

## 7. 推理与提交

```bash
# 批量推理
python src/inference.py --input data/test/images --output outputs/predictions.json

# 单张推理
python src/inference.py --input path/to/image.jpg --output outputs/single.json

# 跳过第 3 层物理校验（快速模式）
python src/inference.py --input data/test/images --no-layer3
```

推理自动使用三层防线（L1 HSV + L2 LR + L3 物理校验）。阈值配置见 `configs/infer_config.yaml`。

校验提交格式：

```bash
python -c "import json; p=json.load(open('outputs/predictions.json', encoding='utf-8')); assert all(type(v) is int and v in (0,1) for v in p.values()); print(len(p))"
```

## 8. 可视化

```bash
python src/visualize.py --input data/test/images --output-dir outputs/vis --max-images 50
```

## 9. 测试

```bash
python -m pytest -q
python -m compileall -q src train.py tests
```

## 10. 推理阈值调优

所有三层防线参数集中在 `configs/infer_config.yaml`：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `layer1_hsv.suspect_warm_ratio` | 0.40 | 晚霞嫌疑的暖色占比阈值 |
| `layer1_hsv.scale` | 0.5 | HSV 分析缩放比例（提速） |
| `layer2_lr.box_conf_threshold` | 0.05 | 有效检测框最低置信度 |
| `layer2_lr.C` | 1.0 | LR 正则化强度 |
| `layer3_physical.sat_layering_threshold` | 0.25 | 饱和度分层阈值 |
| `layer3_physical.brightness_gradient_threshold` | 0.30 | 亮度梯度阈值 |
| `layer3_physical.edge_complexity_threshold` | 0.20 | 边缘复杂度阈值 |
| `layer3_physical.highlight_ratio_min/max` | 0.03/0.50 | 高光占比区间 |
| `layer3_physical.min_checks_passed` | 2 | 单框最少通过规则数 |

## 11. 部署建议

```bash
# 导出 ONNX/TensorRT
yolo export model=runs/detect/yolo_fire/weights/best.pt format=onnx imgsz=640 dynamic=True
yolo export model=runs/detect/yolo_fire/weights/best.pt format=engine imgsz=640 half=True
```

部署时应同时导出分类分支，并在服务中复现 L1 HSV 分析 + L2 LR 融合 + L3 物理校验。建议先在目标 GPU 上测量 P50/P95 延迟。

## 12. 常见问题

### 夕阳误报

确认 `configs/infer_config.yaml` 中 `layer1_hsv` 阈值正确。大多数夕阳会被 L1 惩罚 + L2 LR 正确拦截。

### 大面积火焰被误杀

系统内置分类器覆盖规则：p_cls_raw > 0.85 且有检测框时，自动提升置信度至 0.55 以上。如仍有问题，检查 LR 是否已用 `--lr-fusion` 重新校准。

### 难负例集成后训练效果不佳

确认难负例命名符合 `hardneg_xxx_NNN.jpg` 格式。不同前缀被视为不同序列，有助于划分算法灵活分配。

### Windows 多进程报错

项目入口已包含 `if __name__ == "__main__"`。若仍有问题，将分类器 `workers` 暂设为 `0`。
