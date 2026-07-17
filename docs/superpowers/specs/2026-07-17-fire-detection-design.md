# 监控场景火情识别项目设计

## 1. 目标与范围

本项目面向“第二届浙江省大学生人工智能竞赛”算法挑战赛（一），交付一个可直接运行的 Python 工程。工程使用 COCO 目标检测标注和图像级二分类标注完成训练、验证、推理、可视化与竞赛提交，并提供答辩大纲和技术报告。

最终提交文件严格使用如下结构，键为测试图像文件名，值为整数标签：

```json
{
  "xxx1.jpg": 0,
  "xxx2.jpg": 1
}
```

核心评估指标为图像级 Precision 和 Recall。工程同时报告 F1、混淆矩阵、检测 mAP50、mAP50-95 和框级 Recall，便于诊断模型。

## 2. 已确认的数据事实

- `train_image.json` 是包含 1100 个条目的 JSON 对象，结构为 `文件名 -> 0/1`。
- 正样本 864 张，负样本 236 张，正样本占 78.55%。
- `train_coco.json` 包含 1100 张图像、1445 个标注框和一个 `fire` 类别。
- COCO 中是否存在标注框与 1100 个图像级标签完全一致。
- 1445 个标注框中有 1032 个面积不足整图的 1%，小目标检测是主要难点。
- 文件名可归并为 5 个主要连续序列。直接随机划分会把相邻帧同时放入训练集和验证集，造成数据泄漏。

## 3. 方案选择

采用“双分支训练、验证集校准、后融合推理”方案：

1. 检测分支使用 Ultralytics YOLOv8，从 COCO 预训练权重微调，学习火焰位置与检测置信度。
2. 图像级辅助分支使用 torchvision EfficientNet-B0，从 ImageNet 权重微调，直接学习是否存在火情。
3. 验证阶段将检测分支的最高框置信度与分类分支概率做加权 logit 融合，并搜索融合权重与决策阈值。
4. 推理阶段使用保存的校准参数输出最终 0/1 标签。

该方案保留 YOLO 的定位能力，同时稳定利用图像级标签。相比修改 Ultralytics 内部网络结构增加共享分类头，此方案对库版本更稳健、模块更易测试，也更适合 1100 张规模的数据集。

## 4. 项目结构与职责

```text
fire_detection_project/
├── configs/
│   └── config.yaml
├── notebooks/
│   └── data_exploration.ipynb
├── train.py
├── src/
│   ├── train.py
│   ├── eval.py
│   ├── inference.py
│   ├── visualize.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classifier.py
│   │   └── fusion.py
│   └── utils/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── metrics.py
│       ├── reproducibility.py
│       └── visualization.py
├── tests/
├── requirements.txt
├── README.md
├── 答辩PPT.md
└── 技术报告.md
```

根目录 `train.py` 是轻量兼容入口，转发到 `src.train.main`，因此用户要求的 `python train.py --config configs/config.yaml` 可直接运行。评估和推理入口使用 `python src/eval.py ...` 与 `python src/inference.py ...`，所有路径均相对项目根目录解析。

## 5. 数据准备与划分

### 5.1 输入验证

数据准备阶段检查：

- 两个 JSON 文件存在且可解析；
- `train_image.json` 的值只能为整数 0 或 1；
- COCO 图像文件名与图像级标签键完全一致；
- COCO `image_id`、类别和边界框引用有效；
- 边界框被裁剪到图像边界，宽高非正的框会被拒绝并报告；
- 所有图像文件存在且可读取。

验证失败时抛出包含文件名和问题原因的异常，不静默跳过训练样本。

### 5.2 防泄漏划分

从文件名去除扩展名和末尾连续数字，得到基础序列名。来源序列较少时整条序列作为不可拆分 group，保证直接相邻帧不跨集合；来源较多时再按末尾编号切成连续时间块。使用固定随机种子搜索验证 group 组合，兼顾验证规模和类别比例。当前真实数据采用整序列留出，训练/验证为 831/269。

若文件名无法提取末尾编号，则使用基础文件名的稳定哈希作为 group。划分结果保存为 `data/processed/split_manifest.json`，训练、验证、校准和复现实验都读取同一清单。

### 5.3 检测数据

将 COCO `xywh` 像素框转换为 YOLO 的归一化 `class x_center y_center width height`。负样本生成空 `.txt` 标签。训练集和验证集通过硬链接组织；硬链接不可用时回退到文件复制，确保 Windows 环境可运行。

### 5.4 分类数据

分类分支直接通过清单读取原图和 0/1 标签，不复制第二份图像。训练增强包含随机缩放裁剪、水平翻转、颜色抖动、随机自动对比度和轻度仿射；验证只做确定性缩放、中心裁剪和归一化。

## 6. 模型与训练

### 6.1 YOLOv8 检测分支

默认模型为 `yolov8s.pt`，可在配置中改为其他 Ultralytics 检测权重。训练参数包括：

- COCO 预训练权重微调；
- Mosaic、MixUp、HSV 亮度/饱和度变化、尺度和平移增强；
- 最后若干 epoch 关闭 Mosaic；
- cosine 学习率调度；
- `patience` 早停；
- 自动保存 `best.pt` 和 `last.pt`；
- 输出到 `runs/detect/<run_name>`，保留 CSV、曲线和验证图。

### 6.2 图像级辅助分支

默认使用 EfficientNet-B0，最后分类层输出一个 logit。使用带 `pos_weight` 的二元 Focal Loss；权重根据训练划分统计并限制在合理范围，避免正样本占多数时产生反向失衡。优化器使用 AdamW，学习率调度使用 cosine annealing，验证 F1 无改善时早停。

每个 epoch 写入 `runs/classify/<run_name>/metrics.csv`，保存损失、Precision、Recall、F1、学习率和最佳检查点 `best.pt`。TensorBoard 可选启用。

### 6.3 训练入口

`train.py` 默认依次执行数据准备、检测训练、分类训练和融合校准，也支持 `--stage prepare|detector|classifier|calibrate|all` 单独运行。命令行参数可覆盖配置中的设备、epoch、batch size、图像尺寸和随机种子。

## 7. 融合与阈值校准

对每张验证图像定义：

- `p_det`：检测分支输出的最高 `fire` 框置信度，无检测框时为 0；
- `p_cls`：分类分支 sigmoid 概率；
- `p_fused = sigmoid(alpha * logit(p_det) + (1-alpha) * logit(p_cls))`。

对 `alpha` 和最终阈值进行确定性网格搜索。默认目标为最大 F1；配置可切换为“在 Recall 不低于指定值时最大化 Precision”，以适应竞赛侧重。并列时依次选择 Recall 更高、Precision 更高、阈值更接近 0.5 的组合。

最佳参数、完整指标和 PR 曲线数据保存到 `runs/calibration/calibration.json`，推理脚本必须读取该文件，除非用户显式传入覆盖值。

## 8. 验证与推理

`eval.py` 完成两类评估：

- 调用 Ultralytics 验证接口报告 mAP50、mAP50-95 和框级 Precision/Recall；
- 基于图像级真实标签报告 detector-only、classifier-only 和 fused 三组 Precision、Recall、F1、Accuracy、TP、FP、TN、FN。

`inference.py` 接受单张图像或目录：

- 目录模式只扫描配置允许的图像扩展名并按文件名排序；
- 加载检测、分类和校准检查点；
- 以临时文件写入后原子替换目标文件；
- 输出只包含 `文件名: 0/1`，不附加概率或其他字段；
- 单图模式可在终端打印概率明细，但 JSON 格式保持不变。

缺失权重、空目录、重复文件名、损坏图像和校准文件字段错误都会产生明确错误并返回非零退出码。

## 9. 可视化与 Notebook

`visualize.py` 在图像上绘制检测框、检测置信度、分类概率、融合概率和最终标签，结果写入 `outputs/`。它支持限制图像数量，避免误处理整个测试集。

Notebook 包含可直接执行的数据探索：类别分布、图像尺寸、框面积比例、每图框数量、样本可视化和序列来源统计。Notebook 不承担训练核心逻辑，而是调用 `src.utils` 中的公共函数。

## 10. 配置与可复现性

`configs/config.yaml` 集中保存数据路径、模型、训练参数、增强参数、校准策略和输出目录。相对路径均按项目根目录解析；Windows 绝对路径也可直接使用。

训练固定 Python、NumPy 和 PyTorch 随机种子，并记录最终解析后的配置、软件版本、设备信息和数据清单哈希。CUDA 非确定性算子在 README 中明确说明。

## 11. 测试策略

采用测试驱动实现，重点覆盖无需 GPU 的确定性逻辑：

- 图像级 JSON 读取和非法标签拒绝；
- COCO 与图像级标签一致性检查；
- COCO 到 YOLO 框转换、边界裁剪和空负样本；
- 序列名解析、整序列优先划分、重复准备清理和复现性；
- Focal Loss 的基本数值行为；
- logit 融合的边界值和校准并列规则；
- Precision/Recall/F1 与混淆矩阵；
- 提交 JSON 的键、值类型、排序和无附加字段约束；
- 根目录训练入口及三个 `src` 入口脚本的 `--help` 烟雾测试。

不在自动化测试中下载大模型或启动完整训练。模型集成通过小型伪预测器和临时图像验证，README 提供真实 GPU 烟雾训练命令。

## 12. 文档交付

README 说明环境安装、目录结构、数据放置、配置修改、训练、断点续训、评估、推理、可视化、输出格式和常见问题。

`答辩PPT.md` 覆盖赛题分析、增强、模型选择、训练、实验结果表格模板、消融、创新点、部署与展望。没有实际训练结果的数值位置必须明确标注为“待实测”，不得虚构指标。

`技术报告.md` 约 3000-5000 字，包含摘要、引言、方法、实验设计、结果分析、部署、结论和参考文献。数据统计可填写已验证的真实值，模型效果数据保持待实测状态并给出复现实验填表位置。

## 13. 完成标准

项目完成需满足：

1. 所有要求的源文件、配置、Notebook、README、答辩大纲和技术报告存在。
2. `pytest` 全部通过。
3. Python 源码可编译，三个主入口的 `--help` 可运行。
4. 使用真实 JSON 和图像目录可成功完成数据检查与划分，不修改原始数据。
5. 使用伪权重路径时能给出明确错误；具备有效权重时可输出严格的竞赛 JSON。
6. 文档中的命令、路径和配置字段与代码保持一致。
