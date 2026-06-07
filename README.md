# YOLOv5 Quantization Optimization

基于 YOLOv5 的轻量级实时目标检测算法优化与实现

## 项目概述

本项目以 YOLOv5 v7.0 为基础，围绕**模型轻量化**与**推理加速**展开系统性实验，涵盖网络结构改进、知识蒸馏、模型剪枝、INT8 量化等多个优化方向，最终实现了一个基于 PyQt5 的实时目标检测桌面应用。

### 核心工作

- **轻量化网络设计** — 引入 GhostC3、GhostConv、LeakyReLU 等模块替换标准 YOLOv5 组件，在保持检测精度的前提下显著降低参数量和计算量
- **知识蒸馏 (Knowledge Distillation)** — 以大模型 YOLOv5m 为教师网络，指导学生网络训练，提升轻量模型的检测精度
- **模型剪枝 (Pruning)** — 探索结构化剪枝方案，进一步压缩模型
- **INT8 量化** — 使用 ONNX Runtime 进行 INT8 量化推理，加速 CPU/GPU 部署
- **桌面应用部署** — 基于 PyQt5 构建图形化检测系统，集成训练好的轻量模型

## 项目结构

```
├── datasets/
│   ├── VOC/                              # PASCAL VOC 数据集 (已 gitignore)
│   └── MyOwn_NCEPU/                      # 自建小规模测试数据集
├── yolov5v70_code/                       # 主要开发目录 (YOLOv5 v7.0 定制版)
│   └── yolov5/
│       ├── models/
│       │   ├── improved_yolov5s/         # 自定义轻量化模型结构配置
│       │   └── hub/                      # 更多模型变体 (LeakyReLU, Transformer 等)
│       ├── utils/
│       │   └── loss_kd.py               # 自定义知识蒸馏损失函数
│       ├── train.py                      # 标准训练脚本
│       ├── train_kd.py                   # 知识蒸馏训练脚本
│       ├── benchmark_int8.py             # INT8 量化推理基准测试
│       └── weights/                      # 预训练权重 (已 gitignore)
├── kudos_yolov5_knowledge_distillation-master/  # 知识蒸馏参考实现
├── PyQt5-YOLOv5-yolov5_v6.1/            # PyQt5 桌面检测应用
├── yolov5_7.0weights/                    # v7.0 预训练权重
├── Test1 ~ Test82.ipynb                  # 实验记录 Notebook (按编号排列)
├── Detect_all_bechmarks.ipynb            # 综合基准测试
└── INT8_量化推理性能分析_论文草稿.md     # INT8 量化分析文档
```

## 实验记录

实验中按 **Test + 编号** 命名，涵盖了从基准训练到最终量化的完整流程：

| 编号 | 实验内容 | 说明 |
|------|---------|------|
| Test1 | YOLOv5 首次训练 | 环境搭建与基准训练 |
| Test2 | LiteDetect / GhostNet | 轻量检测 / GhostNet 骨干网络 |
| Test3 | 50 vs 100 轮对比 | 训练轮次对精度的影响 |
| Test4 | GhostC3 模块实验 | 含 50/100 轮、GhostC3+GhostConv、LeakyReLU 变体 |
| Test5 | 去除 SPPF 模块 | 简化 Neck 结构 |
| Test6 | Transformer 模块 | 注意力机制集成 |
| Test7 | LeakyReLU 激活函数 | 激活函数替换实验 |
| Test80 | 知识蒸馏 (KD) | 教师-学生蒸馏训练 |
| Test81 | 模型剪枝 | 结构化剪枝实验 |
| Test82 | INT8 量化 | ONNX Runtime INT8 量化推理 |

### 最佳学生模型

**Test4.2 (GhostC3 + LeakyReLU)**：
- 参数量: ~6.8M (YOLOv5m 教师网络为 20.9M)
- mAP@0.5: 0.78 (教师网络为 0.894)
- 相比 YOLOv5m 参数量减少约 **67%**

## 快速开始

### 环境要求

- Python >= 3.8
- PyTorch >= 1.7
- ONNX Runtime (用于 INT8 量化推理)

### 安装

```bash
# 克隆后进入主开发目录
cd yolov5v70_code/yolov5

# 安装依赖
pip install -r requirements.txt
```

### 训练

```bash
# 标准训练
python train.py --data VOC.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --batch-size 16

# 知识蒸馏训练
python train_kd.py --data VOC.yaml --cfg models/improved_yolov5s/yolov5s4.2_GhostC3LeakyReLU.yaml \
    --teacher_cfg models/yolov5m.yaml --teacher_weights yolov5m.pt
```

### INT8 量化推理

```bash
# INT8 量化基准测试
python benchmark_int8.py
```

### 桌面应用 (PyQt5)

```bash
cd PyQt5-YOLOv5-yolov5_v6.1/PyQt5-YOLOv5-yolov5_v6.1
python main.py
```

## 主要结果

| 模型 | 参数量 | mAP@0.5 | 说明 |
|------|-------|---------|------|
| YOLOv5m (Teacher) | 20.9M | 0.894 | 教师网络 |
| YOLOv5s | 7.2M | — | 基准小模型 |
| GhostC3 + LeakyReLU | ~6.8M | 0.78 | 最佳学生模型 |
| + 知识蒸馏 | — | — | 精度进一步提升 |
| + INT8 量化 | — | — | 推理速度大幅提升 |

## 参考文献

- [YOLOv5: Ultralytics](https://github.com/ultralytics/yolov5)
- [GhostNet: More Features from Cheap Operations](https://arxiv.org/abs/1911.11907)
- [Distilling Object Detectors with Fine-grained Feature Imitation](https://arxiv.org/abs/1906.00288)

## 作者

**Frank** — NCEPU (华北电力大学)

> 本仓库为毕业设计项目代码，仅供学习和研究参考。
