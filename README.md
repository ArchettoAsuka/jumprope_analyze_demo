# 基于跳绳骨架的运动能力评估模型

从 **1 分钟跳绳 3D 骨架序列** 预测学生体测成绩（肺活量、50 米跑、立定跳远等）。

## 项目概述

```
跳绳 60s 视频 → MediaPipe 3D 骨架 (33 关节点) → 深度学习模型 → 体测成绩预测
                                                      ↓
                                              可解释性分析:
                                              - 哪些身体部位重要?
                                              - 哪个时间段关键?
                                              - 耐力/爆发力/协调性解耦
```

**核心思路**: 跳绳是一项全身协调运动，其骨架时序模式隐含了耐力、爆发力、协调性等运动能力信息。通过解耦时空注意力 + 自适应门控 + 生理先验约束，从小样本中学习 robust 的体能预测模型。

## 项目结构

```
project_root/
├── data/
│   ├── raw/                     # 原始 ndjson 骨架文件 + 体测 CSV
│   ├── processed/               # 预处理后 .npy 标准化骨架序列
│   └── splits/                  # 按学生 ID 划分的 train/val/test 索引
├── configs/                     # 各阶段 YAML 配置文件
│   ├── baseline.yaml            # 阶段一: 基线
│   ├── soft_prior.yaml          # 阶段二: 软先验
│   ├── adaptive_gate.yaml       # 阶段三: 自适应门控
│   └── fused.yaml               # 阶段四: 融合
├── src/
│   ├── data/
│   │   ├── dataset.py           # PyTorch Dataset (JumpRopeDataset)
│   │   └── preprocessing.py     # 骨架归一化、插值、关键点筛选
│   ├── models/
│   │   ├── encoder.py           # DSTA-inspired 时空编码器
│   │   ├── regressor.py         # PAVE-Net 风格多任务回归头
│   │   ├── soft_prior.py        # 解耦头 + 伪标签计算 + 相关性正则
│   │   ├── gate_module.py       # LeAP-inspired 自适应门控
│   │   └── fused_model.py       # 融合模型 + 组合损失
│   └── training/
│       ├── trainer.py           # 通用训练循环 (AMP/EarlyStop/CosineWarmup)
│       ├── losses.py            # 多任务 MSE + 软先验组合损失
│       └── metrics.py           # MAE/RMSE/Pearson R/Kendall τ
├── scripts/
│   ├── preprocess_data.py       # Step 0: 数据预处理与划分
│   ├── train_baseline.py        # Step 1: 训练基线模型
│   ├── train_soft_prior.py      # Step 2: 训练软先验模型
│   ├── train_adaptive_gate.py   # Step 3: 训练自适应门控模型
│   ├── train_fused.py           # Step 4: 训练融合模型
│   ├── compare_results.py       # 各阶段结果对比 (表格)
│   └── analyze_results.py       # 综合分析 (图表 + 表格)
├── CLAUDE.md                    # Agent 开发指南 (架构细节 & 参考文献)
├── structure.md                 # 完整技术设计文档
└── README.md                    # 本文件
```

## 快速开始

### 1. 环境准备

```bash
# 创建 conda 环境
conda create -n jump_analyze python=3.9 -y
conda activate jump_analyze

# 安装依赖
pip install -r requirements.txt

# PyTorch (根据 CUDA 版本选择)
# CUDA 12.x:
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 2. 数据预处理

```bash
python scripts/preprocess_data.py
```

处理流程:
1. 去除面部关键点 (33→22 个运动相关关节)
2. 骨盆居中 + 身高归一化
3. 线性插值到 1800 帧 (30fps × 60s)
4. 按学生 ID 划分 train/val/test (无交叉)

输出: `data/processed/*.npy` + `data/processed/metadata.csv` + `data/splits/*.json`

### 3. 训练模型

```bash
# 阶段一: 基线 (纯数据驱动, ~30s)
python scripts/train_baseline.py

# 阶段二: 软先验 (解耦 + 伪标签 + 相关性正则, ~40s)
python scripts/train_soft_prior.py

# 阶段三: 自适应门控 (LeAP-inspired 特征选择, ~50s)
python scripts/train_adaptive_gate.py

# 阶段四: 融合 (组合全部模块, ~60s)
python scripts/train_fused.py
```

### 4. 分析结果

```bash
# 自动查找最新检查点并生成对比图表
python scripts/analyze_results.py

# 手动指定检查点
python scripts/analyze_results.py \
    --baseline outputs/baseline_xxx/best_model.pt \
    --soft_prior outputs/soft_prior_xxx/best_model.pt \
    --gate outputs/adaptive_gate_xxx/best_model.pt \
    --fused outputs/fused_xxx/best_model.pt

# 生成 Markdown 对比表格
python scripts/compare_results.py \
    --baseline outputs/baseline_xxx/best_model.pt \
    --fused outputs/fused_xxx/best_model.pt
```

输出: `outputs/analysis/` 下的 PNG 图表 + Markdown 表格 + JSON 数据。

> ***⚠️ <font color=BB3300>注意: 当前测试集仅 6 人（4女2男），指标噪音极大（单样本可翻转 R 值正负）。1000m跑和引体向上仅 1 个男生测试样本。等后续几个月收集更多数据后，结论才有统计意义。代码基础设施已完备，新增数据只需重新跑 preprocess_data.py + 四个训练脚本。</font>***

## 四阶段研发路线

| 阶段 | 模型 | 关键模块 | 说明 |
|------|------|----------|------|
| 1 | **基线** | BaseEncoder + MultiTaskRegressor | 纯数据驱动，建立性能基准 |
| 2 | **软先验** | + DecouplingHead + PseudoLabels | 引入生理知识约束 (耐力/爆发力/协调解耦) |
| 3 | **自适应门控** | + AdaptiveGateModule | 自动识别重要时空片段 (LeAP-inspired) |
| 4 | **融合** | 组合以上全部 | 门控 + 解耦 + 全部正则化 |

### 模型架构

```
骨架序列 (B, 1800, 22, 3)
    │
    ▼
Strided Temporal Downsample (×6 stride)    ← T: 1800 → 300
    │
    ├──► Temporal TCN (per-joint) ──────────┐
    │    GLU-gated dilated Conv1d            │
    │                                        ├──► Fusion → Pool ──┐
    └──► Spatial GCN (per-frame) ───────────┘                    │
         GraphConv on skeleton adjacency                           │
                                                                  ▼
                                              ┌──── z (256-dim) ────────────┐
                                              │    │              │          │
                                              ▼    ▼              ▼          ▼
                                         [Gate Module]   [DecouplingHead]   [Regressor]
                                    (Stage 3/4 only)  (Stage 2/4 only)    8 predictions
                                        18 groups     endurance/explosive   per sample
                                        → gate values    /coordination
```

### 模型规格

| 阶段 | 参数量 | B=8 Forward | 显存 (B=8) |
|------|--------|-------------|------------|
| 1. Baseline | 369K | 6.7ms | 1.09GB |
| 2. SoftPrior | 452K | 8.2ms | 1.07GB |
| 3. Gate | 456K | 19.4ms | 1.05GB |
| 4. Fused | 538K | ~22ms | ~1.1GB |

## 数据格式

### 输入: NDJSON 骨架文件

```json
{"t": 402570.5, "frameIndex": 0, "landmarks": [
    {"x": 0.697, "y": 0.298, "z": -0.270},  // 关键点 0 (鼻子)
    {"x": 0.699, "y": 0.289, "z": -0.222},  // 关键点 1
    ...
    {"x": 0.285, "y": 0.798, "z": -0.049}   // 关键点 32 (右脚尖)
]}
```

- 33 个 MediaPipe Pose 关键点 (0-10 面部, 11-32 身体)
- 每帧一行，约 2200-2800 帧 (60 秒)
- 按学生 ID 分目录存放

### 体测标签 CSV

| 字段 | 说明 |
|------|------|
| 学籍号 | 学生唯一标识 |
| 性别 | 男/女 |
| 身高/体重 | 用于归一化 |
| 肺活量 | 肺活量 (ml) |
| 50米跑 | 短跑 (秒) |
| 立定跳远 | 跳远 (cm) |
| 坐位体前屈 | 柔韧性 (cm) |
| 800米跑 | 长跑 — 仅女生 |
| 1000米跑 | 长跑 — 仅男生 |
| 仰卧起坐 | 腹肌耐力 — 仅女生 |
| 引体向上 | 上肢力量 — 仅男生 |

### 预处理后

- 骨架: `(1800, 22, 3)` float32 `.npy`，骨盆居中、身高归一化
- 标签: Z-score 标准化 (训练集统计量)
- 划分: 按学生 ID 分组 (同一学生所有记录在同一集合)

## 参考文献

本项目设计受到以下工作的启发：

- **DSTA** (Decoupled Space-Time Aggregation, arXiv 2403.19926v2) — 解耦时空注意力
- **PAVE-Net** (Pose-Aware Video Transformer, arXiv 2511.13208v2) — 多任务回归头设计
- **LeAP** (Learnable Adaptive Permutation, arXiv 2606.01111v2) — 自适应门控机制
- **TAR-ViTPose** (Temporal Aggregate-and-Restore, arXiv 2603.05929v1) — 时序模块插入模式

详见 `CLAUDE.md` 中的详细参考笔记。

## 编程约定

- 所有模型继承 `nn.Module`，`forward()` 返回 `(pred_dict, aux_dict)`
- 配置通过 YAML 管理，不硬编码超参
- 数据划分 **按学生 ID** (group-level)，非按样本
- 所有随机种子可固定确保可复现性
- 数据增强仅训练时启用

## License

Research project — internal use.
