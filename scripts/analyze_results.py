#!/usr/bin/env python3
"""
Step 5: 综合分析脚本 — 对比四个阶段的结果

功能:
  1. 指标对比表格 (MAE/RMSE/Pearson R/Kendall τ)
  2. 训练损失曲线
  3. 预测 vs 真实值散点图
  4. 预测值相关性矩阵
  5. 门控值分析 (阶段三/四)
  6. 解耦子空间可视化 (阶段二/四)

输出: outputs/analysis/ 目录下的 PNG 图表和 results.json

用法:
    python scripts/analyze_results.py [--output_dir outputs/analysis]
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import JumpRopeDataset, collate_fn
from src.models.encoder import BaseEncoder
from src.models.regressor import MultiTaskRegressor, BaselineModel, DEFAULT_TASKS
from src.models.soft_prior import SoftPriorModel, DecouplingHead
from src.models.gate_module import GatedEncoder
from src.models.fused_model import FusedModel
from src.training.metrics import compute_metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 中文字体设置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 常量
# ============================================================

TASK_LABELS_CN = {
    "肺活量": "肺活量 (ml)",
    "50米跑": "50米跑 (s)",
    "立定跳远": "立定跳远 (cm)",
    "坐位体前屈": "坐位体前屈 (cm)",
    "800米跑": "800米跑 (s)",
    "1000米跑": "1000米跑 (s)",
    "仰卧起坐": "仰卧起坐 (次)",
    "引体向上": "引体向上 (次)",
}

TASK_COLORS = {
    "肺活量": "#2196F3", "50米跑": "#FF5722",
    "立定跳远": "#4CAF50", "坐位体前屈": "#9C27B0",
    "800米跑": "#FF9800", "1000米跑": "#795548",
    "仰卧起坐": "#00BCD4", "引体向上": "#E91E63",
}

STAGE_COLORS = {
    "1_baseline": "#607D8B",
    "2_soft_prior": "#2196F3",
    "3_gate": "#FF9800",
    "4_fused": "#E91E63",
}

STAGE_NAMES_CN = {
    "1_baseline": "阶段一: 基线",
    "2_soft_prior": "阶段二: 软先验",
    "3_gate": "阶段三: 自适应门控",
    "4_fused": "阶段四: 融合",
}


# ============================================================
# 数据加载
# ============================================================

def load_test_data(tasks: List[str] = None):
    """加载测试集数据。"""
    test_ds = JumpRopeDataset(
        split_file=str(PROJECT_ROOT / "data/splits/test.json"),
        metadata_path=str(PROJECT_ROOT / "data/processed/metadata.csv"),
        processed_dir=str(PROJECT_ROOT / "data/processed"),
        tasks=tasks or DEFAULT_TASKS,
        augment=False,
        normalize_labels=True,
    )
    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=8, shuffle=False, collate_fn=collate_fn,
    )
    # 计算全量预测和标签 (合并所有 batch)
    all_skel = []
    all_lab = {}
    for skel, labels, _ in loader:
        all_skel.append(skel)
        for t, v in labels.items():
            all_lab.setdefault(t, []).append(v)
    skeletons = torch.cat(all_skel, dim=0)
    merged_labels = {t: torch.cat(v, dim=0) for t, v in all_lab.items()}

    return skeletons, merged_labels, test_ds.get_label_stats()


def build_model_for_stage(stage: str, tasks: List[str], checkpoint: Dict):
    """根据阶段构建对应模型并加载权重。"""
    if stage == "baseline":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6,
                          num_temporal_layers=3, num_spatial_layers=2)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = BaselineModel(enc, reg)
    elif stage == "soft_prior":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6)
        dec = DecouplingHead(256, (85, 85, 86), 64)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = SoftPriorModel(enc, dec, reg)
    elif stage == "gate":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6)
        gated = GatedEncoder(enc, n_time_groups=6)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = BaselineModel(gated, reg)
    elif stage == "fused":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6)
        gated = GatedEncoder(enc, n_time_groups=6)
        dec = DecouplingHead(256, (85, 85, 86), 64)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = FusedModel(gated, dec, reg)
    else:
        raise ValueError(f"Unknown stage: {stage}")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def get_predictions(model, skeletons, device="cuda"):
    """获取模型在所有测试样本上的预测。"""
    model = model.to(device)
    model.eval()
    all_preds = {}
    # 分批处理 (6 个样本，batch_size=8 则 1 个 batch)
    batch_size = 8
    with torch.no_grad():
        for i in range(0, len(skeletons), batch_size):
            x = skeletons[i:i + batch_size].to(device)
            pred_dict, aux = model(x)
            for t, v in pred_dict.items():
                all_preds.setdefault(t, []).append(v.cpu().numpy())
    return {t: np.concatenate(v, axis=0) for t, v in all_preds.items()}, aux


# ============================================================
# 绘图函数
# ============================================================

def plot_loss_curves(histories: Dict[str, List], output_dir: str):
    """绘制各阶段训练/验证损失曲线。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (stage, hist) in enumerate(histories.items()):
        if idx >= 4:
            break
        ax = axes[idx]
        epochs = range(1, len(hist.get("train_loss", [])) + 1)
        ax.plot(epochs, hist.get("train_loss", []), label="Train", color="#2196F3", alpha=0.8)
        ax.plot(epochs, hist.get("val_loss", []), label="Val", color="#E91E63", alpha=0.8)
        # 标记最佳 epoch
        if hist.get("val_loss", []):
            best_idx = np.argmin(hist["val_loss"])
            best_val = hist["val_loss"][best_idx]
            ax.axvline(x=best_idx + 1, color="green", linestyle="--", alpha=0.5)
            ax.annotate(f"Best: {best_val:.3f}", xy=(best_idx + 1, best_val),
                        xytext=(best_idx + 3, best_val * 1.05), fontsize=8)
        ax.set_title(STAGE_NAMES_CN.get(stage, stage), fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.legend(); ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle("训练损失曲线对比", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_predictions(
    all_preds: Dict[str, Dict[str, np.ndarray]],
    labels: Dict[str, np.ndarray],
    label_stats: Dict,
    output_dir: str,
):
    """绘制预测 vs 真实值散点图 (4个公共任务，4阶段对比)。"""
    common_tasks = ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]
    stages = list(all_preds.keys())
    n_stages = len(stages)

    fig, axes = plt.subplots(len(common_tasks), n_stages, figsize=(4 * n_stages, 12))
    if n_stages == 1:
        axes = axes.reshape(-1, 1)

    for row, task in enumerate(common_tasks):
        if task not in labels:
            continue
        label_vals = np.asarray(labels[task]).flatten().astype(np.float64)
        valid = ~np.isnan(label_vals)
        true_vals = label_vals[valid]
        n_valid = valid.sum()

        # 反标准化
        if task in label_stats:
            m, s = label_stats[task]["mean"], label_stats[task]["std"]
            true_display = true_vals * s + m
        else:
            true_display = true_vals

        for col, stage in enumerate(stages):
            ax = axes[row, col]
            if task not in all_preds[stage]:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                continue

            pred_all = np.asarray(all_preds[stage][task]).flatten().astype(np.float64)
            if len(pred_all) != len(label_vals):
                ax.text(0.5, 0.5, f"size mismatch", ha="center", va="center", transform=ax.transAxes)
                continue
            pred_vals = pred_all[valid]
            if task in label_stats:
                m, s = label_stats[task]["mean"], label_stats[task]["std"]
                pred_display = pred_vals * s + m
            else:
                pred_display = pred_vals

            # 计算 R
            if len(pred_display) >= 2:
                r = np.corrcoef(pred_display, true_display)[0, 1]
            else:
                r = float("nan")

            ax.scatter(true_display, pred_display, alpha=0.7, s=50, c=TASK_COLORS.get(task, "#333"))
            # y=x 线
            lims = [min(true_display.min(), pred_display.min()), max(true_display.max(), pred_display.max())]
            ax.plot(lims, lims, "k--", alpha=0.3, linewidth=0.8)
            ax.set_xlabel("真实值"); ax.set_ylabel("预测值")
            ax.set_title(f"{STAGE_NAMES_CN.get(stage, stage)[:4]}\nR={r:.3f}", fontsize=9)
            ax.grid(True, alpha=0.2)

    for row, task in enumerate(common_tasks):
        axes[row, 0].set_ylabel(TASK_LABELS_CN.get(task, task), fontsize=10, fontweight="bold")

    fig.suptitle("预测值 vs 真实值 (公共任务)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "scatter_predictions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_matrices(all_preds: Dict, output_dir: str):
    """绘制各阶段预测值的相关性矩阵。"""
    common = ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]
    stages = list(all_preds.keys())
    n_stages = len(stages)

    fig, axes = plt.subplots(1, n_stages, figsize=(5 * n_stages, 4.5))
    if n_stages == 1:
        axes = [axes]

    for idx, stage in enumerate(stages):
        ax = axes[idx]
        # 构建预测矩阵
        pred_mat = []
        task_names = []
        for t in common:
            if t in all_preds[stage]:
                pred_mat.append(all_preds[stage][t].flatten())
                task_names.append(t)
        if len(pred_mat) < 2:
            continue
        pred_mat = np.array(pred_mat)  # (n_tasks, n_samples)
        corr = np.corrcoef(pred_mat)

        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(task_names)))
        ax.set_xticklabels(task_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(task_names)))
        ax.set_yticklabels(task_names, fontsize=8)
        ax.set_title(STAGE_NAMES_CN.get(stage, stage), fontsize=11, fontweight="bold")

        # 标注数值
        for i in range(len(task_names)):
            for j in range(len(task_names)):
                ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(corr[i, j]) > 0.5 else "black")

    fig.colorbar(im, ax=list(axes), shrink=0.8, label="Pearson R")
    fig.suptitle("预测值相关性矩阵", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "correlation_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gate_analysis(gate_info: Dict, output_dir: str):
    """绘制门控值分析图 (阶段三/四)。"""
    gate_stages = {k: v for k, v in gate_info.items() if v is not None}
    if not gate_stages:
        return

    n_stages = len(gate_stages)
    fig, axes = plt.subplots(n_stages, 2, figsize=(14, 4 * n_stages))
    if n_stages == 1:
        axes = axes.reshape(1, -1)

    for row, (stage, info) in enumerate(gate_stages.items()):
        gates = np.array(info["gates"])
        n_groups = len(gates)

        # 左图: 门控值柱状图
        ax1 = axes[row, 0]
        colors = ["#4CAF50" if g > 0.5 else "#FF5722" for g in gates]
        bars = ax1.bar(range(n_groups), gates, color=colors, edgecolor="white")
        ax1.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="threshold=0.5")
        ax1.set_xlabel("Feature Group Index"); ax1.set_ylabel("Gate Value")
        ax1.set_title(f"{STAGE_NAMES_CN.get(stage, stage)}: 门控值分布", fontweight="bold")
        ax1.set_ylim(0, 1.05)
        ax1.legend(fontsize=8)

        # 标注 top/bottom 组
        for rank, idx in enumerate(gates.argsort()[::-1][:3]):
            ax1.annotate(f"#{rank+1}", xy=(idx, gates[idx]), xytext=(idx, gates[idx] + 0.05),
                         ha="center", fontsize=7, fontweight="bold")

        # 右图: 门控值直方图
        ax2 = axes[row, 1]
        ax2.hist(gates, bins=15, edgecolor="white", color="#607D8B", alpha=0.8)
        ax2.axvline(x=0.5, color="red", linestyle="--", alpha=0.5)
        ax2.set_xlabel("Gate Value"); ax2.set_ylabel("Count")
        ax2.set_title(f"{STAGE_NAMES_CN.get(stage, stage)}: 门控值直方图", fontweight="bold")

        # 极化度
        polar = np.mean(np.abs(gates - np.mean(gates)))
        ax2.text(0.95, 0.95, f"极化度: {polar:.3f}", transform=ax2.transAxes,
                 ha="right", va="top", fontsize=9,
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    fig.suptitle("门控值分析", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "gate_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_bar(metrics_table: Dict, output_dir: str):
    """绘制各阶段指标对比柱状图。"""
    common = ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]
    stages = list(metrics_table.keys())
    stage_labels = [STAGE_NAMES_CN.get(s, s).split(":")[0] for s in stages]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for col, (metric, ylabel) in enumerate([("mae", "MAE"), ("rmse", "RMSE"), ("pearson_r", "Pearson R")]):
        ax = axes[col]
        x = np.arange(len(common))
        width = 0.8 / len(stages)

        for i, stage in enumerate(stages):
            values = []
            for task in common:
                if task in metrics_table.get(stage, {}):
                    v = metrics_table[stage][task].get(metric, float("nan"))
                else:
                    v = float("nan")
                values.append(v if not np.isnan(v) else 0)
            bars = ax.bar(x + i * width, values, width, label=stage_labels[i],
                          color=STAGE_COLORS.get(stage, "#999"), alpha=0.85)
            # 标注数值
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                            f"{val:.1f}", ha="center", fontsize=6, rotation=90)

        ax.set_xticks(x + width * (len(stages) - 1) / 2)
        ax.set_xticklabels(common, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontweight="bold")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.2, axis="y")

    fig.suptitle("各阶段指标对比 (公共任务)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "metrics_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_radar_chart(metrics_table: Dict, output_dir: str):
    """绘制各阶段雷达图 (平均指标)。"""
    stages = list(metrics_table.keys())
    common = ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]

    # 使用 Pearson R 作为雷达图的维度
    metrics_names = common
    n_metrics = len(metrics_names)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for stage in stages:
        values = []
        for task in common:
            if task in metrics_table.get(stage, {}):
                v = metrics_table[stage][task].get("pearson_r", float("nan"))
            else:
                v = float("nan")
            # 将 R ∈ [-1, 1] 映射到 [0, 1]
            values.append(max(0, v) if not np.isnan(v) else 0)
        values += values[:1]

        ax.fill(angles, values, alpha=0.15, color=STAGE_COLORS.get(stage, "#999"))
        ax.plot(angles, values, "o-", linewidth=2, label=STAGE_NAMES_CN.get(stage, stage).split(":")[0],
                color=STAGE_COLORS.get(stage, "#999"), markersize=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_names, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.set_title("Pearson R 雷达图对比", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "radar_chart.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 表格生成
# ============================================================

def build_metrics_table(all_metrics: Dict) -> str:
    """生成 Markdown 格式的指标对比表格。"""
    common = ["肺活量", "50米跑", "立定跳远", "坐位体前屈", "800米跑", "1000米跑", "仰卧起坐", "引体向上"]
    stages = list(all_metrics.keys())
    stage_labels = [STAGE_NAMES_CN.get(s, s) for s in stages]

    lines = []
    lines.append("# 各阶段模型指标对比\n")

    for metric_name, metric_label in [("mae", "MAE ↓"), ("rmse", "RMSE ↓"), ("pearson_r", "Pearson R ↑"), ("kendall_tau", "Kendall τ ↑")]:
        lines.append(f"## {metric_label}\n")
        # 表头
        header = f"| Task | " + " | ".join(stage_labels) + " |"
        sep = "|---|" + "|".join(["---" for _ in stages]) + "|"
        lines.append(header)
        lines.append(sep)

        for task in common + ["_average"]:
            if task == "_average":
                task_display = "**平均 (公共)**"
            elif task not in common:
                continue
            else:
                task_display = task

            row = f"| {task_display} |"
            for stage in stages:
                if stage in all_metrics and task in all_metrics[stage]:
                    v = all_metrics[stage][task].get(metric_name, float("nan"))
                    row += f" {v:.3f} |" if not np.isnan(v) else " N/A |"
                else:
                    row += " N/A |"
            lines.append(row)
        lines.append("")

    # 汇总行
    lines.append("## Summary\n")
    lines.append("| Stage | Avg MAE | Avg R | Avg τ |")
    lines.append("|---|---|---|---|")
    for stage in stages:
        avg = all_metrics.get(stage, {}).get("_average", {})
        lines.append(f"| {STAGE_NAMES_CN.get(stage, stage)} | "
                     f"{avg.get('mae', float('nan')):.3f} | "
                     f"{avg.get('pearson_r', float('nan')):.3f} | "
                     f"{avg.get('kendall_tau', float('nan')):.3f} |")

    return "\n".join(lines)


# ============================================================
# 主流程
# ============================================================

def find_latest_checkpoints() -> Dict[str, str]:
    """查找各阶段最新的检查点。"""
    import glob
    stages = {
        "1_baseline": "outputs/baseline_*",
        "2_soft_prior": "outputs/soft_prior_*",
        "3_gate": "outputs/adaptive_gate_*",
        "4_fused": "outputs/fused_*",
    }

    checkpoints = {}
    for stage, pattern in stages.items():
        # 排除 test_quick
        dirs = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
        dirs = [d for d in dirs if "test_quick" not in d]
        if dirs:
            latest = dirs[-1]
            ckpt_path = os.path.join(latest, "best_model.pt")
            if os.path.exists(ckpt_path):
                checkpoints[stage] = ckpt_path

    return checkpoints


def main():
    parser = argparse.ArgumentParser(description="综合分析四个阶段模型结果")
    parser.add_argument("--output_dir", type=str, default="outputs/analysis")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # 手动指定各阶段检查点
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--soft_prior", type=str, default=None)
    parser.add_argument("--gate", type=str, default=None)
    parser.add_argument("--fused", type=str, default=None)
    args = parser.parse_args()

    output_dir = str(PROJECT_ROOT / args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # 查找检查点
    manual_ckpts = {
        "1_baseline": args.baseline,
        "2_soft_prior": args.soft_prior,
        "3_gate": args.gate,
        "4_fused": args.fused,
    }
    checkpoints = {k: v for k, v in manual_ckpts.items() if v is not None}
    if not checkpoints:
        checkpoints = find_latest_checkpoints()

    if not checkpoints:
        print("未找到任何检查点！请先运行训练。")
        sys.exit(1)

    print("找到检查点:")
    for stage, path in checkpoints.items():
        print(f"  {STAGE_NAMES_CN.get(stage, stage)}: {path}")

    device = args.device

    # ---- 加载测试数据 ----
    print("\n加载测试数据...")
    skeletons, labels, label_stats = load_test_data()
    print(f"  测试样本: {len(skeletons)}")

    # ---- 评估各阶段 ----
    all_metrics = {}
    all_preds = {}
    all_aux = {}
    gate_info = {}
    histories = {}

    for stage, ckpt_path in checkpoints.items():
        stage_name = stage.replace("1_", "").replace("2_", "").replace("3_", "").replace("4_", "")
        print(f"\n评估 {STAGE_NAMES_CN[stage]}...")

        ckpt = torch.load(ckpt_path, map_location="cpu")
        ckpt_label_stats = ckpt.get("label_stats", label_stats)
        tasks = list(label_stats.keys()) if label_stats else DEFAULT_TASKS

        model = build_model_for_stage(stage_name, tasks, ckpt)
        preds, aux = get_predictions(model, skeletons, device)

        # 反标准化 + 计算指标
        merged_preds = {}
        merged_labels = {}
        for t in tasks:
            if t in preds and t in labels:
                p = preds[t]
                l = labels[t].cpu().numpy()
                if t in ckpt_label_stats:
                    m, s = ckpt_label_stats[t]["mean"], ckpt_label_stats[t]["std"]
                    merged_preds[t] = p * s + m
                    merged_labels[t] = l * s + m
                else:
                    merged_preds[t] = p
                    merged_labels[t] = l

        metrics = compute_metrics(merged_preds, merged_labels, tasks=tasks)
        all_metrics[stage] = metrics
        all_preds[stage] = merged_preds

        # 收集门控信息
        if "gates" in aux:
            gw = aux.get("gate_weights")
            ed = aux.get("ema_delta")
            gate_info[stage] = {
                "gates": aux["gates"].cpu().numpy().tolist(),
                "gate_weights": gw.cpu().numpy().tolist() if gw is not None and hasattr(gw, 'cpu') else None,
                "ema_delta": ed.cpu().numpy().tolist() if ed is not None and hasattr(ed, 'cpu') else None,
            }

        # 尝试加载训练历史
        history_path = os.path.join(os.path.dirname(ckpt_path), "training_history.json")
        if os.path.exists(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                histories[stage] = json.load(f)

        avg = metrics.get("_average", {})
        print(f"  MAE={avg.get('mae', 'nan'):.3f}, R={avg.get('pearson_r', 'nan'):.3f}, tau={avg.get('kendall_tau', 'nan'):.3f}")

    # ---- 生成图表 ----
    print("\n生成图表...")

    if histories:
        plot_loss_curves(histories, output_dir)
        print("  [OK] loss_curves.png")

    if len(all_preds) >= 1:
        plot_scatter_predictions(all_preds, labels, label_stats, output_dir)
        print("  [OK] scatter_predictions.png")

    if len(all_preds) >= 1:
        plot_correlation_matrices(all_preds, output_dir)
        print("  [OK] correlation_matrices.png")

    if gate_info:
        plot_gate_analysis(gate_info, output_dir)
        print("  [OK] gate_analysis.png")

    if len(all_metrics) >= 2:
        plot_metrics_bar(all_metrics, output_dir)
        print("  [OK] metrics_comparison.png")
        plot_radar_chart(all_metrics, output_dir)
        print("  [OK] radar_chart.png")

    # ---- 生成表格 ----
    markdown_table = build_metrics_table(all_metrics)
    table_path = os.path.join(output_dir, "metrics_table.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(markdown_table)
    print(f"  [OK] metrics_table.md")

    # ---- 保存原始结果 ----
    # 转换 numpy 值
    def convert(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    results_json = {
        "checkpoints": checkpoints,
        "metrics": convert(all_metrics),
        "gate_info": convert(gate_info),
    }
    with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    print(f"  [OK] results.json")

    # ---- 打印最终摘要 ----
    print("\n" + "=" * 70)
    print("最终指标摘要")
    print("=" * 70)
    header = f"{'Stage':20s}"
    for stage in all_metrics:
        header += f" | {STAGE_NAMES_CN.get(stage, stage).split(':')[0]:>12s}"
    print(header)
    print("-" * len(header))

    for metric in ["mae", "pearson_r"]:
        row = f"{metric:20s}"
        for stage in all_metrics:
            avg = all_metrics[stage].get("_average", {})
            row += f" | {avg.get(metric, float('nan')):>12.3f}"
        print(row)

    print(f"\n所有分析结果已保存到: {output_dir}/")
    print("  PNG 图表: loss_curves.png, scatter_predictions.png, correlation_matrices.png, ...")
    print("  表格: metrics_table.md")
    print("  数据: results.json")


if __name__ == "__main__":
    main()
