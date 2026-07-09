#!/usr/bin/env python3
"""
Step 5: 各阶段结果对比工具

比较 baseline / soft_prior / adaptive_gate / fused 四个阶段
在相同测试集上的指标，生成汇总表格。

用法:
    python scripts/compare_results.py --baseline outputs/baseline_xxx/best_model.pt \\
                                       --soft_prior outputs/soft_prior_xxx/best_model.pt \\
                                       --gate outputs/adaptive_gate_xxx/best_model.pt \\
                                       --fused outputs/fused_xxx/best_model.pt
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import JumpRopeDataset, collate_fn
from src.models.encoder import BaseEncoder
from src.models.regressor import MultiTaskRegressor, BaselineModel
from src.models.soft_prior import SoftPriorModel, DecouplingHead
from src.models.gate_module import GatedEncoder
from src.models.fused_model import FusedModel
from src.training.metrics import compute_metrics


def load_test_data(config_path: str = "configs/baseline.yaml"):
    """加载测试集数据"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dc = config["data"]
    test_ds = JumpRopeDataset(
        split_file=str(PROJECT_ROOT / dc["splits_dir"] / "test.json"),
        metadata_path=str(PROJECT_ROOT / dc["metadata_path"]),
        processed_dir=str(PROJECT_ROOT / dc["processed_dir"]),
        tasks=dc["tasks"],
        augment=False,
        normalize_labels=dc.get("normalize_labels", True),
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["training"]["batch_size"],
        shuffle=False, collate_fn=collate_fn,
    )
    label_stats = test_ds.label_stats
    return test_loader, label_stats, dc["tasks"]


def evaluate_checkpoint(
    checkpoint_path: str,
    test_loader: DataLoader,
    tasks: List[str],
    label_stats: Dict,
    stage: str,
    device: str = "cuda",
) -> Dict:
    """加载检查点并评估。"""
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_config = ckpt.get("config", {})
    ckpt_label_stats = ckpt.get("label_stats", label_stats)

    # 根据 stage 构建对应模型
    if stage == "baseline":
        enc = BaseEncoder(**{k: v for k, v in ckpt_config.get("model", {}).get("encoder", {}).items()
                             if k in ["in_channels", "embed_dim", "latent_dim", "temporal_stride",
                                       "num_temporal_layers", "num_spatial_layers", "temporal_kernel_size", "dropout"]})
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = BaselineModel(enc, reg)
    elif stage == "soft_prior":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6,
                          num_temporal_layers=3, num_spatial_layers=2)
        dec = DecouplingHead(latent_dim=256, sub_dims=(85, 85, 86), hidden_dim=64)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = SoftPriorModel(enc, dec, reg)
    elif stage == "gate" or stage == "adaptive_gate":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6,
                          num_temporal_layers=3, num_spatial_layers=2)
        gated = GatedEncoder(enc, n_time_groups=6)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = BaselineModel(gated, reg)
    elif stage == "fused":
        enc = BaseEncoder(embed_dim=64, latent_dim=256, temporal_stride=6,
                          num_temporal_layers=3, num_spatial_layers=2)
        gated = GatedEncoder(enc, n_time_groups=6)
        dec = DecouplingHead(latent_dim=256, sub_dims=(85, 85, 86), hidden_dim=64)
        reg = MultiTaskRegressor(latent_dim=256, hidden_dim=256, tasks=tasks)
        model = FusedModel(gated, dec, reg)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    # 收集预测
    all_preds = {t: [] for t in tasks}
    all_labels = {t: [] for t in tasks}

    with torch.no_grad():
        for skeletons, labels, _ in test_loader:
            skeletons = skeletons.to(device)
            labels_gpu = {t: v.to(device) for t, v in labels.items()}

            pred_dict, _ = model(skeletons)

            for t in tasks:
                if t in pred_dict:
                    all_preds[t].append(pred_dict[t].cpu().numpy())
                if t in labels:
                    all_labels[t].append(labels_gpu[t].cpu().numpy())

    # 合并 + 反标准化
    merged_preds = {}
    merged_labels = {}
    for t in tasks:
        if all_preds[t]:
            p = np.concatenate(all_preds[t], axis=0)
            l = np.concatenate(all_labels[t], axis=0)
            if t in ckpt_label_stats:
                m, s = ckpt_label_stats[t]["mean"], ckpt_label_stats[t]["std"]
                merged_preds[t] = p * s + m
                merged_labels[t] = l * s + m
            else:
                merged_preds[t] = p
                merged_labels[t] = l

    metrics = compute_metrics(merged_preds, merged_labels, tasks=tasks)
    return metrics


def print_comparison_table(results: Dict[str, Dict]):
    """打印各阶段对比表格。"""
    common_tasks = ["肺活量", "50米跑", "立定跳远", "坐位体前屈", "_average"]

    # 表头
    header = f"{'Task':12s}"
    for stage in results:
        header += f" | {stage:>25s}"
    print(header)
    print("-" * len(header))

    # 对每个指标分别制表
    for metric_name, metric_label in [("mae", "MAE"), ("pearson_r", "R"), ("kendall_tau", "tau")]:
        print(f"\n--- {metric_label} ---")
        for task in common_tasks:
            if task not in next(iter(results.values())):
                continue
            row = f"  {task:12s}"
            for stage, metrics in results.items():
                if task in metrics:
                    val = metrics[task].get(metric_name, float("nan"))
                    row += f" | {val:>8.3f}"
                else:
                    row += f" | {'N/A':>8s}"
            print(row)

    # 简洁单行汇总
    print(f"\n--- Summary ---")
    print(f"{'Stage':15s} {'MAE_avg':>8s} {'R_avg':>8s} {'tau_avg':>8s}")
    for stage, metrics in results.items():
        avg = metrics.get("_average", {})
        print(f"  {stage:15s} {avg.get('mae', float('nan')):>8.3f} "
              f"{avg.get('pearson_r', float('nan')):>8.3f} "
              f"{avg.get('kendall_tau', float('nan')):>8.3f}")


def main():
    parser = argparse.ArgumentParser(description="对比各阶段模型在测试集上的表现")
    parser.add_argument("--baseline", type=str, default=None, help="Baseline checkpoint")
    parser.add_argument("--soft_prior", type=str, default=None, help="Soft prior checkpoint")
    parser.add_argument("--gate", type=str, default=None, help="Adaptive gate checkpoint")
    parser.add_argument("--fused", type=str, default=None, help="Fused checkpoint")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    args = parser.parse_args()

    # 加载测试数据
    test_loader, label_stats, tasks = load_test_data()

    print(f"测试样本数: {len(test_loader.dataset)}")
    print(f"设备: {args.device}\n")

    stage_ckpts = {
        "1_baseline": args.baseline,
        "2_soft_prior": args.soft_prior,
        "3_gate": args.gate,
        "4_fused": args.fused,
    }

    results = {}
    for stage, ckpt_path in stage_ckpts.items():
        if ckpt_path is None:
            continue
        print(f"评估 {stage}... ({ckpt_path})")
        metrics = evaluate_checkpoint(
            ckpt_path, test_loader, tasks, label_stats,
            stage=stage.replace("1_", "").replace("2_", "").replace("3_", "").replace("4_", ""),
            device=args.device,
        )
        results[stage] = metrics

        # 打印简况
        avg = metrics.get("_average", {})
        print(f"  MAE={avg.get('mae', float('nan')):.3f}  "
              f"R={avg.get('pearson_r', float('nan')):.3f}  "
              f"tau={avg.get('kendall_tau', float('nan')):.3f}\n")

    if len(results) >= 2:
        print_comparison_table(results)

    if args.output:
        # 保存为 JSON
        output = {
            stage: {t: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                        for kk, vv in m.items()}
                     for t, m in metrics.items()}
            for stage, metrics in results.items()
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
