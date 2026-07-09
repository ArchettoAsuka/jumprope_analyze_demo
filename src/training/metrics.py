"""
评估指标模块。

计算以下指标（对各任务分别计算）:
  - MAE: 平均绝对误差
  - RMSE: 均方根误差
  - Pearson R: 皮尔逊相关系数
  - Kendall τ: 肯德尔秩相关系数

以及整体的综合指标。
"""

from typing import Dict, List, Optional

import numpy as np
import torch
from scipy import stats as scipy_stats


def compute_metrics(
    predictions: Dict[str, np.ndarray],
    labels: Dict[str, np.ndarray],
    gender: Optional[np.ndarray] = None,
    tasks: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """计算各任务的评估指标。

    Args:
        predictions: {task: (N,) array}
        labels:      {task: (N,) array}, NaN 表示缺失
        gender:      (N,) array, 0=女, 1=男, None 则不按性别过滤
        tasks:       要评估的任务列表

    Returns:
        {task: {"mae": float, "rmse": float, "pearson_r": float, "kendall_tau": float, "n": int}}
    """
    if tasks is None:
        tasks = list(predictions.keys())

    results = {}
    for task in tasks:
        pred = np.asarray(predictions[task]).flatten()
        label = np.asarray(labels[task]).flatten()

        # 过滤 NaN
        valid = ~np.isnan(label) & ~np.isnan(pred)

        # 按性别过滤（性别专属任务）
        if gender is not None:
            if task in {"800米跑", "仰卧起坐"}:
                valid = valid & (gender == 0)
            elif task in {"1000米跑", "引体向上"}:
                valid = valid & (gender == 1)

        if valid.sum() < 2:
            results[task] = {"mae": float("nan"), "rmse": float("nan"),
                             "pearson_r": float("nan"), "kendall_tau": float("nan"),
                             "n": int(valid.sum())}
            continue

        pred_valid = pred[valid]
        label_valid = label[valid]
        n = len(pred_valid)

        # MAE
        mae = np.mean(np.abs(pred_valid - label_valid))

        # RMSE
        rmse = np.sqrt(np.mean((pred_valid - label_valid) ** 2))

        # Pearson R
        if np.std(pred_valid) > 1e-8 and np.std(label_valid) > 1e-8:
            pearson_r, _ = scipy_stats.pearsonr(pred_valid, label_valid)
        else:
            pearson_r = float("nan")

        # Kendall τ
        if n >= 3:
            kendall_tau, _ = scipy_stats.kendalltau(pred_valid, label_valid)
        else:
            kendall_tau = float("nan")

        results[task] = {
            "mae": float(mae),
            "rmse": float(rmse),
            "pearson_r": float(pearson_r),
            "kendall_tau": float(kendall_tau),
            "n": n,
        }

    # 计算平均指标（仅对公共任务）
    common_tasks = {"肺活量", "50米跑", "立定跳远", "坐位体前屈"}
    avg_metrics = {"mae": [], "rmse": [], "pearson_r": [], "kendall_tau": []}
    for task in common_tasks:
        if task in results and not np.isnan(results[task].get("mae", float("nan"))):
            for key in avg_metrics:
                v = results[task].get(key, float("nan"))
                if not np.isnan(v):
                    avg_metrics[key].append(v)

    results["_average"] = {
        key: float(np.mean(vals)) if vals else float("nan")
        for key, vals in avg_metrics.items()
    }
    results["_average"]["n"] = sum(
        results[t]["n"] for t in common_tasks if t in results
    ) // len(common_tasks) if common_tasks else 0

    return results


def format_metrics(metrics: Dict[str, Dict[str, float]]) -> str:
    """格式化指标为可打印字符串。"""
    lines = []
    for task, m in metrics.items():
        if task == "_average":
            task_name = "--- 平均(公共任务) ---"
        else:
            task_name = task

        n = m.get("n", 0)
        lines.append(
            f"  {task_name:12s} | "
            f"MAE={m['mae']:.3f} | RMSE={m['rmse']:.3f} | "
            f"R={m['pearson_r']:.3f} | τ={m['kendall_tau']:.3f} | n={n}"
        )
    return "\n".join(lines)
