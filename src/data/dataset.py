"""
PyTorch Dataset 类：加载预处理后的跳绳骨架数据和体测标签。

遵循 structure.md §2.3 的接口约定:
  JumpRopeDataset.__getitem__ 返回:
    - skeleton_seq (Tensor): (T, V, C)
    - labels (dict of tensors): {task_name: tensor}
    - sample_id (str)
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class JumpRopeDataset(Dataset):
    """跳绳骨架数据集。

    加载由 preprocess_data.py 生成的标准化 .npy 文件和 metadata.csv。

    Args:
        split_file: 划分文件路径 (JSON, 包含 sample_id 列表)
        metadata_path: metadata.csv 路径
        processed_dir: 预处理数据目录
        tasks: 要返回的任务标签列表 (None = 全部)
        augment: 是否启用数据增强 (仅训练时使用)
        augment_config: 增强参数配置
        normalize_labels: 是否标准化标签 (训练时对每项任务做 Z-score)
        label_stats: 标签统计量 dict，用于标准化/反标准化。
                     若为 None 则从 metadata 中自动计算。
    """

    def __init__(
        self,
        split_file: str,
        metadata_path: str,
        processed_dir: str,
        tasks: Optional[List[str]] = None,
        augment: bool = False,
        augment_config: Optional[Dict] = None,
        normalize_labels: bool = True,
        label_stats: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        super().__init__()

        # 加载划分文件
        with open(split_file, "r", encoding="utf-8") as f:
            self.sample_ids = json.load(f)

        # 加载元数据
        self.metadata = pd.read_csv(metadata_path, encoding="utf-8-sig")
        # 建立 sample_id → row 的快速索引
        self.metadata = self.metadata.set_index("sample_id")

        # 过滤：只保留划分文件中存在且在元数据中的样本
        valid_ids = [
            sid for sid in self.sample_ids
            if sid in self.metadata.index
        ]
        if len(valid_ids) != len(self.sample_ids):
            print(f"  [WARN] {len(self.sample_ids) - len(valid_ids)} 个样本在元数据中不存在，已过滤")
        self.sample_ids = valid_ids

        self.processed_dir = Path(processed_dir)
        self.augment = augment
        self.augment_config = augment_config or {}

        # 任务列表
        if tasks is None:
            # 从 metadata 列中自动检测
            from src.models.regressor import DEFAULT_TASKS
            self.tasks = [t for t in DEFAULT_TASKS if t in self.metadata.columns]
        else:
            self.tasks = tasks

        # ---- 标签标准化 ----
        self.normalize_labels = normalize_labels
        if label_stats is not None:
            self.label_stats = label_stats
        else:
            self.label_stats = self._compute_label_stats()

    def _compute_label_stats(self) -> Dict[str, Dict[str, float]]:
        """计算各任务的均值和标准差（仅对训练集样本）。"""
        stats = {}
        for task in self.tasks:
            if task not in self.metadata.columns:
                continue
            values = self.metadata.loc[self.sample_ids, task].dropna()
            if len(values) > 0:
                stats[task] = {
                    "mean": float(values.mean()),
                    "std": float(values.std()) if values.std() > 1e-8 else 1.0,
                }
            else:
                stats[task] = {"mean": 0.0, "std": 1.0}
        return stats

    def get_label_stats(self) -> Dict[str, Dict[str, float]]:
        """返回标签统计量（供验证/测试集使用训练集的统计量做标准化）。"""
        return self.label_stats

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], str]:
        """
        Returns:
            skeleton: (T, V, C) float32 tensor
            labels:   {task_name: tensor(scalar)} — 缺失任务为 NaN
            sample_id: str
        """
        sample_id = self.sample_ids[idx]
        row = self.metadata.loc[sample_id]

        # ---- 加载骨架 ----
        student_id = sample_id.split("_")[0]
        ndjson_name = row.get("ndjson_name", sample_id.split("_", 1)[1])

        if "npy_path" in row.index and pd.notna(row["npy_path"]):
            npy_path = Path(row["npy_path"])
        else:
            npy_path = self.processed_dir / student_id / f"{ndjson_name}.npy"

        skeleton = np.load(str(npy_path)).astype(np.float32)  # (T, V, C)

        # ---- 数据增强 ----
        if self.augment:
            skeleton = self._apply_augmentation(skeleton)

        skeleton = torch.from_numpy(skeleton)

        # ---- 标签 ----
        labels = {}
        for task in self.tasks:
            val = row.get(task, None)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                labels[task] = torch.tensor(float("nan"))
            else:
                val_f = float(val)
                # 标签标准化
                if self.normalize_labels and task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    val_f = (val_f - mean) / std
                labels[task] = torch.tensor(val_f)

        return skeleton, labels, sample_id

    # ============================================================
    # 数据增强
    # ============================================================

    def _apply_augmentation(self, skeleton: np.ndarray) -> np.ndarray:
        """对骨架序列应用随机增强。"""
        cfg = self.augment_config
        T, V, C = skeleton.shape

        # 1. 随机旋转（绕Y轴，模拟拍摄角度变化）
        if cfg.get("rotation_deg", 0) > 0:
            max_deg = cfg["rotation_deg"]
            angle = np.random.uniform(-max_deg, max_deg) * np.pi / 180.0
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot_matrix = np.array([
                [cos_a, 0, sin_a],
                [0, 1, 0],
                [-sin_a, 0, cos_a],
            ], dtype=np.float32)
            skeleton = skeleton @ rot_matrix.T

        # 2. 随机缩放
        if cfg.get("scale_range", None) is not None:
            lo, hi = cfg["scale_range"]
            scale = np.random.uniform(lo, hi)
            skeleton = skeleton * scale

        # 3. 随机时间掩码（类似 SpecAugment）
        if cfg.get("time_mask_max", 0) > 0:
            mask_len = np.random.randint(0, cfg["time_mask_max"] + 1)
            if mask_len > 0:
                t_start = np.random.randint(0, max(1, T - mask_len))
                skeleton[t_start : t_start + mask_len] = 0.0

        # 4. 随机空间掩码（随机丢弃关节）
        if cfg.get("joint_mask_prob", 0) > 0:
            mask = np.random.random(V) < cfg["joint_mask_prob"]
            skeleton[:, mask, :] = 0.0

        # 5. 加性高斯噪声
        if cfg.get("noise_std", 0) > 0:
            noise = np.random.randn(*skeleton.shape).astype(np.float32) * cfg["noise_std"]
            skeleton = skeleton + noise

        return skeleton


# ============================================================
# 辅助函数: 整理批次
# ============================================================

def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[str]]:
    """自定义 collate 函数：将变长标签整合为批次。

    缺失标签保持为 NaN（在损失函数中做掩码处理）。
    骨架序列已统一到固定帧数，直接 stack 即可。
    """
    skeletons, labels_list, sample_ids = zip(*batch)

    # Stack 骨架
    skeletons = torch.stack(skeletons, dim=0)  # (B, T, V, C)

    # 合并标签
    batch_labels = {}
    for task in labels_list[0].keys():
        batch_labels[task] = torch.stack([lab[task] for lab in labels_list])

    return skeletons, batch_labels, list(sample_ids)
