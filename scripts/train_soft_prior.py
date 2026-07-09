#!/usr/bin/env python3
"""
Step 2: 训练软先验模型 (SoftPriorModel)

在基线模型基础上引入生理知识约束：
  - 隐向量解耦为耐力/爆发力/协调三个子空间
  - 辅助任务: 从骨架计算伪标签引导解耦
  - 相关性正则: 惩罚违反生理常识的预测相关性
  - 分布先验: 约束预测分布符合训练集统计

用法:
    python scripts/train_soft_prior.py [--config CONFIG]
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import JumpRopeDataset, collate_fn
from src.models.encoder import BaseEncoder
from src.models.regressor import MultiTaskRegressor
from src.models.soft_prior import (
    DecouplingHead,
    PseudoLabelComputer,
    SoftPriorModel,
    CorrelationRegularizer,
    PriorLoss,
)
from src.training.losses import SoftPriorLoss, MultiTaskMSELoss
from src.training.metrics import compute_metrics, format_metrics


# ============================================================
# 工具函数
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(config: Dict, tasks: List[str]) -> SoftPriorModel:
    enc_cfg = config["model"]["encoder"]
    dec_cfg = config["model"]["decoupling"]
    reg_cfg = config["model"]["regressor"]

    encoder = BaseEncoder(
        in_channels=enc_cfg.get("in_channels", 3),
        embed_dim=enc_cfg.get("embed_dim", 64),
        latent_dim=enc_cfg.get("latent_dim", 256),
        temporal_stride=enc_cfg.get("temporal_stride", 6),
        num_temporal_layers=enc_cfg.get("num_temporal_layers", 3),
        num_spatial_layers=enc_cfg.get("num_spatial_layers", 2),
        temporal_kernel_size=enc_cfg.get("temporal_kernel_size", 5),
        dropout=enc_cfg.get("dropout", 0.1),
    )

    decoupling = DecouplingHead(
        latent_dim=dec_cfg.get("latent_dim", 256),
        sub_dims=tuple(dec_cfg.get("sub_dims", [85, 85, 86])),
        hidden_dim=dec_cfg.get("hidden_dim", 64),
        dropout=dec_cfg.get("dropout", 0.1),
    )

    regressor = MultiTaskRegressor(
        latent_dim=reg_cfg.get("latent_dim", 256),
        hidden_dim=reg_cfg.get("hidden_dim", 256),
        tasks=tasks,
        num_shared_layers=reg_cfg.get("num_shared_layers", 2),
        use_uncertainty=reg_cfg.get("use_uncertainty", False),
        dropout=reg_cfg.get("dropout", 0.1),
    )

    return SoftPriorModel(encoder, decoupling, regressor)


# ============================================================
# Stage 2 专用训练器
# ============================================================

class SoftPriorTrainer:
    """阶段二软先验训练器。

    在标准训练循环基础上增加：
      - 伪标签批量计算
      - 组合损失 (主任务 + 辅助 + 相关性正则 + 分布先验)
      - 解耦子空间的日志记录
    """

    def __init__(
        self,
        model: SoftPriorModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        config: Dict,
        output_dir: str = "outputs/soft_prior",
        device: str = "cuda",
        tasks: Optional[List[str]] = None,
        label_stats: Optional[Dict] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.config = config
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tasks = tasks or model.tasks
        self.label_stats = label_stats or {}

        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 100)
        self.grad_clip = train_cfg.get("grad_clip", 1.0)
        self.patience = train_cfg.get("early_stop_patience", 20)
        self.log_interval = train_cfg.get("log_interval", 1)

        # 构建损失
        prior_means = {t: 0.0 for t in self.tasks if t in ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]}
        prior_stds = {t: 1.0 for t in prior_means}
        self.criterion = SoftPriorLoss(
            tasks=self.tasks,
            loss_weights=train_cfg.get("soft_prior_weights"),
            prior_means=prior_means,
            prior_stds=prior_stds,
        )

        # 伪标签计算器
        self.pseudo_computer = PseudoLabelComputer()

        # 学习率调度
        self.scheduler = self._build_scheduler()

        # 早停
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        # TensorBoard
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

        print(f"设备: {self.device}")
        print(f"任务数: {len(self.tasks)}")
        print(f"损失权重: {self.criterion.weights}")

    def _build_scheduler(self):
        train_cfg = self.config.get("training", {})
        lr_cfg = train_cfg.get("lr_schedule", {})
        warmup_epochs = lr_cfg.get("warmup_epochs", 3)

        warmup = optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=lr_cfg.get("warmup_start_factor", 0.1),
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs - warmup_epochs,
            eta_min=lr_cfg.get("min_lr", 1e-6),
        )
        return optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.train_loader)
        loss_parts = defaultdict(float)

        for batch_idx, (skeletons, labels, _) in enumerate(self.train_loader):
            B = skeletons.shape[0]

            # ---- 计算伪标签 (CPU) ----
            pseudo_labels = self.pseudo_computer.compute(skeletons)
            all_labels = {**labels, **pseudo_labels}

            # ---- 移到 GPU ----
            skeletons = skeletons.to(self.device, non_blocking=True)
            all_labels = {t: v.to(self.device, non_blocking=True) for t, v in all_labels.items()}

            # 提取性别
            gender = None

            self.optimizer.zero_grad()

            # 前向传播
            pred_dict, aux_dict = self.model(skeletons)

            # 计算组合损失
            loss_dict = self.criterion(pred_dict, all_labels, aux_dict, gender)
            loss = loss_dict["total"]

            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            for key in ["main", "aux", "corr", "prior"]:
                if key in loss_dict:
                    loss_parts[key] += loss_dict[key].item()

            if batch_idx % self.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                parts_str = " ".join(f"{k}={loss_parts[k]/max(1,batch_idx+1):.3f}"
                                     for k in sorted(loss_parts.keys()))
                print(f"  Epoch {epoch:3d} [{batch_idx:2d}/{n_batches}] "
                      f"loss={loss.item():.4f} ({parts_str})  lr={lr:.2e}")

        return total_loss / n_batches

    def validate_epoch(self, epoch: int) -> Tuple[float, Dict]:
        self.model.eval()
        total_loss = 0.0
        n_batches = len(self.val_loader)
        all_preds = defaultdict(list)
        all_labels = defaultdict(list)

        with torch.no_grad():
            for skeletons, labels, _ in self.val_loader:
                skeletons = skeletons.to(self.device, non_blocking=True)
                labels_gpu = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}

                pred_dict, aux_dict = self.model(skeletons)

                # 简化损失 (仅主任务)
                mse = MultiTaskMSELoss(self.tasks)
                loss_dict = mse(pred_dict, labels_gpu)
                total_loss += loss_dict["total"].item()

                for task in self.tasks:
                    if task in pred_dict:
                        all_preds[task].append(pred_dict[task].cpu().numpy())
                    if task in labels:
                        all_labels[task].append(labels_gpu[task].cpu().numpy())

        avg_loss = total_loss / n_batches

        # 合并 + 反标准化
        merged_preds = {}
        merged_labels = {}
        for task in self.tasks:
            if task in all_preds:
                pred = np.concatenate(all_preds[task], axis=0)
                lab = np.concatenate(all_labels[task], axis=0)
                if task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    merged_preds[task] = pred * std + mean
                    merged_labels[task] = lab * std + mean
                else:
                    merged_preds[task] = pred
                    merged_labels[task] = lab

        metrics = compute_metrics(merged_preds, merged_labels, tasks=self.tasks)

        # TensorBoard
        self.writer.add_scalar("Loss/val", avg_loss, epoch)
        avg_m = metrics.get("_average", {})
        for key in ["mae", "pearson_r"]:
            if key in avg_m and not np.isnan(avg_m[key]):
                self.writer.add_scalar(f"Metrics/avg/{key}", avg_m[key], epoch)

        return avg_loss, metrics

    def train(self):
        print(f"\n开始训练 ({self.epochs} epochs)")
        print("=" * 60)

        for epoch in range(self.epochs):
            t0 = time.time()

            train_loss = self.train_epoch(epoch)
            val_loss, val_metrics = self.validate_epoch(epoch)
            self.scheduler.step()

            elapsed = time.time() - t0
            avg_m = val_metrics.get("_average", {})
            lr = self.optimizer.param_groups[0]["lr"]

            print(f"Epoch {epoch:3d} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                  f"avg_MAE={avg_m.get('mae', float('nan')):.3f} "
                  f"avg_R={avg_m.get('pearson_r', float('nan')):.3f} | "
                  f"lr={lr:.2e} | {elapsed:.1f}s")

            # 早停 + 保存
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, is_best=True)
                print(f"  >> 新最佳模型! val_loss={val_loss:.4f}")
            else:
                self.epochs_without_improvement += 1
                if epoch % self.config["training"].get("save_freq", 10) == 0:
                    self._save_checkpoint(epoch)

            if self.epochs_without_improvement >= self.patience:
                print(f"\n早停: {self.patience} epoch 内未改善 (最佳: epoch {self.best_epoch})")
                break

        print(f"\n训练完成! 最佳 val_loss={self.best_val_loss:.4f} (epoch {self.best_epoch})")
        self.writer.close()

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "label_stats": self.label_stats,
        }
        if is_best:
            torch.save(ckpt, self.output_dir / "best_model.pt")
        torch.save(ckpt, self.output_dir / "last_model.pt")

    def test(self, test_loader: DataLoader, checkpoint_path: str = None) -> Dict:
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"已加载: {checkpoint_path}")

        self.model.eval()
        all_preds = defaultdict(list)
        all_labels = defaultdict(list)

        with torch.no_grad():
            for skeletons, labels, _ in test_loader:
                skeletons = skeletons.to(self.device, non_blocking=True)
                labels_gpu = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}
                pred_dict, _ = self.model(skeletons)
                for task in self.tasks:
                    if task in pred_dict:
                        all_preds[task].append(pred_dict[task].cpu().numpy())
                    if task in labels:
                        all_labels[task].append(labels_gpu[task].cpu().numpy())

        merged_preds, merged_labels = {}, {}
        for task in self.tasks:
            if task in all_preds:
                pred = np.concatenate(all_preds[task], axis=0)
                lab = np.concatenate(all_labels[task], axis=0)
                if task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    merged_preds[task] = pred * std + mean
                    merged_labels[task] = lab * std + mean
                else:
                    merged_preds[task] = pred
                    merged_labels[task] = lab

        metrics = compute_metrics(merged_preds, merged_labels, tasks=self.tasks)
        print("\n测试集指标:")
        print(format_metrics(metrics))
        return metrics


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Step 2: 训练软先验模型")
    parser.add_argument("--config", type=str, default="configs/soft_prior.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    # 命令行覆盖
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["lr"] = args.lr
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    seed = args.seed or config["experiment"]["seed"]
    set_seed(seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 数据 ----
    data_cfg = config["data"]
    tasks = data_cfg["tasks"]
    processed_dir = str(PROJECT_ROOT / data_cfg["processed_dir"])
    metadata_path = str(PROJECT_ROOT / data_cfg["metadata_path"])
    splits_dir = str(PROJECT_ROOT / data_cfg["splits_dir"])

    aug_cfg = config.get("augmentation", {})
    normalize_labels = data_cfg.get("normalize_labels", True)

    train_dataset = JumpRopeDataset(
        split_file=str(Path(splits_dir) / "train.json"),
        metadata_path=metadata_path,
        processed_dir=processed_dir,
        tasks=tasks,
        augment=True,
        augment_config=aug_cfg,
        normalize_labels=normalize_labels,
    )
    label_stats = train_dataset.get_label_stats()

    val_dataset = JumpRopeDataset(
        split_file=str(Path(splits_dir) / "val.json"),
        metadata_path=metadata_path,
        processed_dir=processed_dir,
        tasks=tasks,
        augment=False,
        normalize_labels=normalize_labels,
        label_stats=label_stats,
    )
    test_dataset = JumpRopeDataset(
        split_file=str(Path(splits_dir) / "test.json"),
        metadata_path=metadata_path,
        processed_dir=processed_dir,
        tasks=tasks,
        augment=False,
        normalize_labels=normalize_labels,
        label_stats=label_stats,
    )

    print(f"训练集: {len(train_dataset)} | 验证集: {len(val_dataset)} | 测试集: {len(test_dataset)}")

    B = config["training"]["batch_size"]
    nw = config["training"].get("num_workers", 2)
    train_loader = DataLoader(train_dataset, batch_size=B, shuffle=True,
                              num_workers=nw, pin_memory=True, collate_fn=collate_fn,
                              persistent_workers=(nw > 0))
    val_loader = DataLoader(val_dataset, batch_size=B, shuffle=False,
                            num_workers=nw, pin_memory=True, collate_fn=collate_fn,
                            persistent_workers=(nw > 0))
    test_loader = DataLoader(test_dataset, batch_size=B, shuffle=False,
                             num_workers=nw, pin_memory=True, collate_fn=collate_fn)

    # ---- 模型 ----
    model = build_model(config, tasks)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量: {n_params:,}")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )

    # ---- 输出目录 ----
    output_dir = args.output_dir or config["experiment"]["output_dir"]
    output_dir = f"{output_dir}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # 保存配置
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    # ---- 训练 ----
    trainer = SoftPriorTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        config=config,
        output_dir=output_dir,
        device=device,
        tasks=tasks,
        label_stats=label_stats,
    )

    if args.test_only:
        ckpt = args.checkpoint or os.path.join(output_dir, "best_model.pt")
        trainer.test(test_loader, checkpoint_path=ckpt)
    else:
        trainer.train()
        print("\n" + "=" * 60)
        print("在测试集上评估最佳模型...")
        best_ckpt = os.path.join(output_dir, "best_model.pt")
        trainer.test(test_loader, checkpoint_path=best_ckpt)


if __name__ == "__main__":
    main()
