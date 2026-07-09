"""
通用训练循环模块。

支持:
  - 多任务损失（掩码处理性别专属任务）
  - 同方差不确定性加权 (可选)
  - Cosine Annealing with Warmup 学习率调度
  - 早停 (Early Stopping)
  - TensorBoard 日志记录
  - 模型检查点保存
  - 梯度裁剪
  - 混合精度训练 (AMP, 可选)
"""

import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .losses import MultiTaskMSELoss, HeteroscedasticLoss
from .metrics import compute_metrics, format_metrics


class Trainer:
    """通用训练器。

    Args:
        model: nn.Module, forward 返回 (pred_dict, aux_dict)
        train_loader: 训练集 DataLoader
        val_loader: 验证集 DataLoader
        optimizer: PyTorch 优化器
        config: 训练配置字典（从 YAML 加载）
        output_dir: 输出目录（保存日志和检查点）
        device: 训练设备
        tasks: 任务名称列表
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        config: Dict,
        output_dir: str = "outputs/baseline",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        tasks: Optional[List[str]] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.config = config
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 任务列表
        if tasks is None:
            from src.models.regressor import DEFAULT_TASKS
            tasks = DEFAULT_TASKS
        self.tasks = tasks

        # 训练参数
        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 100)
        self.grad_clip = train_cfg.get("grad_clip", 1.0)
        self.use_amp = train_cfg.get("use_amp", False)
        self.patience = train_cfg.get("early_stop_patience", 20)
        self.log_interval = train_cfg.get("log_interval", 10)

        # 损失函数
        self.use_uncertainty = config.get("model", {}).get("regressor", {}).get(
            "use_uncertainty", False
        )
        if self.use_uncertainty:
            self.criterion = HeteroscedasticLoss(tasks)
        else:
            task_weights_cfg = train_cfg.get("task_weights", None)
            self.criterion = MultiTaskMSELoss(tasks, task_weights_cfg)

        # 学习率调度器
        self.scheduler = self._build_scheduler()

        # AMP 缩放器
        self.scaler = GradScaler() if self.use_amp else None

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

        # 早停
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        # 记录训练历史
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_metrics": [],
            "lr": [],
        }

        # 保存标签统计量（用于反标准化）
        self.label_stats = {}
        if hasattr(train_loader.dataset, "get_label_stats"):
            self.label_stats = train_loader.dataset.get_label_stats()

        print(f"设备: {self.device}")
        print(f"输出目录: {self.output_dir}")
        print(f"混合精度: {self.use_amp}")
        print(f"早停 patience: {self.patience}")
        print(f"任务数: {len(self.tasks)}")

    def _build_scheduler(self):
        """构建 Cosine Annealing with Warmup 调度器。"""
        train_cfg = self.config.get("training", {})
        lr_cfg = train_cfg.get("lr_schedule", {})

        warmup_epochs = lr_cfg.get("warmup_epochs", 5)
        total_epochs = self.epochs

        # Warmup: 线性增长到目标学习率
        warmup = LinearLR(
            self.optimizer,
            start_factor=lr_cfg.get("warmup_start_factor", 0.1),
            end_factor=1.0,
            total_iters=warmup_epochs,
        )

        # Cosine 退火
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=lr_cfg.get("min_lr", 1e-6),
        )

        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

        return scheduler

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存模型检查点。"""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "history": self.history,
            "label_stats": self.label_stats,
        }

        # 定期保存
        save_freq = self.config.get("training", {}).get("save_freq", 10)
        if epoch % save_freq == 0:
            path = self.output_dir / f"checkpoint_epoch{epoch:03d}.pt"
            torch.save(ckpt, path)

        # 最佳模型
        if is_best:
            path = self.output_dir / "best_model.pt"
            torch.save(ckpt, path)

        # 最新模型
        path = self.output_dir / "last_model.pt"
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str):
        """从检查点恢复训练。"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_val_loss = ckpt["best_val_loss"]
        self.history = ckpt["history"]
        self.label_stats = ckpt.get("label_stats", {})
        return ckpt["epoch"]

    def train_epoch(self, epoch: int) -> float:
        """训练一个 epoch。"""
        self.model.train()
        total_loss = 0.0
        n_batches = len(self.train_loader)
        task_losses_sum = defaultdict(float)

        for batch_idx, (skeletons, labels, _) in enumerate(self.train_loader):
            # 移到设备
            skeletons = skeletons.to(self.device, non_blocking=True)
            labels = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}

            # 提取性别信息
            gender = None
            if "gender" in labels:
                gender = labels["gender"].squeeze(-1)
                del labels["gender"]

            self.optimizer.zero_grad()

            # 前向传播
            if self.use_amp and self.scaler is not None:
                with autocast():
                    pred_dict, aux_dict = self.model(skeletons, gender=gender)
                    loss_dict = self._compute_loss(pred_dict, labels, aux_dict, gender)
                    loss = loss_dict["total"]
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                pred_dict, aux_dict = self.model(skeletons, gender=gender)
                loss_dict = self._compute_loss(pred_dict, labels, aux_dict, gender)
                loss = loss_dict["total"]
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.optimizer.step()

            total_loss += loss.item()

            # 累积各任务损失
            for task, val in loss_dict.get("per_task", {}).items():
                task_losses_sum[task] += val.item()

            # 日志
            if batch_idx % self.log_interval == 0:
                self._log_batch(epoch, batch_idx, n_batches, loss.item())

        avg_loss = total_loss / n_batches

        # TensorBoard
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        for task, loss_sum in task_losses_sum.items():
            self.writer.add_scalar(f"Loss_train/{task}", loss_sum / n_batches, epoch)

        return avg_loss

    def validate_epoch(self, epoch: int = 0) -> Tuple[float, Dict]:
        """验证一个 epoch，返回 (avg_loss, metrics_dict)。"""
        self.model.eval()

        total_loss = 0.0
        n_batches = len(self.val_loader)

        # 收集所有预测和标签
        all_preds = defaultdict(list)
        all_labels = defaultdict(list)
        all_genders = []

        with torch.no_grad():
            for skeletons, labels, _ in self.val_loader:
                skeletons = skeletons.to(self.device, non_blocking=True)
                labels = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}

                gender = None
                if "gender" in labels:
                    gender = labels["gender"].squeeze(-1).cpu().numpy()
                    all_genders.append(gender)
                    gender_t = torch.from_numpy(gender).to(self.device) if isinstance(gender, np.ndarray) else gender
                    del labels["gender"]
                else:
                    gender_t = None

                pred_dict, aux_dict = self.model(skeletons, gender=gender_t)
                loss_dict = self._compute_loss(pred_dict, labels, aux_dict, gender_t)
                total_loss += loss_dict["total"].item()

                # 收集
                for task in self.tasks:
                    if task in pred_dict:
                        all_preds[task].append(pred_dict[task].cpu().numpy())
                    if task in labels:
                        all_labels[task].append(labels[task].cpu().numpy())

        avg_loss = total_loss / n_batches

        # 合并所有 batch
        merged_preds = {}
        merged_labels = {}
        for task in self.tasks:
            if task in all_preds:
                merged_preds[task] = np.concatenate(all_preds[task], axis=0)
            if task in all_labels:
                merged_labels[task] = np.concatenate(all_labels[task], axis=0)

        merged_gender = np.concatenate(all_genders, axis=0) if all_genders else None

        # 反标准化（预测和标签都需要反标准化以计算真实尺度的指标）
        if self.label_stats:
            merged_preds_raw = {}
            merged_labels_raw = {}
            for task in self.tasks:
                if task in merged_preds and task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    merged_preds_raw[task] = merged_preds[task] * std + mean
                else:
                    merged_preds_raw[task] = merged_preds[task]
                if task in merged_labels and task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    merged_labels_raw[task] = merged_labels[task] * std + mean
                else:
                    merged_labels_raw[task] = merged_labels[task]
        else:
            merged_preds_raw = merged_preds
            merged_labels_raw = merged_labels

        # 计算指标
        metrics = compute_metrics(
            merged_preds_raw, merged_labels_raw,
            gender=merged_gender,
            tasks=self.tasks,
        )

        # TensorBoard
        self.writer.add_scalar("Loss/val", avg_loss, epoch)
        for task, m in metrics.items():
            if task == "_average":
                continue
            for key in ["mae", "rmse", "pearson_r"]:
                if key in m and not np.isnan(m[key]):
                    self.writer.add_scalar(f"Metrics/{task}/{key}", m[key], epoch)

        # 记录平均指标
        avg_m = metrics.get("_average", {})
        if avg_m.get("mae") and not np.isnan(avg_m["mae"]):
            self.writer.add_scalar("Metrics/avg/mae", avg_m["mae"], epoch)
        if avg_m.get("pearson_r") and not np.isnan(avg_m["pearson_r"]):
            self.writer.add_scalar("Metrics/avg/pearson_r", avg_m["pearson_r"], epoch)

        return avg_loss, metrics

    def _compute_loss(
        self,
        pred_dict: Dict,
        labels: Dict,
        aux_dict: Dict,
        gender: Optional[torch.Tensor],
    ) -> Dict:
        """计算损失，自动处理同方差/普通 MSE。"""
        if self.use_uncertainty:
            sigma_dict = aux_dict.get("sigma", {})
            return self.criterion(pred_dict, labels, sigma_dict, gender)
        else:
            return self.criterion(pred_dict, labels, gender)

    def _log_batch(self, epoch: int, batch_idx: int, n_batches: int, loss: float):
        """打印批次级日志。"""
        lr = self.optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch:3d} [{batch_idx:3d}/{n_batches}] "
            f"loss={loss:.4f}  lr={lr:.2e}"
        )

    def train(self, resume_from: Optional[str] = None):
        """完整训练循环。"""
        start_epoch = 0

        # 恢复训练
        if resume_from is not None:
            start_epoch = self.load_checkpoint(resume_from) + 1
            print(f"从 epoch {start_epoch} 恢复训练")

        print(f"\n开始训练 ({self.epochs} epochs)")
        print("=" * 60)

        for epoch in range(start_epoch, self.epochs):
            epoch_start = time.time()

            # 训练
            train_loss = self.train_epoch(epoch)

            # 验证
            val_loss, val_metrics = self.validate_epoch(epoch)

            # 更新调度器
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            # 记录
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_metrics"].append(val_metrics)
            self.history["lr"].append(current_lr)

            elapsed = time.time() - epoch_start

            # 打印 Epoch 摘要
            avg_m = val_metrics.get("_average", {})
            avg_mae = avg_m.get("mae", float("nan"))
            avg_r = avg_m.get("pearson_r", float("nan"))

            print(
                f"Epoch {epoch:3d} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"avg_MAE={avg_mae:.3f} avg_R={avg_r:.3f} | "
                f"lr={current_lr:.2e} | {elapsed:.1f}s"
            )

            # 早停检查
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                print(f"  >> 新最佳模型! val_loss={val_loss:.4f}")
            else:
                self.epochs_without_improvement += 1

            # 保存检查点
            self.save_checkpoint(epoch, is_best=is_best)

            # 早停
            if self.epochs_without_improvement >= self.patience:
                print(f"\n早停: val_loss 在 {self.patience} 个 epoch 内未改善")
                print(f"最佳 epoch: {self.best_epoch}, 最佳 val_loss: {self.best_val_loss:.4f}")
                break

        print("\n训练完成！")
        print(f"最佳 val_loss: {self.best_val_loss:.4f} (epoch {self.best_epoch})")

        # 保存训练历史
        history_path = self.output_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            # 转换 numpy 值为 Python 原生类型
            history_serializable = {}
            for key, vals in self.history.items():
                if key == "val_metrics":
                    # val_metrics 包含 numpy 值，需要转换
                    serializable_metrics = []
                    for m in vals:
                        serializable_metrics.append({
                            k: {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                                for kk, vv in v.items()}
                            for k, v in m.items()
                        })
                    history_serializable[key] = serializable_metrics
                else:
                    history_serializable[key] = [
                        float(v) if isinstance(v, (np.floating, np.integer)) else v
                        for v in vals
                    ]
            json.dump(history_serializable, f, indent=2, ensure_ascii=False)

        # 打印最佳验证指标
        best_metrics = self.history["val_metrics"][self.best_epoch - start_epoch]
        print("\n最佳模型验证指标:")
        print(format_metrics(best_metrics))

        self.writer.close()

    def test(
        self,
        test_loader: DataLoader,
        checkpoint_path: Optional[str] = None,
    ) -> Dict:
        """在测试集上评估模型。"""
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"已加载检查点: {checkpoint_path}")

        self.model.eval()

        all_preds = defaultdict(list)
        all_labels = defaultdict(list)
        all_genders = []

        with torch.no_grad():
            for skeletons, labels, _ in test_loader:
                skeletons = skeletons.to(self.device, non_blocking=True)
                labels = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}

                gender = None
                if "gender" in labels:
                    gender = labels["gender"].squeeze(-1).cpu().numpy()
                    all_genders.append(gender)
                    gender_t = torch.from_numpy(gender).to(self.device)
                    del labels["gender"]
                else:
                    gender_t = None

                pred_dict, _ = self.model(skeletons, gender=gender_t)

                for task in self.tasks:
                    if task in pred_dict:
                        all_preds[task].append(pred_dict[task].cpu().numpy())
                    if task in labels:
                        all_labels[task].append(labels[task].cpu().numpy())

        # 合并
        merged_preds = {
            task: np.concatenate(all_preds[task], axis=0)
            for task in all_preds
        }
        merged_labels = {
            task: np.concatenate(all_labels[task], axis=0)
            for task in all_labels
        }
        merged_gender = np.concatenate(all_genders, axis=0) if all_genders else None

        # 反标准化
        if self.label_stats:
            merged_preds_raw = {}
            merged_labels_raw = {}
            for task in self.tasks:
                if task in merged_preds and task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    merged_preds_raw[task] = merged_preds[task] * std + mean
                else:
                    merged_preds_raw[task] = merged_preds[task]
                if task in merged_labels and task in self.label_stats:
                    mean = self.label_stats[task]["mean"]
                    std = self.label_stats[task]["std"]
                    merged_labels_raw[task] = merged_labels[task] * std + mean
                else:
                    merged_labels_raw[task] = merged_labels[task]
        else:
            merged_preds_raw = merged_preds
            merged_labels_raw = merged_labels

        metrics = compute_metrics(
            merged_preds_raw, merged_labels_raw,
            gender=merged_gender,
            tasks=self.tasks,
        )

        print("\n测试集指标:")
        print(format_metrics(metrics))

        return metrics
