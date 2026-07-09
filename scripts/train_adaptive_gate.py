#!/usr/bin/env python3
"""
Step 3: 训练自适应门控模型 (GatedModel)

在基线模型基础上引入 LeAP-inspired 自适应门控：
  - 时空特征分组 (时间片段 × 关节分组)
  - 可学习置换门控
  - 自适应正则化 (置换散度 × 门控值)

用法:
    python scripts/train_adaptive_gate.py [--config CONFIG]
"""

import argparse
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
from src.models.regressor import MultiTaskRegressor, BaselineModel
from src.models.gate_module import GatedEncoder
from src.training.losses import MultiTaskMSELoss
from src.training.metrics import compute_metrics, format_metrics


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(config: Dict, tasks: List[str]) -> BaselineModel:
    enc_cfg = config["model"]["encoder"]
    gate_cfg = config["model"]["gate"]
    reg_cfg = config["model"]["regressor"]

    base_encoder = BaseEncoder(
        in_channels=enc_cfg.get("in_channels", 3),
        embed_dim=enc_cfg.get("embed_dim", 64),
        latent_dim=enc_cfg.get("latent_dim", 256),
        temporal_stride=enc_cfg.get("temporal_stride", 6),
        num_temporal_layers=enc_cfg.get("num_temporal_layers", 3),
        num_spatial_layers=enc_cfg.get("num_spatial_layers", 2),
        temporal_kernel_size=enc_cfg.get("temporal_kernel_size", 5),
        dropout=enc_cfg.get("dropout", 0.1),
    )

    gated_encoder = GatedEncoder(
        base_encoder=base_encoder,
        n_time_groups=gate_cfg.get("n_time_groups", 6),
        joint_groups=gate_cfg.get("joint_groups"),
        gate_temperature=gate_cfg.get("temperature", 5.0),
        gate_alpha=gate_cfg.get("alpha", 0.01),
        gate_ema_momentum=gate_cfg.get("ema_momentum", 0.99),
    )

    regressor = MultiTaskRegressor(
        latent_dim=reg_cfg.get("latent_dim", 256),
        hidden_dim=reg_cfg.get("hidden_dim", 256),
        tasks=tasks,
        num_shared_layers=reg_cfg.get("num_shared_layers", 2),
        use_uncertainty=reg_cfg.get("use_uncertainty", False),
        dropout=reg_cfg.get("dropout", 0.1),
    )

    return BaselineModel(gated_encoder, regressor)


class GateTrainer:
    """阶段三自适应门控训练器。"""

    def __init__(
        self,
        model: BaselineModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        config: Dict,
        output_dir: str,
        device: str = "cuda",
        tasks: List[str] = None,
        label_stats: Dict = None,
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
        self.gate_loss_weight = train_cfg.get("gate_loss_weight", 0.01)

        self.criterion = MultiTaskMSELoss(self.tasks)

        self.scheduler = self._build_scheduler()
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

        print(f"门控组数: {self.model.encoder.gate_module.n_groups}")
        print(f"门控损失权重: {self.gate_loss_weight}")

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
            self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs],
        )

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        gate_losses = 0.0
        n_batches = len(self.train_loader)

        for batch_idx, (skeletons, labels, _) in enumerate(self.train_loader):
            skeletons = skeletons.to(self.device, non_blocking=True)
            labels = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}
            gender = None

            self.optimizer.zero_grad()
            pred_dict, aux_dict = self.model(skeletons, gender=gender)

            loss_dict = self.criterion(pred_dict, labels, gender)
            loss = loss_dict["total"]

            # 门控正则化
            gate_reg = aux_dict.get("gate_reg_loss", torch.tensor(0.0, device=self.device))
            loss = loss + self.gate_loss_weight * gate_reg

            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_loss += loss.item()
            gate_losses += gate_reg.item()

            if batch_idx % self.log_interval == 0:
                gates = aux_dict.get("gates", torch.zeros(1))
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"  Epoch {epoch:3d} [{batch_idx:2d}/{n_batches}] "
                      f"loss={loss.item():.4f} gate_reg={gate_reg.item():.4f} "
                      f"gate_mean={gates.mean().item():.3f} lr={lr:.2e}")

        avg_loss = total_loss / n_batches
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        self.writer.add_scalar("Gate/train_reg", gate_losses / n_batches, epoch)
        return avg_loss

    def validate_epoch(self, epoch: int) -> Tuple[float, Dict]:
        self.model.eval()
        total_loss = 0.0
        all_preds = defaultdict(list)
        all_labels = defaultdict(list)

        with torch.no_grad():
            for skeletons, labels, _ in self.val_loader:
                skeletons = skeletons.to(self.device, non_blocking=True)
                labels_gpu = {t: v.to(self.device, non_blocking=True) for t, v in labels.items()}
                pred_dict, aux_dict = self.model(skeletons)
                loss_dict = self.criterion(pred_dict, labels_gpu)
                total_loss += loss_dict["total"].item()
                for task in self.tasks:
                    if task in pred_dict:
                        all_preds[task].append(pred_dict[task].cpu().numpy())
                    if task in labels:
                        all_labels[task].append(labels_gpu[task].cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)
        merged_preds, merged_labels = {}, {}
        for task in self.tasks:
            if task in all_preds:
                pred = np.concatenate(all_preds[task], axis=0)
                lab = np.concatenate(all_labels[task], axis=0)
                if task in self.label_stats:
                    m, s = self.label_stats[task]["mean"], self.label_stats[task]["std"]
                    merged_preds[task] = pred * s + m
                    merged_labels[task] = lab * s + m
                else:
                    merged_preds[task] = pred
                    merged_labels[task] = lab
        metrics = compute_metrics(merged_preds, merged_labels, tasks=self.tasks)
        self.writer.add_scalar("Loss/val", avg_loss, epoch)

        # 记录门控值
        self.writer.add_histogram("Gate/values", self.model.encoder.gate_module.get_gate_values(), epoch)

        return avg_loss, metrics

    def _save(self, epoch: int, is_best: bool = False):
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "label_stats": self.label_stats,
            "gates": self.model.encoder.gate_module.get_gate_values().tolist(),
            "gate_ema_delta": self.model.encoder.gate_module.ema_delta.tolist(),
        }
        if is_best:
            torch.save(ckpt, self.output_dir / "best_model.pt")
        torch.save(ckpt, self.output_dir / "last_model.pt")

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

            # 打印门控值
            gates = self.model.encoder.gate_module.get_gate_values()
            top3 = gates.argsort(descending=True)[:3].tolist()
            print(f"Epoch {epoch:3d} | tr={train_loss:.4f} val={val_loss:.4f} | "
                  f"MAE={avg_m.get('mae', float('nan')):.3f} "
                  f"R={avg_m.get('pearson_r', float('nan')):.3f} | "
                  f"lr={lr:.2e} | top_gates={top3} | {elapsed:.1f}s")

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                self._save(epoch, is_best=True)
                print(f"  >> 新最佳! val={val_loss:.4f}")
            else:
                self.epochs_without_improvement += 1
                if epoch % self.config["training"].get("save_freq", 10) == 0:
                    self._save(epoch)

            if self.epochs_without_improvement >= self.patience:
                print(f"\n早停 (最佳: epoch {self.best_epoch}, val={self.best_val_loss:.4f})")
                break

        # 最终门控分析
        print("\n" + "=" * 60)
        print("门控值分析 (Gate Analysis)")
        print("=" * 60)
        gates = self.model.encoder.gate_module.get_gate_values()
        time_groups = self.model.encoder.splitter.n_time_groups
        joint_names = list(self.model.encoder.splitter.joint_groups.keys())
        rankings = self.model.encoder.gate_module.get_gate_rankings()
        for rank, idx in enumerate(rankings):
            t_idx = idx // len(joint_names)
            j_idx = idx % len(joint_names)
            g_val = gates[idx].item()
            bar = "█" * int(g_val * 20) + "░" * (20 - int(g_val * 20))
            print(f"  #{rank+1:2d}  t={t_idx} {joint_names[j_idx]:12s}  "
                  f"g={g_val:.3f}  [{bar}]")

        self.writer.close()

    def test(self, test_loader: DataLoader, checkpoint_path: str = None) -> Dict:
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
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
                    m, s = self.label_stats[task]["mean"], self.label_stats[task]["std"]
                    merged_preds[task] = pred * s + m
                    merged_labels[task] = lab * s + m
                else:
                    merged_preds[task] = pred
                    merged_labels[task] = lab
        metrics = compute_metrics(merged_preds, merged_labels, tasks=self.tasks)
        print("\n测试集指标:")
        print(format_metrics(metrics))
        return metrics


def main():
    parser = argparse.ArgumentParser(description="Step 3: 训练自适应门控模型")
    parser.add_argument("--config", type=str, default="configs/adaptive_gate.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.batch_size: config["training"]["batch_size"] = args.batch_size
    if args.lr: config["training"]["lr"] = args.lr
    if args.epochs: config["training"]["epochs"] = args.epochs

    seed = args.seed or config["experiment"]["seed"]
    set_seed(seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = config["data"]
    tasks = data_cfg["tasks"]
    processed_dir = str(PROJECT_ROOT / data_cfg["processed_dir"])
    metadata_path = str(PROJECT_ROOT / data_cfg["metadata_path"])
    splits_dir = str(PROJECT_ROOT / data_cfg["splits_dir"])

    aug_cfg = config.get("augmentation", {})
    norm = data_cfg.get("normalize_labels", True)

    train_ds = JumpRopeDataset(
        split_file=str(Path(splits_dir) / "train.json"),
        metadata_path=metadata_path, processed_dir=processed_dir,
        tasks=tasks, augment=True, augment_config=aug_cfg, normalize_labels=norm,
    )
    label_stats = train_ds.get_label_stats()
    val_ds = JumpRopeDataset(
        split_file=str(Path(splits_dir) / "val.json"),
        metadata_path=metadata_path, processed_dir=processed_dir,
        tasks=tasks, augment=False, normalize_labels=norm, label_stats=label_stats,
    )
    test_ds = JumpRopeDataset(
        split_file=str(Path(splits_dir) / "test.json"),
        metadata_path=metadata_path, processed_dir=processed_dir,
        tasks=tasks, augment=False, normalize_labels=norm, label_stats=label_stats,
    )

    B = config["training"]["batch_size"]
    nw = config["training"].get("num_workers", 2)
    train_loader = DataLoader(train_ds, batch_size=B, shuffle=True,
                              num_workers=nw, pin_memory=True, collate_fn=collate_fn,
                              persistent_workers=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=B, shuffle=False,
                            num_workers=nw, pin_memory=True, collate_fn=collate_fn,
                            persistent_workers=(nw > 0))
    test_loader = DataLoader(test_ds, batch_size=B, shuffle=False,
                             num_workers=nw, pin_memory=True, collate_fn=collate_fn)

    model = build_model(config, tasks)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )

    output_dir = args.output_dir or config["experiment"]["output_dir"]
    output_dir = f"{output_dir}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    trainer = GateTrainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, config=config, output_dir=output_dir,
        device=device, tasks=tasks, label_stats=label_stats,
    )

    if args.test_only:
        ckpt = args.checkpoint or os.path.join(output_dir, "best_model.pt")
        trainer.test(test_loader, checkpoint_path=ckpt)
    else:
        trainer.train()
        print("\n在测试集上评估最佳模型...")
        trainer.test(test_loader, checkpoint_path=os.path.join(output_dir, "best_model.pt"))


if __name__ == "__main__":
    main()
