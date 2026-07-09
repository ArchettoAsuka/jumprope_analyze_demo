#!/usr/bin/env python3
"""
Step 1: 训练基线模型 (BaseEncoder + MultiTaskRegressor)

用法:
    python scripts/train_baseline.py [--config CONFIG] [--device DEVICE] [--resume CHECKPOINT]

示例:
    # 默认配置
    python scripts/train_baseline.py

    # 自定义配置
    python scripts/train_baseline.py --config configs/baseline.yaml --device cuda:0

    # 从检查点恢复训练
    python scripts/train_baseline.py --resume outputs/baseline/checkpoint_epoch050.pt
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import JumpRopeDataset, collate_fn
from src.models.encoder import BaseEncoder
from src.models.regressor import MultiTaskRegressor, BaselineModel
from src.training.trainer import Trainer


def set_seed(seed: int):
    """固定所有随机种子以确保可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> Dict:
    """加载 YAML 配置文件。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def merge_config_with_args(config: Dict, args: argparse.Namespace) -> Dict:
    """用命令行参数覆盖配置。"""
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["lr"] = args.lr
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = args.output_dir
    if args.seed is not None:
        config["experiment"]["seed"] = args.seed
    return config


def build_model(config: Dict, tasks: List[str]) -> BaselineModel:
    """从配置构建基线模型。"""
    enc_cfg = config["model"]["encoder"]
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

    regressor = MultiTaskRegressor(
        latent_dim=reg_cfg.get("latent_dim", 256),
        hidden_dim=reg_cfg.get("hidden_dim", 256),
        tasks=tasks,
        num_shared_layers=reg_cfg.get("num_shared_layers", 2),
        use_uncertainty=reg_cfg.get("use_uncertainty", False),
        dropout=reg_cfg.get("dropout", 0.1),
    )

    model = BaselineModel(encoder, regressor)
    return model


def build_optimizer(model: BaselineModel, config: Dict) -> optim.Optimizer:
    """构建 AdamW 优化器。"""
    train_cfg = config["training"]
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg.get("lr", 2e-4),
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )
    return optimizer


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser(
        description="Step 1: 训练基线模型 (BaseEncoder + MultiTaskRegressor)"
    )
    parser.add_argument(
        "--config", type=str, default="configs/baseline.yaml",
        help="YAML 配置文件路径 (default: configs/baseline.yaml)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="设备 (cuda/cuda:0/cpu, default: 自动检测)"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="从检查点恢复训练"
    )
    parser.add_argument(
        "--test_only", action="store_true",
        help="仅运行测试评估"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="用于测试的检查点路径"
    )

    # 命令行覆盖参数
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()

    # ---- 加载配置 ----
    config = load_config(args.config)
    config = merge_config_with_args(config, args)

    # ---- 设置 ----
    seed = config["experiment"]["seed"]
    set_seed(seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ---- 数据 ----
    data_cfg = config["data"]
    tasks = data_cfg.get("tasks", None)
    processed_dir = str(PROJECT_ROOT / data_cfg["processed_dir"])
    metadata_path = str(PROJECT_ROOT / data_cfg["metadata_path"])
    splits_dir = str(PROJECT_ROOT / data_cfg["splits_dir"])
    train_split = str(Path(splits_dir) / "train.json")
    val_split = str(Path(splits_dir) / "val.json")
    test_split = str(Path(splits_dir) / "test.json")

    aug_cfg = config.get("augmentation", {})
    normalize_labels = data_cfg.get("normalize_labels", True)

    # ---- 数据集 ----
    train_dataset = JumpRopeDataset(
        split_file=train_split,
        metadata_path=metadata_path,
        processed_dir=processed_dir,
        tasks=tasks,
        augment=True,
        augment_config=aug_cfg,
        normalize_labels=normalize_labels,
    )
    label_stats = train_dataset.get_label_stats()

    val_dataset = JumpRopeDataset(
        split_file=val_split,
        metadata_path=metadata_path,
        processed_dir=processed_dir,
        tasks=tasks,
        augment=False,
        normalize_labels=normalize_labels,
        label_stats=label_stats,
    )
    test_dataset = JumpRopeDataset(
        split_file=test_split,
        metadata_path=metadata_path,
        processed_dir=processed_dir,
        tasks=tasks,
        augment=False,
        normalize_labels=normalize_labels,
        label_stats=label_stats,
    )

    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")

    batch_size = config["training"]["batch_size"]
    num_workers = config["training"].get("num_workers", 2)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
    )

    # ---- 模型 ----
    model = build_model(config, tasks)
    n_params = count_parameters(model)
    print(f"\n模型参数量: {n_params:,}")
    print(f"  编码器: {count_parameters(model.encoder):,}")
    print(f"  回归器: {count_parameters(model.regressor):,}")

    model = model.to(device)

    # ---- 优化器 ----
    optimizer = build_optimizer(model, config)

    # ---- 输出目录 ----
    output_dir = config["experiment"].get("output_dir", "outputs/baseline")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{output_dir}_{timestamp}"
    output_dir = str(PROJECT_ROOT / output_dir)

    # ---- 保存配置 ----
    os.makedirs(output_dir, exist_ok=True)
    config_path_out = os.path.join(output_dir, "config.yaml")
    with open(config_path_out, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    # ---- 训练器 ----
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        config=config,
        output_dir=output_dir,
        device=device,
        tasks=tasks,
    )

    # ---- 训练或测试 ----
    if args.test_only:
        ckpt_path = args.checkpoint or os.path.join(output_dir, "best_model.pt")
        trainer.test(test_loader, checkpoint_path=ckpt_path)
    else:
        trainer.train(resume_from=args.resume)

        # ---- 训练结束后在测试集上评估 ----
        print("\n" + "=" * 60)
        print("加载最佳模型并在测试集上评估...")
        best_ckpt = os.path.join(output_dir, "best_model.pt")
        trainer.test(test_loader, checkpoint_path=best_ckpt)


if __name__ == "__main__":
    main()
