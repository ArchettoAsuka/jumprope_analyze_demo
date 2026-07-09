"""
PAVE-Net 风格的多任务回归头 (MultiTaskRegressor)

将隐向量 z 映射为各项体测成绩的预测值。
设计遵循 PAVE-Net 的共享主干 + 任务专属分支模式：

  - Shared FFN (2层): 所有任务共享的特征变换
  - Task-specific heads: 每个任务一个独立的线性层
  - 可选: 每个任务学习一个不确定性 log_sigma (用于异方差损失)

参考: PAVE-Net (Pose-Aware Video Transformer Network, arXiv 2511.13208v2)
"""

from __future__ import annotations  # 延迟类型注解求值，避免循环导入

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# 默认任务列表（与预处理阶段保持一致）
DEFAULT_TASKS = [
    "肺活量",          # 肺活量 (ml)
    "50米跑",          # 50米跑 (秒, 越小越好)
    "立定跳远",        # 立定跳远 (cm)
    "坐位体前屈",      # 坐位体前屈 (cm)
    "800米跑",         # 800米跑 (秒, 仅女生, 越小越好)
    "1000米跑",        # 1000米跑 (秒, 仅男生, 越小越好)
    "仰卧起坐",        # 一分钟仰卧起坐 (次, 仅女生)
    "引体向上",        # 引体向上 (次, 仅男生)
]

# 性别专属任务
FEMALE_ONLY_TASKS = {"800米跑", "仰卧起坐"}
MALE_ONLY_TASKS = {"1000米跑", "引体向上"}
COMMON_TASKS = {"肺活量", "50米跑", "立定跳远", "坐位体前屈"}


class MultiTaskRegressor(nn.Module):
    """多任务回归头：共享隐层 + 任务专属线性头。

    支持可选的同方差不确定性加权（Kendall et al., CVPR 2018）：
    每个任务学习一个 log(sigma²)，损失为 L_task / (2*sigma²) + log(sigma)。

    Args:
        latent_dim: 输入隐向量维度
        hidden_dim: 共享全连接层宽度
        tasks: 任务名称列表
        num_shared_layers: 共享层数 (1 或 2)
        use_uncertainty: 是否学习每个任务的不确定性 (log_sigma)
        dropout: Dropout 概率
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        tasks: Optional[List[str]] = None,
        num_shared_layers: int = 2,
        use_uncertainty: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tasks = tasks if tasks is not None else DEFAULT_TASKS
        self.num_tasks = len(self.tasks)
        self.use_uncertainty = use_uncertainty

        # ---- 共享主干 ----
        if num_shared_layers == 1:
            self.shared = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            shared_out_dim = hidden_dim
        elif num_shared_layers == 2:
            self.shared = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            shared_out_dim = hidden_dim
        else:
            raise ValueError(f"num_shared_layers must be 1 or 2, got {num_shared_layers}")

        # ---- 任务专属头 ----
        self.task_heads = nn.ModuleDict({
            task: nn.Linear(shared_out_dim, 1)
            for task in self.tasks
        })

        # ---- 可选的同方差不确定性 ----
        if use_uncertainty:
            # log_sigma: 每个任务一个可学习标量
            self.log_sigma = nn.ParameterDict({
                task: nn.Parameter(torch.zeros(1))
                for task in self.tasks
            })
        else:
            self.log_sigma = None

        self._init_weights()

    def _init_weights(self):
        for m in self.shared.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        for head in self.task_heads.values():
            nn.init.xavier_uniform_(head.weight)
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def forward(
        self,
        z: torch.Tensor,
        gender: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Args:
            z:      (B, latent_dim) 隐向量
            gender: (B,) 性别张量, 0=女, 1=男 (可选，暂未使用)

        Returns:
            pred_dict: {task_name: (B, 1) tensor}
            aux_dict:  {log_sigma, shared_features, ...}
        """
        # 共享变换
        shared = self.shared(z)  # (B, hidden_dim)

        # 各任务预测
        pred_dict = {}
        for task in self.tasks:
            pred_dict[task] = self.task_heads[task](shared)  # (B, 1)

        # 不确定性
        aux_dict = {"shared_features": shared}

        if self.use_uncertainty and self.log_sigma is not None:
            sigma_dict = {
                task: F.softplus(self.log_sigma[task])
                for task in self.tasks
            }
            aux_dict["sigma"] = sigma_dict

        return pred_dict, aux_dict

    def predict_mean(
        self,
        z: torch.Tensor,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """仅返回预测值（不加辅助信息），用于推理。

        Args:
            z: (B, latent_dim) 隐向量
            tasks: 可选，指定要预测的任务子集

        Returns:
            {task: (B, 1) tensor}
        """
        pred_dict, _ = self.forward(z)
        if tasks is not None:
            pred_dict = {t: pred_dict[t] for t in tasks}
        return pred_dict


# ============================================================
# 完整的基线模型 (Encoder + Regressor)
# ============================================================

class BaselineModel(nn.Module):
    """阶段一基线模型：BaseEncoder + MultiTaskRegressor。

    将骨架序列输入编码器得到隐向量，再通过多任务回归头输出各项体测成绩预测。

    遵循项目约定: forward() 返回 (pred_dict, aux_dict)

    Args:
        encoder: BaseEncoder 实例
        regressor: MultiTaskRegressor 实例
        tasks: 任务名称列表
    """

    def __init__(
        self,
        encoder: BaseEncoder,
        regressor: MultiTaskRegressor,
    ):
        super().__init__()
        self.encoder = encoder
        self.regressor = regressor
        self.tasks = regressor.tasks

    def forward(
        self,
        x: torch.Tensor,
        gender: Optional[torch.Tensor] = None,
        return_encoder_aux: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Args:
            x: (B, T, V, C) 骨架序列
            gender: (B,) 性别张量 (可选)
            return_encoder_aux: 是否返回编码器的中间特征

        Returns:
            pred_dict: {task_name: (B, 1) tensor}  预测值
            aux_dict:  编码器和回归头的辅助信息
        """
        z, encoder_aux = self.encoder(x, return_intermediate=return_encoder_aux)
        pred_dict, reg_aux = self.regressor(z, gender)

        # 合并辅助信息（encoder_aux 总是包含门控值等关键信息）
        aux_dict = {
            "z": z,
            **encoder_aux,   # gates, gate_reg_loss, etc.
            **reg_aux,       # shared_features, sigma, etc.
        }

        return pred_dict, aux_dict
