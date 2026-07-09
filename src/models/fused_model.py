"""
阶段四融合模型 (FusedModel)

将软先验约束与自适应门控结合:
  1. GatedEncoder: 时空门控特征选择
  2. DecouplingHead: 隐向量解耦 (耐力/爆发力/协调)
  3. MultiTaskRegressor: 多任务回归

总损失:
  L_total = L_mse + λ_aux·L_aux + λ_corr·L_corr + λ_prior·L_prior + λ_gate·L_gate
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .encoder import BaseEncoder
from .regressor import MultiTaskRegressor
from .soft_prior import DecouplingHead
from .gate_module import GatedEncoder


class FusedModel(nn.Module):
    """阶段四融合模型。

    架构:
      Skeleton → GatedEncoder → DecouplingHead → MultiTaskRegressor → Predictions
                   │                  │
                   ├→ gate info       ├→ subspaces
                   └→ gate_reg_loss   └→ aux_preds

    forward() 返回 (pred_dict, aux_dict)，符合项目约定。
    """

    def __init__(
        self,
        gated_encoder: GatedEncoder,
        decoupling: DecouplingHead,
        regressor: MultiTaskRegressor,
    ):
        super().__init__()
        self.encoder = gated_encoder
        self.decoupling = decoupling
        self.regressor = regressor
        self.tasks = regressor.tasks

    def forward(
        self,
        x: torch.Tensor,
        return_intermediate: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Args:
            x: (B, T, V, C) 骨架序列

        Returns:
            pred_dict: {task: (B, 1)}
            aux_dict:  完整辅助信息 (门控 + 解耦 + 回归)
        """
        # 1. 门控编码
        z, encoder_aux = self.encoder(x, return_intermediate=return_intermediate)

        # 2. 解耦
        z_decoupled, subspaces, aux_preds = self.decoupling(z)

        # 3. 回归
        pred_dict, reg_aux = self.regressor(z_decoupled)

        # 合并辅助信息
        aux_dict = {
            "z_original": z,
            "z_decoupled": z_decoupled,
            "subspaces": subspaces,
            "aux_preds": aux_preds,
            **encoder_aux,   # gates, gate_reg_loss, etc.
            **reg_aux,       # shared_features, sigma
        }

        return pred_dict, aux_dict


# ============================================================
# 融合损失函数
# ============================================================

class FusedLoss(nn.Module):
    """阶段四融合损失。

    L_total = w_main·L_mse + w_aux·L_aux + w_corr·L_corr + w_prior·L_prior + w_gate·L_gate
    """

    def __init__(
        self,
        tasks: List[str],
        aux_tasks: List[str] = None,
        prior_means: Dict[str, float] = None,
        prior_stds: Dict[str, float] = None,
        loss_weights: Dict[str, float] = None,
    ):
        super().__init__()
        self.tasks = tasks
        self.aux_tasks = aux_tasks or ["decay_rate", "jump_height", "coordination"]

        from src.training.losses import MultiTaskMSELoss
        from src.models.soft_prior import CorrelationRegularizer, PriorLoss

        self.main_loss = MultiTaskMSELoss(tasks)
        self.aux_loss = MultiTaskMSELoss(self.aux_tasks)
        self.corr_reg = CorrelationRegularizer()

        if prior_means is not None and prior_stds is not None:
            self.prior_loss = PriorLoss(prior_means, prior_stds)
        else:
            self.prior_loss = None

        self.weights = loss_weights or {
            "main": 1.0, "aux": 0.3, "corr": 0.1, "prior": 0.05, "gate": 0.01,
        }

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        aux_dict: Dict,
        gender: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = next(iter(predictions.values())).device
        loss_total = torch.tensor(0.0, device=device)
        result = {}

        # 1. 主任务
        main = self.main_loss(predictions, labels, gender)
        loss_total = loss_total + self.weights["main"] * main["total"]
        result["main"] = main["total"].detach()
        result["per_task"] = main["per_task"]

        # 2. 辅助任务
        aux_preds = aux_dict.get("aux_preds", {})
        if aux_preds and self.weights.get("aux", 0) > 0:
            aux_labels = {t: labels.get(t) for t in self.aux_tasks if t in labels}
            aux_labels = {t: v for t, v in aux_labels.items() if v is not None}
            if aux_labels:
                aux = self.aux_loss(aux_preds, aux_labels)
                loss_total = loss_total + self.weights["aux"] * aux["total"]
                result["aux"] = aux["total"].detach()

        # 3. 相关性正则
        if self.weights.get("corr", 0) > 0:
            corr = self.corr_reg.compute(predictions)
            loss_total = loss_total + self.weights["corr"] * corr
            result["corr"] = corr.detach()

        # 4. 分布先验
        if self.prior_loss is not None and self.weights.get("prior", 0) > 0:
            prior = self.prior_loss(predictions)
            loss_total = loss_total + self.weights["prior"] * prior
            result["prior"] = prior.detach()

        # 5. 门控正则
        gate_loss = aux_dict.get("gate_reg_loss", torch.tensor(0.0, device=device))
        if self.weights.get("gate", 0) > 0:
            loss_total = loss_total + self.weights["gate"] * gate_loss
            result["gate"] = gate_loss.detach()

        result["total"] = loss_total
        return result
