"""
损失函数模块。

包含:
  - MultiTaskMSELoss: 多任务 MSE 损失，支持性别专属任务的掩码
  - HeteroscedasticLoss: 基于同方差不确定性的多任务损失 (Kendall et al.)
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# 任务适用性定义
FEMALE_ONLY_TASKS = {"800米跑", "仰卧起坐"}
MALE_ONLY_TASKS = {"1000米跑", "引体向上"}
COMMON_TASKS = {"肺活量", "50米跑", "立定跳远", "坐位体前屈"}


def build_loss_mask(
    labels: Dict[str, torch.Tensor],
    gender: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """构建每个任务的损失掩码。

    掩码规则:
    - 标签为 NaN → mask=0 (缺失标签)
    - 女生专属任务且 gender=1 (男) → mask=0
    - 男生专属任务且 gender=0 (女) → mask=0
    - 其他 → mask=1

    Args:
        labels: {task: (B, 1)} 标签值
        gender: (B,) 性别张量, 0=女, 1=男; None 则不按性别过滤

    Returns:
        {task: (B, 1)} 掩码张量 (1=有效, 0=忽略)
    """
    B = next(iter(labels.values())).shape[0]
    mask = {}

    for task, val in labels.items():
        # NaN 掩码
        valid = ~torch.isnan(val)  # (B, 1)

        # 性别掩码
        if gender is not None:
            if task in FEMALE_ONLY_TASKS:
                # 女生专属: 只对 gender==0 (女) 有效
                gender_mask = (gender == 0).float().view(B, 1).to(val.device)
                valid = valid & (gender_mask > 0.5)
            elif task in MALE_ONLY_TASKS:
                # 男生专属: 只对 gender==1 (男) 有效
                gender_mask = (gender == 1).float().view(B, 1).to(val.device)
                valid = valid & (gender_mask > 0.5)

        mask[task] = valid.float()

    return mask


class MultiTaskMSELoss(nn.Module):
    """多任务 MSE 损失。

    支持:
    - 按性别掩码 (性别专属任务只对相应性别计算损失)
    - 按任务加权 (task_weights)
    - NaN 标签自动忽略
    """

    def __init__(
        self,
        tasks: List[str],
        task_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.tasks = tasks

        # 默认等权
        if task_weights is None:
            task_weights = {t: 1.0 for t in tasks}
        self.task_weights = task_weights

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        gender: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            predictions: {task: (B, 1)} 预测值
            labels:      {task: (B, 1)} 真实值
            gender:      (B,) 性别 (0=女, 1=男), None 则不区分

        Returns:
            {"total": total_loss (scalar),
             task_losses: {task: per_task_loss (scalar)},
             num_valid_per_task: {task: int}}
        """
        mask = build_loss_mask(labels, gender)

        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        per_task_losses = {}
        num_valid_per_task = {}

        for task in self.tasks:
            pred = predictions[task]  # (B, 1)
            label = labels[task]      # (B, 1)
            m = mask[task]            # (B, 1)

            n_valid = m.sum()
            if n_valid > 0:
                # 安全的 MSE (用 nan_to_num 处理 NaN)
                label_clean = torch.nan_to_num(label, nan=0.0)
                sq_error = (pred - label_clean) ** 2
                masked_mse = (sq_error * m).sum() / n_valid
            else:
                masked_mse = torch.tensor(0.0, device=pred.device)

            weight = self.task_weights.get(task, 1.0)
            total_loss = total_loss + weight * masked_mse
            per_task_losses[task] = masked_mse.detach()
            num_valid_per_task[task] = int(n_valid.item())

        # 除以有效任务数取平均
        n_active = sum(1 for v in num_valid_per_task.values() if v > 0)
        if n_active > 0:
            total_loss = total_loss / n_active

        return {
            "total": total_loss,
            "per_task": per_task_losses,
            "num_valid": num_valid_per_task,
        }


class HeteroscedasticLoss(nn.Module):
    """基于同方差不确定性的多任务损失 (Kendall et al., CVPR 2018)。

    L = Σ [ L_task / (2 * σ²) + log(σ) ]

    其中 σ 是每个任务的可学习不确定性参数。
    允许模型自动平衡不同尺度任务之间的权重。

    注意：仅在 regressor.use_uncertainty=True 时使用。
    """

    def __init__(self, tasks: List[str]):
        super().__init__()
        self.tasks = tasks

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        log_sigma: Dict[str, torch.Tensor],
        gender: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            predictions: {task: (B, 1)}
            labels:      {task: (B, 1)}
            log_sigma:   {task: (1,)} 可学习 log(σ) 参数
            gender:      (B,)

        Returns:
            {"total": total_loss, "per_task": {...}}
        """
        mask = build_loss_mask(labels, gender)
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        per_task_losses = {}
        num_valid_per_task = {}

        for task in self.tasks:
            pred = predictions[task]
            label = labels[task]
            m = mask[task]
            sigma = log_sigma[task]

            n_valid = m.sum()
            if n_valid > 0:
                label_clean = torch.nan_to_num(label, nan=0.0)
                mse = ((pred - label_clean) ** 2 * m).sum() / n_valid

                # 不确定性加权: mse / (2*sigma²) + log(sigma)
                precision = torch.exp(-sigma)  # 1/sigma²
                loss = 0.5 * precision * mse + 0.5 * sigma.squeeze()
            else:
                loss = torch.tensor(0.0, device=pred.device)

            total_loss = total_loss + loss
            per_task_losses[task] = mse.detach() if n_valid > 0 else loss.detach()
            num_valid_per_task[task] = int(n_valid.item())

        return {
            "total": total_loss,
            "per_task": per_task_losses,
            "num_valid": num_valid_per_task,
        }


# ============================================================
# 阶段二: 软先验组合损失
# ============================================================

class SoftPriorLoss(nn.Module):
    """阶段二的组合损失函数。

    L_total = L_mse (主任务)
            + λ_aux * L_aux (辅助任务 MSE)
            + λ_corr * L_corr (相关性正则)
            + λ_prior * L_prior (分布先验)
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

        self.main_loss = MultiTaskMSELoss(tasks)
        self.aux_loss = MultiTaskMSELoss(self.aux_tasks)

        from src.models.soft_prior import CorrelationRegularizer, PriorLoss

        self.corr_reg = CorrelationRegularizer()

        if prior_means is not None and prior_stds is not None:
            self.prior_loss = PriorLoss(prior_means, prior_stds)
        else:
            self.prior_loss = None

        self.weights = loss_weights or {
            "main": 1.0, "aux": 0.3, "corr": 0.1, "prior": 0.05,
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

        # 1. 主任务损失
        main_loss_dict = self.main_loss(predictions, labels, gender)
        loss_total = loss_total + self.weights["main"] * main_loss_dict["total"]
        result["main"] = main_loss_dict["total"].detach()
        result["per_task"] = main_loss_dict["per_task"]

        # 2. 辅助任务损失
        aux_preds = aux_dict.get("aux_preds", {})
        if aux_preds and self.weights.get("aux", 0) > 0:
            aux_labels = {t: labels.get(t) for t in self.aux_tasks if t in labels}
            if aux_labels:
                aux_labels_clean = {t: v for t, v in aux_labels.items() if v is not None}
                if aux_labels_clean:
                    aux_loss_dict = self.aux_loss(aux_preds, aux_labels_clean)
                    loss_total = loss_total + self.weights["aux"] * aux_loss_dict["total"]
                    result["aux"] = aux_loss_dict["total"].detach()

        # 3. 相关性正则
        if self.weights.get("corr", 0) > 0:
            corr_loss = self.corr_reg.compute(predictions)
            loss_total = loss_total + self.weights["corr"] * corr_loss
            result["corr"] = corr_loss.detach()

        # 4. 分布先验
        if self.prior_loss is not None and self.weights.get("prior", 0) > 0:
            prior_loss = self.prior_loss(predictions)
            loss_total = loss_total + self.weights["prior"] * prior_loss
            result["prior"] = prior_loss.detach()

        result["total"] = loss_total
        return result
