"""
自适应门控模块 (Stage 3) — LeAP-inspired

将骨架时空特征按 (时间段, 关节组) 分组，使用可学习置换门控
自动识别对预测体能最重要的时空片段。

核心机制 (来自 LeAP, arXiv 2606.01111v2):
  1. 对每组特征 x_i，沿 batch 维度打乱得到 x_i'
  2. 学习门控 g_i ∈ (0,1)，融合: x̃_i = g_i·x_i + (1-g_i)·sg(x_i')
  3. 计算置换散度 Δ_i = ||x_i - x_i'||₂，EMA 平滑得 Δ̄_i
  4. 自适应正则: L_gate = α · Σ(Δ̄_i · g_i)

解释:
  - g_i → 1: 模型依赖该组原始特征 (重要)
  - g_i → 0: 模型对该组特征不敏感 (冗余)
  - 置换散度大的组有更大惩罚，公平竞争不同幅度的特征组
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import BaseEncoder


# ============================================================
# 时空特征分组
# ============================================================

class FeatureGroupSplitter(nn.Module):
    """将编码器融合特征按 (时间段, 关节组) 切分为多个特征组。

    输入: 编码器融合特征 x_fused (B, T', V, D)
    输出: 分组池化后的特征列表 [x_1, x_2, ...]

    分组策略:
      - 时间: 将 T' 等分为 n_time_groups 段
      - 空间: 将 V=22 个关节按生理学分为 n_joint_groups 组
    """

    # 关节分组
    JOINT_GROUPS = {
        "upper_body": list(range(0, 12)),   # shoulders, elbows, wrists, hands
        "core":       list(range(12, 16)),   # hips, knees
        "lower_body": list(range(16, 22)),   # ankles, heels, feet
    }

    def __init__(
        self,
        n_time_groups: int = 6,
        joint_groups: Optional[Dict[str, List[int]]] = None,
    ):
        super().__init__()
        self.n_time_groups = n_time_groups
        self.joint_groups = joint_groups or self.JOINT_GROUPS
        self.n_joint_groups = len(self.joint_groups)
        self.n_groups = n_time_groups * self.n_joint_groups

        # 预计算分组索引
        self._group_indices = list(self.joint_groups.values())

    def forward(
        self,
        x_fused: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Args:
            x_fused: (B, T', V, D) 编码器融合特征

        Returns:
            [x_1, x_2, ...], 每个 x_i 为 (B, D) 池化向量
        """
        B, T, V, D = x_fused.shape

        # 时间分段
        seg_len = T // self.n_time_groups
        groups = []

        for t_idx in range(self.n_time_groups):
            t_start = t_idx * seg_len
            t_end = (t_idx + 1) * seg_len if t_idx < self.n_time_groups - 1 else T

            for j_indices in self._group_indices:
                # 取出该时空块: (B, Δt, |group|, D)
                chunk = x_fused[:, t_start:t_end, j_indices, :]
                # 池化到 (B, D): 时空均值
                pooled = chunk.mean(dim=(1, 2))  # (B, D)
                groups.append(pooled)

        return groups


# ============================================================
# LeAP 自适应门控
# ============================================================

class AdaptiveGateModule(nn.Module):
    """LeAP-inspired 可学习自适应门控模块。

    对每组特征学习一个标量门控值，通过置换机制评估特征重要性。
    训练结束后可通过门控值排序来识别关键时空片段。

    Args:
        n_groups: 特征组数 (如 18 = 6时间段 × 3关节组)
        feature_dim: 各组特征维度 (如 64)
        temperature: sigmoid 温度 (越大门控越陡峭)
        alpha: 全局稀疏强度 (正则化权重)
        ema_momentum: 置换散度 EMA 平滑系数
        grad_from_gate_only: 是否只让梯度通过门控支路 (LeAP 做法)
    """

    def __init__(
        self,
        n_groups: int,
        feature_dim: int = 64,
        temperature: float = 5.0,
        alpha: float = 0.01,
        ema_momentum: float = 0.99,
    ):
        super().__init__()
        self.n_groups = n_groups
        self.feature_dim = feature_dim
        self.temperature = temperature
        self.alpha = alpha
        self.ema_momentum = ema_momentum

        # 可学习门控参数 θ_i
        self.theta = nn.Parameter(torch.zeros(n_groups))

        # EMA 平滑的置换散度 (注册为 buffer，不参与梯度)
        self.register_buffer("ema_delta", torch.zeros(n_groups))

        # 各组特征投影 (可选，将池化向量映射到统一维度)
        self.group_proj = nn.Linear(feature_dim, feature_dim)

    def forward(
        self,
        group_features: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            group_features: [x_1, ..., x_K], 每个 x_i 为 (B, D)

        Returns:
            gated_global: (B, D) 门控加权后的全局特征
            aux: {
                gates: (K,) 门控值
                ema_delta: (K,) EMA 置换散度
                raw_deltas: (K,) 当前 batch 的置换散度
                group_features: (B, K, D) 各组特征
            }
        """
        B = group_features[0].shape[0]
        D = group_features[0].shape[1]
        K = len(group_features)
        device = group_features[0].device

        gates = []
        fused_list = []
        raw_deltas = []

        for i, x_i in enumerate(group_features):
            # 投影
            x_i = self.group_proj(x_i)  # (B, D)

            # 计算门控值
            g_i = torch.sigmoid(self.theta[i] / self.temperature)  # scalar

            # 沿 batch 维度打乱
            perm = torch.randperm(B, device=device)
            x_i_shuffled = x_i[perm]

            # 计算置换散度 (L2 距离)
            delta = torch.norm(x_i - x_i_shuffled, p=2, dim=-1).mean()  # scalar

            # 停止打乱支路的梯度 (LeAP 关键设计)
            x_i_shuffled = x_i_shuffled.detach()

            # 融合: g·x + (1-g)·sg(x')
            fused = g_i * x_i + (1 - g_i) * x_i_shuffled

            gates.append(g_i)
            fused_list.append(fused)
            raw_deltas.append(delta)

        # 更新 EMA (仅在训练时)
        if self.training:
            for i in range(K):
                self.ema_delta[i] = (
                    self.ema_momentum * self.ema_delta[i]
                    + (1 - self.ema_momentum) * raw_deltas[i].detach()
                )

        # 门控加权平均得到全局特征
        # 将各组特征堆叠并加权求和
        stacked = torch.stack(fused_list, dim=1)  # (B, K, D)
        gate_tensor = torch.stack(gates)  # (K,)
        gate_weights = F.softmax(gate_tensor, dim=0)  # 归一化门控权重 (K,)
        gated_global = (stacked * gate_weights.view(1, K, 1)).sum(dim=1)  # (B, D)

        aux = {
            "gates": gate_tensor,
            "gate_weights": gate_weights,
            "ema_delta": self.ema_delta.clone(),
            "raw_deltas": torch.stack(raw_deltas),
            "group_features": stacked,
            "theta": self.theta.clone(),
        }

        return gated_global, aux

    def regularization_loss(self) -> torch.Tensor:
        """计算自适应正则化损失: L_gate = α · Σ(Δ̄_i · g_i)。"""
        gates = torch.sigmoid(self.theta / self.temperature)
        return self.alpha * (self.ema_delta * gates).sum()

    def get_gate_values(self) -> torch.Tensor:
        """返回当前门控值 (用于分析/剪枝)。"""
        return torch.sigmoid(self.theta / self.temperature)

    def get_gate_rankings(self) -> List[int]:
        """返回门控值从大到小的组索引排序。"""
        gates = self.get_gate_values()
        return gates.argsort(descending=True).tolist()


# ============================================================
# 带门控的编码器
# ============================================================

class GatedEncoder(nn.Module):
    """阶段三: 在 BaseEncoder 中间插入自适应门控模块。

    架构:
      Input → Encoder (until fusion) → FeatureGroupSplitter
             → AdaptiveGateModule → GlobalPool → OutputProj → z

    门控工作在融合特征 x_fused (B, T', V, D) 上，
    在全局池化之前进行时空分组的特征选择。
    """

    def __init__(
        self,
        base_encoder: BaseEncoder,
        n_time_groups: int = 6,
        joint_groups: Optional[Dict[str, List[int]]] = None,
        gate_temperature: float = 5.0,
        gate_alpha: float = 0.01,
        gate_ema_momentum: float = 0.99,
    ):
        super().__init__()
        self.base_encoder = base_encoder
        self.embed_dim = base_encoder.embed_dim
        self.latent_dim = base_encoder.latent_dim

        # 特征分组器
        self.splitter = FeatureGroupSplitter(
            n_time_groups=n_time_groups,
            joint_groups=joint_groups,
        )

        # 门控模块
        self.gate_module = AdaptiveGateModule(
            n_groups=self.splitter.n_groups,
            feature_dim=base_encoder.embed_dim,
            temperature=gate_temperature,
            alpha=gate_alpha,
            ema_momentum=gate_ema_momentum,
        )

        # 门控后投影 (从分组的门控特征 → latent_dim)
        self.gate_output_proj = nn.Sequential(
            nn.Linear(base_encoder.embed_dim, base_encoder.latent_dim),
            nn.GELU(),
            nn.Linear(base_encoder.latent_dim, base_encoder.latent_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_intermediate: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: (B, T, V, C)

        Returns:
            z: (B, latent_dim) 门控后的隐向量
            aux: 含门控信息的辅助字典
        """
        B, T, V, C = x.shape

        # ---- 复用 BaseEncoder 的底层处理 ----
        # Step 1: 时间下采样 (encoder 直接处理 3-channel 输入)
        # encoder.forward: (B,T,V,C) → permute → (B*V,T,C) → downsample → (B*V,T',D) → reshape → (B,T',V,D)
        x_flat = x.permute(0, 2, 1, 3).reshape(B * V, T, C)
        x_flat = self.base_encoder.downsample(x_flat)  # (B*V, T', D)
        T_out = x_flat.shape[1]
        D = x_flat.shape[2]
        x_ds = x_flat.reshape(B, V, T_out, D).permute(0, 2, 1, 3)  # (B, T', V, D)

        # Step 2: Temporal branch
        x_t = x_ds.permute(0, 2, 1, 3)  # (B, V, T', D)
        x_t = self.base_encoder.temporal_branch(x_t)
        x_t = x_t.permute(0, 2, 1, 3)  # (B, T', V, D)

        # Step 3: Spatial branch
        x_s = self.base_encoder.spatial_branch(x_ds, self.base_encoder.skeleton_adj)

        # Step 4: Fusion
        x_fused = torch.cat([x_t, x_s], dim=-1)
        x_fused = self.base_encoder.fusion(x_fused)  # (B, T', V, D)

        # ---- 门控模块 ----
        # 分组
        groups = self.splitter(x_fused)  # list of (B, D)

        # 门控
        gated_global, gate_aux = self.gate_module(groups)  # (B, D)

        # 输出投影
        z = self.gate_output_proj(gated_global)  # (B, latent_dim)

        # ---- 辅助信息 ----
        aux = {**gate_aux}
        aux["gate_reg_loss"] = self.gate_module.regularization_loss()

        if return_intermediate:
            aux["x_fused"] = x_fused
            aux["x_temporal"] = x_t
            aux["x_spatial"] = x_s

        return z, aux
