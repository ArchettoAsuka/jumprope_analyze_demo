"""
DSTA-inspired 时空特征编码器 (BaseEncoder) — 优化版

将跳绳骨架序列 (B, T, V, C) 编码为固定维度的隐向量 z ∈ R^{latent_dim}。

核心设计:
  1. 时间下采样: strided conv 将 T 从 1800 压缩到 ~200-300，大幅降低后续计算量
  2. 时间分支 (TD): 逐关节 1D 卷积捕捉时序模式（替换昂贵的 full attention）
  3. 空间分支 (SD): 轻量图卷积建模关节关系（替换逐帧 Transformer，O(V·D²) vs O(V²·D)）
  4. 融合 + 注意力池化

参考: DSTA (Decoupled Space-Time Aggregation, arXiv 2403.19926v2)
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 骨架图结构
# ============================================================

def build_skeleton_adjacency() -> torch.Tensor:
    """构建 22 关节的骨架邻接矩阵（基于 MediaPipe body landmarks 11-32）。

    Returns:
        (22, 22) float tensor, A[i][j]=1 表示关节 i 和 j 之间有骨骼连接
    """
    # 去除面部后的 22 个身体关键点:
    # 0: left_shoulder(11)   1: right_shoulder(12)
    # 2: left_elbow(13)      3: right_elbow(14)
    # 4: left_wrist(15)      5: right_wrist(16)
    # 6: left_pinky(17)      7: right_pinky(18)
    # 8: left_index(19)      9: right_index(20)
    # 10: left_thumb(21)     11: right_thumb(22)
    # 12: left_hip(23)       13: right_hip(24)
    # 14: left_knee(25)      15: right_knee(26)
    # 16: left_ankle(27)     17: right_ankle(28)
    # 18: left_heel(29)      19: right_heel(30)
    # 20: left_foot_index(31) 21: right_foot_index(32)

    edges = [
        # 躯干
        (0, 1), (0, 12), (1, 13), (12, 13),
        # 左臂
        (0, 2), (2, 4), (4, 6), (4, 8), (4, 10),
        # 右臂
        (1, 3), (3, 5), (5, 7), (5, 9), (5, 11),
        # 左腿
        (12, 14), (14, 16), (16, 18), (16, 20),
        # 右腿
        (13, 15), (15, 17), (17, 19), (17, 21),
    ]

    A = torch.zeros(22, 22)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    # 自环
    A = A + torch.eye(22)
    # 对称归一化: D^{-1/2} A D^{-1/2}
    D = A.sum(dim=1).pow(-0.5)
    D[torch.isinf(D)] = 0
    A_norm = D.unsqueeze(1) * A * D.unsqueeze(0)
    return A_norm


# ============================================================
# 基础构建块
# ============================================================

class TemporalDownsample(nn.Module):
    """时间下采样：用 strided conv 将帧数从 T 压缩到 T//stride。

    大幅降低后续所有操作的计算量（这是性能优化的关键）。
    使用大卷积核以保留时序信息。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int = 6,
        kernel_size: int = 13,
    ):
        super().__init__()
        padding = kernel_size // 2
        # Conv1d over (B, D, T)
        self.conv = nn.Conv1d(
            in_dim, out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T//stride, D_out)"""
        # Conv1d expects (B, D, T)
        x_t = x.permute(0, 2, 1)
        x_t = self.conv(x_t)
        x_t = x_t.permute(0, 2, 1)
        x_t = self.norm(x_t)
        return self.act(x_t)


class TemporalConvBlock(nn.Module):
    """高效的一维卷积块：单个 conv + FFN，无冗余的双 conv 结构。"""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            channels, channels * 2, kernel_size,
            dilation=dilation, padding=padding,
        )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, T, D)"""
        residual = x

        # Conv1d + GLU (gated linear unit, 比 GELU 更快)
        x_t = x.permute(0, 2, 1)
        x_t = self.conv(x_t)  # (B, 2D, T)
        x_t = x_t.permute(0, 2, 1)  # (B, T, 2D)
        # GLU: split channels, gate half
        x_t, gate = x_t.chunk(2, dim=-1)
        x_t = x_t * torch.sigmoid(gate)

        x_t = self.norm(x_t)
        x_t = self.dropout(x_t)

        return x_t + residual


class GraphConvBlock(nn.Module):
    """轻量图卷积块（用于空间分支）。

    使用预计算的归一化邻接矩阵做 1-hop 消息传递。
    复杂度 O(V·D²)，远低于 Transformer 的 O(V²·D)。
    """

    def __init__(
        self,
        channels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

        # 残差门控
        self.gate = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """x: (B, V, D), adj: (V, V) → (B, V, D)"""
        residual = x

        # 图卷积: H' = A_norm @ H @ W
        x = adj.to(x.dtype) @ x  # (B, V, D)
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.dropout(x)

        # 门控残差
        gate = self.gate(residual)
        return gate * x + (1 - gate) * residual


class SimpleAttentionPool(nn.Module):
    """轻量注意力池化：对时间维度加权平均。"""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) → (B, D)"""
        w = self.score(x)  # (B, T, 1)
        w = F.softmax(w, dim=1)
        return (x * w).sum(dim=1)


# ============================================================
# 时间分支
# ============================================================

class TemporalBranch(nn.Module):
    """时间解耦分支: 逐关节时序卷积。

    将输入 reshape 为 (B*V, T, D)，对每个关节独立建模。
    """

    def __init__(
        self,
        dim: int = 64,
        num_layers: int = 3,
        kernel_size: int = 5,
        dilations: Tuple[int, ...] = (1, 3, 9),
        dropout: float = 0.1,
    ):
        super().__init__()

        if len(dilations) != num_layers:
            dilations = [3 ** i for i in range(num_layers)]

        self.layers = nn.ModuleList([
            TemporalConvBlock(dim, kernel_size, d, dropout)
            for d in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, V, T, D) → (B, V, T, D)"""
        B, V, T, D = x.shape

        # 合并 B 和 V 维度: (B*V, T, D)
        x = x.reshape(B * V, T, D)

        for layer in self.layers:
            x = layer(x)

        return x.reshape(B, V, T, D)


# ============================================================
# 空间分支
# ============================================================

class SpatialBranch(nn.Module):
    """空间解耦分支: 逐帧图卷积。

    将输入 reshape 为 (B*T, V, D)，对每一帧独立建模关节关系。
    使用图卷积替代 Transformer，大幅降低计算量。
    """

    def __init__(
        self,
        dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphConvBlock(dim, dropout)
            for _ in range(num_layers)
        ])

        # 关节位置嵌入
        self.joint_embed = nn.Parameter(torch.randn(1, 22, dim) * 0.02)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: (B, T, V, D), adj: (V, V) → (B, T, V, D)"""
        B, T, V, D = x.shape

        # 加位置嵌入
        x = x + self.joint_embed[:, :V, :].unsqueeze(1)

        # 合并 B 和 T: (B*T, V, D)
        x = x.reshape(B * T, V, D)

        for layer in self.layers:
            x = layer(x, adj)

        return x.reshape(B, T, V, D)


# ============================================================
# BaseEncoder 主类
# ============================================================

class BaseEncoder(nn.Module):
    """DSTA-inspired 时空特征编码器（优化版）。

    Pipeline:
      1. Strided 时间下采样: T=1800 → T//stride (~225-360)
      2. 输入投影: 3 → embed_dim
      3. 时间分支: 逐关节 TCN (kernel 卷积)
      4. 空间分支: 逐帧图卷积 (GCN)
      5. 融合: Concat → Linear
      6. 池化: 注意力时间池化 + 空间平均池化
      7. 输出投影: embed_dim → latent_dim

    Args:
        in_channels: 输入坐标维度 (3: xyz)
        embed_dim: 内部特征维度 (推荐 64-96)
        latent_dim: 输出隐向量维度 (256)
        temporal_stride: 时间下采样步长 (6 → T=300)
        num_temporal_layers: TCN 层数
        num_spatial_layers: GCN 层数
        dropout: Dropout 概率
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 64,
        latent_dim: int = 256,
        temporal_stride: int = 6,
        num_temporal_layers: int = 3,
        num_spatial_layers: int = 2,
        temporal_kernel_size: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.temporal_stride = temporal_stride

        # ---- 1. 时间下采样 ----
        self.downsample = TemporalDownsample(
            in_dim=in_channels,
            out_dim=embed_dim,
            stride=temporal_stride,
            kernel_size=2 * temporal_stride + 1,
        )

        # ---- 2. 时间分支 (逐关节 TCN) ----
        self.temporal_branch = TemporalBranch(
            dim=embed_dim,
            num_layers=num_temporal_layers,
            kernel_size=temporal_kernel_size,
            dropout=dropout,
        )

        # ---- 3. 空间分支 (逐帧 GCN) ----
        self.spatial_branch = SpatialBranch(
            dim=embed_dim,
            num_layers=num_spatial_layers,
            dropout=dropout,
        )

        # 注册骨架邻接矩阵（不参与训练）
        self.register_buffer("skeleton_adj", build_skeleton_adjacency())

        # ---- 4. 融合 ----
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ---- 5. 池化 ----
        self.temporal_pool = SimpleAttentionPool(embed_dim)

        # ---- 6. 输出投影 ----
        self.output_proj = nn.Sequential(
            nn.Linear(embed_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_intermediate: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: (B, T, V, C) 骨架序列
            return_intermediate: 是否返回中间特征

        Returns:
            z:   (B, latent_dim) 隐向量
            aux: 中间特征字典
        """
        B, T, V, C = x.shape

        # ---- 1. 时间下采样 ----
        # (B, T, V, C) → (B, T, V*C) → 下采样 → (B, T', V, D)
        # 对每个关节独立做 temporal downsample
        x = x.permute(0, 2, 1, 3).reshape(B * V, T, C)  # (B*V, T, C)
        x = self.downsample(x)  # (B*V, T', D)
        T_out = x.shape[1]
        x = x.reshape(B, V, T_out, -1)  # (B, V, T', D)
        x = x.permute(0, 2, 1, 3)  # (B, T', V, D)

        # ---- 2. 时间分支 ----
        x_t = x.permute(0, 2, 1, 3)  # (B, V, T', D)
        x_t = self.temporal_branch(x_t)  # (B, V, T', D)
        x_t = x_t.permute(0, 2, 1, 3)  # (B, T', V, D)

        # ---- 3. 空间分支 ----
        x_s = self.spatial_branch(x, self.skeleton_adj)  # (B, T', V, D)

        # ---- 4. 融合 ----
        x_fused = torch.cat([x_t, x_s], dim=-1)  # (B, T', V, 2D)
        x_fused = self.fusion(x_fused)  # (B, T', V, D)

        # ---- 5. 池化 ----
        # 时间池化 → (B, V, D)
        B_, T_, V_, D_ = x_fused.shape
        x_pooled = x_fused.permute(0, 2, 1, 3).reshape(B_ * V_, T_, D_)
        x_pooled = self.temporal_pool(x_pooled)  # (B*V, D)
        x_pooled = x_pooled.reshape(B_, V_, D_)  # (B, V, D)

        # 空间池化 → (B, D)
        x_global = x_pooled.mean(dim=1)

        # ---- 6. 输出投影 ----
        z = self.output_proj(x_global)  # (B, latent_dim)

        # ---- 7. 辅助信息 ----
        aux = {}
        if return_intermediate:
            aux["x_temporal"] = x_t
            aux["x_spatial"] = x_s
            aux["x_fused"] = x_fused
            aux["x_pooled"] = x_global

        return z, aux

    @property
    def downsample_factor(self) -> int:
        return self.temporal_stride
