"""
软先验模块 (Stage 2)

包含:
  1. PseudoLabelComputer: 从骨架序列计算辅助任务伪标签
  2. DecouplingHead: 将隐向量 z 解耦为耐力/爆发力/协调三个子空间
  3. SoftPriorModel: 阶段二完整模型 (Encoder + Decoupling + Regressor)

辅助任务:
  - 跳绳频率衰减率 (endurance): 后半段 vs 前半段跳跃频率的变化率
  - 平均起跳高度 (explosive): 骨盆垂直位移的峰值均值
  - 手脚协调度 (coordination): 手腕与脚踝运动模式的互相关
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import BaseEncoder
from .regressor import MultiTaskRegressor


# ============================================================
# 骨架伪标签计算
# ============================================================

def compute_jump_frequency(
    skeleton: "torch.Tensor | numpy.ndarray",
    fps: float = 30.0,
    n_segments: int = 6,
) -> "torch.Tensor | numpy.ndarray":
    """计算各时间段的跳跃频率（通过脚踝垂直运动过零点检测）。

    Args:
        skeleton: (T, V, 3) 骨架序列
        fps: 每秒帧数
        n_segments: 时间段数

    Returns:
        (n_segments,) 各段的跳跃频率 (Hz)，或 decay rate (scalar)
    """
    import numpy as np

    if isinstance(skeleton, torch.Tensor):
        skeleton = skeleton.cpu().numpy()

    T = skeleton.shape[0]
    # 使用脚踝 (16=left_ankle, 17=right_ankle) 的 y 坐标均值
    ankle_y = (skeleton[:, 16, 1] + skeleton[:, 17, 1]) / 2.0  # (T,)

    # 去趋势
    from scipy import signal as scipy_signal
    ankle_y = scipy_signal.detrend(ankle_y)

    # 分段计算过零点（跳跃频率）
    seg_len = T // n_segments
    freqs = []
    for i in range(n_segments):
        seg = ankle_y[i * seg_len : (i + 1) * seg_len]
        # 过零点计数
        zero_crossings = np.sum((seg[:-1] * seg[1:]) < 0)
        freq = zero_crossings / 2.0 / (seg_len / fps)  # Hz
        freqs.append(freq)

    return np.array(freqs, dtype=np.float32)


def compute_jump_frequency_decay(
    skeleton,
    fps: float = 30.0,
    n_segments: int = 6,
) -> float:
    """计算跳绳频率衰减率（耐力代理指标）。

    对分段频率做线性拟合，返回斜率（负值=频率下降=疲劳）。
    归一化到 [-1, 1] 范围。
    """
    import numpy as np
    freqs = compute_jump_frequency(skeleton, fps, n_segments)
    x = np.arange(n_segments)
    # 线性回归斜率
    slope = np.polyfit(x, freqs, 1)[0]
    # 归一化：除以初始频率
    if freqs[0] > 0:
        slope = slope / freqs[0]
    return float(np.clip(slope, -0.5, 0.5))


def compute_avg_jump_height(skeleton) -> float:
    """计算平均起跳高度（爆发力代理指标）。

    通过骨盆 (hip) 的 Y 坐标峰值检测来计算。
    返回归一化后的平均高度。
    """
    import numpy as np
    if isinstance(skeleton, torch.Tensor):
        skeleton = skeleton.cpu().numpy()

    # 骨盆中心 Y 坐标 (joints 12=left_hip, 13=right_hip)
    pelvis_y = (skeleton[:, 12, 1] + skeleton[:, 13, 1]) / 2.0  # (T,)

    # 去趋势 + 平滑
    from scipy import signal as scipy_signal
    pelvis_y = scipy_signal.detrend(pelvis_y)
    pelvis_y = scipy_signal.savgol_filter(pelvis_y, window_length=31, polyorder=3)

    # 峰值检测
    from scipy.signal import find_peaks
    peaks, properties = find_peaks(pelvis_y, height=0, distance=15)

    if len(peaks) == 0:
        return 0.0

    heights = properties['peak_heights']
    # 返回平均峰值高度（已归一化，因为数据已经过身高归一化）
    return float(np.mean(heights))


def compute_coordination_score(skeleton) -> float:
    """计算手脚协调度（协调性代理指标）。

    计算手腕与脚踝 Y 轴运动的互相关最大值。
    值域 [0, 1]，越高表示手脚配合越好。
    """
    import numpy as np
    if isinstance(skeleton, torch.Tensor):
        skeleton = skeleton.cpu().numpy()

    # 手腕 (4=left_wrist, 5=right_wrist) 与脚踝 (16, 17) 的 Y 速度
    wrist_vy = np.diff((skeleton[:, 4, 1] + skeleton[:, 5, 1]) / 2.0)
    ankle_vy = np.diff((skeleton[:, 16, 1] + skeleton[:, 17, 1]) / 2.0)

    # 归一化
    wrist_vy = (wrist_vy - np.mean(wrist_vy)) / (np.std(wrist_vy) + 1e-8)
    ankle_vy = (ankle_vy - np.mean(ankle_vy)) / (np.std(ankle_vy) + 1e-8)

    # 互相关
    corr = np.correlate(wrist_vy, ankle_vy, mode='full')
    max_corr = np.max(np.abs(corr)) / len(wrist_vy)

    return float(np.clip(max_corr, 0.0, 1.0))


class PseudoLabelComputer:
    """从骨架序列批量计算辅助任务伪标签。

    三个代理指标:
      - decay_rate:   跳绳频率衰减率 (耐力)
      - jump_height:  平均起跳高度 (爆发力)
      - coordination: 手脚协调度 (协调性)
    """

    @staticmethod
    def compute(skeleton: torch.Tensor) -> Dict[str, torch.Tensor]:
        """从骨架 batch 计算伪标签。

        Args:
            skeleton: (B, T, V, 3) tensor

        Returns:
            {'decay_rate': (B,1), 'jump_height': (B,1), 'coordination': (B,1)}
        """
        import numpy as np
        B = skeleton.shape[0]
        decay_rates = []
        jump_heights = []
        coord_scores = []

        for b in range(B):
            decay_rates.append(compute_jump_frequency_decay(skeleton[b]))
            jump_heights.append(compute_avg_jump_height(skeleton[b]))
            coord_scores.append(compute_coordination_score(skeleton[b]))

        return {
            "decay_rate": torch.tensor(decay_rates, dtype=torch.float32).view(B, 1),
            "jump_height": torch.tensor(jump_heights, dtype=torch.float32).view(B, 1),
            "coordination": torch.tensor(coord_scores, dtype=torch.float32).view(B, 1),
        }


# ============================================================
# 隐向量解耦模块
# ============================================================

class DecouplingHead(nn.Module):
    """隐向量解耦头：将 z ∈ R^{latent_dim} 拆分为三个子空间。

    - z_endurance:  耐力相关特征 (预测频率衰减)
    - z_explosive:  爆发力相关特征 (预测起跳高度)
    - z_coord:      协调性相关特征 (预测手脚协调度)

    每个子空间有独立的辅助预测器，训练时辅助任务联合优化，
    推理时辅助头丢弃，仅保留三个子向量供后续门控使用。
    """

    def __init__(
        self,
        latent_dim: int = 256,
        sub_dims: Tuple[int, int, int] = (85, 85, 86),
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.sub_dims = sub_dims
        assert sum(sub_dims) == latent_dim, (
            f"子空间维度和必须等于 latent_dim: {sum(sub_dims)} != {latent_dim}"
        )

        # 解耦投影（用正交初始化鼓励子空间独立）
        self.decouple = nn.Linear(latent_dim, latent_dim)

        # ---- 辅助任务预测头 ----
        # 从各子空间预测对应的伪标签
        self.aux_heads = nn.ModuleDict({
            "decay_rate": nn.Sequential(
                nn.Linear(sub_dims[0], hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            ),
            "jump_height": nn.Sequential(
                nn.Linear(sub_dims[1], hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            ),
            "coordination": nn.Sequential(
                nn.Linear(sub_dims[2], hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            ),
        })

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        # 正交初始化解耦矩阵
        nn.init.orthogonal_(self.decouple.weight)
        nn.init.zeros_(self.decouple.bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict, Dict]:
        """
        Args:
            z: (B, latent_dim) 隐向量

        Returns:
            z_decoupled: (B, latent_dim) 解耦后的隐向量（供回归头使用）
            subspaces:   {'endurance': (B, d1), 'explosive': (B, d2), 'coord': (B, d3)}
            aux_preds:   {'decay_rate': (B,1), 'jump_height': (B,1), 'coordination': (B,1)}
        """
        # 解耦投影
        z_decoupled = self.decouple(z)
        z_decoupled = self.dropout(z_decoupled)

        # 拆分子空间
        d1, d2, d3 = self.sub_dims
        z_endurance = z_decoupled[:, :d1]
        z_explosive = z_decoupled[:, d1:d1 + d2]
        z_coord = z_decoupled[:, d1 + d2:]

        subspaces = {
            "endurance": z_endurance,
            "explosive": z_explosive,
            "coord": z_coord,
        }

        # 辅助预测
        aux_preds = {
            "decay_rate": self.aux_heads["decay_rate"](z_endurance),
            "jump_height": self.aux_heads["jump_height"](z_explosive),
            "coordination": self.aux_heads["coordination"](z_coord),
        }

        return z_decoupled, subspaces, aux_preds


# ============================================================
# 相关性正则化器
# ============================================================

class CorrelationRegularizer:
    """多任务指标相关性正则化。

    根据生理学常识定义任务间预期的相关符号：
      - 肺活量与立定跳远应为正相关（都反映体能好）
      - 50米跑时间与立定跳远应为负相关（跑得快=时间短=跳得远）
      - 等等

    惩罚预测值之间违反预期符号的相关性。
    """

    # 预期相关符号矩阵（1=正相关, -1=负相关, 0=无约束）
    # 任务顺序: [肺活量, 50米跑, 立定跳远, 坐位体前屈]
    EXPECTED_SIGNS = torch.tensor([
        # 肺活量  50m   跳远  体前屈
        [ 0.0,   0.0,  1.0,  0.0],  # 肺活量
        [ 0.0,   0.0, -1.0,  0.0],  # 50米跑 (越低越好)
        [ 1.0,  -1.0,  0.0,  0.0],  # 立定跳远
        [ 0.0,   0.0,  0.0,  0.0],  # 坐位体前屈
    ])

    @staticmethod
    def compute(
        predictions: Dict[str, torch.Tensor],
        tasks: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """计算相关性正则化损失。

        Args:
            predictions: {task: (B, 1)} 预测值
            tasks: 公共任务列表 (前4个)

        Returns:
            scalar loss
        """
        if tasks is None:
            tasks = ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]

        n = len(tasks)
        if n < 2:
            return torch.tensor(0.0)

        # 构建预测矩阵 (B, n)
        pred_mat = torch.cat([predictions[t] for t in tasks], dim=-1)  # (B, n)

        # 计算皮尔逊相关系数矩阵
        # 去均值
        pred_centered = pred_mat - pred_mat.mean(dim=0, keepdim=True)
        # 协方差
        cov = (pred_centered.T @ pred_centered) / (pred_mat.shape[0] - 1)
        # 标准差
        std = torch.sqrt(torch.diag(cov) + 1e-8)
        # 相关系数矩阵
        corr = cov / (std.unsqueeze(0) * std.unsqueeze(1))

        # 只对公共任务计算
        sign_mat = CorrelationRegularizer.EXPECTED_SIGNS[:n, :n].to(corr.device)

        # 惩罚: max(0, -(expected_sign * actual_corr))
        # 如果 expected_sign=1 但 corr<0，则惩罚 = -corr
        # 如果 expected_sign=-1 但 corr>0，则惩罚 = corr
        penalty = F.relu(-sign_mat * corr)

        # 只对非零约束位置求和
        mask = (sign_mat != 0).float()
        loss = (penalty * mask).sum() / (mask.sum() + 1e-8)

        return loss


# ============================================================
# 分布先验损失
# ============================================================

class PriorLoss(nn.Module):
    """群体分布先验损失。

    约束预测值的均值和标准差与训练集先验一致，
    防止模型输出违反年级/性别常模的极端值。

    L_prior = w_mean * (μ_pred - μ_prior)² + w_std * (σ_pred - σ_prior)²
    """

    def __init__(
        self,
        prior_means: Dict[str, float],
        prior_stds: Dict[str, float],
        w_mean: float = 1.0,
        w_std: float = 0.5,
    ):
        super().__init__()
        self.prior_means = prior_means
        self.prior_stds = prior_stds
        self.w_mean = w_mean
        self.w_std = w_std

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        tasks: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """
        Args:
            predictions: {task: (B, 1)}
            tasks: 要约束的任务列表

        Returns:
            scalar loss
        """
        if tasks is None:
            tasks = list(self.prior_means.keys())

        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        n_active = 0

        for task in tasks:
            if task not in predictions or task not in self.prior_means:
                continue

            pred = predictions[task]  # (B, 1)
            prior_mean = self.prior_means[task]
            prior_std = self.prior_stds[task]

            # Z-score 空间的约束（预测值是标准化的）
            # 如果预测值标准化后均值为0，则 prior_mean 也是标准化空间的均值（通常=0）
            batch_mean = pred.mean()
            batch_std = pred.std()

            # 均值约束
            mean_loss = (batch_mean - prior_mean) ** 2

            # 标准差约束
            std_loss = (batch_std - prior_std) ** 2

            total_loss = total_loss + self.w_mean * mean_loss + self.w_std * std_loss
            n_active += 1

        if n_active > 0:
            total_loss = total_loss / n_active

        return total_loss


# ============================================================
# 阶段二完整模型: SoftPriorModel
# ============================================================

class SoftPriorModel(nn.Module):
    """阶段二软先验模型。

    组成:
      Encoder → DecouplingHead → MultiTaskRegressor
                ├→ Aux predictors → pseudo-labels
                ├→ CorrelationRegularizer (在损失中计算)
                └→ PriorLoss (在损失中计算)

    forward() 返回 (pred_dict, aux_dict)，符合项目约定。
    """

    def __init__(
        self,
        encoder: BaseEncoder,
        decoupling: DecouplingHead,
        regressor: MultiTaskRegressor,
    ):
        super().__init__()
        self.encoder = encoder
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
            return_intermediate: 是否返回中间特征

        Returns:
            pred_dict: {task: (B, 1)} 主任务预测
            aux_dict:  {
                z_original: (B, 256)      原始隐向量
                z_decoupled: (B, 256)     解耦后隐向量
                subspaces: {...}          子空间特征
                aux_preds: {...}          辅助任务预测
                encoder_aux: {...}       编码器中间特征 (if return_intermediate)
            }
        """
        # Encoder
        z, encoder_aux = self.encoder(x, return_intermediate=return_intermediate)

        # Decoupling
        z_decoupled, subspaces, aux_preds = self.decoupling(z)

        # Regressor (使用解耦后的隐向量)
        pred_dict, reg_aux = self.regressor(z_decoupled)

        # 组装辅助信息
        aux_dict = {
            "z_original": z,
            "z_decoupled": z_decoupled,
            "subspaces": subspaces,
            "aux_preds": aux_preds,
            **reg_aux,
        }
        if return_intermediate:
            aux_dict["encoder_aux"] = encoder_aux

        return pred_dict, aux_dict
