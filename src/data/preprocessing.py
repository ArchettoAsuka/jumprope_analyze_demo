"""
骨架数据预处理函数模块。
提供归一化、插值、关键点筛选等可复用函数。
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ============================================================
# 常量定义
# ============================================================

# MediaPipe Pose 33个关键点索引
# 0: nose, 1-4: eyes inner/outer, 5-6: ears?, 7-8: ears
# 实际MediaPipe Pose: 0=nose, 1=left_eye_inner, 2=left_eye, 3=left_eye_outer,
#   4=right_eye_inner, 5=right_eye, 6=right_eye_outer, 7=left_ear, 8=right_ear,
#   9=mouth_left, 10=mouth_right,
#   11=left_shoulder, 12=right_shoulder, 13=left_elbow, 14=right_elbow,
#   15=left_wrist, 16=right_wrist, 17=left_pinky, 18=right_pinky,
#   19=left_index, 20=right_index, 21=left_thumb, 22=right_thumb,
#   23=left_hip, 24=right_hip, 25=left_knee, 26=right_knee,
#   27=left_ankle, 28=right_ankle, 29=left_heel, 30=right_heel,
#   31=left_foot_index, 32=right_foot_index

# 面部关键点（去除）
FACE_INDICES: List[int] = list(range(0, 11))  # 0-10

# 身体关键点（保留，用于运动分析）
BODY_INDICES: List[int] = list(range(11, 33))  # 11-32, 共22个

# 骨盆关键点在原始33点中的索引（用于居中）
PELVIS_LEFT_ORIG = 23   # left hip
PELVIS_RIGHT_ORIG = 24  # right hip
# 去除面部后，骨盆索引变为: left_hip=12, right_hip=13

# 身体关键点分组（用于后续阶段的自适应门控）
JOINT_GROUPS = {
    "upper_arms":    [0, 1, 2, 3, 4, 5],       # shoulders + elbows + wrists (original 11-16)
    "hands":         [6, 7, 8, 9, 10, 11],      # pinky, index, thumb (original 17-22)
    "core":          [12, 13],                    # hips (original 23-24)
    "upper_legs":    [14, 15],                    # knees (original 25-26)
    "lower_legs":    [16, 17, 18, 19, 20, 21],  # ankles + heels + feet (original 27-32)
}

# 标准任务名称
TASKS_COMMON = ["肺活量", "50米跑", "立定跳远", "坐位体前屈"]
TASKS_FEMALE = ["800米跑", "仰卧起坐"]
TASKS_MALE = ["1000米跑", "引体向上"]
ALL_TASKS = TASKS_COMMON + TASKS_FEMALE + TASKS_MALE

# 时长的最小值（少于这个帧数的文件视为损坏，跳过）
MIN_FRAMES = 500


# ============================================================
# NDJSON 读取
# ============================================================

def load_ndjson(filepath: str, verbose: bool = False) -> List[dict]:
    """加载单个 NDJSON 文件，返回帧列表。

    对格式错误的行会跳过并发出警告，不会中断整个文件的加载。

    Args:
        filepath: NDJSON 文件路径
        verbose: 是否打印跳过行的详细信息

    Returns:
        帧列表，每帧为包含 't', 'frameIndex', 'landmarks' 的字典
    """
    frames = []
    n_bad = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                frames.append(json.loads(line))
            except json.JSONDecodeError as e:
                n_bad += 1
                if verbose:
                    print(f"    [WARN] {filepath}:{line_no} JSON解析失败: {e}")
    if n_bad > 0:
        print(f"  [WARN] {filepath}: {n_bad}/{line_no} 行JSON解析失败，已跳过")
    return frames


def extract_skeleton_array(frames: List[dict]) -> np.ndarray:
    """从帧列表中提取骨架坐标数组。

    Args:
        frames: NDJSON 帧列表

    Returns:
        numpy 数组，形状 (T, 33, 3)，dtype=float32
    """
    T = len(frames)
    # 使用第一帧检测关键点数量
    n_landmarks = len(frames[0]["landmarks"])
    coords = np.zeros((T, n_landmarks, 3), dtype=np.float32)
    for t, frame in enumerate(frames):
        for v, lm in enumerate(frame["landmarks"]):
            coords[t, v, 0] = lm["x"]
            coords[t, v, 1] = lm["y"]
            coords[t, v, 2] = lm["z"]
    return coords


# ============================================================
# 骨架预处理核心函数
# ============================================================

def select_body_landmarks(coords: np.ndarray) -> np.ndarray:
    """去除面部关键点（索引0-10），仅保留身体关键点（索引11-32）。

    Args:
        coords: (T, 33, 3) 原始坐标

    Returns:
        (T, 22, 3) 仅含身体关键点的坐标
    """
    return coords[:, BODY_INDICES, :]


def center_at_pelvis(coords: np.ndarray) -> np.ndarray:
    """以骨盆中心（左右髋关节中点）为原点重新居中坐标。

    输入应已完成面部关键点去除（22点），髋关节在新索引12和13。

    Args:
        coords: (T, 22, 3) 身体关键点坐标

    Returns:
        (T, 22, 3) 居中后的坐标
    """
    # 去除面部后: left_hip=12, right_hip=13
    pelvis_center = (coords[:, 12, :] + coords[:, 13, :]) / 2.0  # (T, 3)
    return coords - pelvis_center[:, np.newaxis, :]


def normalize_by_height(coords: np.ndarray, height_cm: float) -> np.ndarray:
    """按身高归一化所有坐标（使模型对不同身高的学生具有不变性）。

    Args:
        coords: (T, V, 3) 坐标数组
        height_cm: 学生身高（厘米）

    Returns:
        (T, V, 3) 除以身高（米）后的坐标
    """
    height_m = height_cm / 100.0
    return coords / height_m


def interpolate_sequence(coords: np.ndarray, target_frames: int) -> np.ndarray:
    """将骨架序列线性插值到固定帧数。

    使用纯 numpy 实现，不依赖 scipy。

    Args:
        coords: (T, V, C) 原始序列
        target_frames: 目标帧数

    Returns:
        (target_frames, V, C) 插值后序列
    """
    T, V, C = coords.shape
    if T == target_frames:
        return coords.copy()

    old_t = np.linspace(0, 1, T)
    new_t = np.linspace(0, 1, target_frames)

    # 使用 np.interp 逐关节、逐坐标轴插值
    result = np.zeros((target_frames, V, C), dtype=np.float32)
    for v in range(V):
        for c in range(C):
            result[:, v, c] = np.interp(new_t, old_t, coords[:, v, c])

    return result


def normalize_skeleton(
    coords: np.ndarray,
    height_cm: float,
    target_frames: Optional[int] = None,
) -> np.ndarray:
    """完整的骨架标准化流水线：

    1. 去除面部关键点（保留22个运动相关关节）
    2. 以骨盆为原点居中
    3. 按身高归一化
    4. （可选）插值到固定帧数

    Args:
        coords: (T, 33, 3) 原始骨架坐标
        height_cm: 身高（厘米）
        target_frames: 目标帧数，None 则不插值

    Returns:
        (target_frames or T, 22, 3) 标准化后的骨架
    """
    # Step 1: 去除面部
    coords = select_body_landmarks(coords)

    # Step 2: 骨盆居中
    coords = center_at_pelvis(coords)

    # Step 3: 身高归一化
    coords = normalize_by_height(coords, height_cm)

    # Step 4: 插值到固定帧数
    if target_frames is not None:
        coords = interpolate_sequence(coords, target_frames)

    return coords


# ============================================================
# CSV 标签解析
# ============================================================

def parse_time_to_seconds(time_str) -> Optional[float]:
    """解析 800m/1000m 跑的时间字符串为秒数。

    支持的格式：
      - '4′02″' → 242.0 (4分02秒)
      - '3′5'   → 185.0 (3分05秒)
      - 纯数字（如 9.3）→ 直接返回

    Args:
        time_str: 时间字符串或数值

    Returns:
        秒数，无法解析返回 None
    """
    if time_str is None:
        return None

    if isinstance(time_str, (int, float)):
        if pd.isna(time_str):
            return None
        return float(time_str)

    time_str = str(time_str).strip()
    if time_str == "" or time_str.lower() == "nan":
        return None

    # 尝试直接转为数字
    try:
        return float(time_str)
    except ValueError:
        pass

    # 尝试匹配 分'秒 格式：提取所有数字
    digits = re.findall(r"\d+", time_str)
    if len(digits) >= 2:
        minutes = int(digits[0])
        seconds = int(digits[1])
        return minutes * 60.0 + seconds
    elif len(digits) == 1:
        return float(digits[0])

    return None


def load_labels(csv_path: str) -> pd.DataFrame:
    """加载体测成绩 CSV 文件，解析并标准化列名与数据格式。

    Args:
        csv_path: CSV 文件路径

    Returns:
        DataFrame，包含以下标准化列：
        - student_id (str): 学籍号
        - gender (str): '男' 或 '女'
        - height (float): 身高(cm)
        - weight (float): 体重(kg)
        - 肺活量 (float)
        - 50米跑 (float): 秒
        - 立定跳远 (float): cm
        - 坐位体前屈 (float): cm
        - 800米跑 (float or NaN): 秒（仅女生有值）
        - 1000米跑 (float or NaN): 秒（仅男生有值）
        - 仰卧起坐 (float or NaN): 次数（仅女生有值）
        - 引体向上 (float or NaN): 次数（仅男生有值）
    """
    # 尝试多种中文编码
    df = None
    for enc in ["gbk", "gb2312", "gb18030", "utf-8"]:
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except (UnicodeDecodeError, UnicodeError):
            continue

    if df is None:
        raise ValueError(f"无法读取 CSV 文件: {csv_path}")

    # ---- 列名映射 ----
    # 基于 GBK 解码后的实际列名建立映射
    col_map = {}
    for col in df.columns:
        col_str = str(col).strip()
        # 使用包含关系匹配
        if "学籍号" in col_str:
            col_map[col] = "student_id"
        elif "性别" in col_str:
            col_map[col] = "gender"
        elif "身高" in col_str:
            col_map[col] = "height"
        elif "体重" in col_str:
            col_map[col] = "weight"
        elif "肺活量" in col_str:
            col_map[col] = "肺活量"
        elif "50米" in col_str:
            col_map[col] = "50米跑"
        elif "立定跳远" in col_str:
            col_map[col] = "立定跳远"
        elif "坐位体前屈" in col_str:
            col_map[col] = "坐位体前屈"
        elif "800米" in col_str:
            col_map[col] = "800米跑"
        elif "1000米" in col_str:
            col_map[col] = "1000米跑"
        elif "仰卧起坐" in col_str:
            col_map[col] = "仰卧起坐"
        elif "引体向上" in col_str:
            col_map[col] = "引体向上"
        elif "序号" in col_str:
            col_map[col] = "index"

    df = df.rename(columns=col_map)

    # ---- 类型转换 ----
    if "student_id" in df.columns:
        df["student_id"] = df["student_id"].astype(str).str.strip()

    # 解析 800m/1000m 时间
    for col in ["800米跑", "1000米跑"]:
        if col in df.columns:
            df[col] = df[col].apply(parse_time_to_seconds)

    # 数值列转换
    numeric_cols = [
        "height", "weight", "肺活量", "50米跑", "立定跳远",
        "坐位体前屈", "800米跑", "1000米跑", "仰卧起坐", "引体向上",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def get_applicable_tasks(gender: str) -> List[str]:
    """根据性别返回适用的体测任务列表。

    男生: 肺活量, 50米跑, 立定跳远, 坐位体前屈, 1000米跑, 引体向上
    女生: 肺活量, 50米跑, 立定跳远, 坐位体前屈, 800米跑, 仰卧起坐

    Args:
        gender: '男' 或 '女'

    Returns:
        适用的任务名列表
    """
    if gender == "男":
        return TASKS_COMMON + TASKS_MALE
    elif gender == "女":
        return TASKS_COMMON + TASKS_FEMALE
    else:
        raise ValueError(f"未知性别: {gender}")
