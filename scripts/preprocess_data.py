#!/usr/bin/env python3
"""
Step 0: 数据预处理脚本
=======================

按照 structure.md §2.2 的预处理流水线：
  1. 关键点筛选与归一化：去除面部关键点，以骨盆为原点，按身高归一化
  2. 序列长度统一：线性插值到固定帧数
  3. 数据集划分：按学生ID分组，生成训练/验证/测试集索引文件

用法:
    python scripts/preprocess_data.py [--options]

    # 使用默认参数
    python scripts/preprocess_data.py

    # 自定义参数
    python scripts/preprocess_data.py --target_frames 2400 --val_ratio 0.2 --test_ratio 0.15

    # 生成 K 折交叉验证划分
    python scripts/preprocess_data.py --kfold 5

依赖:
    - numpy, pandas (标准数据科学库)
    - 可选: scipy（若未安装，使用纯 numpy 插值）

输出:
    - data/processed/*.npy           : 标准化后的骨架序列
    - data/processed/metadata.csv    : 样本元数据与标签
    - data/processed/preprocess_report.json : 预处理统计报告
    - data/splits/train.json         : 训练集样本ID列表
    - data/splits/val.json           : 验证集样本ID列表
    - data/splits/test.json          : 测试集样本ID列表
    - data/splits/split_info.json    : 划分统计信息
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# 将项目根目录加入路径，以便导入 src 下的模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import (
    ALL_TASKS,
    BODY_INDICES,
    FACE_INDICES,
    MIN_FRAMES,
    TASKS_COMMON,
    TASKS_FEMALE,
    TASKS_MALE,
    JOINT_GROUPS,
    extract_skeleton_array,
    get_applicable_tasks,
    interpolate_sequence,
    load_labels,
    load_ndjson,
    normalize_skeleton,
    parse_time_to_seconds,
)


# ============================================================
# 主流水线函数
# ============================================================

def discover_samples(raw_dir: str) -> List[Dict]:
    """扫描原始数据目录，发现所有有效的（学生, NDJSON文件）对。

    目录结构: data/raw/{student_id}/{hash}.ndjson

    Args:
        raw_dir: 原始数据根目录

    Returns:
        样本列表，每个元素为:
          - student_id (str): 学籍号
          - ndjson_path (str): NDJSON 文件完整路径
          - ndjson_name (str): NDJSON 文件名（不含扩展名）
          - frame_count (int): 帧数
    """
    raw_path = Path(raw_dir)
    samples = []

    for student_dir in sorted(raw_path.iterdir()):
        if not student_dir.is_dir():
            continue

        student_id = student_dir.name
        ndjson_files = sorted(student_dir.glob("*.ndjson"))

        for ndjson_path in ndjson_files:
            # 快速统计帧数（只读行数）
            with open(ndjson_path, "r", encoding="utf-8") as f:
                frame_count = sum(1 for _ in f)

            samples.append({
                "student_id": student_id,
                "ndjson_path": str(ndjson_path),
                "ndjson_name": ndjson_path.stem,
                "frame_count": frame_count,
            })

    return samples


def process_single_sample(
    ndjson_path: str,
    student_id: str,
    height_cm: float,
    target_frames: int,
    output_dir: str,
) -> Optional[str]:
    """处理单个 NDJSON 文件，生成标准化骨架 .npy 文件。

    Args:
        ndjson_path: NDJSON 文件路径
        student_id: 学生学籍号
        height_cm: 身高（厘米）
        target_frames: 目标帧数
        output_dir: 输出目录

    Returns:
        输出 .npy 文件路径，若文件损坏则返回 None
    """
    # 加载 NDJSON
    frames = load_ndjson(ndjson_path)
    if len(frames) < MIN_FRAMES:
        return None

    try:
        # 提取骨架数组
        coords = extract_skeleton_array(frames)  # (T, 33, 3)

        # 检查关键点数量
        if coords.shape[1] != 33:
            print(f"  [WARN] {ndjson_path}: 关键点数={coords.shape[1]}，期望33，跳过")
            return None

        # 标准化
        coords_norm = normalize_skeleton(coords, height_cm, target_frames)

        # 保存为 .npy
        # 输出路径: data/processed/{student_id}/{ndjson_name}.npy
        student_out_dir = Path(output_dir) / student_id
        student_out_dir.mkdir(parents=True, exist_ok=True)

        ndjson_name = Path(ndjson_path).stem
        sample_id = f"{student_id}_{ndjson_name}"
        output_path = student_out_dir / f"{ndjson_name}.npy"
        np.save(str(output_path), coords_norm)

        return str(output_path)

    except Exception as e:
        print(f"  [ERROR] 处理 {ndjson_path} 时出错: {e}")
        return None


def build_split_indices(
    metadata: pd.DataFrame,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> Dict[str, List[str]]:
    """按学生ID分组划分数据集。

    确保同一学生的所有样本只出现在一个集合中。
    使用分层策略：按性别分层，尽量保证各集合的性别分布一致。

    Args:
        metadata: 样本元数据 DataFrame（含 student_id, gender 列）
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子

    Returns:
        {"train": [sample_id, ...], "val": [...], "test": [...]}
    """
    rng = np.random.RandomState(random_seed)

    # 获取唯一的 (student_id, gender) 对
    student_info = metadata.groupby("student_id")["gender"].first().reset_index()

    # 按性别分层：分别对男生和女生做划分
    train_students = []
    val_students = []
    test_students = []

    for gender in ["男", "女"]:
        gender_students = student_info[student_info["gender"] == gender]["student_id"].tolist()
        n = len(gender_students)

        if n == 0:
            continue

        # 打乱
        shuffled = list(rng.permutation(gender_students))

        # 计算划分点
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        n_train = n - n_val - n_test

        if n_train < 1:
            # 样本太少，全放训练集
            train_students.extend(shuffled)
        else:
            train_students.extend(shuffled[:n_train])
            val_students.extend(shuffled[n_train : n_train + n_val])
            test_students.extend(shuffled[n_train + n_val :])

    # 按 student_id 映射到 sample_id
    def get_sample_ids(students: List[str]) -> List[str]:
        mask = metadata["student_id"].isin(students)
        return metadata.loc[mask, "sample_id"].tolist()

    splits = {
        "train": get_sample_ids(train_students),
        "val": get_sample_ids(val_students),
        "test": get_sample_ids(test_students),
    }

    return splits


def build_kfold_splits(
    metadata: pd.DataFrame,
    n_folds: int,
    random_seed: int,
) -> List[Dict[str, List[str]]]:
    """生成 K 折交叉验证划分（按学生ID分组，按性别分层）。

    Args:
        metadata: 样本元数据
        n_folds: 折数
        random_seed: 随机种子

    Returns:
        [{fold_0: {"train": [...], "val": [...]}}, ...]
    """
    rng = np.random.RandomState(random_seed)

    student_info = metadata.groupby("student_id")["gender"].first().reset_index()

    folds = [{"train": [], "val": []} for _ in range(n_folds)]

    for gender in ["男", "女"]:
        gender_students = student_info[student_info["gender"] == gender]["student_id"].tolist()
        n = len(gender_students)
        if n == 0:
            continue

        shuffled = list(rng.permutation(gender_students))

        # 将学生分配到各折
        fold_size = n // n_folds
        remainder = n % n_folds

        start = 0
        for fold_idx in range(n_folds):
            extra = 1 if fold_idx < remainder else 0
            end = start + fold_size + extra
            val_students_fold = shuffled[start:end]
            train_students_fold = [s for s in shuffled if s not in val_students_fold]

            # 映射到 sample_id
            folds[fold_idx]["val"].extend(
                metadata[metadata["student_id"].isin(val_students_fold)]["sample_id"].tolist()
            )
            folds[fold_idx]["train"].extend(
                metadata[metadata["student_id"].isin(train_students_fold)]["sample_id"].tolist()
            )
            start = end

    # 对每个 fold 内部 shuffle（可选，保证训练顺序不偏差）
    for fold in folds:
        rng.shuffle(fold["train"])
        rng.shuffle(fold["val"])

    return folds


# ============================================================
# 统计报告
# ============================================================

def generate_report(
    all_samples: List[Dict],
    metadata: pd.DataFrame,
    splits: Dict[str, List[str]],
    target_frames: int,
    config: Dict,
) -> Dict:
    """生成预处理统计报告。"""
    n_total = len(all_samples)
    n_valid = len(metadata)
    n_skipped = n_total - n_valid

    # 帧数分布
    frame_counts = [s["frame_count"] for s in all_samples]
    valid_frame_counts = [
        s["frame_count"] for s in all_samples
        if f"{s['student_id']}_{s['ndjson_name']}" in metadata["sample_id"].values
    ]

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
        "total_ndjson_files": n_total,
        "valid_samples": n_valid,
        "skipped_samples": n_skipped,
        "unique_students": int(metadata["student_id"].nunique()),
        "frame_statistics": {
            "min": int(np.min(frame_counts)) if frame_counts else 0,
            "max": int(np.max(frame_counts)) if frame_counts else 0,
            "mean": float(np.mean(frame_counts)) if frame_counts else 0,
            "median": float(np.median(frame_counts)) if frame_counts else 0,
            "valid_min": int(np.min(valid_frame_counts)) if valid_frame_counts else 0,
            "valid_max": int(np.max(valid_frame_counts)) if valid_frame_counts else 0,
            "valid_mean": float(np.mean(valid_frame_counts)) if valid_frame_counts else 0,
        },
        "target_frames": target_frames,
        "split_sizes": {
            "train": len(splits.get("train", [])),
            "val": len(splits.get("val", [])),
            "test": len(splits.get("test", [])),
        },
        "gender_distribution": (
            metadata.groupby("gender")["sample_id"].nunique().to_dict()
        ),
        "samples_per_student": (
            metadata.groupby("student_id")["sample_id"]
            .count()
            .describe()
            .to_dict()
        ),
    }

    return report


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Step 0: 数据预处理 — 标准化骨架序列并按学生ID划分数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/preprocess_data.py
  python scripts/preprocess_data.py --target_frames 2400 --val_ratio 0.2
  python scripts/preprocess_data.py --kfold 5
        """,
    )

    # 路径参数
    parser.add_argument("--raw_dir", type=str, default="data/raw",
                        help="原始数据目录 (default: data/raw)")
    parser.add_argument("--csv_name", type=str, default="体测结果1.CSV",
                        help="体测CSV文件名 (default: 体测结果1.CSV)")
    parser.add_argument("--processed_dir", type=str, default="data/processed",
                        help="预处理数据输出目录 (default: data/processed)")
    parser.add_argument("--splits_dir", type=str, default="data/splits",
                        help="划分文件输出目录 (default: data/splits)")

    # 处理参数
    parser.add_argument("--target_frames", type=int, default=1800,
                        help="统一插值到的目标帧数 (default: 1800)")
    parser.add_argument("--min_frames", type=int, default=MIN_FRAMES,
                        help=f"最少有效帧数阈值 (default: {MIN_FRAMES})")

    # 划分参数
    parser.add_argument("--val_ratio", type=float, default=0.15,
                        help="验证集比例 (default: 0.15)")
    parser.add_argument("--test_ratio", type=float, default=0.15,
                        help="测试集比例 (default: 0.15)")
    parser.add_argument("--random_seed", type=int, default=42,
                        help="随机种子 (default: 42)")
    parser.add_argument("--kfold", type=int, default=None,
                        help="若指定，生成K折交叉验证划分而非固定划分")

    # 调试参数
    parser.add_argument("--dry_run", action="store_true",
                        help="仅扫描数据，不实际处理")
    parser.add_argument("--verbose", action="store_true",
                        help="详细输出")

    args = parser.parse_args()

    # 转为绝对路径（相对于项目根目录）
    raw_dir = str(PROJECT_ROOT / args.raw_dir)
    csv_path = str(Path(raw_dir) / args.csv_name)
    processed_dir = str(PROJECT_ROOT / args.processed_dir)
    splits_dir = str(PROJECT_ROOT / args.splits_dir)

    print("=" * 60)
    print("Step 0: 跳绳骨架数据预处理")
    print("=" * 60)
    print(f"原始数据目录: {raw_dir}")
    print(f"体测CSV:      {csv_path}")
    print(f"输出目录:     {processed_dir}")
    print(f"划分目录:     {splits_dir}")
    print(f"目标帧数:     {args.target_frames}")
    print(f"最少帧数:     {args.min_frames}")
    print(f"随机种子:     {args.random_seed}")
    if args.kfold:
        print(f"K折交叉验证:  {args.kfold} 折")
    else:
        print(f"划分比例:     训练/{args.val_ratio}/{args.test_ratio}")

    # ---- 1. 加载标签 ----
    print("\n[1/5] 加载体测标签...")
    labels_df = load_labels(csv_path)
    print(f"  已加载 {len(labels_df)} 条学生记录")
    print(f"  列: {labels_df.columns.tolist()}")

    # 打印标签摘要
    for task in ALL_TASKS:
        if task in labels_df.columns:
            valid = labels_df[task].dropna()
            if len(valid) > 0:
                print(f"    {task}: {len(valid)} 人, "
                      f"mean={valid.mean():.1f}, std={valid.std():.1f}")

    # ---- 2. 发现样本 ----
    print("\n[2/5] 扫描原始骨架数据...")
    all_samples = discover_samples(raw_dir)
    print(f"  发现 {len(all_samples)} 个 NDJSON 文件")

    # 帧数分布
    frame_counts = [s["frame_count"] for s in all_samples]
    if frame_counts:
        print(f"  帧数范围: {min(frame_counts)} ~ {max(frame_counts)}")
        print(f"  帧数中位数: {np.median(frame_counts):.0f}")
        print(f"  少于 {args.min_frames} 帧的文件: "
              f"{sum(1 for c in frame_counts if c < args.min_frames)} 个")

    # 按学生统计
    student_file_counts = defaultdict(int)
    for s in all_samples:
        student_file_counts[s["student_id"]] += 1
    print(f"  学生目录数: {len(student_file_counts)}")
    print(f"  每学生文件数: min={min(student_file_counts.values())}, "
          f"max={max(student_file_counts.values())}, "
          f"mean={np.mean(list(student_file_counts.values())):.1f}")

    if args.dry_run:
        print("\n[Dry run] 仅扫描模式，退出。")
        return

    # ---- 3. 处理骨架数据 ----
    print("\n[3/5] 标准化骨架序列...")

    # 建立 student_id → (height, gender) 的快速查找
    student_info = {}
    for _, row in labels_df.iterrows():
        sid = str(row["student_id"]).strip()
        if sid not in student_info:
            student_info[sid] = {
                "height": row.get("height", None),
                "gender": row.get("gender", None),
            }

    metadata_rows = []
    n_processed = 0
    n_skipped = 0
    n_students_without_label = 0

    for sample in all_samples:
        sid = sample["student_id"]
        ndjson_path = sample["ndjson_path"]
        ndjson_name = sample["ndjson_name"]
        sample_id = f"{sid}_{ndjson_name}"

        # 检查是否有标签
        if sid not in student_info:
            if args.verbose:
                print(f"  [SKIP] {sample_id}: 学生不在体测表中")
            n_skipped += 1
            n_students_without_label += 1
            continue

        height = student_info[sid]["height"]
        if height is None or pd.isna(height):
            if args.verbose:
                print(f"  [SKIP] {sample_id}: 身高数据缺失")
            n_skipped += 1
            continue

        # 处理骨架
        output_path = process_single_sample(
            ndjson_path=ndjson_path,
            student_id=sid,
            height_cm=float(height),
            target_frames=args.target_frames,
            output_dir=processed_dir,
        )

        if output_path is None:
            if args.verbose:
                print(f"  [SKIP] {sample_id}: 帧数不足 ({sample['frame_count']} < {args.min_frames})")
            n_skipped += 1
            continue

        # 收集元数据
        label_row = labels_df[labels_df["student_id"] == sid]
        if len(label_row) == 0:
            n_skipped += 1
            continue

        # 取第一条匹配记录（若同一学生有多条体测记录，取第一条）
        row = label_row.iloc[0]

        meta = {
            "sample_id": sample_id,
            "student_id": sid,
            "ndjson_name": ndjson_name,
            "gender": row.get("gender", None),
            "height": row.get("height", None),
            "weight": row.get("weight", None),
            "frame_count_original": sample["frame_count"],
            "frame_count_processed": args.target_frames,
            "npy_path": output_path,
        }

        # 添加体测成绩
        for task in ALL_TASKS:
            meta[task] = row.get(task, None) if task in row.index else None

        metadata_rows.append(meta)
        n_processed += 1

        if args.verbose or n_processed % 20 == 0:
            print(f"  [{n_processed:3d}] {sample_id}: "
                  f"{sample['frame_count']} → {args.target_frames} 帧")

    print(f"\n  处理完成: {n_processed} 个样本, 跳过 {n_skipped} 个")
    if n_students_without_label > 0:
        print(f"  其中 {n_students_without_label} 个文件因学生不在体测表中而跳过")

    if n_processed == 0:
        print("ERROR: 没有有效样本！请检查数据目录和CSV标签。")
        sys.exit(1)

    # ---- 4. 保存元数据 ----
    print("\n[4/5] 保存元数据...")
    metadata = pd.DataFrame(metadata_rows)

    # 按 sample_id 排序
    metadata = metadata.sort_values("sample_id").reset_index(drop=True)

    metadata_path = Path(processed_dir) / "metadata.csv"
    metadata.to_csv(str(metadata_path), index=False, encoding="utf-8-sig")
    print(f"  元数据已保存到: {metadata_path}")
    print(f"  总样本数: {len(metadata)}")
    print(f"  学生数:   {metadata['student_id'].nunique()}")
    print(f"  性别分布: {metadata['gender'].value_counts().to_dict()}")

    # 打印各任务的有效样本数
    print("  各任务有效样本数:")
    for task in ALL_TASKS:
        if task in metadata.columns:
            n_valid = metadata[task].notna().sum()
            print(f"    {task}: {n_valid}")

    # ---- 5. 数据集划分 ----
    print("\n[5/5] 数据集划分...")

    if args.kfold:
        # K 折交叉验证
        kfold_splits = build_kfold_splits(metadata, args.kfold, args.random_seed)

        for fold_idx, fold_split in enumerate(kfold_splits):
            fold_file = Path(splits_dir) / f"fold_{fold_idx}.json"
            with open(fold_file, "w", encoding="utf-8") as f:
                json.dump(fold_split, f, ensure_ascii=False, indent=2)
            print(f"  Fold {fold_idx}: train={len(fold_split['train'])}, "
                  f"val={len(fold_split['val'])} → {fold_file}")

        # 保存 KFold 摘要
        kfold_info = {
            "n_folds": args.kfold,
            "random_seed": args.random_seed,
            "total_samples": len(metadata),
            "folds": {
                i: {"train": len(kfold_splits[i]["train"]),
                    "val": len(kfold_splits[i]["val"])}
                for i in range(args.kfold)
            },
        }
        with open(Path(splits_dir) / "kfold_info.json", "w", encoding="utf-8") as f:
            json.dump(kfold_info, f, ensure_ascii=False, indent=2)

        splits_for_report = {"train": [], "val": [], "test": []}
        # 使用第一折的 train/val 作为报告参考
        splits_for_report["train"] = kfold_splits[0]["train"]
        splits_for_report["val"] = kfold_splits[0]["val"]

    else:
        # 固定 train/val/test 划分
        splits = build_split_indices(
            metadata, args.val_ratio, args.test_ratio, args.random_seed
        )

        for split_name, sample_ids in splits.items():
            split_file = Path(splits_dir) / f"{split_name}.json"
            with open(split_file, "w", encoding="utf-8") as f:
                json.dump(sample_ids, f, ensure_ascii=False, indent=2)
            print(f"  {split_name}: {len(sample_ids)} 样本 → {split_file}")

        # 验证划分正确性
        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        assert len(train_set & val_set) == 0, "train 和 val 有交集！"
        assert len(train_set & test_set) == 0, "train 和 test 有交集！"
        assert len(val_set & test_set) == 0, "val 和 test 有交集！"
        all_ids = train_set | val_set | test_set
        assert len(all_ids) == n_processed, (
            f"划分样本总数 ({len(all_ids)}) != 处理样本数 ({n_processed})"
        )

        # 验证同学生不在多个集合中
        for split_name, sample_ids in splits.items():
            split_students = set()
            for sid_ in sample_ids:
                s = sid_.split("_")[0]
                split_students.add(s)
            for other_name, other_ids in splits.items():
                if other_name == split_name:
                    continue
                other_students = set()
                for sid_ in other_ids:
                    s = sid_.split("_")[0]
                    other_students.add(s)
                overlap = split_students & other_students
                assert len(overlap) == 0, (
                    f"学生 {overlap} 同时出现在 {split_name} 和 {other_name} 中！"
                )

        print("  [OK] 划分验证通过：无学生交叉、无样本遗漏")

        splits_for_report = splits

        # 保存划分信息
        split_info = {
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "random_seed": args.random_seed,
            "split_sizes": {k: len(v) for k, v in splits.items()},
            "split_students": {
                k: len(set(sid.split("_")[0] for sid in v))
                for k, v in splits.items()
            },
        }
        with open(Path(splits_dir) / "split_info.json", "w", encoding="utf-8") as f:
            json.dump(split_info, f, ensure_ascii=False, indent=2)

    # ---- 6. 报告 ----
    print("\n" + "=" * 60)
    print("生成预处理报告...")

    report = generate_report(
        all_samples=all_samples,
        metadata=metadata,
        splits=splits_for_report,
        target_frames=args.target_frames,
        config={
            "raw_dir": args.raw_dir,
            "csv_name": args.csv_name,
            "target_frames": args.target_frames,
            "min_frames": args.min_frames,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "random_seed": args.random_seed,
            "kfold": args.kfold,
        },
    )

    report_path = Path(processed_dir) / "preprocess_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"报告已保存到: {report_path}")
    print(f"\n预处理完成！")
    print(f"  有效样本: {report['valid_samples']}")
    print(f"  跳过文件: {report['skipped_samples']}")
    print(f"  学生人数: {report['unique_students']}")
    print(f"  训练集:   {report['split_sizes'].get('train', 'N/A')} 样本")
    print(f"  验证集:   {report['split_sizes'].get('val', 'N/A')} 样本")
    print(f"  测试集:   {report['split_sizes'].get('test', 'N/A')} 样本")
    print(f"  每样本形状: ({args.target_frames}, 22, 3)")
    print(f"  数据位置: {processed_dir}/")
    print(f"  划分位置: {splits_dir}/")


if __name__ == "__main__":
    main()
