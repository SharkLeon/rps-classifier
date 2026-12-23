"""统计与训练集归一化参数计算（能力层 data.stats，对应 M4）。

红线：均值 mean 和标准差 std 只能使用训练集（split == "train"）计算，
严禁混入 val 或 test 数据，防止统计量泄漏。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rps.common import DataIntegrityError
from rps.data.splits import SplitRecord


def compute_split_counts(
    split_records: list[SplitRecord],
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """统计各切分的样本数、类别分布及手模组分布。"""
    split_totals: Counter[str] = Counter()
    class_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    groups_by_split: dict[str, set[str]] = defaultdict(set)

    for rec in split_records:
        split_totals[rec.split] += 1
        class_by_split[rec.split][rec.class_name] += 1
        groups_by_split[rec.split].add(rec.group_id)

    per_split: dict[str, Any] = {}
    for sp in ("train", "val", "test", "excluded"):
        if split_totals[sp] == 0 and sp == "excluded":
            continue
        per_split[sp] = {
            "total": split_totals[sp],
            "classes": {cls: class_by_split[sp][cls] for cls in class_names},
            "groups": sorted(groups_by_split[sp]),
            "group_count": len(groups_by_split[sp]),
        }

    return {
        "total_records": len(split_records),
        "split_totals": dict(split_totals),
        "per_split": per_split,
    }


def compute_train_mean_std(
    split_records: list[SplitRecord],
    raw_dir: Path,
    expected_channels: int = 3,
    sample_size: int = 128,
) -> tuple[list[float], list[float]]:
    """仅基于训练集图片计算每通道均值与标准差（像素值归一化到 [0, 1]）。

    为避免高分辨率原图带来过多内存开销，按统一 size 采样后增量计算一阶矩和二阶矩。
    """
    train_records = [r for r in split_records if r.split == "train"]
    if not train_records:
        raise DataIntegrityError("训练集样本为空，无法计算归一化均值与标准差")

    channel_sum = np.zeros(expected_channels, dtype=np.float64)
    channel_sq_sum = np.zeros(expected_channels, dtype=np.float64)
    total_pixels = 0

    target_mode = "RGB" if expected_channels == 3 else "L"
    for rec in train_records:
        img_path = raw_dir / rec.path
        with Image.open(img_path) as img:
            converted = img.convert(target_mode)
            if sample_size > 0 and converted.size != (sample_size, sample_size):
                converted = converted.resize((sample_size, sample_size), Image.Resampling.BILINEAR)
            arr = np.asarray(converted, dtype=np.float64) / 255.0

        if expected_channels == 1 and arr.ndim == 2:
            arr = arr[:, :, np.newaxis]

        pixels = arr.reshape(-1, expected_channels)
        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += (pixels * pixels).sum(axis=0)
        total_pixels += pixels.shape[0]

    mean = channel_sum / total_pixels
    var = np.maximum(channel_sq_sum / total_pixels - mean * mean, 1e-12)
    std = np.sqrt(var)

    return [round(float(x), 6) for x in mean], [round(float(x), 6) for x in std]
