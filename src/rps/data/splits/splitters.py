"""数据集切分器与组泄漏校验（能力层 data.splits，对应 M4 与 X10）。

支持三种策略：
1. group_prefix（推荐，X10）：按手模文件名前缀整组划入 train/val/test，彻底防止同组连续帧泄漏。
2. stratified：按类别分层随机划分（保持每类比例大致相同）。
3. random：全局随机划分。
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from rps.common import DataIntegrityError, Registry
from rps.data.layouts import SampleRecord


@dataclass(frozen=True)
class SplitRecord:
    """划分后的标准表行结构（写入 split.csv）。"""

    path: str
    class_name: str
    label: int
    group_id: str
    split: str  # "train" | "val" | "test" | "excluded"


SplitFunc = Callable[[list[SampleRecord], dict[str, float], int], dict[str, str]]
SPLIT_REGISTRY: Registry[SplitFunc] = Registry("数据集划分策略")


def _allocate_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """按比例分配整数样本/组数量，并在总量 >= 3 时保证 train/val/test 各至少 1 个。"""
    if total == 0:
        return {"train": 0, "val": 0, "test": 0}
    if total < 3:
        raise DataIntegrityError(
            f"可用于划分的数量不足（仅 {total} 个），至少需要 3 个才能覆盖 train/val/test"
        )

    raw_train = total * ratios["train"]
    raw_val = total * ratios["val"]
    n_val = max(1, round(raw_val))
    n_test = max(1, round(total * ratios["test"]))
    n_train = total - n_val - n_test

    # 极端比例或小总量下保证三份均 >= 1
    while n_train < 1:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
        n_train = total - n_val - n_test

    # 若 raw_train 本应很大，防止舍入偏差
    if n_train < 1:
        raise DataIntegrityError(f"无法将数量 {total} 按比例 {ratios} 合理划分为 train/val/test")
    _ = raw_train
    return {"train": n_train, "val": n_val, "test": n_test}


@SPLIT_REGISTRY.register("random")
def split_random(
    samples: list[SampleRecord],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """全局随机划分。"""
    rng = random.Random(seed)
    items = list(samples)
    rng.shuffle(items)
    counts = _allocate_counts(len(items), ratios)

    assignments: dict[str, str] = {}
    n_train = counts["train"]
    n_val = counts["val"]
    for idx, rec in enumerate(items):
        if idx < n_train:
            assignments[rec.path] = "train"
        elif idx < n_train + n_val:
            assignments[rec.path] = "val"
        else:
            assignments[rec.path] = "test"
    return assignments


@SPLIT_REGISTRY.register("stratified")
def split_stratified(
    samples: list[SampleRecord],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """按类别分层随机划分。"""
    rng = random.Random(seed)
    by_class: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in samples:
        by_class[rec.class_name].append(rec)

    assignments: dict[str, str] = {}
    for cls_name in sorted(by_class.keys()):
        items = list(by_class[cls_name])
        rng.shuffle(items)
        counts = _allocate_counts(len(items), ratios)
        n_train = counts["train"]
        n_val = counts["val"]
        for idx, rec in enumerate(items):
            if idx < n_train:
                assignments[rec.path] = "train"
            elif idx < n_train + n_val:
                assignments[rec.path] = "val"
            else:
                assignments[rec.path] = "test"
    return assignments


@SPLIT_REGISTRY.register("group_prefix")
def split_group_prefix(
    samples: list[SampleRecord],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """按类别内部的手模前缀 group_id 整组划分（X10，防同组连续帧泄漏）。

    同一类别的同一只手模（例如 rock07-k03 的 120 帧）必须完整落入同一个切分。
    若某个 group_id 同时出现在多个类别中（极端异常），则按主类别整组分配避免跨切分泄漏。
    """
    rng = random.Random(seed)
    by_group: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in samples:
        by_group[rec.group_id].append(rec)

    # 先确定每个组的主类别（正常情况下每组只属于一个类别）
    groups_by_class: dict[str, list[str]] = defaultdict(list)
    for group_id in sorted(by_group.keys()):
        cls_counter = Counter(rec.class_name for rec in by_group[group_id])
        primary_cls = sorted(cls_counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        groups_by_class[primary_cls].append(group_id)

    assignments: dict[str, str] = {}
    for cls_name in sorted(groups_by_class.keys()):
        group_ids = list(groups_by_class[cls_name])
        rng.shuffle(group_ids)
        counts = _allocate_counts(len(group_ids), ratios)
        n_train = counts["train"]
        n_val = counts["val"]
        for idx, gid in enumerate(group_ids):
            if idx < n_train:
                target_split = "train"
            elif idx < n_train + n_val:
                target_split = "val"
            else:
                target_split = "test"
            for rec in by_group[gid]:
                assignments[rec.path] = target_split
    return assignments


def check_group_leakage(split_records: list[SplitRecord]) -> list[tuple[str, list[str]]]:
    """检查是否存在同一个 group_id 跨越 train/val/test 多个切分的泄漏情况。"""
    group_splits: dict[str, set[str]] = defaultdict(set)
    for rec in split_records:
        if rec.split == "excluded":
            continue
        group_splits[rec.group_id].add(rec.split)

    leaked: list[tuple[str, list[str]]] = []
    for gid, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            leaked.append((gid, sorted(splits)))
    return leaked


def split_samples(
    samples: list[SampleRecord],
    strategy: str,
    ratios: dict[str, float],
    seed: int,
    excluded_paths: set[str] | None = None,
    file_label: str = "<dataset.yaml>",
) -> list[SplitRecord]:
    """执行划分并返回完整的 SplitRecord 列表（被剔除样本标记为 excluded）。"""
    excluded = excluded_paths or set()
    active_samples = [s for s in samples if s.path not in excluded and s.label >= 0]

    splitter = SPLIT_REGISTRY.get(strategy, file_label=file_label, field_path="split.strategy")
    assignments = splitter(active_samples, ratios, seed)

    result: list[SplitRecord] = []
    for s in samples:
        if s.path in excluded:
            sp = "excluded"
        elif s.path in assignments:
            sp = assignments[s.path]
        else:
            sp = "excluded"
        result.append(
            SplitRecord(
                path=s.path,
                class_name=s.class_name,
                label=s.label,
                group_id=s.group_id,
                split=sp,
            )
        )

    # 若使用按组划分，必须断言零组泄漏
    if strategy == "group_prefix":
        leaked = check_group_leakage(result)
        if leaked:
            detail = ", ".join(f"{gid}->{sps}" for gid, sps in leaked[:5])
            raise DataIntegrityError(f"group_prefix 划分检测到组泄漏: {detail}")

    return result
