"""rps.data.splits：数据集切分子包（M4 / X10）。"""

from rps.data.splits.splitters import (
    SPLIT_REGISTRY,
    SplitRecord,
    check_group_leakage,
    split_samples,
)

__all__ = [
    "SPLIT_REGISTRY",
    "SplitRecord",
    "check_group_leakage",
    "split_samples",
]
