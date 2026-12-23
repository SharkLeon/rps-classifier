"""rps.data.stats：数据集统计与训练集归一化计算子包。"""

from rps.data.stats.summary import compute_split_counts, compute_train_mean_std

__all__ = [
    "compute_split_counts",
    "compute_train_mean_std",
]
