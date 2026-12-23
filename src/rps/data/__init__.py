"""rps.data：数据能力层总入口（X1：7 个职责子包）。"""

from rps.data.checks import CHECK_REGISTRY, CheckFinding, run_checks
from rps.data.config import (
    DatasetConfig,
    ExcludeConfig,
    discover_dataset_layout,
    load_dataset_config,
    load_exclude_config,
)
from rps.data.layouts import LAYOUT_REGISTRY, SampleRecord, parse_group_id, scan_dataset
from rps.data.pipeline import load_split_csv, run_prepare
from rps.data.snapshot import (
    compute_file_sha256,
    load_snapshot,
    verify_snapshot,
)
from rps.data.splits import SPLIT_REGISTRY, SplitRecord, check_group_leakage, split_samples
from rps.data.stats import compute_split_counts, compute_train_mean_std

__all__ = [
    "CHECK_REGISTRY",
    "CheckFinding",
    "DatasetConfig",
    "ExcludeConfig",
    "LAYOUT_REGISTRY",
    "SPLIT_REGISTRY",
    "SampleRecord",
    "SplitRecord",
    "check_group_leakage",
    "compute_file_sha256",
    "compute_split_counts",
    "compute_train_mean_std",
    "discover_dataset_layout",
    "load_dataset_config",
    "load_exclude_config",
    "load_snapshot",
    "load_split_csv",
    "parse_group_id",
    "run_checks",
    "run_prepare",
    "scan_dataset",
    "split_samples",
    "verify_snapshot",
]
