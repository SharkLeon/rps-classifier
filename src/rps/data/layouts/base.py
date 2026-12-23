"""数据组织形式基础结构与注册表（能力层 data.layouts）。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rps.common import DataIntegrityError, Registry
from rps.data.config import DatasetConfig


@dataclass(frozen=True)
class SampleRecord:
    """标准样本表行结构（写入 samples.csv / split.csv）。"""

    path: str
    class_name: str
    label: int
    group_id: str


LayoutScanner = Callable[[Path, DatasetConfig], list[SampleRecord]]
LAYOUT_REGISTRY: Registry[LayoutScanner] = Registry("数据组织形式")


def parse_group_id(filename: str, delimiter: str = "-", rsplit_count: int = 1) -> str:
    """从文件名提取手模分组前缀（X10）。

    例如：
    - paper01-000.png   -> paper01
    - rock07-k03-000.png -> rock07-k03（必须用 rsplit 从右侧切分）
    - img_without_dash.png -> img_without_dash
    """
    stem = Path(filename).stem
    if delimiter and delimiter in stem:
        return stem.rsplit(delimiter, rsplit_count)[0]
    return stem


def build_label_map(class_names: tuple[str, ...]) -> dict[str, int]:
    """构建类别名到整数编号的映射。"""
    return {name: idx for idx, name in enumerate(class_names)}


def scan_dataset(raw_dir: Path, config: DatasetConfig) -> list[SampleRecord]:
    """根据配置中的 layout.type 调用对应扫描器，生成标准样本表。"""
    if not raw_dir.is_dir():
        raise DataIntegrityError(f"原始数据目录不存在: {raw_dir}")

    scanner = LAYOUT_REGISTRY.get(
        config.layout.type,
        file_label=f"configs/datasets/{config.dataset_name}/dataset.yaml",
        field_path="layout.type",
    )
    records = scanner(raw_dir, config)
    if not records:
        raise DataIntegrityError(f"在目录 {raw_dir} 中未扫描到任何样本文件")
    return sorted(records, key=lambda item: item.path)
