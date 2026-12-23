"""按 CSV 清单分类的数据组织扫描器（manifest_csv）。

清单字段要求：
- path: 相对 raw_dir 的图片路径
- class_name: 类别名称（未知类别记 label=-1 保留）
- group_id: 可选列；若未提供则按文件名自动提取前缀
"""

from __future__ import annotations

import csv
from pathlib import Path

from rps.common import DataIntegrityError
from rps.data.config import DatasetConfig
from rps.data.layouts.base import LAYOUT_REGISTRY, SampleRecord, build_label_map, parse_group_id


@LAYOUT_REGISTRY.register("manifest_csv")
def scan_manifest_csv(raw_dir: Path, config: DatasetConfig) -> list[SampleRecord]:
    """扫描通过 manifest CSV 清单描述的数据集。"""
    manifest_path = raw_dir / config.layout.manifest_file
    if not manifest_path.is_file():
        raise DataIntegrityError(f"清单文件不存在: {manifest_path}")

    label_map = build_label_map(config.class_names)
    records: list[SampleRecord] = []

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise DataIntegrityError(f"清单文件为空或缺少表头: {manifest_path}")
        required_cols = {"path", "class_name"}
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise DataIntegrityError(f"清单文件 {manifest_path} 缺少必填列: {sorted(missing)}")

        for row_idx, row in enumerate(reader, start=2):
            rel_path = (row.get("path") or "").strip().replace("\\", "/")
            class_name = (row.get("class_name") or "").strip()
            if not rel_path or not class_name:
                raise DataIntegrityError(
                    f"清单文件 {manifest_path} 第 {row_idx} 行存在空 path 或空 class_name"
                )

            label = label_map.get(class_name, -1)
            raw_group = (row.get("group_id") or "").strip()
            group_id = raw_group or parse_group_id(
                Path(rel_path).name,
                delimiter=config.layout.group_delimiter,
                rsplit_count=config.layout.group_rsplit_count,
            )
            records.append(
                SampleRecord(
                    path=rel_path,
                    class_name=class_name,
                    label=label,
                    group_id=group_id,
                )
            )
    return records
