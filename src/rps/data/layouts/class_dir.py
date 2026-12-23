"""按子目录分类的数据组织扫描器（class_dir）。

目录结构示例：
    data/raw/rps/
      ├── paper/paper01-000.png
      ├── rock/rock01-000.png
      └── scissors/scissors01-000.png
未知目录名不会悄悄丢弃，而是保留为 label=-1 交给检查报告处理。
"""

from __future__ import annotations

from pathlib import Path

from rps.data.config import DatasetConfig
from rps.data.layouts.base import LAYOUT_REGISTRY, SampleRecord, build_label_map, parse_group_id


@LAYOUT_REGISTRY.register("class_dir")
def scan_class_dir(raw_dir: Path, config: DatasetConfig) -> list[SampleRecord]:
    """扫描按类别子目录存放的数据集。"""
    label_map = build_label_map(config.class_names)
    allowed_exts = set(config.layout.extensions)
    records: list[SampleRecord] = []

    for class_dir in sorted(raw_dir.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        class_name = class_dir.name
        label = label_map.get(class_name, -1)

        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.name.startswith("."):
                continue
            if img_path.suffix.lower() not in allowed_exts:
                continue
            rel_path = img_path.relative_to(raw_dir).as_posix()
            group_id = parse_group_id(
                img_path.name,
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
