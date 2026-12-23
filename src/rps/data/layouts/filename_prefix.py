"""按文件名前缀分类的数据组织扫描器（filename_prefix）。

适用于所有图片放在同一目录（或嵌套目录）且文件名自带类别前缀的情况，例如：
    paper01-000.png / rock_001.png / testscissors01-003.png
"""

from __future__ import annotations

import re
from pathlib import Path

from rps.data.config import DatasetConfig
from rps.data.layouts.base import LAYOUT_REGISTRY, SampleRecord, build_label_map, parse_group_id


def _infer_class_from_filename(stem: str, class_names: tuple[str, ...]) -> str:
    """从文件名主干推断类别名，优先精确匹配已知类别前缀或子串。"""
    lower_stem = stem.lower()
    # 先按类别名长度倒序匹配前缀（避免短类名误匹配长类名）
    for cls in sorted(class_names, key=len, reverse=True):
        if lower_stem.startswith(cls.lower()):
            return cls
    # 若带 test 前缀（如 testscissors01-003），检查剥离数字和后缀前的核心词
    for cls in sorted(class_names, key=len, reverse=True):
        if lower_stem.startswith(f"test{cls.lower()}"):
            return cls
    # 未匹配到已知类别时提取字母前缀，交由 known_label 检查器报错
    match = re.match(r"^([a-zA-Z]+)", stem)
    return match.group(1) if match else "unknown"


@LAYOUT_REGISTRY.register("filename_prefix")
def scan_filename_prefix(raw_dir: Path, config: DatasetConfig) -> list[SampleRecord]:
    """扫描按文件名前缀区分类别的数据集。"""
    label_map = build_label_map(config.class_names)
    allowed_exts = set(config.layout.extensions)
    records: list[SampleRecord] = []

    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.name.startswith("."):
            continue
        if img_path.suffix.lower() not in allowed_exts:
            continue
        rel_path = img_path.relative_to(raw_dir).as_posix()
        class_name = _infer_class_from_filename(img_path.stem, config.class_names)
        label = label_map.get(class_name, -1)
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
