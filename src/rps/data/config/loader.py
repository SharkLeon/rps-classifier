"""数据集配置与剔除清单加载/校验（能力层 data.config，对应 M3 与 X4）。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rps.common import (
    ConfigError,
    FieldRule,
    ProjectPaths,
    compute_dict_fingerprint,
    load_strict_yaml,
    validate_mapping,
    validate_str_list,
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class LayoutConfig:
    type: str
    manifest_file: str
    extensions: tuple[str, ...]
    group_delimiter: str
    group_rsplit_count: int


@dataclass(frozen=True)
class ChecksConfig:
    enabled: tuple[str, ...]
    params: dict[str, Any]


@dataclass(frozen=True)
class SplitConfig:
    strategy: str
    seed: int
    ratios: dict[str, float]


@dataclass(frozen=True)
class DatasetConfig:
    schema_version: int
    dataset_name: str
    raw_dir: str
    processed_dir: str
    class_names: tuple[str, ...]
    expected_channels: int
    allowed_raw_modes: tuple[str, ...]
    layout: LayoutConfig
    checks: ChecksConfig
    split: SplitConfig
    config_fingerprint: str


@dataclass(frozen=True)
class ExcludeItem:
    path: str
    reason: str


@dataclass(frozen=True)
class ExcludeConfig:
    schema_version: int
    items: tuple[ExcludeItem, ...]


def load_dataset_config(dataset_name: str, paths: ProjectPaths) -> DatasetConfig:
    """读取并严格校验 configs/datasets/<dataset_name>/dataset.yaml。"""
    yaml_path = paths.dataset_yaml_path(dataset_name)
    file_label = f"configs/datasets/{dataset_name}/dataset.yaml"
    raw = load_strict_yaml(yaml_path, file_label=file_label)

    validate_mapping(
        raw,
        {
            "schema_version": FieldRule(int),
            "dataset_name": FieldRule(str),
            "raw_dir": FieldRule(str),
            "processed_dir": FieldRule(str),
            "class_names": FieldRule(list),
            "expected_channels": FieldRule(int),
            "allowed_raw_modes": FieldRule(list),
            "layout": FieldRule(dict),
            "checks": FieldRule(dict),
            "split": FieldRule(dict),
        },
        file_label,
    )

    if raw["schema_version"] != 1:
        raise ConfigError(
            file_label, "schema_version", f"仅支持 schema_version=1，实际为 {raw['schema_version']}"
        )
    if raw["dataset_name"] != dataset_name:
        raise ConfigError(
            file_label,
            "dataset_name",
            f"配置名 '{raw['dataset_name']}' 与命令指定的数据集 '{dataset_name}' 不一致",
        )
    if raw["expected_channels"] not in (1, 3):
        raise ConfigError(file_label, "expected_channels", "仅支持 1 或 3 通道输入")

    class_names = tuple(validate_str_list(raw["class_names"], file_label, "class_names"))
    allowed_raw_modes = tuple(
        validate_str_list(raw["allowed_raw_modes"], file_label, "allowed_raw_modes")
    )

    # 校验 layout 段
    layout_raw = validate_mapping(
        raw["layout"],
        {
            "type": FieldRule(str),
            "manifest_file": FieldRule(str, required=False),
            "extensions": FieldRule(list),
            "group_delimiter": FieldRule(str),
            "group_rsplit_count": FieldRule(int),
        },
        file_label,
        section="layout",
    )
    if layout_raw["group_rsplit_count"] < 1:
        raise ConfigError(file_label, "layout.group_rsplit_count", "必须 >= 1")
    extensions = tuple(
        ext.lower()
        for ext in validate_str_list(layout_raw["extensions"], file_label, "layout.extensions")
    )

    # 校验 checks 段
    checks_raw = validate_mapping(
        raw["checks"],
        {
            "enabled": FieldRule(list),
            "params": FieldRule(dict),
        },
        file_label,
        section="checks",
    )
    enabled_checks = tuple(validate_str_list(checks_raw["enabled"], file_label, "checks.enabled"))
    params_raw = validate_mapping(
        checks_raw["params"],
        {
            "min_width": FieldRule(int, required=False),
            "min_height": FieldRule(int, required=False),
            "max_imbalance_ratio": FieldRule(float, required=False),
            "expected_modes": FieldRule(list, required=False),
        },
        file_label,
        section="checks.params",
    )
    if "expected_modes" in params_raw:
        validate_str_list(params_raw["expected_modes"], file_label, "checks.params.expected_modes")

    # 校验 split 段
    split_raw = validate_mapping(
        raw["split"],
        {
            "strategy": FieldRule(str),
            "seed": FieldRule(int),
            "ratios": FieldRule(dict),
        },
        file_label,
        section="split",
    )
    ratios_raw = validate_mapping(
        split_raw["ratios"],
        {
            "train": FieldRule(float),
            "val": FieldRule(float),
            "test": FieldRule(float),
        },
        file_label,
        section="split.ratios",
    )
    ratios = {k: float(ratios_raw[k]) for k in ("train", "val", "test")}
    for name, val in ratios.items():
        if val <= 0.0 or val >= 1.0:
            raise ConfigError(
                file_label, f"split.ratios.{name}", f"比例必须在 (0, 1) 之间，实际为 {val}"
            )
    ratio_sum = sum(ratios.values())
    if abs(ratio_sum - 1.0) > 1e-4:
        raise ConfigError(
            file_label,
            "split.ratios",
            f"train/val/test 比例之和必须等于 1.0，实际为 {ratio_sum:.4f}",
        )

    return DatasetConfig(
        schema_version=raw["schema_version"],
        dataset_name=raw["dataset_name"],
        raw_dir=raw["raw_dir"],
        processed_dir=raw["processed_dir"],
        class_names=class_names,
        expected_channels=raw["expected_channels"],
        allowed_raw_modes=allowed_raw_modes,
        layout=LayoutConfig(
            type=layout_raw["type"],
            manifest_file=layout_raw.get("manifest_file", "manifest.csv"),
            extensions=extensions,
            group_delimiter=layout_raw["group_delimiter"],
            group_rsplit_count=layout_raw["group_rsplit_count"],
        ),
        checks=ChecksConfig(
            enabled=enabled_checks,
            params=dict(params_raw),
        ),
        split=SplitConfig(
            strategy=split_raw["strategy"],
            seed=split_raw["seed"],
            ratios=ratios,
        ),
        config_fingerprint=compute_dict_fingerprint(raw),
    )


def load_exclude_config(dataset_name: str, paths: ProjectPaths) -> ExcludeConfig:
    """读取并严格校验 configs/datasets/<dataset_name>/exclude.yaml。"""
    yaml_path = paths.exclude_yaml_path(dataset_name)
    file_label = f"configs/datasets/{dataset_name}/exclude.yaml"
    raw = load_strict_yaml(yaml_path, file_label=file_label)

    validate_mapping(
        raw,
        {
            "schema_version": FieldRule(int),
            "items": FieldRule(list),
        },
        file_label,
    )
    if raw["schema_version"] != 1:
        raise ConfigError(
            file_label, "schema_version", f"仅支持 schema_version=1，实际为 {raw['schema_version']}"
        )

    items: list[ExcludeItem] = []
    for idx, entry in enumerate(raw["items"]):
        entry_dict = validate_mapping(
            entry,
            {
                "path": FieldRule(str),
                "reason": FieldRule(str),
            },
            file_label,
            section=f"items[{idx}]",
        )
        items.append(
            ExcludeItem(path=entry_dict["path"].replace("\\", "/"), reason=entry_dict["reason"])
        )

    return ExcludeConfig(schema_version=raw["schema_version"], items=tuple(items))


def discover_dataset_layout(raw_dir: Path) -> dict[str, Any]:
    """探测原始数据集目录结构，辅助判断组织形式并给出配置建议（X4）。"""
    if not raw_dir.is_dir():
        raise ConfigError(str(raw_dir), "", f"目录不存在: {raw_dir}")

    manifest_candidates = sorted(p.name for p in raw_dir.glob("*.csv") if p.is_file())
    if manifest_candidates:
        manifest_path = raw_dir / manifest_candidates[0]
        classes: set[str] = set()
        total = 0
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total += 1
                if row.get("class_name"):
                    classes.add(row["class_name"].strip())
        return {
            "suggested_layout": "manifest_csv",
            "manifest_file": manifest_candidates[0],
            "class_names": sorted(classes),
            "sample_count": total,
        }

    subdirs = [d for d in sorted(raw_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    if subdirs:
        class_counts: dict[str, int] = {}
        for d in subdirs:
            cnt = sum(
                1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
            )
            if cnt > 0:
                class_counts[d.name] = cnt
        if class_counts:
            return {
                "suggested_layout": "class_dir",
                "class_names": sorted(class_counts.keys()),
                "class_counts": class_counts,
                "sample_count": sum(class_counts.values()),
            }

    flat_images = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    ]
    return {
        "suggested_layout": "filename_prefix",
        "class_names": [],
        "sample_count": len(flat_images),
    }
