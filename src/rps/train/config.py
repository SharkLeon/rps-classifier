"""训练配置加载与严格校验（流程层 train，对应 X6 第一档）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rps.common import (
    ConfigError,
    FieldRule,
    compute_dict_fingerprint,
    load_strict_yaml,
    validate_mapping,
)


@dataclass(frozen=True)
class TrainConfig:
    schema_version: int
    dataset_name: str
    model_name: str
    image_size: int | None
    batch_size: int
    epochs: int
    lr: float | None
    weight_decay: float
    patience: int
    seed: int
    num_workers: int
    device: str
    augmentations: dict[str, dict[str, Any]]
    config_fingerprint: str
    raw_dict: dict[str, Any]


def load_train_config(
    config_path: str | Path,
    *,
    overrides: dict[str, Any] | None = None,
) -> TrainConfig:
    """读取并严格校验训练 YAML 配置，支持命令行显式覆盖常用超参。"""
    p = Path(config_path)
    file_label = p.name
    raw = dict(load_strict_yaml(p, file_label=file_label))

    validate_mapping(
        raw,
        {
            "schema_version": FieldRule(int),
            "dataset_name": FieldRule(str),
            "model_name": FieldRule(str),
            "image_size": FieldRule(int, allow_none=True),
            "batch_size": FieldRule(int),
            "epochs": FieldRule(int),
            "lr": FieldRule(float, allow_none=True),
            "weight_decay": FieldRule(float),
            "patience": FieldRule(int),
            "seed": FieldRule(int),
            "num_workers": FieldRule(int),
            "device": FieldRule(str, choices=("auto", "cpu", "cuda")),
            "augmentations": FieldRule(dict),
        },
        file_label,
    )

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                raw[k] = v

    if raw["schema_version"] != 1:
        raise ConfigError(
            file_label, "schema_version", f"仅支持 schema_version=1，实际为 {raw['schema_version']}"
        )
    if raw["batch_size"] < 1:
        raise ConfigError(file_label, "batch_size", "必须 >= 1")
    if raw["epochs"] < 1:
        raise ConfigError(file_label, "epochs", "必须 >= 1")
    if raw["patience"] < 1:
        raise ConfigError(file_label, "patience", "必须 >= 1")
    if raw["image_size"] is not None and raw["image_size"] < 16:
        raise ConfigError(file_label, "image_size", "输入尺寸必须 >= 16")
    if raw["lr"] is not None and float(raw["lr"]) <= 0:
        raise ConfigError(file_label, "lr", "学习率必须 > 0")
    if float(raw["weight_decay"]) < 0:
        raise ConfigError(file_label, "weight_decay", "weight_decay 不能为负数")
    if raw["num_workers"] < 0:
        raise ConfigError(file_label, "num_workers", "num_workers 不能为负数")

    # 基础校验 augmentations 字段类型（具体增强名和参数由 augment.py 注册表严格校验）
    aug_dict: dict[str, dict[str, Any]] = {}
    for aug_name, aug_cfg in raw["augmentations"].items():
        if not isinstance(aug_cfg, dict):
            raise ConfigError(file_label, f"augmentations.{aug_name}", "增强配置必须是字典")
        if "enabled" not in aug_cfg or not isinstance(aug_cfg["enabled"], bool):
            raise ConfigError(
                file_label, f"augmentations.{aug_name}.enabled", "缺少布尔型 enabled 开关"
            )
        aug_dict[str(aug_name)] = dict(aug_cfg)

    return TrainConfig(
        schema_version=raw["schema_version"],
        dataset_name=raw["dataset_name"],
        model_name=raw["model_name"],
        image_size=raw["image_size"],
        batch_size=raw["batch_size"],
        epochs=raw["epochs"],
        lr=float(raw["lr"]) if raw["lr"] is not None else None,
        weight_decay=float(raw["weight_decay"]),
        patience=raw["patience"],
        seed=raw["seed"],
        num_workers=raw["num_workers"],
        device=raw["device"],
        augmentations=aug_dict,
        config_fingerprint=compute_dict_fingerprint(raw),
        raw_dict=raw,
    )
