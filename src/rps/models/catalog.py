"""模型配置清单加载与按名懒加载构建器（能力层 models，对应 M5）。

新增模型步骤：
1. 在 src/rps/models/zoo/ 下新增一个模型文件并编写 build_xxx 函数。
2. 在 configs/models.yaml 中新增对应配置项。
调用方（train / evaluate / infer）一行代码都不用改。
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from rps.common import (
    ConfigError,
    FieldRule,
    ProjectPaths,
    Registry,
    load_strict_yaml,
    validate_mapping,
)

ModelBuilder = Callable[..., nn.Module]
MODEL_REGISTRY: Registry[ModelBuilder] = Registry("模型构建器")


@dataclass(frozen=True)
class ModelSpec:
    """单个模型的清单配置信息（来自 configs/models.yaml）。"""

    name: str
    enabled: bool
    module: str
    builder: str
    in_channels: int
    default_image_size: int
    pretrained: bool
    use_imagenet_norm: bool
    recommended_lr: float
    description: str


def load_models_config(paths: ProjectPaths) -> dict[str, ModelSpec]:
    """读取并严格校验 configs/models.yaml。"""
    yaml_path = paths.models_config_path
    file_label = "configs/models.yaml"
    raw = load_strict_yaml(yaml_path, file_label=file_label)

    validate_mapping(
        raw,
        {
            "schema_version": FieldRule(int),
            "models": FieldRule(dict),
        },
        file_label,
    )
    if raw["schema_version"] != 1:
        raise ConfigError(
            file_label, "schema_version", f"仅支持 schema_version=1，实际为 {raw['schema_version']}"
        )

    specs: dict[str, ModelSpec] = {}
    for model_name, entry in raw["models"].items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ConfigError(
                file_label, "models", f"模型名必须是非空字符串，实际为 {model_name!r}"
            )
        entry_dict = validate_mapping(
            entry,
            {
                "enabled": FieldRule(bool),
                "module": FieldRule(str),
                "builder": FieldRule(str),
                "in_channels": FieldRule(int),
                "default_image_size": FieldRule(int),
                "pretrained": FieldRule(bool),
                "use_imagenet_norm": FieldRule(bool),
                "recommended_lr": FieldRule(float),
                "description": FieldRule(str),
            },
            file_label,
            section=f"models.{model_name}",
        )
        if entry_dict["in_channels"] not in (1, 3):
            raise ConfigError(file_label, f"models.{model_name}.in_channels", "仅支持 1 或 3 通道")
        if entry_dict["default_image_size"] < 16:
            raise ConfigError(
                file_label, f"models.{model_name}.default_image_size", "输入尺寸不能小于 16"
            )
        if entry_dict["recommended_lr"] <= 0:
            raise ConfigError(
                file_label, f"models.{model_name}.recommended_lr", "推荐学习率必须 > 0"
            )

        specs[model_name] = ModelSpec(
            name=model_name,
            enabled=entry_dict["enabled"],
            module=entry_dict["module"],
            builder=entry_dict["builder"],
            in_channels=entry_dict["in_channels"],
            default_image_size=entry_dict["default_image_size"],
            pretrained=entry_dict["pretrained"],
            use_imagenet_norm=entry_dict["use_imagenet_norm"],
            recommended_lr=float(entry_dict["recommended_lr"]),
            description=entry_dict["description"],
        )
    return specs


def get_model_spec(
    model_name: str, paths: ProjectPaths, *, require_enabled: bool = True
) -> ModelSpec:
    """获取指定模型的清单条目，不存在或被停用时立即报错。"""
    specs = load_models_config(paths)
    if model_name not in specs:
        raise ConfigError(
            "configs/models.yaml",
            "models",
            f"未找到模型 '{model_name}'；当前清单包含: {sorted(specs.keys())}",
        )
    spec = specs[model_name]
    if require_enabled and not spec.enabled:
        raise ConfigError(
            "configs/models.yaml",
            f"models.{model_name}.enabled",
            f"模型 '{model_name}' 当前处于停用状态（enabled=false）",
        )
    return spec


def build_model(
    model_name: str,
    num_classes: int,
    *,
    paths: ProjectPaths,
    pretrained: bool | None = None,
    in_channels: int | None = None,
    extra_kwargs: dict[str, Any] | None = None,
    require_enabled: bool = True,
) -> tuple[nn.Module, ModelSpec, dict[str, Any]]:
    """按模型清单懒加载并构建 PyTorch 模型实例。

    返回: (model, spec, model_kwargs) —— model_kwargs 会被保存进模型包供推理端重建网络。
    """
    spec = get_model_spec(model_name, paths, require_enabled=require_enabled)
    # 懒加载：只有真正被选中的模型模块才会被 import
    module = importlib.import_module(spec.module)
    builder_fn = getattr(module, spec.builder, None)
    if builder_fn is None or not callable(builder_fn):
        raise ConfigError(
            "configs/models.yaml",
            f"models.{model_name}.builder",
            f"模块 '{spec.module}' 中未找到可调用的构建函数 '{spec.builder}'",
        )

    use_channels = spec.in_channels if in_channels is None else in_channels
    use_pretrained = spec.pretrained if pretrained is None else pretrained
    model_kwargs: dict[str, Any] = {
        "num_classes": num_classes,
        "in_channels": use_channels,
        "pretrained": use_pretrained,
    }
    if extra_kwargs:
        model_kwargs.update(extra_kwargs)

    model = builder_fn(**model_kwargs)
    return model, spec, model_kwargs


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """返回模型的 (总参数量, 可训练参数量)。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
