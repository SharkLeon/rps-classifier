"""配置化数据增强注册表与组装器（流程层 train，对应 X6 第二档）。

设计要点：
- 每种数据增强登记一次；
- enabled: false 时，该增强对象根本不会被加入 torchvision.transforms.Compose 变换链；
- 拼错增强名或增强参数名会立即报错。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torchvision import transforms

from rps.common import FieldRule, Registry, validate_mapping
from rps.model_io import PreprocessSpec

AugmentFactory = Callable[[dict[str, Any], str, str], Any]
AUGMENT_REGISTRY: Registry[AugmentFactory] = Registry("数据增强算子")


@AUGMENT_REGISTRY.register("random_horizontal_flip")
def _build_hflip(
    params: dict[str, Any], file_label: str, section: str
) -> transforms.RandomHorizontalFlip:
    cfg = validate_mapping(
        params,
        {
            "enabled": FieldRule(bool),
            "p": FieldRule(float, required=False),
        },
        file_label,
        section=section,
    )
    return transforms.RandomHorizontalFlip(p=float(cfg.get("p", 0.5)))


@AUGMENT_REGISTRY.register("random_rotation")
def _build_rotation(
    params: dict[str, Any], file_label: str, section: str
) -> transforms.RandomRotation:
    cfg = validate_mapping(
        params,
        {
            "enabled": FieldRule(bool),
            "degrees": FieldRule(float, required=False),
        },
        file_label,
        section=section,
    )
    return transforms.RandomRotation(degrees=float(cfg.get("degrees", 15.0)), fill=255)


@AUGMENT_REGISTRY.register("color_jitter")
def _build_color_jitter(
    params: dict[str, Any], file_label: str, section: str
) -> transforms.ColorJitter:
    cfg = validate_mapping(
        params,
        {
            "enabled": FieldRule(bool),
            "brightness": FieldRule(float, required=False),
            "contrast": FieldRule(float, required=False),
            "saturation": FieldRule(float, required=False),
            "hue": FieldRule(float, required=False),
        },
        file_label,
        section=section,
    )
    return transforms.ColorJitter(
        brightness=float(cfg.get("brightness", 0.1)),
        contrast=float(cfg.get("contrast", 0.1)),
        saturation=float(cfg.get("saturation", 0.1)),
        hue=float(cfg.get("hue", 0.0)),
    )


def build_train_transform(
    spec: PreprocessSpec,
    aug_config: dict[str, dict[str, Any]],
    *,
    file_label: str = "train.yaml",
) -> transforms.Compose:
    """组装训练阶段变换链：Resize -> 启用的数据增强 -> ToTensor -> Normalize。"""
    ops: list[Any] = [transforms.Resize((spec.image_size, spec.image_size))]

    for aug_name, params in aug_config.items():
        factory = AUGMENT_REGISTRY.get(
            aug_name,
            file_label=file_label,
            field_path=f"augmentations.{aug_name}",
        )
        # 即使停用也先校验参数是否合法，但停用时绝不加入变换链
        aug_op = factory(params, file_label, f"augmentations.{aug_name}")
        if params["enabled"]:
            ops.append(aug_op)

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )
    return transforms.Compose(ops)
