"""轻量级网络 MobileNetV2（迁移学习模型，适合对比精度与体积/速度权衡）。"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from rps.models.catalog import MODEL_REGISTRY


@MODEL_REGISTRY.register("MobileNetV2")
def build_mobilenet_v2(
    num_classes: int,
    in_channels: int = 3,
    pretrained: bool = True,
) -> nn.Module:
    """构建 MobileNetV2 分类模型。"""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if in_channels != 3:
        first_conv = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            in_channels,
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=False,
        )

    # 替换最终分类头线性层
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
