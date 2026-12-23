"""经典残差网络 ResNet18（迁移学习模型）。

做法：调用 torchvision 提供的标准 ResNet18，
如果 in_channels != 3 则替换首层卷积，最后将 fc 分类头替换为 num_classes 输出。
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from rps.models.catalog import MODEL_REGISTRY


@MODEL_REGISTRY.register("ResNet18")
def build_resnet18(
    num_classes: int,
    in_channels: int = 3,
    pretrained: bool = True,
) -> nn.Module:
    """构建 ResNet18 分类模型。"""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # 若配置要求灰度单通道输入，替换首层卷积
    if in_channels != 3:
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )

    # 替换最终全连接分类头，输出本项目的类别数
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
