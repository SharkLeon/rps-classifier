"""基础 3 层卷积网络 SimpleCNN（本科教材经典结构，从零训练）。

网络结构非常直观：
  卷积块1: Conv2d(in->32, 3x3) -> ReLU -> MaxPool2d(2)
  卷积块2: Conv2d(32->64, 3x3) -> ReLU -> MaxPool2d(2)
  卷积块3: Conv2d(64->128, 3x3) -> ReLU -> MaxPool2d(2)
  自适应池化: AdaptiveAvgPool2d(4x4)  -> 兼容 16x16 小图与 128x128/224x224 真实图片
  分类头: Flatten -> Linear(128*4*4 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rps.models.catalog import MODEL_REGISTRY


class SimpleCNN(nn.Module):
    """3 层卷积 + 2 层全连接的简易图像分类网络。"""

    def __init__(self, num_classes: int = 3, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # 第 1 层卷积：提取边缘、颜色等底层特征
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 第 2 层卷积：组合局部纹理与指缝轮廓特征
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 第 3 层卷积：提取更高层的手势形状特征
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 自适应平均池化固定输出 4x4 特征图，不把输入分辨率写死在全连接层里
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.classifier(feat)


@MODEL_REGISTRY.register("SimpleCNN")
def build_simple_cnn(
    num_classes: int,
    in_channels: int = 3,
    pretrained: bool = False,
) -> nn.Module:
    """构建 SimpleCNN 模型（pretrained 参数仅为统一接口签名，SimpleCNN 始终从零训练）。"""
    _ = pretrained
    return SimpleCNN(num_classes=num_classes, in_channels=in_channels)
