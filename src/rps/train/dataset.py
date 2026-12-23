"""训练/验证 PyTorch Dataset（复用 model_io.load_image_pil 统一读图）。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from rps.data import SplitRecord
from rps.model_io import load_image_pil


class RpsSplitDataset(Dataset[tuple[torch.Tensor, int]]):
    """基于 split.csv 的简单图像分类数据集。"""

    def __init__(
        self,
        records: list[SplitRecord],
        raw_dir: Path,
        *,
        in_channels: int = 3,
        transform: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        self.records = records
        self.raw_dir = raw_dir
        self.in_channels = in_channels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img, _mode, _size = load_image_pil(self.raw_dir / rec.path, in_channels=self.in_channels)
        if self.transform is None:
            raise ValueError("RpsSplitDataset 需要传入 transform")
        tensor = self.transform(img)
        return tensor, rec.label
