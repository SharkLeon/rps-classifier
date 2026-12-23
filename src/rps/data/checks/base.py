"""数据检查基础契约、图像元信息一次性扫描与注册表（能力层 data.checks）。

约定：
1. 检查项只报告问题，严禁删除或修改原始图片文件。
2. 所有图像元信息由 inspect_images 统一扫描一次并缓存，各检查项直接读取元信息。
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from rps.common import Registry
from rps.data.layouts import SampleRecord


@dataclass(frozen=True)
class CheckFinding:
    """单条检查发现记录（汇总到 checks_report.json 与 issues.csv）。"""

    check_name: str
    severity: str  # "error" | "warn" | "info"
    path: str
    message: str
    suggestion: str
    allow_exclude_draft: bool = True


@dataclass(frozen=True)
class ImageMeta:
    """单张图片的基础体检缓存（避免多个检查项重复读图）。"""

    path: str
    exists: bool
    readable: bool
    width: int = 0
    height: int = 0
    mode: str = ""
    md5: str = ""
    error: str = ""


@dataclass
class CheckContext:
    """传入每个检查函数的上下文。"""

    samples: list[SampleRecord]
    raw_dir: Path
    class_names: tuple[str, ...]
    params: dict[str, Any]
    image_meta: dict[str, ImageMeta] = field(default_factory=dict)


CheckFunc = Callable[[CheckContext], list[CheckFinding]]
CHECK_REGISTRY: Registry[CheckFunc] = Registry("数据检查项")


def inspect_images(samples: list[SampleRecord], raw_dir: Path) -> dict[str, ImageMeta]:
    """一次扫描所有样本文件，收集存在性、可读性、尺寸、通道模式与 MD5。"""
    meta_map: dict[str, ImageMeta] = {}
    for sample in samples:
        full_path = raw_dir / sample.path
        if not full_path.is_file():
            meta_map[sample.path] = ImageMeta(
                path=sample.path,
                exists=False,
                readable=False,
                error=f"文件不存在: {full_path}",
            )
            continue

        try:
            raw_bytes = full_path.read_bytes()
            md5_hex = hashlib.md5(raw_bytes).hexdigest()
            with Image.open(full_path) as img:
                img.load()
                width, height = img.size
                mode = img.mode
            meta_map[sample.path] = ImageMeta(
                path=sample.path,
                exists=True,
                readable=True,
                width=width,
                height=height,
                mode=mode,
                md5=md5_hex,
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            meta_map[sample.path] = ImageMeta(
                path=sample.path,
                exists=True,
                readable=False,
                error=f"图像解码失败: {exc}",
            )
    return meta_map
