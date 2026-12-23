"""统一读图与预处理方案模块（能力层 model_io，对应 M5 / X2）。

关键约束：
1. 训练、评估、推理全部共用 load_image_pil() 这同一条读图路径。
2. 原始 RGBA 四通道图像统一在白底上合成或直接转换为 RGB 三通道（对于全不透明图两者像素完全一致；
   对带真实透明通道的实拍/贴图素材，白底合成比直接丢弃 alpha 更符合浅色背景业务场景）。
3. 预处理方案 = 模型声明（通道、是否用 ImageNet 归一化） × 数据统计（训练集 mean/std）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from rps.common import InputValidationError

# 标准 ImageNet 归一化统计量（仅在迁移模型声明 use_imagenet_norm=true 时使用）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class PreprocessSpec:
    """可序列化写入模型包的预处理方案契约。"""

    image_size: int
    in_channels: int
    mean: list[float]
    std: list[float]
    alpha_background: str = "white"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessSpec:
        return cls(
            image_size=int(data["image_size"]),
            in_channels=int(data["in_channels"]),
            mean=[float(x) for x in data["mean"]],
            std=[float(x) for x in data["std"]],
            alpha_background=str(data.get("alpha_background", "white")),
        )


def build_preprocess_spec(
    *,
    image_size: int,
    in_channels: int,
    use_imagenet_norm: bool,
    train_mean: list[float],
    train_std: list[float],
) -> PreprocessSpec:
    """根据“模型声明 × 数据集训练集统计”生成唯一确定的预处理方案。"""
    if use_imagenet_norm and in_channels == 3:
        mean = list(IMAGENET_MEAN)
        std = list(IMAGENET_STD)
    else:
        if len(train_mean) != in_channels or len(train_std) != in_channels:
            raise InputValidationError(
                "训练集统计通道数与模型输入通道不符："
                f"mean={len(train_mean)}, in_channels={in_channels}"
            )
        mean = [float(x) for x in train_mean]
        std = [float(x) for x in train_std]

    return PreprocessSpec(
        image_size=image_size,
        in_channels=in_channels,
        mean=mean,
        std=std,
    )


def convert_pil_mode(
    img: Image.Image, in_channels: int = 3, alpha_background: str = "white"
) -> Image.Image:
    """显式处理 RGBA / LA / P / 16位灰度等多通道或特殊模式，统一转换为 RGB 或 L。"""
    if in_channels == 1:
        if img.mode == "I;16":
            # 16 位灰度线性缩放到 8 位
            return img.point(lambda v: v // 256).convert("L")
        if img.mode in ("RGBA", "LA"):
            bg_val = 255 if alpha_background == "white" else 0
            bg = Image.new("RGBA", img.size, (bg_val, bg_val, bg_val, 255))
            return Image.alpha_composite(bg, img.convert("RGBA")).convert("L")
        return img.convert("L")

    # 目标 3 通道 RGB
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg_val = (255, 255, 255, 255) if alpha_background == "white" else (0, 0, 0, 255)
        background = Image.new("RGBA", rgba.size, bg_val)
        return Image.alpha_composite(background, rgba).convert("RGB")
    if img.mode == "I;16":
        gray8 = img.point(lambda v: v // 256).convert("L")
        return gray8.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def load_image_pil(
    image_path: str | Path,
    *,
    in_channels: int = 3,
    alpha_background: str = "white",
) -> tuple[Image.Image, str, tuple[int, int]]:
    """全项目统一读图函数。

    返回: (已转换的 PIL.Image, 原始颜色模式, 原始尺寸(width, height))
    """
    p = Path(image_path)
    if not p.is_file():
        raise InputValidationError(f"图片文件不存在: {p}")
    try:
        with Image.open(p) as img:
            img.load()
            raw_mode = img.mode
            raw_size = img.size
            converted = convert_pil_mode(
                img, in_channels=in_channels, alpha_background=alpha_background
            )
            return converted.copy(), raw_mode, raw_size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputValidationError(f"图片损坏或无法解码 ({p}): {exc}") from exc


def build_eval_transform(spec: PreprocessSpec) -> transforms.Compose:
    """构建评估/推理阶段确定的预处理变换链（不含任何数据增强）。"""
    return transforms.Compose(
        [
            transforms.Resize((spec.image_size, spec.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )
