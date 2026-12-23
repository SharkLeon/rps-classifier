"""模型构建、model_io 共享包与增强配置化测试（M5 / M6 / X2 / X6）。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import transforms

from rps.common import BundleError, ProjectPaths
from rps.model_io import (
    PreprocessSpec,
    load_bundle,
    load_image_pil,
    save_bundle,
)
from rps.models import build_model
from rps.train import build_train_transform


@pytest.mark.parametrize("model_name", ["SimpleCNN", "ResNet18", "MobileNetV2"])
def test_all_three_models_forward_on_16x16(
    synthetic_project: ProjectPaths, model_name: str
) -> None:
    model, _spec, _kwargs = build_model(
        model_name,
        num_classes=3,
        paths=synthetic_project,
        pretrained=False,
        in_channels=3,
    )
    model.eval()
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 3)


def test_load_image_pil_converts_rgba_to_rgb_with_white_bg(tmp_path: Path) -> None:
    p = tmp_path / "alpha.png"
    # 完全透明的红色像素，白底合成后应变为纯白 (255, 255, 255)
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(p, format="PNG")
    img, raw_mode, raw_size = load_image_pil(p, in_channels=3, alpha_background="white")
    assert raw_mode == "RGBA"
    assert raw_size == (8, 8)
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (255, 255, 255)


def test_bundle_roundtrip_and_version_check(
    synthetic_project: ProjectPaths, tmp_path: Path
) -> None:
    model, _spec, kwargs = build_model(
        "SimpleCNN", num_classes=3, paths=synthetic_project, pretrained=False
    )
    preprocess = PreprocessSpec(
        image_size=16, in_channels=3, mean=[0.5, 0.5, 0.5], std=[0.2, 0.2, 0.2]
    )
    bundle_path = tmp_path / "bundle.pt"
    save_bundle(
        bundle_path,
        model=model,
        model_name="SimpleCNN",
        model_kwargs=kwargs,
        class_names=["paper", "rock", "scissors"],
        preprocess=preprocess,
        dataset_name="toy",
        data_snapshot_fingerprint="abc123",
        train_config_fingerprint="cfg456",
        git_commit="deadbeef",
        best_val_metric=0.88,
    )

    loaded = load_bundle(bundle_path, paths=synthetic_project, device="cpu")
    assert loaded.model_name == "SimpleCNN"
    assert loaded.class_names == ("paper", "rock", "scissors")
    assert loaded.data_snapshot_fingerprint == "abc123"

    # 改坏格式版本号，加载必须报错
    raw = torch.load(bundle_path, map_location="cpu", weights_only=False)
    raw["format_version"] = 999
    bad_path = tmp_path / "bad_bundle.pt"
    torch.save(raw, bad_path)
    with pytest.raises(BundleError) as exc_info:
        load_bundle(bad_path, paths=synthetic_project, device="cpu")
    assert "版本不兼容" in str(exc_info.value)


def test_disabled_augmentation_is_not_in_transform_chain() -> None:
    spec = PreprocessSpec(image_size=16, in_channels=3, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    chain = build_train_transform(
        spec,
        {
            "random_horizontal_flip": {"enabled": True, "p": 0.5},
            "random_rotation": {"enabled": False, "degrees": 20.0},
            "color_jitter": {"enabled": False, "brightness": 0.2},
        },
    )
    types = [type(op) for op in chain.transforms]
    assert transforms.RandomHorizontalFlip in types
    assert transforms.RandomRotation not in types
    assert transforms.ColorJitter not in types
