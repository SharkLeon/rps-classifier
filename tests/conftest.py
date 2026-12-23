"""pytest 公共夹具：在临时目录现造 16x16 合成小图数据集，完全不依赖真实 data/ 或 GPU。"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest
from PIL import Image

from rps.common import ProjectPaths, dump_yaml


def _make_png(
    path: Path,
    color: tuple[int, int, int, int],
    size: tuple[int, int] = (16, 16),
    mode: str = "RGBA",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "RGBA":
        img = Image.new("RGBA", size, color)
    else:
        img = Image.new("RGB", size, color[:3])
    img.save(path, format="PNG")


@pytest.fixture()
def synthetic_project(tmp_path: Path) -> ProjectPaths:
    """创建一个包含 configs/ 与 16x16 合成 RGBA 小图的临时项目根目录。"""
    # 复制真实项目的 models.yaml（保持测试与真实清单一致）
    real_root = Path(__file__).resolve().parents[1]
    (tmp_path / "configs" / "datasets" / "toy").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs" / "train").mkdir(parents=True, exist_ok=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "toy"\n', encoding="utf-8")
    shutil.copy2(real_root / "configs" / "models.yaml", tmp_path / "configs" / "models.yaml")

    # 3 个类别 × 3 个手模组 × 2 张 = 18 张 16x16 RGBA 合成图
    # 故意包含含内部连字符的组名 rock07-k03，锁死 rsplit('-', 1)[0] 边界情况
    palette = {
        "paper": [
            ("paper01", (240, 40, 40, 255)),
            ("paper02", (220, 60, 40, 255)),
            ("paper03", (200, 30, 50, 255)),
        ],
        "rock": [
            ("rock01", (40, 220, 40, 255)),
            ("rock02", (60, 200, 50, 255)),
            ("rock07-k03", (30, 240, 60, 255)),
        ],
        "scissors": [
            ("scissors01", (40, 60, 240, 255)),
            ("scissors02", (50, 40, 210, 255)),
            ("testscissors01", (30, 80, 220, 255)),
        ],
    }

    raw_dir = tmp_path / "data" / "raw" / "toy"
    manifest_rows: list[dict[str, str]] = []
    for cls_name, groups in palette.items():
        for gid, base_rgba in groups:
            for frame_idx in range(2):
                # 稍微改动 RGB 避免不同图片触发 MD5 重复
                r = min(255, base_rgba[0] + frame_idx * 5)
                g = min(255, base_rgba[1] + frame_idx * 3)
                b = min(255, base_rgba[2] + frame_idx * 2)
                fname = f"{gid}-{frame_idx:03d}.png"
                rel = f"{cls_name}/{fname}"
                _make_png(raw_dir / rel, (r, g, b, 255), size=(16, 16), mode="RGBA")
                manifest_rows.append({"path": rel, "class_name": cls_name, "group_id": gid})

    # 额外写一份 manifest.csv 供测试 manifest_csv 组织形式时切换使用
    manifest_path = raw_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "class_name", "group_id"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    dump_yaml(
        {
            "schema_version": 1,
            "dataset_name": "toy",
            "raw_dir": "data/raw/toy",
            "processed_dir": "data/processed/toy",
            "class_names": ["paper", "rock", "scissors"],
            "expected_channels": 3,
            "allowed_raw_modes": ["RGBA", "RGB"],
            "layout": {
                "type": "class_dir",
                "manifest_file": "manifest.csv",
                "extensions": [".png"],
                "group_delimiter": "-",
                "group_rsplit_count": 1,
            },
            "checks": {
                "enabled": [
                    "readability",
                    "known_label",
                    "channel_mode",
                    "duplicates",
                    "class_balance",
                    "image_size",
                ],
                "params": {
                    "min_width": 16,
                    "min_height": 16,
                    "max_imbalance_ratio": 2.0,
                    "expected_modes": ["RGBA", "RGB"],
                },
            },
            "split": {
                "strategy": "group_prefix",
                "seed": 42,
                "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
            },
        },
        tmp_path / "configs" / "datasets" / "toy" / "dataset.yaml",
    )
    dump_yaml(
        {"schema_version": 1, "items": []},
        tmp_path / "configs" / "datasets" / "toy" / "exclude.yaml",
    )
    dump_yaml(
        {
            "schema_version": 1,
            "dataset_name": "toy",
            "model_name": "SimpleCNN",
            "image_size": 16,
            "batch_size": 4,
            "epochs": 1,
            "lr": 0.001,
            "weight_decay": 0.0,
            "patience": 2,
            "seed": 42,
            "num_workers": 0,
            "device": "cpu",
            "augmentations": {
                "random_horizontal_flip": {"enabled": True, "p": 0.5},
                "random_rotation": {"enabled": False, "degrees": 15.0},
                "color_jitter": {"enabled": False, "brightness": 0.1},
            },
        },
        tmp_path / "configs" / "train" / "toy.yaml",
    )
    return ProjectPaths.from_root(tmp_path)
