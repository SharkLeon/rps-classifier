"""模型包保存与加载模块（能力层 model_io，对应 M6 / X2）。

model_io 是训练（写）与评估/推理/网页（读）之间的唯一共享契约，
从而彻底断开 evaluate / infer 对 train 的依赖。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from rps.common import BundleError, ProjectPaths
from rps.model_io.preprocess import PreprocessSpec
from rps.models import build_model

BUNDLE_FORMAT_VERSION = 1

REQUIRED_BUNDLE_KEYS = {
    "format_version",
    "model_name",
    "model_kwargs",
    "state_dict",
    "class_names",
    "preprocess",
    "dataset_name",
    "data_snapshot_fingerprint",
    "train_config_fingerprint",
    "git_commit",
    "best_val_metric",
}


@dataclass(frozen=True)
class LoadedBundle:
    """加载完成并经过格式校验的模型包对象。"""

    bundle_path: Path
    format_version: int
    model_name: str
    model_kwargs: dict[str, Any]
    class_names: tuple[str, ...]
    preprocess: PreprocessSpec
    dataset_name: str
    data_snapshot_fingerprint: str
    train_config_fingerprint: str
    git_commit: str
    best_val_metric: float
    model: nn.Module
    meta: dict[str, Any]


def save_bundle(
    output_path: str | Path,
    *,
    model: nn.Module,
    model_name: str,
    model_kwargs: dict[str, Any],
    class_names: tuple[str, ...] | list[str],
    preprocess: PreprocessSpec,
    dataset_name: str,
    data_snapshot_fingerprint: str,
    train_config_fingerprint: str,
    git_commit: str,
    best_val_metric: float,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """将权重、模型定义参数、预处理方案、类别表与数据快照指纹打包保存为 bundle.pt。"""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # 保存时始终剥离设备信息并把 pretrained 置为 False（加载端靠 state_dict 恢复权重，无需再联网）
    save_kwargs = dict(model_kwargs)
    save_kwargs["pretrained"] = False

    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: dict[str, Any] = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_name": model_name,
        "model_kwargs": save_kwargs,
        "state_dict": cpu_state_dict,
        "class_names": list(class_names),
        "preprocess": preprocess.to_dict(),
        "dataset_name": dataset_name,
        "data_snapshot_fingerprint": data_snapshot_fingerprint,
        "train_config_fingerprint": train_config_fingerprint,
        "git_commit": git_commit,
        "best_val_metric": float(best_val_metric),
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, p)
    return p


def load_bundle_metadata(bundle_path: str | Path) -> dict[str, Any]:
    """仅读取并校验模型包元数据（不实例化网络，便于快速校验）。"""
    p = Path(bundle_path)
    if not p.is_file():
        raise BundleError(f"模型包文件不存在: {p}")
    try:
        payload = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise BundleError(f"读取模型包失败 ({p}): {exc}") from exc

    if not isinstance(payload, dict):
        raise BundleError(f"模型包格式无效（期望 dict）: {p}")

    missing = REQUIRED_BUNDLE_KEYS - set(payload.keys())
    if missing:
        raise BundleError(f"模型包缺少必填字段 {sorted(missing)}: {p}")

    version = payload["format_version"]
    if version != BUNDLE_FORMAT_VERSION:
        raise BundleError(
            f"模型包格式版本不兼容：期望 {BUNDLE_FORMAT_VERSION}，实际为 {version} ({p})"
        )
    return payload


def load_bundle(
    bundle_path: str | Path,
    *,
    paths: ProjectPaths,
    device: str | torch.device = "cpu",
) -> LoadedBundle:
    """加载模型包、强校验格式版本，并重建模型加载权重。"""
    payload = load_bundle_metadata(bundle_path)
    model_name = str(payload["model_name"])
    model_kwargs = dict(payload["model_kwargs"])
    class_names = tuple(str(c) for c in payload["class_names"])
    preprocess = PreprocessSpec.from_dict(payload["preprocess"])

    # 构建网络时强制 pretrained=False，权重完全来自模型包自身 state_dict
    num_classes = int(model_kwargs.get("num_classes", len(class_names)))
    in_channels = int(model_kwargs.get("in_channels", preprocess.in_channels))
    extra_kwargs = {
        k: v
        for k, v in model_kwargs.items()
        if k not in ("num_classes", "in_channels", "pretrained")
    }
    model, _spec, _used_kwargs = build_model(
        model_name,
        num_classes=num_classes,
        paths=paths,
        pretrained=False,
        in_channels=in_channels,
        extra_kwargs=extra_kwargs,
        require_enabled=False,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()

    return LoadedBundle(
        bundle_path=Path(bundle_path).resolve(),
        format_version=int(payload["format_version"]),
        model_name=model_name,
        model_kwargs=model_kwargs,
        class_names=class_names,
        preprocess=preprocess,
        dataset_name=str(payload["dataset_name"]),
        data_snapshot_fingerprint=str(payload["data_snapshot_fingerprint"]),
        train_config_fingerprint=str(payload["train_config_fingerprint"]),
        git_commit=str(payload["git_commit"]),
        best_val_metric=float(payload["best_val_metric"]),
        model=model,
        meta=dict(payload.get("extra_meta") or {}),
    )


def find_latest_bundle(
    dataset_name: str, paths: ProjectPaths, model_name: str | None = None
) -> Path:
    """仅在指定数据集的 runs/train/<dataset_name>/ 下查找最新模型包（X5：杜绝跨数据集拿错模型）。"""
    dataset_runs = paths.runs_dir / "train" / dataset_name
    if not dataset_runs.is_dir():
        raise BundleError(f"未找到数据集 '{dataset_name}' 的训练目录: {dataset_runs}")

    candidates = sorted(
        (p for p in dataset_runs.glob("*/bundle.pt") if p.is_file()),
        key=lambda p: p.parent.name,
        reverse=True,
    )
    if model_name:
        candidates = [p for p in candidates if p.parent.name.endswith(f"-{model_name}")]
    if not candidates:
        raise BundleError(
            f"在 {dataset_runs} 下未找到匹配的 bundle.pt"
            + (f"（模型={model_name}）" if model_name else "")
        )
    return candidates[0]
