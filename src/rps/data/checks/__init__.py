"""rps.data.checks：数据检查项子包（自动发现并注册检查模块，X1 / X11）。"""

from __future__ import annotations

import importlib
import pkgutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rps.common import stage_timer
from rps.data.checks.base import (
    CHECK_REGISTRY,
    CheckContext,
    CheckFinding,
    ImageMeta,
    inspect_images,
)
from rps.data.config import DatasetConfig
from rps.data.layouts import SampleRecord


def _auto_discover_checks() -> None:
    """自动导入当前子包下的所有检查模块，触发 @CHECK_REGISTRY.register 注册。"""
    pkg_dir = Path(__file__).parent
    for mod_info in pkgutil.iter_modules([str(pkg_dir)]):
        if mod_info.name in ("base", "__init__") or mod_info.name.startswith("_"):
            continue
        importlib.import_module(f"{__name__}.{mod_info.name}")


_auto_discover_checks()


def run_checks(
    samples: list[SampleRecord],
    raw_dir: Path,
    config: DatasetConfig,
    timings: dict[str, float] | None = None,
) -> tuple[list[CheckFinding], dict[str, ImageMeta], dict[str, Any]]:
    """一次性扫描图像元信息，按配置顺序执行启用的检查项并汇总报告。"""
    timer_store = timings if timings is not None else {}

    with stage_timer(timer_store, "inspect_images"):
        image_meta = inspect_images(samples, raw_dir)

    ctx = CheckContext(
        samples=samples,
        raw_dir=raw_dir,
        class_names=config.class_names,
        params=config.checks.params,
        image_meta=image_meta,
    )

    all_findings: list[CheckFinding] = []
    file_label = f"configs/datasets/{config.dataset_name}/dataset.yaml"
    for check_name in config.checks.enabled:
        check_fn = CHECK_REGISTRY.get(
            check_name,
            file_label=file_label,
            field_path="checks.enabled",
        )
        with stage_timer(timer_store, f"check:{check_name}"):
            found = check_fn(ctx)
        all_findings.extend(found)

    severity_counts = Counter(f.severity for f in all_findings)
    check_counts = Counter(f.check_name for f in all_findings)
    report: dict[str, Any] = {
        "total_samples": len(samples),
        "enabled_checks": list(config.checks.enabled),
        "severity_counts": dict(sorted(severity_counts.items())),
        "check_counts": dict(sorted(check_counts.items())),
        "findings": [asdict(f) for f in all_findings],
    }
    return all_findings, image_meta, report


__all__ = [
    "CHECK_REGISTRY",
    "CheckContext",
    "CheckFinding",
    "ImageMeta",
    "inspect_images",
    "run_checks",
]
