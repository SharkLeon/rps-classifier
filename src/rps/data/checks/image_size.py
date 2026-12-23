"""检查项 6：图像最小分辨率检查（image_size）。"""

from __future__ import annotations

from rps.data.checks.base import CHECK_REGISTRY, CheckContext, CheckFinding


@CHECK_REGISTRY.register("image_size")
def check_image_size(ctx: CheckContext) -> list[CheckFinding]:
    """检查每张可读图像的宽高是否不低于配置要求的最小尺寸。"""
    min_w = int(ctx.params.get("min_width", 16))
    min_h = int(ctx.params.get("min_height", 16))
    findings: list[CheckFinding] = []

    for sample in ctx.samples:
        meta = ctx.image_meta[sample.path]
        if not meta.readable:
            continue
        if meta.width < min_w or meta.height < min_h:
            findings.append(
                CheckFinding(
                    check_name="image_size",
                    severity="error",
                    path=sample.path,
                    message=f"图像尺寸 {meta.width}x{meta.height} 小于最小要求 {min_w}x{min_h}",
                    suggestion="剔除",
                    allow_exclude_draft=True,
                )
            )
    return findings
