"""检查项 1：图片可读性与完整性检查（readability）。"""

from __future__ import annotations

from rps.data.checks.base import CHECK_REGISTRY, CheckContext, CheckFinding


@CHECK_REGISTRY.register("readability")
def check_readability(ctx: CheckContext) -> list[CheckFinding]:
    """检查每张图片是否存在且能被 Pillow 完整解码。"""
    findings: list[CheckFinding] = []
    for sample in ctx.samples:
        meta = ctx.image_meta[sample.path]
        if not meta.exists:
            findings.append(
                CheckFinding(
                    check_name="readability",
                    severity="error",
                    path=sample.path,
                    message=meta.error or "样本文件缺失",
                    suggestion="剔除",
                    allow_exclude_draft=True,
                )
            )
        elif not meta.readable:
            findings.append(
                CheckFinding(
                    check_name="readability",
                    severity="error",
                    path=sample.path,
                    message=meta.error or "图片损坏无法解码",
                    suggestion="剔除",
                    allow_exclude_draft=True,
                )
            )
    return findings
