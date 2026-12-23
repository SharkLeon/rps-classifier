"""检查项 2：已知类别检查（known_label）。"""

from __future__ import annotations

from rps.data.checks.base import CHECK_REGISTRY, CheckContext, CheckFinding


@CHECK_REGISTRY.register("known_label")
def check_known_label(ctx: CheckContext) -> list[CheckFinding]:
    """检查是否存在未登记在 dataset.yaml class_names 中的未知类别（label=-1）。"""
    findings: list[CheckFinding] = []
    for sample in ctx.samples:
        if sample.label < 0:
            findings.append(
                CheckFinding(
                    check_name="known_label",
                    severity="error",
                    path=sample.path,
                    message=(
                        f"未知类别 '{sample.class_name}'，不在配置类别表 {list(ctx.class_names)} 中"
                    ),
                    suggestion="改配置或剔除",
                    allow_exclude_draft=True,
                )
            )
    return findings
