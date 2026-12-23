"""检查项 5：类别数量与均衡性检查（class_balance）。"""

from __future__ import annotations

from collections import Counter

from rps.data.checks.base import CHECK_REGISTRY, CheckContext, CheckFinding


@CHECK_REGISTRY.register("class_balance")
def check_class_balance(ctx: CheckContext) -> list[CheckFinding]:
    """检查每个配置类别是否都有样本，以及最大/最小类别数比值是否超出阈值。"""
    max_ratio = float(ctx.params.get("max_imbalance_ratio", 2.0))
    counts: Counter[str] = Counter()
    for sample in ctx.samples:
        if sample.label >= 0:
            counts[sample.class_name] += 1

    findings: list[CheckFinding] = []
    missing_classes = [cls for cls in ctx.class_names if counts[cls] == 0]
    for cls in missing_classes:
        findings.append(
            CheckFinding(
                check_name="class_balance",
                severity="error",
                path="<dataset>",
                message=f"类别 '{cls}' 在当前数据集中样本数为 0",
                suggestion="改配置或补充样本",
                allow_exclude_draft=False,
            )
        )

    present_counts = [counts[cls] for cls in ctx.class_names if counts[cls] > 0]
    if len(present_counts) >= 2:
        ratio = max(present_counts) / min(present_counts)
        if ratio > max_ratio:
            findings.append(
                CheckFinding(
                    check_name="class_balance",
                    severity="warn",
                    path="<dataset>",
                    message=(
                        f"类别不均衡：最大/最小样本数比值为 {ratio:.2f}"
                        f"（阈值 {max_ratio:.2f}），分布 {dict(counts)}"
                    ),
                    suggestion="换划分策略或评估时关注 Macro-F1",
                    allow_exclude_draft=False,
                )
            )
    return findings
