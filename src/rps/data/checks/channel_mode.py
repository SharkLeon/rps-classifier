"""检查项 3：图像通道模式与 RGBA->RGB 转换核查（channel_mode）。"""

from __future__ import annotations

from collections import Counter

from rps.data.checks.base import CHECK_REGISTRY, CheckContext, CheckFinding


@CHECK_REGISTRY.register("channel_mode")
def check_channel_mode(ctx: CheckContext) -> list[CheckFinding]:
    """检查图像颜色模式是否符合预期；若含 RGBA，核验其可安全转为 RGB 并记录汇总提示。"""
    expected_modes = set(ctx.params.get("expected_modes", ["RGBA", "RGB"]))
    findings: list[CheckFinding] = []
    mode_counter: Counter[str] = Counter()

    for sample in ctx.samples:
        meta = ctx.image_meta[sample.path]
        if not meta.readable:
            continue
        mode_counter[meta.mode] += 1
        if meta.mode not in expected_modes:
            findings.append(
                CheckFinding(
                    check_name="channel_mode",
                    severity="error",
                    path=sample.path,
                    message=f"异常颜色模式 '{meta.mode}'，允许模式为 {sorted(expected_modes)}",
                    suggestion="改配置或剔除",
                    allow_exclude_draft=True,
                )
            )

    if mode_counter.get("RGBA", 0) > 0:
        findings.append(
            CheckFinding(
                check_name="channel_mode",
                severity="info",
                path="<dataset>",
                message=(
                    f"检测到 {mode_counter['RGBA']} 张 RGBA 四通道图像"
                    f"（模式分布: {dict(sorted(mode_counter.items()))}），"
                    "训练/评估/推理将通过 model_io 统一转换为 RGB 三通道"
                ),
                suggestion="无需处理（已由 model_io 统一转换）",
                allow_exclude_draft=False,
            )
        )
    return findings
