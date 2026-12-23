"""检查项 4：文件内容 MD5 重复与标签矛盾检查（duplicates）。"""

from __future__ import annotations

from collections import defaultdict

from rps.data.checks.base import CHECK_REGISTRY, CheckContext, CheckFinding
from rps.data.layouts import SampleRecord


@CHECK_REGISTRY.register("duplicates")
def check_duplicates(ctx: CheckContext) -> list[CheckFinding]:
    """按文件 MD5 查重；若相同内容被标成不同类别则报 error（标签矛盾）。"""
    by_md5: dict[str, list[SampleRecord]] = defaultdict(list)
    for sample in ctx.samples:
        meta = ctx.image_meta[sample.path]
        if meta.readable and meta.md5:
            by_md5[meta.md5].append(sample)

    findings: list[CheckFinding] = []
    for md5_hex, group in sorted(by_md5.items()):
        if len(group) <= 1:
            continue
        distinct_classes = sorted({item.class_name for item in group})
        if len(distinct_classes) > 1:
            for item in group:
                findings.append(
                    CheckFinding(
                        check_name="duplicates",
                        severity="error",
                        path=item.path,
                        message=(
                            f"重复图片存在标签矛盾（MD5={md5_hex[:8]}...，"
                            f"涉及类别 {distinct_classes}，共 {len(group)} 张）"
                        ),
                        suggestion="剔除",
                        allow_exclude_draft=True,
                    )
                )
        else:
            # 保留首张，对其余完全重复样本发出 warn
            first_path = group[0].path
            for item in group[1:]:
                findings.append(
                    CheckFinding(
                        check_name="duplicates",
                        severity="warn",
                        path=item.path,
                        message=f"与 '{first_path}' 内容完全重复（MD5={md5_hex[:8]}...）",
                        suggestion="剔除",
                        allow_exclude_draft=True,
                    )
                )
    return findings
