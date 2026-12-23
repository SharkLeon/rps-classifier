"""配置字典严格校验工具（基础层）。

检查未知键（带相似拼写提示“是不是想写 ...”）、缺失必填键、以及类型错误。
特别拦截 Python 中 bool 是 int 子类的经典陷阱（例如把 true 传给 int 字段）。
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any

from rps.common.errors import ConfigError


@dataclass(frozen=True)
class FieldRule:
    """单个配置字段的校验规则。"""

    expected_type: type | tuple[type, ...]
    required: bool = True
    allow_none: bool = False
    choices: tuple[Any, ...] | None = None


def _is_exact_type(value: Any, expected_type: type | tuple[type, ...]) -> bool:
    """严格判断类型；拒绝将 bool 当成 int 或 float。"""
    types = expected_type if isinstance(expected_type, tuple) else (expected_type,)
    for t in types:
        if t in (int, float) and isinstance(value, bool):
            continue
        if t is float and isinstance(value, int):
            # 允许在 YAML 里把 0.0 写成整数形式，例如 15 传给 float
            return True
        if isinstance(value, t):
            return True
    return False


def _format_type_names(expected_type: type | tuple[type, ...]) -> str:
    types = expected_type if isinstance(expected_type, tuple) else (expected_type,)
    return "/".join(t.__name__ for t in types)


def validate_mapping(
    data: Any,
    rules: dict[str, FieldRule],
    file_label: str,
    section: str = "",
) -> dict[str, Any]:
    """按规则校验映射字典，发现问题立即抛出 ConfigError。"""
    prefix = f"{section}." if section else ""
    if not isinstance(data, dict):
        raise ConfigError(
            file_label,
            section or "<root>",
            f"期望字典类型，实际为 {type(data).__name__}",
        )

    # 1. 检查未知键（拼错键时给出相似词建议）
    valid_keys = list(rules.keys())
    for key in data:
        if not isinstance(key, str):
            raise ConfigError(file_label, f"{prefix}{key!r}", "字段名必须是字符串")
        if key not in rules:
            matches = difflib.get_close_matches(key, valid_keys, n=1, cutoff=0.5)
            hint = f"；是不是想写 '{matches[0]}'？" if matches else f"；允许的字段: {valid_keys}"
            raise ConfigError(file_label, f"{prefix}{key}", f"存在未知配置键 '{key}'{hint}")

    # 2. 检查必填项与字段类型
    for key, rule in rules.items():
        field_path = f"{prefix}{key}"
        if key not in data:
            if rule.required:
                raise ConfigError(file_label, field_path, "缺少必填配置项")
            continue

        val = data[key]
        if val is None:
            if rule.allow_none:
                continue
            raise ConfigError(file_label, field_path, "不能为 null")

        if not _is_exact_type(val, rule.expected_type):
            raise ConfigError(
                file_label,
                field_path,
                f"类型错误：期望 {_format_type_names(rule.expected_type)}，"
                f"实际为 {type(val).__name__}({val!r})",
            )

        if rule.choices is not None and val not in rule.choices:
            raise ConfigError(
                file_label,
                field_path,
                f"取值无效 {val!r}，可选值仅限 {list(rule.choices)}",
            )

    return data


def validate_str_list(
    value: Any,
    file_label: str,
    field_path: str,
    *,
    non_empty: bool = True,
) -> list[str]:
    """校验字符串列表（元素全部为非空字符串且无重复）。"""
    if not isinstance(value, list):
        raise ConfigError(file_label, field_path, f"期望列表，实际为 {type(value).__name__}")
    if non_empty and len(value) == 0:
        raise ConfigError(file_label, field_path, "列表不能为空")
    seen: set[str] = set()
    result: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ConfigError(
                file_label, f"{field_path}[{idx}]", f"元素必须是非空字符串，实际为 {item!r}"
            )
        if item in seen:
            raise ConfigError(file_label, f"{field_path}[{idx}]", f"存在重复项 '{item}'")
        seen.add(item)
        result.append(item)
    return result
