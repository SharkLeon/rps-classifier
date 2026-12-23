"""严格 YAML 读写与配置指纹工具（基础层）。

解决两类常见 YAML 静默陷阱：
1. 重复键默认后写覆盖前写 -> 直接报错。
2. 未加引号的 yes/no/on/off 在 YAML 1.1 中被暗转为 bool -> 直接报错提示改用 true/false 或加引号。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from rps.common.errors import ConfigError


class _StrictSafeLoader(yaml.SafeLoader):
    """带重复键检测与 YAML 1.1 布尔陷阱拦截的安全加载器。"""


# 复制父类隐式解析表，避免污染全局 yaml.SafeLoader
_StrictSafeLoader.yaml_implicit_resolvers = {
    k: list(v) for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}

# 剔除原有过于宽松的 YAML 1.1 布尔解析（yes/no/on/off/y/n）
for first_ch, resolvers in list(_StrictSafeLoader.yaml_implicit_resolvers.items()):
    _StrictSafeLoader.yaml_implicit_resolvers[first_ch] = [
        item for item in resolvers if item[0] != "tag:yaml.org,2002:bool"
    ]

# 仅允许标准的 true/false 作为布尔值
_StrictSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)

# 拦截未加引号的 yes/no/on/off
_StrictSafeLoader.add_implicit_resolver(
    "!rps_yaml11_bool_trap",
    re.compile(r"^(?:yes|Yes|YES|no|No|NO|on|On|ON|off|Off|OFF)$"),
    list("yYnNoO"),
)


def _construct_yaml11_trap(loader: yaml.Loader, node: yaml.Node) -> Any:
    file_label = getattr(loader, "_rps_file_label", "<yaml>")
    value = getattr(node, "value", "")
    raise ConfigError(
        file_label,
        f"第 {node.start_mark.line + 1} 行",
        f"检测到未加引号的 '{value}'（YAML 1.1 布尔陷阱）；"
        "布尔值请改写为 true/false，字符串请加引号",
    )


def _construct_strict_mapping(
    loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    file_label = getattr(loader, "_rps_file_label", "<yaml>")
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            exists = key in mapping
        except TypeError as exc:
            raise ConfigError(
                file_label,
                f"第 {key_node.start_mark.line + 1} 行",
                f"YAML 键名不可哈希: {key!r}",
            ) from exc
        if exists:
            raise ConfigError(
                file_label,
                str(key),
                f"检测到重复键 '{key}'（第 {key_node.start_mark.line + 1} 行），请删除重复配置",
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor("!rps_yaml11_bool_trap", _construct_yaml11_trap)
_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_strict_mapping,
)


def load_strict_yaml(path: str | Path, file_label: str | None = None) -> dict[str, Any]:
    """严格读取 YAML 文件，返回顶层字典。"""
    p = Path(path)
    label = file_label or p.name
    if not p.is_file():
        raise ConfigError(label, "", f"配置文件不存在: {p}")

    raw_text = p.read_text(encoding="utf-8")
    loader = _StrictSafeLoader(raw_text)
    loader._rps_file_label = label  # type: ignore[attr-defined]
    try:
        data = loader.get_single_data()
    except ConfigError:
        raise
    except yaml.YAMLError as exc:
        raise ConfigError(label, "", f"YAML 语法解析失败: {exc}") from exc
    finally:
        loader.dispose()

    if data is None:
        raise ConfigError(label, "", "配置文件为空，至少需要提供 schema_version 等字段")
    if not isinstance(data, dict):
        raise ConfigError(label, "", f"顶层必须是键值对映射，实际为 {type(data).__name__}")
    return data


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    """将配置或运行记录写入 UTF-8 YAML 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    p.write_text(text, encoding="utf-8")


def compute_dict_fingerprint(data: dict[str, Any]) -> str:
    """对配置字典生成稳定的 SHA-256 指纹（前 16 位十六进制）。"""
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
