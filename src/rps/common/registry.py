"""轻量级通用注册表（基础层）。

用于数据组织形式、数据检查项、划分器、模型与增强算子的按名登记与查询。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

from rps.common.errors import ConfigError

T = TypeVar("T")


class Registry(Generic[T]):
    """按名称登记对象或工厂函数的简单注册表。"""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T | None = None) -> Callable[[T], T] | T:
        """支持直接调用 register(name, obj) 或装饰器 @reg.register(name)。"""
        if item is not None:
            if name in self._items:
                raise ValueError(f"{self.kind} 注册表重复登记名称: '{name}'")
            self._items[name] = item
            return item

        def decorator(fn: T) -> T:
            if name in self._items:
                raise ValueError(f"{self.kind} 注册表重复登记名称: '{name}'")
            self._items[name] = fn
            return fn

        return decorator

    def get(self, name: str, *, file_label: str = "<runtime>", field_path: str = "") -> T:
        """按名称获取已注册对象，不存在时抛出带可用列表的 ConfigError。"""
        if name not in self._items:
            available = sorted(self._items.keys())
            raise ConfigError(
                file_label,
                field_path or self.kind,
                f"未找到名为 '{name}' 的{self.kind}；当前已注册: {available}",
            )
        return self._items[name]

    def has(self, name: str) -> bool:
        return name in self._items

    def names(self) -> list[str]:
        return sorted(self._items.keys())
