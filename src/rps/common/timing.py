"""统一计时与时间格式工具（基础层）。

约定：全项目业务代码不得自行调用 time.time() / time.perf_counter()，
统一通过本模块的 StageTimer 或计时函数统计阶段耗时（X5）。
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone


def now_utc_iso() -> str:
    """返回 ISO-8601 格式的当前 UTC 时间字符串。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp_slug() -> str:
    """返回适合用于运行目录名的时间戳，如 20261222-164501。"""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


class StopWatch:
    """简单秒表，用于统计单次操作或推理耗时。"""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed_seconds(self) -> float:
        return round(time.perf_counter() - self._start, 6)

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000.0, 4)


@contextmanager
def stage_timer(timings: dict[str, float], stage_name: str) -> Iterator[None]:
    """上下文管理器：记录某阶段耗时并写入 timings 字典（单位：秒）。"""
    sw = StopWatch()
    try:
        yield
    finally:
        timings[stage_name] = sw.elapsed_seconds()
