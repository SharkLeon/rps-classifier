"""基础层与四层架构依赖约束测试（X2 / X22 提前守门）。"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_RPS = Path(__file__).resolve().parents[2] / "src" / "rps"


def _imported_rps_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "rps" or alias.name.startswith("rps."):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "rps" or node.module.startswith("rps."):
                found.add(node.module)
                # 处理 `from rps import models` / `from rps import train` 这类写法
                for alias in node.names:
                    if alias.name != "*":
                        found.add(f"{node.module}.{alias.name}")
    return found


def test_common_imports_no_business_packages() -> None:
    forbidden = (
        "rps.data",
        "rps.models",
        "rps.model_io",
        "rps.train",
        "rps.evaluate",
        "rps.infer",
        "rps.cli",
        "rps.web",
    )
    for py_file in (SRC_RPS / "common").rglob("*.py"):
        for mod in _imported_rps_modules(py_file):
            assert not mod.startswith(forbidden), f"基础层 {py_file} 违反分层约束，导入了 {mod}"


def test_evaluate_and_infer_never_import_train() -> None:
    for pkg in ("evaluate", "infer", "web"):
        for py_file in (SRC_RPS / pkg).rglob("*.py"):
            for mod in _imported_rps_modules(py_file):
                assert not mod.startswith("rps.train"), f"{py_file} 违反 X2 约束，导入了 {mod}"


def test_no_print_outside_entry_and_gate() -> None:
    allowed = {SRC_RPS / "cli" / "__init__.py", SRC_RPS / "quality_gate.py"}
    for py_file in SRC_RPS.rglob("*.py"):
        if py_file in allowed:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                raise AssertionError(
                    f"库代码 {py_file} 第 {node.lineno} 行禁止使用 print()，请改用 logger"
                )


def test_no_raw_time_calls_outside_timing_module() -> None:
    timing_file = SRC_RPS / "common" / "timing.py"
    for py_file in SRC_RPS.rglob("*.py"):
        if py_file == timing_file:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "time"
                and node.func.attr in ("time", "perf_counter")
            ):
                raise AssertionError(
                    f"模块 {py_file} 第 {node.lineno} 行禁止直接调用 "
                    f"time.{node.func.attr}()，请改用 rps.common 计时器"
                )
