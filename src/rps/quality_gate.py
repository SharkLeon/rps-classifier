"""rps.quality_gate：一条命令执行全部质量门（ruff check + ruff format --check + pytest）。"""

from __future__ import annotations

import subprocess
import sys

from rps.common import ProjectPaths


def main() -> int:
    root = ProjectPaths.from_root().root
    steps = [
        ("Ruff 代码检查", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
        ("Ruff 格式检查", [sys.executable, "-m", "ruff", "format", "--check", "src", "tests"]),
        ("Pytest 单元与端到端测试", [sys.executable, "-m", "pytest"]),
    ]

    for title, cmd in steps:
        print(f"\n==> 正在执行: {title}")
        proc = subprocess.run(cmd, cwd=root, check=False)
        if proc.returncode != 0:
            print(f"[质量门未通过] {title} 失败（退出码 {proc.returncode}）")
            return proc.returncode

    print("\n[质量门通过] 全部检查项均为绿色！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
