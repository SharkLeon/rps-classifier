"""统一运行目录、Git 版本追踪与 run.yaml 记录器（基础层，X5）。

每次 prepare / train / evaluate / predict 运行都会生成独立的运行目录：
    runs/<stage>/<dataset>/<timestamp>-<tag>/
目录内自动保存 run.yaml、run.log，以及该阶段生成的产出文件。
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rps.common.logging_utils import attach_run_log, detach_run_log, get_logger
from rps.common.paths import ProjectPaths
from rps.common.timing import StopWatch, now_utc_iso, stage_timer, timestamp_slug
from rps.common.yaml_io import dump_yaml


def read_git_status(project_root: Path) -> tuple[str, bool]:
    """读取当前仓库的 Git commit 短哈希及是否存在未提交改动。"""
    try:
        commit_res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        commit = commit_res.stdout.strip() if commit_res.returncode == 0 else "uninitialized"
        dirty_res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        dirty = bool(dirty_res.stdout.strip()) if dirty_res.returncode == 0 else False
        return commit, dirty
    except Exception:
        return "unknown", False


@dataclass
class RunContext:
    """管理单次工程运行的目录、日志、计时和 run.yaml 落盘。"""

    stage: str
    dataset_name: str
    tag: str
    command_text: str
    paths: ProjectPaths
    config_fingerprint: str = ""
    run_dir: Path = field(init=False)
    started_at: str = field(init=False)
    stage_timings: dict[str, float] = field(default_factory=dict)
    extra_meta: dict[str, Any] = field(default_factory=dict)
    _stopwatch: StopWatch = field(init=False, repr=False)
    _log_handler: logging.Handler | None = field(default=None, init=False, repr=False)
    _git_commit: str = field(init=False, repr=False)
    _git_dirty: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        safe_tag = self.tag.replace(" ", "_").replace("/", "_")
        base_dir = self.paths.runs_dir / self.stage / self.dataset_name
        candidate = base_dir / f"{timestamp_slug()}-{safe_tag}"
        # 防止同一秒内连续运行（例如单元测试）发生目录名碰撞
        suffix = 1
        while candidate.exists():
            candidate = base_dir / f"{timestamp_slug()}-{safe_tag}-{suffix}"
            suffix += 1
        self.run_dir = candidate
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = now_utc_iso()
        self._git_commit, self._git_dirty = read_git_status(self.paths.root)

    @property
    def git_commit(self) -> str:
        return self._git_commit

    @property
    def git_dirty(self) -> bool:
        return self._git_dirty

    def timer(self, stage_name: str):
        """便捷记录本运行内某子阶段耗时。"""
        return stage_timer(self.stage_timings, stage_name)

    def __enter__(self) -> RunContext:
        self._stopwatch = StopWatch()
        self._log_handler = attach_run_log(self.run_dir / "run.log")
        get_logger("rps").info(
            "开始运行 [%s] 数据集=%s 标签=%s 目录=%s",
            self.stage,
            self.dataset_name,
            self.tag,
            self.run_dir,
        )
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        logger = get_logger("rps")
        elapsed = self._stopwatch.elapsed_seconds()
        exit_code = 0 if exc_type is None else 1
        error_summary = f"{exc_type.__name__}: {exc_val}" if exc_type is not None else None

        if error_summary is not None:
            logger.error("运行失败: %s", error_summary)
        else:
            logger.info("运行完成 [%s] 总耗时=%.3fs", self.stage, elapsed)

        record: dict[str, Any] = {
            "command": self.command_text,
            "stage": self.stage,
            "dataset_name": self.dataset_name,
            "tag": self.tag,
            "started_at": self.started_at,
            "finished_at": now_utc_iso(),
            "elapsed_seconds": elapsed,
            "exit_code": exit_code,
            "git_commit": self._git_commit,
            "git_dirty": self._git_dirty,
            "config_fingerprint": self.config_fingerprint,
            "stage_timings": self.stage_timings,
            "error": error_summary,
        }
        if self.extra_meta:
            record["meta"] = self.extra_meta
        dump_yaml(record, self.run_dir / "run.yaml")

        if self._log_handler is not None:
            detach_run_log(self._log_handler)
            self._log_handler = None
