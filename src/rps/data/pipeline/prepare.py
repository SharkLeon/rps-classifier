"""数据流水线编排模块（能力层 data.pipeline，对应 M4 / X1 / X10 / X11）。

串联步骤：
    配置读取 -> 原始扫描(layouts) -> 一次性体检与检查(checks)
    -> 人工剔除清单(exclude) -> 数据划分(splits) -> 统计与仅训练集均值方差(stats)
    -> 生成快照指纹(snapshot) -> 落盘至 data/processed/<dataset>/
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rps.common import DataIntegrityError, ProjectPaths, RunContext, get_logger
from rps.data.checks import CheckFinding, run_checks
from rps.data.config import DatasetConfig, load_dataset_config, load_exclude_config
from rps.data.layouts import SampleRecord, scan_dataset
from rps.data.snapshot import build_snapshot, save_snapshot
from rps.data.splits import SplitRecord, split_samples
from rps.data.stats import compute_split_counts, compute_train_mean_std


def _write_samples_csv(records: list[SampleRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class_name", "label", "group_id"])
        for r in records:
            writer.writerow([r.path, r.class_name, r.label, r.group_id])


def _write_split_csv(records: list[SplitRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class_name", "label", "group_id", "split"])
        for r in records:
            writer.writerow([r.path, r.class_name, r.label, r.group_id, r.split])


def _write_issues_csv(findings: list[CheckFinding], path: Path) -> None:
    """导出全量检查发现至 issues.csv（X11）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["check_name", "severity", "path", "message", "suggestion", "allow_exclude_draft"]
        )
        for item in findings:
            writer.writerow(
                [
                    item.check_name,
                    item.severity,
                    item.path,
                    item.message,
                    item.suggestion,
                    "true" if item.allow_exclude_draft else "false",
                ]
            )


def load_split_csv(split_csv_path: Path) -> list[SplitRecord]:
    """从 split.csv 读取划分记录列表。"""
    if not split_csv_path.is_file():
        raise DataIntegrityError(f"未找到划分文件: {split_csv_path}；请先运行 prepare 命令")
    records: list[SplitRecord] = []
    with split_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                SplitRecord(
                    path=row["path"],
                    class_name=row["class_name"],
                    label=int(row["label"]),
                    group_id=row["group_id"],
                    split=row["split"],
                )
            )
    return records


def run_prepare(
    dataset_name: str,
    *,
    paths: ProjectPaths | None = None,
    command_text: str | None = None,
    allow_error_findings: bool = False,
) -> dict[str, Any]:
    """执行完整的 prepare 数据准备流水线并返回产物摘要。"""
    project_paths = paths or ProjectPaths.from_root()
    logger = get_logger("rps.data")

    dataset_cfg: DatasetConfig = load_dataset_config(dataset_name, project_paths)
    exclude_cfg = load_exclude_config(dataset_name, project_paths)
    raw_dir = project_paths.resolve(dataset_cfg.raw_dir)
    processed_dir = project_paths.resolve(dataset_cfg.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    cmd_str = command_text or f"rps prepare {dataset_name}"
    with RunContext(
        stage="prepare",
        dataset_name=dataset_name,
        tag=dataset_cfg.split.strategy,
        command_text=cmd_str,
        paths=project_paths,
        config_fingerprint=dataset_cfg.config_fingerprint,
    ) as run_ctx:
        # 1. 扫描原始目录 -> 标准样本表
        with run_ctx.timer("scan_layout"):
            samples = scan_dataset(raw_dir, dataset_cfg)
        _write_samples_csv(samples, processed_dir / "samples.csv")
        logger.info("扫描完成：共 %d 条样本（组织形式=%s）", len(samples), dataset_cfg.layout.type)

        # 2. 一次性体检并执行全部启用检查项（只报告，不删图）
        findings, _meta, checks_report = run_checks(
            samples=samples,
            raw_dir=raw_dir,
            config=dataset_cfg,
            timings=run_ctx.stage_timings,
        )
        (processed_dir / "checks_report.json").write_text(
            json.dumps(checks_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _write_issues_csv(findings, processed_dir / "issues.csv")

        # 3. 过滤人工剔除清单
        excluded_paths = {item.path for item in exclude_cfg.items}
        blocking_errors = [
            f
            for f in findings
            if f.severity == "error" and (f.path == "<dataset>" or f.path not in excluded_paths)
        ]
        if blocking_errors and not allow_error_findings:
            preview = "; ".join(
                f"[{e.check_name}] {e.path}: {e.message}" for e in blocking_errors[:3]
            )
            raise DataIntegrityError(
                f"数据检查发现 {len(blocking_errors)} 项未处理的 error 问题"
                f"（详见 {processed_dir / 'issues.csv'}）: {preview}"
            )

        # 4. 划分数据集
        with run_ctx.timer("split"):
            split_records = split_samples(
                samples=samples,
                strategy=dataset_cfg.split.strategy,
                ratios=dataset_cfg.split.ratios,
                seed=dataset_cfg.split.seed,
                excluded_paths=excluded_paths,
                file_label=f"configs/datasets/{dataset_name}/dataset.yaml",
            )
        _write_split_csv(split_records, processed_dir / "split.csv")

        # 5. 统计分布 + 仅基于训练集计算均值/标准差
        with run_ctx.timer("stats"):
            counts = compute_split_counts(split_records, dataset_cfg.class_names)
            train_mean, train_std = compute_train_mean_std(
                split_records=split_records,
                raw_dir=raw_dir,
                expected_channels=dataset_cfg.expected_channels,
                sample_size=128,
            )

        # 6. 生成并保存快照指纹
        with run_ctx.timer("snapshot"):
            snapshot = build_snapshot(
                dataset_name=dataset_name,
                raw_dir=raw_dir,
                class_names=dataset_cfg.class_names,
                expected_channels=dataset_cfg.expected_channels,
                split_records=split_records,
                counts=counts,
                train_mean=train_mean,
                train_std=train_std,
                config_fingerprint=dataset_cfg.config_fingerprint,
                split_strategy=dataset_cfg.split.strategy,
                split_seed=dataset_cfg.split.seed,
            )
        save_snapshot(snapshot, processed_dir / "snapshot.json")

        # 写入统计摘要到本次运行目录便于追溯
        run_ctx.extra_meta = {
            "processed_dir": str(processed_dir),
            "snapshot_fingerprint": snapshot["fingerprint"],
            "split_totals": counts["split_totals"],
            "severity_counts": checks_report["severity_counts"],
        }

        logger.info(
            "数据准备完成：划分=%s，训练集均值=%s，标准差=%s，快照指纹=%s...",
            counts["split_totals"],
            train_mean,
            train_std,
            snapshot["fingerprint"][:16],
        )

        return {
            "dataset_name": dataset_name,
            "processed_dir": str(processed_dir),
            "run_dir": str(run_ctx.run_dir),
            "total_samples": len(samples),
            "split_totals": counts["split_totals"],
            "per_split": counts["per_split"],
            "train_mean": train_mean,
            "train_std": train_std,
            "severity_counts": checks_report["severity_counts"],
            "snapshot_fingerprint": snapshot["fingerprint"],
            "issues_csv": str(processed_dir / "issues.csv"),
            "snapshot_json": str(processed_dir / "snapshot.json"),
            "split_csv": str(processed_dir / "split.csv"),
        }
