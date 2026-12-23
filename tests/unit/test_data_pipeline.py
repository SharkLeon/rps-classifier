"""数据流水线单元测试：组织形式、检查项、分组划分与快照篡改检测（M4 / X10 / X11）。"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from rps.common import DataIntegrityError, ProjectPaths, SnapshotMismatchError
from rps.data import (
    check_group_leakage,
    load_dataset_config,
    load_snapshot,
    load_split_csv,
    parse_group_id,
    run_prepare,
    scan_dataset,
    verify_snapshot,
)


def test_parse_group_id_handles_internal_hyphen() -> None:
    assert parse_group_id("paper01-000.png") == "paper01"
    assert parse_group_id("rock07-k03-000.png") == "rock07-k03"
    assert parse_group_id("testscissors01-119.png") == "testscissors01"
    assert parse_group_id("single.png") == "single"


def test_supports_class_dir_and_manifest_csv_layouts(synthetic_project: ProjectPaths) -> None:
    cfg_dir = load_dataset_config("toy", synthetic_project)
    raw_dir = synthetic_project.resolve(cfg_dir.raw_dir)
    dir_records = scan_dataset(raw_dir, cfg_dir)
    assert len(dir_records) == 18

    # 仅修改 YAML 切换为 manifest_csv，代码不改即可读出相同标准表
    ds_yaml = synthetic_project.dataset_yaml_path("toy")
    ds_yaml.write_text(
        ds_yaml.read_text(encoding="utf-8").replace("type: class_dir", "type: manifest_csv"),
        encoding="utf-8",
    )
    cfg_csv = load_dataset_config("toy", synthetic_project)
    csv_records = scan_dataset(raw_dir, cfg_csv)
    assert [(r.path, r.class_name, r.label, r.group_id) for r in csv_records] == [
        (r.path, r.class_name, r.label, r.group_id) for r in dir_records
    ]


def test_prepare_group_prefix_zero_leakage_and_issues_csv(synthetic_project: ProjectPaths) -> None:
    summary = run_prepare("toy", paths=synthetic_project)
    assert summary["total_samples"] == 18
    assert summary["split_totals"]["train"] == 6
    assert summary["split_totals"]["val"] == 6
    assert summary["split_totals"]["test"] == 6

    processed = Path(summary["processed_dir"])
    assert (processed / "samples.csv").is_file()
    assert (processed / "split.csv").is_file()
    assert (processed / "checks_report.json").is_file()
    assert (processed / "issues.csv").is_file()
    assert (processed / "snapshot.json").is_file()

    split_records = load_split_csv(processed / "split.csv")
    assert check_group_leakage(split_records) == []

    # 应记录 RGBA 信息提示（但不删除文件，也不标记为可剔除）
    with (processed / "issues.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rgba_rows = [r for r in rows if r["check_name"] == "channel_mode" and r["severity"] == "info"]
    assert len(rgba_rows) == 1
    assert rgba_rows[0]["allow_exclude_draft"] == "false"


def test_checks_report_corrupt_and_do_not_delete_file(synthetic_project: ProjectPaths) -> None:
    bad_img = synthetic_project.resolve("data/raw/toy/paper/paper01-bad.png")
    bad_img.write_bytes(b"not-a-valid-png")

    with pytest.raises(DataIntegrityError) as exc_info:
        run_prepare("toy", paths=synthetic_project)
    assert "readability" in str(exc_info.value)
    # 检查只报告，绝不删除原始文件
    assert bad_img.is_file()

    issues_csv = synthetic_project.processed_dir("toy") / "issues.csv"
    with issues_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["check_name"] == "readability" and "paper01-bad.png" in r["path"] for r in rows)


def test_snapshot_verification_catches_tampered_image(synthetic_project: ProjectPaths) -> None:
    summary = run_prepare("toy", paths=synthetic_project)
    processed = Path(summary["processed_dir"])
    snapshot = load_snapshot(processed / "snapshot.json")
    raw_dir = synthetic_project.resolve("data/raw/toy")

    # 篡改其中一张图（同名替换）
    one_rel = next(iter(snapshot["file_hashes"].keys()))
    Image.new("RGBA", (16, 16), (1, 2, 3, 255)).save(raw_dir / one_rel, format="PNG")

    with pytest.raises(SnapshotMismatchError) as exc_info:
        verify_snapshot(snapshot, raw_dir)
    assert one_rel in str(exc_info.value)
