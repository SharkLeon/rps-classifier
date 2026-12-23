"""数据快照生成与完整性校验（能力层 data.snapshot，对应 M4 / M6）。

核心作用：
1. 为每张参与数据集的图像计算内容 SHA-256 哈希。
2. 综合划分结果、文件哈希与配置指纹生成唯一的快照指纹 fingerprint。
3. 在训练、评估前调用 verify_snapshot() 核对磁盘文件；一旦有图被篡改或替换，立即报错停止。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rps.common import SnapshotMismatchError, now_utc_iso
from rps.data.splits import SplitRecord

SNAPSHOT_SCHEMA_VERSION = 1


def compute_file_sha256(file_path: Path) -> str:
    """流式计算单个文件的 SHA-256 十六进制摘要。"""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_snapshot_fingerprint(
    split_records: list[SplitRecord],
    file_hashes: dict[str, str],
    config_fingerprint: str,
    split_strategy: str,
    split_seed: int,
) -> str:
    """根据标准表、文件哈希和划分参数计算确定的快照总指纹。"""
    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "config_fingerprint": config_fingerprint,
        "split_strategy": split_strategy,
        "split_seed": split_seed,
        "rows": [
            {
                "path": r.path,
                "class_name": r.class_name,
                "label": r.label,
                "group_id": r.group_id,
                "split": r.split,
                "sha256": file_hashes.get(r.path, ""),
            }
            for r in sorted(split_records, key=lambda item: item.path)
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_snapshot(
    dataset_name: str,
    raw_dir: Path,
    class_names: tuple[str, ...],
    expected_channels: int,
    split_records: list[SplitRecord],
    counts: dict[str, Any],
    train_mean: list[float],
    train_std: list[float],
    config_fingerprint: str,
    split_strategy: str,
    split_seed: int,
) -> dict[str, Any]:
    """构建 snapshot.json 字典内容。"""
    file_hashes: dict[str, str] = {}
    for rec in sorted(split_records, key=lambda item: item.path):
        if rec.split == "excluded":
            continue
        file_path = raw_dir / rec.path
        if file_path.is_file():
            file_hashes[rec.path] = compute_file_sha256(file_path)

    fingerprint = compute_snapshot_fingerprint(
        split_records=split_records,
        file_hashes=file_hashes,
        config_fingerprint=config_fingerprint,
        split_strategy=split_strategy,
        split_seed=split_seed,
    )

    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "dataset_name": dataset_name,
        "created_at": now_utc_iso(),
        "raw_dir": str(raw_dir),
        "class_names": list(class_names),
        "expected_channels": expected_channels,
        "split_strategy": split_strategy,
        "split_seed": split_seed,
        "config_fingerprint": config_fingerprint,
        "fingerprint": fingerprint,
        "counts": counts,
        "train_mean": train_mean,
        "train_std": train_std,
        "file_hashes": file_hashes,
    }


def save_snapshot(snapshot: dict[str, Any], output_path: Path) -> None:
    """将快照写入 JSON 文件。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")


def load_snapshot(snapshot_path: Path) -> dict[str, Any]:
    """读取并基础校验 snapshot.json。"""
    if not snapshot_path.is_file():
        raise SnapshotMismatchError(f"未找到数据快照文件: {snapshot_path}；请先运行 prepare 命令")
    data = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise SnapshotMismatchError(
            f"快照格式版本不匹配: 期望 {SNAPSHOT_SCHEMA_VERSION}，"
            f"实际为 {data.get('schema_version')}"
        )
    if "fingerprint" not in data or "file_hashes" not in data:
        raise SnapshotMismatchError(f"快照文件字段不完整: {snapshot_path}")
    return data


def verify_snapshot(
    snapshot: dict[str, Any],
    raw_dir: Path,
    *,
    expected_fingerprint: str | None = None,
    splits_filter: set[str] | None = None,
    split_records: list[SplitRecord] | None = None,
) -> None:
    """核对快照指纹及磁盘上图像文件的 SHA-256 完整性。"""
    actual_fp = snapshot.get("fingerprint", "")
    if expected_fingerprint is not None and actual_fp != expected_fingerprint:
        raise SnapshotMismatchError(
            f"数据快照指纹不一致：模型包记录={expected_fingerprint[:16]}...，"
            f"当前快照={actual_fp[:16]}...（拒绝继续以防不可信指标）"
        )

    allowed_paths: set[str] | None = None
    if splits_filter is not None and split_records is not None:
        allowed_paths = {r.path for r in split_records if r.split in splits_filter}

    file_hashes: dict[str, str] = snapshot.get("file_hashes", {})
    for rel_path, expected_sha in file_hashes.items():
        if allowed_paths is not None and rel_path not in allowed_paths:
            continue
        file_path = raw_dir / rel_path
        if not file_path.is_file():
            raise SnapshotMismatchError(f"快照样本文件缺失: {file_path}")
        current_sha = compute_file_sha256(file_path)
        if current_sha != expected_sha:
            raise SnapshotMismatchError(
                f"样本文件内容已被修改: {rel_path} "
                f"(快照哈希={expected_sha[:12]}..., 当前哈希={current_sha[:12]}...)"
            )
