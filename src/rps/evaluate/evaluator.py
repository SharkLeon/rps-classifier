"""模型包评估、混淆矩阵与多模型对比报告（流程层 evaluate，对应 M6）。

红线约束（X2）：
- 绝不导入 rps.train！
- 只通过 rps.model_io 加载模型包与统一读图预处理。
- 评估前强制核对数据快照指纹和磁盘文件哈希；对不上直接报错停止。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from rps.common import (
    DataIntegrityError,
    ProjectPaths,
    RunContext,
    SnapshotMismatchError,
    StopWatch,
    get_logger,
)
from rps.data import load_dataset_config, load_snapshot, load_split_csv, verify_snapshot
from rps.model_io import build_eval_transform, find_latest_bundle, load_bundle, load_image_pil

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: tuple[str, ...],
    output_path: Path,
    title: str,
) -> None:
    """绘制并保存直观的混淆矩阵热力图。"""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _render_single_markdown(report: dict[str, Any]) -> str:
    """生成单个模型评估结果的 Markdown 报告。"""
    lines = [
        f"# 评估报告：{report['dataset_name']} / {report['model_name']}",
        "",
        f"- **评估切分**：`{report['split']}`（共 `{report['sample_count']}` 张）",
        f"- **模型包**：`{report['bundle_path']}`",
        f"- **快照指纹**：`{report['snapshot_fingerprint'][:16]}...`",
        f"- **总体准确率 (Accuracy)**：`{report['accuracy']:.4f}`",
        f"- **宏平均 F1 (Macro-F1，主指标)**：`{report['macro_f1']:.4f}`",
        f"- **参数量**：`{report['total_params']:,}`"
        f"（模型包体积 `{report['bundle_size_mb']:.2f} MB`）",
        f"- **单张平均推理耗时**：`{report['avg_latency_ms']:.2f} ms`"
        f"（设备：`{report['device']}`）",
        "",
        "## 每类指标明细",
        "",
        "| 类别 | Precision | Recall | F1 | 样本数 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in report["per_class"]:
        lines.append(
            f"| `{row['class_name']}` | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1']:.4f} | {row['support']} |"
        )
    lines.extend(
        [
            "",
            "## 混淆矩阵（行=真实类别，列=预测类别）",
            "",
            "| 真实 \\ 预测 | " + " | ".join(f"`{c}`" for c in report["class_names"]) + " |",
            "| :--- | " + " | ".join(":---:" for _ in report["class_names"]) + " |",
        ]
    )
    for cls_name, row_vals in zip(report["class_names"], report["confusion_matrix"]):
        lines.append(f"| `{cls_name}` | " + " | ".join(str(v) for v in row_vals) + " |")
    return "\n".join(lines) + "\n"


def _render_compare_markdown(
    dataset_name: str, split: str, fingerprint: str, reports: list[dict[str, Any]]
) -> str:
    """生成同一数据集、同一快照下的多模型对比 Markdown 表。"""
    ranked = sorted(reports, key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True)
    best = ranked[0]

    lines = [
        f"# 多模型对比报告：{dataset_name}（`{split}` 切分）",
        "",
        f"- **数据快照指纹（全部模型已核对一致）**：`{fingerprint[:16]}...`",
        "- **主指标**：`Macro-F1`",
        "",
        "| 模型 | Accuracy | Macro-F1 | 参数量 | 模型包大小 (MB) | 单张耗时 (ms) | 最优训练轮次 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ranked:
        lines.append(
            f"| **{r['model_name']}** | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
            f"{r['total_params']:,} | {r['bundle_size_mb']:.2f} | {r['avg_latency_ms']:.2f} | "
            f"{r.get('best_epoch', '-')} |"
        )

    lines.extend(
        [
            "",
            "## 对比结论",
            "",
            f"- 当前在 `{split}` 切分上 **Macro-F1 最高**的模型为 **`{best['model_name']}`**"
            f"（Macro-F1=`{best['macro_f1']:.4f}`，Accuracy=`{best['accuracy']:.4f}`，"
            f"参数量 `{best['total_params']:,}`，模型包 `{best['bundle_size_mb']:.2f} MB`，"
            f"单张耗时 `{best['avg_latency_ms']:.2f} ms`）。",
            "- 选型时可结合部署场景在精度、参数量与推理速度之间做权衡。",
        ]
    )
    return "\n".join(lines) + "\n"


def _resolve_device(device_choice: str) -> torch.device:
    if device_choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求使用 cuda，但当前环境未检测到可用 GPU")
    return torch.device(device_choice)


def run_evaluate(
    dataset_name: str,
    *,
    bundle_path: str | Path | None = None,
    split: str = "test",
    device: str = "auto",
    paths: ProjectPaths | None = None,
    command_text: str | None = None,
) -> dict[str, Any]:
    """评估单个模型包，输出 JSON、Markdown 报告及混淆矩阵 PNG。"""
    if split not in ("train", "val", "test"):
        raise DataIntegrityError(f"不支持的评估切分 '{split}'，仅限 train/val/test")

    project_paths = paths or ProjectPaths.from_root()
    logger = get_logger("rps.evaluate")

    target_bundle = (
        Path(bundle_path).resolve()
        if bundle_path is not None
        else find_latest_bundle(dataset_name, project_paths)
    )
    dataset_cfg = load_dataset_config(dataset_name, project_paths)
    raw_dir = project_paths.resolve(dataset_cfg.raw_dir)
    processed_dir = project_paths.resolve(dataset_cfg.processed_dir)
    run_device = _resolve_device(device)

    # 先加载并核对模型包格式版本
    bundle = load_bundle(target_bundle, paths=project_paths, device=run_device)
    if bundle.dataset_name != dataset_name:
        raise SnapshotMismatchError(
            f"模型包所属数据集为 '{bundle.dataset_name}'，与当前命令数据集 '{dataset_name}' 不一致"
        )

    cmd_str = (
        command_text or f"rps evaluate {dataset_name} --bundle {target_bundle} --split {split}"
    )
    with RunContext(
        stage="evaluate",
        dataset_name=dataset_name,
        tag=f"{bundle.model_name}-{split}",
        command_text=cmd_str,
        paths=project_paths,
        config_fingerprint=bundle.train_config_fingerprint,
    ) as run_ctx:
        # 强制校验快照指纹与待评估切分的每一个文件 SHA-256
        with run_ctx.timer("verify_snapshot"):
            snapshot = load_snapshot(processed_dir / "snapshot.json")
            split_records = load_split_csv(processed_dir / "split.csv")
            verify_snapshot(
                snapshot,
                raw_dir,
                expected_fingerprint=bundle.data_snapshot_fingerprint,
                splits_filter={split},
                split_records=split_records,
            )

        target_records = [r for r in split_records if r.split == split]
        if not target_records:
            raise DataIntegrityError(f"切分 '{split}' 为空，无法评估")

        transform = build_eval_transform(bundle.preprocess)
        y_true: list[int] = []
        y_pred: list[int] = []
        total_infer_ms = 0.0

        with run_ctx.timer("inference"):
            with torch.no_grad():
                for rec in target_records:
                    img, _mode, _size = load_image_pil(
                        raw_dir / rec.path,
                        in_channels=bundle.preprocess.in_channels,
                    )
                    tensor = transform(img).unsqueeze(0).to(run_device)
                    sw = StopWatch()
                    logits = bundle.model(tensor)
                    if run_device.type == "cuda":
                        torch.cuda.synchronize()
                    total_infer_ms += sw.elapsed_ms()
                    pred_idx = int(torch.argmax(logits, dim=1).item())
                    y_true.append(rec.label)
                    y_pred.append(pred_idx)

        labels_order = list(range(len(bundle.class_names)))
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(
            f1_score(y_true, y_pred, labels=labels_order, average="macro", zero_division=0)
        )
        precision, recall, f1_vals, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels_order,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred, labels=labels_order)

        total_params = sum(p.numel() for p in bundle.model.parameters())
        bundle_size_mb = target_bundle.stat().st_size / (1024 * 1024)
        avg_latency_ms = total_infer_ms / max(len(target_records), 1)

        per_class = [
            {
                "class_name": cls_name,
                "precision": round(float(precision[i]), 5),
                "recall": round(float(recall[i]), 5),
                "f1": round(float(f1_vals[i]), 5),
                "support": int(support[i]),
            }
            for i, cls_name in enumerate(bundle.class_names)
        ]

        report: dict[str, Any] = {
            "dataset_name": dataset_name,
            "model_name": bundle.model_name,
            "split": split,
            "sample_count": len(target_records),
            "bundle_path": str(target_bundle),
            "bundle_size_mb": round(bundle_size_mb, 3),
            "snapshot_fingerprint": snapshot["fingerprint"],
            "git_commit": bundle.git_commit,
            "best_val_metric": round(bundle.best_val_metric, 5),
            "best_epoch": bundle.meta.get("best_epoch"),
            "total_params": int(total_params),
            "device": str(run_device),
            "avg_latency_ms": round(avg_latency_ms, 4),
            "accuracy": round(acc, 5),
            "macro_f1": round(macro_f1, 5),
            "class_names": list(bundle.class_names),
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "run_dir": str(run_ctx.run_dir),
        }

        # 写入运行目录 & 统一 reports/<dataset>/ 目录（便于答辩和版本管理）
        md_text = _render_single_markdown(report)
        json_text = json.dumps(report, indent=2, ensure_ascii=False)

        (run_ctx.run_dir / "eval_report.json").write_text(json_text, encoding="utf-8")
        (run_ctx.run_dir / "eval_report.md").write_text(md_text, encoding="utf-8")
        _plot_confusion_matrix(
            cm,
            bundle.class_names,
            run_ctx.run_dir / "confusion_matrix.png",
            title=f"{bundle.model_name} ({split}) | Macro-F1={macro_f1:.4f}",
        )

        reports_dir = project_paths.reports_dir / dataset_name
        reports_dir.mkdir(parents=True, exist_ok=True)
        slug = f"{bundle.model_name}_{split}"
        (reports_dir / f"{slug}.json").write_text(json_text, encoding="utf-8")
        (reports_dir / f"{slug}.md").write_text(md_text, encoding="utf-8")
        _plot_confusion_matrix(
            cm,
            bundle.class_names,
            reports_dir / f"{slug}_cm.png",
            title=f"{bundle.model_name} ({split}) | Macro-F1={macro_f1:.4f}",
        )

        run_ctx.extra_meta = {
            "model_name": bundle.model_name,
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "avg_latency_ms": report["avg_latency_ms"],
        }
        logger.info(
            "评估完成 [%s/%s] Accuracy=%.4f | Macro-F1=%.4f | 单张耗时=%.2f ms",
            bundle.model_name,
            split,
            acc,
            macro_f1,
            avg_latency_ms,
        )
        return report


def run_compare(
    dataset_name: str,
    bundle_paths: list[str | Path],
    *,
    split: str = "test",
    device: str = "auto",
    paths: ProjectPaths | None = None,
) -> dict[str, Any]:
    """在同一数据集、同一数据快照下评估多个模型包并生成对比表（拒绝混排不同快照）。"""
    if not bundle_paths:
        raise DataIntegrityError("compare 至少需要提供一个模型包路径")

    project_paths = paths or ProjectPaths.from_root()
    reports: list[dict[str, Any]] = []
    for bp in bundle_paths:
        rep = run_evaluate(
            dataset_name,
            bundle_path=bp,
            split=split,
            device=device,
            paths=project_paths,
        )
        reports.append(rep)

    # 强制核对所有模型包是否来自同一个数据快照指纹
    fps = {r["snapshot_fingerprint"] for r in reports}
    if len(fps) > 1:
        raise SnapshotMismatchError(f"拒绝对比来自不同数据快照的模型: {sorted(fps)}")
    fingerprint = next(iter(fps))

    reports_dir = project_paths.reports_dir / dataset_name
    reports_dir.mkdir(parents=True, exist_ok=True)
    compare_data = {
        "dataset_name": dataset_name,
        "split": split,
        "snapshot_fingerprint": fingerprint,
        "models": sorted(reports, key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True),
    }
    compare_json = reports_dir / f"compare_{split}.json"
    compare_md = reports_dir / f"compare_{split}.md"
    compare_json.write_text(
        json.dumps(compare_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    compare_md.write_text(
        _render_compare_markdown(dataset_name, split, fingerprint, reports), encoding="utf-8"
    )
    return {
        "dataset_name": dataset_name,
        "split": split,
        "snapshot_fingerprint": fingerprint,
        "compare_json": str(compare_json),
        "compare_md": str(compare_md),
        "models": compare_data["models"],
    }
