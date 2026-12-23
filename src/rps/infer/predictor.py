"""单图与目录推理模块（流程层 infer，对应 M7）。

红线约束（X2）：
- 绝不导入 rps.train！
- 直接从模型包读取预处理方案与类别表，推理代码里不重写预处理。
- 坏图、非图像或空目录给出明确错误或逐张记录，绝不静默跳过。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from rps.common import InputValidationError, ProjectPaths, RunContext, StopWatch, get_logger
from rps.model_io import (
    LoadedBundle,
    build_eval_transform,
    convert_pil_mode,
    find_latest_bundle,
    load_bundle,
    load_image_pil,
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class PredictionResult:
    """单张图片推理结果（供 CLI 与后续 FastAPI Web 共用）。"""

    path: str
    status: str  # "ok" | "error"
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    raw_mode: str = ""
    raw_size: str = ""
    latency_ms: float = 0.0
    error: str = ""
    true_class: str = ""


def _resolve_device(device_choice: str) -> torch.device:
    if device_choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求使用 cuda，但当前环境未检测到可用 GPU")
    return torch.device(device_choice)


class Predictor:
    """基于模型包的可复用推理器（后续 Web 服务启动时实例化一次即可）。"""

    def __init__(
        self,
        bundle_path: str | Path,
        *,
        paths: ProjectPaths | None = None,
        device: str = "auto",
    ) -> None:
        self.paths = paths or ProjectPaths.from_root()
        self.device = _resolve_device(device)
        self.bundle: LoadedBundle = load_bundle(bundle_path, paths=self.paths, device=self.device)
        self.transform = build_eval_transform(self.bundle.preprocess)

    def predict_pil(self, img: Image.Image, *, source_name: str = "<memory>") -> PredictionResult:
        """对内存中已读取的 PIL.Image 执行单张推理（供 Web 上传接口直接调用）。"""
        raw_mode = img.mode
        raw_size = f"{img.size[0]}x{img.size[1]}"
        converted = convert_pil_mode(
            img,
            in_channels=self.bundle.preprocess.in_channels,
            alpha_background=self.bundle.preprocess.alpha_background,
        )
        tensor = self.transform(converted).unsqueeze(0).to(self.device)

        sw = StopWatch()
        with torch.no_grad():
            logits = self.bundle.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency = sw.elapsed_ms()

        prob_map = {
            cls_name: round(float(prob), 6)
            for cls_name, prob in zip(self.bundle.class_names, probs)
        }
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return PredictionResult(
            path=source_name,
            status="ok",
            predicted_class=self.bundle.class_names[best_idx],
            confidence=round(float(probs[best_idx]), 6),
            probabilities=prob_map,
            raw_mode=raw_mode,
            raw_size=raw_size,
            latency_ms=latency,
        )

    def predict_file(self, image_path: str | Path, *, true_class: str = "") -> PredictionResult:
        """对单个本地图片文件执行校验与推理；若文件损坏则逐张记录错误而不中断整批。"""
        p = Path(image_path)
        try:
            converted, raw_mode, raw_size = load_image_pil(
                p,
                in_channels=self.bundle.preprocess.in_channels,
                alpha_background=self.bundle.preprocess.alpha_background,
            )
            tensor = self.transform(converted).unsqueeze(0).to(self.device)
            sw = StopWatch()
            with torch.no_grad():
                logits = self.bundle.model(tensor)
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency = sw.elapsed_ms()
            prob_map = {
                cls_name: round(float(prob), 6)
                for cls_name, prob in zip(self.bundle.class_names, probs)
            }
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            return PredictionResult(
                path=str(p),
                status="ok",
                predicted_class=self.bundle.class_names[best_idx],
                confidence=round(float(probs[best_idx]), 6),
                probabilities=prob_map,
                raw_mode=raw_mode,
                raw_size=f"{raw_size[0]}x{raw_size[1]}",
                latency_ms=latency,
                true_class=true_class,
            )
        except InputValidationError as exc:
            return PredictionResult(
                path=str(p),
                status="error",
                predicted_class="",
                confidence=0.0,
                probabilities={},
                error=str(exc),
                true_class=true_class,
            )


def _load_truth_lookup(dataset_name: str, paths: ProjectPaths) -> dict[str, str]:
    """若本地存在该数据集的 split.csv，则建立绝对路径 -> 真实类别的查找表。"""
    split_csv = paths.processed_dir(dataset_name) / "split.csv"
    dataset_yaml = paths.dataset_yaml_path(dataset_name)
    if not split_csv.is_file() or not dataset_yaml.is_file():
        return {}
    # 仅解析 raw_dir，避免在 infer 中强耦合数据流水线
    from rps.common import load_strict_yaml

    raw_cfg = load_strict_yaml(dataset_yaml, file_label=dataset_yaml.name)
    raw_dir = paths.resolve(raw_cfg["raw_dir"])
    lookup: dict[str, str] = {}
    with split_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_path = (raw_dir / row["path"]).resolve()
            lookup[str(full_path)] = row["class_name"]
    return lookup


def _collect_source_files(source: Path) -> list[Path]:
    """收集单张文件或目录下的全部待推理图片；空目录或无效路径立即报错。"""
    if not source.exists():
        raise InputValidationError(f"推理输入路径不存在: {source}")
    if source.is_file():
        return [source]

    files = sorted(
        p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    if not files:
        raise InputValidationError(
            f"目录 '{source}' 中未找到任何受支持的图片文件"
            f"（支持扩展名: {sorted(SUPPORTED_IMAGE_EXTS)}）"
        )
    return files


def _write_predictions_csv(
    results: list[PredictionResult],
    class_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """导出标准 predictions.csv（含状态、路径、预测类别、置信度、各类概率与真实类别）。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "status",
        "predicted_class",
        "confidence",
        "true_class",
        "raw_mode",
        "raw_size",
        "latency_ms",
        *[f"prob_{cls}" for cls in class_names],
        "error",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row: dict[str, Any] = {
                "path": r.path,
                "status": r.status,
                "predicted_class": r.predicted_class,
                "confidence": r.confidence,
                "true_class": r.true_class,
                "raw_mode": r.raw_mode,
                "raw_size": r.raw_size,
                "latency_ms": r.latency_ms,
                "error": r.error,
            }
            for cls in class_names:
                row[f"prob_{cls}"] = r.probabilities.get(cls, "")
            writer.writerow(row)


def run_predict(
    source_path: str | Path,
    *,
    dataset_name: str = "rps",
    bundle_path: str | Path | None = None,
    output_csv: str | Path | None = None,
    device: str = "auto",
    paths: ProjectPaths | None = None,
    command_text: str | None = None,
) -> dict[str, Any]:
    """执行单图或目录推理并输出 predictions.csv。"""
    project_paths = paths or ProjectPaths.from_root()
    logger = get_logger("rps.infer")

    source = Path(source_path).resolve()
    files = _collect_source_files(source)
    target_bundle = (
        Path(bundle_path).resolve()
        if bundle_path is not None
        else find_latest_bundle(dataset_name, project_paths)
    )
    predictor = Predictor(target_bundle, paths=project_paths, device=device)
    truth_lookup = _load_truth_lookup(predictor.bundle.dataset_name, project_paths)

    cmd_str = command_text or f"rps predict --source {source} --bundle {target_bundle}"
    with RunContext(
        stage="predict",
        dataset_name=predictor.bundle.dataset_name,
        tag=predictor.bundle.model_name,
        command_text=cmd_str,
        paths=project_paths,
        config_fingerprint=predictor.bundle.train_config_fingerprint,
    ) as run_ctx:
        results: list[PredictionResult] = []
        with run_ctx.timer("predict"):
            for fpath in files:
                true_cls = truth_lookup.get(str(fpath.resolve()), "")
                results.append(predictor.predict_file(fpath, true_class=true_cls))

        csv_path = (
            Path(output_csv).resolve() if output_csv else (run_ctx.run_dir / "predictions.csv")
        )
        _write_predictions_csv(results, predictor.bundle.class_names, csv_path)

        ok_count = sum(1 for r in results if r.status == "ok")
        err_count = len(results) - ok_count
        logger.info(
            "推理完成：共 %d 张（成功 %d，失败 %d），结果已写入 %s",
            len(results),
            ok_count,
            err_count,
            csv_path,
        )
        run_ctx.extra_meta = {
            "total": len(results),
            "ok": ok_count,
            "error": err_count,
            "output_csv": str(csv_path),
            "bundle_path": str(target_bundle),
        }
        return {
            "dataset_name": predictor.bundle.dataset_name,
            "model_name": predictor.bundle.model_name,
            "bundle_path": str(target_bundle),
            "output_csv": str(csv_path),
            "run_dir": str(run_ctx.run_dir),
            "total": len(results),
            "ok": ok_count,
            "error": err_count,
            "results": [
                {
                    "path": r.path,
                    "status": r.status,
                    "predicted_class": r.predicted_class,
                    "confidence": r.confidence,
                    "true_class": r.true_class,
                    "raw_mode": r.raw_mode,
                    "raw_size": r.raw_size,
                    "probabilities": r.probabilities,
                    "error": r.error,
                }
                for r in results
            ],
        }
