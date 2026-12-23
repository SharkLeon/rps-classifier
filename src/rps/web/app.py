"""FastAPI 推理服务与动态交互前端后端（入口层，对应 X21）。

设计原则（直白好懂、不越层）：
- 只依赖 rps.common 与 rps.infer（绝不导入 rps.train）。
- 启动时核对并加载可用模型包（bundle.pt），通过 lifespan 只加载一次。
- 提供单张推理、三模型同图对比、批量推理、健康检查、模型清单与评估指标接口。
- 前端页面通过 fetch() 实时调用上述 API，页面内不写死任何假数据。
"""

from __future__ import annotations

import io
import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from rps.common import ProjectPaths, RpsError, get_logger
from rps.infer import Predictor

STATIC_DIR = Path(__file__).resolve().parent / "static"

# 中文类别展示名（仅用于界面展示，模型内部仍使用英文类别名）
CLASS_LABELS_ZH: dict[str, str] = {
    "paper": "布 (paper)",
    "rock": "石头 (rock)",
    "scissors": "剪刀 (scissors)",
}

# 允许安全读取的样图扩展名与文件名规则（防止路径穿越）
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAMPLE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class BundleCheckRecord:
    """启动时核对单个模型包的记录（用于 /health 透明展示）。"""

    model_name: str
    bundle_path: str
    status: str  # "ok" | "error"
    detail: str = ""
    snapshot_fingerprint: str = ""
    bundle_size_mb: float = 0.0
    total_params: int = 0
    best_val_metric: float = 0.0


def discover_latest_bundles(dataset_name: str, paths: ProjectPaths) -> dict[str, Path]:
    """扫描 runs/train/<dataset>/ 下包含 bundle.pt 的目录，每个模型取最新一份。"""
    train_root = paths.runs_dir / "train" / dataset_name
    if not train_root.is_dir():
        return {}

    latest: dict[str, tuple[str, Path]] = {}
    for run_dir in sorted(train_root.iterdir()):
        if not run_dir.is_dir():
            continue
        bundle_file = run_dir / "bundle.pt"
        if not bundle_file.is_file():
            continue
        # 运行目录命名约定：<时间戳>-<模型名>
        parts = run_dir.name.split("-", 2)
        model_name = parts[2] if len(parts) == 3 else run_dir.name
        # sorted() 升序遍历，后面的时间戳更新，直接覆盖即可
        latest[model_name] = (run_dir.name, bundle_file.resolve())

    return {name: info[1] for name, info in latest.items()}


def _open_uploaded_image(raw_bytes: bytes, filename: str) -> Image.Image:
    """把上传字节流校验并解码为 PIL.Image；空文件或损坏文件抛出 ValueError。"""
    if not raw_bytes:
        raise ValueError(f"上传文件 '{filename}' 为空")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()  # 强制解码像素，识别截断/伪装后缀的坏图
            return img.copy()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"无法将 '{filename}' 解析为有效图片: {exc}") from exc


def _prediction_to_dict(result: Any, *, model_name: str, bundle_path: str) -> dict[str, Any]:
    """将 PredictionResult 转成前端易用的 JSON 字典。"""
    return {
        "filename": result.path,
        "status": result.status,
        "model_name": model_name,
        "bundle_path": bundle_path,
        "predicted_class": result.predicted_class,
        "predicted_label_zh": CLASS_LABELS_ZH.get(result.predicted_class, result.predicted_class),
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "raw_mode": result.raw_mode,
        "raw_size": result.raw_size,
        "latency_ms": result.latency_ms,
        "error": result.error,
    }


def _model_meta(name: str, predictor: Predictor, bundle_path: Path) -> dict[str, Any]:
    """提取模型包的展示元数据。"""
    b = predictor.bundle
    total_params = sum(p.numel() for p in b.model.parameters())
    size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 3) if bundle_path.is_file() else 0.0
    return {
        "model_name": name,
        "dataset_name": b.dataset_name,
        "device": str(predictor.device),
        "image_size": b.preprocess.image_size,
        "in_channels": b.preprocess.in_channels,
        "class_names": list(b.class_names),
        "class_labels_zh": {c: CLASS_LABELS_ZH.get(c, c) for c in b.class_names},
        "total_params": total_params,
        "bundle_size_mb": size_mb,
        "best_val_metric": round(float(b.best_val_metric), 5),
        "best_epoch": int(b.meta.get("best_epoch", 0)),
        "snapshot_fingerprint": b.data_snapshot_fingerprint,
        "schema_version": int(b.format_version),
        "bundle_name": bundle_path.parent.name,
    }


def _load_predictors(
    *,
    dataset_name: str,
    bundle_paths: list[Path] | None,
    device: str,
    paths: ProjectPaths,
    logger: Any,
) -> tuple[dict[str, Predictor], dict[str, Path], list[BundleCheckRecord]]:
    """启动时加载并核对全部目标模型包。"""
    targets: dict[str, Path] = {}
    if bundle_paths:
        for bp in bundle_paths:
            resolved = Path(bp).resolve()
            # 未预先加载前先用目录名兜底，加载成功后改用模型包里的 model_name
            targets[resolved.parent.name] = resolved
    else:
        targets = discover_latest_bundles(dataset_name, paths)

    predictors: dict[str, Predictor] = {}
    resolved_paths: dict[str, Path] = {}
    checks: list[BundleCheckRecord] = []

    for label, bp in targets.items():
        try:
            pred = Predictor(bp, paths=paths, device=device)
            actual_name = pred.bundle.model_name
            predictors[actual_name] = pred
            resolved_paths[actual_name] = bp
            total_params = sum(p.numel() for p in pred.bundle.model.parameters())
            size_mb = round(bp.stat().st_size / (1024 * 1024), 3) if bp.is_file() else 0.0
            checks.append(
                BundleCheckRecord(
                    model_name=actual_name,
                    bundle_path=str(bp),
                    status="ok",
                    detail="模型包结构与类别表校验通过",
                    snapshot_fingerprint=pred.bundle.data_snapshot_fingerprint,
                    bundle_size_mb=size_mb,
                    total_params=total_params,
                    best_val_metric=round(float(pred.bundle.best_val_metric), 5),
                )
            )
            logger.info("Web 启动加载模型成功: %s (%s, 设备=%s)", actual_name, bp.name, pred.device)
        except (RpsError, OSError, RuntimeError, ValueError) as exc:
            checks.append(
                BundleCheckRecord(
                    model_name=label,
                    bundle_path=str(bp),
                    status="error",
                    detail=str(exc),
                )
            )
            logger.warning("Web 启动加载模型失败: %s (%s) -> %s", label, bp, exc)

    return predictors, resolved_paths, checks


def _pick_predictor(app: FastAPI, requested_model: str | None) -> tuple[str, Predictor, Path]:
    """选择本次请求要使用的模型；未指定时使用默认模型。"""
    predictors: dict[str, Predictor] = app.state.predictors
    resolved_paths: dict[str, Path] = app.state.bundle_paths
    if not predictors:
        raise HTTPException(
            status_code=503,
            detail="服务当前未加载任何可用模型包，请先运行 rps train 或通过 --bundle 指定模型包。",
        )
    if requested_model and requested_model.strip():
        name = requested_model.strip()
        if name not in predictors:
            raise HTTPException(
                status_code=404,
                detail=f"未找到模型 '{name}'，当前可用模型: {sorted(predictors.keys())}",
            )
        return name, predictors[name], resolved_paths[name]

    default_name = app.state.default_model
    return default_name, predictors[default_name], resolved_paths[default_name]


def _choose_default_model(predictors: dict[str, Predictor]) -> str:
    """优先选 SimpleCNN（又快又轻且当前测试集最优），否则取首个模型。"""
    if "SimpleCNN" in predictors:
        return "SimpleCNN"
    return next(iter(predictors), "")


def _list_local_samples(dataset_name: str, paths: ProjectPaths, per_class: int = 2) -> list[dict]:
    """如果本地存在 data/raw/<dataset>/，返回每类若干张真实样图供前端一键试玩。"""
    raw_dir = paths.data_dir / "raw" / dataset_name
    if not raw_dir.is_dir():
        return []

    items: list[dict[str, str]] = []
    for cls_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        cls_name = cls_dir.name
        if not _SAFE_NAME_RE.match(cls_name):
            continue
        files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in _SAMPLE_EXTS
        )
        # 挑开头和中间的帧，视觉差异更直观
        picked = files[:1] + (
            files[len(files) // 2 : len(files) // 2 + 1] if len(files) > 1 else []
        )
        for fp in picked[:per_class]:
            if _SAFE_NAME_RE.match(fp.name):
                items.append(
                    {
                        "class_name": cls_name,
                        "label_zh": CLASS_LABELS_ZH.get(cls_name, cls_name),
                        "filename": fp.name,
                        "url": f"/api/samples/{cls_name}/{fp.name}",
                    }
                )
    return items


def create_app(
    *,
    dataset_name: str = "rps",
    bundle_paths: list[str | Path] | None = None,
    device: str = "auto",
    paths: ProjectPaths | None = None,
) -> FastAPI:
    """创建并配置 FastAPI 应用实例（方便命令行启动与 TestClient 单元测试）。"""
    project_paths = paths or ProjectPaths.from_root()
    logger = get_logger("rps.web")
    explicit_bundles = [Path(p) for p in bundle_paths] if bundle_paths else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        predictors, resolved_paths, checks = _load_predictors(
            dataset_name=dataset_name,
            bundle_paths=explicit_bundles,
            device=device,
            paths=project_paths,
            logger=logger,
        )
        app.state.dataset_name = dataset_name
        app.state.paths = project_paths
        app.state.predictors = predictors
        app.state.bundle_paths = resolved_paths
        app.state.bundle_checks = checks
        app.state.default_model = _choose_default_model(predictors)
        yield

    app = FastAPI(
        title="rps-classifier 动态推理服务",
        description="基于 FastAPI 的石头剪刀布图像分类实时推理与模型对比服务（X21）",
        version="0.1.0",
        lifespan=lifespan,
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="前端页面文件不存在")
        return FileResponse(index_file)

    @app.get("/health")
    def health_check() -> JSONResponse:
        """健康检查接口：返回服务状态、设备、已加载模型及启动校验结果。"""
        predictors: dict[str, Predictor] = app.state.predictors
        checks: list[BundleCheckRecord] = app.state.bundle_checks
        loaded = sorted(predictors.keys())
        has_error = any(c.status != "ok" for c in checks)
        ok = len(loaded) > 0 and not has_error
        fingerprints = sorted({p.bundle.data_snapshot_fingerprint for p in predictors.values()})
        first_pred = next(iter(predictors.values()), None)
        payload = {
            "status": "ok" if ok else ("degraded" if loaded else "error"),
            "ready": len(loaded) > 0,
            "dataset_name": app.state.dataset_name,
            "device": str(first_pred.device) if first_pred else device,
            "default_model": app.state.default_model,
            "loaded_models": loaded,
            "snapshot_fingerprints": fingerprints,
            "snapshot_consistent": len(fingerprints) <= 1,
            "bundle_checks": [
                {
                    "model_name": c.model_name,
                    "bundle_path": c.bundle_path,
                    "status": c.status,
                    "detail": c.detail,
                    "snapshot_fingerprint": c.snapshot_fingerprint,
                    "bundle_size_mb": c.bundle_size_mb,
                    "total_params": c.total_params,
                    "best_val_metric": c.best_val_metric,
                }
                for c in checks
            ],
        }
        status_code = 200 if len(loaded) > 0 else 503
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        """返回全部已加载模型的元数据。"""
        predictors: dict[str, Predictor] = app.state.predictors
        resolved_paths: dict[str, Path] = app.state.bundle_paths
        models = [
            _model_meta(name, predictors[name], resolved_paths[name])
            for name in sorted(predictors.keys())
        ]
        return {
            "dataset_name": app.state.dataset_name,
            "default_model": app.state.default_model,
            "count": len(models),
            "models": models,
        }

    @app.get("/api/metrics")
    def get_metrics() -> JSONResponse:
        """动态读取 reports/<dataset>/compare_test.json 返回真实测试集评估指标。"""
        compare_path = app.state.paths.reports_dir / app.state.dataset_name / "compare_test.json"
        if not compare_path.is_file():
            return JSONResponse(
                status_code=404,
                content={"detail": f"尚未找到评估报告: {compare_path}"},
            )
        data = json.loads(compare_path.read_text(encoding="utf-8"))
        # 只保留前端需要展示的字段，避免暴露本机绝对磁盘路径
        cleaned_models = []
        for m in data.get("models", []):
            name = m.get("model_name", "")
            cm_file = app.state.paths.reports_dir / app.state.dataset_name / f"{name}_test_cm.png"
            cleaned_models.append(
                {
                    "model_name": name,
                    "accuracy": m.get("accuracy"),
                    "macro_f1": m.get("macro_f1"),
                    "best_val_metric": m.get("best_val_metric"),
                    "best_epoch": m.get("best_epoch"),
                    "total_params": m.get("total_params"),
                    "bundle_size_mb": m.get("bundle_size_mb"),
                    "avg_latency_ms": m.get("avg_latency_ms"),
                    "sample_count": m.get("sample_count"),
                    "device": m.get("device"),
                    "class_names": m.get("class_names", []),
                    "per_class": m.get("per_class", []),
                    "confusion_matrix": m.get("confusion_matrix", []),
                    "cm_image_url": f"/api/metrics/cm/{name}" if cm_file.is_file() else "",
                }
            )
        return JSONResponse(
            content={
                "dataset_name": data.get("dataset_name", app.state.dataset_name),
                "split": data.get("split", "test"),
                "snapshot_fingerprint": data.get("snapshot_fingerprint", ""),
                "models": cleaned_models,
            }
        )

    @app.get("/api/metrics/cm/{model_name}")
    def get_confusion_matrix_image(model_name: str) -> FileResponse:
        """返回指定模型的真实测试集混淆矩阵图（PNG）。"""
        if not _SAFE_NAME_RE.match(model_name):
            raise HTTPException(status_code=400, detail="非法的模型名称")
        cm_path = app.state.paths.reports_dir / app.state.dataset_name / f"{model_name}_test_cm.png"
        if not cm_path.is_file():
            raise HTTPException(status_code=404, detail=f"未找到 {model_name} 的混淆矩阵图片")
        return FileResponse(cm_path, media_type="image/png")

    @app.get("/api/samples")
    def get_samples() -> dict[str, Any]:
        """若本地有原始数据集目录，返回少量真实样图列表供前端一键测试。"""
        samples = _list_local_samples(app.state.dataset_name, app.state.paths)
        return {"dataset_name": app.state.dataset_name, "samples": samples}

    @app.get("/api/samples/{class_name}/{filename}")
    def get_sample_file(class_name: str, filename: str) -> FileResponse:
        """安全返回本地真实样图（严格校验名称，避免路径穿越）。"""
        if not _SAFE_NAME_RE.match(class_name) or not _SAFE_NAME_RE.match(filename):
            raise HTTPException(status_code=400, detail="非法的样图路径")
        raw_dir = (app.state.paths.data_dir / "raw" / app.state.dataset_name).resolve()
        target = (raw_dir / class_name / filename).resolve()
        if not target.is_relative_to(raw_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="样图不存在")
        if target.suffix.lower() not in _SAMPLE_EXTS:
            raise HTTPException(status_code=400, detail="不支持的文件类型")
        return FileResponse(target)

    @app.post("/predict")
    async def predict_single(
        file: UploadFile = File(..., description="待识别图片文件"),
        model: str | None = Form(default=None, description="可选：指定模型名称"),
    ) -> dict[str, Any]:
        """单张图片实时推理接口。"""
        model_name, predictor, bp = _pick_predictor(app, model)
        filename = file.filename or "upload.png"
        raw_bytes = await file.read()
        try:
            img = _open_uploaded_image(raw_bytes, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        res = predictor.predict_pil(img, source_name=filename)
        return _prediction_to_dict(res, model_name=model_name, bundle_path=bp.parent.name)

    @app.post("/predict/compare")
    async def predict_compare(
        file: UploadFile = File(..., description="待对比识别的同一张图片"),
    ) -> dict[str, Any]:
        """使用全部已加载模型同时推理同一张图片，实时对比类别、置信度与延迟。"""
        predictors: dict[str, Predictor] = app.state.predictors
        resolved_paths: dict[str, Path] = app.state.bundle_paths
        if not predictors:
            raise HTTPException(status_code=503, detail="服务当前未加载任何可用模型包")

        filename = file.filename or "upload.png"
        raw_bytes = await file.read()
        try:
            img = _open_uploaded_image(raw_bytes, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        results = []
        for name in sorted(predictors.keys()):
            res = predictors[name].predict_pil(img, source_name=filename)
            results.append(
                _prediction_to_dict(
                    res, model_name=name, bundle_path=resolved_paths[name].parent.name
                )
            )
        return {
            "filename": filename,
            "raw_mode": img.mode,
            "raw_size": f"{img.size[0]}x{img.size[1]}",
            "model_count": len(results),
            "results": results,
        }

    @app.post("/predict/batch")
    async def predict_batch(
        files: list[UploadFile] = File(..., description="多张待识别图片"),
        model: str | None = Form(default=None, description="可选：指定模型名称"),
    ) -> dict[str, Any]:
        """批量多图推理接口：坏图逐条标记 status='error'，绝不中断整批。"""
        if not files:
            raise HTTPException(status_code=400, detail="请至少上传一张图片")

        model_name, predictor, bp = _pick_predictor(app, model)
        results: list[dict[str, Any]] = []
        ok_count = 0
        error_count = 0

        for upload in files:
            filename = upload.filename or "upload.png"
            raw_bytes = await upload.read()
            try:
                img = _open_uploaded_image(raw_bytes, filename)
                res = predictor.predict_pil(img, source_name=filename)
                results.append(
                    _prediction_to_dict(res, model_name=model_name, bundle_path=bp.parent.name)
                )
                ok_count += 1
            except ValueError as exc:
                results.append(
                    {
                        "filename": filename,
                        "status": "error",
                        "model_name": model_name,
                        "bundle_path": bp.parent.name,
                        "predicted_class": "",
                        "predicted_label_zh": "",
                        "confidence": 0.0,
                        "probabilities": {},
                        "raw_mode": "",
                        "raw_size": "",
                        "latency_ms": 0.0,
                        "error": str(exc),
                    }
                )
                error_count += 1

        return {
            "model_name": model_name,
            "total": len(results),
            "ok": ok_count,
            "error": error_count,
            "results": results,
        }

    return app
