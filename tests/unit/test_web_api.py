"""FastAPI 动态推理服务接口测试（X21，使用 TestClient 与合成小图，无需 GPU）。"""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from rps.common import ProjectPaths
from rps.data import run_prepare
from rps.evaluate import run_compare
from rps.train import run_train
from rps.web import create_app


def _make_png_bytes(mode: str = "RGBA", size: tuple[int, int] = (24, 24)) -> bytes:
    color = (220, 40, 40, 255) if mode == "RGBA" else (220, 40, 40)
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_web_api_full_flow(synthetic_project: ProjectPaths) -> None:
    # 准备合成数据集、训练 1 轮 SimpleCNN 并产出测试集对比报告
    run_prepare("toy", paths=synthetic_project)
    train_res = run_train(
        synthetic_project.train_configs_dir / "toy.yaml",
        paths=synthetic_project,
        pretrained_override=False,
    )
    bundle_path = Path(train_res["bundle_path"])
    run_compare(
        "toy", bundle_paths=[bundle_path], split="test", device="cpu", paths=synthetic_project
    )

    app = create_app(
        dataset_name="toy",
        bundle_paths=[bundle_path],
        device="cpu",
        paths=synthetic_project,
    )

    with TestClient(app) as client:
        # 1. 动态首页与静态资源
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "石头剪刀布实时推理工作台" in r_home.text
        assert client.get("/static/app.js").status_code == 200

        # 2. 健康检查与启动模型包核对
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["ready"] is True
        assert h["loaded_models"] == ["SimpleCNN"]
        assert h["snapshot_consistent"] is True
        assert h["bundle_checks"][0]["status"] == "ok"

        # 3. 模型清单
        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        assert r_models.json()["count"] == 1
        assert r_models.json()["models"][0]["model_name"] == "SimpleCNN"

        # 4. 单张推理（正常 RGBA 图）
        good_png = _make_png_bytes("RGBA")
        r_pred = client.post(
            "/predict",
            files={"file": ("sample_rgba.png", good_png, "image/png")},
            data={"model": "SimpleCNN"},
        )
        assert r_pred.status_code == 200
        p = r_pred.json()
        assert p["status"] == "ok"
        assert p["model_name"] == "SimpleCNN"
        assert p["raw_mode"] == "RGBA"
        assert abs(sum(p["probabilities"].values()) - 1.0) < 1e-3

        # 5. 坏图返回 400；未知模型返回 404
        r_bad = client.post(
            "/predict",
            files={"file": ("broken.png", b"not-an-image", "image/png")},
        )
        assert r_bad.status_code == 400

        r_missing = client.post(
            "/predict",
            files={"file": ("ok.png", good_png, "image/png")},
            data={"model": "NoSuchModel"},
        )
        assert r_missing.status_code == 404

        # 6. 同图对比接口
        r_cmp = client.post(
            "/predict/compare",
            files={"file": ("cmp.png", good_png, "image/png")},
        )
        assert r_cmp.status_code == 200
        assert r_cmp.json()["model_count"] == 1
        assert r_cmp.json()["results"][0]["status"] == "ok"

        # 7. 批量推理（1 张正常 + 1 张损坏 -> 单条标错不中断整批）
        r_batch = client.post(
            "/predict/batch",
            files=[
                ("files", ("good.png", good_png, "image/png")),
                ("files", ("bad.png", b"corrupt-bytes", "image/png")),
            ],
        )
        assert r_batch.status_code == 200
        b = r_batch.json()
        assert b["total"] == 2
        assert b["ok"] == 1
        assert b["error"] == 1
        by_name = {item["filename"]: item["status"] for item in b["results"]}
        assert by_name == {"good.png": "ok", "bad.png": "error"}

        # 8. 动态评估指标与混淆矩阵图
        r_metrics = client.get("/api/metrics")
        assert r_metrics.status_code == 200
        m_data = r_metrics.json()
        assert m_data["models"][0]["model_name"] == "SimpleCNN"
        cm_url = m_data["models"][0]["cm_image_url"]
        assert cm_url
        r_cm = client.get(cm_url)
        assert r_cm.status_code == 200
        assert r_cm.headers["content-type"] == "image/png"

        # 9. 本地真实样图列表与读取
        r_samples = client.get("/api/samples")
        assert r_samples.status_code == 200
        samples = r_samples.json()["samples"]
        assert len(samples) >= 1
        assert client.get(samples[0]["url"]).status_code == 200

        # 10. 非法样图/模型路径拦截（防路径穿越）
        assert client.get("/api/metrics/cm/..%2F..%2Fsecret").status_code in (400, 404)
        assert client.get("/api/samples/..%2Fetc/passwd").status_code in (400, 404)


def test_health_reports_broken_bundle(synthetic_project: ProjectPaths, tmp_path: Path) -> None:
    broken = tmp_path / "broken_run" / "bundle.pt"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_bytes(b"corrupted-checkpoint")

    app = create_app(
        dataset_name="toy",
        bundle_paths=[broken],
        device="cpu",
        paths=synthetic_project,
    )
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 503
        data = r_health.json()
        assert data["status"] == "error"
        assert data["ready"] is False
        assert data["bundle_checks"][0]["status"] == "error"
