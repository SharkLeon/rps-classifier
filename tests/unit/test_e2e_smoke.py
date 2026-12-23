"""端到端冒烟测试：在 16x16 合成小图上跑通 prepare -> train -> evaluate -> predict（M8）。"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from rps.common import ProjectPaths, SnapshotMismatchError
from rps.data import run_prepare
from rps.evaluate import run_evaluate
from rps.infer import run_predict
from rps.train import run_train


def test_end_to_end_smoke_pipeline(synthetic_project: ProjectPaths, tmp_path: Path) -> None:
    # 1. prepare
    prep = run_prepare("toy", paths=synthetic_project)
    assert prep["total_samples"] == 18

    # 2. train 1 epoch (CPU, SimpleCNN)
    train_res = run_train(
        synthetic_project.train_configs_dir / "toy.yaml",
        paths=synthetic_project,
        pretrained_override=False,
    )
    bundle_path = Path(train_res["bundle_path"])
    assert bundle_path.is_file()
    assert (Path(train_res["run_dir"]) / "curves.png").is_file()
    assert (Path(train_res["run_dir"]) / "run.yaml").is_file()

    # 3. evaluate
    eval_res = run_evaluate(
        "toy", bundle_path=bundle_path, split="test", device="cpu", paths=synthetic_project
    )
    assert 0.0 <= eval_res["accuracy"] <= 1.0
    assert 0.0 <= eval_res["macro_f1"] <= 1.0
    assert (Path(eval_res["run_dir"]) / "eval_report.md").is_file()
    assert (Path(eval_res["run_dir"]) / "confusion_matrix.png").is_file()

    # 4. predict（混合正常 RGBA 图与一张损坏文件）
    infer_dir = tmp_path / "infer_inputs"
    infer_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (24, 24), (200, 40, 40, 255)).save(infer_dir / "ok_rgba.png", format="PNG")
    (infer_dir / "corrupt.png").write_bytes(b"corrupted-bytes")

    pred_res = run_predict(
        infer_dir,
        dataset_name="toy",
        bundle_path=bundle_path,
        device="cpu",
        paths=synthetic_project,
    )
    assert pred_res["total"] == 2
    assert pred_res["ok"] == 1
    assert pred_res["error"] == 1

    with Path(pred_res["output_csv"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    statuses = {Path(r["path"]).name: r["status"] for r in rows}
    assert statuses == {"ok_rgba.png": "ok", "corrupt.png": "error"}

    # 5. 篡改任意一张测试图后，evaluate 必须直接拒绝继续
    split_csv = synthetic_project.processed_dir("toy") / "split.csv"
    with split_csv.open("r", encoding="utf-8") as f:
        test_row = next(r for r in csv.DictReader(f) if r["split"] == "test")
    tamper_target = synthetic_project.resolve("data/raw/toy") / test_row["path"]
    Image.new("RGBA", (16, 16), (0, 0, 0, 255)).save(tamper_target, format="PNG")

    with pytest.raises(SnapshotMismatchError):
        run_evaluate(
            "toy", bundle_path=bundle_path, split="test", device="cpu", paths=synthetic_project
        )
