"""严格 YAML 与配置校验测试（M3）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from rps.common import ConfigError, ProjectPaths, load_strict_yaml
from rps.data import load_dataset_config
from rps.train import load_train_config


def test_unknown_key_reports_suggestion(synthetic_project: ProjectPaths) -> None:
    cfg_path = synthetic_project.train_configs_dir / "bad_typo.yaml"
    cfg_path.write_text(
        """
schema_version: 1
dataset_name: "toy"
model_name: "SimpleCNN"
image_size: 16
batch_siz: 4
epochs: 1
lr: 0.001
weight_decay: 0.0
patience: 2
seed: 42
num_workers: 0
device: "cpu"
augmentations: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_train_config(cfg_path)
    msg = str(exc_info.value)
    assert "bad_typo.yaml › batch_siz" in msg
    assert "batch_size" in msg


def test_duplicate_yaml_key_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "dup.yaml"
    p.write_text("schema_version: 1\nschema_version: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_strict_yaml(p, file_label="dup.yaml")
    assert "重复键" in str(exc_info.value)


def test_yaml11_yes_no_trap_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "trap.yaml"
    p.write_text("enabled: yes\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_strict_yaml(p, file_label="trap.yaml")
    assert "YAML 1.1" in str(exc_info.value)


def test_bool_is_not_accepted_as_int(synthetic_project: ProjectPaths) -> None:
    bad = synthetic_project.train_configs_dir / "bool_int.yaml"
    bad.write_text(
        """
schema_version: 1
dataset_name: "toy"
model_name: "SimpleCNN"
image_size: 16
batch_size: true
epochs: 1
lr: 0.001
weight_decay: 0.0
patience: 2
seed: 42
num_workers: 0
device: "cpu"
augmentations: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_train_config(bad)
    assert "batch_size" in str(exc_info.value)
    assert "类型错误" in str(exc_info.value)


def test_split_ratios_must_sum_to_one(synthetic_project: ProjectPaths) -> None:
    ds_yaml = synthetic_project.dataset_yaml_path("toy")
    text = ds_yaml.read_text(encoding="utf-8").replace("test: 0.2", "test: 0.5")
    ds_yaml.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_dataset_config("toy", synthetic_project)
    assert "split.ratios" in str(exc_info.value)
