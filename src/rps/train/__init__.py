"""rps.train：训练流程子包（包含配置、数据增强、训练循环与模型包导出）。"""

from rps.train.augment import AUGMENT_REGISTRY, build_train_transform
from rps.train.config import TrainConfig, load_train_config
from rps.train.runner import run_train

__all__ = [
    "AUGMENT_REGISTRY",
    "TrainConfig",
    "build_train_transform",
    "load_train_config",
    "run_train",
]
