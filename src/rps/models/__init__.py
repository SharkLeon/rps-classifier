"""rps.models：模型清单、注册表与懒加载构建器（能力层）。"""

from rps.models.catalog import (
    MODEL_REGISTRY,
    ModelSpec,
    build_model,
    count_parameters,
    get_model_spec,
    load_models_config,
)

__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "build_model",
    "count_parameters",
    "get_model_spec",
    "load_models_config",
]
