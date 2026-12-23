"""rps.infer：推理流程子包（严格不导入 rps.train）。"""

from rps.infer.predictor import PredictionResult, Predictor, run_predict

__all__ = [
    "PredictionResult",
    "Predictor",
    "run_predict",
]
