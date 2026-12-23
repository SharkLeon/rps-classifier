"""rps.evaluate：评估与对比流程子包（严格不导入 rps.train）。"""

from rps.evaluate.evaluator import run_compare, run_evaluate

__all__ = [
    "run_compare",
    "run_evaluate",
]
