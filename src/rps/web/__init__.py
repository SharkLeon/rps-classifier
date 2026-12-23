"""入口层：基于 FastAPI 的动态推理服务与 Web 工作台（X21）。"""

from rps.web.app import create_app, discover_latest_bundles

__all__ = [
    "create_app",
    "discover_latest_bundles",
]
