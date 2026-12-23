"""统一日志工具（基础层）。

约定：除入口层 rps.cli 允许向终端打印格式化展示外，
其余所有业务代码禁止使用 print()，统一使用本模块的 logger。
"""

from __future__ import annotations

import logging
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "rps") -> logging.Logger:
    """获取带有标准控制台输出的 logger（避免重复添加 handler）。"""
    logger = logging.getLogger(name)
    if not logger.handlers and name == "rps":
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def attach_run_log(log_file: Path, logger_name: str = "rps") -> logging.FileHandler:
    """将日志同步写入当前运行目录下的日志文件（X5）。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = get_logger(logger_name)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    logger.addHandler(file_handler)
    return file_handler


def detach_run_log(handler: logging.Handler, logger_name: str = "rps") -> None:
    """运行结束时安全移除并关闭文件日志 handler。"""
    logger = get_logger(logger_name)
    logger.removeHandler(handler)
    handler.close()
