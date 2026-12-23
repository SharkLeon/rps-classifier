"""全项目统一异常定义（基础层）。

所有错误消息优先带上“文件 › 字段: 原因”上下文，禁止静默吞错。
"""


class RpsError(Exception):
    """项目基础异常类。"""


class ConfigError(RpsError):
    """配置文件缺失、YAML 语法陷阱或字段校验失败。"""

    def __init__(self, file_label: str, field_path: str, reason: str) -> None:
        self.file_label = file_label
        self.field_path = field_path
        self.reason = reason
        location = f"{file_label} › {field_path}" if field_path else file_label
        super().__init__(f"{location}: {reason}")


class DataIntegrityError(RpsError):
    """数据集扫描、检查或划分阶段发现阻断性错误（如组泄漏、无有效样本）。"""


class SnapshotMismatchError(RpsError):
    """数据快照不存在、文件被篡改或快照指纹不一致。"""


class BundleError(RpsError):
    """模型包缺失、损坏、格式版本不匹配或内容不完整。"""


class InputValidationError(RpsError):
    """推理输入路径无效、目录为空或图片不可用。"""
