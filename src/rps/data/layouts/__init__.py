"""rps.data.layouts：数据组织形式子包（支持 class_dir / manifest_csv / filename_prefix）。"""

# 导入具体扫描器以触发注册
from rps.data.layouts import class_dir as _class_dir  # noqa: F401
from rps.data.layouts import filename_prefix as _filename_prefix  # noqa: F401
from rps.data.layouts import manifest_csv as _manifest_csv  # noqa: F401
from rps.data.layouts.base import LAYOUT_REGISTRY, SampleRecord, parse_group_id, scan_dataset

__all__ = [
    "LAYOUT_REGISTRY",
    "SampleRecord",
    "parse_group_id",
    "scan_dataset",
]
