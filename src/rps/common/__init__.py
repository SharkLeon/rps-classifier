"""rps.common：基础层公共工具（严禁导入任何业务包）。"""

from rps.common.errors import (
    BundleError,
    ConfigError,
    DataIntegrityError,
    InputValidationError,
    RpsError,
    SnapshotMismatchError,
)
from rps.common.logging_utils import attach_run_log, detach_run_log, get_logger
from rps.common.paths import ProjectPaths, find_project_root
from rps.common.registry import Registry
from rps.common.run_context import RunContext, read_git_status
from rps.common.schema import FieldRule, validate_mapping, validate_str_list
from rps.common.timing import StopWatch, now_utc_iso, stage_timer, timestamp_slug
from rps.common.yaml_io import compute_dict_fingerprint, dump_yaml, load_strict_yaml

__all__ = [
    "BundleError",
    "ConfigError",
    "DataIntegrityError",
    "FieldRule",
    "InputValidationError",
    "ProjectPaths",
    "Registry",
    "RpsError",
    "RunContext",
    "SnapshotMismatchError",
    "StopWatch",
    "attach_run_log",
    "compute_dict_fingerprint",
    "detach_run_log",
    "dump_yaml",
    "find_project_root",
    "get_logger",
    "load_strict_yaml",
    "now_utc_iso",
    "read_git_status",
    "stage_timer",
    "timestamp_slug",
    "validate_mapping",
    "validate_str_list",
]
