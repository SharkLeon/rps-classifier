"""项目路径解析工具（基础层）。

所有默认目录从项目根目录推算，不在业务代码中写死绝对路径；
测试时可通过传入自定义的 project_root 将全部读写隔离到临时目录。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """从当前文件或指定路径向上查找包含 pyproject.toml 的项目根目录。"""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """集中管理常用目录路径。"""

    root: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> ProjectPaths:
        base = Path(root).resolve() if root is not None else find_project_root()
        return cls(root=base)

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def models_config_path(self) -> Path:
        return self.configs_dir / "models.yaml"

    @property
    def train_configs_dir(self) -> Path:
        return self.configs_dir / "train"

    def dataset_config_dir(self, dataset_name: str) -> Path:
        return self.configs_dir / "datasets" / dataset_name

    def dataset_yaml_path(self, dataset_name: str) -> Path:
        return self.dataset_config_dir(dataset_name) / "dataset.yaml"

    def exclude_yaml_path(self, dataset_name: str) -> Path:
        return self.dataset_config_dir(dataset_name) / "exclude.yaml"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    def processed_dir(self, dataset_name: str) -> Path:
        return self.data_dir / "processed" / dataset_name

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def resolve(self, raw_path: str | Path) -> Path:
        """将配置中的相对路径按项目根目录解析为绝对路径。"""
        p = Path(raw_path)
        return p if p.is_absolute() else (self.root / p).resolve()
