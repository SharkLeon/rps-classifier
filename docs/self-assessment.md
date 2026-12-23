# 自评表：超绝哈气小组（rps-classifier）

> 说明：朱博文为组长，全部任务已划分为 A / B / C / D 四块供组员自选认领（详见 `docs/team.md`），当前“负责人”一列标为归属块及待选状态。表中所有验证命令均在项目根目录执行，使用 `uv run --no-sync` 以保留当前 `.venv` 中的 CUDA 版 `torch`。

---

## 基础模块（M1–M9，满分 60 分）

| 模块 | 负责人 | 自评分 | 当前状态 | 证据（文件路径） | 验证命令 | 预期输出 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **M1** 问题定义与架构设计（10） | 块 A（待选） | 10 | 已完成 | `docs/design.md`、`docs/architecture.md`、`docs/adr/0001-*.md`、`0002-*.md`、`0003-*.md` | 人工查阅上述文档并与 `src/rps/` 分层对照 | 含数据集与风险说明、主指标 `Macro-F1` 与朴素基线、四层架构图与依赖方向、3 条 ADR（含“哪里没抽象”） |
| **M2** 仓库骨架与分层（5） | 块 D（待选） | 5 | 已完成 | `pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore`、`README.md`、`src/rps/cli/__init__.py` | `uv run --no-sync rps list` | 列出已注册的数据组织形式、6 项检查、3 种划分器与 3 个模型 |
| **M3** 配置与校验（5） | 块 C（待选） | 5 | 已完成 | `src/rps/common/yaml_io.py`、`src/rps/common/schema.py`、`configs/datasets/rps/*.yaml`、`configs/models.yaml`、`configs/train/default.yaml`、`tests/unit/test_config_strict.py` | `uv run --no-sync pytest tests/unit/test_config_strict.py -q` | 5 passed（拦截拼错键并给出建议、重复键、YAML 1.1 `yes/no`、布尔充当整数、比例之和≠1） |
| **M4** 数据流水线（10） | 块 B（待选） | 10 | 已完成 | `src/rps/data/`、`data/processed/rps/`（`.gitignore` 忽略）、`tests/unit/test_data_pipeline.py` | `uv run --no-sync rps prepare rps` | 生成 `samples.csv`、`checks_report.json`、`issues.csv`、`split.csv`、`snapshot.json`，指纹 `19272658a901fb76...`，跨切分组/路径/哈希零泄漏 |
| **M5** 模型清单与训练（10） | 块 C（待选） | 10 | 已完成 | `configs/models.yaml`、`src/rps/models/`（`simple_cnn.py`、`resnet18.py`、`mobilenet_v2.py`）、`src/rps/train/`、`tests/unit/test_models_and_io.py` | `uv run --no-sync rps train --config configs/train/default.yaml --model SimpleCNN` | 在 `runs/train/rps/<时间>-SimpleCNN/` 下生成 `bundle.pt`、`run.yaml`、`curves.png` 等产物；3 个模型均已完成真实 GPU 训练 |
| **M6** 模型包与评估（5） | 块 D（待选） | 5 | 已完成 | `src/rps/model_io/bundle.py`、`src/rps/evaluate/evaluator.py`、`reports/rps/compare_test.{md,json}`、`reports/rps/*_test_cm.png` | `uv run --no-sync rps compare rps --split test` | 校验全部模型包快照指纹一致，输出 `Accuracy`、`Macro-F1`、参数量、模型包大小、单张耗时与混淆矩阵 |
| **M7** 推理入口（5） | 块 D（待选） | 5 | 已完成 | `src/rps/infer/predictor.py`、`tests/unit/test_e2e_smoke.py` | `uv run --no-sync rps predict --source data/raw/rps/paper/paper06-000.png --dataset rps --bundle runs/train/rps/20261222-171633-SimpleCNN/bundle.pt` | 输出 `predictions.csv`（路径、预测类别、置信度、原通道模式 `RGBA`）；混入坏图时逐张记录 error 不静默跳过 |
| **M8** 测试与质量门（5） | 块 A（待选） | 5 | 已完成 | `src/rps/quality_gate.py`、`tests/conftest.py`、`tests/unit/`、`tests/architecture/test_layering.py`、本文“破坏实验”章节 | `uv run --no-sync rps-gate` | 依次通过 `ruff check`、`ruff format --check`、`pytest`（23 passed，仅 16×16 合成小图，无需 GPU），末行输出 `[质量门通过] 全部检查项均为绿色！` |
| **M9** 团队协作（5） | 块 A（待选） | 5 | 已完成 | `docs/team.md`、`CONTRIBUTING.md`、GitHub 分段 `git log` 与 5 大里程碑标签 | `git log --oneline --decorate` | 按 `step-design` / `step-data` / `step-train` / `mid-review` / `final` 分段提交并打 tag，不含原始数据与模型权重 |

---

## 扩展项（纯工程路线，45 分池 / 封顶计 40 分）

| 编号 | 档位 | 负责人 | 当前状态 | 证据（文件路径） | 验证命令 | 预期输出 | 变更成本（A 类：从零设计规避课程问题） |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **X1** 数据侧按职责分层 | 5 | 块 B（待选） | 已完成 | `src/rps/data/` 下 7 个子包：`config/`、`layouts/`、`checks/`、`splits/`、`stats/`、`snapshot/`、`pipeline/` | `uv run --no-sync rps list` | 列出已注册的组织形式、6 项检查与 3 种划分器 | 新增一项检查：仅在 `data/checks/` 新增 1 个文件并登记到 `checks/__init__.py`（不改流水线、训练与 CLI） |
| **X2** 训练、评估、推理解耦 | 5 | 块 D（待选） | 已完成 | `src/rps/model_io/bundle.py`、`src/rps/model_io/preprocess.py`、`tests/architecture/test_layering.py` | `uv run --no-sync pytest tests/architecture/test_layering.py -k test_evaluate_and_infer_never_import_train -q` | 1 passed（`evaluate` / `infer` 均不导入 `train`；读图与预处理统一走 `model_io`） | 调整读图/RGBA→RGB 策略：只改 `src/rps/model_io/preprocess.py` 1 处（训练、评估、推理同步生效） |
| **X4** 每个数据集一份配置 | 5 | 块 C（待选） | 已完成 | `configs/datasets/rps/dataset.yaml`、`configs/datasets/rps/exclude.yaml`、`src/rps/data/config/loader.py` | `uv run --no-sync pytest tests/unit/test_config_strict.py -k test_split_ratios_must_sum_to_one -q` | 1 passed；每个数据集独立目录，带 `schema_version: 1` | 接入新数据集：只需新增 `configs/datasets/<新名字>/{dataset,exclude}.yaml` 2 个配置文件，0 行业务代码改动 |
| **X5** 运行记录、日志与计时统一 | 5 | 块 A（待选） | 已完成 | `src/rps/common/run_context.py`、`src/rps/common/logging_utils.py`、`src/rps/common/timing.py`、`tests/architecture/test_layering.py` | `uv run --no-sync pytest tests/architecture/test_layering.py -k "print or time" -q` | 2 passed；运行产物统一落在 `runs/<阶段>/<数据集>/<时间>-<模型>/` 并写入 `run.yaml` | 统一计时/日志规则：全项目只用 `common/timing.py` 1 个计时模块，禁止散落 `print()` 与 `time.time()`/`time.perf_counter()` |
| **X6** 训练配置系统 | 5 | 块 C（待选） | 已完成 | `configs/train/default.yaml`、`src/rps/train/config.py`、`src/rps/train/augment.py`、`src/rps/cli/__init__.py` | `uv run --no-sync rps train --config configs/train/default.yaml --help` | 展示 `--dataset / --model / --epochs / --batch-size / --lr / --image-size / --patience / --seed / --device` 命令行覆盖项；增强开关由 YAML 控制 | 调整训练超参/输入尺寸/数据增强开关：只改 `configs/train/*.yaml` 或命令行参数，不改模型清单和训练循环 |
| **X10** 分组划分与近似重复 | 5 | 块 B（待选） | 已完成 | `src/rps/data/splits/splitters.py`、`docs/adr/0002-prefix-group-split-and-rgba-policy.md`、`tests/unit/test_data_pipeline.py` | `uv run --no-sync pytest tests/unit/test_data_pipeline.py -q` | 测试通过；支持 `group_prefix`（`rsplit('-', 1)[0]`），跨切分组/路径/SHA-256 交集均为 `0` | —（B 类） |
| **X11** 问题样本进产物 | 5 | 块 B（待选） | 已完成 | `src/rps/data/checks/`、`src/rps/data/pipeline/prepare.py`、`data/processed/rps/issues.csv`、`checks_report.json` | `uv run --no-sync rps prepare rps` | 生成 `issues.csv` 与 `checks_report.json`，检查只报告不删原图，剔除走 `exclude.yaml` | —（B 类） |
| **X21** 推理服务与动态交互网页 | 5 | 块 D（待选） | 已完成 | `src/rps/web/app.py`、`src/rps/web/static/{index.html,styles.css,app.js}`、`src/rps/cli/__init__.py`、`tests/unit/test_web_api.py` | `uv run --no-sync pytest tests/unit/test_web_api.py -q` 或启动服务 `uv run --no-sync rps serve` | 2 passed；提供 `/health`、`/api/models`、`/api/metrics`、`/api/samples`、`/predict`、`/predict/compare`、`/predict/batch`；前端全程 `fetch` 实时交互（含摄像头拍照与三模型对比） |
| **X22** 架构测试 | 5 | 块 A（待选） | 已完成 | `tests/architecture/test_layering.py`（4 条 AST 规则，已全部做过破坏实验验证） | `uv run --no-sync pytest tests/architecture/test_layering.py -q` | 4 passed（详见下方“破坏实验”真实变红记录） | —（F 类） |

> 变更成本补充（模型侧，M5）：新增一个模型仅需在 `src/rps/models/zoo/` 新增 1 个模型文件、在 `zoo/__init__.py` 登记并在 `configs/models.yaml` 增加一段配置，训练/评估/推理流程代码 0 行改动。

---

## 破坏实验（M8 第四条 + X22 逐条变红验证）

以下实验均在真实仓库中**临时改坏代码/配置 → 运行检查确认真实变红（退出码 `1`）→ 立即还原 → 重跑 `rps-gate` 恢复全绿**，用于证明质量门与架构测试不是“假绿”。

| 编号 | 改坏了什么 | 哪条检查变红 | 真实报错关键输出 / 发现 | 还原后状态 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | 在 `src/rps/common/__init__.py` 末尾临时添加 `from rps import models` | `tests/architecture/test_layering.py::test_common_imports_no_business_packages` | **首次实验抓出真实假绿 bug**：`EXIT_CODE=0`（原 `_imported_rps_modules()` 未拼接 `from rps import <subpkg>` 的完整模块名）。修复 `tests/architecture/test_layering.py` 4 行后重跑，成功变红（`EXIT_CODE=1`）：`AssertionError: 基础层 ...src\rps\common\__init__.py 违反分层约束，导入了 rps.models` | 已还原并通过 `rps-gate`（`21 passed`） |
| **2** | 在 `src/rps/infer/__init__.py` 末尾临时添加 `import rps.train`（以及修复后复测 `from rps import train`） | `tests/architecture/test_layering.py::test_evaluate_and_infer_never_import_train` | 两次均变红（`EXIT_CODE=1`）：`AssertionError: ...src\rps\infer\__init__.py 违反 X2 约束，导入了 rps.train` | 已还原并通过 `rps-gate` |
| **3** | 在 `src/rps/infer/__init__.py` 末尾临时添加 `print('sabotage')` | `tests/architecture/test_layering.py::test_no_print_outside_entry_and_gate` | 变红（`EXIT_CODE=1`）：`AssertionError: 库代码 ...src\rps\infer\__init__.py 第 11 行禁止使用 print()，请改用 logger` | 已还原并通过 `rps-gate` |
| **4** | 在 `src/rps/infer/__init__.py` 末尾临时添加 `import time; _t = time.perf_counter()` | `tests/architecture/test_layering.py::test_no_raw_time_calls_outside_timing_module` | 变红（`EXIT_CODE=1`）：`AssertionError: 模块 ...src\rps\infer\__init__.py 第 12 行禁止直接调用 time.perf_counter()，请改用 rps.common 计时器` | 已还原并通过 `rps-gate` |
| **5** | 临时复制 `configs/train/default.yaml` 并把 `batch_size: 32` 改成 `batch_siz: 32`，执行 `rps train` | `rps` 启动严格配置校验（`M3`） | 退出码 `1`，stderr 输出：`_tmp_typo_check.yaml › batch_siz: 存在未知配置键 'batch_siz'（是不是想写 'batch_size'？）` | 临时文件已删除 |

还原全部临时改动后执行 `uv run --no-sync rps-gate`（Phase 3 验收时 21 passed；补齐 `X21` Web 服务与 `TestClient` 测试后复验）：
- `All checks passed!`（`ruff check`）
- `64 files already formatted`（`ruff format --check`）
- `23 passed, 3 warnings in 10.29s`（`pytest`，warnings 为 `sklearn` `FutureWarning` 与 `starlette.testclient` `httpx` 弃用提示）
- `[质量门通过] 全部检查项均为绿色！`（`GATE_EXIT_CODE=0`）

---

## 真实实验结果摘要（`rps` 数据集，GPU：RTX 4070 Laptop GPU）

- 数据快照指纹：`19272658a901fb76ee23926a17e12deb136f4dbc2f5543e9158d35a8e92de109`
- 切分统计（`group_prefix` 分组，零泄漏）：`train` 1,800 / `val` 360 / `test` 360（3 类均衡）
- 朴素基线（3 类均衡）：多数类 `Acc=0.3333 / Macro-F1=0.1667`；均匀随机 `Acc=0.3333 / Macro-F1=0.3333`
- 测试集横向对比（来源：`reports/rps/compare_test.md`）：

| 模型 | Accuracy | Macro-F1 | 参数量 | 模型包大小 (MB) | 单张耗时 (ms) | 最优训练轮次 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SimpleCNN** | 1.0000 | 1.0000 | 355,907 | 1.36 | 1.97 | 8 |
| **MobileNetV2** | 0.9833 | 0.9833 | 2,227,715 | 8.72 | 13.55 | 1 |
| **ResNet18** | 0.9528 | 0.9525 | 11,178,051 | 42.71 | 4.60 | 12 |

---

## 复用声明

| 来源 | 复用了什么 | 本组改了什么 |
| :--- | :--- | :--- |
| `torchvision.models` | `resnet18` 与 `mobilenet_v2` 网络结构及 ImageNet 预训练权重 | 替换最终分类头为 3 类输出，统一接入 `src/rps/models/` 注册表与 `configs/models.yaml` |
| `Laurence Moroney` RPS 数据集 (`rps.zip`) | 2,520 张 300×300 RGBA 合成手势图片 | 未修改原始图像；通过 `group_prefix` 按手模序列分组切分，RGBA 转 RGB 统一写在 `model_io/preprocess.py` |
| 课程工程化任务书与参考架构 | 四层分层、严格 YAML 校验、快照指纹、模型包契约与自评表格式 | 针对 `rps` 数据集从零实现简洁直白版代码与中文注释，并落地 `X1/X2/X4/X5/X6/X10/X11/X21/X22` |
