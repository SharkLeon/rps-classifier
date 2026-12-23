# 团队成员与四块可选分工方案（M9）

> **说明**：**朱博文为本组组长**，刘槟志、黄家浩、李卓奇为组员（GitHub 仓库托管在刘槟志账号 `SharkLeon/rps-classifier` 下）。
> 为方便组内按各自擅长方向自由认领，现将全部 **9 个基础模块（M1–M9，共 60 分）** 与 **9 个选定扩展项（X1/X2/X4/X5/X6/X10/X11/X21/X22，共 45 分池 / 封顶计 40 分）** 拆分为职责边界清晰的 **A / B / C / D 四块**，待 4 位同学认领确认后再回填姓名。

---

## 一、小组成员名单（组长：朱博文）

| 序号 | 姓名 | 角色 | 认领方向块 | 备注 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **朱博文** | **组长** | 待选（A / B / C / D 四选一） | 统筹项目进度与答辩串场 |
| 2 | **刘槟志** | 组员 | 待选（A / B / C / D 四选一） | 仓库托管账号：`SharkLeon` |
| 3 | **黄家浩** | 组员 | 待选（A / B / C / D 四选一） | — |
| 4 | **李卓奇** | 组员 | 待选（A / B / C / D 四选一） | — |

---

## 二、四块可选认领清单（合计 60 基础分 + 45 扩展池）

### 模块块 A：架构设计、质量门禁与工程协作（合计 30 分）
- **基础模块（20 分）**：
  - **M1 · 问题定义与架构设计（10 分）**：问题定义、数据集风险与基线分析、四层向下依赖架构图、3 条 ADR（含“哪里没抽象”）。
  - **M8 · 测试与质量门（5 分）**：`rps-gate` 一键门禁（`ruff check` + `ruff format --check` + 23 项 `pytest`）与 5 次破坏实验。
  - **M9 · 团队协作（5 分）**：成员分工规范、`CONTRIBUTING.md`、5 阶段 Git 提交与里程碑标签（`step-design` ~ `final`）。
- **扩展项（10 分）**：
  - **X5 · 运行记录、日志与计时统一（5 分）**：统一输出目录 `runs/<阶段>/<数据集>/<时间>-<模型>/`、`run.yaml`、中文日志与 `common/timing.py`。
  - **X22 · 自动化架构测试（5 分）**：`tests/architecture/test_layering.py` 4 条 AST 规则自动拦截跨层依赖、散落 `print()` 与手写计时，并完成变红实验（抓出假绿 Bug）。
- **对应文件**：`docs/{design,architecture,team,self-assessment}.md`、`docs/adr/`、`CONTRIBUTING.md`、`src/rps/common/{run_context,logging_utils,timing,paths,errors,registry}.py`、`src/rps/quality_gate.py`、`tests/architecture/test_layering.py`。

### 模块块 B：数据流水线、防泄漏切分与样本质检（合计 25 分）
- **基础模块（10 分）**：
  - **M4 · 数据流水线（10 分）**：全量扫描 2,520 张图片、数据集体检汇总、`samples.csv` / `split.csv` / `snapshot.json`（SHA-256 指纹锁定）生成。
- **扩展项（15 分）**：
  - **X1 · 数据侧按职责分层（5 分）**：`src/rps/data/` 细分为 7 个职责子包（`config/`、`layouts/`、`checks/`、`splits/`、`stats/`、`snapshot/`、`pipeline/`），仅通过公开接口互调。
  - **X10 · 分组划分与近似重复（5 分）**：识别 21 组连续手模序列，实现 `group_prefix`（`rsplit('-', 1)[0]`）分组划分，验证跨切分组/路径/MD5 零泄漏（配套 ADR-0002）。
  - **X11 · 问题样本进产物（5 分）**：检查只报告不删原图，输出全量 `issues.csv` 与 `checks_report.json` 并附处理建议，剔除统一走 `exclude.yaml`。
- **对应文件**：`src/rps/data/` 全部 7 个子包、`docs/adr/0002-prefix-group-split-and-rgba-policy.md`、`tests/unit/test_data_pipeline.py`。

### 模块块 C：配置校验体系与三模型训练实验（合计 25 分）
- **基础模块（15 分）**：
  - **M3 · 配置与校验（5 分）**：严格 YAML 读取与 Schema 校验（拦截未知键并给出拼写建议、拦截重复键、拦截 YAML 1.1 `yes/no` 隐式布尔与布尔充当整数、拦截切分比例和≠1）。
  - **M5 · 模型清单与训练（10 分）**：统一注册 `SimpleCNN`、`ResNet18`、`MobileNetV2` 三个经典模型并完成 CUDA GPU 训练（`curves.png`、早停、`SimpleCNN` 测试集 `100%`）。
- **扩展项（10 分）**：
  - **X4 · 每个数据集一份配置（5 分）**：`configs/datasets/rps/` 独立存放 `dataset.yaml` 与 `exclude.yaml`（带 `schema_version: 1`），新增数据集 0 行代码改动。
  - **X6 · 训练配置系统（5 分）**：`configs/train/default.yaml` 统一管理超参、输入尺寸与数据增强开关，读取即校验，支持 CLI 参数动态覆盖。
- **对应文件**：`configs/`、`src/rps/common/{yaml_io,schema}.py`、`src/rps/models/`、`src/rps/train/`、`tests/unit/test_config_strict.py`、`tests/unit/test_models_and_io.py`。

### 模块块 D：统一入口、模型包解耦与 FastAPI 网页服务（合计 25 分）
- **基础模块（15 分）**：
  - **M2 · 仓库骨架与分层（5 分）**：`pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore` 根锚定忽略规则与 `rps` 统一命令行入口。
  - **M6 · 模型包与评估（5 分）**：结构化 `bundle.pt` 封装、快照指纹强校验、测试集评估与三模型横向对比报告（`compare_test.{md,json}` 与混淆矩阵 PNG）。
  - **M7 · 推理入口（5 分）**：单图与目录批量推理，逐张记录原通道模式 `RGBA` 与异常文件 `error`（不静默跳过），导出 `predictions.csv`。
- **扩展项（10 分）**：
  - **X2 · 训练、评估、推理解耦（5 分）**：抽离 `src/rps/model_io/`（`bundle.py` + `preprocess.py`），确保 `evaluate`/`infer`/`web` 不导入 `train`，全链路统一 `RGBA→RGB` 预处理。
  - **X21 · 推理服务与动态交互网页（5 分）**：FastAPI 动态后端（`/health`、`/api/models`、`/api/metrics`、`/api/samples`、`/predict`、`/predict/compare`、`/predict/batch`）+ 原生 JS `fetch` 三页签交互工作台 + `TestClient` 测试。
- **对应文件**：`src/rps/cli/`、`src/rps/model_io/`、`src/rps/evaluate/`、`src/rps/infer/`、`src/rps/web/`、`reports/rps/`、`tests/unit/test_{e2e_smoke,web_api}.py`。

---

## 三、模块与扩展项认领状态总览（待选）

| 编号 | 名称 | 归属块 | 分值 | 当前状态 | 认领人 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **M1** | 问题定义与架构设计 | A | 10 | 已完成 | 待认领 |
| **M8** | 测试与质量门 | A | 5 | 已完成 | 待认领 |
| **M9** | 团队协作 | A | 5 | 已建里程碑（待回填认领表） | 待认领 |
| **X5** | 运行记录、日志与计时统一 | A | 5 | 已完成 | 待认领 |
| **X22** | 架构测试 | A | 5 | 已完成 | 待认领 |
| **M4** | 数据流水线 | B | 10 | 已完成 | 待认领 |
| **X1** | 数据侧按职责分层 | B | 5 | 已完成 | 待认领 |
| **X10** | 分组划分与近似重复 | B | 5 | 已完成 | 待认领 |
| **X11** | 问题样本进产物 | B | 5 | 已完成 | 待认领 |
| **M3** | 配置与校验 | C | 5 | 已完成 | 待认领 |
| **M5** | 模型清单与训练 | C | 10 | 已完成 | 待认领 |
| **X4** | 每个数据集一份配置 | C | 5 | 已完成 | 待认领 |
| **X6** | 训练配置系统 | C | 5 | 已完成 | 待认领 |
| **M2** | 仓库骨架与分层 | D | 5 | 已完成 | 待认领 |
| **M6** | 模型包与评估 | D | 5 | 已完成 | 待认领 |
| **M7** | 推理入口 | D | 5 | 已完成 | 待认领 |
| **X2** | 训练、评估、推理解耦 | D | 5 | 已完成 | 待认领 |
| **X21** | 推理服务与简单网页 | D | 5 | 已完成 | 待认领 |

---

## 四、里程碑标签规划

| 标签 | 对应节点 |
| :--- | :--- |
| `step-design` | 阶段一完成（仓库、`uv` 环境、设计文档与 ADR） |
| `step-data` | 数据流水线（M4 + X1 + X10 + X11）跑通 |
| `step-train` | 三模型训练、模型包评估与推理（M5–M7 + X2 + X6）跑通 |
| `mid-review` | 中期复核与架构测试（X22 + 破坏实验） |
| `final` | Web 演示（X21）、自评表、文档与最终红线检查全部完成 |
