# 团队成员与项目模块规划（M9）

> **说明**：已完成全组 4 名成员的模块与扩展项分工定稿（总计 M1–M9 共 60 分 + 9 项 X 扩展 45 分池 / 封顶 40 分），每人均对应明确的代码目录、单元测试与答辩讲解模块。

---

## 一、小组成员分工明细

| 序号 | 姓名 | 角色定位 | 负责基础模块 | 负责扩展项 | 分值合计 | 核心负责路径与验收要点 |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | **刘槟志** | 组长（架构与质量统筹） | **M1**（10）、**M8**（5）、**M9**（5） | **X5**（5）、**X22**（5） | 30 | `docs/`、`src/rps/common/{run_context,logging_utils,timing,paths,errors,registry}.py`、`src/rps/quality_gate.py`、`tests/architecture/`、GitHub 里程碑管理（`SharkLeon`） |
| 2 | **朱博文** | 组员（数据流水线工程） | **M4**（10） | **X1**（5）、**X10**（5）、**X11**（5） | 25 | `src/rps/data/` 7 个职责子包、`group_prefix` 零泄漏分组划分、`issues.csv` 与快照指纹、`tests/unit/test_data_pipeline.py` |
| 3 | **黄家浩** | 组员（配置与模型训练） | **M3**（5）、**M5**（10） | **X4**（5）、**X6**（5） | 25 | `configs/`、`src/rps/common/{yaml_io,schema}.py`、`src/rps/models/`、`src/rps/train/`、`tests/unit/test_{config_strict,models_and_io}.py` |
| 4 | **李卓奇** | 组员（入口、评估与 Web） | **M2**（5）、**M6**（5）、**M7**（5） | **X2**（5）、**X21**（5） | 25 | `src/rps/cli/`、`src/rps/model_io/`、`src/rps/evaluate/`、`src/rps/infer/`、`src/rps/web/`、`reports/rps/`、`tests/unit/test_{e2e_smoke,web_api}.py` |

---

## 二、项目整体基础模块清单（M1–M9，共 60 分）

| 模块 | 名称 | 负责人 | 分值 | 当前状态 |
| :--- | :--- | :--- | :---: | :--- |
| **M1** | 问题定义与架构设计 | 刘槟志 | 10 | 已完成（`docs/design.md`、`docs/architecture.md`、`docs/adr/`） |
| **M2** | 仓库骨架与分层 | 李卓奇 | 5 | 已完成（`pyproject.toml`、`uv.lock`、`src/rps/cli/`） |
| **M3** | 配置与校验 | 黄家浩 | 5 | 已完成（`yaml_io.py`、`schema.py` 与严格校验单测） |
| **M4** | 数据流水线 | 朱博文 | 10 | 已完成（`src/rps/data/` 全量体检、切分与快照指纹） |
| **M5** | 模型清单与训练 | 黄家浩 | 10 | 已完成（SimpleCNN / ResNet18 / MobileNetV2 真实 GPU 训练） |
| **M6** | 模型包与评估 | 李卓奇 | 5 | 已完成（`model_io/bundle.py`、`evaluate/` 与 `reports/rps/`） |
| **M7** | 推理入口 | 李卓奇 | 5 | 已完成（`infer/predictor.py` 与 `predictions.csv`） |
| **M8** | 测试与质量门 | 刘槟志 | 5 | 已完成（`rps-gate` 23 passed + 5 次破坏实验） |
| **M9** | 团队协作 | 刘槟志 | 5 | 已完成（5 阶段 Git 提交、里程碑标签与团队分工定稿） |

---

## 三、项目选定扩展项清单（纯工程路线，45 分池 / 封顶计 40 分）

| 编号 | 名称 | 负责人 | 计划档位 | 目标分值 | 核心验收要点 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **X1** | 数据侧按职责分层 | 朱博文 | 第一档 | 5 | `src/rps/data/` 拆分为 7 个职责子包，只通过公开接口互调 |
| **X2** | 训练、评估、推理解耦 | 李卓奇 | 第一档 | 5 | 抽离 `rps.model_io`，`evaluate`/`infer` 不导入 `train`，统一读图与 RGBA→RGB |
| **X4** | 每个数据集一份配置 | 黄家浩 | 第一档 | 5 | `configs/datasets/rps/` 独立放置 `dataset.yaml` 与 `exclude.yaml`，带格式版本号 |
| **X5** | 运行记录、日志与计时统一 | 刘槟志 | 第一档 | 5 | 统一 `runs/<阶段>/<数据集>/<时间>-<模型>/`、`run.yaml` 与单一计时工具 |
| **X6** | 训练配置系统 | 黄家浩 | 第一档 | 5 | 训练参数写进 `configs/train/*.yaml`，读取即校验，命令行可覆盖；支持增强配置开关 |
| **X10** | 分组划分与近似重复 | 朱博文 | 第一档 | 5 | 内置按手模前缀分组划分（`group_prefix`）与组泄漏检查，配套 ADR-0002 |
| **X11** | 问题样本进产物 | 朱博文 | 第一档 | 5 | 输出全量 `issues.csv` 与按检查项分类的检查汇总，附建议处理方式 |
| **X21** | 推理服务与简单网页 | 李卓奇 | 第一档 | 5 | FastAPI 提供单张/对比/批量/健康检查接口 + 动态交互网页 + `TestClient` 测试 |
| **X22** | 架构测试 | 刘槟志 | 第一档 | 5 | `tests/architecture/` 自动检查依赖方向、禁止库代码 `print` 与手写计时，并做变红实验 |

---

## 四、里程碑标签规划

| 标签 | 对应节点 |
| :--- | :--- |
| `step-design` | 阶段一完成（仓库、`uv` 环境、设计文档与 ADR） |
| `step-data` | 数据流水线（M4 + X1 + X10 + X11）跑通 |
| `step-train` | 三模型训练、模型包评估与推理（M5–M7 + X2 + X6）跑通 |
| `mid-review` | 中期复核与架构测试（X22 + 破坏实验） |
| `final` | Web 演示（X21）、自评表、文档与最终红线检查全部完成 |