# 协作与开发约定（CONTRIBUTING）

本文档写给项目组员及辅助编程工具，说明仓库的分层红线、命名约定、常见扩展操作、完成定义（DoD）以及 Git 分支流程。

---

## 一、必须遵守的分层规则

依赖方向只能**自上而下**：

```text
入口层 (rps.cli / rps.web)
  ↓
流程层 (rps.train / rps.evaluate / rps.infer)
  ↓
能力层 (rps.data / rps.models / rps.model_io)
  ↓
基础层 (rps.common)
```

1. `rps.common` **绝不**导入任何其他业务包。
2. `rps.evaluate` 与 `rps.infer` **绝不**导入 `rps.train`；共享读写和预处理统一放进 `rps.model_io`。
3. 除 `rps.cli` 终端展示外，其余库代码禁止使用 `print()`，统一走 `rps.common` 的日志工具。
4. 禁止在业务模块中散落手写 `time.time()`，统一使用 `rps.common` 的计时器。
5. 原始数据（`/data/`）、运行输出（`/runs/`）、日志（`/logs/`）与模型权重（`*.pt/*.pth`）**严禁提交进 Git**。

---

## 二、命名与配置约定

- **包与模块名**：小写蛇形命名（`snake_case`），类名使用 `PascalCase`，常量使用 `UPPER_SNAKE_CASE`。
- **同一个事实只写一处**：数据集路径、类别表、学习率、批大小等只能出现在 `configs/` 下的 YAML 中，禁止硬编码进 `.py` 源码。
- **代码可读性优先**：本项目面向实训教学与团队维护，代码尽量直白、函数职责单一，关键逻辑附简短中文注释，不套无必要的高级设计模式。
- **禁止静默兜底**：拼错 YAML 键、类型不对、快照指纹不匹配或图片损坏时必须明确报错（格式：`文件 › 字段: 原因`），禁止悄悄忽略。

---

## 三、怎么新增一个模型 / 检查项 / 数据集（阶段二落地后生效）

### 1. 新增一个模型
1. 在 `src/rps/models/zoo/` 下新增一个 `.py` 文件，实现模型构建函数并注册到模型注册表。
2. 在 `configs/models.yaml` 中新增对应条目（启用状态、输入通道、默认推荐尺寸与说明）。
3. **不要修改** `train/`、`evaluate/`、`infer/` 的调用代码。
4. 在 `tests/unit/` 补充 16×16 合成小图前向形状测试，运行质量门确认全绿。

### 2. 新增一项数据检查
1. 在 `src/rps/data/checks/` 下新增检查文件，声明检查名并注册到检查注册表。
2. 在 `configs/datasets/rps/dataset.yaml` 中启用该检查项及参数。
3. 遵守“**检查只报告、不删图**”原则，有问题时返回统一发现记录供报告和 `issues.csv` 汇总。
4. 用合成异常小图编写对应单元测试并运行质量门。

### 3. 新增一个数据集
1. 在 `configs/datasets/<数据集名>/` 下创建 `dataset.yaml`（含格式版本号、根目录、类别表、通道、组织形式、划分方式与检查项）和 `exclude.yaml`。
2. 确保原始数据解压到 `/data/raw/<数据集名>/` 且被 `.gitignore` 忽略。
3. 在 `README.md` 记录数据集来源与原始压缩包 SHA-256。

---

## 四、完成的定义（Definition of Done）

任何改动合并到 `main` 前必须同时满足：
1. 代码位于正确分层，无循环导入、无残留 TODO / 死代码 / 注释掉的大段旧代码。
2. 有对应的 `pytest` 测试（单元测试使用合成小图，不依赖真实 `data/`，无需 GPU）。
3. 本地质量门全绿：`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest`。
4. 若改动了配置字段、命令行参数或产物格式，必须同步更新对应 `docs/` 与 `README.md`。

---

## 五、Git 分支与提交约定

- 主分支 `main` 保持随时可运行；日常开发从 `main` 拉取功能分支，命名格式：
  - `feat/<模块或编号>-<简短说明>`（例如 `feat/m4-data-pipeline`）
  - `fix/<问题描述>`（例如 `fix/rgba-channel-check`）
  - `docs/<文档说明>`（例如 `docs/update-team`）
- 提交信息使用简明中文或约定式前缀（如 `feat: ...`、`fix: ...`、`docs: ...`、`test: ...`）。
- 提 PR 时说明：**改了什么、怎么验证（贴命令和结果）、影响了哪些模块**；评审人需提出具体核查意见，避免空洞的“LGTM”。