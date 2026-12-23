# ADR-0001：采用四层单向架构并抽离 `model_io` 共享模块

- **状态**：已采纳（2026-12-22）
- **关联模块**：M1, M2, X1, X2, X22

## 背景

在课程参考骨架 `steel-defect.zip` 中，`evaluate` 和 `infer` 直接依赖 `train` 里的模型构建或预处理辅助函数，同时根目录下堆放了 `prepare_data.py`、`train.py`、`evaluate.py`、`predict.py`、`compare.py`、`gui.py` 等多个独立入口脚本。如果在本项目中原样照搬，评估、推理和未来的 Web 服务都会被迫导入训练相关代码，且容易出现“训练一套读图逻辑、推理另一套读图逻辑”的隐患。

## 考虑过的方案

1. **方案 A：沿用 `steel-defect` 结构，允许 `evaluate/infer` 导入 `train`**
   - 优点：前期少建一个包，开发少写几行代码。
   - 缺点：无法通过 X2 和 X22 的依赖方向检查；部署 Web 服务时耦合训练代码；读图/预处理容易分叉。
2. **方案 B：采用四层单向架构，并抽离 `rps.model_io` 共享能力层（采纳）**
   - 统一入口收束到 `rps.cli`（命令行）和 `rps.web`（网页）；
   - 将模型包读写、格式版本校验、统一读图（含 `RGBA -> RGB` 转换）和预处理构建放在 `rps.model_io`。
   - 流程层 `rps.train`、`rps.evaluate`、`rps.infer` 都只依赖 `rps.model_io`，彼此互不导入。

## 决定

采用方案 B，确立以下四层单向依赖：
`入口层 (cli / web)` → `流程层 (train / evaluate / infer)` → `能力层 (data / models / model_io)` → `基础层 (common)`。
后续阶段三将用 `tests/architecture/` 自动验证这些依赖规则（X22）。

## 代价

- 需要多维护一个 `rps.model_io` 包，且保存/加载模型包时必须显式序列化 `preprocess` 和 `class_names` 等元信息（相比只存 `state_dict` 多几十行代码）。
- 每次调整模型包结构时，必须同步升级 `format_version` 并更新对应的单元测试。