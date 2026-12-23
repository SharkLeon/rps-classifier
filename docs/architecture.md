# 系统架构与产物契约（M1）

本文档定义 `rps-classifier` 的四层代码分层、依赖方向约束、核心扩展结构（`X1`、`X2`、`X4`、`X5`、`X6`、`X10`、`X11`、`X21`、`X22`），以及所有跨模块传递数据的契约。

---

## 一、四层架构与依赖方向

全项目坚持**严格自上而下单向依赖**，禁止反向导入、禁止循环依赖、禁止流程层横向依赖 `train`。

```mermaid
flowchart TD
    subgraph L1["入口层（Entry）"]
        CLI["rps.cli<br/>统一命令行入口"]
        WEB["rps.web<br/>FastAPI 简单演示网页 (X21)"]
    end

    subgraph L2["流程层（Pipeline / Workflow）"]
        TR["rps.train<br/>训练循环、早停与增强组装 (X6)"]
        EV["rps.evaluate<br/>指标计算、混淆矩阵与多模型对比"]
        IF["rps.infer<br/>单图/目录推理与输入校验"]
    end

    subgraph L3["能力层（Capability）"]
        DT["rps.data<br/>7 个职责子包 (X1, X10, X11)"]
        MD["rps.models<br/>模型注册表与 zoo/ 模型库"]
        IO["rps.model_io<br/>模型包读写与统一读图/预处理 (X2)"]
    end

    subgraph L4["基础层（Foundation）"]
        CM["rps.common<br/>严格 YAML、运行目录、日志、计时、路径 (X5)"]
    end

    CLI --> TR
    CLI --> EV
    CLI --> IF
    CLI --> DT
    WEB --> IF
    WEB --> IO

    TR --> DT
    TR --> MD
    TR --> IO
    EV --> IO
    EV --> DT
    IF --> IO

    DT --> CM
    MD --> CM
    IO --> MD
    IO --> CM
    TR --> CM
    EV --> CM
    IF --> CM
```

### 各层职责与禁止规则（将由 `tests/architecture/` 自动守住，对应 X22）

| 层级 | 包含包 | 核心职责 | 明确禁止 |
| :--- | :--- | :--- | :--- |
| **入口层** | `rps.cli`、`rps.web` | 解析命令行参数或 HTTP 上传请求，调用下层流程并格式化展示结果 | 不写训练循环、预处理计算或直接读取裸 YAML |
| **流程层** | `rps.train`、`rps.evaluate`、`rps.infer` | 编排单次训练、评估对比或推理流程 | **`evaluate`、`infer` 严禁导入 `train`**（X2）；不写死数据集名或类别表 |
| **能力层** | `rps.data`、`rps.models`、`rps.model_io` | 提供可复用的数据流水线、模型构建与模型包存取/统一读图能力 | 严禁导入入口层或流程层；**`rps.data` 子包只通过公开接口互调** |
| **基础层** | `rps.common` | 严格 YAML 读写、路径定位、`run.yaml` 运行记录、日志、统一计时器 | **严禁导入任何业务包**（`data / models / model_io / train / evaluate / infer / cli / web`） |

额外工程红线（X22 检查）：
- 业务库代码（除 `cli/` 外）禁止使用 `print()`，统一走 `common` 的日志工具。
- 禁止在业务模块中手写散落的 `time.time()` 计时，统一使用 `common` 中的计时工具。

---

## 二、`rps.data` 子包职责分层（X1）

为避免将所有数据处理脚本堆在同一个文件夹，`src/rps/data/` 拆分为 7 个职责清晰的子包：

| 子包 | 职责 | 对应要求 |
| :--- | :--- | :--- |
| `data/config/` | 读取并校验 `configs/datasets/<数据集>/dataset.yaml` 与 `exclude.yaml` | M3, X4 |
| `data/layouts/` | 原始目录扫描转换为标准表（支持 `class_dir` 按文件夹分类 与 `manifest_csv` 按清单分类） | M4 |
| `data/checks/` | 数据检查项注册与聚合运行；**只报告、不删图**，输出统一报告与 `issues.csv`（含异常缩略图） | M4, X11 |
| `data/splits/` | 数据集切分器（支持分层随机划分 `stratified` 与按前缀分组划分 `group_prefix`），自带组泄漏检查 | M4, X10 |
| `data/stats/` | 统计各类别与各切分分布，**仅基于训练集**计算图像归一化均值和标准差 | M4 |
| `data/snapshot/` | 为每个样本计算内容 SHA-256、对整表计算快照指纹，供训练/评估前核对 | M4, M6 |
| `data/pipeline/` | 编排 `layouts -> checks -> exclude -> splits -> stats -> snapshot` 并落盘至 `data/processed/<数据集>/` | M4 |

---

## 三、配置文件布局（X4 & X6）

遵循“用什么放配置，怎么做留代码，同一个事实只写一处”的原则（阶段二落地）：

```text
configs/
├── datasets/
│   └── rps/
│       ├── dataset.yaml    # 根目录、类别表、通道、组织形式、前缀分组规则、检查项与参数
│       └── exclude.yaml    # 人工确认剔除的样本清单及原因（默认空清单，不删原始文件）
├── models.yaml             # 模型清单：是否启用、模块/构建名、输入规格与默认推荐参数
└── train/
    └── default.yaml        # 训练配置：模型、优化器、学习率、batch_size、轮数、早停、输入尺寸、数据增强开关
```

---

## 四、主要产物契约（谁写、谁读、有哪些字段）

### 1. 标准表（`samples.csv` / `split.csv`）
- **写入方**：`rps.data.layouts`（初始表）、`rps.data.splits`（追加 `split` 列）
- **读取方**：`rps.data.checks`、`rps.data.stats`、`rps.data.snapshot`、`rps.train`、`rps.evaluate`
- **字段**：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `path` | `str` | 相对数据集根目录的样本路径（使用 `/` 分隔） |
| `class_name` | `str` | 原始类别名（未知类别保留） |
| `label` | `int` | 类别编号；未知类别记为 `-1`，交由检查报告处理，不悄悄丢弃 |
| `group_id` | `str` | 手模序列分组标识（如 `paper01`、`rock07-k03`），用于 X10 分组划分与组泄漏检查 |
| `split` | `str` | （划分后追加）`train` / `val` / `test` / `excluded` |

### 2. 数据快照（`data/processed/<数据集>/snapshot.json`）
- **写入方**：`rps.data.snapshot`（由 `prepare` 命令生成）
- **读取方**：`rps.train`、`rps.evaluate`、`rps.infer`（核对指纹一致性）
- **字段**：`schema_version`、`dataset_name`、`created_at`、`fingerprint`（整表与文件哈希聚合指纹）、`file_hashes`（每张样本的路径与 SHA-256）、`counts`（各切分与各类别数量）、`train_mean`、`train_std`（**仅基于训练集计算**）、`config_fingerprint`、`split_strategy`。
- **强约束**：评估与推理核对指纹失败时必须**直接报错停止**，不得仅打警告继续输出不可信指标。

### 3. 问题样本报告（`data/processed/<数据集>/issues.csv`，X11）
- **写入方**：`rps.data.checks`
- **读取方**：人工审核与答辩展示
- **字段**：`check_name`、`severity`（`error`/`warn`/`info`）、`path`、`message`、`suggestion`（剔除 / 改配置 / 换划分策略）。组泄漏与类别不均衡不会进入剔除草稿。

### 4. 模型包（`runs/train/<数据集>/<时间>-<模型>/bundle.pt` 或目录包，X2）
- **写入方**：`rps.model_io`（由 `rps.train` 在保存最优模型时调用）
- **读取方**：`rps.model_io`（供 `rps.evaluate`、`rps.infer`、`rps.web` 加载）
- **字段**：`format_version`（加载时强校验）、`model_name`、`model_kwargs`、`state_dict`、`class_names`（有序类别表）、`preprocess`（通道转换规则、输入尺寸、归一化均值与标准差）、`dataset_name`、`data_snapshot_fingerprint`、`train_config_fingerprint`、`git_commit`、`best_val_metric`。

### 5. 运行记录（`runs/<阶段>/<数据集>/<时间>-<模型>/run.yaml`，X5）
- **写入方**：`rps.common`（统一运行目录上下文管理器）
- **读取方**：人工排查、复现核验、评估报告引用
- **字段**：`command`、`started_at`、`elapsed_seconds`、`exit_code`、`git_commit`、`config_fingerprint`、`dataset_name`、`stage_timings`（各检查项/各训练轮次耗时）、`error`（若有未捕获异常则写入摘要）。