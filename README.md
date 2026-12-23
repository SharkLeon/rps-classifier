# rps-classifier：石头剪刀布图像分类工程化项目

本项目是人工智能实训课程的图像分类工程化项目，使用经典、易懂的深度学习模型（**SimpleCNN + ResNet18 + MobileNetV2**），重点实践清晰分层、严格配置校验、防数据泄漏、可复现快照、模型包解耦、质量门与简单 Web 演示。

> **当前进度：已完成数据流水线、三模型 GPU 训练与评估、质量门与破坏实验、FastAPI 动态前后端联动推理工作台与自评表。**
> 统一使用 `uv run --no-sync ...` 运行命令，以保留 `.venv` 中已安装的 CUDA 版 `torch`。

---

## 一、小组成员与选定扩展项

- **小组成员与分工**（详见 [docs/team.md](docs/team.md)）：
  - **刘槟志（组长）**：`M1, M8, M9 + X5, X22`（总体架构与 ADR、运行日志与计时统一、AST 架构测试与破坏实验、质量门与仓库里程碑统筹）
  - **朱博文**：`M4 + X1, X10, X11`（`src/rps/data/` 七子包数据流水线、`group_prefix` 防泄漏分组划分、`issues.csv` 与快照指纹）
  - **黄家浩**：`M3, M5 + X4, X6`（严格 YAML 配置与 Schema 校验、数据集独立配置、训练配置系统与三模型 GPU 实验）
  - **李卓奇**：`M2, M6, M7 + X2, X21`（CLI 与仓库入口、`model_io` 模型包解耦封装、评估对比报告与 FastAPI 动态演示网页）
- **选定扩展项（纯工程路线，合计 45 分池，封顶计 40 分）**：
  - `X1` 数据侧按职责分层（5 分）
  - `X2` 抽离 `model_io`，解耦训练、评估与推理（5 分）
  - `X4` 每个数据集一份独立配置目录（5 分）
  - `X5` 运行目录、日志与计时统一（5 分）
  - `X6` 训练参数与数据增强配置化（5 分，按完成档位核定）
  - `X10` 按文件名前缀分组划分（第一档，5 分，解决 21 组连续手模序列泄漏）
  - `X11` 问题样本导出至 `issues.csv` 与缩略图页（5 分）
  - `X21` 基于 FastAPI 的简单推理演示网页（第一档，5 分）
  - `X22` 自动化架构约束测试（5 分）

---

## 二、数据集说明与 SHA-256

- **数据集名称**：Rock-Paper-Scissors（石头剪刀布，3 类 CGI 渲染手势图）
- **原始来源**：Laurence Moroney 发布的公开 Rock-Paper-Scissors 数据集（常见来源：TensorFlow Datasets `rock_paper_scissors` / Kaggle 镜像；本项目使用本地压缩包 `rps.zip`）
- **压缩包信息**：
  - 文件名：`rps.zip`
  - 文件大小：`200,682,221` 字节（约 191.4 MiB）
  - **SHA-256**：`c2403444395842ad04c53612bad54b574443eae17a0723117a2ff87b9d72194f`
- **本地存放位置（已通过 `.gitignore` 排除，绝不入 Git）**：`data/raw/rps/`
  ```text
  data/raw/rps/
  ├── paper/     # 840 张 PNG（7 组手模 × 120 帧）
  ├── rock/      # 840 张 PNG（7 组手模 × 120 帧）
  └── scissors/  # 840 张 PNG（7 组手模 × 120 帧）
  ```
- **实测体检结果**：
  - 总计 `2520` 张 PNG，`0` 损坏、`0` 精确 MD5 重复
  - 全部尺寸为 `300×300`，像素模式为 **`RGBA` 四通道**（Alpha 通道取值范围均为 `[255, 255]`，无透明像素，预处理阶段必须统一显式转为 `RGB`）
  - 存在 **21 组连续渲染手模序列**（如 `paper01-000.png` ~ `paper01-119.png`、`rock07-k03-000.png` ~ `rock07-k03-119.png`），**严禁随机划分**，必须按手模前缀整组划分（详见 [docs/design.md](docs/design.md)）。

### 校验原始数据集 SHA-256（PowerShell）

```powershell
Get-FileHash -Algorithm SHA256 "C:\Users\15543\Desktop\无敌项目大王\rps.zip"
```

预期输出 Hash：`C2403444395842AD04C53612BAD54B574443EAE17A0723117A2FF87B9D72194F`。

---

## 三、环境准备（使用 `uv` 一键安装）

本项目固定使用 **Python 3.12**（见 `.python-version`）并通过 `uv` 管理虚拟环境与锁定依赖（`uv.lock`）。PyTorch 栈配置为官方 `cu126` 源，适配本机 **NVIDIA GeForce RTX 4070 Laptop GPU**（8 GiB 显存）。

```powershell
# 1. 克隆仓库（克隆后请将 rps.zip 解压到 data/raw/rps/）
git clone https://github.com/SharkLeon/rps-classifier.git
cd rps-classifier

# 2. 一条命令安装全部依赖并生成/同步 .venv
uv sync

# 3. 验证 Python 版本与 PyTorch GPU 可用性
uv run python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

> 若在无独立显卡或未安装 CUDA 驱动的机器上验证代码逻辑，可通过后续单元测试（16×16 合成小图、纯 CPU）完成检查；如遇到 `torch` 下载较慢，可保持 `uv.lock` 不变并在本地配置代理或镜像环境变量。

---

## 四、当前目录结构

```text
rps-classifier/
├── .gitignore                 # 根锚定忽略 /data/、/runs/、/logs/、.venv/ 与模型权重
├── .python-version            # 固定 Python 3.12
├── pyproject.toml             # uv 项目配置、CUDA 12.6 索引、pytest/ruff 配置
├── uv.lock                    # 锁定依赖版本（执行 uv sync 生成）
├── README.md                  # 本文件
├── CONTRIBUTING.md            # 分层规范、新增扩展指引与协作约定
├── configs/
│   └── datasets/rps/          # X4：rps 数据集独立配置目录（阶段二填入 YAML）
├── docs/
│   ├── design.md              # 问题定义、数据风险、主指标与基线（M1）
│   ├── architecture.md        # 四层架构、依赖方向与产物契约（M1）
│   ├── team.md                # 小组成员与项目模块/扩展规划（M9）
│   └── adr/
│       ├── 0001-four-layer-architecture-and-model-io.md
│       ├── 0002-prefix-group-split-and-rgba-policy.md
│       └── 0003-where-we-do-not-over-abstract.md
├── src/rps/
│   ├── cli/                   # 入口层：统一命令行入口（阶段二实现）
│   ├── web/                   # 入口层：FastAPI 简单演示网页（阶段四实现）
│   ├── train/                 # 流程层：训练流程与配置化增强（阶段二/三实现）
│   ├── evaluate/              # 流程层：模型包评估与对比报告（阶段二实现）
│   ├── infer/                 # 流程层：单图/目录推理（阶段二实现）
│   ├── data/                  # 能力层：7 个职责子包（X1，阶段二实现）
│   │   ├── layouts/
│   │   ├── checks/
│   │   ├── splits/
│   │   ├── snapshot/
│   │   ├── stats/
│   │   ├── config/
│   │   └── pipeline/
│   ├── models/zoo/            # 能力层：模型清单与定义（阶段二实现）
│   ├── model_io/              # 能力层：共享模型包读写与预处理（X2，阶段二实现）
│   └── common/                # 基础层：公共工具，禁止导入业务包（阶段二实现）
├── tests/
│   ├── unit/                  # 单元测试（阶段二/三添加）
│   └── architecture/          # X22 架构约束测试（阶段三添加）
└── data/raw/rps/              # 本地原始数据集（已忽略，不入 Git）
```

---

## 五、一键复现与启动命令

```powershell
# 1. 查看已注册的组织形式、检查项、划分器与模型
uv run --no-sync rps list

# 2. 数据准备（扫描、检查、导出 issues.csv、按手模前缀分组划分并生成快照指纹）
uv run --no-sync rps prepare rps

# 3. 训练三个经典模型（CUDA GPU 自动启用）
uv run --no-sync rps train --config configs/train/default.yaml --model SimpleCNN
uv run --no-sync rps train --config configs/train/default.yaml --model ResNet18
uv run --no-sync rps train --config configs/train/default.yaml --model MobileNetV2

# 4. 统一快照评估与横向对比（产出 JSON / Markdown / 混淆矩阵 PNG）
uv run --no-sync rps compare rps --split test --bundles <bundle1> <bundle2> <bundle3>

# 5. 命令行单图或目录推理
uv run --no-sync rps predict --source data/raw/rps/paper/paper06-000.png --dataset rps --bundle <bundle>

# 6. 运行质量门（ruff check + ruff format --check + pytest 含架构测试与 TestClient）
uv run --no-sync rps-gate

# 7. 启动 FastAPI 动态推理工作台（支持单图、三模型同图对比、批量识别、摄像头拍照与实时评估报告）
uv run --no-sync rps serve --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000 （Swagger 接口文档：http://127.0.0.1:8000/docs）
```

---

## 六、骨架复用声明（参考 `steel-defect.zip`）

本项目从零初始化独立 Git 仓库，**未沿用** `steel-defect.zip` 的任何 `.git` 历史、原始数据、模型权重或桌面 GUI 代码。阶段一仅参考/适配了其以下工程配置思路：

| 参考来源（`steel-defect.zip`） | 本项目复用/适配方式 | 本项目所做的改动 |
| :--- | :--- | :--- |
| `pyproject.toml`（`uv_build` + `src` 布局 + `pytorch-cu126` 显式索引） | 沿用 `requires-python = ">=3.12,<3.13"` 与成对 `torch`/`torchvision` 来自显式 CUDA 索引的写法 | 包名改为 `rps`；移除 PySide6 与 OpenCV 依赖；新增 `fastapi`、`uvicorn`、`python-multipart`、`httpx`、`ruff` |
| `.gitignore`（根锚定忽略规则） | 沿用 `/data/`、`/runs/`、`/logs/` 开头加 `/` 避免误忽略 `src/<pkg>/data/` 的写法 | 补充 `.uv-cache/`、`.pytest_cache/`、`.ruff_cache/` 与常见权重后缀 `*.pt/*.pth/*.onnx/*.ckpt` |
| 分层包命名思路（`common / data / models / train / evaluate / infer`） | 参考四层分工理念 | 移除根目录散落脚本，规划统一 `cli/` 与 `web/` 入口层；新增共享 `model_io/` 解耦评估与推理；将 `data/` 细分为 7 个子包 |

---

## 七、文档导航

- [docs/design.md](docs/design.md)：问题定义、场景与错分代价、数据集全量体检、主指标与基线
- [docs/architecture.md](docs/architecture.md)：四层架构依赖图与核心产物契约
- [docs/adr/](docs/adr/)：架构决策记录（ADR-0001 至 ADR-0003）
- [docs/team.md](docs/team.md)：小组成员与模块/扩展规划
- [CONTRIBUTING.md](CONTRIBUTING.md)：开发规范、新增扩展步骤与 Git 协作约定