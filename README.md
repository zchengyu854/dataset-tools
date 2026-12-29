# Dataset_Tools

面向具身智能与多模态数据的轻量化工具仓库，提供**双目视觉数据集体检**与 **LeRobot 数据集格式转换/校验**能力，使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 环境与依赖。

> **`dtools` 完整命令参数、用法示例与 Python API 请查阅：[dtools 使用手册 (`src/dataset_tools/README.md`)](src/dataset_tools/README.md)**

## 核心模块

- **双目视觉数据集体检（`dtools audit`）**：目录清单、相机标定与基线解析、左右视频与黑边检测、时间戳同步分析、原图/校正图肉眼对比与自包含交互式 HTML 报告。
- **LeRobot 格式转换与体检（`dtools lerobot`）**：纯原生实现标准 LeRobot **v3.0 → v2.1** 转换（内置 PyAV 智能关键帧流拷贝 / 帧精确重编码，支持 AV1 与 H.264，无需 `lerobot` 或系统 `ffmpeg`）以及 **v2.1 / v3.0** 统一校验（默认抽检 3 条，支持 `--all` 全量校验与 `--batch` 批量模式）。

## 仓库结构

```text
dataset-tools/
├── README.md                      # 项目总览与开发说明（本文件）
├── pyproject.toml                 # 项目元信息、依赖与 dtools CLI 入口
├── src/dataset_tools/
│   ├── README.md                  # dtools CLI & Python API 详细使用手册
│   ├── cli.py                     # Typer CLI 入口（dtools）
│   ├── checks/                    # 双目数据集体检模块（清单、标定、视频、时间戳、校正 QA）
│   ├── reporting/                 # 终端摘要与交互式 HTML / 批量汇总报告
│   └── lerobot/                   # LeRobot 格式转换（v3.0 -> v2.1）与 v2.1/v3.0 校验引擎
└── tests/
    ├── test_stereo_audit.py       # 双目体检端到端测试
    └── test_lerobot.py            # LeRobot 转换与校验端到端测试
```

## 快速开始

### 1. 安装依赖

```bash
uv sync --frozen
```

云端会话启动时会自动执行 `.agents/environment.json`，安装依赖并将 `.venv/bin` 加入 `PATH`（可直接调用 `dtools`、`python3`、`pytest`、`ruff`）。

### 2. 快速体验

```bash
# 查看 dtools 帮助
dtools --help

# 双目数据集体检
dtools audit /path/to/stereo_dataset

# LeRobot v3.0 -> v2.1 转换与校验
dtools lerobot convert /path/to/dataset_v3
dtools lerobot inspect /path/to/dataset_v21
```

更多参数、批量模式、`profile.yaml` 配置与 Python API 示例，详见 **[`src/dataset_tools/README.md`](src/dataset_tools/README.md)**。

## 开发与测试

```bash
uv run pytest -v
uv run ruff check .
```
