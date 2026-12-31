# Dataset_Tools

面向具身智能与多模态数据的轻量化工具集，提供**通用原始数据基础检测**、**双目审计/投影/校正**与 **LeRobot 数据集格式转换/校验**能力，使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 环境与依赖。

> **完整命令参数、配置示例与 Python API 请查阅：[dtools 使用手册 (`src/dataset_tools/README.md`)](src/dataset_tools/README.md)**

## 核心功能

| 命令 | 分类 | 用途 |
| --- | --- | --- |
| `dtools inspect` | 基础检测 | 秒级扫描任意文件/目录，列举模态内容与参数，识别形态并推荐下一步命令 |
| `dtools audit` | 专项分析 | 双目数据集 5 维体检（清单、标定、视频/黑边、时间戳同步、原图/校正图对比报告） |
| `dtools check-projection` | 专项分析 | 将左相机 3D 点投影到原图与校正图并与标注比对（支持单图或目录模式） |
| `dtools stereo rectify` | 专项分析 | 将普通双目视频、SBS/TB 拼接视频或 LeRobot 双目数据集校正导出，不修改源数据 |
| `dtools lerobot inspect` | 专项分析 | LeRobot v2.1 / v3.0 统一校验（元数据、索引、信号质量、视频真实帧率、双目与画面抽检） |
| `dtools lerobot convert` | 格式转换 | 纯原生 LeRobot v2.1 ↔ v3.0 双向转换（内置 PyAV 智能流拷贝/重编码，无需 `ffmpeg`） |

## 快速开始

### 1. 安装依赖

```bash
uv sync --frozen            # 开发与运行测试
uv sync --frozen --no-dev   # 仅运行工具（精简运行时依赖）
```

云端会话启动时会自动执行 `.agents/environment.json`，安装依赖并将 `.venv/bin` 加入 `PATH`。

### 2. 常用命令

```bash
dtools --help

# 基础内容检测（加 -v 展开完整明细与样例）
dtools inspect /path/to/any_dataset

# 双目体检、3D 点投影审计与双目校正导出
dtools audit /path/to/stereo_dataset
dtools check-projection /path/to/dataset_dir
dtools stereo rectify /path/to/stereo_dataset

# LeRobot 校验与双向转换
dtools lerobot inspect /path/to/dataset_v21
dtools lerobot convert /path/to/dataset_v3
dtools lerobot convert /path/to/dataset_v21
```

## 仓库结构

```text
dataset-tools/
├── README.md                    # 项目总览与快速开始
├── pyproject.toml               # 项目元信息、依赖与 dtools CLI 入口
├── src/dataset_tools/
│   ├── README.md                # dtools 使用手册
│   ├── cli.py                   # Typer CLI 入口（dtools）
│   ├── basic/                   # 基础检测（dtools inspect）
│   ├── analysis/stereo/         # 双目体检、3D 投影审计与校正导出
│   ├── analysis/lerobot/        # LeRobot v2.1 / v3.0 校验
│   ├── convert/lerobot/         # LeRobot v2.1 <-> v3.0 格式转换
│   ├── report/                  # 终端 / HTML / JSON 报告输出
│   ├── common/                  # 时间戳、发现规则、告警模型、抽样辅助
│   └── lerobot/                 # 对外兼容入口
└── tests/                       # 端到端测试、回归测试与性能测试
```

## 开发与测试

```bash
uv run pytest -q
uv run ruff check .
```
