# Dataset_Tools

面向具身智能与多模态数据的轻量化工具仓库，按“**先基础内容检测，再专项深度分析**”的两阶段思路，提供**通用原始数据基础检测（`dtools inspect`）**、**双目视觉数据集体检（`dtools audit`）**、**3D 点投影审计（`dtools check-projection`）**、**双目校正导出（`dtools stereo rectify`）**与 **LeRobot 数据集格式转换/校验（`dtools lerobot`）**能力，使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 环境与依赖。

> **`dtools` 完整命令参数、用法示例与 Python API 请查阅：[dtools 使用手册 (`src/dataset_tools/README.md`)](src/dataset_tools/README.md)**

## 功能分类

代码按三类放置：

1. **基础功能**：先看数据里有什么，对应 `dtools inspect`。
2. **后续数据分析**：在基础结果上做专项检查，对应 `dtools audit`、`dtools check-projection`、`dtools stereo rectify` 与 `dtools lerobot inspect`。
3. **非数据分析**：格式转换、报告输出、命令入口和公共工具，各自独立成目录。

- **基础功能 · 通用原始数据基础检测（`dtools inspect`）**：面向任意单文件、单目录或嵌套目录，仅读元数据、文件头与首/中/尾抽样，秒级分类列举全部原始数据信息（视频、图像/深度图、Parquet/CSV/Excel、JSON/JSONL/YAML/XML/文本、NumPy、标定、时间戳及其他未解析文件），自动识别数据集形态并推荐下一步专项分析命令。目录中有标定文件或 3D 投影表格时，还会预检能否运行 `dtools check-projection`：条件齐全时给出可直接复制的命令，否则列出缺少或不达标的条件。
- **后续分析 · 双目视觉数据集体检（`dtools audit`）**：目录清单、相机标定与基线解析、左右视频与黑边检测、时间戳同步分析、原图/校正图肉眼对比与自包含交互式 HTML 报告。原生支持 Kalibr `ds` / `double_sphere`（参数顺序 `[xi, alpha, fx, fy, cx, cy]`，`-1 < xi <= 1`，`0 <= alpha <= 1`）。视频单目大于标定分辨率时按标定尺寸中心裁剪后校正，宽或高任一边小于标定则报错且不缩放。校正后记录共同有效 ROI，并用 4x3 网格覆盖与 P95 垂直误差给出通过 / 匹配不足待定 / 错位告警。
- **后续分析 · 3D 点投影审计（`dtools check-projection`）**：将左相机坐标系下的 3D 点分别投影到原始左图和校正后的左图，可在校正后裁剪，并与两张图各自的标注比较像素误差。支持针孔、鱼眼与原生 `double_sphere`；超出 Double Sphere 有效域的点记为 `outside_model_domain`。单帧图片模式输出逐点 CSV、校正图和叠图；数据集目录模式自动发现标定和 `projection_points.csv` 等表格，按帧批量检查，只输出 `projection.csv`。
- **后续分析 · 双目校正导出（`dtools stereo rectify`）**：把普通左右目视频、SBS/TB 拼接视频或 LeRobot 双目数据集校正并重编码（默认 `libx264` / `yuv420p`），输出校正视频与 `rectify_metadata.json`，不修改源数据。默认输出到同级 `<name>_rectified`；`--crop-valid-roi` 默认关闭。
- **后续分析 · LeRobot 校验（`dtools lerobot inspect`）**：对 **v2.1 / v3.0** 做统一校验（默认抽检 3 条，支持 `--all` 全量校验与 `--batch` 批量模式）。全量核对 fps、必需字段声明、空/过短 episode、空任务文本与非法任务类型、stats 的 std=0 与 count、v3 索引连续性；抽检核对多维特征 shape/dtype、null/NaN/Inf、索引与 timestamp 必需列是否存在、索引列的 null/类型/连续性、时间戳与 fps 对齐、动作冻结/空闲/死通道/饱和/尖峰、stats 与实值是否一致、视频 fps/编码，并同时识别 `info` 与官方 `video_info`。尖峰 `ACTION_SPIKE` 需同时超过绝对阈值 `1.0` 和相对阈值 `50 ×` 该通道非零相邻变化中位数。抽检还会检查 `action` / `observation.state` 的接近冻结（`SIGNAL_NEAR_FROZEN`）与全零（`SIGNAL_ALL_ZERO`），以及视频真实帧率/帧数、辅助轨迹完整性和音频完整性。若识别到双目特征对，会检查左右边界同步与随附标定；`--decode` 时再对抽检 episode 的首帧做对齐。`--all` 时还会检查数值轨迹重复的 episode（仅比较 action/observation 数值，不比较视频），并校验 `meta/stats.json` 的结构、count 与全量实值。此外会检查未引用文件、占位任务文本、splits、特征 names、stats 分位数、视频帧时间、动作与状态错位，以及按数据集校准的信号异常和近似重复轨迹；`--decode` 可抽样检查画面内容，`--profile` 可配置物理范围、夹爪和跟踪通道。报告会列出未执行的检查及原因。没有双目特征对或音频文件时，对应检查自动跳过。
- **非数据分析 · LeRobot 转换（`dtools lerobot convert`）**：纯原生实现标准 LeRobot **v2.1 ↔ v3.0** 双向转换（内置 PyAV 智能关键帧流拷贝 / 拼接 / 帧精确重编码，支持 AV1 与 H.264，无需 `lerobot` 或系统 `ffmpeg`）。转换时检查全部 episode 的必需字段与索引列，异常即中止。

## 仓库结构

```text
dataset-tools/
├── README.md                        # 项目总览与开发说明（本文件）
├── pyproject.toml                   # 项目元信息、依赖与 dtools CLI 入口
├── src/dataset_tools/
│   ├── README.md                    # dtools CLI & Python API 详细使用手册
│   ├── cli.py                       # Typer CLI 入口（dtools）
│   ├── basic/                       # 基础功能：通用原始数据集基础内容检测（dtools inspect）
│   ├── analysis/
│   │   ├── stereo/                  # 后续数据分析：双目体检、投影审计与校正导出
│   │   └── lerobot/                 # 后续数据分析：LeRobot v2.1 / v3.0 校验
│   ├── convert/
│   │   └── lerobot/                 # 非数据分析：LeRobot v2.1 <-> v3.0 格式转换
│   ├── report/                      # 非数据分析：终端摘要、HTML / JSON / 批量汇总报告
│   ├── common/                      # 非数据分析：时间戳解析、发现规则、告警模型、抽样辅助
│   └── lerobot/                     # 对外兼容入口，转发到 analysis/lerobot 与 convert/lerobot
└── tests/
    ├── test_raw_inspect.py          # 通用基础内容检测端到端测试
    ├── test_stereo_audit.py         # 双目体检端到端测试
    ├── test_projection.py           # 3D 点投影审计测试
    ├── test_lerobot.py              # LeRobot 转换与校验端到端测试
    ├── test_lerobot_v21_convert.py  # LeRobot v2.1 → v3.0 转换与事务发布测试
    ├── test_lerobot_acceptance.py   # LeRobot 校验正确性与转换安全回归测试
    ├── test_lerobot_quality.py      # LeRobot 扩展元数据、信号与画面检查测试
    ├── test_round4_regressions.py   # 基础检测与双目体检跨阶段回归测试
    └── test_performance.py          # 性能与操作次数回归测试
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

# 基础功能：快速扫描任意原始数据集或单文件，列举全部内容与参数（-v 展开完整明细与样例）
dtools inspect /path/to/any_dataset
dtools inspect /path/to/any_dataset -v

# 后续数据分析：双目数据集体检
dtools audit /path/to/stereo_dataset

# 后续数据分析：3D 点投影审计（可先用 dtools inspect 预检并获取推荐命令）
dtools check-projection left.png --calib calib.yaml --points points.csv   # 单帧图片模式
dtools check-projection /path/to/dataset_dir                              # 数据集目录模式

# 后续数据分析：双目校正导出（不修改源数据）
dtools stereo rectify /path/to/stereo_dataset
dtools stereo rectify /path/to/stereo_sbs.mp4 --layout sbs --calib camchain.yaml
dtools stereo rectify /path/to/lerobot_stereo_dataset --left observation.images.left --right observation.images.right

# 后续数据分析：LeRobot v2.1 / v3.0 校验
dtools lerobot inspect /path/to/dataset_v21
dtools lerobot inspect /path/to/dataset_v21 --decode

# 非数据分析：LeRobot v2.1 <-> v3.0 转换
dtools lerobot convert /path/to/dataset_v3
dtools lerobot convert /path/to/dataset_v21
```

更多参数、批量模式、`profile.yaml` 配置与 Python API 示例，详见 **[`src/dataset_tools/README.md`](src/dataset_tools/README.md)**。

## 开发与测试

```bash
uv run pytest -v
uv run ruff check .
```
