# Dataset_Tools

日常数据清洗、双目视觉数据集体检与 **LeRobot 数据集格式转换/校验**工具集，使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 环境与依赖。

## 功能总览

| 命令 | 用途 |
| --- | --- |
| `dtools audit` | 双目视觉数据集 5 维体检（清单、标定/基线、视频/黑边、时间戳同步、原图 vs 校正图交互式 HTML 报告） |
| `dtools lerobot convert` | LeRobot 格式转换（支持标准 **v3.0 → v2.1**，内置 PyAV 智能视频切分，非破坏性输出与批量转换） |
| `dtools lerobot inspect` | LeRobot **v2.1 / v3.0** 统一体检与校验（默认抽检首/中/尾 3 条，`--all` 支持全量校验） |
| `dtools version` | 查看当前工具版本 |

## 快速安装

```bash
uv sync --frozen
```

云端会话启动时会自动执行 `.agents/environment.json`，安装依赖并将 `.venv/bin` 加入 `PATH`（可直接调用 `dtools`、`python3`、`pytest`、`ruff`）。

---

## 双目数据集体检：`dtools audit`

一键检查 5 项核心指标并生成终端摘要、JSON 与自包含交互式 HTML 报告（内嵌原图/校正图水平辅助线对比）：

1. **目录与文件清单**：关键文件角色与大小；大目录（默认 `> 50` 个文件）按扩展名聚合统计。
2. **标定模型与基线（米）**：支持 Kalibr `camchain.yaml`、OpenCV YAML/XML、JSON/YAML、KITTI TXT；原生支持针孔（`radtan`）与鱼眼（`equidistant`）校正，支持解析 `double_sphere` / `eucm` / `omni` 并提供插件扩展点。
3. **左右视频与黑边检测**：基于 PyAV 精确统计帧数、编码、像素格式、CFR/VFR，支持独立双视频与 SBS/TB 拼接单视频，均匀抽样 16 帧检测上下左右静态黑边与圆角暗角。
4. **时间戳与左右同步**：支持外置 CSV/TXT/JSON 或回退视频容器 PTS；自动推断单位（`s/ms/us/ns`），检测最小/中位/最大间隔、倒退（`dt <= 0`）、跳帧及左右同步偏差/漂移。
5. **原图 vs 校正图肉眼抽检 & 外参反推诊断**：自动避开黑屏/模糊帧抽取高纹理帧，输出原图、校正图（`alpha=0` 裁黑边 / `alpha=1` 全视野可切换）及稀疏特征匹配叠加（$|Δy|$ 极线误差与正视差比例）；异常时后台自动试探外参取逆（$T_{RL} \leftrightarrow T_{LR}$）、平移符号取反、左右目互换并给出诊断提示。

### 常用命令

```bash
# 单目录体检（默认输出到 ./audit_reports/<目录名>/，不修改原始数据）
dtools audit /path/to/stereo_dataset

# 批量扫描父目录下所有序列，生成汇总 index.html + summary.csv/json
dtools audit /path/to/datasets_parent --batch -o ./audit_reports/batch_run

# 手动指定文件、SBS 布局、抽检帧号或使用 profile.yaml
dtools audit /path/to/seq --stereo stereo.mp4 --layout sbs --calib camchain.yaml --frame 120
dtools audit /path/to/seq --profile my_rig_profile.yaml --strict
```

### `profile.yaml` 示例（可选）

```yaml
name: my_stereo_rig
left_video: "cam0/*.mp4"
right_video: "cam1/*.mp4"
calib: "camchain.yaml"
extrinsics_convention: T_rl
translation_unit: m
thresholds:
  black_border_warn_px: 2
  jump_multiplier: 1.5
  sync_warn_ms: 5.0
```

### Python API（双目体检）

```python
from dataset_tools import audit_dataset, audit_batch

report = audit_dataset("/path/to/stereo_dataset")
print(report.overall_status, report.calibration.baseline_m)
```

---

## LeRobot 格式转换与体检：`dtools lerobot`

基于 NVIDIA Isaac-GR00T `convert_v3_to_v2.py` 的核心转换逻辑，使用 `pyarrow` + 内置 `PyAV` 纯原生实现（**无需安装 `lerobot` 或系统 `ffmpeg`，兼容 Python 3.12**，并原生支持 AV1 / `libdav1d`、H.264、HEVC、VP9 等编码）。

### 核心特性

1. **标准 LeRobot v3.0 → v2.1 转换**（`dtools lerobot convert`）：
   - **非破坏性 & 原子落盘**：默认输出至同级 `<name>_v2.1`（或 `-o` 指定目录），先写入临时目录完成后再原子移动，不修改源目录；目标已存在时需显式传 `--overwrite`。
   - **智能视频切分（`--video-mode auto`）**：基于 PyAV 扫描包头，判断每个 episode 起点是否命中关键帧且帧数对齐——命中则走**无损包级流拷贝**（支持 AV1 `opaque=True` 零重编、秒级完成），未命中（如大 GOP）则自动回退为**帧精确重编码**（默认 `libx264` + `yuv420p`，可通过 `--vcodec` 指定如 `libsvtav1` 并同步更新 `info.json` 编码字段），避免 `ffmpeg -c copy` 提前起播与帧错位问题。
   - **完整结构映射**：
     - `meta/info.json`：`codebase_version` 更新为 `"v2.1"`，还原 `data_path` / `video_path` 模板，移除 v3.0 专属字段并重算 `total_chunks` / `total_videos`。
     - `meta/tasks.parquet` → `meta/tasks.jsonl`
     - `meta/episodes/chunk-*/file-*.parquet` → `meta/episodes.jsonl` + `meta/episodes_stats.jsonl`（严格按 NVIDIA 方式解包 `stats/*`；若缺失则写空并 `WARN`，`--strict` 下直接失败）。
     - `data/chunk-*/file-*.parquet` → `data/chunk-{chunk:03d}/episode_{ep:06d}.parquet`
     - `videos/{video_key}/chunk-*/file-*.mp4` → `videos/chunk-{chunk:03d}/{video_key}/episode_{ep:06d}.mp4`（支持 `--workers` 并行切分）。
     - 保留 `meta/stats.json` 与 `images/` 等附属文件。
   - **转换后自动校验**：默认转换完成后自动调用 `inspect` 抽检 3 条（首/中/尾）验证结果，可传 `--all` 全量校验或 `--no-verify` 跳过。
2. **v2.1 / v3.0 统一校验**（`dtools lerobot inspect`）：
   - **全量快检**：自动识别 `v2.1` / `v3.0`，全量校验 `meta/info.json`、任务索引、episode 连续性与 `total_frames` 对齐、stats 覆盖率以及所有数据/视频文件存在性。
   - **深度内容抽检**：对 parquet 行数/必需列/时间戳单调性、视频可解码性/分辨率/编码/精确帧数，默认**抽检首/中/尾 3 条 episode**（批量模式默认抽检 **3 个数据集**），可传 `--sample-episodes N` / `--sample-datasets N` 自定义数量，或传 `--all` 执行全量检查。

### 常用命令

```bash
# 单数据集 v3.0 -> v2.1 转换（默认输出到同级 <name>_v2.1，auto 智能切分 + 抽检 3 条验证）
dtools lerobot convert /path/to/dataset_v3

# 指定输出目录、并行线程、全量校验，或强制帧精确重编码为 H.264
dtools lerobot convert /path/to/dataset_v3 -o /path/to/dataset_v21 --workers 4 --all --strict
dtools lerobot convert /path/to/dataset_v3 -o /path/to/dataset_v21_h264 --video-mode reencode --vcodec libx264

# 批量转换父目录下的全部 LeRobot v3.0 数据集
dtools lerobot convert /path/to/datasets_parent --batch -o /path/to/output_root

# 体检 v2.1 / v3.0 数据集（默认抽检 3 条；加 --all 全量校验；支持导出 JSON 报告）
dtools lerobot inspect /path/to/dataset
dtools lerobot inspect /path/to/dataset --all -o inspect_report.json --strict

# 批量体检（默认抽检 3 个数据集，传 --all 检查全部数据集与全部 episode）
dtools lerobot inspect /path/to/datasets_parent --batch
dtools lerobot inspect /path/to/datasets_parent --batch --all -o batch_inspect.json --strict
```

### 关键参数速查

| 命令 | 参数 | 说明 |
| --- | --- | --- |
| `lerobot convert` | `--video-mode auto\|copy\|reencode` | 视频切分模式，默认 `auto`（关键帧对齐无损拷贝，否则帧精确重编码） |
| `lerobot convert` | `--vcodec` / `--workers` | 重编码编码器（默认 `libx264`）/ 视频并行线程数（默认 `min(4, CPU核数)`） |
| `lerobot convert` | `--overwrite` / `--strict` | 允许覆盖已存在输出目录 / 缺失 `stats/*` 或校验 `FAIL` 时返回非零退出码 |
| `lerobot convert` | `--verify` / `--no-verify` / `--sample-episodes` / `--all` | 控制转换后自动校验（默认抽检 3 条，`--all` 全量校验） |
| `lerobot inspect` | `--sample-episodes` / `--sample-datasets` / `--all` | 深度校验抽检条数（默认均 3 条）或开启全量校验 |
| `lerobot inspect` | `-b, --batch` / `-o, --output` / `--strict` | 批量扫描 / 导出结构化 JSON 报告 / `FAIL` 时返回退出码 1 |

### Python API（LeRobot）

```python
from dataset_tools import (
    convert_lerobot_dataset,
    convert_lerobot_batch,
    inspect_lerobot_dataset,
    inspect_lerobot_batch,
)
from dataset_tools.lerobot import ConvertConfig, InspectConfig, VideoSplitMode

# 转换 v3.0 -> v2.1
conv_report = convert_lerobot_dataset(
    "/path/to/dataset_v3",
    "/path/to/dataset_v21",
    config=ConvertConfig(video_mode=VideoSplitMode.AUTO, verify_all=False),
)
print(conv_report.overall_status, conv_report.total_episodes, conv_report.elapsed_s)

# 校验 v2.1 / v3.0（默认抽检 3 条；check_all_episodes=True 执行全量检查）
insp_report = inspect_lerobot_dataset(
    "/path/to/dataset_v21",
    config=InspectConfig(sample_episodes=3, check_all_episodes=False),
)
print(insp_report.codebase_version, insp_report.overall_status)
```

---

## 开发与测试

```bash
uv run pytest -v
uv run ruff check .
```
