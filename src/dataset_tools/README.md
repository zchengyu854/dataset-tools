# `dtools` 使用手册

`dtools` 是 [`Dataset_Tools`](../../README.md) 的命令行与 Python API 工具集，覆盖基础内容检测、双目审计/投影/校正以及 LeRobot 数据集校验与转换。完整参数可随时通过 `dtools <子命令> --help` 查看。

## 1. 命令与目录总览

| 命令 | 源码目录 | 用途 |
| --- | --- | --- |
| `dtools inspect` | `basic/` | 扫描任意文件或目录，列举模态参数并推荐下一步命令 |
| `dtools audit` | `analysis/stereo/` | 双目数据集 5 维体检，输出终端摘要、JSON 与 HTML 报告 |
| `dtools check-projection` | `analysis/stereo/` | 将左相机 3D 点投影到原图与校正图并与标注比对 |
| `dtools stereo rectify` | `analysis/stereo/` | 校正导出普通双目视频、SBS/TB 拼接视频或 LeRobot 双目数据集 |
| `dtools lerobot inspect` | `analysis/lerobot/` | LeRobot v2.1 / v3.0 统一校验与质量分析 |
| `dtools lerobot convert` | `convert/lerobot/` | LeRobot v2.1 ↔ v3.0 双向格式转换 |
| `dtools version` | `cli.py` | 查看当前工具版本 |

`dataset_tools.lerobot` 作为对外兼容入口保留，内部转发到 `analysis/lerobot/` 与 `convert/lerobot/`。

---

## 2. 基础内容检测：`dtools inspect`

面向未知文件或目录做只读、秒级盘点，不打分、不修改源数据：

- **只读头与抽样**：仅读取文件头、Parquet Footer、NumPy Header 与同构组首/中/尾抽样（默认 3 个），只报空文件、损坏文件和同组结构不一致。
- **全量可见**：未深度解析的扩展名（如 `.h5`、`.bag`、`.mcap`、`.pcd`、`.wav`、`.zip`）也会按扩展名汇总数量、体积和示例路径。
- **自动预检**：发现标定文件或 3D 投影相关表格时，自动检查是否满足 `dtools check-projection` 运行条件，就绪时直接给出可复制命令。

| 类别 | 识别格式与提取摘要 |
| --- | --- |
| 视频 | `.mp4 .mkv .avi .mov .webm .m4v .ts`：分辨率、编码、像素格式、FPS、帧数、时长、音轨 |
| 图像 / 深度图 | `.png .jpg .jpeg .bmp .webp .tif .tiff .pgm .ppm .gif`：尺寸、模式、位深、深度值域 |
| 表格 / 列式 | `.parquet .pq .csv .tsv .xlsx .xlsm`：行列数、压缩、Sheet、列 Schema |
| 结构化数据 | `.json .jsonl .ndjson .yaml .yml .xml`：根类型、键集合；LeRobot `meta/info.json` 列出全部特征 |
| NumPy / 标定 / 时间戳 / 文本 | `.npy .npz` 形状与类型；标定模型与基线；时间戳单位/跨度/等效帧率；文本行数与首行预览 |

```bash
dtools inspect /path/to/raw_dataset                       # 汇总视图
dtools inspect /path/to/raw_dataset -v                    # 展开完整 Schema、嵌套键、标定参数与样本
dtools inspect /path/to/nested_root -d 4 --samples 5      # 控制目录深度与抽样数（--include-hidden 含隐藏文件）
```

---

## 3. 双目体检、投影审计与校正导出

### 3.1 双目数据集体检：`dtools audit`

输出终端摘要、JSON 与离线交互式 HTML 报告（内嵌原图/校正图水平辅助线对比），涵盖 5 项检查：

1. **目录清单**：关键文件角色与大小，大目录按扩展名聚合。
2. **标定与基线**：支持 Kalibr、OpenCV YAML/XML、JSON/YAML、KITTI TXT；原生支持针孔（`radtan`）、鱼眼（`equidistant`）和 Double Sphere（`ds`）校正，`eucm` / `omni` 支持解析并通过 `register_rectifier` 扩展。
3. **左右视频与黑边**：PyAV 全量扫描包计数与时间戳，支持独立双视频与 SBS/TB 拼接视频，抽样检测静态黑边；视频大于标定分辨率时中心裁剪后校正，小于则报错。
4. **时间戳同步**：支持外置 CSV/TXT/JSON 或回退视频 PTS，自动推断单位，检查倒退、跳帧和左右同步偏差/漂移。
5. **校正对比与反推诊断**：抽取高纹理帧评估极线误差、正视差比例、共同有效 ROI 与网格覆盖；异常时自动试探外参取逆、平移取反和左右目互换。

```bash
dtools audit /path/to/stereo_dataset
dtools audit /path/to/datasets_parent --batch -o ./audit_reports/batch_run
dtools audit /path/to/seq --stereo stereo.mp4 --layout sbs --calib camchain.yaml --frame 120
dtools audit /path/to/seq --profile my_rig_profile.yaml --strict
```

可选 `profile.yaml` 示例：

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
  align_p95_warn_px: 6.0
```

### 3.2 3D 点投影审计：`dtools check-projection`

支持**单帧图片模式**（输出 `projection.csv`、`rectified.png`、`raw_overlay.png`、`rectified_overlay.png`）与**数据集目录模式**（纯数值检查，只写 `projection.csv`）。

| 输入 | 数据集目录模式 | 单帧图片模式 |
| --- | --- | --- |
| 3D 点表（必需） | `projection_points.csv`：`frame_index,id,x,y,z` | `points.csv`：`id,x,y,z` |
| 原图标注（可选） | `projection_raw_labels.csv`：`frame_index,id,u,v` | `raw.csv`：`id,u,v` |
| 校正图标注（可选） | `projection_rect_labels.csv`：`frame_index,id,u,v` | `rect.csv`：`id,u,v` |
| 帧清单（可选） | `projection_frames.csv`：`frame_index` | - |

- 支持针孔（`none` / `zero` / `radtan` / `rational_polynomial`）、鱼眼（`equidistant`）与原生 Double Sphere（`ds`）。
- `--crop x0,y0,w,h` 指定校正后裁剪区域，`--threshold` 设置像素误差阈值，`--extrinsics` 指定外参方向。
- 目标输出已存在时默认停止，可更换目录或加 `--overwrite`。

```bash
dtools check-projection left.png --calib calib.yaml --points points.csv \
  --raw-labels raw.csv --rect-labels rect.csv --crop 20,10,251,181 --threshold 2 -o ./projection_out

dtools check-projection /path/to/dataset_dir -o ./projection_out
```

### 3.3 双目校正导出：`dtools stereo rectify`

支持 3 种输入：**普通双目目录**、**SBS/TB 拼接视频文件**、**LeRobot 双目数据集**（含 `meta/info.json` 时自动识别，此时 `--left` / `--right` 为视频特征名）。

- 默认输出到同级 `<name>_rectified`，先写临时目录再原子发布，不修改源数据。
- 默认 `--alpha 0.0`、`--vcodec libx264`、`--pix-fmt yuv420p`、`--crf 18`，默认关闭 `--crop-valid-roi`。
- 画面大于标定分辨率时中心裁剪，小于则报错不缩放；严格核验左右目帧数与帧率（LeRobot 模式同时核验元数据 `fps`），不一致时拒绝导出。
- 输出含校正视频与 `rectify_metadata.json`；LeRobot 模式会复制整个数据集并同步更新 `meta/info.json` 与标定引用。

```bash
dtools stereo rectify /path/to/stereo_dataset
dtools stereo rectify /path/to/stereo_sbs.mp4 --layout sbs --calib camchain.yaml -o ./sbs_rectified
dtools stereo rectify /path/to/lerobot_stereo --left observation.images.left --right observation.images.right \
  --crop-valid-roi --overwrite -o ./lerobot_stereo_rectified
```

---

## 4. LeRobot 转换与校验：`dtools lerobot`

基于 `pyarrow` + 内置 `PyAV` 纯原生实现，**无需安装 `lerobot` 或系统 `ffmpeg`**，支持 AV1、H.264、HEVC、VP9 等编码。

### 4.1 双向格式转换：`dtools lerobot convert`

- **双向自动识别**：`--from-version` 与 `--to-version` 默认均为 `auto`（v3.0 → v2.1，v2.1 → v3.0），同版本转换直接报错。
- **非破坏性原子发布**：默认输出到同级 `<name>_<to_version>`，先写临时目录完成后再原子移动，不修改源目录，已有输出需显式传 `--overwrite`。
- **智能视频处理**：`--video-mode auto`（默认）在关键帧与参数兼容时走无损拷贝/拼接，否则自动回退帧精确重编码；支持 `--vcodec` 与 `--workers`。
- **严格校验保障**：转换前强制检查必需字段与索引列连续性（`--no-verify` 也不跳过）；默认转换后自动抽检校验，校验 `FAIL` 不发布输出并返回退出码 1。`--strict` 下缺失/非法 stats 或非法任务类型直接中止转换。

```bash
dtools lerobot convert /path/to/dataset_v3
dtools lerobot convert /path/to/dataset_v21 -o /path/to/dataset_v3 --to-version v3.0 --strict
dtools lerobot convert /path/to/dataset_v3 -o /path/to/v21_h264 --video-mode reencode --vcodec libx264
dtools lerobot convert /path/to/datasets_parent --batch -o /path/to/output_root
```

### 4.2 数据集校验：`dtools lerobot inspect`

按三个层次检查，未执行的检查及原因会记录在报告的 `not_checked` 中：

- **全量快检**：校验 `meta/info.json`（含 `fps`、必需字段声明、特征 `names` 与 `splits`）、任务表与空/占位任务、episode 连续性与长度、stats 覆盖率/count/分位数、数据/视频文件存在性与未引用多余文件。
- **抽检深检**（默认首/中/尾 3 条，`--sample-episodes` 可调）：校验 parquet 行数与索引列、特征 shape/dtype、null/NaN/Inf、时间戳对齐、动作冻结/空闲/死通道/饱和/尖峰/接近冻结/全零、动作-状态错位、episode stats 一致性、视频真实帧率/帧数（兼容 `info` 与 `video_info`），以及辅助轨迹、音频完整性和双目边界同步/随附标定。
- **扩展模式**：
  - `--all`：全量检查所有 episode，额外检查精确/近似重复数值轨迹并核对全局 `meta/stats.json`。
  - `--decode`：抽样解码视频/图片，检查黑屏、冻帧、模糊、分辨率、相机接反/视角变化，并对双目首帧做对齐检查。
  - `--profile checks.yaml`：配置物理范围、跳变上限、夹爪通道和跟踪通道。

```bash
dtools lerobot inspect /path/to/dataset
dtools lerobot inspect /path/to/dataset --all --decode --profile checks.yaml -o inspect_report.json --strict
dtools lerobot inspect /path/to/datasets_parent --batch --all -o batch_inspect.json
```

可选 `checks.yaml` 示例（范围可写单值或逐通道列表）：

```yaml
limits:
  action:
    min: [-3.14, -3.14, 0.0]
    max: [3.14, 3.14, 1.0]
    max_delta: 0.5
gripper_dims: [2]
tracking_pairs: [[0, 0]]
```

---

## 5. Python API

```python
from dataset_tools import (
    RawInspectConfig,
    audit_batch,
    audit_dataset,
    convert_lerobot_batch,
    convert_lerobot_dataset,
    inspect_lerobot_batch,
    inspect_lerobot_dataset,
    inspect_raw_dataset,
)
from dataset_tools.analysis.stereo.rectify_export import rectify_stereo, render_rectify_report
from dataset_tools.lerobot import ConvertConfig, InspectConfig, VideoSplitMode

raw_report = inspect_raw_dataset("/path/to/raw_dataset", RawInspectConfig(max_depth=3))
audit_report = audit_dataset("/path/to/stereo_dataset")
rect_report = rectify_stereo("/path/to/stereo_dataset", "/path/to/rectified", crop_valid_roi=False)

conv_report = convert_lerobot_dataset(
    "/path/to/dataset_v3",
    "/path/to/dataset_v21",
    config=ConvertConfig(video_mode=VideoSplitMode.AUTO, verify_all=False),
)
insp_report = inspect_lerobot_dataset(
    "/path/to/dataset_v21",
    config=InspectConfig(sample_episodes=3, check_all_episodes=False),
)
```
