# `dtools` 使用手册

`dtools` 是 [`Dataset_Tools`](../../README.md) 提供的命令行与 Python API 工具集。代码按三类放置：**基础功能**、**后续数据分析**、**非数据分析**。命令覆盖**通用原始数据基础检测（`dtools inspect`）**、**双目视觉数据集体检（`dtools audit`）**、**3D 点投影审计（`dtools check-projection`）**、**双目校正导出（`dtools stereo rectify`）**与 **LeRobot 数据集格式转换 / 校验（`dtools lerobot`）**。

## 代码分类

| 分类 | 目录 | 对应命令 |
| --- | --- | --- |
| 基础功能 | `basic/` | `dtools inspect` |
| 后续数据分析 | `analysis/stereo/` | `dtools audit`、`dtools check-projection`、`dtools stereo rectify` |
| 后续数据分析 | `analysis/lerobot/` | `dtools lerobot inspect` |
| 非数据分析 · 转换 | `convert/lerobot/` | `dtools lerobot convert` |
| 非数据分析 · 报告 | `report/` | 各命令的终端 / HTML / JSON 输出 |
| 非数据分析 · 公共 | `common/` | 时间戳解析、发现规则、告警模型、抽样辅助 |
| 命令入口 | `cli.py` | `dtools` |

`dataset_tools.lerobot` 仍作为对外兼容入口，内部转发到 `analysis/lerobot` 与 `convert/lerobot`。

## 命令总览

| 命令 | 分类 | 用途 |
| --- | --- | --- |
| `dtools inspect` | 基础功能 | 秒级扫描任意文件/目录，仅读文件头与少量抽样，分类列举全部原始数据信息与参数，识别形态并推荐下一步命令；有投影相关文件时预检 `check-projection` 能否运行 |
| `dtools audit` | 后续数据分析 | 双目视觉数据集 5 维体检（清单、标定/基线、视频/黑边、时间戳同步、原图 vs 校正图交互式 HTML 报告） |
| `dtools check-projection` | 后续数据分析 | 将左相机坐标系下的 3D 点投影到原图和校正图，并与标注比较 |
| `dtools stereo rectify` | 后续数据分析 | 将普通双目视频、SBS/TB 拼接视频或 LeRobot 双目数据集校正为标准输出，不修改源数据 |
| `dtools lerobot inspect` | 后续数据分析 | LeRobot **v2.1 / v3.0** 统一体检与校验（默认抽检首/中/尾 3 条，`--all` 支持全量校验） |
| `dtools lerobot convert` | 非数据分析 · 转换 | LeRobot 格式转换（支持标准 **v2.1 ↔ v3.0**，内置 PyAV 智能视频切分/拼接，非破坏性输出与批量转换） |
| `dtools version` | 工具信息 | 查看当前工具版本 |

安装完项目依赖（`uv sync --frozen`）后，可通过 `dtools --help` 或 `uv run dtools --help` 查看完整帮助。

---

## 1. 基础功能 · 通用原始数据基础检测：`dtools inspect`

面向任意未知原始文件、单数据集目录或多层嵌套目录，先客观清点并分类“**数据里到底有什么**”，再按提示进入第二阶段专项分析：

- **秒级探测**：基于 `os.scandir` 遍历，所有模态仅读取容器/文件头、Parquet Footer、NumPy Header 与同构分组首/中/尾抽样（默认 3 个），无需逐文件全量解码。
- **客观边界**：只提示硬性读取/结构异常（`EMPTY_FILE` 0 字节空文件、`UNREADABLE_FILE` 文件头损坏、`GROUP_INCONSISTENT` 同组分辨率/编码/Schema/Shape 不一致），不做阈值化质检打分。
- **全量可见**：未深度解析的扩展名（如 `.h5`、`.bag`、`.mcap`、`.pcd`、`.wav`、`.zip` 等）同样按扩展名列出数量、总大小、格式提示与路径示例，绝不静默遗漏。
- **投影预检**：目录中有标定文件或 3D 投影表格时，自动判断能否运行 `dtools check-projection`，详见下文“3D 投影就绪检查”。

### 支持模态与提取参数一览

| 类别 | 识别扩展名 | 默认视图列举信息 | 追加 `-v` 额外展开 |
| --- | --- | --- | --- |
| **视频** | `.mp4 .mkv .avi .mov .webm .m4v .ts` | 容器/分辨率/编码/像素格式/FPS/帧数（头或估算）/时长/码率/音轨/一致性 | 容器格式、色域/色彩范围、各流明细 |
| **图像 / 深度图** | `.png .jpg .jpeg .bmp .webp .tif .tiff .pgm .ppm .gif` | 格式/尺寸/色彩模式/通道/位深、16-bit 或浮点深度图值域与非零比例、一致性 | EXIF/PNG info 键、抽样文件逐条参数 |
| **表格 / 列式** | `.parquet .pq .csv .tsv .xlsx .xlsm` | 行数（大 CSV 估算标注）/列数/压缩/Sheet 数/列 Schema 摘要/一致性 | 完整 `(列名, 类型)` 清单、Parquet 元数据键、Sheet 表头、前 3 行样本 |
| **结构化配置/数据** | `.json .jsonl .ndjson .yaml .yml .xml` | 根类型/条目数/顶层键或 XML 子标签统计/一致性（同系列文件才比较顶层键，例如 `cam0.json`/`cam1.json`）；LeRobot `meta/info.json` 完整列出全部 `features`（`dtype`/`shape`/`names`，视频元数据同时读取 `info` 与官方 `video_info`） | 嵌套键路径与值类型（最多 4 层）、XML 根属性、前 2 条样本预览 |
| **NumPy 数组** | `.npy .npz` | 纯头信息列出全部数组名、`shape`、`dtype`、一致性 | 小数组（≤10MB）`min/max/mean/nan_count` 与 Fortran 序标记 |
| **相机标定** | 命中标定规则的 `.yaml/.yml/.json/.xml/.txt` | 标定格式、相机/畸变模型、分辨率、参数个数、基线（米）、外参约定、可校正 / 后端（原生 Double Sphere 显示为 `是 (native_double_sphere)`） | 左右目 `fx/fy/cx/cy`、畸变向量 `D`、外参矩阵 `R` 与平移向量 `t`；`double_sphere` 另含 `xi`/`alpha` |
| **时间戳** | 命中时间戳规则的 `.csv/.tsv/.txt/.json/.jsonl` | 流名称、条数（大文件明确显示“已抽样 N 条 \| 总量未知”）、推断单位与置信度、完整时长或样本跨度、等效帧率（抽样标注“约”） | 起止原始值（抽样标注 `sampled`）与表头字段 |
| **纯文本 / 其他** | `.txt .md .ini .toml ...` 及任意其余扩展名 | 文本行数与首行预览；其他文件按扩展名汇总数量/体积/格式提示/示例路径 | 更多预览行与路径示例 |

### 常用命令与参数速查

```bash
# 快速扫描任意目录或单文件（默认汇总视图）
dtools inspect /path/to/raw_dataset
dtools inspect /path/to/single_file.parquet

# 展开完整列 Schema、嵌套键、标定矩阵 K/D/R/t 与样本预览
dtools inspect /path/to/raw_dataset -v

# 控制目录树展开层级与同构文件组抽样数
dtools inspect /path/to/nested_root --depth 4 --samples 5 --include-hidden
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-v, --verbose` | `False` | 展开完整列 Schema、嵌套键明细、标定矩阵数值（K/D/R/t）与样例行预览 |
| `-d, --depth` | `3` | 目录树展开最大层级（`1..10`） |
| `--samples` | `3` | 同构文件组抽样探测数量（首/中/尾，`1..20`） |
| `--include-hidden` | `False` | 包含以 `.` 开头的隐藏文件与目录（默认跳过并统计数量） |

### 终端输出示例（片段）

```text
╭───────────────────────────── Raw Dataset Basic Inspection (Stage 1) ─────────────────────────────╮
│ so100_pick_cube_v3  |  形态: LeRobot v3.0 数据集                                                 │
│ 路径 (目录): /path/to/so100_pick_cube_v3                                                         │
│ 规模: 3 文件 · 6 子目录 · 5.69 KB  |  耗时: 0.002s                                               │
│ 识别依据: 检测到 meta/info.json (codebase_version=v3.0)；共声明 5 个特征字段                     │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
so100_pick_cube_v3/  直属 0 / 总计 3 文件 · 5.69 KB  (.parquet×1, .json×1, .mp4×1)
├── data/  1 文件 · 1.13 KB  (.parquet×1)
├── meta/  1 文件 · 1.11 KB  (.json×1)
└── videos/  1 文件 · 3.45 KB  (.mp4×1)
...
╭─────────────────────────────────────────── 下一步建议 ───────────────────────────────────────────╮
│ 展开完整列 Schema / 嵌套键 / 标定矩阵数值 / 样例行: 追加 -v 参数                                 │
│ 可继续执行第二阶段专项分析:                                                                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
dtools lerobot inspect /path/to/so100_pick_cube_v3
dtools lerobot convert /path/to/so100_pick_cube_v3
```

推荐命令在“下一步建议”框下方逐条输出，每条占一行，窄终端下也不会插入换行或边框，可直接复制执行。

### 3D 投影就绪检查

扫描目录时，只要发现标定文件（含命中标定规则但解析失败的文件）或 3D 投影相关表格，`dtools inspect` 就会自动预检能否运行 `dtools check-projection`，无需额外参数。无关目录和单文件输入不显示这部分内容。预检只读，不计算投影坐标，也不写输出文件。

**文件识别**：按 3D 点表的列判断投影模式。推荐使用下表中的文件名并放在目录根部；其他文件名的 CSV 也会按表头列识别。

| 输入 | 数据集目录模式 | 单帧图片模式 |
| --- | --- | --- |
| 3D 点表（必需） | `projection_points.csv`：`frame_index,id,x,y,z` | `points.csv`：`id,x,y,z`（不含 `frame_index`） |
| 原图标注（可选） | `projection_raw_labels.csv`：`frame_index,id,u,v` | `raw.csv`：`id,u,v` |
| 校正图标注（可选） | `projection_rect_labels.csv`：`frame_index,id,u,v` | `rect.csv`：`id,u,v` |
| 帧清单（可选） | `projection_frames.csv`：`frame_index` | - |
| 原始左图 | 不需要 | 必需。优先选文件名带左目标记的图片（如 `left.png`、`cam0.png`）；没有时取唯一一张未标记左右的图片 |
| 双目标定（必需） | 沿用双目标定发现规则 | 沿用双目标定发现规则 |

- 自定义文件名的标注表请在名称中带上 `raw` 或 `rect`，以便区分原图和校正图。单帧图片模式下，若只有一张未区分的标注表且没有其他原图标注表，会按原图标注处理。
- 按表头识别只覆盖抽样到的表格（受 `--samples` 限制）。根目录下的四个 `projection_*.csv` 以及 `points.csv`、`raw.csv` 即使未被抽中也会检查；表格较多时可调大 `--samples`，以免漏掉 `rect.csv` 等其他表格。`projection.csv`、`rectified.png`、`raw_overlay.png`、`rectified_overlay.png` 视为输出产物，不参与识别。
- 同一类表格或原始左图找到多个候选，或同时存在两种模式的点表时，预检会报告无法唯一确定。此时可手动执行 `dtools check-projection` 并显式指定文件。
- 已识别的投影表格按各自角色单独比较一致性，点表与标注表列数不同不会触发 `GROUP_INCONSISTENT`。普通 CSV 仍按原规则检查。

**检查内容**：

- 标定：复用 `dtools check-projection` 的校验规则（相机与畸变模型、左右目分辨率、内参、外参和立体校正），报错原因与实际执行一致。有效的 Kalibr `ds` / `double_sphere` 标定视为可运行；`alpha>1`、`xi<=-1`、畸变系数非空或内参数量不对时，未就绪原因与 `check-projection` 报错原文一致。标定文件存在但解析失败时，会列出该文件和解析失败原因。
- 表格：检查表头和前 3 行数据，包括字段数、`frame_index`、空 `id`、重复记录以及坐标是否为数值。
- 原始左图（仅单帧图片模式）：解码选中的图片，要求为 8 位且分辨率与左目标定一致。

**结果**：

- 可运行：显示模式和识别到的输入，并在“下一步建议”下方给出单行命令。目录模式下，自定义文件名的点表和标注表会自动带上 `--points`、`--raw-labels`、`--rect-labels`；单帧图片模式会带上 `--calib`、`--points` 和已识别的标注参数。复制后可直接执行，也可追加 `-o`、`--crop`、`--threshold` 等参数。
- 暂不可运行：在“3D 投影未就绪原因”中分别列出“缺少”的输入和“不达标”的条件，不推荐投影命令。

预检不扫描整张表。第 3 行之后的错误数据，以及目录模式下所有输入表都只有表头等情况，仍会在实际执行 `dtools check-projection` 时报告。

```text
            3D 投影就绪检查
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ 项目     ┃ 内容                      ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ 状态     │ 可运行（数据集目录模式）  │
│ 双目标定 │ calib.json                │
│ 3D 点表  │ projection_points.csv     │
│ 原图标注 │ projection_raw_labels.csv │
└──────────┴───────────────────────────┘
╭───────────────────────────────── 下一步建议 ─────────────────────────────────╮
│ 展开完整列 Schema / 嵌套键 / 标定矩阵数值 / 样例行: 追加 -v 参数             │
│ 可继续执行第二阶段专项分析:                                                  │
╰──────────────────────────────────────────────────────────────────────────────╯
dtools check-projection /path/to/projection_dataset
```

```text
     3D 投影就绪检查
┏━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ 项目     ┃ 内容       ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━┩
│ 状态     │ 暂不可运行 │
│ 原始左图 │ left.png   │
│ 3D 点表  │ points.csv │
│ 原图标注 │ raw.csv    │
└──────────┴────────────┘
╭───────────────────────────── 3D 投影未就绪原因 ──────────────────────────────╮
│ 缺少:                                                                        │
│   · 缺少双目标定文件                                                         │
╰──────────────────────────────────────────────────────────────────────────────╯
```


### Python API（基础内容检测）

```python
from dataset_tools import RawInspectConfig, inspect_raw_dataset

report = inspect_raw_dataset("/path/to/raw_dataset", RawInspectConfig(max_depth=3))
print(report.dataset_shape.dataset_type, report.total_files, report.elapsed_s)

# 3D 投影就绪检查结果；未发现投影相关文件时为 None
readiness = report.projection_readiness
if readiness is not None:
    print(readiness.ready, readiness.mode, readiness.suggested_command)
    print(readiness.missing_items, readiness.issues)
```

`report.projection_readiness` 的类型是 `dataset_tools.basic.ProjectionReadinessReport`：

| 字段 | 说明 |
| --- | --- |
| `ready` | 是否可以运行 `dtools check-projection` |
| `mode` | `dataset`、`image`，无法确定时为 `unknown` |
| `calib_path` / `image_path` / `points_path` / `raw_labels_path` / `rect_labels_path` / `frames_path` | 识别到的输入路径（相对扫描目录），未识别到时为 `None` |
| `missing_items` / `issues` | 缺少的输入 / 不达标的原因 |
| `suggested_command` | 就绪时的推荐命令（同时加入 `report.dataset_shape.suggested_commands`），否则为 `None` |

---

## 2. 后续数据分析 · 双目数据集体检：`dtools audit`

一键检查 5 项核心指标并生成终端摘要、JSON 与自包含交互式 HTML 报告（内嵌原图/校正图水平辅助线对比）：

1. **目录与文件清单**：关键文件角色与大小；大目录（默认 `> 50` 个文件）按扩展名聚合统计。
2. **标定模型与基线（米）**：支持 Kalibr `camchain.yaml`、OpenCV YAML/XML、JSON/YAML、KITTI TXT。原生支持针孔（`radtan`）、鱼眼（`equidistant`）与 Double Sphere（Kalibr `ds` / `double_sphere`）校正。Kalibr Double Sphere 内参顺序为 `[xi, alpha, fx, fy, cx, cy]`，合法范围为 `-1 < xi <= 1`、`0 <= alpha <= 1`、`fx > 0`、`fy > 0`，且 `distortion_model` 为 `none` 或 `zero`、畸变系数为空。通用 JSON/YAML 也可写 `K` 或 `fx,fy,cx,cy` 再加 `xi`/`alpha`。无效 Double Sphere 报 `CALIB_DOUBLE_SPHERE_INVALID`。`eucm` / `omni` 仍可解析参数，但默认不能直接校正，可通过 `register_rectifier` 注册插件。
3. **左右视频与黑边检测**：基于 PyAV 精确统计帧数、编码、像素格式、CFR/VFR，支持独立双视频与 SBS/TB 拼接单视频，均匀抽样 16 帧检测上下左右静态黑边与圆角暗角。视频包计数与时间戳保持全量扫描。当左右目尺寸相同且均不小于标定分辨率、但与标定不完全一致时，按标定尺寸做中心裁剪后再校正，并在报告中记录 `center_crop_box`；宽或高任一边小于标定、左右目尺寸不同或标定尺寸无效时，报 `VIDEO_CALIB_RES_MISMATCH`（`FAIL`），不会自动缩放。
4. **时间戳与左右同步**：支持外置 CSV/TXT/JSON 或回退视频容器 PTS；自动推断单位（`s/ms/us/ns`），检测最小/中位/最大间隔、倒退（`dt <= 0`）、跳帧及左右同步偏差/漂移。
5. **原图 vs 校正图肉眼抽检 & 外参反推诊断**：自动避开黑屏/模糊帧抽取高纹理帧，输出原图、校正图（`alpha=0` 裁黑边 / `alpha=1` 全视野可切换）及稀疏特征匹配叠加（$|Δy|$ 极线误差与正视差比例）。校正使用与导出相同的针孔 / 鱼眼 / 原生 Double Sphere 后端。报告记录共同有效 ROI（左右目重映射后均有效的内接矩形）、4x3 网格覆盖（`0..12`）和 P95 垂直误差。对齐判定规则：匹配数 `< 8` 或网格覆盖 `< 4` 为匹配不足待定；否则 P95 `|Δy| > 12` px 为失败、`> 6` px 为告警，其余为通过。这四个阈值可在 profile 的 `thresholds` 中用 `align_min_matches`、`align_min_cells`、`align_p95_warn_px`、`align_p95_fail_px` 调整。终端将 `warn`/`fail` 显示为“错位告警”。原有中位极线误差阈值仍为告警 `1.0` px、失败 `3.0` px。匹配充足时，`dtools audit` 的对齐判定取 P95 与中位误差两者中更严重的一级。当 P95 判定为告警或失败、且中位极线告警未触发时，新增 `WARN` `STEREO_ALIGNMENT_P95_WARN`。匹配不足不新增该告警。异常时后台自动试探外参取逆（$T_{RL} \leftrightarrow T_{LR}$）、平移符号取反、左右目互换并给出诊断提示。

### 常用命令

```bash
# 单目录体检（默认输出到 ./audit_reports/<目录名>/，不修改原始数据）
dtools audit /path/to/stereo_dataset

# 批量扫描父目录下所有序列，生成汇总 index.html + summary.csv/json
# 各序列详报位于 <output>/sequences/<序列相对路径>/；脚本应读取 summary.json/summary.csv 的 report_html_rel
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
  align_p95_warn_px: 6.0
```

### Python API（双目体检）

```python
from dataset_tools import audit_dataset, audit_batch

report = audit_dataset("/path/to/stereo_dataset")
print(report.overall_status, report.calibration.baseline_m)
```

### 3D 点投影审计：`dtools check-projection`

支持**单帧图片模式**（输出 CSV、两张叠图和一张校正图）与**数据集目录模式**（纯数值检查，只写 `projection.csv`，不打开或解码媒体文件）。不确定目录是否满足条件时，可先运行 `dtools inspect <目录>` 查看 3D 投影就绪检查结果。

```bash
# 单帧图片模式
dtools check-projection left.png --calib calib.yaml --points points.csv \
  --raw-labels raw.csv --rect-labels rect.csv \
  --crop 20,10,251,181 --threshold 2 -o ./projection_out

# 数据集目录模式（纯数值，不生成 PNG）
dtools check-projection /path/to/dataset_dir -o ./projection_out
# 可显式覆盖标定、点表或标注表，并支持 --crop / --threshold / --overwrite / --extrinsics
dtools check-projection /path/to/dataset_dir --calib calib.yaml --points pts.csv \
  --crop 20,10,251,181 --threshold 2 -o ./projection_out
```

最小数据集目录示例（无需图片或视频）：

```text
dataset_dir/
├── calib.json                    # 或 camchain.yaml 等（沿用双目标定发现规则，可 --calib 覆盖）
├── projection_points.csv         # 必需：frame_index,id,x,y,z（左相机坐标系，可 --points 覆盖）
├── projection_raw_labels.csv     # 可选：frame_index,id,u,v（原图坐标，可 --raw-labels 覆盖）
├── projection_rect_labels.csv    # 可选：frame_index,id,u,v（最终裁剪后校正图坐标，可 --rect-labels 覆盖）
└── projection_frames.csv         # 可选：frame_index（声明需检查的帧清单）
```

- `points.csv`（图片模式）为左相机坐标系下的 `id,x,y,z`，可选的 `--raw-labels` 和 `--rect-labels` 为 `id,u,v`。数据集模式按 `(frame_index, id)` 严格对齐，`frame_index` 必须为零基非负整数，不同帧可复用同一 ID；同帧重复或格式非法时给出文件和行号诊断。
- 数据集模式输出 `projection.csv` 以 `frame_index,input_status` 开头，后接与单图模式相同的投影列，并按数字 `frame_index`、再按 `id` 排序。正常点 `input_status=present`；仅出现在 `projection_frames.csv` 或标签表中的记录标记为 `input_status=missing_3d`（保留已有标签坐标）。未提供 `projection_frames.csv` 时只检查点表和标签实际出现的帧，不推断中间缺失帧。
- 数据集模式只管理 `projection.csv`，不生成也不覆盖/清理输出目录中已有的 PNG。原图边界按左目标定分辨率判定，**不核验实际媒体尺寸、不推断缺失 3D 点、不检查遮挡**。
- 两种模式共用数学与判定规则：支持 `pinhole` 搭配 `none`、`zero`、`radtan`、`rational_polynomial`，`fisheye+equidistant`，以及原生 `double_sphere`（`ds`）。校正使用 `alpha=0` 或 `balance=0`。鱼眼只投影前半球。Double Sphere 原图投影使用有效域检查（`w1`/`w2`、`z > -w2*d1` 且分母非零）；域外点状态为 `outside_model_domain`。`z<=0` 的点只要仍在 Double Sphere 有效域内仍可投影。
- 左右目标定分辨率必须相同，图片模式下原图分辨率必须与左目标定一致。标定需满足正焦距、零斜切和有效旋转矩阵 `R`。`--crop` 是校正后的裁剪矩形 `x0,y0,width,height`，默认使用完整画布。
- `projection.csv` 分别记录原图 `raw_*`、裁剪前校正图 `rect_*` 和裁剪后 `crop_*` 的坐标与状态，可算出的越界像素坐标也会保留。偏移为计算值减标注值，误差大于 `--threshold` 时记为 `exceeded`，缺少标注时记为 `偏移未验证`。
- 图片模式同时输出 `rectified.png`、`raw_overlay.png` 和 `rectified_overlay.png`。目标输出文件已存在时会停止，可更换目录或加 `--overwrite`。
- 发布期间会在输出目录创建 `.projection.lock`，同一目录的其他 `check-projection` 调用会立即报占用。若进程被强制终止，锁会保留。请先用 `pgrep -af 'check-projection|check_projection'` 并核对调用该 API 的脚本，确认没有相关进程在运行，再检查输出目录中 `.projection-*/backup/` 是否留有旧报告并按需恢复，最后删除 `.projection.lock`。

### 双目校正导出：`dtools stereo rectify`

将双目视频校正为标准输出。源视频和源数据集不会被改写；结果先写入临时目录，成功后再原子发布。默认输出到源路径同级 `<name>_rectified`（视频文件则为 `<stem>_rectified`）。`--calib` / `--left` / `--right` / `--stereo` 的相对路径先按当前工作目录解析，找不到时再相对源目录解析。LeRobot 模式下 `--left` / `--right` 是特征名，不是文件路径。

支持三种输入：

1. **普通目录**：自动发现左右目视频或一条 SBS/TB 拼接视频，以及标定文件。
2. **拼接视频文件**：默认按 SBS/TB 处理；若同时给出 `--left` 和/或 `--right`，则按分离左右目处理。单独文件加 `--layout separate` 且未给左右目路径会报错。
3. **LeRobot 数据集**：目录中存在 `meta/info.json` 时进入该模式。只配对 `dtype=video` 的左右目特征，跳过腕部/手部/夹爪/手臂相机。可用 `--left` / `--right` 指定特征名。

```bash
# 普通目录：分离左右目，默认输出到同级 <name>_rectified
dtools stereo rectify /path/to/stereo_dataset

# 指定输出目录、标定与校正参数
dtools stereo rectify /path/to/stereo_dataset -o /path/to/stereo_dataset_rectified \
  --calib camchain.yaml --alpha 0 --overwrite

# SBS 拼接视频
dtools stereo rectify /path/to/stereo_sbs.mp4 \
  --layout sbs --calib camchain.yaml -o /path/to/sbs_rectified

# LeRobot 双目数据集；--left/--right 为特征名
dtools stereo rectify /path/to/lerobot_stereo_dataset \
  --left observation.images.left --right observation.images.right \
  -o /path/to/lerobot_stereo_dataset_rectified
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-o, --output` | 同级 `<name>_rectified` | 输出目录 |
| `--calib` | 自动发现 | 标定文件；相对路径规则见上 |
| `--left` / `--right` | 自动发现 | 普通模式为视频路径；LeRobot 模式为特征名 |
| `--stereo` | 自动发现 | 拼接单视频路径（SBS/TB）；LeRobot 模式不支持 |
| `--layout` | `auto` | `auto` / `separate` / `sbs` / `tb` |
| `--extrinsics` | `auto` | `auto` / `T_rl` / `T_lr` |
| `--translation-unit` | `auto` | `auto` / `m` / `mm` |
| `--alpha` | `0.0` | 校正视野，范围 `[0, 1]` |
| `--crop-valid-roi` / `--no-crop-valid-roi` | 关闭 | 是否裁剪到左右目共同有效 ROI |
| `--vcodec` | `libx264` | 输出编码器 |
| `--pix-fmt` | `yuv420p` | 输出像素格式 |
| `--crf` | `18` | x264/x265 质量，范围 `[0, 51]` |
| `--overwrite` | 关闭 | 输出目录已存在时覆盖 |

处理规则：

- 支持针孔、鱼眼与原生 Double Sphere 标定。标定存在 `FAIL` 或模型不可校正时直接失败。
- 单目画面大于标定分辨率时中心裁剪到标定尺寸；宽或高任一边小于标定则报错，不会自动缩放。
- 始终计算共同有效 ROI 并写入元数据。默认不裁剪；传入 `--crop-valid-roi` 后按该 ROI 裁剪，并从 `P1`/`P2` 主点减去 ROI 原点。`yuv420p` 等 4:2:0 格式要求偶数宽高：ROI 裁剪时若宽或高为奇数，会在右侧或底部去掉 1 像素；未裁剪且输出为奇数尺寸时报错，可改用 `--crop-valid-roi` 或非 4:2:0 像素格式。
- 左右目帧数或帧率不一致时报错，不会丢帧。LeRobot 模式在写盘前按视频包时间戳核验每条双目对（v3.0 还逐 episode 核验）：左右目实际帧率须一致，且须与 `meta/info.json` 的 `fps` 及对应视频特征的 `video.fps`、`fps`（若存在）一致，容差为 `max(0.05, 2%)`。不一致时拒绝导出，即使传入 `--overwrite` 也保留已有输出。输出保持源帧率，只保留视频流，不保留音轨。默认编码 `libx264` / `yuv420p` / `crf=18`。
- 输出目录不能等于、位于或包含源路径。源视频或标定文件若落在输出目录内也会拒绝。输出已存在且未传 `--overwrite` 时报错。
- 失败时打印中文原因并以退出码 1 结束，不输出 Python 回溯。

普通模式输出：

```text
<output>/
├── left_rectified.mp4
├── right_rectified.mp4
└── rectify_metadata.json
```

LeRobot 模式会复制整个数据集，并在副本中按原特征名和相对路径重写左右目视频。同时更新 `meta/info.json` 中的视频 `shape` 与 `video.width/height/codec/pix_fmt`；若特征里已有内参字段，会改写成校正后的针孔参数。原始标定保留为 `source_params<suffix>`。若该文件就是自动发现会选中的 yaml/json 标定，则原地替换为校正后标定；否则写入 `calibrations/stereo_calib.json`，并在两个配对特征上设置 `calibration_path`。数据集根目录写入 `rectify_metadata.json`。覆盖时若目标目录不是本命令生成的结果（没有 `rectify_metadata.json`），会拒绝。

`rectify_metadata.json` 主要字段：`mode`、`source_path`、`output_dir`、`layout`、`crop_box`、`valid_roi`、`roi_crop_applied`、`even_trim`、`output_size`、`R1`/`R2`/`P1`/`P2`、`baseline_m`、`frame_count`、`fps`、`alpha`、`encoding`、`source_paths`、`calibration`、`left_output`、`right_output`、`metadata_path`、`pair`、`videos`、`notes`、`rectified_calibration`、`original_calibration_kept_as`。LeRobot 模式另含 `codebase_version`。

Python API：

```python
from dataset_tools.analysis.stereo.rectify_export import rectify_stereo, render_rectify_report

report = rectify_stereo(
    "/path/to/stereo_dataset",
    "/path/to/stereo_dataset_rectified",
    calib_path="camchain.yaml",
    crop_valid_roi=False,
)
render_rectify_report(report)
print(report.output_dir, report.output_size, report.valid_roi)
```

---

## 3. LeRobot：后续校验与格式转换（`dtools lerobot`）

基于 NVIDIA Isaac-GR00T `convert_v3_to_v2.py` 的核心转换逻辑，使用 `pyarrow` + 内置 `PyAV` 纯原生实现（**无需安装 `lerobot` 或系统 `ffmpeg`，兼容 Python 3.12**，并原生支持 AV1 / `libdav1d`、H.264、HEVC、VP9 等编码）。

### 核心特性

1. **非数据分析 · 标准 LeRobot v2.1 ↔ v3.0 双向转换**（`dtools lerobot convert`）：
   - **版本选择**：`--from-version` 默认 `auto`（读取 `meta/info.json`）；`--to-version` 默认 `auto`（v3.0 → v2.1，v2.1 → v3.0）。同版本转换会直接报错。
   - **非破坏性 & 原子落盘**：默认输出至同级 `<name>_<to_version>`（如 `<name>_v2.1` / `<name>_v3.0`，或 `-o` 指定目录），先写入临时目录完成后再原子移动，不修改源目录；拒绝目标目录与源目录相同或相互嵌套；目标已存在时需显式传 `--overwrite`。
   - **智能视频处理（`--video-mode auto`）**：
     - **v3.0 → v2.1**：基于 PyAV 扫描包头，判断每个 episode 起点是否命中关键帧且帧数对齐——命中则走**无损包级流拷贝**（支持 AV1 `opaque=True` 零重编、秒级完成），未命中（如大 GOP）则自动回退为**帧精确重编码**（默认 `libx264` + `yuv420p`，可通过 `--vcodec` 指定如 `libsvtav1` 并同步更新 `info.json` 编码字段），避免 `ffmpeg -c copy` 提前起播与帧错位问题。
     - **v2.1 → v3.0**：将同一分片内的 episode 视频用 PyAV 拼接；编码、像素格式、分辨率与帧率一致且各段起始为关键帧时走**无损包级拼接**并重写连续 PTS/DTS（`time_base` 不同时先 rescale 再 copy），否则回退为**整段重编码**。`--video-mode copy` 在不兼容时直接失败，不会静默丢帧。
   - **v3.0 → v2.1 结构映射**：
     - `meta/info.json`：`codebase_version` 更新为 `"v2.1"`，还原 `data_path` / `video_path` 模板，移除 v3.0 专属字段并重算 `total_chunks` / `total_videos`。
     - `meta/tasks.parquet` → `meta/tasks.jsonl`
     - `meta/episodes/chunk-*/file-*.parquet` → `meta/episodes.jsonl` + `meta/episodes_stats.jsonl`（严格按 NVIDIA 方式解包 `stats/*`；若缺失则写空并 `WARN`，`--strict` 下直接失败）。
     - `data/chunk-*/file-*.parquet` → `data/chunk-{chunk:03d}/episode_{ep:06d}.parquet`
     - `videos/{video_key}/chunk-*/file-*.mp4` → `videos/chunk-{chunk:03d}/{video_key}/episode_{ep:06d}.mp4`（支持 `--workers` 并行切分）。
     - 保留 `meta/stats.json`、`images/` 以及数据集根目录的 `README.md`、`.gitattributes` 等附属文件。
   - **v2.1 → v3.0 结构映射**：
     - `meta/info.json`：`codebase_version` 更新为 `"v3.0"`，写入 v3 `data_path` / `video_path` 模板，以及 `data_files_size_in_mb` / `video_files_size_in_mb`（默认 100 / 500）。
     - `meta/tasks.jsonl` → `meta/tasks.parquet`（pandas index 为任务文本，数据列仅为 `task_index`；读取端同时兼容旧的 `task` 列）。
     - `meta/episodes.jsonl` + `meta/episodes_stats.jsonl` → `meta/episodes/chunk-000/file-000.parquet`（全部 episode 元数据写入单文件，`meta/episodes/chunk_index` 与 `file_index` 固定为 0；含全局 `dataset_from_index` / `dataset_to_index`、分片索引、按文件内帧数计算的视频时间戳，以及展平的 `stats/*`；缺失 stats 时 `WARN`，`--strict` 下直接失败）。
     - 按 episode 顺序拼接 parquet 为 `data/chunk-*/file-*.parquet`；超过大小上限时滚动新文件。
     - 按 episode 顺序拼接视频为 `videos/{video_key}/chunk-*/file-*.mp4`（支持 `--workers` 并行处理独立分片）。
     - 根据 `episodes_stats.jsonl` 按 count 加权聚合生成 `meta/stats.json`，不直接复制可能过期的全局统计；并保留 `images/` 以及数据集根目录附属文件。
   - **转换前强制检查**：两个转换方向都会在发布前检查以下内容，任一异常即中止转换且不发布输出，`--no-verify` 也不会跳过：
     - `episode_index`、`frame_index`、`index`、`task_index`、`timestamp` 必须在 `meta/info.json` 中声明，并存在于每个 parquet 文件。
     - 全部 episode 的四个索引列必须是无 null 的标量整数；`episode_index` 与所属 episode 一致，`frame_index` 从 0 连续递增，`index` 按累计帧数连续递增，`task_index` 引用已定义任务。
     - 任务表中的任务文本必须是字符串，null 或非字符串会直接报错。
   - **任务字段校验**：episode 的 `tasks` 不是字符串列表时默认 `WARN` 并原样保留，`--strict` 下中止转换。
   - **统计 count 校验**：两个转换方向都会检查 stats `count` 是否为单元素正整数数组，并要求逐帧数值特征的 count 等于 episode 帧数；图像/视频统计允许抽样，episode 级只检查合法性，全局 count 需等于各 episode 之和或总帧数。异常时默认 `WARN` 并原样保留，`--strict` 下中止转换。
   - **转换后自动校验**：默认转换完成后自动调用 `inspect` 抽检 3 条（首/中/尾）验证结果，可传 `--all` 全量校验或 `--no-verify` 跳过。校验 `FAIL` 时不发布输出，报告标记未发布，CLI 默认返回退出码 1。
2. **后续数据分析 · v2.1 / v3.0 统一校验**（`dtools lerobot inspect`）：
   - **全量快检**：自动识别 `v2.1` / `v3.0`，每次都检查全部元数据：
     - `meta/info.json` 的合法 `fps`，以及 `episode_index`、`frame_index`、`index`、`task_index`、`timestamp` 的声明（缺失报 `REQUIRED_FIELD_MISSING`）。
     - 任务索引、空任务文本（`EMPTY_TASK_TEXT`）、非法任务类型（`TASK_FIELD_INVALID`）和 episode 引用的未知任务。
     - episode 连续性、`length > 0`、短于 1 秒的 episode、v3.0 `dataset_from_index`/`dataset_to_index` 与 length 对齐、`total_frames` 对齐。
     - stats 覆盖率、动作/观测 `std == 0`，以及 stats `count` 的合法性和与帧数的一致性。
     - 所有数据/视频文件是否存在，以及未被引用的多余文件（`UNREFERENCED_FILES`）和 v3.0 分片行数与 episode 区间是否一致（`DATA_SHARD_ROWS_MISMATCH`）。无法读取的 v3.0 分片报 `DATA_SHARD_UNREADABLE`（`FAIL`）。
     - 占位任务文本（`PLACEHOLDER_TASK_TEXT`）、`splits`（`SPLITS_INVALID`）、v2.1 `total_videos`（`TOTAL_VIDEOS_MISMATCH`）、特征 `names` 数量（`FEATURE_NAMES_MISMATCH`）和 stats 分位数的顺序与范围（`STATS_QUANTILE_INVALID`）。
   - **深度内容抽检**：默认**抽检首/中/尾 3 条 episode**（批量模式默认抽检 **3 个数据集**），可传 `--sample-episodes N` / `--sample-datasets N` 自定义数量，或传 `--all` 执行全量检查：
     - parquet 行数、已声明特征列，以及上述五个必需列是否存在（缺失报 `REQUIRED_FIELD_MISSING`）。
     - 四个索引列的 null、整数类型与连续性（`INDEX_INVALID`），规则与转换前强制检查一致。
     - 多维特征 shape 与 dtype，`action`/`observation.*` 的 null/NaN/Inf 与不规则向量。
     - 时间戳单调性及与 `frame_index/fps` 对齐（含丢帧与间隔漂移）。
     - 动作整段恒定/中段冻结/起止空闲、死通道、饱和与尖峰，以及 episode stats 与实值差异。`ACTION_SPIKE` 按通道检查：相邻跳变必须同时大于绝对阈值 `1.0`，并且大于 `50 ×` 该通道非零相邻变化的中位数。报告 detail 记录受影响通道、观测跳变值和两个生效阈值。名称含 `gripper` 或由 `--profile` 的 `gripper_dims` 指定的通道，以及取值在 {-1, 0, 1} 内的二值开关不参与该检查。
     - 视频可解码性/分辨率/编码/fps/精确帧数；视频声明同时读取特征里的 `info` 与官方 `video_info`。
     - 视频帧数、首尾帧时间与 episode 区间的对齐、丢帧和重复时间戳（`VIDEO_TIMING_MISMATCH`），以及 `image` 特征列是否存在（`IMAGE_COLUMN_MISSING`）。
     - `action` 与 `observation.state` 的时间错位（`ACTION_STATE_LAG`，维度不同时按通道名配对）和 episode 分位数与实值差异（`STATS_QUANTILE_MISMATCH`）。
     - 检查的 episode 不少于 8 条时，按数据集自身分布检查瞬时跳变（`SIGNAL_GLITCH`）、极值停留（`SIGNAL_CLIPPED`）和同任务内的低运动量（`EPISODE_LOW_MOTION`）。同类告警在大量 episode 中重复出现时，终端摘要合并显示，报告和 JSON 仍保留每条 episode 的原始告警。
     - **信号接近冻结 / 全零**（抽检 episode 即执行，不依赖上面的 8 条门槛）：`action` 与 `observation.state` 整段满足 `|x| <= 1e-12` 时报 `SIGNAL_ALL_ZERO`。episode 不少于 32 帧时，某通道的运动差分（`|Δ| > 3e-4 + 1e-5 * max|x|`）不超过 `max(1, floor(0.001 * n_diff))`，报 `SIGNAL_NEAR_FROZEN`。跳过名称含 mask/valid/flag 或 `gripper` 的通道，以及取值在 {-1, 0, 1} 内的二值开关。整段全零时不再对该特征报接近冻结。同一 episode 内完全恒定（极差 `<= 1e-8`）的通道只报 `FEATURE_DEAD_CHANNEL`，不再重复报接近冻结。
     - **视频真实帧率与帧数**：按包时间戳计算实际 FPS（`(n-1)/(t_last-t_first)`；缺少时间戳时回退 `frame_count / duration`），与声明 FPS 比较，容差为 `max(0.05, 0.02 * max(实际, 声明))`。若特征 `video.fps` 与文件一致、特征没有单独 `fps`、但顶层 `info.json` 的 `fps` 不一致，则相对顶层 fps 报 `VIDEO_REAL_FPS_MISMATCH`。实际帧数与 episode `length` 相差超过 1 帧报 `VIDEO_REAL_FRAME_COUNT_MISMATCH`；纯帧率错误不会再重复记为帧数问题。包探测失败报 `VIDEO_REAL_FPS_UNREADABLE`。该检查读取包时间戳，不解码像素，也不复用容器 `avg_fps`，因此可与原有 `VIDEO_FPS_MISMATCH` 同时出现。
     - **辅助轨迹**：保守识别 gaze / 二维图像坐标特征（如 `observation.gaze`、`gaze_x`/`gaze_y`、`coords_2d`、`2d_coords`、`keypoints`），以及 `gaze/`、`trajectory/` 目录、数据集根目录或 `data/chunk-*/episode_XXXXXX/` 下的 CSV/TSV/Parquet 旁路文件。检查片头/片尾缺样、空轨迹（`TRAJECTORY_FRAME_MISSING`）、时间戳缺口大于 1.5 帧（`TRAJECTORY_TIMESTAMP_GAP`）、坐标越界（`TRAJECTORY_COORD_OUT_OF_BOUNDS`）和无法读取（`TRAJECTORY_UNREADABLE`）。没有辅助特征的普通数据集不会因此复查 episode `timestamp`。旁路文件和音频文件各最多检查 64 个，超出时优先检查抽检 episode 对应的文件。
     - **音频完整性**：仅在 `audio/`、`audios/`、`sound(s)/`、`data/` 或数据集根目录发现音频文件时检查。WAV 截断报 `AUDIO_WAV_TRUNCATED`，损坏报 `AUDIO_WAV_CORRUPT`；其他格式无法打开报 `AUDIO_UNREADABLE`。音频与对应视频时长差超过 `5` 秒报 `AUDIO_VIDEO_DURATION_MISMATCH`。没有音频的数据集静默跳过。
     - **双目一致性**：仅当识别到双目视频特征对（如 `observation.images.left` / `right`、`head_left` / `head_right`）时执行。腕部相机如 `cam_left_wrist_rgb` / `cam_right_wrist_rgb` 不会配对。左右目首帧或末帧时间差超过 `2` 帧报 `LEROBOT_STEREO_BOUNDARY_MISMATCH`。随附标定按特征 `calibration_path`、`calibrations/` 或 `calibration/`、`meta/calibrations.jsonl`、根目录或 `meta/` 下的 `calib*` / `*camchain*` 顺序查找。标定无法解析、模型无效（含无效 Double Sphere）、内参/分辨率、旋转矩阵或基线异常时，分别报 `LEROBOT_STEREO_CALIB_UNREADABLE`、`LEROBOT_STEREO_CALIB_MODEL`、`LEROBOT_STEREO_CALIB_INTRINSICS`、`LEROBOT_STEREO_CALIB_ROTATION`、`LEROBOT_STEREO_CALIB_BASELINE`。有双目对但没有标定文件不算错误。`--decode` 且标定可校正时，对每个抽检 episode 的左右目首帧做校正和对齐（画面小于标定分辨率时报 `LEROBOT_STEREO_FRAME_TOO_SMALL`）；判定为告警或失败时报 `LEROBOT_STEREO_ALIGNMENT`。未传 `--decode` 时不解码像素，报告中的首帧对齐显示为未检查。
     - 报告可选字段 `integrity` 与 `stereo` 在对应检查未执行时为 `null`。
   - **`--all` 额外检查**：
     - 数值轨迹重复的 episode：`DUPLICATE_EPISODE` 仅比较 action/observation 数值，不解码比较视频，并在 detail 中标出任务是否不同。
     - `meta/stats.json`：v3.0 缺失时 `WARN`，v2.1 视为可选；文件损坏或字段非法时 `FAIL`；字段缺失时 `WARN`；全局 count 与各 episode 统计核对。某特征存在无法统计的 episode 时报告覆盖率并跳过全局比较。
     - 近似重复的数值轨迹（`NEAR_DUPLICATE_EPISODE`）。
   - **可选检查**：
     - `--decode`：每条 episode、每路视频或图片特征抽样解码 6 帧，检查解码失败（`VIDEO_DECODE_ERROR`）、黑屏（`VIDEO_BLACK`）、机器人运动时的冻帧（`VIDEO_FROZEN`）、模糊（`VIDEO_BLUR`）、图片分辨率（`IMAGE_RESOLUTION_MISMATCH`），以及相机接反（`CAMERA_SWAPPED`）和视角持续变化（`CAMERA_VIEW_CHANGED`）。若存在双目特征对且标定可校正，还会对抽检 episode 的首帧做双目对齐检查。
     - `--profile`：通过 YAML/JSON 配置物理范围与跳变上限（`FEATURE_OUT_OF_RANGE`、`FEATURE_DISCONTINUITY`）、夹爪抖动（`GRIPPER_CHATTER`）和跟踪停滞（`TRACKING_STALL`）。
   - 除 `DATA_SHARD_UNREADABLE` 外，上述新增检查均为 `WARN`。未执行的检查及原因记录在报告的 `not_checked` 中。

### 常用命令

```bash
# 单数据集转换（默认 auto：v3.0 → v2.1 或 v2.1 → v3.0；输出到同级 <name>_<to_version>）
dtools lerobot convert /path/to/dataset_v3
dtools lerobot convert /path/to/dataset_v21

# 指定输出目录、目标版本、并行线程、全量校验，或强制帧精确重编码为 H.264
dtools lerobot convert /path/to/dataset_v3 -o /path/to/dataset_v21 --workers 4 --all --strict
dtools lerobot convert /path/to/dataset_v21 -o /path/to/dataset_v3 --to-version v3.0 --strict
dtools lerobot convert /path/to/dataset_v3 -o /path/to/dataset_v21_h264 --video-mode reencode --vcodec libx264

# 批量转换父目录下的全部 LeRobot v2.1 / v3.0 数据集
dtools lerobot convert /path/to/datasets_parent --batch -o /path/to/output_root

# 体检 v2.1 / v3.0 数据集（默认抽检 3 条；加 --all 全量校验；支持导出 JSON 报告）
dtools lerobot inspect /path/to/dataset
dtools lerobot inspect /path/to/dataset --all -o inspect_report.json --strict
dtools lerobot inspect /path/to/dataset --all --decode --profile checks.yaml
dtools lerobot inspect /path/to/stereo_lerobot_dataset --decode

# 批量体检（默认抽检 3 个数据集，传 --all 检查全部数据集与全部 episode）
dtools lerobot inspect /path/to/datasets_parent --batch
dtools lerobot inspect /path/to/datasets_parent --batch --all -o batch_inspect.json --strict
```

`checks.yaml` 示例（范围可写单个数值或逐通道列表）：

```yaml
limits:
  action:
    min: [-3.14, -3.14, 0.0]
    max: [3.14, 3.14, 1.0]
    max_delta: 0.5
gripper_dims: [2]          # action 中的夹爪通道
tracking_pairs: [[0, 0]]   # [action 通道, observation.state 通道]，要求两者单位一致
```

### 关键参数速查

| 命令 | 参数 | 说明 |
| --- | --- | --- |
| `lerobot convert` | `--from-version auto\|v2.1\|v3.0` / `--to-version auto\|v2.1\|v3.0` | 源/目标版本；`--to-version` 默认 `auto`（按源版本选择另一侧） |
| `lerobot convert` | `--video-mode auto\|copy\|reencode` | 视频模式，默认 `auto`（可无损则拷贝/拼接，否则帧精确重编码） |
| `lerobot convert` | `--vcodec` / `--workers` | 重编码编码器（默认 `libx264`）/ 视频并行线程数（默认 `min(4, CPU核数)`） |
| `lerobot convert` | `--overwrite` / `--strict` | 允许覆盖已存在输出目录 / stats 缺失、count 或统计值非法、无法聚合、`meta/stats.json` 损坏，以及 episode `tasks` 类型非法时中止转换；校验 `FAIL` 默认返回退出码 1 |
| `lerobot convert` | `--verify` / `--no-verify` / `--sample-episodes` / `--all` | 控制转换后自动校验（默认抽检 3 条，`--all` 全量校验） |
| `lerobot inspect` | `--sample-episodes` / `--sample-datasets` / `--all` | 深度校验抽检条数（默认均 3 条）或开启全量校验 |
| `lerobot inspect` | `--decode` / `-p, --profile` | 抽样解码画面内容，并对双目首帧做对齐检查 / 加载机器人相关检查配置 |
| `lerobot inspect` | `-b, --batch` / `-o, --output` / `--strict` | 批量扫描 / 导出结构化 JSON 报告 / `FAIL` 时返回退出码 1 |
| `stereo rectify` | `-o, --output` / `--calib` / `--left` / `--right` / `--stereo` / `--layout` | 输出目录 / 标定 / 左右目或特征名 / 拼接视频 / 布局 |
| `stereo rectify` | `--extrinsics` / `--translation-unit` / `--alpha` / `--crop-valid-roi` | 外参约定 / 平移单位 / 校正视野（默认 0） / 是否裁剪共同有效 ROI（默认关闭） |
| `stereo rectify` | `--vcodec` / `--pix-fmt` / `--crf` / `--overwrite` | 编码器（默认 `libx264`）/ 像素格式（默认 `yuv420p`）/ CRF（默认 18）/ 覆盖已有输出 |

### Python API（LeRobot）

```python
from dataset_tools import (
    convert_lerobot_dataset,
    convert_lerobot_batch,
    inspect_lerobot_dataset,
    inspect_lerobot_batch,
)
from dataset_tools.lerobot import ConvertConfig, InspectConfig, VideoSplitMode

# 转换 v3.0 -> v2.1 或 v2.1 -> v3.0（默认 to_version=auto）
conv_report = convert_lerobot_dataset(
    "/path/to/dataset_v3",
    "/path/to/dataset_v21",
    config=ConvertConfig(video_mode=VideoSplitMode.AUTO, verify_all=False),
)
print(conv_report.overall_status, conv_report.total_episodes, conv_report.elapsed_s)

conv_report_v3 = convert_lerobot_dataset(
    "/path/to/dataset_v21",
    "/path/to/dataset_v3",
    config=ConvertConfig(to_version="v3.0"),
)
print(conv_report_v3.target_version, conv_report_v3.overall_status)

# 校验 v2.1 / v3.0（默认抽检 3 条；check_all_episodes=True 执行全量检查）
insp_report = inspect_lerobot_dataset(
    "/path/to/dataset_v21",
    config=InspectConfig(sample_episodes=3, check_all_episodes=False),
)
print(insp_report.codebase_version, insp_report.overall_status)
```
