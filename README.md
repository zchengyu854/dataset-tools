# Dataset_Tools

日常数据清洗与双目视觉数据集体检工具集，使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 环境与依赖。

## 快速安装

```bash
uv sync --frozen
```

云端会话启动时会自动执行 `.agents/environment.json`，安装依赖并将 `.venv/bin` 加入 `PATH`（可直接调用 `dtools`、`python3`、`pytest`、`ruff`）。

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

### Python API

```python
from dataset_tools import audit_dataset, audit_batch

report = audit_dataset("/path/to/stereo_dataset")
print(report.overall_status, report.calibration.baseline_m)
```

## 开发与测试

```bash
pytest
ruff check .
```
