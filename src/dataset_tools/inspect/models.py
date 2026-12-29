"""Structured Pydantic models for Stage 1 raw dataset content inspection."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ModalityCategory(str, Enum):
    VIDEO = "video"
    IMAGE = "image"
    TABULAR = "tabular"
    STRUCTURED = "structured"
    NUMPY = "numpy"
    CALIBRATION = "calibration"
    TIMESTAMPS = "timestamps"
    TEXT = "text"
    OTHER = "other"


CATEGORY_LABELS: dict[ModalityCategory, str] = {
    ModalityCategory.VIDEO: "视频 (Video)",
    ModalityCategory.IMAGE: "图像 / 深度图 (Image/Depth)",
    ModalityCategory.TABULAR: "表格 / 列式 (Tabular)",
    ModalityCategory.STRUCTURED: "结构化配置 / 数据 (Structured)",
    ModalityCategory.NUMPY: "NumPy 数组 (NumPy)",
    ModalityCategory.CALIBRATION: "相机标定 (Calibration)",
    ModalityCategory.TIMESTAMPS: "时间戳 (Timestamps)",
    ModalityCategory.TEXT: "纯文本 / 文档 (Text)",
    ModalityCategory.OTHER: "其他 / 未解析文件 (Other)",
}


class RawInspectConfig(BaseModel):
    """Runtime configuration for fast Stage 1 raw content inspection."""

    max_depth: int = Field(default=3, ge=1, le=10)
    samples_per_group: int = Field(default=3, ge=1, le=20)
    verbose: bool = False
    include_hidden: bool = False


class InspectAnomaly(BaseModel):
    """Objective hard anomaly found while scanning/probing headers (no quality scoring)."""

    code: Literal["EMPTY_FILE", "UNREADABLE_FILE", "GROUP_INCONSISTENT"]
    path: str
    message: str


class ExtensionStat(BaseModel):
    extension: str
    file_count: int
    total_bytes: int
    hint: str | None = None


class CategorySummary(BaseModel):
    category: ModalityCategory
    label: str
    file_count: int
    total_bytes: int
    extensions: list[str] = Field(default_factory=list)


class DirectoryNode(BaseModel):
    name: str
    relative_path: str
    depth: int
    direct_file_count: int
    total_file_count: int
    total_bytes: int
    top_extensions: list[str] = Field(default_factory=list)
    children: list[DirectoryNode] = Field(default_factory=list)
    truncated_children: int = 0


# ---------------------------------------------------------------------------
# Per-Modality File Info Models
# ---------------------------------------------------------------------------


class AudioStreamInfo(BaseModel):
    codec: str = "unknown"
    sample_rate: int | None = None
    channels: int | None = None
    layout: str | None = None
    bit_rate: int | None = None


class VideoFileInfo(BaseModel):
    relative_path: str
    size_bytes: int
    container_format: str = "unknown"
    codec: str = "unknown"
    pixel_format: str = "unknown"
    width: int = 0
    height: int = 0
    avg_fps: float | None = None
    duration_s: float | None = None
    frame_count: int | None = None
    frame_count_source: Literal["header", "duration_estimate", "unknown"] = "unknown"
    bit_rate: int | None = None
    color_space: str | None = None
    color_range: str | None = None
    video_stream_count: int = 1
    audio_streams: list[AudioStreamInfo] = Field(default_factory=list)
    subtitle_stream_count: int = 0


class ImageFileInfo(BaseModel):
    relative_path: str
    size_bytes: int
    format: str = "unknown"
    width: int = 0
    height: int = 0
    mode: str = "unknown"
    channels: int = 0
    bit_depth: int | None = None
    is_depth_suspected: bool = False
    depth_dtype: str | None = None
    depth_min: float | None = None
    depth_max: float | None = None
    depth_nonzero_ratio: float | None = None
    exif_keys: list[str] = Field(default_factory=list)
    info_keys: list[str] = Field(default_factory=list)


class ColumnInfo(BaseModel):
    name: str
    dtype: str


class SheetInfo(BaseModel):
    name: str
    rows: int | None = None
    cols: int | None = None
    columns: list[str] = Field(default_factory=list)
    sample_rows: list[list[str]] = Field(default_factory=list)


class TabularFileInfo(BaseModel):
    relative_path: str
    size_bytes: int
    format: Literal["parquet", "csv", "tsv", "excel"]
    row_count: int | None = None
    row_count_estimated: bool = False
    row_groups: int | None = None
    compression: str | None = None
    delimiter: str | None = None
    has_header: bool | None = None
    column_count: int = 0
    columns: list[ColumnInfo] = Field(default_factory=list)
    schema_metadata_keys: list[str] = Field(default_factory=list)
    sample_rows: list[dict[str, str]] = Field(default_factory=list)
    sheets: list[SheetInfo] = Field(default_factory=list)


class KeyTypeNode(BaseModel):
    path: str
    value_type: str
    summary: str | None = None


class StructuredFileInfo(BaseModel):
    relative_path: str
    size_bytes: int
    format: Literal["json", "jsonl", "yaml", "xml"]
    root_type: str = "unknown"
    record_count: int | None = None
    record_count_estimated: bool = False
    top_keys: list[str] = Field(default_factory=list)
    schema_nodes: list[KeyTypeNode] = Field(default_factory=list)
    xml_root_tag: str | None = None
    xml_root_attrs: dict[str, str] = Field(default_factory=dict)
    xml_child_tags: dict[str, int] = Field(default_factory=dict)
    sample_previews: list[str] = Field(default_factory=list)
    truncated_large_file: bool = False


class NumpyArrayInfo(BaseModel):
    name: str
    shape: list[int] = Field(default_factory=list)
    dtype: str = "unknown"
    fortran_order: bool = False
    uncompressed_bytes: int | None = None
    min_val: float | None = None
    max_val: float | None = None
    mean_val: float | None = None
    nan_count: int | None = None


class NumpyFileInfo(BaseModel):
    relative_path: str
    size_bytes: int
    format: Literal["npy", "npz"]
    arrays: list[NumpyArrayInfo] = Field(default_factory=list)


class CameraCalibrationSummary(BaseModel):
    name: str
    width: int
    height: int
    camera_model: str
    distortion_model: str
    fx: float
    fy: float
    cx: float
    cy: float
    D: list[float] = Field(default_factory=list)
    intrinsics_param_count: int
    distortion_param_count: int
    extra_params: dict[str, Any] = Field(default_factory=dict)


class CalibrationSummaryInfo(BaseModel):
    relative_path: str
    size_bytes: int
    format_detected: str
    camera_model: str
    distortion_model: str
    left: CameraCalibrationSummary | None = None
    right: CameraCalibrationSummary | None = None
    baseline_m: float | None = None
    raw_translation_norm: float | None = None
    translation_unit: str = "m"
    extrinsics_convention: str = "T_rl"
    R: list[list[float]] | None = None
    t: list[float] | None = None
    rectifiable: bool = False
    rectify_backend: str | None = None


class TimestampStreamBrief(BaseModel):
    label: str
    count: int
    unit: str
    unit_confidence: str
    header: str | None = None
    start_raw: float | None = None
    end_raw: float | None = None
    duration_s: float | None = None
    effective_fps: float | None = None


class TimestampSummaryInfo(BaseModel):
    relative_path: str
    size_bytes: int
    streams: list[TimestampStreamBrief] = Field(default_factory=list)


class TextFileInfo(BaseModel):
    relative_path: str
    size_bytes: int
    format: str
    line_count: int | None = None
    line_count_estimated: bool = False
    non_empty_lines: int | None = None
    preview_lines: list[str] = Field(default_factory=list)


class OtherFileGroupInfo(BaseModel):
    extension: str
    hint: str | None = None
    file_count: int
    total_bytes: int
    sample_paths: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Homogeneous File Groups
# ---------------------------------------------------------------------------


class VideoGroupReport(BaseModel):
    directory: str
    extension: str
    file_count: int
    total_bytes: int
    sampled: list[VideoFileInfo] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)


class ImageGroupReport(BaseModel):
    directory: str
    extension: str
    file_count: int
    total_bytes: int
    sampled: list[ImageFileInfo] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)


class TabularGroupReport(BaseModel):
    directory: str
    extension: str
    file_count: int
    total_bytes: int
    sampled: list[TabularFileInfo] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)


class StructuredGroupReport(BaseModel):
    directory: str
    extension: str
    file_count: int
    total_bytes: int
    sampled: list[StructuredFileInfo] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)


class NumpyGroupReport(BaseModel):
    directory: str
    extension: str
    file_count: int
    total_bytes: int
    sampled: list[NumpyFileInfo] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)


class TextGroupReport(BaseModel):
    directory: str
    extension: str
    file_count: int
    total_bytes: int
    sampled: list[TextFileInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Dataset Shape Classification & Top-Level Report
# ---------------------------------------------------------------------------


class LeRobotFeatureSpec(BaseModel):
    name: str
    dtype: str
    shape: list[int] = Field(default_factory=list)
    names: list[str] = Field(default_factory=list)
    video_info: dict[str, Any] = Field(default_factory=dict)


class LeRobotMetaSummary(BaseModel):
    info_path: str
    codebase_version: str
    robot_type: str | None = None
    fps: float | None = None
    total_episodes: int | None = None
    total_frames: int | None = None
    total_tasks: int | None = None
    chunks_size: int | None = None
    total_chunks: int | None = None
    features: list[LeRobotFeatureSpec] = Field(default_factory=list)


class DatasetShapeHint(BaseModel):
    dataset_type: str
    tags: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    suggested_commands: list[str] = Field(default_factory=list)
    lerobot_summary: LeRobotMetaSummary | None = None


class RawDatasetInspectReport(BaseModel):
    target_name: str
    target_path: str
    input_kind: Literal["file", "directory"]
    generated_at: str
    elapsed_s: float
    total_files: int
    total_dirs: int
    total_bytes: int
    skipped_hidden_files: int = 0
    skipped_hidden_dirs: int = 0
    dataset_shape: DatasetShapeHint
    directory_tree: DirectoryNode | None = None
    categories: list[CategorySummary] = Field(default_factory=list)
    extensions: list[ExtensionStat] = Field(default_factory=list)
    video_groups: list[VideoGroupReport] = Field(default_factory=list)
    image_groups: list[ImageGroupReport] = Field(default_factory=list)
    tabular_groups: list[TabularGroupReport] = Field(default_factory=list)
    structured_groups: list[StructuredGroupReport] = Field(default_factory=list)
    numpy_groups: list[NumpyGroupReport] = Field(default_factory=list)
    calibrations: list[CalibrationSummaryInfo] = Field(default_factory=list)
    timestamps: list[TimestampSummaryInfo] = Field(default_factory=list)
    text_groups: list[TextGroupReport] = Field(default_factory=list)
    other_groups: list[OtherFileGroupInfo] = Field(default_factory=list)
    anomalies: list[InspectAnomaly] = Field(default_factory=list)
