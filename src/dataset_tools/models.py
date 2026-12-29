"""Structured Pydantic data models for stereo dataset audit reports."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class Finding(BaseModel):
    code: str
    severity: Severity
    category: str
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class Findings(list[Finding]):
    """Collect structured audit messages in their original reporting order."""

    def warn(self, category: str, code: str, message: str, *, detail: dict | None = None) -> None:
        self.append(Finding(
            category=category, code=code, severity=Severity.WARN, message=message, detail=detail or {},
        ))

    def fail(self, category: str, code: str, message: str, *, detail: dict | None = None) -> None:
        self.append(Finding(
            category=category, code=code, severity=Severity.FAIL, message=message, detail=detail or {},
        ))


# ---------------------------------------------------------------------------
# 1. Directory Inventory
# ---------------------------------------------------------------------------


class FileEntry(BaseModel):
    relative_path: str
    size_bytes: int
    extension: str
    role: str | None = None


class ExtensionBucket(BaseModel):
    extension: str
    file_count: int
    total_bytes: int
    min_bytes: int
    max_bytes: int
    largest_file: str


class DirectorySummary(BaseModel):
    relative_path: str
    file_count: int
    total_bytes: int
    aggregated: bool = False
    files: list[FileEntry] = Field(default_factory=list)
    extension_buckets: list[ExtensionBucket] = Field(default_factory=list)


class InventoryReport(BaseModel):
    root_path: str
    total_files: int
    total_dirs: int
    total_bytes: int
    key_files: list[FileEntry] = Field(default_factory=list)
    directories: list[DirectorySummary] = Field(default_factory=list)
    extension_totals: list[ExtensionBucket] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Calibration
# ---------------------------------------------------------------------------


class CameraIntrinsics(BaseModel):
    name: str
    camera_model: str
    distortion_model: str
    width: int
    height: int
    K: list[list[float]]
    D: list[float]
    intrinsics_param_count: int
    distortion_param_count: int
    total_param_count: int
    extra_params: dict[str, Any] = Field(default_factory=dict)


class CalibrationReport(BaseModel):
    path: str | None = None
    format_detected: str = "unknown"
    camera_model: str = "unknown"
    distortion_model: str = "unknown"
    left: CameraIntrinsics | None = None
    right: CameraIntrinsics | None = None
    R: list[list[float]] | None = None
    t: list[float] | None = None
    extrinsics_convention: str = "T_rl"
    baseline_m: float | None = None
    raw_translation_norm: float | None = None
    translation_unit_assumed: str = "m"
    rectifiable: bool = False
    rectify_backend: str | None = None
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3. Video & Black Borders
# ---------------------------------------------------------------------------


class BlackBorderMetrics(BaseModel):
    sample_count: int = 0
    pixel_threshold: int = 12
    top_px: int = 0
    bottom_px: int = 0
    left_px: int = 0
    right_px: int = 0
    top_pct: float = 0.0
    bottom_pct: float = 0.0
    left_pct: float = 0.0
    right_pct: float = 0.0
    has_black_border: bool = False
    corner_vignette_suspected: bool = False
    corner_to_center_ratio: float | None = None


class VideoStreamReport(BaseModel):
    path: str
    eye: str  # "left" | "right"
    layout: str  # "separate" | "sbs" | "tb"
    frame_count: int
    frame_count_source: str  # "packet_scan" | "metadata"
    codec: str
    pixel_format: str
    container_width: int
    container_height: int
    eye_width: int
    eye_height: int
    avg_fps: float | None = None
    duration_s: float | None = None
    is_vfr: bool = False
    black_borders: BlackBorderMetrics = Field(default_factory=BlackBorderMetrics)


class VideoReport(BaseModel):
    layout: str = "unknown"  # "separate" | "sbs" | "tb" | "missing"
    left: VideoStreamReport | None = None
    right: VideoStreamReport | None = None
    frame_count_diff: int | None = None
    resolution_matches_calib: bool | None = None


# ---------------------------------------------------------------------------
# 4. Timestamps & Sync
# ---------------------------------------------------------------------------


class TimestampStreamReport(BaseModel):
    label: str  # "left" | "right" | "shared"
    source: str  # "external_file" | "video_pts"
    source_path: str
    count: int
    unit: str  # "s" | "ms" | "us" | "ns" | "unknown"
    unit_confidence: str  # "header" | "magnitude_heuristic" | "container_timebase" | "unknown"
    start_raw: float | None = None
    end_raw: float | None = None
    duration_s: float | None = None
    min_dt_ms: float | None = None
    median_dt_ms: float | None = None
    p95_dt_ms: float | None = None
    max_dt_ms: float | None = None
    effective_fps: float | None = None
    regression_count: int = 0
    regression_indices: list[int] = Field(default_factory=list)
    jump_count: int = 0
    jump_indices: list[int] = Field(default_factory=list)
    jump_threshold_ms: float | None = None
    max_jump_ms: float | None = None
    video_frame_count_diff: int | None = None


class StereoSyncReport(BaseModel):
    paired_count: int
    min_offset_ms: float
    median_offset_ms: float
    p95_offset_ms: float
    max_offset_ms: float
    drift_ms: float
    unmatched_left: int = 0
    unmatched_right: int = 0


class TimestampReport(BaseModel):
    left: TimestampStreamReport | None = None
    right: TimestampStreamReport | None = None
    sync: StereoSyncReport | None = None


# ---------------------------------------------------------------------------
# 5. Stereo Rectification & Visual QA
# ---------------------------------------------------------------------------


class RectificationMetrics(BaseModel):
    alpha: float
    match_count: int = 0
    inlier_count: int = 0
    epipolar_err_median_px: float | None = None
    epipolar_err_p95_px: float | None = None
    epipolar_err_max_px: float | None = None
    positive_disparity_ratio: float | None = None
    disparity_min_px: float | None = None
    disparity_median_px: float | None = None
    disparity_max_px: float | None = None
    p2_tx_px: float | None = None
    rectified_baseline_sign_ok: bool | None = None


class DiagnosticHint(BaseModel):
    hypothesis: str
    description: str
    epipolar_err_median_px: float | None = None
    positive_disparity_ratio: float | None = None
    improved: bool = False


class FrameSampleQA(BaseModel):
    frame_index: int
    selection_reason: str
    blur_score: float
    mean_brightness: float
    metrics_alpha0: RectificationMetrics | None = None
    metrics_alpha1: RectificationMetrics | None = None
    raw_image_path: str | None = None
    rect_alpha0_path: str | None = None
    rect_alpha1_path: str | None = None
    rect_matches_path: str | None = None


class StereoQAReport(BaseModel):
    rectified: bool = False
    selected_frame_index: int | None = None
    selection_reason: str | None = None
    blur_score: float | None = None
    mean_brightness: float | None = None
    metrics_alpha0: RectificationMetrics | None = None
    metrics_alpha1: RectificationMetrics | None = None
    diagnostic_hints: list[DiagnosticHint] = Field(default_factory=list)
    raw_image_path: str | None = None
    rect_alpha0_path: str | None = None
    rect_alpha1_path: str | None = None
    rect_matches_path: str | None = None
    samples: list[FrameSampleQA] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level Reports
# ---------------------------------------------------------------------------


class AuditReport(BaseModel):
    dataset_name: str
    dataset_path: str
    generated_at: str
    overall_status: Severity
    findings: list[Finding] = Field(default_factory=list)
    inventory: InventoryReport
    calibration: CalibrationReport | None = None
    video: VideoReport | None = None
    timestamps: TimestampReport | None = None
    stereo_qa: StereoQAReport | None = None
    output_dir: str | None = None


class BatchSummaryRow(BaseModel):
    dataset_name: str
    dataset_path: str
    status: Severity
    total_size_mb: float
    calib_model: str
    baseline_m: float | None = None
    resolution: str
    frames_left: int | None = None
    frames_right: int | None = None
    codec: str
    pixel_format: str
    has_black_border: bool | None = None
    ts_unit: str
    ts_regressions: int
    ts_jumps: int
    sync_p95_ms: float | None = None
    epipolar_median_px: float | None = None
    positive_disparity_ratio: float | None = None
    report_html_rel: str
    preview_image_path: str | None = None
    findings_summary: str


class BatchAuditReport(BaseModel):
    root_path: str
    generated_at: str
    total_sequences: int
    pass_count: int
    warn_count: int
    fail_count: int
    rows: list[BatchSummaryRow] = Field(default_factory=list)
    output_dir: str | None = None
