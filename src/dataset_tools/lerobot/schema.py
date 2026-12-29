"""Schema constants, Pydantic configs, and structured report models for LeRobot datasets."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from dataset_tools.models import Finding, Severity

# ---------------------------------------------------------------------------
# Version & Path Constants (aligned with LeRobot v2.1 / v3.0 & NVIDIA script)
# ---------------------------------------------------------------------------

LEROBOT_V21 = "v2.1"
LEROBOT_V30 = "v3.0"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_DATA_FILES_SIZE_IN_MB = 100
DEFAULT_VIDEO_FILES_SIZE_IN_MB = 500

V30_INFO_PATH = "meta/info.json"
V30_TASKS_PATH = "meta/tasks.parquet"
V30_EPISODES_DIR = "meta/episodes"
V30_STATS_PATH = "meta/stats.json"
V30_DATA_PATH_TEMPLATE = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
V30_VIDEO_PATH_TEMPLATE = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"

V21_INFO_PATH = "meta/info.json"
V21_TASKS_PATH = "meta/tasks.jsonl"
V21_EPISODES_PATH = "meta/episodes.jsonl"
V21_EPISODES_STATS_PATH = "meta/episodes_stats.jsonl"
V21_STATS_PATH = "meta/stats.json"
V21_DATA_PATH_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V21_VIDEO_PATH_TEMPLATE = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)

VALID_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})


class VideoSplitMode(str, Enum):
    AUTO = "auto"
    COPY = "copy"
    REENCODE = "reencode"


# ---------------------------------------------------------------------------
# Configuration Models
# ---------------------------------------------------------------------------


class ConvertConfig(BaseModel):
    """Runtime configuration for LeRobot format conversion."""

    from_version: Literal["auto", "v2.1", "v3.0"] = "auto"
    to_version: Literal["auto", "v2.1", "v3.0"] = "auto"
    video_mode: VideoSplitMode = VideoSplitMode.AUTO
    vcodec: str = "libx264"
    pix_fmt: str = "yuv420p"
    crf: int = 23
    preset: str = "fast"
    workers: int | None = None
    overwrite: bool = False
    strict: bool = False
    verify: bool = True
    verify_sample_episodes: int = 3
    verify_all: bool = False


class InspectConfig(BaseModel):
    """Runtime configuration for LeRobot dataset inspection."""

    sample_episodes: int = 3
    check_all_episodes: bool = False
    sample_datasets: int = 3
    check_all_datasets: bool = False


# ---------------------------------------------------------------------------
# Inspection Report Models
# ---------------------------------------------------------------------------


class EpisodeCheckDetail(BaseModel):
    episode_index: int
    expected_length: int
    parquet_path: str | None = None
    parquet_rows: int | None = None
    timestamp_monotonic: bool | None = None
    video_frames: dict[str, int] = Field(default_factory=dict)
    video_codecs: dict[str, str] = Field(default_factory=dict)
    video_resolutions: dict[str, str] = Field(default_factory=dict)
    ok: bool = True
    issues: list[str] = Field(default_factory=list)


class LeRobotInspectReport(BaseModel):
    dataset_name: str
    dataset_path: str
    generated_at: str
    codebase_version: str = "unknown"
    overall_status: Severity
    fps: float | None = None
    robot_type: str | None = None
    total_episodes: int = 0
    total_frames: int = 0
    total_tasks: int = 0
    total_chunks: int | None = None
    chunks_size: int = DEFAULT_CHUNK_SIZE
    video_keys: list[str] = Field(default_factory=list)
    feature_keys: list[str] = Field(default_factory=list)
    stats_coverage_episodes: int = 0
    sampled_episode_indices: list[int] = Field(default_factory=list)
    checked_all_episodes: bool = False
    episode_details: list[EpisodeCheckDetail] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)


class BatchInspectRow(BaseModel):
    dataset_name: str
    dataset_path: str
    codebase_version: str
    status: Severity
    total_episodes: int
    total_frames: int
    video_keys_count: int
    sampled_episodes: int
    findings_summary: str


class BatchLeRobotInspectReport(BaseModel):
    root_path: str
    generated_at: str
    discovered_datasets: int
    inspected_datasets: int
    checked_all_datasets: bool = False
    pass_count: int = 0
    warn_count: int = 0
    fail_count: int = 0
    rows: list[BatchInspectRow] = Field(default_factory=list)
    reports: list[LeRobotInspectReport] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Conversion Report Models
# ---------------------------------------------------------------------------


class VideoConversionStats(BaseModel):
    video_key: str
    episodes_total: int = 0
    episodes_copied: int = 0
    episodes_reencoded: int = 0
    output_codecs: list[str] = Field(default_factory=list)


class ConvertReport(BaseModel):
    dataset_name: str
    source_path: str
    output_path: str
    source_version: str
    target_version: str
    generated_at: str
    elapsed_s: float
    overall_status: Severity
    total_episodes: int = 0
    total_frames: int = 0
    total_tasks: int = 0
    video_mode: str = "auto"
    video_stats: list[VideoConversionStats] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    verification: LeRobotInspectReport | None = None
    published: bool = True


class BatchConvertRow(BaseModel):
    dataset_name: str
    source_path: str
    output_path: str
    status: Severity
    total_episodes: int = 0
    total_frames: int = 0
    elapsed_s: float = 0.0
    error: str | None = None
    findings_summary: str = "OK"


class BatchConvertReport(BaseModel):
    root_path: str
    output_root: str | None = None
    generated_at: str
    total_datasets: int
    pass_count: int = 0
    warn_count: int = 0
    fail_count: int = 0
    rows: list[BatchConvertRow] = Field(default_factory=list)
    reports: list[ConvertReport] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def validate_video_key(video_key: str) -> None:
    """Validate that a LeRobot video feature key is safe as a single path segment."""
    if (
        not isinstance(video_key, str)
        or not video_key
        or video_key in {".", ".."}
        or any(c in video_key for c in "/\\:")
        or any(ord(c) < 32 or ord(c) == 127 for c in video_key)
    ):
        raise ValueError(f"Invalid video feature key: {video_key!r}")


def validate_path_within_root(path: Path, root: Path, label: str = "Path") -> Path:
    """Ensure a resolved path does not escape its dataset root."""
    resolved = path.resolve()
    root_resolved = root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes dataset root: {resolved}")
    return resolved


def select_sample_indices(total: int, sample_count: int, check_all: bool) -> list[int]:
    """Select evenly spaced indices (always including first, middle, last when sampling)."""
    if total <= 0:
        return []
    if check_all or sample_count <= 0 or total <= sample_count:
        return list(range(total))
    if sample_count == 1:
        return [0]
    if sample_count == 2:
        return [0, total - 1]
    # Evenly spaced across [0, total - 1]
    indices: list[int] = []
    for i in range(sample_count):
        idx = round(i * (total - 1) / (sample_count - 1))
        if idx not in indices:
            indices.append(idx)
    return indices


def compute_overall_status(findings: list[Finding]) -> Severity:
    if any(f.severity == Severity.FAIL for f in findings):
        return Severity.FAIL
    if any(f.severity == Severity.WARN for f in findings):
        return Severity.WARN
    return Severity.PASS


def to_serializable(value: Any) -> Any:
    """Convert numpy/pyarrow/Path values into JSON-serializable Python builtins."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    return value


def unflatten_dict(flat: dict[str, Any], sep: str = "/") -> dict[str, Any]:
    """Reconstruct a nested dict from flat slash-separated keys (LeRobot convention)."""
    nested: dict[str, Any] = {}
    for flat_key, val in flat.items():
        parts = flat_key.split(sep)
        cursor = nested
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = val
    return nested


def flatten_dict(nested: dict[str, Any], parent_key: str = "", sep: str = "/") -> dict[str, Any]:
    """Flatten a nested dict into slash-separated keys (inverse of `unflatten_dict`)."""
    items: dict[str, Any] = {}
    for key, value in nested.items():
        flat_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
        if isinstance(value, dict):
            items.update(flatten_dict(value, flat_key, sep=sep))
        else:
            items[flat_key] = value
    return items
