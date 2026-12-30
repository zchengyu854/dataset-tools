"""Schema constants, Pydantic configs, and structured report models for LeRobot datasets."""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import yaml
from pydantic import BaseModel, ConfigDict, Field

from dataset_tools.common.findings import Finding, Findings, Severity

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


Bound = float | list[float]


class FeatureLimit(BaseModel):
    """User-supplied physical bounds for one numeric feature."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    min: Bound | None = None
    max: Bound | None = None
    max_delta: Bound | None = None


class InspectProfile(BaseModel):
    """Robot-specific checks that cannot be inferred from the data alone."""

    model_config = ConfigDict(extra="forbid")

    limits: dict[str, FeatureLimit] = Field(default_factory=dict)
    gripper_dims: list[int] = Field(default_factory=list)
    tracking_pairs: list[tuple[int, int]] = Field(default_factory=list)

    @classmethod
    def from_file(cls, path: Path) -> InspectProfile:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw) if path.suffix.lower() == ".json" else yaml.safe_load(raw)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise TypeError(f"Profile file must contain a mapping: {path}")
        return cls.model_validate(data)


class InspectConfig(BaseModel):
    """Runtime configuration for LeRobot dataset inspection."""

    sample_episodes: int = 3
    check_all_episodes: bool = False
    sample_datasets: int = 3
    check_all_datasets: bool = False
    decode_media: bool = False
    profile: InspectProfile = Field(default_factory=InspectProfile)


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
    not_checked: dict[str, str] = Field(default_factory=dict)
    integrity: dict[str, Any] | None = None
    stereo: dict[str, Any] | None = None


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


def video_feature_meta(feature: dict[str, Any] | None) -> dict[str, Any]:
    """Return LeRobot video metadata from either `info` or official `video_info`."""
    if not isinstance(feature, dict):
        return {}
    info = feature.get("info")
    if isinstance(info, dict) and info:
        return info
    video_info = feature.get("video_info")
    return video_info if isinstance(video_info, dict) else {}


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


def compute_overall_status(findings: list[Finding]) -> Severity:
    if any(f.severity == Severity.FAIL for f in findings):
        return Severity.FAIL
    if any(f.severity == Severity.WARN for f in findings):
        return Severity.WARN
    return Severity.PASS


def to_serializable(value: Any) -> Any:
    """Convert numpy/pyarrow/Path values into JSON-serializable Python builtins."""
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


# ---------------------------------------------------------------------------
# Shared task and statistics validation
# ---------------------------------------------------------------------------

STAT_KEYS = ("min", "max", "mean", "std", "count")
NUMERIC_DTYPES = frozenset(
    {
        "float16", "float32", "float64", "bool",
        "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
    }
)


def task_text_problem(value: Any) -> str | None:
    """Classify a task description: None when valid, else 'empty' or 'type'."""
    if value is None:
        return "empty"
    if not isinstance(value, str):
        return "type"
    return None if value.strip() else "empty"


def require_task_text(value: Any, task_index: int) -> str:
    """Return a task description for conversion without stringifying invalid values."""
    if task_text_problem(value) == "type" or value is None:
        raise ValueError(
            f"Invalid task text for task_index={task_index}: expected string, got {value!r}"
        )
    return value


def episode_tasks_problem(tasks: Any) -> set[str]:
    """Classify an episode `tasks` field; an empty set means valid."""
    if tasks is None or (isinstance(tasks, list) and not tasks):
        return {"empty"}
    if not isinstance(tasks, list):
        return {"type"}
    return {problem for text in tasks if (problem := task_text_problem(text)) is not None}


def check_convert_episode_tasks(
    findings: Findings, episodes: list[dict[str, Any]], *, strict: bool
) -> None:
    """Flag episode `tasks` fields that are not lists of strings."""
    invalid = [
        int(rec["episode_index"])
        for rec in episodes
        if "type" in episode_tasks_problem(rec.get("tasks"))
    ]
    if not invalid:
        return
    msg = f"episode tasks 必须是字符串列表（如 {invalid[:5]}）"
    if strict:
        raise ValueError(f"{msg}（已启用 --strict，中止转换）")
    findings.warn("meta", "TASK_FIELD_INVALID", f"{msg}，已原样保留", detail={"episodes": invalid[:20]})


def parse_stats_count(raw: Any, label: str = "count") -> int:
    """Parse LeRobot's `count` statistic, a one-element array holding a positive integer."""
    if isinstance(raw, np.ndarray):
        raw = raw.tolist() if raw.shape == (1,) else None
    value = raw[0] if isinstance(raw, (list, tuple)) and len(raw) == 1 else None
    if type(value) is int and value > 0:
        return value
    count = 0
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isfinite(number) and number.is_integer():
            count = int(number)
    elif isinstance(value, np.integer):
        count = int(value)
    if count <= 0:
        raise ValueError(
            f"Illegal count {raw!r} in {label}: expected a one-element positive integer array"
        )
    return count


def stats_array(value: Any) -> np.ndarray:
    """Convert one stored statistic to a finite numeric array or raise ValueError."""
    if type(value) is not list:
        raise ValueError("必须是数值数组")
    try:
        arr = np.asarray(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError("数组结构不规则") from exc
    if arr.size == 0 or arr.dtype.kind not in "biuf":
        raise ValueError("必须是非空数值数组")
    arr = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr).all():
        raise ValueError("含 NaN/Inf")
    return arr


def is_per_frame_feature(feature: Any) -> bool:
    """Numeric features are sampled on every frame, so their stats count equals the length."""
    dtype = feature.get("dtype") if isinstance(feature, dict) else None
    return isinstance(dtype, str) and dtype in NUMERIC_DTYPES


def _count_detail(value: Any) -> Any:
    return value if isinstance(value, int) else repr(value)


def episode_count_problems(
    stats_by_ep: dict[int, Any],
    lengths: dict[int, int],
    features: dict[str, Any],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Return (code, message, detail) for invalid or inconsistent episode stats counts."""
    problems: list[tuple[str, str, dict[str, Any]]] = []
    per_frame = {name for name, ft in features.items() if is_per_frame_feature(ft)}
    for ep_idx, stats in stats_by_ep.items():
        if not isinstance(stats, dict):
            continue
        length = lengths.get(ep_idx)
        for feat, feat_stats in stats.items():
            if not isinstance(feat_stats, dict) or not feat_stats:
                continue
            raw = feat_stats.get("count")
            try:
                count = parse_stats_count(raw)
            except ValueError as exc:
                problems.append((
                    "STATS_COUNT_INVALID",
                    f"Episode {ep_idx}: {feat} 统计 count 非法，无法可靠聚合 ({exc})",
                    {"episode_index": ep_idx, "feature": feat, "count": _count_detail(raw)},
                ))
                continue
            if length and length > 0 and count != length and feat in per_frame:
                problems.append((
                    "STATS_COUNT_MISMATCH",
                    (f"Episode {ep_idx}: {feat} 统计 count ({count}) != 帧数 ({length})，"
                    "会使加权均值和方差失真"),
                    {"episode_index": ep_idx, "feature": feat, "count": count, "expected": length},
                ))
    return problems


def global_count_problem(
    feat: str,
    count: int,
    stats_by_ep: dict[int, Any],
    lengths: dict[int, int],
    features: dict[str, Any],
) -> tuple[str, str, dict[str, Any]] | None:
    """Reconcile one global stats count with episode counts and the frame total."""
    total_frames = sum(max(0, n) for n in lengths.values())
    ep_total = 0
    covered = 0
    for ep_idx in lengths:
        stats = stats_by_ep.get(ep_idx)
        feat_stats = stats.get(feat) if isinstance(stats, dict) else None
        if not isinstance(feat_stats, dict):
            continue
        try:
            ep_total += parse_stats_count(feat_stats.get("count"))
        except ValueError:
            continue
        covered += 1

    feature = features.get(feat)
    per_frame = is_per_frame_feature(feature)
    visual = isinstance(feature, dict) and feature.get("dtype") in ("image", "video")
    expected: int | None = None
    if covered and covered == len(lengths):
        # Recomputed global image stats may count every frame instead of the sampled ones.
        if count != ep_total and not (visual and count == total_frames):
            expected = ep_total
        elif per_frame and count != total_frames:
            expected = total_frames
    elif covered:
        # A partial aggregation legitimately sums only the available episodes.
        allowed = {ep_total, total_frames} if per_frame or visual else {ep_total}
        if count not in allowed:
            expected = ep_total
    elif per_frame and total_frames and count != total_frames:
        expected = total_frames
    if expected is None:
        return None
    return (
        "STATS_COUNT_MISMATCH",
        f"meta/stats.json 中 {feat} 的 count ({count}) 与预期 ({expected}) 不一致",
        {"feature": feat, "count": count, "expected": expected},
    )


def report_count_problems(
    findings: Findings,
    problems: list[tuple[str, str, dict[str, Any]]],
    *,
    strict: bool = False,
) -> None:
    """Warn about count problems, or abort conversion in strict mode."""
    if not problems:
        return
    if strict:
        raise ValueError(f"{problems[0][1]}（已启用 --strict，中止转换）")
    for code, message, detail in problems:
        findings.warn("stats", code, message, detail=detail)


INDEX_COLUMNS = ("episode_index", "frame_index", "index", "task_index")
REQUIRED_FIELDS = (*INDEX_COLUMNS, "timestamp")


def missing_required_fields(names: Any) -> list[str]:
    """Return LeRobot's mandatory per-frame fields absent from `names`."""
    return [name for name in REQUIRED_FIELDS if name not in names]


def undeclared_required_fields(features: Any) -> list[str]:
    """Return mandatory fields that meta/info.json does not declare."""
    declared = features if isinstance(features, dict) else {}
    return [name for name in REQUIRED_FIELDS if not isinstance(declared.get(name), dict)]


def require_fields(missing: list[str], where: str) -> None:
    """Abort conversion when mandatory LeRobot fields are absent."""
    if missing:
        raise ValueError(f"{where} 缺少必需字段: {', '.join(missing)}")


def _is_range(values: np.ndarray, start: int) -> bool:
    n = len(values)
    return (
        int(values[0]) == start
        and int(values[-1]) == start + n - 1
        and bool(np.all(np.diff(values) == 1))
    )


def index_column_problems(
    rows: pa.Table | pa.RecordBatch,
    episode_index: int,
    *,
    index_start: int,
    valid_tasks: set[int],
    offset: int = 0,
) -> list[tuple[str, dict[str, Any]]]:
    """Check LeRobot index columns of one episode, or of a batch starting at `offset` rows."""
    problems: list[tuple[str, dict[str, Any]]] = []
    if not rows.num_rows:
        return problems
    for name in INDEX_COLUMNS:
        pos = rows.schema.get_field_index(name)
        if pos < 0:
            continue
        column = rows.column(pos)
        detail: dict[str, Any] = {"episode_index": episode_index, "feature": name}
        if column.null_count:
            problems.append((
                f"{name} 含 null ({column.null_count} 个)",
                {**detail, "reason": "null", "count": column.null_count},
            ))
            continue
        if not pa.types.is_integer(column.type):
            problems.append((
                f"{name} 必须是标量整数，实际为 {column.type}",
                {**detail, "reason": "type", "dtype": str(column.type)},
            ))
            continue
        values = column.to_numpy(zero_copy_only=False)
        if name == "episode_index":
            if np.any(values != episode_index):
                problems.append((
                    f"parquet episode_index 列存在非 {episode_index} 的值",
                    {**detail, "reason": "mismatch"},
                ))
        elif name == "frame_index":
            if not _is_range(values, offset):
                problems.append(("frame_index 未从 0 连续递增", {**detail, "reason": "discontinuous"}))
        elif name == "index":
            start = index_start + offset
            if not _is_range(values, start):
                problems.append((
                    f"index 未连续递增（期望 {start}..{start + len(values) - 1}）",
                    {**detail, "reason": "discontinuous", "expected_start": start},
                ))
        elif valid_tasks:
            low, high = int(values.min()), int(values.max())
            if low == high:
                seen = [low]
            else:
                seen = np.unique(values).tolist()
            unknown = [v for v in seen if v not in valid_tasks]
            if unknown:
                problems.append((
                    f"task_index 引用了未定义任务: {unknown[:5]}",
                    {**detail, "reason": "unknown_task", "task_indices": unknown[:20]},
                ))
    return problems


def require_valid_indices(rows: pa.Table | pa.RecordBatch, episode_index: int, **kwargs: Any) -> None:
    """Abort conversion when an episode carries invalid index columns."""
    problems = index_column_problems(rows, episode_index, **kwargs)
    if problems:
        raise ValueError(f"Episode {episode_index}: " + "; ".join(msg for msg, _ in problems))


def read_stats_json(path: Path) -> dict[str, Any]:
    """Load meta/stats.json, raising ValueError for unreadable or malformed content."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"解析 meta/stats.json 失败: {exc}") from exc
    if type(payload) is not dict:
        raise ValueError(
            f"meta/stats.json 顶层必须是对象，实际为 {type(payload).__name__}"
        )
    return payload
