"""LeRobot v2.1 and v3.0 dataset inspector / validator with fast 3-episode sampling."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from dataset_tools.analysis.lerobot.integrity import check_lerobot_integrity
from dataset_tools.analysis.lerobot.quality import (
    MIN_GROUP,
    SignalAudit,
    channel_names,
    check_info_consistency,
    check_placeholder_tasks,
    check_quantiles,
    check_shard_rows,
    check_unreferenced_files,
    detect_action_spike,
    episode_quantile_mismatch,
)
from dataset_tools.analysis.lerobot.visual import (
    ImageColumns,
    VisualAudit,
    check_video_timing,
    decode_image_samples,
    decode_shard_samples,
    decode_video_samples,
    sample_indices,
)
from dataset_tools.common.findings import Findings, Severity
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.convert.lerobot.convert_io import (
    iter_jsonl,
    validate_inspect_output_path,
    write_json_atomic,
)
from dataset_tools.convert.lerobot.convert_v3_to_v2 import (
    _episode_length_from_record,
    load_v30_episode_records,
    load_v30_raw_tasks,
)
from dataset_tools.convert.lerobot.schema import (
    DEFAULT_CHUNK_SIZE,
    LEROBOT_V21,
    LEROBOT_V30,
    REQUIRED_FIELDS,
    STAT_KEYS,
    V21_DATA_PATH_TEMPLATE,
    V21_EPISODES_PATH,
    V21_EPISODES_STATS_PATH,
    V21_INFO_PATH,
    V21_TASKS_PATH,
    V21_VIDEO_PATH_TEMPLATE,
    V30_DATA_PATH_TEMPLATE,
    V30_STATS_PATH,
    V30_VIDEO_PATH_TEMPLATE,
    EpisodeCheckDetail,
    InspectConfig,
    LeRobotInspectReport,
    compute_overall_status,
    episode_count_problems,
    episode_tasks_problem,
    global_count_problem,
    index_column_problems,
    is_per_frame_feature,
    missing_required_fields,
    parse_stats_count,
    read_stats_json,
    report_count_problems,
    stats_array,
    task_text_problem,
    to_serializable,
    undeclared_required_fields,
    validate_path_within_root,
    validate_video_key,
    video_feature_meta,
)
from dataset_tools.convert.lerobot.video import canonical_codec_name, probe_video


def _parse_positive_fps(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def _fps_close(actual: float, declared: float) -> bool:
    return abs(actual - declared) <= max(0.05, 0.02 * max(actual, declared))


def _declared_shape(feature: dict[str, Any]) -> list[int] | None:
    shape = feature.get("shape")
    if not isinstance(shape, list) or not shape:
        return None
    dims: list[int] = []
    for item in shape:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        if isinstance(item, float) and not item.is_integer():
            return None
        dims.append(int(item))
    return dims


def _expected_hw_from_feature(ft: dict[str, Any]) -> tuple[int, int] | None:
    """Extract expected (height, width) from a LeRobot video feature spec."""
    shape = ft.get("shape")
    names = ft.get("names")
    if isinstance(shape, list) and len(shape) == 3:
        if isinstance(names, list) and len(names) == 3:
            lower = [str(n).lower() for n in names]
            if "height" in lower and "width" in lower:
                return int(shape[lower.index("height")]), int(shape[lower.index("width")])
        # Default LeRobot video shape is [H, W, C] unless first dim is 1/3/4
        if shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
            return int(shape[1]), int(shape[2])
        return int(shape[0]), int(shape[1])
    ft_info = video_feature_meta(ft)
    if ft_info.get("video.height") and ft_info.get("video.width"):
        return int(ft_info["video.height"]), int(ft_info["video.width"])
    return None


def _is_train_feature(name: str, feature: dict[str, Any]) -> bool:
    if feature.get("dtype") in {"video", "image"}:
        return False
    return name == "action" or name.startswith("observation.")


def _is_list_type(typ: pa.DataType) -> bool:
    return pa.types.is_list(typ) or pa.types.is_large_list(typ) or pa.types.is_fixed_size_list(typ)


def _arrow_leaf_type(typ: pa.DataType) -> pa.DataType:
    while True:
        if isinstance(typ, pa.BaseExtensionType):
            typ = typ.storage_type
        elif _is_list_type(typ):
            typ = typ.value_type
        else:
            return typ


def _is_numeric_type(typ: pa.DataType) -> bool:
    return pa.types.is_floating(typ) or pa.types.is_integer(typ) or pa.types.is_boolean(typ)


_DTYPE_CHECKS = {
    "float16": pa.types.is_float16,
    "float32": pa.types.is_float32,
    "float64": pa.types.is_float64,
    "int64": pa.types.is_int64,
    "int32": pa.types.is_int32,
    "int16": pa.types.is_int16,
    "int8": pa.types.is_int8,
    "uint64": pa.types.is_uint64,
    "uint32": pa.types.is_uint32,
    "uint16": pa.types.is_uint16,
    "uint8": pa.types.is_uint8,
    "bool": pa.types.is_boolean,
    "string": lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
}


def _declared_dtype_matches(declared: Any, typ: pa.DataType) -> bool:
    if not isinstance(declared, str) or not declared:
        return True
    checker = _DTYPE_CHECKS.get(declared)
    return True if checker is None else bool(checker(_arrow_leaf_type(typ)))


def _unwrap_array(column: Any) -> pa.Array:
    arr = column
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.chunk(0) if arr.num_chunks == 1 else arr.combine_chunks()
    while isinstance(arr.type, pa.BaseExtensionType):
        arr = arr.storage
    return arr


def _column_layout(column: Any) -> tuple[list[int] | None, int, int, int, pa.Array]:
    """Walk Arrow nesting once.

    Returns (per-frame shape, irregular entries, row nulls, nested nulls, leaf array).
    The shape is None when no non-null entry reveals a dimension.
    """
    arr = _unwrap_array(column)
    row_nulls = arr.null_count
    nested_nulls = 0
    irregular = 0
    dims: list[int] = []
    known = True
    while _is_list_type(arr.type):
        typ = arr.type
        if pa.types.is_fixed_size_list(typ):
            dims.append(int(typ.list_size))
        else:
            lengths = pc.list_value_length(arr)
            if lengths.null_count:
                lengths = pc.drop_null(lengths)
            if len(lengths) == 0:
                if dims and dims[-1] == 0:
                    dims.append(0)
                else:
                    known = False
            else:
                sizes = lengths.to_numpy(zero_copy_only=False)
                first = int(sizes[0])
                if sizes.min() != sizes.max():
                    irregular += int(np.count_nonzero(sizes != first))
                dims.append(first)
        arr = _unwrap_array(arr.flatten())
        nested_nulls += arr.null_count
    shape = (dims or [1]) if known else None
    return shape, irregular, row_nulls, nested_nulls, arr


@dataclass(slots=True)
class _FeatureColumn:
    shape: list[int] | None
    irregular: int
    row_nulls: int
    element_nulls: int
    nonfinite: int
    matrix: np.ndarray | None
    unsupported: str | None = None


def _analyze_column(column: Any) -> _FeatureColumn:
    """Validate one numeric feature column and flatten it to (frames, channels) once."""
    shape, irregular, row_nulls, element_nulls, leaf = _column_layout(column)
    if not _is_numeric_type(leaf.type):
        return _FeatureColumn(
            shape, irregular, row_nulls, element_nulls, 0, None, unsupported=str(column.type)
        )
    if leaf.null_count:
        leaf = pc.drop_null(leaf)
    values = np.asarray(leaf.to_numpy(zero_copy_only=False), dtype=np.float64)
    nonfinite = 0
    if pa.types.is_floating(leaf.type):
        nonfinite = int(values.size - np.count_nonzero(np.isfinite(values)))
    matrix = None
    if shape is not None and not (irregular or row_nulls or element_nulls or nonfinite):
        width = math.prod(shape)
        if width > 0:
            matrix = values.reshape(len(column), width)
    return _FeatureColumn(shape, irregular, row_nulls, element_nulls, nonfinite, matrix)


def _equal_run_lengths(step: np.ndarray, atol: float = 1e-6) -> list[int]:
    """Lengths of consecutive near-identical frames given the max channel step."""
    breaks = np.flatnonzero(step > atol) + 1
    bounds = np.empty(len(breaks) + 2, dtype=np.int64)
    bounds[0] = 0
    bounds[1:-1] = breaks
    bounds[-1] = len(step) + 1
    return np.diff(bounds).tolist()


def _flatten_numeric(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if arr.size == 0:
        return None
    return arr.reshape(-1)


def _stats_close(actual: np.ndarray, stored: Any, *, atol: float = 1e-3, rtol: float = 1e-3) -> bool:
    other = _flatten_numeric(stored)
    flat = np.asarray(actual, dtype=np.float64).reshape(-1)
    if other is None or other.shape != flat.shape:
        return False
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(flat - other)
        close = ((diff <= atol + rtol * np.abs(other)) & np.isfinite(diff)) | (flat == other)
    if close.all():
        return True
    return bool((close | (np.isnan(flat) & np.isnan(other))).all())


def _stats_std_is_zero(stored: Any) -> bool:
    arr = _flatten_numeric(stored)
    if arr is None:
        return False
    with np.errstate(invalid="ignore"):
        return bool(np.any(np.abs(arr) <= 1e-12))


def _v30_episode_stats(rec: dict[str, Any]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for key, value in rec.items():
        if value is None or not key.startswith("stats/"):
            continue
        feat, sep, stat = key[6:].rpartition("/")
        if sep:
            stats.setdefault(feat, {})[stat] = value
    return stats


def _hash_matrix(digest: Any, name: str, mat: np.ndarray) -> None:
    digest.update(name.encode("utf-8"))
    digest.update(repr(mat.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(mat).data)


def _episode_fingerprint(table: Any, feature_names: list[str]) -> str | None:
    """Hash the numeric action/observation trajectory of one episode."""
    digest = hashlib.sha256()
    hashed = False
    for name in feature_names:
        if name not in table.column_names or not table.num_rows:
            continue
        mat = _analyze_column(table.column(name)).matrix
        if mat is None:
            continue
        _hash_matrix(digest, name, mat)
        hashed = True
    return digest.hexdigest() if hashed else None


def _matrix_stats(mat: np.ndarray) -> dict[str, Any]:
    mean = np.mean(mat, axis=0)
    centered = mat - mean
    np.square(centered, out=centered)
    return {
        "count": len(mat),
        "mean": mean,
        "m2": np.sum(centered, axis=0),
        "min": np.min(mat, axis=0),
        "max": np.max(mat, axis=0),
    }


def _merge_global_stats(acc: dict[str, Any] | None, part: dict[str, Any]) -> dict[str, Any]:
    """Merge one episode's statistics into a count-weighted population-stats accumulator."""
    if acc is None:
        return dict(part)
    count = part["count"]
    total = acc["count"] + count
    delta = part["mean"] - acc["mean"]
    return {
        "count": total,
        "mean": acc["mean"] + delta * (count / total),
        "m2": acc["m2"] + part["m2"] + np.square(delta) * (acc["count"] * count / total),
        "min": np.minimum(acc["min"], part["min"]),
        "max": np.maximum(acc["max"], part["max"]),
    }


def _stats_view(mat: np.ndarray, shape: list[int], stored: Any) -> np.ndarray:
    """Return the layout used by stored stats.

    LeRobot v0.4.3 reduces every axis except the last for multidimensional features,
    while earlier releases reduce only the frame axis.
    """
    if len(shape) > 1 and isinstance(stored, dict):
        sample = next((stored[key] for key in STAT_KEYS[:-1] if key in stored), None)
        if isinstance(sample, list) and len(sample) == shape[-1] and sample and not isinstance(
            sample[0], list
        ):
            return mat.reshape(-1, shape[-1])
    return mat


def _mismatched_stats(actual: dict[str, Any], stored: dict[str, Any]) -> list[str]:
    values = {
        "min": actual["min"],
        "max": actual["max"],
        "mean": actual["mean"],
        "std": np.sqrt(np.maximum(actual["m2"], 0.0) / actual["count"]),
    }
    return [
        key for key, value in values.items() if key in stored and not _stats_close(value, stored[key])
    ]


def _compare_episode_stats(
    findings: Findings, ep_idx: int, feat_name: str, actual: dict[str, Any], feat_stats: Any
) -> None:
    if not isinstance(feat_stats, dict):
        return
    mismatched = _mismatched_stats(actual, feat_stats)
    if mismatched:
        findings.warn(
            "stats",
            "STATS_VALUE_MISMATCH",
            f"Episode {ep_idx}: {feat_name} stats 与实际数据不一致 ({', '.join(mismatched)})",
            detail={"episode_index": ep_idx, "feature": feat_name, "fields": mismatched},
        )


def _check_task_table(findings: Findings, tasks_map: dict[int, Any]) -> None:
    empty: list[int] = []
    invalid: list[int] = []
    for idx, text in sorted(tasks_map.items()):
        problem = task_text_problem(text)
        if problem == "empty":
            empty.append(idx)
        elif problem == "type":
            invalid.append(idx)
    if empty:
        findings.warn(
            "meta",
            "EMPTY_TASK_TEXT",
            f"存在空任务文本（task_index 如 {empty[:5]}）",
            detail={"task_indices": empty[:20]},
        )
    if invalid:
        findings.fail(
            "meta",
            "TASK_FIELD_INVALID",
            f"任务文本必须是字符串（task_index 如 {invalid[:5]}）",
            detail={"task_indices": invalid[:20]},
        )
    check_placeholder_tasks(findings, tasks_map)


def _check_episode_tasks(
    findings: Findings,
    episodes: list[dict[str, Any]],
    tasks_map: dict[int, Any],
    source: str,
    table_name: str,
) -> None:
    known = {text for text in tasks_map.values() if isinstance(text, str)}
    empty: list[int] = []
    invalid: list[int] = []
    unknown: set[str] = set()
    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        tasks = ep.get("tasks")
        problems = episode_tasks_problem(tasks)
        if "type" in problems:
            invalid.append(ep_idx)
        if "empty" in problems:
            empty.append(ep_idx)
        if known and isinstance(tasks, list):
            unknown.update(text for text in tasks if isinstance(text, str) and text not in known)
    if empty:
        findings.warn(
            "meta",
            "EMPTY_TASK_TEXT",
            f"{source} 存在空任务文本（如 {empty[:5]}）",
            detail={"episodes": empty[:20]},
        )
    if invalid:
        findings.fail(
            "meta",
            "TASK_FIELD_INVALID",
            f"{source} 的 tasks 必须是字符串列表（如 {invalid[:5]}）",
            detail={"episodes": invalid[:20]},
        )
    if unknown:
        findings.warn(
            "meta", "EPISODE_UNKNOWN_TASK",
            f"{source} 引用了未在 {table_name} 中出现的任务描述: {sorted(unknown)[:3]}",
        )


def _check_episode_index(
    findings: Findings, episodes: list[dict[str, Any]], lengths: list[int], source: str
) -> list[int]:
    ep_indices = [int(r["episode_index"]) for r in episodes]
    if ep_indices != list(range(len(episodes))):
        findings.fail(
            "meta", "EPISODE_INDEX_DISCONTINUOUS",
            f"{source} 中的 episode_index 不连续或存在重复",
        )
    invalid_lengths = [ep for ep, length in zip(ep_indices, lengths, strict=True) if length <= 0]
    if invalid_lengths:
        findings.fail(
            "meta", "EPISODE_LENGTH_INVALID",
            f"存在 length <= 0 的 episode（如 {invalid_lengths[:5]}）",
        )
    return ep_indices


def _check_episode_lengths(
    findings: Findings,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    lengths: list[int],
    fps: float | None,
    source: str,
) -> None:
    if fps is not None:
        min_len = max(2, round(fps))
        short = [
            int(ep["episode_index"])
            for ep, length in zip(episodes, lengths, strict=True)
            if 0 < length < min_len
        ]
        if short:
            findings.warn(
                "meta",
                "EPISODE_TOO_SHORT",
                f"存在短于 1 秒（<{min_len} 帧）的 episode（如 {short[:5]}）",
            )
    total_episodes = len(episodes)
    total_frames = sum(lengths)
    if info.get("total_episodes") is not None and total_episodes != int(info["total_episodes"]):
        findings.fail(
            "meta", "TOTAL_EPISODES_MISMATCH",
            f"{source} 数量 ({total_episodes}) != info.json total_episodes ({info['total_episodes']})",
        )
    if info.get("total_frames") is not None and total_frames != int(info["total_frames"]):
        findings.fail(
            "meta", "TOTAL_FRAMES_MISMATCH",
            f"{source} length 求和 ({total_frames}) != info.json total_frames ({info['total_frames']})",
        )


def _check_episode_stats_metadata(
    findings: Findings,
    stats_by_ep: dict[int, dict[str, Any]],
    features: dict[str, Any],
    lengths: dict[int, int],
) -> None:
    flagged: list[str] = []
    for ep_idx, stats in stats_by_ep.items():
        for feat_name, feat_stats in (stats or {}).items():
            feature = features.get(feat_name) or {}
            if not _is_train_feature(feat_name, feature):
                continue
            if isinstance(feat_stats, dict) and _stats_std_is_zero(feat_stats.get("std")):
                flagged.append(f"episode {ep_idx}:{feat_name}")
    if flagged:
        findings.warn(
            "stats",
            "STATS_STD_ZERO",
            f"动作/观测统计量 std 为 0（如 {flagged[:5]}）",
        )
    report_count_problems(findings, episode_count_problems(stats_by_ep, lengths, features))
    check_quantiles(
        findings,
        [(f"episode {ep}:{feat}", st) for ep, stats in stats_by_ep.items()
         for feat, st in (stats or {}).items()],
        "episode stats",
    )


def _check_shape(
    feat_name: str,
    declared: list[int] | None,
    actual: list[int] | None,
    irregular: int,
    ep_idx: int,
    issues: list[str],
    findings: Findings,
) -> bool:
    """Report shape problems and return whether the layout is usable."""
    if irregular:
        issues.append(f"{feat_name} 列向量长度不一致")
        findings.fail(
            "data",
            "FEATURE_SHAPE_INVALID",
            f"Episode {ep_idx}: {feat_name} 嵌套长度不一致 ({irregular} 处)",
            detail={"episode_index": ep_idx, "feature": feat_name, "count": irregular},
        )
        return False
    if declared is not None and actual is not None and actual != declared:
        issues.append(f"{feat_name} 实际 shape {actual} != info.json {declared}")
        findings.fail(
            "data",
            "FEATURE_SHAPE_MISMATCH",
            f"Episode {ep_idx}: {feat_name} 实际 shape {actual} != info.json {declared}",
            detail={
                "episode_index": ep_idx, "feature": feat_name, "actual": actual, "declared": declared
            },
        )
        return False
    return True


def _spike_channel_names(
    feature: dict[str, Any], width: int, gripper_dims: list[int]
) -> list[str] | None:
    names = channel_names(feature)
    if not gripper_dims:
        return names
    labels = list(names) if names is not None and len(names) == width else [str(i) for i in range(width)]
    for dim in gripper_dims:
        try:
            idx = int(dim)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < width and "gripper" not in labels[idx].lower():
            labels[idx] = f"gripper_{labels[idx]}"
    return labels


def _json_safe_summary(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if summary is None:
        return None
    converted = to_serializable(summary)
    return converted if isinstance(converted, dict) else None


def _run_extra_checks(
    root: Path,
    info: dict[str, Any],
    cfg: InspectConfig,
    findings: Findings,
    episodes: list[dict[str, Any]],
    sampled_ep_indices: list[int],
    video_probes: dict[Any, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    integrity = check_lerobot_integrity(
        root,
        info,
        findings,
        episodes=episodes,
        sampled_episodes=sampled_ep_indices,
        check_all_episodes=cfg.check_all_episodes,
        sample_episodes=cfg.sample_episodes,
        video_probes=video_probes,
    )
    stereo = None
    from dataset_tools.analysis.lerobot.stereo_check import check_lerobot_stereo, find_stereo_pairs

    if find_stereo_pairs(info):
        stereo = check_lerobot_stereo(
            root,
            info,
            findings,
            episodes=episodes,
            sampled_episodes=sampled_ep_indices,
            check_all_episodes=cfg.check_all_episodes,
            sample_episodes=cfg.sample_episodes,
            video_probes=video_probes,
            decode_media=cfg.decode_media,
        )
    return _json_safe_summary(integrity), _json_safe_summary(stereo)


def _check_action_quality(
    mat: np.ndarray,
    stats: dict[str, Any],
    ep_idx: int,
    fps: float | None,
    findings: Findings,
    names: list[str] | None = None,
) -> None:
    num_rows = len(mat)
    freeze_run = max(10, round(fps)) if fps is not None else 10
    idle_run = max(5, round(fps / 2.0)) if fps is not None else 5
    diff = mat[1:] - mat[:-1]
    np.abs(diff, out=diff)
    step = diff.max(axis=1)
    del diff
    runs = _equal_run_lengths(step)
    if runs and max(runs) == num_rows:
        findings.warn(
            "data",
            "ACTION_FROZEN",
            f"Episode {ep_idx}: action 整段恒定",
            detail={"episode_index": ep_idx, "kind": "episode"},
        )
    else:
        if len(runs) >= 3 and max(runs[1:-1]) >= freeze_run:
            findings.warn(
                "data",
                "ACTION_FROZEN",
                f"Episode {ep_idx}: action 在 episode 中段冻结 {max(runs[1:-1])} 帧",
                detail={"episode_index": ep_idx, "kind": "mid", "run": max(runs[1:-1])},
            )
        idle_start = runs[0] if runs else 0
        idle_end = runs[-1] if runs else 0
        if idle_start >= idle_run or idle_end >= idle_run:
            findings.warn(
                "data",
                "ACTION_IDLE",
                f"Episode {ep_idx}: action 起始/结束空闲过长"
                f"（start={idle_start}, end={idle_end}）",
                detail={"episode_index": ep_idx, "start": idle_start, "end": idle_end},
            )
    low, high = stats["min"], stats["max"]
    # Same tolerance as np.isclose defaults, applied to every channel at once.
    at_limit = (mat - low) <= (1e-8 + 1e-5 * np.abs(low))
    at_limit |= (high - mat) <= (1e-8 + 1e-5 * np.abs(high))
    frac = np.count_nonzero(at_limit, axis=0) / num_rows
    del at_limit
    sat_channels = [
        int(i)
        for i in np.flatnonzero((frac >= 0.8) & (high - low > 1e-8))
        if np.unique(mat[:, i]).size > 2
    ]
    if sat_channels:
        findings.warn(
            "data",
            "ACTION_SATURATED",
            f"Episode {ep_idx}: action 通道长时间饱和 {sat_channels[:5]}",
            detail={"episode_index": ep_idx, "channels": sat_channels[:8]},
        )
    if num_rows > 2:
        hit = detect_action_spike(mat, names=names)
        if hit is not None:
            channel = (hit.get("channel_names") or hit.get("channels") or ["?"])[0]
            findings.warn(
                "data",
                "ACTION_SPIKE",
                f"Episode {ep_idx}: action 通道 {channel} 出现尖峰跳变 "
                f"({hit['jump']:.4g} > {hit['abs_threshold']:.4g} 且 "
                f"> {hit['ratio_threshold']:.4g})",
                detail={"episode_index": ep_idx, **hit},
            )


@dataclass(slots=True)
class _EpisodeFeatures:
    """Per-episode results reused by duplicate detection and global statistics."""

    digest: Any = None
    stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    mats: dict[str, np.ndarray] = field(default_factory=dict)
    raw_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    def fingerprint(self) -> str | None:
        if self.digest is None or not self.stats:
            return None
        if any(reason != "unsupported_type" for reason in self.skipped.values()):
            return None
        return self.digest.hexdigest()


def _check_train_feature(
    feat_name: str,
    feature: dict[str, Any],
    column: Any,
    *,
    ep_idx: int,
    issues: list[str],
    findings: Findings,
    fps: float | None,
    feat_stats: Any,
    global_feat_stats: Any,
    out: _EpisodeFeatures,
    gripper_dims: list[int] | None = None,
) -> None:
    declared_dtype = feature.get("dtype")
    if declared_dtype == "string":
        shape, irregular, *_ = _column_layout(column)
        _check_shape(feat_name, _declared_shape(feature), shape, irregular, ep_idx, issues, findings)
        return
    col = _analyze_column(column)
    where = {"episode_index": ep_idx, "feature": feat_name}
    if col.unsupported is not None:
        severe = feat_name == "action" or is_per_frame_feature(feature)
        message = f"{feat_name} 不支持的数值特征类型 {col.unsupported}"
        if severe:
            issues.append(message)
        (findings.fail if severe else findings.warn)(
            "data",
            "FEATURE_TYPE_UNSUPPORTED",
            f"Episode {ep_idx}: {message}",
            detail={**where, "type": col.unsupported},
        )
        out.skipped[feat_name] = "unsupported_type"
        return

    shape_ok = _check_shape(
        feat_name, _declared_shape(feature), col.shape, col.irregular, ep_idx, issues, findings
    )
    nulls = col.row_nulls + col.element_nulls
    if nulls:
        issues.append(f"{feat_name} 含 null ({nulls} 个)")
        findings.fail(
            "data",
            "FEATURE_NULL",
            f"Episode {ep_idx}: {feat_name} 含 null ({nulls} 个)",
            detail={
                **where, "count": nulls, "row_nulls": col.row_nulls,
                "element_nulls": col.element_nulls,
            },
        )
    if col.nonfinite:
        n_bad = col.nonfinite
        issues.append(f"{feat_name} 含 NaN/Inf ({n_bad} 个)")
        findings.fail(
            "data",
            "FEATURE_NONFINITE",
            f"Episode {ep_idx}: {feat_name} 含 NaN/Inf ({n_bad} 个)",
            detail={**where, "count": n_bad},
        )
    if shape_ok and not nulls and (col.shape is None or math.prod(col.shape) == 0):
        issues.append(f"{feat_name} 为空向量")
        findings.fail(
            "data",
            "FEATURE_SHAPE_INVALID",
            f"Episode {ep_idx}: {feat_name} 为空向量",
            detail={**where, "count": len(column)},
        )
        shape_ok = False
    mat = col.matrix
    if mat is None or not shape_ok or col.shape is None:
        if col.nonfinite:
            reason = "nonfinite"
        elif nulls:
            reason = "null"
        else:
            reason = "invalid_shape"
        out.skipped[feat_name] = reason
        return

    stats = _matrix_stats(mat)
    out.mats[feat_name] = mat
    out.raw_stats[feat_name] = stats
    num_rows = len(mat)
    if num_rows > 1:
        dead = np.flatnonzero(stats["max"] - stats["min"] <= 1e-8).tolist()
        if dead:
            findings.warn(
                "data",
                "FEATURE_DEAD_CHANNEL",
                f"Episode {ep_idx}: {feat_name} 存在死通道 {dead[:5]}",
                detail={**where, "channels": dead[:8]},
            )
    if feat_name == "action" and num_rows > 1:
        _check_action_quality(
            mat,
            stats,
            ep_idx,
            fps,
            findings,
            names=_spike_channel_names(feature, mat.shape[1], gripper_dims or []),
        )

    ep_view = _stats_view(mat, col.shape, feat_stats)
    ep_stats = stats if ep_view is mat else _matrix_stats(ep_view)
    _compare_episode_stats(findings, ep_idx, feat_name, ep_stats, feat_stats)
    if bad_q := episode_quantile_mismatch(ep_view, feat_stats):
        findings.warn(
            "stats", "STATS_QUANTILE_MISMATCH",
            f"Episode {ep_idx}: {feat_name} 分位数与实际数据不一致 ({', '.join(bad_q)})",
            detail={**where, "fields": bad_q},
        )

    if out.digest is None:
        return
    _hash_matrix(out.digest, feat_name, mat)
    global_view = _stats_view(mat, col.shape, global_feat_stats)
    if global_view is mat:
        out.stats[feat_name] = stats
    elif ep_view is not mat:
        out.stats[feat_name] = ep_stats
    else:
        out.stats[feat_name] = _matrix_stats(global_view)


def _check_parquet_episode_table(
    table: Any,
    *,
    ep_idx: int,
    expected_length: int,
    index_start: int,
    valid_task_indices: set[int],
    non_video_features: list[str],
    features: dict[str, Any],
    issues: list[str],
    findings: Findings,
    fps: float | None,
    episode_stats: dict[str, Any] | None,
    out: _EpisodeFeatures,
    global_stats: dict[str, Any] | None = None,
    gripper_dims: list[int] | None = None,
) -> tuple[int, bool | None]:
    num_rows = int(table.num_rows)
    if num_rows != expected_length:
        issues.append(f"parquet 行数 ({num_rows}) != episode length ({expected_length})")

    cols = set(table.column_names)
    missing_cols = [f for f in non_video_features if f not in cols]
    if missing_cols:
        issues.append(f"parquet 缺失特征列: {', '.join(missing_cols[:5])}")
    if absent := missing_required_fields(cols):
        message = f"parquet 缺少必需字段: {', '.join(absent)}"
        issues.append(message)
        findings.fail(
            "data", "REQUIRED_FIELD_MISSING", f"Episode {ep_idx}: {message}",
            detail={"episode_index": ep_idx, "source": "parquet", "fields": absent},
        )

    for feat_name in non_video_features:
        feature = features.get(feat_name) or {}
        is_train = _is_train_feature(feat_name, feature)
        if feat_name not in cols or num_rows <= 0:
            if is_train and feature.get("dtype") != "string":
                out.skipped[feat_name] = "missing_column" if feat_name not in cols else "empty"
            continue
        column = table.column(feat_name)
        declared_dtype = feature.get("dtype")
        if declared_dtype and not _declared_dtype_matches(declared_dtype, column.type):
            issues.append(f"{feat_name} dtype {column.type} != info.json {declared_dtype}")
            findings.fail(
                "data",
                "FEATURE_DTYPE_MISMATCH",
                f"Episode {ep_idx}: {feat_name} parquet 类型与 info.json dtype ({declared_dtype}) 不一致",
                detail={"episode_index": ep_idx, "feature": feat_name},
            )
        if is_train:
            _check_train_feature(
                feat_name,
                feature,
                column,
                ep_idx=ep_idx,
                issues=issues,
                findings=findings,
                fps=fps,
                feat_stats=(episode_stats or {}).get(feat_name),
                global_feat_stats=(global_stats or {}).get(feat_name),
                out=out,
                gripper_dims=gripper_dims,
            )
        else:
            declared = _declared_shape(feature)
            leaf = _arrow_leaf_type(column.type)
            if declared is None or (
                len(declared) > 1
                and not (_is_numeric_type(leaf) or _DTYPE_CHECKS["string"](leaf))
            ):
                continue
            shape, irregular, *_ = _column_layout(column)
            _check_shape(feat_name, declared, shape, irregular, ep_idx, issues, findings)

    index_problems = index_column_problems(
        table, ep_idx, index_start=index_start, valid_tasks=valid_task_indices
    )
    for message, detail in index_problems:
        issues.append(message)
        findings.fail("data", "INDEX_INVALID", f"Episode {ep_idx}: {message}", detail=detail)

    fi = None
    if "frame_index" in cols and num_rows > 0:
        frame_col = table.column("frame_index")
        if pa.types.is_integer(frame_col.type) and not frame_col.null_count:
            fi = frame_col.to_numpy(zero_copy_only=False)

    ts_monotonic: bool | None = None
    ts = (
        table.column("timestamp").to_numpy(zero_copy_only=False).astype(np.float64)
        if "timestamp" in cols and num_rows > 0
        else None
    )
    if ts is not None and not np.all(np.isfinite(ts)):
        n_bad = int(np.size(ts) - np.count_nonzero(np.isfinite(ts)))
        ts_monotonic = False
        issues.append(f"timestamp 含 NaN/Inf ({n_bad} 个)")
        findings.fail(
            "data",
            "TIMESTAMP_INTERVAL_INVALID",
            f"Episode {ep_idx}: timestamp 含 NaN/Inf ({n_bad} 个)",
            detail={"episode_index": ep_idx, "nonfinite": n_bad},
        )
    elif ts is not None and num_rows > 1:
        diffs = np.diff(ts)
        ts_monotonic = bool(np.all(diffs >= -1e-9))
        if not ts_monotonic:
            issues.append(f"timestamp 存在倒退 ({int(np.sum(diffs < -1e-9))} 处)")
        if fps is not None and fi is not None:
            expected_ts = fi.astype(np.float64) / fps
            tol = max(1e-3, 0.05 / fps)
            drift = int(np.sum(np.abs(ts - expected_ts) > tol))
            bad_dt = int(np.sum(np.abs(diffs - (1.0 / fps)) > tol))
            dropped = int(np.sum(diffs > (1.5 / fps)))
            stalled = int(np.sum(diffs <= 1e-9))
            if drift or bad_dt or dropped or stalled:
                issues.append(
                    "timestamp 与 frame_index/fps 不一致"
                    f"（漂移 {drift}，间隔异常 {bad_dt}，丢帧 {dropped}，停滞 {stalled}）"
                )
                findings.fail(
                    "data",
                    "TIMESTAMP_INTERVAL_INVALID",
                    f"Episode {ep_idx}: timestamp 未按 fps 对齐，或存在丢帧/间隔漂移",
                    detail={"episode_index": ep_idx, "drift": drift, "dropped": dropped},
                )
    elif "timestamp" in cols:
        ts_monotonic = True

    return num_rows, ts_monotonic


def _require_jsonl_object(row: Any, lineno: int) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise TypeError(
            f"row must be a JSON object, got {type(row).__name__} (line {lineno})"
        )
    return row


def _parse_int_field(value: Any, name: str, lineno: int) -> int:
    if type(value) is int:
        return value
    if isinstance(value, bool):
        raise TypeError(f"{name} 不能为布尔值: {value!r} (line {lineno})")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{name} 不是合法整数: {value!r} (line {lineno})")
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"{name} 不是合法整数: {value!r} (line {lineno})") from exc
    raise TypeError(f"{name} 不是合法整数: {value!r} (line {lineno})")


def _require_int_field(row: dict[str, Any], name: str, lineno: int) -> int:
    if name not in row:
        raise KeyError(f"missing {name} (line {lineno})")
    return _parse_int_field(row[name], name, lineno)


def _inspect_v21(
    root: Path,
    info: dict[str, Any],
    cfg: InspectConfig,
    findings: Findings,
    not_checked: dict[str, str],
) -> tuple[int, int, int, int, list[int], list[EpisodeCheckDetail], dict[str, Any] | None, dict[str, Any] | None]:
    features = info.get("features", {}) or {}
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    data_tpl = info.get("data_path") or V21_DATA_PATH_TEMPLATE
    video_tpl = info.get("video_path") or V21_VIDEO_PATH_TEMPLATE
    global_fps = _parse_positive_fps(info.get("fps"))

    # Check v2.1 info.json schema conventions & safe template formatting
    if "data_files_size_in_mb" in info or "video_files_size_in_mb" in info:
        findings.warn(
            "meta", "V21_LEFTOVER_V30_KEYS",
            "v2.1 的 meta/info.json 中仍残留 v3.0 专属字段 (data_files_size_in_mb / video_files_size_in_mb)",
        )
    try:
        if "{episode_index" not in str(data_tpl):
            raise ValueError("missing {episode_index}")
        str(data_tpl).format(episode_chunk=0, episode_index=0)
    except (KeyError, ValueError, IndexError):
        findings.fail(
            "meta", "V21_INVALID_DATA_PATH_TEMPLATE",
            f"v2.1 data_path 模板不符合规范: {data_tpl}",
        )
        data_tpl = V21_DATA_PATH_TEMPLATE
    if video_keys:
        try:
            if not info.get("video_path") or "{episode_index" not in str(video_tpl):
                raise ValueError("missing video_path or {episode_index}")
            str(video_tpl).format(episode_chunk=0, video_key=video_keys[0], episode_index=0)
        except (KeyError, ValueError, IndexError):
            findings.fail(
                "meta", "V21_INVALID_VIDEO_PATH_TEMPLATE",
                f"v2.1 video_path 模板缺失或不符合规范: {info.get('video_path')}",
            )
            video_tpl = V21_VIDEO_PATH_TEMPLATE

    # 1. Tasks
    tasks_path = root / V21_TASKS_PATH
    tasks_map: dict[int, Any] = {}
    if not tasks_path.is_file():
        findings.fail("meta", "TASKS_FILE_MISSING", f"缺失任务清单文件: {V21_TASKS_PATH}")
    else:
        try:
            for lineno, raw_row in iter_jsonl(tasks_path):
                row = _require_jsonl_object(raw_row, lineno)
                t_idx = _require_int_field(row, "task_index", lineno)
                if t_idx in tasks_map:
                    findings.fail(
                        "meta", "DUPLICATE_TASK_INDEX",
                        f"meta/tasks.jsonl 中存在重复的 task_index={t_idx}",
                    )
                tasks_map[t_idx] = row.get("task")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            findings.fail("meta", "TASKS_FILE_INVALID", f"解析 {V21_TASKS_PATH} 失败: {exc}")
        else:
            _check_task_table(findings, tasks_map)
            if info.get("total_tasks") is not None and len(tasks_map) != int(info["total_tasks"]):
                findings.warn(
                    "meta", "TOTAL_TASKS_MISMATCH",
                    f"tasks.jsonl 条数 ({len(tasks_map)}) != info.json total_tasks ({info['total_tasks']})",
                )

    # 2. Episodes
    episodes_path = root / V21_EPISODES_PATH
    episodes: list[dict[str, Any]] = []
    if not episodes_path.is_file():
        findings.fail("meta", "EPISODES_FILE_MISSING", f"缺失 episode 清单文件: {V21_EPISODES_PATH}")
        return 0, 0, len(tasks_map), 0, [], [], None, None

    try:
        episodes = []
        lengths: list[int] = []
        ep_keys: list[int] = []
        in_order = True
        prev_ep: int | None = None
        for lineno, raw_row in iter_jsonl(episodes_path):
            row = _require_jsonl_object(raw_row, lineno)
            ep_idx = _require_int_field(row, "episode_index", lineno)
            raw_len = row.get("length")
            length = 0 if raw_len is None else _parse_int_field(raw_len, "length", lineno)
            if prev_ep is not None and ep_idx < prev_ep:
                in_order = False
            prev_ep = ep_idx
            ep_keys.append(ep_idx)
            episodes.append(row)
            lengths.append(length)
        if not in_order:
            order = sorted(range(len(ep_keys)), key=ep_keys.__getitem__)
            episodes = [episodes[i] for i in order]
            lengths = [lengths[i] for i in order]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        findings.fail("meta", "EPISODES_FILE_INVALID", f"解析 {V21_EPISODES_PATH} 失败: {exc}")
        return 0, 0, len(tasks_map), 0, [], [], None, None

    total_episodes = len(episodes)
    ep_indices = _check_episode_index(findings, episodes, lengths, "meta/episodes.jsonl")
    total_frames = sum(lengths)
    _check_episode_lengths(findings, info, episodes, lengths, global_fps, "episodes.jsonl")
    _check_episode_tasks(findings, episodes, tasks_map, "episodes.jsonl", "tasks.jsonl")

    # 3. Episodes Stats
    stats_path = root / V21_EPISODES_STATS_PATH
    stats_coverage = 0
    stats_by_ep: dict[int, dict[str, Any]] = {}
    if not stats_path.is_file():
        findings.fail("stats", "EPISODES_STATS_MISSING", f"缺失统计量文件: {V21_EPISODES_STATS_PATH}")
    else:
        try:
            for lineno, raw_row in iter_jsonl(stats_path):
                row = _require_jsonl_object(raw_row, lineno)
                ep_idx = _require_int_field(row, "episode_index", lineno)
                stats = row.get("stats") or {}
                if not isinstance(stats, dict):
                    raise TypeError(f"episode {ep_idx} stats 不是对象 (line {lineno})")
                stats_by_ep[ep_idx] = stats
        except (OSError, KeyError, TypeError, ValueError) as exc:
            findings.fail(
                "stats", "EPISODES_STATS_INVALID",
                f"解析 {V21_EPISODES_STATS_PATH} 失败: {exc}",
            )
        else:
            stats_coverage = sum(1 for ep_i in ep_indices if bool(stats_by_ep.get(ep_i)))
            missing_rows = [ep_i for ep_i in ep_indices if ep_i not in stats_by_ep]
            empty_rows = [
                ep_i for ep_i in ep_indices if ep_i in stats_by_ep and not stats_by_ep[ep_i]
            ]
            if missing_rows:
                findings.fail(
                    "stats", "EPISODES_STATS_INCOMPLETE",
                    f"episodes_stats.jsonl 缺少 {len(missing_rows)} 条 episode 记录（如 {missing_rows[:5]}）",
                )
            if empty_rows:
                findings.warn(
                    "stats", "EPISODES_STATS_EMPTY",
                    f"episodes_stats.jsonl 中有 {len(empty_rows)}/{total_episodes} 条 episode 的 stats 为空",
                )
            _check_episode_stats_metadata(
                findings, stats_by_ep, features, dict(zip(ep_indices, lengths, strict=True))
            )

    # 4. Fast file existence scan across ALL episodes
    missing_data_files: list[str] = []
    missing_video_files: list[str] = []
    referenced: set[str] = set()
    for vk in video_keys:
        validate_video_key(vk)

    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        ep_chunk = ep_idx // chunks_size
        rel_data = str(data_tpl).format(episode_chunk=ep_chunk, episode_index=ep_idx)
        referenced.add(rel_data)
        if not (root / rel_data).is_file():
            missing_data_files.append(rel_data)
        for vk in video_keys:
            rel_vid = str(video_tpl).format(
                episode_chunk=ep_chunk, video_key=vk, episode_index=ep_idx
            )
            referenced.add(rel_vid)
            if not (root / rel_vid).is_file():
                missing_video_files.append(rel_vid)

    if missing_data_files:
        findings.fail(
            "data", "DATA_PARQUET_MISSING",
            f"缺失 {len(missing_data_files)} 个 episode parquet 文件（如 {missing_data_files[:3]}）",
        )
    if missing_video_files:
        findings.fail(
            "video", "VIDEO_FILE_MISSING",
            f"缺失 {len(missing_video_files)} 个 episode 视频文件（如 {missing_video_files[:3]}）",
        )

    check_info_consistency(
        findings, info, features, total_episodes, video_count=total_episodes * len(video_keys)
    )
    bad_tpl = {f.code for f in findings} & {
        "V21_INVALID_DATA_PATH_TEMPLATE", "V21_INVALID_VIDEO_PATH_TEMPLATE"
    }
    if bad_tpl:
        not_checked["unreferenced_files"] = "路径模板不符合规范"
    else:
        check_unreferenced_files(
            findings, root, str(data_tpl), str(video_tpl) if video_keys else None, referenced
        )

    sampled, details, integrity, stereo = _check_samples(
        root, cfg, findings, features, episodes, lengths, set(tasks_map),
        data_tpl, video_tpl, chunks_size=chunks_size, global_fps=global_fps,
        stats_by_ep=stats_by_ep, not_checked=not_checked, info=info,
    )
    return (
        total_episodes, total_frames, len(tasks_map), stats_coverage, sampled, details,
        integrity, stereo,
    )


def _inspect_v30(
    root: Path,
    info: dict[str, Any],
    cfg: InspectConfig,
    findings: Findings,
    not_checked: dict[str, str],
) -> tuple[int, int, int, int, list[int], list[EpisodeCheckDetail], dict[str, Any] | None, dict[str, Any] | None]:
    features = info.get("features", {}) or {}
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    data_tpl = info.get("data_path") or V30_DATA_PATH_TEMPLATE
    video_tpl = info.get("video_path") or V30_VIDEO_PATH_TEMPLATE
    global_fps = _parse_positive_fps(info.get("fps"))

    # 1. Tasks
    tasks_map: dict[int, Any] = {}
    try:
        tasks = load_v30_raw_tasks(root)
        for t_idx, t_str in tasks:
            if t_idx in tasks_map:
                findings.fail(
                    "meta", "DUPLICATE_TASK_INDEX",
                    f"meta/tasks.parquet 中存在重复的 task_index={t_idx}",
                )
            tasks_map[t_idx] = t_str
        _check_task_table(findings, tasks_map)
    except (OSError, ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        findings.fail("meta", "TASKS_PARQUET_ERROR", f"读取 meta/tasks.parquet 失败: {exc}")

    # 2. Episodes
    try:
        episodes = load_v30_episode_records(root)
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        findings.fail("meta", "EPISODES_PARQUET_ERROR", f"读取 meta/episodes/*.parquet 失败: {exc}")
        return 0, 0, len(tasks_map), 0, [], [], None, None

    total_episodes = len(episodes)
    lengths: list[int] = []
    for rec in episodes:
        try:
            lengths.append(_episode_length_from_record(rec) or 0)
        except (TypeError, ValueError):
            lengths.append(0)
    ep_indices = _check_episode_index(findings, episodes, lengths, "meta/episodes/*.parquet")
    range_mismatches: list[int] = []
    discontinuous: list[int] = []
    prev_to = 0
    for rec, length in zip(episodes, lengths, strict=True):
        ep_idx = int(rec["episode_index"])
        try:
            from_idx = int(rec["dataset_from_index"])
            to_idx = int(rec["dataset_to_index"])
        except (KeyError, TypeError, ValueError):
            range_mismatches.append(ep_idx)
            continue
        if to_idx - from_idx != length:
            range_mismatches.append(ep_idx)
        if from_idx != prev_to:
            discontinuous.append(ep_idx)
        prev_to = to_idx
    if range_mismatches:
        findings.fail(
            "meta", "EPISODE_LENGTH_INDEX_MISMATCH",
            f"episode length 与 dataset_from_index/dataset_to_index 不一致（如 {range_mismatches[:5]}）",
        )
    if discontinuous:
        findings.fail(
            "meta", "DATASET_INDEX_DISCONTINUOUS",
            f"dataset_from_index/dataset_to_index 不连续或存在重叠/空洞（如 episode {discontinuous[:5]}）",
        )
    total_frames = sum(lengths)
    _check_episode_lengths(findings, info, episodes, lengths, global_fps, "episodes")
    _check_episode_tasks(findings, episodes, tasks_map, "episodes parquet", "tasks.parquet")

    # 3. Stats coverage in episodes parquet
    stats_by_ep = {int(r["episode_index"]): _v30_episode_stats(r) for r in episodes}
    stats_coverage = sum(1 for ep_i in ep_indices if stats_by_ep[ep_i])
    if total_episodes > 0 and stats_coverage < total_episodes:
        findings.warn(
            "stats", "EPISODES_STATS_MISSING",
            f"v3.0 meta/episodes 中有 {total_episodes - stats_coverage}/{total_episodes} 条 episode 缺失 stats/* 字段",
        )
    _check_episode_stats_metadata(
        findings, stats_by_ep, features, dict(zip(ep_indices, lengths, strict=True))
    )

    # 4. Fast existence check across referenced data/video chunk files
    for vk in video_keys:
        validate_video_key(vk)

    file_min_offset: dict[tuple[int, int], int] = {}
    referenced_videos: set[tuple[str, int, int]] = set()
    for r in episodes:
        try:
            key = int(r["data/chunk_index"]), int(r["data/file_index"])
            start = int(r["dataset_from_index"])
        except (KeyError, TypeError, ValueError):
            continue
        file_min_offset[key] = min(start, file_min_offset.get(key, start))
        for vk in video_keys:
            c_col = f"videos/{vk}/chunk_index"
            f_col = f"videos/{vk}/file_index"
            if r.get(c_col) is not None and r.get(f_col) is not None:
                referenced_videos.add((vk, int(r[c_col]), int(r[f_col])))

    missing_data = [
        data_tpl.format(chunk_index=c, file_index=f)
        for c, f in sorted(file_min_offset)
        if not (root / data_tpl.format(chunk_index=c, file_index=f)).is_file()
    ]
    missing_videos = [
        video_tpl.format(video_key=vk, chunk_index=c, file_index=f)
        for vk, c, f in sorted(referenced_videos)
        if not (root / video_tpl.format(video_key=vk, chunk_index=c, file_index=f)).is_file()
    ]
    if missing_data:
        findings.fail(
            "data", "DATA_PARQUET_MISSING",
            f"缺失 {len(missing_data)} 个 v3.0 数据 parquet 文件（如 {missing_data[:3]}）",
        )
    if missing_videos:
        findings.fail(
            "video", "VIDEO_FILE_MISSING",
            f"缺失 {len(missing_videos)} 个 v3.0 视频文件（如 {missing_videos[:3]}）",
        )

    check_info_consistency(findings, info, features, total_episodes)
    referenced = {
        data_tpl.format(chunk_index=c, file_index=f) for c, f in file_min_offset
    } | {
        video_tpl.format(video_key=vk, chunk_index=c, file_index=f)
        for vk, c, f in referenced_videos
    }
    check_unreferenced_files(
        findings, root, str(data_tpl), str(video_tpl) if video_keys else None, referenced
    )
    check_shard_rows(findings, root, data_tpl, episodes, file_min_offset)

    sampled, details, integrity, stereo = _check_samples(
        root, cfg, findings, features, episodes, lengths, set(tasks_map),
        data_tpl, video_tpl, offsets=file_min_offset, global_fps=global_fps,
        stats_by_ep=stats_by_ep, not_checked=not_checked, info=info,
    )
    return (
        total_episodes, total_frames, len(tasks_map), stats_coverage, sampled, details,
        integrity, stereo,
    )


def _check_samples(
    root: Path,
    cfg: InspectConfig,
    findings: Findings,
    features: dict[str, Any],
    episodes: list[dict[str, Any]],
    lengths: list[int],
    valid_task_indices: set[int],
    data_tpl: str,
    video_tpl: str,
    *,
    chunks_size: int = DEFAULT_CHUNK_SIZE,
    offsets: dict[tuple[int, int], int] | None = None,
    global_fps: float | None = None,
    stats_by_ep: dict[int, dict[str, Any]] | None = None,
    not_checked: dict[str, str] | None = None,
    info: dict[str, Any] | None = None,
) -> tuple[list[int], list[EpisodeCheckDetail], dict[str, Any] | None, dict[str, Any] | None]:
    """v2.1 stores individual episodes, v3.0 stores slices of shared files."""
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    non_video_features = [
        k for k, ft in features.items() if ft.get("dtype") not in {"video", "image"}
    ]
    # 5. Deep check on sampled episodes (default 3)
    sample_positions = select_sample_indices(
        len(episodes), cfg.sample_episodes, cfg.check_all_episodes
    )
    sampled_ep_indices: list[int] = []
    details: list[EpisodeCheckDetail] = []
    fingerprints: dict[str, list[int]] = {}
    train_names = [
        name
        for name, ft in features.items()
        if _is_train_feature(name, ft or {}) and (ft or {}).get("dtype") != "string"
    ]
    global_acc: dict[str, dict[str, Any]] = {}
    coverage: dict[str, dict[str, Any]] = {
        name: {"episodes": 0, "frames": 0, "skipped": Counter()} for name in train_names
    }
    stats_by_ep = stats_by_ep or {}
    global_stats: dict[str, Any] | None = None
    stats_error: str | None = None
    stats_path = root / V30_STATS_PATH
    if cfg.check_all_episodes and stats_path.is_file():
        try:
            global_stats = read_stats_json(stats_path)
        except ValueError as exc:
            stats_error = str(exc)

    not_checked = {} if not_checked is None else not_checked
    signals = SignalAudit(
        cfg, features, global_fps, not_checked, summarize=len(sample_positions) >= MIN_GROUP
    )
    visual = VisualAudit(not_checked)
    image_keys = [k for k, ft in features.items() if (ft or {}).get("dtype") == "image"]
    image_columns: dict[Path, set[str]] = {}
    images = ImageColumns()
    wanted = set(non_video_features) | set(REQUIRED_FIELDS)
    index_starts = np.cumsum([0, *lengths]).tolist()

    def read_data(path: Path) -> pa.Table:
        if not image_keys:
            return pq.read_table(path)
        # Image blobs are decoded separately and only on request.
        with pq.ParquetFile(path) as handle:
            names = handle.schema_arrow.names
            image_columns[path] = {k for k in image_keys if k in names}
            return handle.read(columns=[n for n in names if n in wanted])

    read_shard = lru_cache(maxsize=1)(read_data)
    resolve_data = lru_cache(maxsize=1)(
        lambda rel: validate_path_within_root(root / rel, root, "Data parquet")
    )
    read_video = lru_cache(maxsize=128)(
        partial(probe_video, collect_timestamps=True, decode_missing_pts=False)
    )

    @lru_cache(maxsize=128)
    def video_times(path: Path) -> np.ndarray | None:
        stamps = read_video(path).display_timestamps
        return None if stamps is None else np.asarray(stamps, dtype=np.float64)

    shard_samples: dict[tuple[str, Path], Any] = {}
    shard_users: dict[tuple[str, Path], list[int]] = {}
    shard_last: dict[int, list[tuple[str, Path]]] = {}
    video_probes: dict[Any, Any] = {}

    def video_rel(vk: str, rec: dict[str, Any]) -> str | None:
        if offsets is None:
            ep = int(rec["episode_index"])
            return video_tpl.format(video_key=vk, episode_chunk=ep // chunks_size, episode_index=ep)
        vc, vf = rec.get(f"videos/{vk}/chunk_index"), rec.get(f"videos/{vk}/file_index")
        if vc is None or vf is None:
            return None
        return video_tpl.format(video_key=vk, chunk_index=int(vc), file_index=int(vf))

    def samples_without_pts(vk: str, path: Path, pos: int, fps: float, frames_total: int) -> Any:
        if (vk, path) in shard_samples:
            return shard_samples[vk, path]
        if not shard_users:
            resolved: dict[str, Path] = {}
            for p in sample_positions:
                for key in video_keys:
                    try:
                        rel = video_rel(key, episodes[p])
                        if rel is not None and rel not in resolved:
                            resolved[rel] = validate_path_within_root(root / rel, root, "Video file")
                    except (TypeError, ValueError, KeyError, OSError):
                        continue
                    if rel is not None:
                        shard_users.setdefault((key, resolved[rel]), []).append(p)
        users = shard_users[vk, path]
        spans: dict[int, tuple[float, float] | None] = {}
        expected: dict[int, int] = {}
        for p in users:
            other = episodes[p]
            ep = int(other["episode_index"])
            if offsets is None:
                spans[ep], expected[ep] = None, frames_total
            else:
                try:
                    span = (
                        float(other[f"videos/{vk}/from_timestamp"]),
                        float(other[f"videos/{vk}/to_timestamp"]),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(span[0]) and math.isfinite(span[1]):
                    spans[ep], expected[ep] = span, lengths[p]
        try:
            result: Any = decode_shard_samples(path, spans, fps, expected)
        except (OSError, ValueError, IndexError, av.error.FFmpegError) as exc:
            result = exc
        shard_samples[vk, path] = result
        shard_last.setdefault(users[-1], []).append((vk, path))
        return result

    for pos in sample_positions:
        rec = episodes[pos]
        ep_idx = int(rec["episode_index"])
        expected_len = lengths[pos]
        sampled_ep_indices.append(ep_idx)
        issues: list[str] = []

        if offsets is None:
            location = {"episode_chunk": ep_idx // chunks_size, "episode_index": ep_idx}
        else:
            c_idx, f_idx = int(rec["data/chunk_index"]), int(rec["data/file_index"])
            location = {"chunk_index": c_idx, "file_index": f_idx}
        rel_data = data_tpl.format(**location)
        data_path = resolve_data(rel_data)

        parquet_rows: int | None = None
        ts_monotonic: bool | None = None
        ep_table = None
        start, length = 0, expected_len
        if data_path.is_file():
            try:
                if offsets is None:
                    ep_table = read_data(data_path)
                else:
                    start = int(rec["dataset_from_index"]) - offsets[c_idx, f_idx]
                    length = int(rec["dataset_to_index"]) - int(rec["dataset_from_index"])
                    ep_table = read_shard(data_path).slice(start, max(0, length))
            except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
                issues.append(f"parquet 读取失败: {exc}")
        else:
            issues.append(f"缺失 parquet: {rel_data}")

        feats = _EpisodeFeatures(digest=hashlib.sha256() if cfg.check_all_episodes else None)
        if ep_table is None:
            feats.skipped = dict.fromkeys(train_names, "unreadable")
        else:
            try:
                parquet_rows, ts_monotonic = _check_parquet_episode_table(
                    ep_table,
                    ep_idx=ep_idx,
                    expected_length=expected_len,
                    index_start=index_starts[pos],
                    valid_task_indices=valid_task_indices,
                    non_video_features=non_video_features,
                    features=features,
                    issues=issues,
                    findings=findings,
                    fps=global_fps,
                    episode_stats=stats_by_ep.get(ep_idx),
                    out=feats,
                    global_stats=global_stats,
                    gripper_dims=list(cfg.profile.gripper_dims),
                )
            except (TypeError, ValueError, KeyError, pa.ArrowException) as exc:
                issues.append(f"parquet 数据格式错误: {exc}")
                for name in train_names:
                    if name not in feats.stats:
                        feats.skipped.setdefault(name, "format_error")

        if cfg.check_all_episodes:
            frames = ep_table.num_rows if ep_table is not None else 0
            fingerprint = feats.fingerprint()
            if fingerprint is not None:
                fingerprints.setdefault(fingerprint, []).append(ep_idx)
            for name in train_names:
                cov = coverage[name]
                part = feats.stats.get(name)
                if part is None:
                    cov["skipped"][feats.skipped.get(name, "format_error")] += 1
                    continue
                acc = global_acc.get(name)
                if acc is not None and acc["mean"].shape != part["mean"].shape:
                    cov["skipped"]["invalid_shape"] += 1
                    continue
                global_acc[name] = _merge_global_stats(acc, part)
                cov["episodes"] += 1
                cov["frames"] += frames
        signals.observe(findings, ep_idx, repr(rec.get("tasks")), feats.mats, feats.raw_stats)
        motion = feats.mats.get("action", feats.mats.get("observation.state"))
        if image_keys and cfg.decode_media and (ep_table is None or not ep_table.num_rows):
            not_checked["media_decode"] = "部分图片数据不可用，画面检查未执行"
        if image_keys and ep_table is not None:
            present = image_columns.get(data_path, set())
            absent = [k for k in image_keys if k not in present]
            if absent:
                findings.warn(
                    "data", "IMAGE_COLUMN_MISSING",
                    f"Episode {ep_idx}: parquet 缺少图片特征列 {absent[:5]}",
                    detail={"episode_index": ep_idx, "features": absent},
                )
            if cfg.decode_media and ep_table.num_rows:
                idx = sample_indices(ep_table.num_rows)
                for key in image_keys:
                    if key not in present:
                        continue
                    try:
                        column = images.read(data_path, key, start, ep_table.num_rows)
                        frames, sizes = decode_image_samples(root, column, idx)
                    except (OSError, ValueError, TypeError, SyntaxError, pa.ArrowException,
                            Image.DecompressionBombError) as exc:
                        visual.error(findings, ep_idx, key, exc)
                        continue
                    exp_hw = _expected_hw_from_feature(features.get(key) or {})
                    bad = next((s for s in sizes if s != exp_hw), None)
                    if exp_hw is not None and bad is not None:
                        findings.warn(
                            "data", "IMAGE_RESOLUTION_MISMATCH",
                            f"Episode {ep_idx} [{key}]: 图片分辨率与 info.json 声明不一致",
                            detail={"episode_index": ep_idx, "camera": key,
                                    "expected": list(exp_hw), "actual": list(bad)},
                        )
                    visual.observe(findings, ep_idx, key, idx, frames, motion)
        del feats, ep_table

        video_frames: dict[str, int] = {}
        video_codecs: dict[str, str] = {}
        video_resolutions: dict[str, str] = {}

        for vk in video_keys:
            rel_vid = video_rel(vk, rec)
            if rel_vid is None:
                issues.append(f"[{vk}] 缺少视频分片元数据")
                continue
            vid_path = validate_path_within_root(root / rel_vid, root, "Video file")
            if not vid_path.is_file():
                issues.append(f"[{vk}] 缺失视频: {rel_vid}")
                continue
            try:
                vp = read_video(vid_path)
                video_probes[vid_path] = vp
                video_codecs[vk] = vp.codec
                video_resolutions[vk] = f"{vp.width}x{vp.height}"
                ft_info = video_feature_meta(features.get(vk, {}) or {})
                raw_video_fps = ft_info.get("video.fps")
                declared_fps = _parse_positive_fps(raw_video_fps)
                if raw_video_fps is not None and declared_fps is None:
                    issues.append(f"[{vk}] video.fps 非法: {raw_video_fps!r}")
                elif declared_fps is None:
                    declared_fps = global_fps
                if (
                    declared_fps is not None
                    and vp.avg_fps is not None
                    and not _fps_close(float(vp.avg_fps), declared_fps)
                ):
                    findings.fail(
                        "video", "VIDEO_FPS_MISMATCH",
                        f"Episode {ep_idx} [{vk}]: 视频 fps ({vp.avg_fps}) 与声明 fps ({declared_fps}) 不一致",
                    )
                    issues.append(
                        f"[{vk}] 视频 fps ({vp.avg_fps}) != 声明 fps ({declared_fps})"
                    )
                exp_codec = ft_info.get("video.codec")
                if exp_codec and canonical_codec_name(vp.codec) != canonical_codec_name(str(exp_codec)):
                    findings.warn(
                        "video", "VIDEO_CODEC_MISMATCH",
                        f"Episode {ep_idx} [{vk}]: 实际编码 '{vp.codec}' 与 "
                        f"info.json 声明 '{exp_codec}' 不一致",
                    )
                if offsets is None:
                    video_frames[vk] = vp.frame_count
                    if vp.frame_count != expected_len:
                        issues.append(
                            f"[{vk}] 视频帧数 ({vp.frame_count}) != episode length ({expected_len})"
                        )
                else:
                    start_s = float(rec[f"videos/{vk}/from_timestamp"])
                    end_s = float(rec[f"videos/{vk}/to_timestamp"])
                    fps_use = vp.avg_fps or global_fps or 30.0
                    est_frames = round((end_s - start_s) * fps_use)
                    video_frames[vk] = est_frames

                    if start_s >= end_s:
                        issues.append(f"[{vk}] 视频时间区间非法 [{start_s}, {end_s}]")
                    elif vp.duration_s is not None and end_s > vp.duration_s + (2.0 / max(fps_use, 1.0)):
                        issues.append(
                            f"[{vk}] to_timestamp ({end_s:.3f}s) 超出视频时长 ({vp.duration_s:.3f}s)"
                        )
                    if abs(est_frames - expected_len) > 1:
                        issues.append(
                            f"[{vk}] 时间区间估算帧数 ({est_frames}) 与 episode length ({expected_len}) 偏差过大"
                        )
                times = video_times(vid_path)
                if times is None:
                    not_checked["video_timing"] = "部分视频缺少帧时间戳"
                else:
                    timing_fps = declared_fps or vp.avg_fps or global_fps
                    if timing_fps and (offsets is None or start_s < end_s):
                        check_video_timing(
                            findings, ep_idx, vk, times, timing_fps, expected_len,
                            None if offsets is None else (start_s, end_s), video_frames[vk],
                        )
                if cfg.decode_media:
                    idx, frames, error = [], [], None
                    if times is None:
                        found = samples_without_pts(
                            vk, vid_path, pos, vp.avg_fps or global_fps or 30.0, vp.frame_count
                        )
                        if isinstance(found, Exception):
                            error = found
                        elif found is None:
                            not_checked["media_decode"] = "部分视频缺少帧时间戳，无法定位画面"
                        else:
                            idx, frames = found.get(ep_idx, ([], []))
                    else:
                        base, count = 0, times.size
                        if offsets is not None:
                            half = 0.5 / max(fps_use, 1.0)
                            base = int(np.searchsorted(times, start_s - half))
                            count = int(np.searchsorted(times, end_s - half)) - base
                        idx = sample_indices(count)
                        if idx:
                            try:
                                frames = decode_video_samples(
                                    vid_path, times, [base + i for i in idx]
                                )
                            except (OSError, ValueError, IndexError, av.error.FFmpegError) as exc:
                                error = exc
                    if error is not None:
                        visual.error(findings, ep_idx, vk, error)
                    elif idx:
                        visual.observe(findings, ep_idx, vk, idx, frames, motion)
                    else:
                        not_checked.setdefault(
                            "media_decode", "部分视频没有可抽样的帧，画面检查未执行"
                        )
                exp_hw = _expected_hw_from_feature(features.get(vk, {}))
                if exp_hw is not None and (vp.height, vp.width) != exp_hw:
                    issues.append(
                        f"[{vk}] 视频分辨率 ({vp.width}x{vp.height}) != info.json ({exp_hw[1]}x{exp_hw[0]})"
                    )
            except (OSError, ValueError, av.error.FFmpegError) as exc:
                issues.append(f"[{vk}] 视频探测失败: {exc}")

        for done in shard_last.pop(pos, ()):
            shard_samples.pop(done, None)

        if issues:
            findings.fail(
                "episode", "EPISODE_CHECK_FAILED",
                f"Episode {ep_idx} 校验失败: {'; '.join(issues)}", detail={"episode_index": ep_idx, "issues": issues},
            )

        details.append(
            EpisodeCheckDetail(
                episode_index=ep_idx,
                expected_length=expected_len,
                parquet_path=rel_data,
                parquet_rows=parquet_rows,
                timestamp_monotonic=ts_monotonic,
                video_frames=video_frames,
                video_codecs=video_codecs,
                video_resolutions=video_resolutions,
                ok=len(issues) == 0,
                issues=issues,
            )
        )

    images.close()
    shard_samples.clear()
    read_shard.cache_clear()
    integrity, stereo = _run_extra_checks(
        root, info or {}, cfg, findings, episodes, sampled_ep_indices, video_probes
    )
    video_times.cache_clear()
    read_video.cache_clear()
    dup_groups = [eps for eps in fingerprints.values() if len(eps) > 1]
    signals.finish(findings, dup_groups)
    if video_keys or image_keys:
        if cfg.decode_media:
            visual.finish(findings)
        else:
            not_checked["media_decode"] = "未开启 --decode，未检查画面内容"
    if not cfg.check_all_episodes:
        not_checked["duplicate_episode"] = "仅在 --all 全量检查时执行"
        not_checked["global_stats"] = "仅在 --all 全量检查时执行"
        return sampled_ep_indices, details, integrity, stereo

    if dup_groups:
        tasks_of = {int(rec["episode_index"]): repr(rec.get("tasks")) for rec in episodes}
        tasks_differ = [
            group for group in dup_groups if len({tasks_of[ep] for ep in group}) > 1
        ]
        findings.warn(
            "data",
            "DUPLICATE_EPISODE",
            f"发现数值轨迹重复的 episode 组（如 {dup_groups[0][:5]}），"
            "仅比较 action/observation 数值，未比较视频内容",
            detail={
                "groups": dup_groups[:5],
                "scope": "numeric_trajectory",
                "features": train_names,
                "tasks_differ": tasks_differ[:5],
                "video_compared": False,
            },
        )

    if stats_error is not None:
        findings.fail(
            "stats", "STATS_JSON_INVALID", stats_error,
            detail={"path": V30_STATS_PATH, "reason": "unreadable"},
        )
    elif global_stats is None:
        if offsets is not None:
            findings.warn(
                "stats", "STATS_JSON_MISSING",
                f"v3.0 数据集缺失全局统计文件: {V30_STATS_PATH}",
                detail={"path": V30_STATS_PATH},
            )
    else:
        length_map = {int(rec["episode_index"]): n for rec, n in zip(episodes, lengths, strict=True)}
        _check_global_stats(
            findings, global_stats, features, train_names, global_acc, coverage,
            stats_by_ep, length_map, lengths,
        )

    return sampled_ep_indices, details, integrity, stereo


def _validate_global_feature_stats(
    findings: Findings, feat: str, stored: Any, feature: Any
) -> int | None:
    """Validate the structure of one meta/stats.json entry and return its count."""
    def invalid(reason: str, field_name: str | None = None) -> None:
        detail = {"path": V30_STATS_PATH, "feature": feat, "reason": reason}
        if field_name is not None:
            detail["field"] = field_name
        findings.fail(
            "stats", "STATS_JSON_INVALID", f"meta/stats.json 中 {feat} 非法: {reason}",
            detail=detail,
        )

    if not isinstance(stored, dict):
        invalid("统计项必须是对象")
        return None
    missing = [key for key in STAT_KEYS if key not in stored]
    if missing:
        findings.warn(
            "stats", "STATS_JSON_INCOMPLETE",
            f"meta/stats.json 中 {feat} 缺少字段 ({', '.join(missing)})",
            detail={"feature": feat, "fields": missing},
        )
    shapes: dict[str, tuple[int, ...]] = {}
    for key, value in stored.items():
        if key == "count" or not (key in STAT_KEYS or (key.startswith("q") and key[1:].isdigit())):
            continue
        try:
            shapes[key] = stats_array(value).shape
        except ValueError as exc:
            invalid(f"{key} {exc}", key)
            return None
    if len(set(shapes.values())) > 1:
        invalid("各统计字段 shape 不一致")
        return None
    if shapes and is_per_frame_feature(feature):
        declared = _declared_shape(feature)
        shape = list(next(iter(shapes.values())))
        if declared is not None and shape != declared and not (
            len(declared) > 1 and shape == declared[-1:]
        ):
            invalid(f"统计 shape {shape} 与特征 shape {declared} 不一致")
            return None
    if "count" not in stored:
        return None
    try:
        return parse_stats_count(stored["count"], f"meta/stats.json {feat}.count")
    except ValueError as exc:
        invalid(str(exc), "count")
        return None


def _check_global_stats(
    findings: Findings,
    global_stats: dict[str, Any],
    features: dict[str, Any],
    train_names: list[str],
    global_acc: dict[str, dict[str, Any]],
    coverage: dict[str, dict[str, Any]],
    stats_by_ep: dict[int, dict[str, Any]],
    lengths: dict[int, int],
    all_lengths: list[int],
) -> None:
    for feat in train_names:
        if feat not in global_stats and is_per_frame_feature(features.get(feat)):
            findings.warn(
                "stats", "STATS_JSON_INCOMPLETE",
                f"meta/stats.json 缺少特征 {feat}",
                detail={"feature": feat, "fields": list(STAT_KEYS)},
            )
    valid_stats: list[tuple[str, Any]] = []
    for feat, stored in global_stats.items():
        count = _validate_global_feature_stats(findings, feat, stored, features.get(feat))
        if count is not None:
            valid_stats.append((feat, stored))
            problem = global_count_problem(feat, count, stats_by_ep, lengths, features)
            if problem is not None:
                report_count_problems(findings, [problem])

    check_quantiles(findings, valid_stats, V30_STATS_PATH)

    total_episodes = len(all_lengths)
    for feat in train_names:
        stored = global_stats.get(feat)
        if not isinstance(stored, dict):
            continue
        cov = coverage[feat]
        if cov["episodes"] < total_episodes:
            skipped = dict(cov["skipped"])
            findings.warn(
                "stats", "STATS_COVERAGE_INCOMPLETE",
                f"{feat} 仅 {cov['episodes']}/{total_episodes} 条 episode 可用于统计，"
                "跳过与 meta/stats.json 的全局比较",
                detail={
                    "feature": feat,
                    "episodes": cov["episodes"],
                    "total_episodes": total_episodes,
                    "frames": cov["frames"],
                    "total_frames": sum(all_lengths),
                    "coverage": cov["episodes"] / total_episodes,
                    "skipped": skipped,
                },
            )
        elif feat in global_acc:
            mismatched = _mismatched_stats(global_acc[feat], stored)
            if mismatched:
                findings.warn(
                    "stats",
                    "STATS_VALUE_MISMATCH",
                    f"meta/stats.json 中 {feat} 与实际数据不一致 ({', '.join(mismatched)})",
                    detail={"feature": feat, "fields": mismatched},
                )
        if _stats_std_is_zero(stored.get("std")):
            findings.warn(
                "stats",
                "STATS_STD_ZERO",
                f"meta/stats.json 中 {feat} 的 std 为 0",
            )


def inspect_lerobot_dataset(
    dataset_dir: str | Path,
    config: InspectConfig | None = None,
    output_json: str | Path | None = None,
) -> LeRobotInspectReport:
    """Inspect and validate a LeRobot v2.1 or v3.0 dataset (sampling 3 episodes by default)."""
    cfg = config or InspectConfig()
    root = Path(dataset_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    out_path = validate_inspect_output_path(output_json, [root])

    findings = Findings()
    not_checked: dict[str, str] = {}
    info_path = root / V21_INFO_PATH
    if not info_path.is_file():
        findings.fail("meta", "INFO_JSON_MISSING", f"未找到 LeRobot 元数据文件: {V21_INFO_PATH}")
    else:
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if not isinstance(info, dict):
                raise TypeError(
                    f"meta/info.json 顶层必须是 JSON 对象，实际为 {type(info).__name__}"
                )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            findings.fail("meta", "INFO_JSON_INVALID", f"解析 meta/info.json 失败: {exc}")
    if findings:
        report = LeRobotInspectReport(
            dataset_name=root.name,
            dataset_path=str(root),
            generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            codebase_version="unknown",
            overall_status=Severity.FAIL,
            findings=findings,
        )
        _maybe_write_json(report, out_path)
        return report

    version = str(info.get("codebase_version", "unknown"))
    features = info.get("features", {}) or {}
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    feature_keys = list(features.keys())
    fps = _parse_positive_fps(info.get("fps"))
    if info.get("fps") is None:
        findings.fail("meta", "FPS_MISSING", "meta/info.json 缺失 fps")
    elif fps is None:
        findings.fail("meta", "FPS_INVALID", f"meta/info.json fps 非法: {info.get('fps')!r}")
    robot_type = str(info["robot_type"]) if info.get("robot_type") is not None else None
    chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    total_chunks = int(info["total_chunks"]) if info.get("total_chunks") is not None else None

    if version in (LEROBOT_V21, LEROBOT_V30) and (absent := undeclared_required_fields(features)):
        findings.fail(
            "meta", "REQUIRED_FIELD_MISSING",
            f"meta/info.json 未声明必需字段: {', '.join(absent)}",
            detail={"source": "meta", "fields": absent},
        )
    integrity = None
    stereo = None
    if version == LEROBOT_V21:
        tot_ep, tot_fr, tot_tasks, stats_cov, sampled_eps, details, integrity, stereo = _inspect_v21(
            root, info, cfg, findings, not_checked
        )
    elif version == LEROBOT_V30:
        tot_ep, tot_fr, tot_tasks, stats_cov, sampled_eps, details, integrity, stereo = _inspect_v30(
            root, info, cfg, findings, not_checked
        )
    else:
        findings.fail(
            "meta", "UNSUPPORTED_CODEBASE_VERSION",
            f"不支持的 LeRobot codebase_version: '{version}'（当前支持 v2.1 / v3.0）",
        )
        tot_ep = int(info.get("total_episodes") or 0)
        tot_fr = int(info.get("total_frames") or 0)
        tot_tasks = int(info.get("total_tasks") or 0)
        stats_cov = 0
        sampled_eps = []
        details = []

    report = LeRobotInspectReport(
        dataset_name=root.name,
        dataset_path=str(root),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        codebase_version=version,
        overall_status=compute_overall_status(findings),
        fps=fps,
        robot_type=robot_type,
        total_episodes=tot_ep,
        total_frames=tot_fr,
        total_tasks=tot_tasks,
        total_chunks=total_chunks,
        chunks_size=chunks_size,
        video_keys=video_keys,
        feature_keys=feature_keys,
        stats_coverage_episodes=stats_cov,
        sampled_episode_indices=sampled_eps,
        checked_all_episodes=(len(sampled_eps) == tot_ep),
        episode_details=details,
        findings=findings,
        not_checked=not_checked,
        integrity=integrity,
        stereo=stereo,
    )
    _maybe_write_json(report, out_path)
    return report


def _maybe_write_json(report: LeRobotInspectReport, out_path: Path | None) -> None:
    if out_path is None:
        return
    write_json_atomic(out_path, report.model_dump(mode="json"))
