"""LeRobot v2.1 and v3.0 dataset inspector / validator with fast 3-episode sampling."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import av
import jsonlines
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_tools.common.findings import Findings, Severity
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.convert.lerobot.convert_v3_to_v2 import load_v30_episode_records, load_v30_tasks
from dataset_tools.convert.lerobot.schema import (
    DEFAULT_CHUNK_SIZE,
    LEROBOT_V21,
    LEROBOT_V30,
    V21_DATA_PATH_TEMPLATE,
    V21_EPISODES_PATH,
    V21_EPISODES_STATS_PATH,
    V21_INFO_PATH,
    V21_TASKS_PATH,
    V21_VIDEO_PATH_TEMPLATE,
    V30_DATA_PATH_TEMPLATE,
    V30_VIDEO_PATH_TEMPLATE,
    EpisodeCheckDetail,
    InspectConfig,
    LeRobotInspectReport,
    compute_overall_status,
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


def _parquet_column_shape(column: Any) -> list[int] | None:
    typ = column.type
    if pa.types.is_fixed_size_list(typ):
        return [int(typ.list_size)]
    if pa.types.is_list(typ) or pa.types.is_large_list(typ):
        if len(column) == 0:
            return None
        lengths = pc.list_value_length(column)
        min_len = pc.min(lengths).as_py()
        max_len = pc.max(lengths).as_py()
        if min_len is None or max_len is None:
            return None
        if int(min_len) != int(max_len):
            return [-1]
        return [int(min_len)]
    return [1]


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


def _check_parquet_episode_table(
    table: Any,
    *,
    ep_idx: int,
    expected_length: int,
    valid_task_indices: set[int],
    non_video_features: list[str],
    features: dict[str, Any],
    issues: list[str],
) -> tuple[int, bool | None]:
    num_rows = int(table.num_rows)
    if num_rows != expected_length:
        issues.append(f"parquet 行数 ({num_rows}) != episode length ({expected_length})")

    cols = set(table.column_names)
    missing_cols = [f for f in non_video_features if f not in cols]
    if missing_cols:
        issues.append(f"parquet 缺失特征列: {', '.join(missing_cols[:5])}")

    for feat_name in non_video_features:
        if feat_name not in cols or num_rows <= 0:
            continue
        declared = _declared_shape(features.get(feat_name) or {})
        if declared is None or len(declared) != 1:
            continue
        actual = _parquet_column_shape(table.column(feat_name))
        if actual is None:
            continue
        if actual == [-1]:
            issues.append(f"{feat_name} 列向量长度不一致")
        elif actual != declared:
            issues.append(f"{feat_name} 实际 shape {actual} != info.json {declared}")

    if "episode_index" in cols and num_rows > 0:
        bad_ep = pc.any(pc.not_equal(table.column("episode_index"), ep_idx)).as_py()
        if bad_ep:
            issues.append(f"parquet episode_index 列存在非 {ep_idx} 的值")

    if "frame_index" in cols and num_rows > 0:
        fi = table.column("frame_index").to_numpy(zero_copy_only=False)
        expected_fi = np.arange(num_rows, dtype=fi.dtype)
        if not np.array_equal(fi, expected_fi):
            issues.append("frame_index 未从 0 连续递增")

    ts_monotonic: bool | None = None
    if "timestamp" in cols and num_rows > 1:
        ts = table.column("timestamp").to_numpy(zero_copy_only=False).astype(np.float64)
        diffs = np.diff(ts)
        ts_monotonic = bool(np.all(diffs >= -1e-9))
        if not ts_monotonic:
            issues.append(f"timestamp 存在倒退 ({int(np.sum(diffs < -1e-9))} 处)")
    elif "timestamp" in cols:
        ts_monotonic = True

    if "task_index" in cols and valid_task_indices and num_rows > 0:
        uniq = {
            int(x) for x in pc.unique(table.column("task_index")).to_pylist() if x is not None
        }
        unknown_tasks = sorted(uniq - valid_task_indices)
        if unknown_tasks:
            issues.append(f"task_index 引用了未定义任务: {unknown_tasks[:5]}")

    return num_rows, ts_monotonic


def _inspect_v21(
    root: Path,
    info: dict[str, Any],
    cfg: InspectConfig,
    findings: Findings,
) -> tuple[int, int, int, int, list[int], list[EpisodeCheckDetail]]:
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
    tasks_map: dict[int, str] = {}
    if not tasks_path.is_file():
        findings.fail("meta", "TASKS_FILE_MISSING", f"缺失任务清单文件: {V21_TASKS_PATH}")
    else:
        try:
            with jsonlines.open(tasks_path, mode="r") as reader:
                for row in reader:
                    t_idx = int(row["task_index"])
                    if t_idx in tasks_map:
                        findings.fail(
                            "meta", "DUPLICATE_TASK_INDEX",
                            f"meta/tasks.jsonl 中存在重复的 task_index={t_idx}",
                        )
                    tasks_map[t_idx] = str(row.get("task", ""))
        except (OSError, jsonlines.InvalidLineError, KeyError, TypeError, ValueError) as exc:
            findings.fail("meta", "TASKS_FILE_INVALID", f"解析 {V21_TASKS_PATH} 失败: {exc}")
        else:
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
        return 0, 0, len(tasks_map), 0, [], []

    try:
        with jsonlines.open(episodes_path, mode="r") as reader:
            episodes = list(reader)
        episodes.sort(key=lambda r: int(r["episode_index"]))
    except (OSError, jsonlines.InvalidLineError, KeyError, TypeError, ValueError) as exc:
        findings.fail("meta", "EPISODES_FILE_INVALID", f"解析 {V21_EPISODES_PATH} 失败: {exc}")
        return 0, 0, len(tasks_map), 0, [], []

    ep_indices = [int(r["episode_index"]) for r in episodes]
    if ep_indices != list(range(len(episodes))):
        findings.fail(
            "meta", "EPISODE_INDEX_DISCONTINUOUS",
            "meta/episodes.jsonl 中的 episode_index 不连续或存在重复",
        )

    total_episodes = len(episodes)
    lengths = [int(r.get("length", 0) or 0) for r in episodes]
    invalid_lengths = [
        int(ep["episode_index"]) for ep, length in zip(episodes, lengths, strict=True) if length <= 0
    ]
    if invalid_lengths:
        findings.fail(
            "meta", "EPISODE_LENGTH_INVALID",
            f"存在 length <= 0 的 episode（如 {invalid_lengths[:5]}）",
        )
    total_frames = sum(lengths)

    if info.get("total_episodes") is not None and total_episodes != int(info["total_episodes"]):
        findings.fail(
            "meta", "TOTAL_EPISODES_MISMATCH",
            f"episodes.jsonl 数量 ({total_episodes}) != info.json total_episodes ({info['total_episodes']})",
        )
    if info.get("total_frames") is not None and total_frames != int(info["total_frames"]):
        findings.fail(
            "meta", "TOTAL_FRAMES_MISMATCH",
            f"episodes.jsonl length 求和 ({total_frames}) != info.json total_frames ({info['total_frames']})",
        )

    # Check task names referenced in episodes.jsonl
    known_task_texts = set(tasks_map.values())
    if known_task_texts:
        unknown_ep_tasks: set[str] = set()
        for ep in episodes:
            for t in ep.get("tasks", []) or []:
                if str(t) not in known_task_texts:
                    unknown_ep_tasks.add(str(t))
        if unknown_ep_tasks:
            findings.warn(
                "meta", "EPISODE_UNKNOWN_TASK",
                f"episodes.jsonl 引用了未在 tasks.jsonl 中出现的任务描述: {sorted(unknown_ep_tasks)[:3]}",
            )

    # 3. Episodes Stats
    stats_path = root / V21_EPISODES_STATS_PATH
    stats_coverage = 0
    if not stats_path.is_file():
        findings.fail("stats", "EPISODES_STATS_MISSING", f"缺失统计量文件: {V21_EPISODES_STATS_PATH}")
    else:
        stats_by_ep: dict[int, dict[str, Any]] = {}
        try:
            with jsonlines.open(stats_path, mode="r") as reader:
                for row in reader:
                    stats_by_ep[int(row["episode_index"])] = row.get("stats") or {}
        except (OSError, jsonlines.InvalidLineError, KeyError, TypeError, ValueError) as exc:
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

    # 4. Fast file existence scan across ALL episodes
    missing_data_files: list[str] = []
    missing_video_files: list[str] = []
    for vk in video_keys:
        validate_video_key(vk)

    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        ep_chunk = ep_idx // chunks_size
        rel_data = str(data_tpl).format(episode_chunk=ep_chunk, episode_index=ep_idx)
        if not (root / rel_data).is_file():
            missing_data_files.append(rel_data)
        for vk in video_keys:
            rel_vid = str(video_tpl).format(
                episode_chunk=ep_chunk, video_key=vk, episode_index=ep_idx
            )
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

    sampled, details = _check_samples(
        root, cfg, findings, features, episodes, lengths, set(tasks_map),
        data_tpl, video_tpl, chunks_size=chunks_size, global_fps=global_fps,
    )
    return total_episodes, total_frames, len(tasks_map), stats_coverage, sampled, details


def _inspect_v30(
    root: Path,
    info: dict[str, Any],
    cfg: InspectConfig,
    findings: Findings,
) -> tuple[int, int, int, int, list[int], list[EpisodeCheckDetail]]:
    features = info.get("features", {}) or {}
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    data_tpl = info.get("data_path") or V30_DATA_PATH_TEMPLATE
    video_tpl = info.get("video_path") or V30_VIDEO_PATH_TEMPLATE
    global_fps = _parse_positive_fps(info.get("fps"))

    # 1. Tasks
    tasks_map: dict[int, str] = {}
    try:
        tasks = load_v30_tasks(root)
        for t_idx, t_str in tasks:
            if t_idx in tasks_map:
                findings.fail(
                    "meta", "DUPLICATE_TASK_INDEX",
                    f"meta/tasks.parquet 中存在重复的 task_index={t_idx}",
                )
            tasks_map[t_idx] = t_str
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        findings.fail("meta", "TASKS_PARQUET_ERROR", f"读取 meta/tasks.parquet 失败: {exc}")

    # 2. Episodes
    try:
        episodes = load_v30_episode_records(root)
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        findings.fail("meta", "EPISODES_PARQUET_ERROR", f"读取 meta/episodes/*.parquet 失败: {exc}")
        return 0, 0, len(tasks_map), 0, [], []

    ep_indices = [int(r["episode_index"]) for r in episodes]
    if ep_indices != list(range(len(episodes))):
        findings.fail(
            "meta", "EPISODE_INDEX_DISCONTINUOUS",
            "meta/episodes/*.parquet 中的 episode_index 不连续或存在重复",
        )

    total_episodes = len(episodes)
    lengths: list[int] = []
    for rec in episodes:
        try:
            if rec.get("length") is not None:
                lengths.append(int(rec["length"]))
            else:
                lengths.append(int(rec["dataset_to_index"]) - int(rec["dataset_from_index"]))
        except (KeyError, TypeError, ValueError):
            lengths.append(0)
    invalid_lengths = [
        int(ep["episode_index"]) for ep, length in zip(episodes, lengths, strict=True) if length <= 0
    ]
    if invalid_lengths:
        findings.fail(
            "meta", "EPISODE_LENGTH_INVALID",
            f"存在 length <= 0 的 episode（如 {invalid_lengths[:5]}）",
        )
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

    if info.get("total_episodes") is not None and total_episodes != int(info["total_episodes"]):
        findings.fail(
            "meta", "TOTAL_EPISODES_MISMATCH",
            f"episodes 数量 ({total_episodes}) != info.json total_episodes ({info['total_episodes']})",
        )
    if info.get("total_frames") is not None and total_frames != int(info["total_frames"]):
        findings.fail(
            "meta", "TOTAL_FRAMES_MISMATCH",
            f"episodes length 求和 ({total_frames}) != info.json total_frames ({info['total_frames']})",
        )

    # 3. Stats coverage in episodes parquet
    stats_coverage = sum(
        1
        for r in episodes
        if any(k.startswith("stats/") and r[k] is not None for k in r)
    )
    if total_episodes > 0 and stats_coverage < total_episodes:
        findings.warn(
            "stats", "EPISODES_STATS_MISSING",
            f"v3.0 meta/episodes 中有 {total_episodes - stats_coverage}/{total_episodes} 条 episode 缺失 stats/* 字段",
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

    sampled, details = _check_samples(
        root, cfg, findings, features, episodes, lengths, set(tasks_map),
        data_tpl, video_tpl, offsets=file_min_offset, global_fps=global_fps,
    )
    return total_episodes, total_frames, len(tasks_map), stats_coverage, sampled, details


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
) -> tuple[list[int], list[EpisodeCheckDetail]]:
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
    read_shard = lru_cache(maxsize=1)(pq.read_table)
    read_video = lru_cache(maxsize=128)(probe_video)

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
        data_path = validate_path_within_root(root / rel_data, root, "Data parquet")

        parquet_rows: int | None = None
        ts_monotonic: bool | None = None
        if data_path.is_file():
            try:
                if offsets is None:
                    ep_table = pq.read_table(data_path)
                else:
                    start = int(rec["dataset_from_index"]) - offsets[c_idx, f_idx]
                    length = int(rec["dataset_to_index"]) - int(rec["dataset_from_index"])
                    ep_table = read_shard(data_path).slice(start, max(0, length))
                parquet_rows, ts_monotonic = _check_parquet_episode_table(
                    ep_table,
                    ep_idx=ep_idx,
                    expected_length=expected_len,
                    valid_task_indices=valid_task_indices,
                    non_video_features=non_video_features,
                    features=features,
                    issues=issues,
                )
            except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
                issues.append(f"parquet 读取失败: {exc}")
        else:
            issues.append(f"缺失 parquet: {rel_data}")

        video_frames: dict[str, int] = {}
        video_codecs: dict[str, str] = {}
        video_resolutions: dict[str, str] = {}

        for vk in video_keys:
            if offsets is None:
                rel_vid = video_tpl.format(video_key=vk, **location)
            else:
                vc = rec.get(f"videos/{vk}/chunk_index")
                vf = rec.get(f"videos/{vk}/file_index")
                if vc is None or vf is None:
                    issues.append(f"[{vk}] 缺少视频分片元数据")
                    continue
                rel_vid = video_tpl.format(video_key=vk, chunk_index=int(vc), file_index=int(vf))
            vid_path = validate_path_within_root(root / rel_vid, root, "Video file")
            if not vid_path.is_file():
                issues.append(f"[{vk}] 缺失视频: {rel_vid}")
                continue
            try:
                vp = read_video(vid_path)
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
                exp_hw = _expected_hw_from_feature(features.get(vk, {}))
                if exp_hw is not None and (vp.height, vp.width) != exp_hw:
                    issues.append(
                        f"[{vk}] 视频分辨率 ({vp.width}x{vp.height}) != info.json ({exp_hw[1]}x{exp_hw[0]})"
                    )
            except (OSError, ValueError, av.error.FFmpegError) as exc:
                issues.append(f"[{vk}] 视频探测失败: {exc}")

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

    return sampled_ep_indices, details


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

    findings = Findings()
    info_path = root / V21_INFO_PATH
    if not info_path.is_file():
        findings.fail("meta", "INFO_JSON_MISSING", f"未找到 LeRobot 元数据文件: {V21_INFO_PATH}")
    else:
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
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
        _maybe_write_json(report, output_json)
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

    if version == LEROBOT_V21:
        tot_ep, tot_fr, tot_tasks, stats_cov, sampled_eps, details = _inspect_v21(
            root, info, cfg, findings
        )
    elif version == LEROBOT_V30:
        tot_ep, tot_fr, tot_tasks, stats_cov, sampled_eps, details = _inspect_v30(
            root, info, cfg, findings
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
    )
    _maybe_write_json(report, output_json)
    return report


def _maybe_write_json(report: LeRobotInspectReport, output_json: str | Path | None) -> None:
    if output_json is None:
        return
    out_path = Path(output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
