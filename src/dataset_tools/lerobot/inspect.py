"""LeRobot v2.1 and v3.0 dataset inspector / validator with fast 3-episode sampling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import jsonlines
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_tools.lerobot.convert_v3_to_v2 import load_v30_episode_records, load_v30_tasks
from dataset_tools.lerobot.schema import (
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
    select_sample_indices,
    validate_path_within_root,
    validate_video_key,
)
from dataset_tools.lerobot.video import VideoProbeInfo, canonical_codec_name, probe_video
from dataset_tools.models import Finding, Severity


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
    ft_info = ft.get("info")
    if isinstance(ft_info, dict) and ft_info.get("video.height") and ft_info.get("video.width"):
        return int(ft_info["video.height"]), int(ft_info["video.width"])
    return None


def _check_parquet_episode_table(
    table: Any,
    *,
    ep_idx: int,
    expected_length: int,
    valid_task_indices: set[int],
    non_video_features: list[str],
    issues: list[str],
) -> tuple[int, bool | None]:
    num_rows = int(table.num_rows)
    if num_rows != expected_length:
        issues.append(f"parquet 行数 ({num_rows}) != episode length ({expected_length})")

    cols = set(table.column_names)
    missing_cols = [f for f in non_video_features if f not in cols]
    if missing_cols:
        issues.append(f"parquet 缺失特征列: {', '.join(missing_cols[:5])}")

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
    findings: list[Finding],
) -> tuple[int, int, int, int, list[int], list[EpisodeCheckDetail]]:
    features = info.get("features", {}) or {}
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    non_video_features = [
        k for k, ft in features.items() if ft.get("dtype") not in {"video", "image"}
    ]
    chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    data_tpl = info.get("data_path") or V21_DATA_PATH_TEMPLATE
    video_tpl = info.get("video_path") or V21_VIDEO_PATH_TEMPLATE

    # Check v2.1 info.json schema conventions & safe template formatting
    if "data_files_size_in_mb" in info or "video_files_size_in_mb" in info:
        findings.append(
            Finding(
                code="V21_LEFTOVER_V30_KEYS",
                severity=Severity.WARN,
                category="meta",
                message="v2.1 的 meta/info.json 中仍残留 v3.0 专属字段 (data_files_size_in_mb / video_files_size_in_mb)",
            )
        )
    try:
        if "{episode_index" not in str(data_tpl):
            raise ValueError("missing {episode_index}")
        str(data_tpl).format(episode_chunk=0, episode_index=0)
    except (KeyError, ValueError, IndexError):
        findings.append(
            Finding(
                code="V21_INVALID_DATA_PATH_TEMPLATE",
                severity=Severity.FAIL,
                category="meta",
                message=f"v2.1 data_path 模板不符合规范: {data_tpl}",
            )
        )
        data_tpl = V21_DATA_PATH_TEMPLATE
    if video_keys:
        try:
            if not info.get("video_path") or "{episode_index" not in str(video_tpl):
                raise ValueError("missing video_path or {episode_index}")
            str(video_tpl).format(episode_chunk=0, video_key=video_keys[0], episode_index=0)
        except (KeyError, ValueError, IndexError):
            findings.append(
                Finding(
                    code="V21_INVALID_VIDEO_PATH_TEMPLATE",
                    severity=Severity.FAIL,
                    category="meta",
                    message=f"v2.1 video_path 模板缺失或不符合规范: {info.get('video_path')}",
                )
            )
            video_tpl = V21_VIDEO_PATH_TEMPLATE

    # 1. Tasks
    tasks_path = root / V21_TASKS_PATH
    tasks_map: dict[int, str] = {}
    if not tasks_path.is_file():
        findings.append(
            Finding(
                code="TASKS_FILE_MISSING",
                severity=Severity.FAIL,
                category="meta",
                message=f"缺失任务清单文件: {V21_TASKS_PATH}",
            )
        )
    else:
        try:
            with jsonlines.open(tasks_path, mode="r") as reader:
                for row in reader:
                    t_idx = int(row["task_index"])
                    if t_idx in tasks_map:
                        findings.append(
                            Finding(
                                code="DUPLICATE_TASK_INDEX",
                                severity=Severity.FAIL,
                                category="meta",
                                message=f"meta/tasks.jsonl 中存在重复的 task_index={t_idx}",
                            )
                        )
                    tasks_map[t_idx] = str(row.get("task", ""))
        except (OSError, jsonlines.InvalidLineError, KeyError, TypeError, ValueError) as exc:
            findings.append(
                Finding(
                    code="TASKS_FILE_INVALID",
                    severity=Severity.FAIL,
                    category="meta",
                    message=f"解析 {V21_TASKS_PATH} 失败: {exc}",
                )
            )
        else:
            if info.get("total_tasks") is not None and len(tasks_map) != int(info["total_tasks"]):
                findings.append(
                    Finding(
                        code="TOTAL_TASKS_MISMATCH",
                        severity=Severity.WARN,
                        category="meta",
                        message=f"tasks.jsonl 条数 ({len(tasks_map)}) != info.json total_tasks ({info['total_tasks']})",
                    )
                )

    # 2. Episodes
    episodes_path = root / V21_EPISODES_PATH
    episodes: list[dict[str, Any]] = []
    if not episodes_path.is_file():
        findings.append(
            Finding(
                code="EPISODES_FILE_MISSING",
                severity=Severity.FAIL,
                category="meta",
                message=f"缺失 episode 清单文件: {V21_EPISODES_PATH}",
            )
        )
        return 0, 0, len(tasks_map), 0, [], []

    try:
        with jsonlines.open(episodes_path, mode="r") as reader:
            episodes = list(reader)
        episodes.sort(key=lambda r: int(r["episode_index"]))
    except (OSError, jsonlines.InvalidLineError, KeyError, TypeError, ValueError) as exc:
        findings.append(
            Finding(
                code="EPISODES_FILE_INVALID",
                severity=Severity.FAIL,
                category="meta",
                message=f"解析 {V21_EPISODES_PATH} 失败: {exc}",
            )
        )
        return 0, 0, len(tasks_map), 0, [], []

    ep_indices = [int(r["episode_index"]) for r in episodes]
    if ep_indices != list(range(len(episodes))):
        findings.append(
            Finding(
                code="EPISODE_INDEX_DISCONTINUOUS",
                severity=Severity.FAIL,
                category="meta",
                message="meta/episodes.jsonl 中的 episode_index 不连续或存在重复",
            )
        )

    total_episodes = len(episodes)
    total_frames = sum(int(r.get("length", 0)) for r in episodes)

    if info.get("total_episodes") is not None and total_episodes != int(info["total_episodes"]):
        findings.append(
            Finding(
                code="TOTAL_EPISODES_MISMATCH",
                severity=Severity.FAIL,
                category="meta",
                message=f"episodes.jsonl 数量 ({total_episodes}) != info.json total_episodes ({info['total_episodes']})",
            )
        )
    if info.get("total_frames") is not None and total_frames != int(info["total_frames"]):
        findings.append(
            Finding(
                code="TOTAL_FRAMES_MISMATCH",
                severity=Severity.FAIL,
                category="meta",
                message=f"episodes.jsonl length 求和 ({total_frames}) != info.json total_frames ({info['total_frames']})",
            )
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
            findings.append(
                Finding(
                    code="EPISODE_UNKNOWN_TASK",
                    severity=Severity.WARN,
                    category="meta",
                    message=f"episodes.jsonl 引用了未在 tasks.jsonl 中出现的任务描述: {sorted(unknown_ep_tasks)[:3]}",
                )
            )

    # 3. Episodes Stats
    stats_path = root / V21_EPISODES_STATS_PATH
    stats_coverage = 0
    if not stats_path.is_file():
        findings.append(
            Finding(
                code="EPISODES_STATS_MISSING",
                severity=Severity.FAIL,
                category="stats",
                message=f"缺失统计量文件: {V21_EPISODES_STATS_PATH}",
            )
        )
    else:
        stats_by_ep: dict[int, dict[str, Any]] = {}
        try:
            with jsonlines.open(stats_path, mode="r") as reader:
                for row in reader:
                    stats_by_ep[int(row["episode_index"])] = row.get("stats") or {}
        except (OSError, jsonlines.InvalidLineError, KeyError, TypeError, ValueError) as exc:
            findings.append(
                Finding(
                    code="EPISODES_STATS_INVALID",
                    severity=Severity.FAIL,
                    category="stats",
                    message=f"解析 {V21_EPISODES_STATS_PATH} 失败: {exc}",
                )
            )
        else:
            stats_coverage = sum(1 for ep_i in ep_indices if bool(stats_by_ep.get(ep_i)))
            missing_rows = [ep_i for ep_i in ep_indices if ep_i not in stats_by_ep]
            empty_rows = [
                ep_i for ep_i in ep_indices if ep_i in stats_by_ep and not stats_by_ep[ep_i]
            ]
            if missing_rows:
                findings.append(
                    Finding(
                        code="EPISODES_STATS_INCOMPLETE",
                        severity=Severity.FAIL,
                        category="stats",
                        message=f"episodes_stats.jsonl 缺少 {len(missing_rows)} 条 episode 记录（如 {missing_rows[:5]}）",
                    )
                )
            if empty_rows:
                findings.append(
                    Finding(
                        code="EPISODES_STATS_EMPTY",
                        severity=Severity.WARN,
                        category="stats",
                        message=f"episodes_stats.jsonl 中有 {len(empty_rows)}/{total_episodes} 条 episode 的 stats 为空",
                    )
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
        findings.append(
            Finding(
                code="DATA_PARQUET_MISSING",
                severity=Severity.FAIL,
                category="data",
                message=f"缺失 {len(missing_data_files)} 个 episode parquet 文件（如 {missing_data_files[:3]}）",
            )
        )
    if missing_video_files:
        findings.append(
            Finding(
                code="VIDEO_FILE_MISSING",
                severity=Severity.FAIL,
                category="video",
                message=f"缺失 {len(missing_video_files)} 个 episode 视频文件（如 {missing_video_files[:3]}）",
            )
        )

    # 5. Deep content check on sampled episodes (default 3: first/middle/last; or all with --all)
    sample_positions = select_sample_indices(
        total_episodes, cfg.sample_episodes, cfg.check_all_episodes
    )
    sampled_ep_indices: list[int] = []
    details: list[EpisodeCheckDetail] = []
    valid_task_indices = set(tasks_map.keys())

    for pos in sample_positions:
        ep = episodes[pos]
        ep_idx = int(ep["episode_index"])
        expected_len = int(ep.get("length", 0))
        ep_chunk = ep_idx // chunks_size
        sampled_ep_indices.append(ep_idx)

        issues: list[str] = []
        rel_data = data_tpl.format(episode_chunk=ep_chunk, episode_index=ep_idx)
        data_path = validate_path_within_root(root / rel_data, root, "Data parquet")

        parquet_rows: int | None = None
        ts_monotonic: bool | None = None
        if data_path.is_file():
            try:
                table = pq.read_table(data_path)
                parquet_rows, ts_monotonic = _check_parquet_episode_table(
                    table,
                    ep_idx=ep_idx,
                    expected_length=expected_len,
                    valid_task_indices=valid_task_indices,
                    non_video_features=non_video_features,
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
            rel_vid = video_tpl.format(episode_chunk=ep_chunk, video_key=vk, episode_index=ep_idx)
            vid_path = validate_path_within_root(root / rel_vid, root, "Video file")
            if not vid_path.is_file():
                issues.append(f"[{vk}] 缺失视频: {rel_vid}")
                continue
            try:
                vp = probe_video(vid_path)
                video_frames[vk] = vp.frame_count
                video_codecs[vk] = vp.codec
                video_resolutions[vk] = f"{vp.width}x{vp.height}"

                if vp.frame_count != expected_len:
                    issues.append(
                        f"[{vk}] 视频帧数 ({vp.frame_count}) != episode length ({expected_len})"
                    )
                exp_hw = _expected_hw_from_feature(features.get(vk, {}))
                if exp_hw is not None and (vp.height, vp.width) != exp_hw:
                    issues.append(
                        f"[{vk}] 视频分辨率 ({vp.width}x{vp.height}) != info.json ({exp_hw[1]}x{exp_hw[0]})"
                    )
                ft_info = (features.get(vk, {}).get("info") or {})
                exp_codec = ft_info.get("video.codec")
                if exp_codec and canonical_codec_name(vp.codec) != canonical_codec_name(str(exp_codec)):
                    findings.append(
                        Finding(
                            code="VIDEO_CODEC_MISMATCH",
                            severity=Severity.WARN,
                            category="video",
                            message=(
                                f"Episode {ep_idx} [{vk}]: 实际编码 '{vp.codec}' 与 "
                                f"info.json 声明 '{exp_codec}' 不一致"
                            ),
                        )
                    )
            except (OSError, ValueError, av.AVError) as exc:
                issues.append(f"[{vk}] 视频探测失败: {exc}")

        if issues:
            findings.append(
                Finding(
                    code="EPISODE_CHECK_FAILED",
                    severity=Severity.FAIL,
                    category="episode",
                    message=f"Episode {ep_idx} 校验失败: {'; '.join(issues)}",
                    detail={"episode_index": ep_idx, "issues": issues},
                )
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

    return total_episodes, total_frames, len(tasks_map), stats_coverage, sampled_ep_indices, details


def _inspect_v30(
    root: Path,
    info: dict[str, Any],
    cfg: InspectConfig,
    findings: list[Finding],
) -> tuple[int, int, int, int, list[int], list[EpisodeCheckDetail]]:
    features = info.get("features", {}) or {}
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    non_video_features = [
        k for k, ft in features.items() if ft.get("dtype") not in {"video", "image"}
    ]
    data_tpl = info.get("data_path") or V30_DATA_PATH_TEMPLATE
    video_tpl = info.get("video_path") or V30_VIDEO_PATH_TEMPLATE
    global_fps = float(info["fps"]) if info.get("fps") else 30.0

    # 1. Tasks
    tasks_map: dict[int, str] = {}
    try:
        tasks = load_v30_tasks(root)
        for t_idx, t_str in tasks:
            if t_idx in tasks_map:
                findings.append(
                    Finding(
                        code="DUPLICATE_TASK_INDEX",
                        severity=Severity.FAIL,
                        category="meta",
                        message=f"meta/tasks.parquet 中存在重复的 task_index={t_idx}",
                    )
                )
            tasks_map[t_idx] = t_str
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        findings.append(
            Finding(
                code="TASKS_PARQUET_ERROR",
                severity=Severity.FAIL,
                category="meta",
                message=f"读取 meta/tasks.parquet 失败: {exc}",
            )
        )

    # 2. Episodes
    try:
        episodes = load_v30_episode_records(root)
    except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
        findings.append(
            Finding(
                code="EPISODES_PARQUET_ERROR",
                severity=Severity.FAIL,
                category="meta",
                message=f"读取 meta/episodes/*.parquet 失败: {exc}",
            )
        )
        return 0, 0, len(tasks_map), 0, [], []

    ep_indices = [int(r["episode_index"]) for r in episodes]
    if ep_indices != list(range(len(episodes))):
        findings.append(
            Finding(
                code="EPISODE_INDEX_DISCONTINUOUS",
                severity=Severity.FAIL,
                category="meta",
                message="meta/episodes/*.parquet 中的 episode_index 不连续或存在重复",
            )
        )

    total_episodes = len(episodes)
    lengths = [
        int(r["length"])
        if r.get("length") is not None
        else (int(r["dataset_to_index"]) - int(r["dataset_from_index"]))
        for r in episodes
    ]
    total_frames = sum(lengths)

    if info.get("total_episodes") is not None and total_episodes != int(info["total_episodes"]):
        findings.append(
            Finding(
                code="TOTAL_EPISODES_MISMATCH",
                severity=Severity.FAIL,
                category="meta",
                message=f"episodes 数量 ({total_episodes}) != info.json total_episodes ({info['total_episodes']})",
            )
        )
    if info.get("total_frames") is not None and total_frames != int(info["total_frames"]):
        findings.append(
            Finding(
                code="TOTAL_FRAMES_MISMATCH",
                severity=Severity.FAIL,
                category="meta",
                message=f"episodes length 求和 ({total_frames}) != info.json total_frames ({info['total_frames']})",
            )
        )

    # 3. Stats coverage in episodes parquet
    stats_coverage = sum(
        1
        for r in episodes
        if any(k.startswith("stats/") and r[k] is not None for k in r)
    )
    if total_episodes > 0 and stats_coverage < total_episodes:
        findings.append(
            Finding(
                code="EPISODES_STATS_MISSING",
                severity=Severity.WARN,
                category="stats",
                message=f"v3.0 meta/episodes 中有 {total_episodes - stats_coverage}/{total_episodes} 条 episode 缺失 stats/* 字段",
            )
        )

    # 4. Fast existence check across referenced data/video chunk files
    for vk in video_keys:
        validate_video_key(vk)

    referenced_data: set[tuple[int, int]] = set()
    referenced_videos: set[tuple[str, int, int]] = set()
    for r in episodes:
        referenced_data.add((int(r["data/chunk_index"]), int(r["data/file_index"])))
        for vk in video_keys:
            c_col = f"videos/{vk}/chunk_index"
            f_col = f"videos/{vk}/file_index"
            if r.get(c_col) is not None and r.get(f_col) is not None:
                referenced_videos.add((vk, int(r[c_col]), int(r[f_col])))

    missing_data = [
        data_tpl.format(chunk_index=c, file_index=f)
        for c, f in sorted(referenced_data)
        if not (root / data_tpl.format(chunk_index=c, file_index=f)).is_file()
    ]
    missing_videos = [
        video_tpl.format(video_key=vk, chunk_index=c, file_index=f)
        for vk, c, f in sorted(referenced_videos)
        if not (root / video_tpl.format(video_key=vk, chunk_index=c, file_index=f)).is_file()
    ]
    if missing_data:
        findings.append(
            Finding(
                code="DATA_PARQUET_MISSING",
                severity=Severity.FAIL,
                category="data",
                message=f"缺失 {len(missing_data)} 个 v3.0 数据 parquet 文件（如 {missing_data[:3]}）",
            )
        )
    if missing_videos:
        findings.append(
            Finding(
                code="VIDEO_FILE_MISSING",
                severity=Severity.FAIL,
                category="video",
                message=f"缺失 {len(missing_videos)} 个 v3.0 视频文件（如 {missing_videos[:3]}）",
            )
        )

    # Precompute file_offset for each data file
    file_min_offset: dict[tuple[int, int], int] = {}
    for r in episodes:
        key = (int(r["data/chunk_index"]), int(r["data/file_index"]))
        from_idx = int(r["dataset_from_index"])
        if key not in file_min_offset or from_idx < file_min_offset[key]:
            file_min_offset[key] = from_idx

    # 5. Deep check on sampled episodes (default 3)
    sample_positions = select_sample_indices(
        total_episodes, cfg.sample_episodes, cfg.check_all_episodes
    )
    sampled_ep_indices: list[int] = []
    details: list[EpisodeCheckDetail] = []
    valid_task_indices = set(tasks_map.keys())
    parquet_cache: dict[Path, Any] = {}
    video_cache: dict[Path, VideoProbeInfo] = {}

    for pos in sample_positions:
        rec = episodes[pos]
        ep_idx = int(rec["episode_index"])
        expected_len = lengths[pos]
        sampled_ep_indices.append(ep_idx)
        issues: list[str] = []

        c_idx = int(rec["data/chunk_index"])
        f_idx = int(rec["data/file_index"])
        rel_data = data_tpl.format(chunk_index=c_idx, file_index=f_idx)
        data_path = validate_path_within_root(root / rel_data, root, "Data parquet")

        parquet_rows: int | None = None
        ts_monotonic: bool | None = None
        if data_path.is_file():
            try:
                if data_path not in parquet_cache:
                    parquet_cache[data_path] = pq.read_table(data_path)
                table = parquet_cache[data_path]
                file_offset = file_min_offset[(c_idx, f_idx)]
                start = int(rec["dataset_from_index"]) - file_offset
                stop = int(rec["dataset_to_index"]) - file_offset
                ep_table = table.slice(start, max(0, stop - start))
                parquet_rows, ts_monotonic = _check_parquet_episode_table(
                    ep_table,
                    ep_idx=ep_idx,
                    expected_length=expected_len,
                    valid_task_indices=valid_task_indices,
                    non_video_features=non_video_features,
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
                if vid_path not in video_cache:
                    video_cache[vid_path] = probe_video(vid_path)
                vp = video_cache[vid_path]
                start_s = float(rec[f"videos/{vk}/from_timestamp"])
                end_s = float(rec[f"videos/{vk}/to_timestamp"])
                fps_use = vp.avg_fps or global_fps
                est_frames = round((end_s - start_s) * fps_use)
                video_frames[vk] = est_frames
                video_codecs[vk] = vp.codec
                video_resolutions[vk] = f"{vp.width}x{vp.height}"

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
            except (OSError, ValueError, av.AVError) as exc:
                issues.append(f"[{vk}] 视频探测失败: {exc}")

        if issues:
            findings.append(
                Finding(
                    code="EPISODE_CHECK_FAILED",
                    severity=Severity.FAIL,
                    category="episode",
                    message=f"Episode {ep_idx} 校验失败: {'; '.join(issues)}",
                    detail={"episode_index": ep_idx, "issues": issues},
                )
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

    return total_episodes, total_frames, len(tasks_map), stats_coverage, sampled_ep_indices, details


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

    findings: list[Finding] = []
    info_path = root / V21_INFO_PATH
    if not info_path.is_file():
        findings.append(
            Finding(
                code="INFO_JSON_MISSING",
                severity=Severity.FAIL,
                category="meta",
                message=f"未找到 LeRobot 元数据文件: {V21_INFO_PATH}",
            )
        )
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

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        findings.append(
            Finding(
                code="INFO_JSON_INVALID",
                severity=Severity.FAIL,
                category="meta",
                message=f"解析 meta/info.json 失败: {exc}",
            )
        )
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
    fps = float(info["fps"]) if info.get("fps") is not None else None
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
        findings.append(
            Finding(
                code="UNSUPPORTED_CODEBASE_VERSION",
                severity=Severity.FAIL,
                category="meta",
                message=f"不支持的 LeRobot codebase_version: '{version}'（当前支持 v2.1 / v3.0）",
            )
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
