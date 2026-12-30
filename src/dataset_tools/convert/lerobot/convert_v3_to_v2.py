"""Pure-native LeRobot v3.0 -> v2.1 dataset converter (based on NVIDIA Isaac-GR00T logic)."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_tools.common.findings import Finding, Findings
from dataset_tools.convert.lerobot.convert_io import (
    build_convert_report,
    copy_dataset_ancillary,
    prepare_conversion_paths,
    resolve_workers,
    run_parallel,
    staging_workspace,
    strip_v3_episode_fields,
    update_video_feature_meta,
    verify_and_publish,
    write_info,
    write_jsonl,
)
from dataset_tools.convert.lerobot.schema import (
    DEFAULT_CHUNK_SIZE,
    LEROBOT_V21,
    LEROBOT_V30,
    STAT_KEYS,
    V21_DATA_PATH_TEMPLATE,
    V21_EPISODES_PATH,
    V21_EPISODES_STATS_PATH,
    V21_TASKS_PATH,
    V21_VIDEO_PATH_TEMPLATE,
    V30_DATA_PATH_TEMPLATE,
    V30_EPISODES_DIR,
    V30_STATS_PATH,
    V30_TASKS_PATH,
    V30_VIDEO_PATH_TEMPLATE,
    VALID_VIDEO_EXTENSIONS,
    ConvertConfig,
    ConvertReport,
    VideoConversionStats,
    check_convert_episode_tasks,
    episode_count_problems,
    global_count_problem,
    index_column_problems,
    missing_required_fields,
    parse_stats_count,
    read_stats_json,
    report_count_problems,
    require_fields,
    require_task_text,
    require_valid_indices,
    stats_array,
    to_serializable,
    undeclared_required_fields,
    unflatten_dict,
    validate_path_within_root,
    validate_video_key,
    video_feature_meta,
)
from dataset_tools.convert.lerobot.video import (
    EpisodeVideoSpec,
    SegmentSplitResult,
    split_video_file,
)


def load_v30_episode_records(root: Path) -> list[dict[str, Any]]:
    """Load consolidated episode metadata rows from `meta/episodes/chunk-*/file-*.parquet`."""
    episodes_dir = root / V30_EPISODES_DIR
    pq_paths = sorted(episodes_dir.glob("chunk-*/file-*.parquet"))
    if not pq_paths:
        raise FileNotFoundError(f"No v3.0 episode parquet files found in {episodes_dir}")

    records: list[dict[str, Any]] = []
    for pq_path in pq_paths:
        records.extend(pq.read_table(pq_path).to_pylist())

    records.sort(key=lambda rec: int(rec["episode_index"]))
    return records


def load_v30_tasks(root: Path) -> list[tuple[int, str]]:
    """Load `meta/tasks.parquet` supporting both pandas-index and explicit `task` column schemas."""
    return [(idx, str(to_serializable(text))) for idx, text in load_v30_raw_tasks(root)]


def load_v30_raw_tasks(root: Path) -> list[tuple[int, Any]]:
    """Load `meta/tasks.parquet` rows without coercing task values to strings."""
    tasks_path = root / V30_TASKS_PATH
    if not tasks_path.is_file():
        raise FileNotFoundError(f"v3.0 tasks parquet not found: {tasks_path}")

    table = pq.read_table(tasks_path)
    cols = list(table.column_names)
    if "task_index" not in cols:
        raise ValueError(f"Column 'task_index' not found in {tasks_path} (columns: {cols})")

    # Identify task string column: explicit 'task', pandas index '__index_level_0__', single extra col,
    # or the column referenced in Arrow's embedded pandas index metadata (no pandas import needed).
    task_col = next((c for c in ("task", "__index_level_0__", "index") if c in cols), None)
    if task_col is None:
        other_cols = [c for c in cols if c != "task_index"]
        if len(other_cols) == 1:
            task_col = other_cols[0]
        elif table.schema.metadata and b"pandas" in table.schema.metadata:
            pmeta = json.loads(table.schema.metadata[b"pandas"].decode("utf-8"))
            idx_cols = pmeta.get("index_columns") or []
            task_col = next((c for c in idx_cols if isinstance(c, str) and c in cols), None)
    if task_col is None:
        raise ValueError(f"Cannot identify task column in {tasks_path} (columns: {cols})")

    rows = [
        (int(idx), None if isinstance(text, float) and math.isnan(text) else text)
        for idx, text in zip(
            table.column("task_index").to_pylist(), table.column(task_col).to_pylist(), strict=True
        )
    ]
    rows.sort(key=lambda pair: pair[0])
    return rows


def _convert_tasks(root: Path, new_root: Path) -> list[int]:
    tasks = [(idx, require_task_text(text, idx)) for idx, text in load_v30_raw_tasks(root)]
    if not tasks:
        raise ValueError(f"v3.0 tasks parquet is empty: {root / V30_TASKS_PATH}")
    write_jsonl(
        new_root / V21_TASKS_PATH,
        ({"task_index": task_index, "task": task_text} for task_index, task_text in tasks),
    )
    return [task_index for task_index, _ in tasks]


def _group_episodes_by_data_file(
    episode_records: Iterable[dict[str, Any]],
) -> dict[tuple[int, int], list[dict[str, Any]]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in episode_records:
        key = (int(rec["data/chunk_index"]), int(rec["data/file_index"]))
        grouped[key].append(rec)
    return grouped


def _convert_data(
    root: Path,
    new_root: Path,
    episode_records: list[dict[str, Any]],
    chunks_size: int,
    data_path_template: str,
    valid_tasks: set[int] | None = None,
    *,
    enforce_required: bool = False,
) -> tuple[int, list[Finding]]:
    findings = Findings()
    grouped = _group_episodes_by_data_file(episode_records)
    total_frames = 0
    valid_tasks = valid_tasks or set()
    index_starts: dict[int, int] = {}
    running = 0
    for rec in sorted(episode_records, key=lambda r: int(r["episode_index"])):
        index_starts[int(rec["episode_index"])] = running
        running += _episode_length_from_record(rec) or 0

    def check_indices(rows: pa.Table | pa.RecordBatch, episode_index: int, offset: int = 0) -> None:
        require_valid_indices(
            rows, episode_index, index_start=index_starts[episode_index],
            valid_tasks=valid_tasks, offset=offset,
        )

    for (chunk_idx, file_idx), records in sorted(grouped.items()):
        rel_src = data_path_template.format(chunk_index=chunk_idx, file_index=file_idx)
        source_path = validate_path_within_root(root / rel_src, root, "Source parquet")
        if not source_path.is_file():
            raise FileNotFoundError(f"Expected source parquet file not found: {source_path}")

        parquet_file = pq.ParquetFile(source_path)
        try:
            records_sorted = sorted(records, key=lambda rec: int(rec["dataset_from_index"]))
            file_offset = int(records_sorted[0]["dataset_from_index"])
            num_rows = parquet_file.metadata.num_rows if parquet_file.metadata is not None else 0
            if enforce_required:
                require_fields(missing_required_fields(parquet_file.schema_arrow.names), rel_src)
            has_ep_col = "episode_index" in parquet_file.schema_arrow.names
            slices: list[tuple[int, int, int, Path]] = []
            aligned = True
            episode_index_col = (
                pq.read_table(source_path, columns=["episode_index"]).column("episode_index")
                if has_ep_col
                else None
            )
            if episode_index_col is not None and (
                episode_index_col.null_count or not pa.types.is_integer(episode_index_col.type)
            ):
                # Null or non-integer ids cannot be sliced or grouped reliably.
                problems = index_column_problems(
                    pa.table({"episode_index": episode_index_col}), 0,
                    index_start=0, valid_tasks=valid_tasks,
                )
                if problems:
                    raise ValueError(f"{rel_src}: {problems[0][0]}")

            prev_stop = 0
            for rec in records_sorted:
                episode_index = int(rec["episode_index"])
                start = int(rec["dataset_from_index"]) - file_offset
                stop = int(rec["dataset_to_index"]) - file_offset
                length = stop - start
                if length <= 0:
                    raise ValueError(
                        f"Invalid episode length computed during data conversion: "
                        f"episode_index={episode_index}, length={length}"
                    )
                dest_chunk = episode_index // chunks_size
                dest_path = new_root / V21_DATA_PATH_TEMPLATE.format(
                    episode_chunk=dest_chunk,
                    episode_index=episode_index,
                )
                use_slice = 0 <= start and start >= prev_stop and stop <= num_rows
                if use_slice and episode_index_col is not None:
                    mismatch = pc.any(
                        pc.not_equal(episode_index_col.slice(start, length), episode_index)
                    ).as_py()
                    if mismatch:
                        use_slice = False
                if not use_slice:
                    aligned = False
                    break
                slices.append((episode_index, start, stop, dest_path))
                prev_stop = stop

            if aligned:
                cursor = 0
                writer: pq.ParquetWriter | None = None
                try:
                    row = 0
                    schema = parquet_file.schema_arrow
                    for batch in parquet_file.iter_batches():
                        batch_stop = row + batch.num_rows
                        while cursor < len(slices):
                            episode_index, start, stop, dest_path = slices[cursor]
                            if stop <= row:
                                if writer is not None:
                                    writer.close()
                                    writer = None
                                cursor += 1
                                continue
                            if start >= batch_stop:
                                break
                            overlap_start = max(start, row)
                            overlap_stop = min(stop, batch_stop)
                            if overlap_start < overlap_stop:
                                if writer is None:
                                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                                    writer = pq.ParquetWriter(dest_path, schema)
                                part = batch.slice(
                                    overlap_start - row, overlap_stop - overlap_start
                                )
                                check_indices(part, episode_index, overlap_start - start)
                                writer.write_batch(part)
                            if stop <= batch_stop:
                                if writer is not None:
                                    writer.close()
                                    writer = None
                                cursor += 1
                                continue
                            break
                        row = batch_stop
                finally:
                    if writer is not None:
                        writer.close()
                total_frames += sum(stop - start for _, start, stop, _ in slices)
                continue

            table = pq.read_table(source_path)
            rows_by_episode = None
            for rec in records_sorted:
                episode_index = int(rec["episode_index"])
                start = int(rec["dataset_from_index"]) - file_offset
                stop = int(rec["dataset_to_index"]) - file_offset
                length = stop - start

                use_slice = 0 <= start and stop <= table.num_rows
                episode_table = table.slice(start, length) if use_slice else None

                if episode_table is not None and has_ep_col:
                    ep_vals = episode_table.column("episode_index")
                    mismatch = pc.any(pc.not_equal(ep_vals, episode_index)).as_py()
                    if mismatch:
                        episode_table = None

                if episode_table is None:
                    if not has_ep_col:
                        raise ValueError(
                            f"Data slice out of bounds for episode {episode_index} "
                            f"([{start}, {stop}) vs {table.num_rows} rows) and no episode_index column"
                        )
                    if rows_by_episode is None:
                        index = pa.table(
                            {"id": table["episode_index"], "row": np.arange(table.num_rows)}
                        )
                        groups = index.group_by("id", use_threads=False).aggregate([("row", "list")])
                        rows_by_episode = {
                            key.as_py(): rows.values
                            for key, rows in zip(groups["id"], groups["row_list"], strict=True)
                        }
                    rows = rows_by_episode.get(episode_index)
                    episode_table = table.take(rows) if rows is not None else table.slice(0, 0)
                    if episode_table.num_rows != length:
                        if enforce_required:
                            raise ValueError(
                                f"Episode {episode_index}: episode_index 匹配 "
                                f"{episode_table.num_rows} 行，与 length={length} 不一致"
                            )
                        findings.warn(
                            "data", "DATA_SLICE_FALLBACK_LENGTH_MISMATCH",
                            f"Episode {episode_index}: 按 episode_index 过滤得到 "
                            f"{episode_table.num_rows} 行，与元信息 length={length} 不一致",
                        )
                    else:
                        findings.warn(
                            "data", "DATA_SLICE_FALLBACK_FILTER",
                            f"Episode {episode_index}: dataset_from/to_index 在源 parquet "
                            "中存在偏移，已自动回退为按 episode_index 精确过滤",
                        )

                dest_chunk = episode_index // chunks_size
                dest_path = new_root / V21_DATA_PATH_TEMPLATE.format(
                    episode_chunk=dest_chunk,
                    episode_index=episode_index,
                )
                check_indices(episode_table, episode_index)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(episode_table, dest_path)
                total_frames += episode_table.num_rows
        finally:
            parquet_file.close()

    return total_frames, findings


def _group_episodes_by_video_file(
    episode_records: Iterable[dict[str, Any]],
    video_key: str,
) -> dict[tuple[int, int], list[dict[str, Any]]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    chunk_col = f"videos/{video_key}/chunk_index"
    file_col = f"videos/{video_key}/file_index"
    for rec in episode_records:
        if chunk_col not in rec or file_col not in rec:
            continue
        c_idx = rec.get(chunk_col)
        f_idx = rec.get(file_col)
        if c_idx is None or f_idx is None:
            continue
        grouped[(int(c_idx), int(f_idx))].append(rec)
    return grouped


def _episode_length_from_record(rec: dict[str, Any]) -> int | None:
    if rec.get("length") is not None:
        return int(rec["length"])
    if rec.get("dataset_from_index") is not None and rec.get("dataset_to_index") is not None:
        return int(rec["dataset_to_index"]) - int(rec["dataset_from_index"])
    return None


def _convert_videos(
    root: Path,
    new_root: Path,
    episode_records: list[dict[str, Any]],
    video_keys: list[str],
    chunks_size: int,
    video_path_template: str,
    info: dict[str, Any],
    cfg: ConvertConfig,
) -> tuple[list[VideoConversionStats], dict[str, tuple[str, str]], list[Finding]]:
    """Split concatenated v3.0 MP4s into per-episode v2.1 MP4s with optional parallelism."""
    if not video_keys:
        return [], {}, []

    for vk in video_keys:
        validate_video_key(vk)

    findings = Findings()
    # Build per-file jobs across all video_keys
    jobs: list[tuple[str, Path, list[EpisodeVideoSpec], float | None]] = []
    global_fps = float(info["fps"]) if info.get("fps") else None

    for vk in video_keys:
        grouped = _group_episodes_by_video_file(episode_records, vk)
        if not grouped:
            findings.warn(
                "video", "VIDEO_METADATA_MISSING",
                f"视频特征 '{vk}' 在 meta/episodes 中无分片元数据，已跳过视频切分",
            )
            continue

        ft_info = video_feature_meta(info.get("features", {}).get(vk, {}) or {})
        key_fps = float(ft_info["video.fps"]) if ft_info.get("video.fps") else global_fps

        for (chunk_idx, file_idx), records in sorted(grouped.items()):
            rel_src = video_path_template.format(
                video_key=vk,
                chunk_index=chunk_idx,
                file_index=file_idx,
            )
            src_path = validate_path_within_root(root / rel_src, root, "Source video")
            if not src_path.is_file():
                raise FileNotFoundError(f"Expected source MP4 file not found: {src_path}")
            if src_path.suffix.lower() not in VALID_VIDEO_EXTENSIONS:
                raise ValueError(f"Invalid source video extension: {src_path}")

            records_sorted = sorted(
                records, key=lambda rec: float(rec[f"videos/{vk}/from_timestamp"])
            )
            specs: list[EpisodeVideoSpec] = []
            for rec in records_sorted:
                ep_idx = int(rec["episode_index"])
                start = float(rec[f"videos/{vk}/from_timestamp"])
                end = float(rec[f"videos/{vk}/to_timestamp"])
                if not (0 <= start <= 86400) or not (0 <= end <= 86400) or start >= end:
                    raise ValueError(
                        f"Invalid video timestamp range for {vk} episode {ep_idx}: "
                        f"[{start}, {end}]"
                    )
                dest_chunk = ep_idx // chunks_size
                dest_rel = V21_VIDEO_PATH_TEMPLATE.format(
                    episode_chunk=dest_chunk,
                    video_key=vk,
                    episode_index=ep_idx,
                )
                dest_path = validate_path_within_root(new_root / dest_rel, new_root, "Dest video")
                specs.append(
                    EpisodeVideoSpec(
                        episode_index=ep_idx,
                        dest_path=dest_path,
                        from_timestamp=start,
                        to_timestamp=end,
                        expected_length=_episode_length_from_record(rec),
                    )
                )
            jobs.append((vk, src_path, specs, key_fps))

    def _run_job(
        job: tuple[str, Path, list[EpisodeVideoSpec], float | None],
    ) -> tuple[str, list[SegmentSplitResult]]:
        vk, src_path, specs, key_fps = job
        return vk, split_video_file(
            src_path,
            specs,
            mode=cfg.video_mode,
            vcodec=cfg.vcodec,
            pix_fmt=cfg.pix_fmt,
            crf=cfg.crf,
            preset=cfg.preset,
            fps_override=key_fps,
        )

    results_by_key: dict[str, list[SegmentSplitResult]] = defaultdict(list)
    for vk, res in run_parallel(_run_job, jobs, resolve_workers(cfg.workers)):
        results_by_key[vk].extend(res)

    stats_list: list[VideoConversionStats] = []
    codec_updates: dict[str, tuple[str, str]] = {}

    for vk in video_keys:
        res_list = sorted(results_by_key.get(vk, []), key=lambda r: r.episode_index)
        copied = sum(1 for r in res_list if r.method == "copy")
        reencoded = sum(1 for r in res_list if r.method == "reencode")
        codecs = sorted({r.output_codec for r in res_list})
        pix_fmts = sorted({r.output_pix_fmt for r in res_list})

        for r in res_list:
            if r.warning:
                findings.warn("video", "VIDEO_SPLIT_WARNING", f"[{vk}] {r.warning}")

        if len(codecs) > 1:
            findings.warn(
                "video", "VIDEO_MIXED_CODECS",
                f"视频特征 '{vk}' 存在混合输出编码 ({', '.join(codecs)})，"
                "建议使用 --video-mode reencode 保持所有 episode 编码一致",
            )
        elif reencoded > 0 and len(codecs) == 1:
            codec_updates[vk] = (codecs[0], pix_fmts[0] if pix_fmts else cfg.pix_fmt)

        stats_list.append(
            VideoConversionStats(
                video_key=vk,
                episodes_total=len(res_list),
                episodes_copied=copied,
                episodes_reencoded=reencoded,
                output_codecs=codecs,
            )
        )

    return stats_list, codec_updates, findings


def _convert_episodes_metadata(
    root: Path,
    new_root: Path,
    episode_records: list[dict[str, Any]],
    features: dict[str, Any],
    *,
    strict: bool,
) -> list[Finding]:
    """Reconstruct `meta/episodes.jsonl` and `meta/episodes_stats.jsonl` (NVIDIA logic)."""
    findings = Findings()
    episodes_path = new_root / V21_EPISODES_PATH
    stats_path = new_root / V21_EPISODES_STATS_PATH
    episodes_path.parent.mkdir(parents=True, exist_ok=True)

    missing_stats_episodes: list[int] = []
    stats_by_ep: dict[int, dict[str, Any]] = {}
    lengths: dict[int, int] = {}
    episode_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []

    for rec in sorted(episode_records, key=lambda r: int(r["episode_index"])):
        ep_idx = int(rec["episode_index"])
        legacy_episode = strip_v3_episode_fields(rec)
        if legacy_episode.get("length") is None:
            computed_len = _episode_length_from_record(rec)
            if computed_len is not None:
                legacy_episode["length"] = computed_len
        episode_rows.append({key: to_serializable(val) for key, val in legacy_episode.items()})

        stats_flat = {k: v for k, v in rec.items() if k.startswith("stats/") and v is not None}
        stats_nested = unflatten_dict(stats_flat).get("stats", {}) if stats_flat else {}
        if not stats_nested:
            missing_stats_episodes.append(ep_idx)
        stats_by_ep[ep_idx] = stats_nested
        lengths[ep_idx] = int(legacy_episode.get("length") or 0)
        stats_rows.append({"episode_index": ep_idx, "stats": to_serializable(stats_nested)})

    write_jsonl(episodes_path, episode_rows)
    write_jsonl(stats_path, stats_rows)

    if missing_stats_episodes:
        msg = (
            f"源 v3.0 数据集有 {len(missing_stats_episodes)}/{len(episode_records)} 条 episode "
            f"缺失 stats/* 字段（如 episode {missing_stats_episodes[:5]}）"
        )
        if strict:
            raise ValueError(f"{msg}（已启用 --strict，中止转换）")
        findings.warn(
            "stats", "EPISODE_STATS_MISSING",
            f"{msg}，已按空 stats 写入 meta/episodes_stats.jsonl", detail={"missing_episodes": missing_stats_episodes[:20]},
        )

    problems = episode_count_problems(stats_by_ep, lengths, features)
    stats_json = root / V30_STATS_PATH
    if stats_json.is_file():
        try:
            global_stats = read_stats_json(stats_json)
        except ValueError as exc:
            if strict:
                raise ValueError(f"{exc}（已启用 --strict，中止转换）") from exc
            findings.warn("stats", "STATS_JSON_INVALID", f"{exc}，已原样保留")
            global_stats = {}
        for feat, feat_stats in global_stats.items():
            raw = feat_stats.get("count") if isinstance(feat_stats, dict) else None
            try:
                count = parse_stats_count(raw, f"meta/stats.json {feat}.count")
            except ValueError as exc:
                problems.append((
                    "STATS_COUNT_INVALID",
                    f"meta/stats.json 中 {feat} 的 count 非法 ({exc})",
                    {"feature": feat, "count": repr(raw)},
                ))
                continue
            problem = global_count_problem(feat, count, stats_by_ep, lengths, features)
            if problem is not None:
                problems.append(problem)
    report_count_problems(findings, problems, strict=strict)
    if strict:
        for ep_idx, stats in stats_by_ep.items():
            for feat, feat_stats in stats.items():
                for key in STAT_KEYS[:-1]:
                    try:
                        stats_array(feat_stats.get(key) if isinstance(feat_stats, dict) else None)
                    except ValueError as exc:
                        raise ValueError(
                            f"Episode {ep_idx}: {feat}.{key} {exc}（已启用 --strict，中止转换）"
                        ) from exc
    return findings


def _build_v21_info(
    info: dict[str, Any],
    episode_records: list[dict[str, Any]],
    video_keys: list[str],
    codec_updates: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    out = json.loads(json.dumps(info))  # deep copy
    total_episodes = out.get("total_episodes") or len(episode_records)
    chunks_size = int(out.get("chunks_size") or DEFAULT_CHUNK_SIZE)

    out["codebase_version"] = LEROBOT_V21
    out["data_path"] = V21_DATA_PATH_TEMPLATE
    if len(video_keys) > 0:
        out["video_path"] = V21_VIDEO_PATH_TEMPLATE
    else:
        out["video_path"] = None

    # Remove v3.0-specific sizing hints not present in v2.1
    out.pop("data_files_size_in_mb", None)
    out.pop("video_files_size_in_mb", None)

    for key, ft in out.get("features", {}).items():
        if ft.get("dtype") != "video":
            ft.pop("fps", None)
        elif key in codec_updates:
            new_codec, new_pix_fmt = codec_updates[key]
            update_video_feature_meta(ft, codec=new_codec, pix_fmt=new_pix_fmt)

    out["total_chunks"] = math.ceil(total_episodes / chunks_size) if total_episodes > 0 else 0
    out["total_videos"] = total_episodes * len(video_keys)
    return out


def convert_v30_to_v21(
    source_dir: str | Path,
    output_dir: str | Path | None = None,
    config: ConvertConfig | None = None,
) -> ConvertReport:
    """Convert a local LeRobot v3.0 dataset directory into a standard v2.1 dataset directory."""
    t0 = time.monotonic()
    cfg = config or ConvertConfig()
    src, dst, info, src_version = prepare_conversion_paths(
        source_dir,
        output_dir,
        expected_source_version=LEROBOT_V30,
        target_version=LEROBOT_V21,
        overwrite=cfg.overwrite,
    )

    episode_records = load_v30_episode_records(src)
    if not episode_records:
        raise ValueError(f"v3.0 episode metadata is empty: {src / V30_EPISODES_DIR}")
    video_keys = [
        key for key, ft in info.get("features", {}).items() if ft.get("dtype") == "video"
    ]
    for vk in video_keys:
        validate_video_key(vk)
    require_fields(undeclared_required_fields(info.get("features")), "meta/info.json")

    chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    data_template = info.get("data_path") or V30_DATA_PATH_TEMPLATE
    video_template = info.get("video_path") or V30_VIDEO_PATH_TEMPLATE

    findings = Findings()
    with staging_workspace(dst) as tmp_dir:
        check_convert_episode_tasks(findings, episode_records, strict=cfg.strict)
        task_indices = _convert_tasks(src, tmp_dir)
        total_tasks = len(task_indices)
        total_frames, f_data = _convert_data(
            src, tmp_dir, episode_records, chunks_size, data_template, set(task_indices),
            enforce_required=True,
        )
        findings.extend(f_data)

        video_stats, codec_updates, f_video = _convert_videos(
            src, tmp_dir, episode_records, video_keys, chunks_size, video_template, info, cfg
        )
        findings.extend(f_video)

        f_meta = _convert_episodes_metadata(
            src, tmp_dir, episode_records, info.get("features") or {}, strict=cfg.strict
        )
        findings.extend(f_meta)

        write_info(_build_v21_info(info, episode_records, video_keys, codec_updates), tmp_dir)
        copy_dataset_ancillary(src, tmp_dir, copy_stats=True)
        verification, published = verify_and_publish(tmp_dir, dst, cfg, findings)

    return build_convert_report(
        src=src,
        dst=dst,
        source_version=src_version,
        target_version=LEROBOT_V21,
        elapsed_s=round(time.monotonic() - t0, 3),
        findings=findings,
        total_episodes=len(episode_records),
        total_frames=total_frames,
        total_tasks=total_tasks,
        cfg=cfg,
        video_stats=video_stats,
        verification=verification,
        published=published,
    )
