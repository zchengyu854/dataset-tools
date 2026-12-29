"""Pure-native LeRobot v2.1 -> v3.0 dataset converter."""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonlines
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_tools.common.findings import Findings
from dataset_tools.convert.lerobot.convert_io import (
    assert_non_destructive_paths,
    build_convert_report,
    cleanup_dir,
    copy_dataset_ancillary,
    default_output_dir,
    make_staging_dir,
    resolve_path,
    verify_and_publish,
)
from dataset_tools.convert.lerobot.convert_v3_to_v2 import load_info, write_info
from dataset_tools.convert.lerobot.schema import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILES_SIZE_IN_MB,
    DEFAULT_VIDEO_FILES_SIZE_IN_MB,
    LEROBOT_V21,
    LEROBOT_V30,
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
    ConvertConfig,
    ConvertReport,
    VideoConversionStats,
    flatten_dict,
    to_serializable,
    validate_path_within_root,
    validate_video_key,
)
from dataset_tools.convert.lerobot.video import (
    ConcatVideoResult,
    canonical_codec_name,
    concat_video_files,
    probe_video,
)

_STAT_KEYS = ("min", "max", "mean", "std", "count")
_ROW_GROUP_ROWS = 65536


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _parquet_uncompressed_size_mb(path: Path) -> float:
    metadata = pq.read_metadata(path)
    total = 0
    for row_group in range(metadata.num_row_groups):
        group = metadata.row_group(row_group)
        for column in range(group.num_columns):
            total += group.column(column).total_uncompressed_size
    return total / (1024 * 1024)


def _advance_shard(chunk_index: int, file_index: int, chunks_size: int) -> tuple[int, int]:
    file_index += 1
    if file_index >= chunks_size:
        return chunk_index + 1, 0
    return chunk_index, file_index


def _video_feature_meta(feature: dict[str, Any]) -> dict[str, Any]:
    info = feature.get("info")
    if isinstance(info, dict) and info:
        return info
    video_info = feature.get("video_info")
    return video_info if isinstance(video_info, dict) else {}


def load_v21_tasks(root: Path) -> list[tuple[int, str]]:
    tasks_path = root / V21_TASKS_PATH
    if not tasks_path.is_file():
        raise FileNotFoundError(f"v2.1 tasks jsonl not found: {tasks_path}")
    rows: list[tuple[int, str]] = []
    seen: set[int] = set()
    seen_text: set[str] = set()
    with jsonlines.open(tasks_path, mode="r") as reader:
        for row in reader:
            task_index = int(row["task_index"])
            if task_index in seen:
                raise ValueError(f"Duplicate task_index={task_index} in {tasks_path}")
            seen.add(task_index)
            task_text = str(row.get("task", ""))
            if task_text in seen_text:
                raise ValueError(f"Duplicate task text {task_text!r} in {tasks_path}")
            seen_text.add(task_text)
            rows.append((task_index, task_text))
    if not rows:
        raise ValueError(f"v2.1 tasks jsonl is empty: {tasks_path}")
    rows.sort(key=lambda pair: pair[0])
    return rows


def load_v21_episodes(root: Path) -> list[dict[str, Any]]:
    episodes_path = root / V21_EPISODES_PATH
    if not episodes_path.is_file():
        raise FileNotFoundError(f"v2.1 episodes jsonl not found: {episodes_path}")
    with jsonlines.open(episodes_path, mode="r") as reader:
        episodes = list(reader)
    if not episodes:
        raise ValueError(f"v2.1 episodes jsonl is empty: {episodes_path}")
    indices = [int(rec["episode_index"]) for rec in episodes]
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate episode_index values in {episodes_path}")
    episodes.sort(key=lambda rec: int(rec["episode_index"]))
    expected = list(range(len(episodes)))
    got = [int(rec["episode_index"]) for rec in episodes]
    if got != expected:
        raise ValueError(
            f"episode_index values in {episodes_path} are not contiguous from 0: {got[:12]}"
        )
    for rec in episodes:
        length = rec.get("length")
        if length is None or int(length) <= 0:
            raise ValueError(
                f"Episode {rec.get('episode_index')} has illegal length {length!r}"
            )
    return episodes


def load_v21_episode_stats(root: Path) -> dict[int, dict[str, Any]] | None:
    stats_path = root / V21_EPISODES_STATS_PATH
    if not stats_path.is_file():
        return None
    stats_by_ep: dict[int, dict[str, Any]] = {}
    with jsonlines.open(stats_path, mode="r") as reader:
        for row in reader:
            ep_idx = int(row["episode_index"])
            if ep_idx in stats_by_ep:
                raise ValueError(f"Duplicate episode_index={ep_idx} in {stats_path}")
            stats_by_ep[ep_idx] = row.get("stats") or {}
    return stats_by_ep


def _tasks_pandas_metadata() -> dict[bytes, bytes]:
    payload = {
        "index_columns": ["__index_level_0__"],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": None,
                "field_name": "__index_level_0__",
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": None,
            },
        ],
        "pandas_version": "2.2.3",
    }
    return {b"pandas": json.dumps(payload).encode("utf-8")}


def _convert_tasks(tasks: list[tuple[int, str]], new_root: Path) -> int:
    out_path = new_root / V30_TASKS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    texts = [task for _, task in tasks]
    if len(set(texts)) != len(texts):
        raise ValueError(f"Duplicate task text in {V30_TASKS_PATH}; pandas index must be unique")
    table = pa.table(
        {
            "task_index": pa.array([task_index for task_index, _ in tasks], type=pa.int64()),
            "__index_level_0__": pa.array(texts, type=pa.string()),
        }
    )
    table = table.replace_schema_metadata(_tasks_pandas_metadata())
    pq.write_table(table, out_path)
    return len(tasks)


def _episode_data_path(
    root: Path, data_template: str, chunks_size: int, episode_index: int
) -> Path:
    rel = data_template.format(
        episode_chunk=episode_index // chunks_size,
        episode_index=episode_index,
    )
    return validate_path_within_root(root / rel, root, "Source parquet")


def _episode_video_path(
    root: Path,
    video_template: str,
    chunks_size: int,
    video_key: str,
    episode_index: int,
) -> Path:
    rel = video_template.format(
        episode_chunk=episode_index // chunks_size,
        video_key=video_key,
        episode_index=episode_index,
    )
    return validate_path_within_root(root / rel, root, "Source video")


def _as_float_array(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or arr.dtype == object:
        arr = np.asarray(value, dtype=np.float64)
    else:
        arr = arr.astype(np.float64, copy=False)
    return arr


def _finite_or_raise(arr: np.ndarray, label: str) -> None:
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {label}")


def _count_value(raw: Any, label: str) -> int:
    arr = np.asarray(raw).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"Empty count in {label}")
    count = int(arr[0])
    if count <= 0:
        raise ValueError(f"Illegal count {count} in {label}")
    return count


def aggregate_episode_stats(
    stats_by_ep: dict[int, dict[str, Any]],
    episode_indices: list[int],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-episode LeRobot stats with count-weighted mean/variance."""
    feature_acc: dict[str, dict[str, Any]] = {}
    for ep_idx in episode_indices:
        stats = stats_by_ep.get(ep_idx) or {}
        for feature, feat_stats in stats.items():
            if not isinstance(feat_stats, dict):
                raise TypeError(f"Episode {ep_idx} stats for '{feature}' is not an object")
            missing = [key for key in _STAT_KEYS if key not in feat_stats]
            if missing:
                raise ValueError(
                    f"Episode {ep_idx} stats for '{feature}' missing fields {missing}"
                )
            count = _count_value(feat_stats["count"], f"episode {ep_idx} {feature}.count")
            mean = _as_float_array(feat_stats["mean"])
            std = _as_float_array(feat_stats["std"])
            min_v = np.asarray(feat_stats["min"])
            max_v = np.asarray(feat_stats["max"])
            _finite_or_raise(mean, f"episode {ep_idx} {feature}.mean")
            _finite_or_raise(std, f"episode {ep_idx} {feature}.std")
            if min_v.dtype != np.bool_ and not (
                min_v.dtype == object
                and min_v.size > 0
                and isinstance(min_v.reshape(-1)[0], (bool, np.bool_))
            ):
                _finite_or_raise(np.asarray(min_v, dtype=np.float64), f"episode {ep_idx} {feature}.min")
                _finite_or_raise(np.asarray(max_v, dtype=np.float64), f"episode {ep_idx} {feature}.max")
            if mean.shape != std.shape:
                raise ValueError(
                    f"Episode {ep_idx} stats shape mismatch for '{feature}': "
                    f"mean {mean.shape} vs std {std.shape}"
                )
            acc = feature_acc.get(feature)
            if acc is None:
                feature_acc[feature] = {
                    "count": count,
                    "mean": mean.copy(),
                    "var": np.square(std),
                    "min": min_v.copy(),
                    "max": max_v.copy(),
                    "min_is_bool": min_v.dtype == np.bool_ or (
                        min_v.dtype == object and min_v.size > 0 and isinstance(min_v.reshape(-1)[0], (bool, np.bool_))
                    ),
                    "quantiles": {
                        key: _as_float_array(val)
                        for key, val in feat_stats.items()
                        if key.startswith("q") and key[1:].isdigit()
                    },
                }
                continue
            if acc["mean"].shape != mean.shape:
                raise ValueError(
                    f"Stats dimension mismatch for '{feature}': "
                    f"{acc['mean'].shape} vs episode {ep_idx} {mean.shape}"
                )
            total = acc["count"] + count
            delta = mean - acc["mean"]
            new_mean = acc["mean"] + delta * (count / total)
            acc["var"] = (
                acc["count"] * (acc["var"] + np.square(acc["mean"] - new_mean))
                + count * (np.square(std) + np.square(mean - new_mean))
            ) / total
            acc["mean"] = new_mean
            acc["count"] = total
            prev_count = acc["count"] - count
            if acc["min_is_bool"]:
                acc["min"] = np.logical_and(np.asarray(acc["min"], dtype=bool), np.asarray(min_v, dtype=bool))
                acc["max"] = np.logical_or(np.asarray(acc["max"], dtype=bool), np.asarray(max_v, dtype=bool))
            else:
                acc["min"] = np.minimum(np.asarray(acc["min"], dtype=np.float64), np.asarray(min_v, dtype=np.float64))
                acc["max"] = np.maximum(np.asarray(acc["max"], dtype=np.float64), np.asarray(max_v, dtype=np.float64))
            # Official v0.4.3 aggregate_stats uses count-weighted quantile averages.
            for q_key, q_val in list(acc["quantiles"].items()):
                if q_key not in feat_stats:
                    acc["quantiles"].pop(q_key, None)
                    continue
                other = _as_float_array(feat_stats[q_key])
                if other.shape != q_val.shape:
                    raise ValueError(
                        f"Stats dimension mismatch for '{feature}.{q_key}': "
                        f"{q_val.shape} vs episode {ep_idx} {other.shape}"
                    )
                _finite_or_raise(other, f"episode {ep_idx} {feature}.{q_key}")
                acc["quantiles"][q_key] = (q_val * prev_count + other * count) / total

    aggregated: dict[str, dict[str, Any]] = {}
    for feature, acc in feature_acc.items():
        min_out = acc["min"]
        max_out = acc["max"]
        if acc["min_is_bool"]:
            min_out = np.asarray(min_out).astype(bool)
            max_out = np.asarray(max_out).astype(bool)
        payload = {
            "min": to_serializable(min_out),
            "max": to_serializable(max_out),
            "mean": to_serializable(acc["mean"]),
            "std": to_serializable(np.sqrt(np.maximum(acc["var"], 0.0))),
            "count": [int(acc["count"])],
        }
        for q_key, q_val in acc["quantiles"].items():
            payload[q_key] = to_serializable(q_val)
        aggregated[feature] = payload
    return aggregated


def _stats_findings(
    episodes: list[dict[str, Any]],
    stats_by_ep: dict[int, dict[str, Any]] | None,
    *,
    strict: bool,
) -> tuple[dict[int, dict[str, Any]], list[int], Findings]:
    findings = Findings()
    resolved: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for rec in episodes:
        ep_idx = int(rec["episode_index"])
        stats = {} if stats_by_ep is None else (stats_by_ep.get(ep_idx) or {})
        resolved[ep_idx] = stats
        if not stats:
            missing.append(ep_idx)

    if missing:
        if stats_by_ep is None:
            msg = (
                f"源 v2.1 数据集缺失 {V21_EPISODES_STATS_PATH}，"
                f"{len(missing)}/{len(episodes)} 条 episode 无 stats"
            )
        else:
            msg = (
                f"源 v2.1 数据集有 {len(missing)}/{len(episodes)} 条 episode "
                f"缺失或为空 stats（如 episode {missing[:5]}）"
            )
        if strict:
            raise ValueError(f"{msg}（已启用 --strict，中止转换）")
        findings.warn(
            "stats",
            "EPISODE_STATS_MISSING",
            f"{msg}，已按空 stats 写入 meta/episodes parquet",
            detail={"missing_episodes": missing[:20]},
        )
    return resolved, missing, findings


def _write_stats_json(
    new_root: Path,
    stats_by_ep: dict[int, dict[str, Any]],
    episodes: list[dict[str, Any]],
    missing: list[int],
    findings: Findings,
    *,
    strict: bool,
) -> None:
    usable = [
        int(rec["episode_index"])
        for rec in episodes
        if stats_by_ep.get(int(rec["episode_index"]))
    ]
    if not usable:
        msg = "无法聚合全局 stats.json：没有任何可用的 episode stats"
        if strict:
            raise ValueError(f"{msg}（已启用 --strict，中止转换）")
        findings.warn("stats", "GLOBAL_STATS_UNAVAILABLE", msg)
        return
    feature_sets = {ep_idx: frozenset(stats_by_ep[ep_idx]) for ep_idx in usable}
    unique_sets = set(feature_sets.values())
    if len(unique_sets) > 1:
        msg = "episode stats 特征字段不一致，无法按完整并集静默聚合"
        if strict:
            raise ValueError(f"{msg}（已启用 --strict，中止转换）")
        findings.warn(
            "stats",
            "GLOBAL_STATS_FEATURE_MISMATCH",
            f"{msg}，将按各 episode 已有特征分别聚合",
        )
    try:
        aggregated = aggregate_episode_stats(stats_by_ep, usable)
    except ValueError as exc:
        if strict:
            raise ValueError(f"全局 stats 聚合失败: {exc}（已启用 --strict，中止转换）") from exc
        findings.warn("stats", "GLOBAL_STATS_AGGREGATION_FAILED", str(exc))
        return
    if missing:
        findings.warn(
            "stats",
            "GLOBAL_STATS_INCOMPLETE",
            f"全局 stats.json 仅由 {len(usable)}/{len(episodes)} 条完整 episode 聚合，结果不完整",
            detail={"missing_episodes": missing[:20]},
        )
    out_path = new_root / V30_STATS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(aggregated, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def _column_matches_range(column: pa.Array, start: int) -> bool:
    n = len(column)
    if n == 0:
        return True
    if column.null_count:
        return False
    if column.type != pa.int64():
        try:
            column = pc.cast(column, pa.int64())
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            return False
    first = column[0].as_py()
    last = column[n - 1].as_py()
    if first != start or last != start + n - 1:
        return False
    if n == 1:
        return True
    steps = pc.subtract(column.slice(1, n - 1), column.slice(0, n - 1))
    matched = pc.all(pc.equal(steps, 1)).as_py()
    return matched is True


class _EpisodeRowValidator:
    """Validate one episode's parquet rows without materializing Python lists."""

    def __init__(
        self,
        schema: pa.Schema,
        *,
        episode_index: int,
        length: int,
        expected_index_start: int,
        valid_tasks: set[int],
    ) -> None:
        self.cols = set(schema.names)
        self.episode_index = episode_index
        self.length = length
        self.expected_index_start = expected_index_start
        self.valid_tasks = valid_tasks
        self.seen = 0
        self.prev_ts: float | None = None
        self.unknown_tasks: set[int] = set()

    def feed(self, batch: pa.RecordBatch) -> None:
        if "episode_index" in self.cols and batch.num_rows:
            col = batch.column(batch.schema.get_field_index("episode_index"))
            matched = pc.all(pc.equal(col, self.episode_index)).as_py()
            if matched is not True:
                raise ValueError(
                    f"Episode {self.episode_index}: parquet episode_index column does not match"
                )
        if "frame_index" in self.cols and batch.num_rows:
            col = batch.column(batch.schema.get_field_index("frame_index"))
            if not _column_matches_range(col, self.seen):
                raise ValueError(
                    f"Episode {self.episode_index}: frame_index is not contiguous from 0"
                )
        if "index" in self.cols and batch.num_rows:
            col = batch.column(batch.schema.get_field_index("index"))
            start = self.expected_index_start + self.seen
            if not _column_matches_range(col, start):
                raise ValueError(
                    f"Episode {self.episode_index}: global index is not contiguous "
                    f"(expected {start}..{start + batch.num_rows - 1})"
                )
        if "timestamp" in self.cols and batch.num_rows:
            ts = np.asarray(
                batch.column(batch.schema.get_field_index("timestamp")).to_numpy(
                    zero_copy_only=False
                ),
                dtype=np.float64,
            )
            if not np.isfinite(ts).all():
                raise ValueError(f"Episode {self.episode_index}: timestamp contains NaN or Inf")
            if self.prev_ts is not None and ts[0] + 1e-12 < self.prev_ts:
                raise ValueError(f"Episode {self.episode_index}: timestamp is not monotonic")
            if np.any(np.diff(ts) < -1e-12):
                raise ValueError(f"Episode {self.episode_index}: timestamp is not monotonic")
            self.prev_ts = float(ts[-1])
        if "task_index" in self.cols and self.valid_tasks and batch.num_rows:
            unique = pc.unique(batch.column(batch.schema.get_field_index("task_index")))
            self.unknown_tasks.update(int(v) for v in unique.to_pylist() if v is not None)
        self.seen += batch.num_rows

    def finish(self) -> None:
        if self.seen != self.length:
            raise ValueError(
                f"Episode {self.episode_index}: parquet row count ({self.seen}) "
                f"!= episode length ({self.length})"
            )
        unknown = sorted(self.unknown_tasks - self.valid_tasks) if self.valid_tasks else []
        if unknown:
            raise ValueError(
                f"Episode {self.episode_index}: task_index references undefined tasks {unknown[:5]}"
            )


def _unify_schema(schema: pa.Schema, other: pa.Schema, path: Path) -> pa.Schema:
    if schema.equals(other, check_metadata=False):
        return schema
    names = list(schema.names)
    fields = {field.name: field for field in schema}
    for field in other:
        if field.name not in fields:
            names.append(field.name)
            fields[field.name] = field
        elif field.type != fields[field.name].type:
            raise ValueError(
                f"Parquet schema mismatch in {path}: column '{field.name}' "
                f"{fields[field.name].type} vs {field.type}"
            )
    metadata = schema.metadata or other.metadata
    return pa.schema([fields[name] for name in names], metadata=metadata)


def _align_table(table: pa.Table, schema: pa.Schema) -> pa.Table:
    arrays = []
    for field in schema:
        if field.name in table.column_names:
            col = table.column(field.name)
            if col.type != field.type:
                col = col.cast(field.type)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(table.num_rows, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _align_batch(batch: pa.RecordBatch, schema: pa.Schema) -> pa.RecordBatch:
    if batch.schema.equals(schema, check_metadata=False):
        return batch
    aligned = _align_table(pa.Table.from_batches([batch]), schema)
    return aligned.to_batches()[0]


def _plan_episode_shards(
    episodes: list[dict[str, Any]],
    *,
    chunks_size: int,
    size_limit_mb: float,
    item_for_episode: Any,
) -> list[dict[str, Any]]:
    shards: list[dict[str, Any]] = []
    chunk_index = 0
    file_index = 0
    current_items: list[Any] = []
    current_size_mb = 0.0

    def _flush() -> None:
        nonlocal current_items, current_size_mb
        if not current_items:
            return
        shards.append(
            {
                "chunk_index": chunk_index,
                "file_index": file_index,
                "items": current_items,
            }
        )
        current_items = []
        current_size_mb = 0.0

    for rec in episodes:
        item, ep_size_mb = item_for_episode(rec)
        if current_items and (current_size_mb + ep_size_mb) >= size_limit_mb:
            _flush()
            chunk_index, file_index = _advance_shard(chunk_index, file_index, chunks_size)
        current_items.append(item)
        current_size_mb += ep_size_mb
    _flush()
    return shards


def _plan_data_shards(
    root: Path,
    episodes: list[dict[str, Any]],
    chunks_size: int,
    data_template: str,
    size_limit_mb: float,
) -> list[dict[str, Any]]:
    def _item(rec: dict[str, Any]) -> tuple[tuple[int, Path, int, float], float]:
        episode_index = int(rec["episode_index"])
        length = int(rec["length"])
        src_path = _episode_data_path(root, data_template, chunks_size, episode_index)
        if not src_path.is_file():
            raise FileNotFoundError(f"Expected source parquet file not found: {src_path}")
        ep_size_mb = _parquet_uncompressed_size_mb(src_path)
        return (episode_index, src_path, length, ep_size_mb), ep_size_mb

    shards = _plan_episode_shards(
        episodes, chunks_size=chunks_size, size_limit_mb=size_limit_mb, item_for_episode=_item
    )
    for shard in shards:
        shard["episodes"] = shard.pop("items")
    return shards


def _convert_data(
    root: Path,
    new_root: Path,
    episodes: list[dict[str, Any]],
    chunks_size: int,
    data_template: str,
    size_limit_mb: float,
    valid_tasks: set[int],
) -> tuple[int, dict[int, dict[str, int]]]:
    placements: dict[int, dict[str, int]] = {}
    global_index = 0
    for shard in _plan_data_shards(root, episodes, chunks_size, data_template, size_limit_mb):
        schema: pa.Schema | None = None
        opened: list[tuple[int, pq.ParquetFile, int, int]] = []
        try:
            for episode_index, src_path, length, _ in shard["episodes"]:
                parquet_file = pq.ParquetFile(src_path)
                opened.append((episode_index, parquet_file, length, global_index))
                num_rows = parquet_file.metadata.num_rows if parquet_file.metadata is not None else 0
                if num_rows != length:
                    raise ValueError(
                        f"Episode {episode_index}: parquet row count ({num_rows}) "
                        f"!= episode length ({length})"
                    )
                schema = (
                    parquet_file.schema_arrow
                    if schema is None
                    else _unify_schema(schema, parquet_file.schema_arrow, src_path)
                )
                placements[episode_index] = {
                    "data/chunk_index": shard["chunk_index"],
                    "data/file_index": shard["file_index"],
                    "dataset_from_index": global_index,
                    "dataset_to_index": global_index + length,
                    "length": length,
                }
                global_index += length

            dest_rel = V30_DATA_PATH_TEMPLATE.format(
                chunk_index=shard["chunk_index"], file_index=shard["file_index"]
            )
            dest_path = validate_path_within_root(new_root / dest_rel, new_root, "Dest parquet")
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            assert schema is not None
            pending_batches: list[pa.RecordBatch] = []
            pending_rows = 0

            def _flush_row_group(writer: pq.ParquetWriter, shard_schema: pa.Schema = schema) -> None:
                nonlocal pending_batches, pending_rows
                if not pending_batches:
                    return
                writer.write_table(
                    pa.Table.from_batches(pending_batches, schema=shard_schema),
                    row_group_size=_ROW_GROUP_ROWS,
                )
                pending_batches = []
                pending_rows = 0

            with pq.ParquetWriter(dest_path, schema) as writer:
                for episode_index, parquet_file, length, expected_index_start in opened:
                    validator = _EpisodeRowValidator(
                        parquet_file.schema_arrow,
                        episode_index=episode_index,
                        length=length,
                        expected_index_start=expected_index_start,
                        valid_tasks=valid_tasks,
                    )
                    for batch in parquet_file.iter_batches(batch_size=_ROW_GROUP_ROWS):
                        validator.feed(batch)
                        pending_batches.append(_align_batch(batch, schema))
                        pending_rows += batch.num_rows
                        if pending_rows >= _ROW_GROUP_ROWS:
                            _flush_row_group(writer)
                    validator.finish()
                _flush_row_group(writer)
        finally:
            for _, parquet_file, _, _ in opened:
                parquet_file.close()
    return global_index, placements


def _plan_video_shards(
    root: Path,
    episodes: list[dict[str, Any]],
    video_key: str,
    chunks_size: int,
    video_template: str,
    size_limit_mb: float,
) -> list[dict[str, Any]]:
    def _item(rec: dict[str, Any]) -> tuple[tuple[Path, int], float]:
        episode_index = int(rec["episode_index"])
        src_path = _episode_video_path(root, video_template, chunks_size, video_key, episode_index)
        if not src_path.is_file():
            raise FileNotFoundError(
                f"Expected source video file not found for '{video_key}' "
                f"episode {episode_index}: {src_path}"
            )
        return (src_path, episode_index), _file_size_mb(src_path)

    shards = _plan_episode_shards(
        episodes, chunks_size=chunks_size, size_limit_mb=size_limit_mb, item_for_episode=_item
    )
    if not shards:
        raise FileNotFoundError(f"Video key '{video_key}' has no episode video files")
    for shard in shards:
        items = shard.pop("items")
        shard["sources"] = [src for src, _ in items]
        shard["episode_indices"] = [ep_idx for _, ep_idx in items]
    return shards


@dataclass(frozen=True, slots=True)
class _ConcatJob:
    video_key: str
    dest_path: Path
    sources: list[Path]
    episode_indices: list[int]
    fps: float | None
    chunk_index: int
    file_index: int


def _convert_videos(
    root: Path,
    new_root: Path,
    episodes: list[dict[str, Any]],
    video_keys: list[str],
    chunks_size: int,
    video_template: str,
    info: dict[str, Any],
    cfg: ConvertConfig,
    size_limit_mb: float,
) -> tuple[list[VideoConversionStats], dict[str, tuple[str, str, int, int]], dict[int, dict[str, Any]], Findings]:
    findings = Findings()
    if not video_keys:
        return [], {}, {}, findings

    global_fps = float(info["fps"]) if info.get("fps") else None
    jobs: list[_ConcatJob] = []
    source_paths: list[Path] = []
    seen_sources: set[Path] = set()
    declared_by_key: dict[str, dict[str, Any]] = {}

    for vk in video_keys:
        validate_video_key(vk)
        shards = _plan_video_shards(root, episodes, vk, chunks_size, video_template, size_limit_mb)
        ft_info = _video_feature_meta(info.get("features", {}).get(vk, {}) or {})
        declared_by_key[vk] = ft_info
        key_fps = float(ft_info["video.fps"]) if ft_info.get("video.fps") else global_fps
        for shard in shards:
            dest_rel = V30_VIDEO_PATH_TEMPLATE.format(
                video_key=vk,
                chunk_index=shard["chunk_index"],
                file_index=shard["file_index"],
            )
            dest_path = validate_path_within_root(new_root / dest_rel, new_root, "Dest video")
            jobs.append(
                _ConcatJob(
                    video_key=vk,
                    dest_path=dest_path,
                    sources=shard["sources"],
                    episode_indices=shard["episode_indices"],
                    fps=key_fps,
                    chunk_index=shard["chunk_index"],
                    file_index=shard["file_index"],
                )
            )
            for src in shard["sources"]:
                if src not in seen_sources:
                    seen_sources.add(src)
                    source_paths.append(src)

    default_workers = min(4, os.cpu_count() or 1)
    max_workers = max(1, cfg.workers if cfg.workers is not None else default_workers)
    if max_workers == 1 or len(source_paths) <= 1:
        source_probes = [probe_video(path) for path in source_paths]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(source_paths))) as executor:
            source_probes = list(executor.map(probe_video, source_paths))
    probe_cache = dict(zip(source_paths, source_probes, strict=True))

    for job in jobs:
        ft_info = declared_by_key[job.video_key]
        declared_codec = ft_info.get("video.codec")
        declared_pix = ft_info.get("video.pix_fmt")
        declared_w = ft_info.get("video.width")
        declared_h = ft_info.get("video.height")
        for src, ep_idx in zip(job.sources, job.episode_indices, strict=True):
            probe = probe_cache[src]
            mismatches = []
            if job.fps and probe.avg_fps is not None and abs(probe.avg_fps - job.fps) > 0.05:
                mismatches.append(f"fps {probe.avg_fps} != metadata {job.fps}")
            if (
                declared_codec
                and probe.codec
                and canonical_codec_name(str(declared_codec)) != canonical_codec_name(probe.codec)
            ):
                mismatches.append(f"codec {probe.codec} != metadata {declared_codec}")
            if declared_pix and probe.pix_fmt and declared_pix != probe.pix_fmt:
                mismatches.append(f"pix_fmt {probe.pix_fmt} != metadata {declared_pix}")
            if declared_w and declared_h and (probe.width, probe.height) != (
                int(declared_w),
                int(declared_h),
            ):
                mismatches.append(
                    f"resolution {probe.width}x{probe.height} != metadata {declared_w}x{declared_h}"
                )
            if mismatches:
                findings.warn(
                    "video",
                    "VIDEO_METADATA_MISMATCH",
                    f"[{job.video_key}] episode {ep_idx} 实际视频与 metadata 不一致: "
                    f"{'; '.join(mismatches)}",
                )

    def _run_job(job: _ConcatJob) -> tuple[_ConcatJob, ConcatVideoResult]:
        probes = [probe_cache[src] for src in job.sources]
        result = concat_video_files(
            job.sources,
            job.dest_path,
            mode=cfg.video_mode,
            vcodec=cfg.vcodec,
            pix_fmt=cfg.pix_fmt,
            crf=cfg.crf,
            preset=cfg.preset,
            fps_override=job.fps,
            probes=probes,
        )
        return job, result

    if max_workers == 1 or len(jobs) <= 1:
        results = [_run_job(job) for job in jobs]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as executor:
            results = list(executor.map(_run_job, jobs))

    video_fields: dict[int, dict[str, Any]] = defaultdict(dict)
    results_by_key: dict[str, list[tuple[list[int], ConcatVideoResult]]] = defaultdict(list)
    length_by_ep = {int(rec["episode_index"]): int(rec["length"]) for rec in episodes}
    fps_by_key: dict[str, float] = {}
    for vk in video_keys:
        ft_info = declared_by_key[vk]
        fps_by_key[vk] = float(ft_info["video.fps"]) if ft_info.get("video.fps") else (global_fps or 30.0)

    codec_updates: dict[str, tuple[str, str, int, int]] = {}
    for job, result in results:
        vk = job.video_key
        results_by_key[vk].append((job.episode_indices, result))
        if result.warning:
            findings.warn("video", "VIDEO_CONCAT_WARNING", f"[{vk}] {result.warning}")
        fps = fps_by_key[vk]
        probed = result.output_probe
        if probed is None or probed.display_timestamps is None:
            probed = probe_video(result.dest_path, collect_timestamps=True)
        if probed.avg_fps is not None and abs(probed.avg_fps - fps) > 0.05:
            findings.warn(
                "video",
                "VIDEO_FPS_MISMATCH",
                f"[{vk}] 输出视频 FPS ({probed.avg_fps}) 与 metadata FPS ({fps}) 不一致",
            )
        decoded = list(probed.display_timestamps or ())
        frames_before = 0
        for ep_idx, frame_count in zip(job.episode_indices, result.episode_frame_counts, strict=True):
            expected_len = length_by_ep[ep_idx]
            if frame_count != expected_len:
                raise ValueError(
                    f"Episode {ep_idx} [{vk}]: video frame count ({frame_count}) "
                    f"!= episode length ({expected_len})"
                )
            video_fields[ep_idx][f"videos/{vk}/chunk_index"] = job.chunk_index
            video_fields[ep_idx][f"videos/{vk}/file_index"] = job.file_index
            video_fields[ep_idx][f"videos/{vk}/from_timestamp"] = frames_before / fps
            video_fields[ep_idx][f"videos/{vk}/to_timestamp"] = (frames_before + frame_count) / fps
            frames_before += frame_count
        if probed.frame_count != frames_before:
            raise RuntimeError(
                f"Concatenated video '{result.dest_path}' frame count "
                f"({probed.frame_count}) != planned {frames_before}"
            )
        if len(decoded) != frames_before:
            raise RuntimeError(
                f"Concatenated video '{result.dest_path}' has {len(decoded)} display timestamps, "
                f"expected {frames_before}"
            )
        frames_before = 0
        for ep_idx, frame_count in zip(job.episode_indices, result.episode_frame_counts, strict=True):
            start_i = frames_before
            end_i = frames_before + frame_count - 1
            expected_from = start_i / fps
            expected_to = (frames_before + frame_count) / fps
            actual_from = decoded[start_i]
            actual_last = decoded[end_i]
            if (
                not math.isfinite(actual_from)
                or abs(actual_from - expected_from) > (0.51 / fps)
                or abs((actual_last + 1.0 / fps) - expected_to) > (0.51 / fps)
            ):
                raise RuntimeError(
                    f"Episode {ep_idx} [{vk}] video bounds [{actual_from}, {actual_last}] "
                    f"!= metadata [{expected_from}, {expected_to}] in '{result.dest_path}'"
                )
            for offset in range(frame_count):
                ts = decoded[start_i + offset]
                expected_ts = (start_i + offset) / fps
                if not math.isfinite(ts) or abs(ts - expected_ts) > (0.51 / fps):
                    raise RuntimeError(
                        f"Concatenated video '{result.dest_path}' frame {start_i + offset} "
                        f"timestamp {ts} != expected {expected_ts}"
                    )
            frames_before += frame_count

    stats_list: list[VideoConversionStats] = []
    for vk in video_keys:
        packed = results_by_key.get(vk, [])
        copied = reencoded = episodes_total = 0
        codecs: set[str] = set()
        pix_fmts: set[str] = set()
        widths: set[int] = set()
        heights: set[int] = set()
        for episode_indices, result in packed:
            episodes_total += len(episode_indices)
            codecs.add(result.output_codec)
            pix_fmts.add(result.output_pix_fmt)
            probe = result.output_probe
            if probe is not None:
                widths.add(probe.width)
                heights.add(probe.height)
            if result.method == "copy":
                copied += len(episode_indices)
            else:
                reencoded += len(episode_indices)
        codec_list = sorted(codecs)
        pix_list = sorted(pix_fmts)
        if len(codec_list) > 1 or len(pix_list) > 1 or len(widths) > 1 or len(heights) > 1:
            findings.warn(
                "video",
                "VIDEO_MIXED_CODECS",
                f"视频特征 '{vk}' 的输出分片编码/像素格式/分辨率不一致 "
                f"(codecs={codec_list}, pix_fmt={pix_list}, size={sorted(zip(widths, heights))})",
            )
        elif packed:
            probe = packed[0][1].output_probe
            if probe is not None:
                codec_updates[vk] = (codec_list[0], pix_list[0], probe.width, probe.height)
        stats_list.append(
            VideoConversionStats(
                video_key=vk,
                episodes_total=episodes_total,
                episodes_copied=copied,
                episodes_reencoded=reencoded,
                output_codecs=codec_list,
            )
        )
    return stats_list, codec_updates, video_fields, findings


def _infer_arrow_array(values: list[Any]) -> pa.Array:
    try:
        return pa.array(values)
    except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
        raise ValueError(f"Incompatible episode metadata values: {exc}") from exc


def rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    arrays = []
    for key in keys:
        arrays.append(_infer_arrow_array([row.get(key) for row in rows]))
    return pa.Table.from_arrays(arrays, names=keys)


def _write_episode_metadata(
    new_root: Path,
    episodes: list[dict[str, Any]],
    data_placements: dict[int, dict[str, int]],
    video_fields: dict[int, dict[str, Any]],
    stats_by_ep: dict[int, dict[str, Any]],
) -> None:
    rows: list[dict[str, Any]] = []
    for rec in episodes:
        ep_idx = int(rec["episode_index"])
        row = {
            key: to_serializable(value)
            for key, value in rec.items()
            if not str(key).startswith(("data/", "videos/", "stats/", "meta/"))
            and key not in {"dataset_from_index", "dataset_to_index"}
        }
        row.update(data_placements[ep_idx])
        row.update(video_fields.get(ep_idx, {}))
        stats = stats_by_ep.get(ep_idx) or {}
        if stats:
            row.update(flatten_dict({"stats": to_serializable(stats)}))
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
        rows.append(row)
    out_path = new_root / V30_EPISODES_DIR / "chunk-000" / "file-000.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(rows_to_table(rows), out_path)


def _build_v30_info(
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    video_keys: list[str],
    codec_updates: dict[str, tuple[str, str, int, int]],
    *,
    total_frames: int,
    total_tasks: int,
    data_size_mb: float,
    video_size_mb: float,
) -> dict[str, Any]:
    out = json.loads(json.dumps(info))
    fps = out.get("fps")
    out["codebase_version"] = LEROBOT_V30
    out["data_path"] = V30_DATA_PATH_TEMPLATE
    out["video_path"] = V30_VIDEO_PATH_TEMPLATE if video_keys else None
    out["data_files_size_in_mb"] = data_size_mb
    out["video_files_size_in_mb"] = video_size_mb
    out["total_episodes"] = len(episodes)
    out["total_frames"] = total_frames
    out["total_tasks"] = total_tasks
    out.pop("total_chunks", None)
    out.pop("total_videos", None)

    for key, ft in out.get("features", {}).items():
        if ft.get("dtype") != "video":
            if fps is not None and ft.get("fps") is None:
                ft["fps"] = fps
            continue
        meta_key = "info" if isinstance(ft.get("info"), dict) else (
            "video_info" if isinstance(ft.get("video_info"), dict) else "info"
        )
        ft_info = ft.setdefault(meta_key, {})
        if key in codec_updates and isinstance(ft_info, dict):
            new_codec, new_pix_fmt, width, height = codec_updates[key]
            ft_info["video.codec"] = new_codec
            ft_info["video.pix_fmt"] = new_pix_fmt
            ft_info["video.width"] = width
            ft_info["video.height"] = height
    return out


def _validate_convert_limits(info: dict[str, Any], chunks_size: int, data_size_mb: float, video_size_mb: float) -> None:
    if chunks_size <= 0:
        raise ValueError(f"Illegal chunks_size: {chunks_size}")
    if data_size_mb <= 0 or video_size_mb <= 0:
        raise ValueError(
            f"Illegal shard size limits: data={data_size_mb} MB, video={video_size_mb} MB"
        )
    if info.get("fps") is not None and float(info["fps"]) <= 0:
        raise ValueError(f"Illegal fps in info.json: {info['fps']}")


def convert_v21_to_v30(
    source_dir: str | Path,
    output_dir: str | Path | None = None,
    config: ConvertConfig | None = None,
) -> ConvertReport:
    """Convert a local LeRobot v2.1 dataset directory into a standard v3.0 dataset directory."""
    t0 = time.monotonic()
    cfg = config or ConvertConfig()
    src = resolve_path(source_dir)
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {src}")

    info = load_info(src)
    src_version = str(info.get("codebase_version", "unknown"))
    if src_version != LEROBOT_V21:
        raise ValueError(
            f"Source dataset codebase_version is '{src_version}', expected '{LEROBOT_V21}'"
        )

    dst = resolve_path(output_dir) if output_dir is not None else default_output_dir(src, LEROBOT_V30)
    assert_non_destructive_paths(src, dst)
    if dst.exists() and not cfg.overwrite:
        raise FileExistsError(
            f"Output directory already exists: {dst} (pass --overwrite to replace)"
        )

    episodes = load_v21_episodes(src)
    tasks = load_v21_tasks(src)
    valid_tasks = {task_index for task_index, _ in tasks}
    video_keys = [key for key, ft in info.get("features", {}).items() if ft.get("dtype") == "video"]
    chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    data_template = info.get("data_path") or V21_DATA_PATH_TEMPLATE
    video_template = info.get("video_path") or V21_VIDEO_PATH_TEMPLATE
    data_size_mb = float(info.get("data_files_size_in_mb") or DEFAULT_DATA_FILES_SIZE_IN_MB)
    video_size_mb = float(info.get("video_files_size_in_mb") or DEFAULT_VIDEO_FILES_SIZE_IN_MB)
    _validate_convert_limits(info, chunks_size, data_size_mb, video_size_mb)

    declared_frames = info.get("total_frames")
    actual_frames = sum(int(rec["length"]) for rec in episodes)
    if declared_frames is not None and int(declared_frames) != actual_frames:
        raise ValueError(
            f"info.json total_frames ({declared_frames}) != episode length sum ({actual_frames})"
        )

    tmp_dir = make_staging_dir(dst)
    findings = Findings()
    verification = None
    published = False
    total_frames = 0
    total_tasks = 0
    video_stats: list[VideoConversionStats] = []
    try:
        stats_by_ep, missing_stats, f_stats = _stats_findings(
            episodes, load_v21_episode_stats(src), strict=cfg.strict
        )
        findings.extend(f_stats)
        total_tasks = _convert_tasks(tasks, tmp_dir)
        total_frames, data_placements = _convert_data(
            src, tmp_dir, episodes, chunks_size, data_template, data_size_mb, valid_tasks
        )
        video_stats, codec_updates, video_fields, f_video = _convert_videos(
            src, tmp_dir, episodes, video_keys, chunks_size, video_template, info, cfg, video_size_mb
        )
        findings.extend(f_video)
        _write_episode_metadata(tmp_dir, episodes, data_placements, video_fields, stats_by_ep)
        write_info(
            _build_v30_info(
                info,
                episodes,
                video_keys,
                codec_updates,
                total_frames=total_frames,
                total_tasks=total_tasks,
                data_size_mb=data_size_mb,
                video_size_mb=video_size_mb,
            ),
            tmp_dir,
        )
        _write_stats_json(tmp_dir, stats_by_ep, episodes, missing_stats, findings, strict=cfg.strict)
        copy_dataset_ancillary(src, tmp_dir)

        verification, published = verify_and_publish(tmp_dir, dst, cfg, findings)
        tmp_dir = None
    except Exception:
        cleanup_dir(tmp_dir)
        tmp_dir = None
        raise
    finally:
        cleanup_dir(tmp_dir)

    return build_convert_report(
        src=src,
        dst=dst,
        source_version=src_version,
        target_version=LEROBOT_V30,
        elapsed_s=round(time.monotonic() - t0, 3),
        findings=findings,
        total_episodes=len(episodes),
        total_frames=total_frames,
        total_tasks=total_tasks,
        cfg=cfg,
        video_stats=video_stats,
        verification=verification,
        published=published,
    )
