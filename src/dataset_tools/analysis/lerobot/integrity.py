"""Read-only LeRobot integrity checks for real video FPS, auxiliary trajectories, and audio.

These checks complement ``inspect.py`` and must not import it. Existing inspect
codes such as ``VIDEO_FPS_MISMATCH`` (container ``avg_fps``), ``VIDEO_TIMING_*``,
and ``TIMESTAMP_INTERVAL_INVALID`` (episode ``timestamp``) are left untouched.
"""

from __future__ import annotations

import csv
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_tools.common.findings import Findings
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.convert.lerobot.convert_io import iter_jsonl
from dataset_tools.convert.lerobot.convert_v3_to_v2 import load_v30_episode_records
from dataset_tools.convert.lerobot.schema import (
    DEFAULT_CHUNK_SIZE,
    LEROBOT_V21,
    LEROBOT_V30,
    V21_DATA_PATH_TEMPLATE,
    V21_EPISODES_PATH,
    V21_INFO_PATH,
    V21_VIDEO_PATH_TEMPLATE,
    V30_DATA_PATH_TEMPLATE,
    V30_VIDEO_PATH_TEMPLATE,
    video_feature_meta,
)
from dataset_tools.convert.lerobot.video import VideoProbeInfo, probe_video

GAP_FRAMES = 1.5
FRAME_COUNT_SLACK = 1
DEFAULT_AUDIO_DURATION_TOLERANCE_S = 5.0
DEFAULT_SAMPLE_EPISODES = 3
NORM_COORD_LIMIT = 1.5
NORM_BOUND_SLACK = 0.02
PIXEL_BOUND_SLACK = 1.0
MAX_AUDIO_FILES = 64
MAX_SIDECAR_FILES = 64
MAX_DISCOVERY_ENTRIES = 20000

AUDIO_EXTENSIONS = frozenset({
    ".wav", ".wave", ".aac", ".mp3", ".flac", ".ogg", ".m4a", ".wma", ".opus",
})
WAV_EXTENSIONS = frozenset({".wav", ".wave"})
SIDECAR_EXTENSIONS = frozenset({".parquet", ".csv", ".tsv"})
_SKIP_DIR_NAMES = frozenset({
    ".cache", ".git", "__pycache__", "export", "media", "egodex", "meta",
    "videos", ".huggingface",
})
_AUDIO_DIR_NAMES = frozenset({"audio", "audios", "sound", "sounds"})
_SIDECAR_DIR_NAMES = frozenset({"gaze", "gazes", "trajectory", "trajectories", "traj"})
_ORDINARY_FEATURES = frozenset({
    "action", "observation.state", "timestamp", "frame_index", "episode_index",
    "index", "task_index", "reward", "done", "success",
    "next.reward", "next.done", "next.success",
})
_AUX_NAME_RE = re.compile(
    r"(?:^|[._/\-])(?:eye[_\-.]?)?gaze(?:2d)?(?:[._/\-]|$)|"
    r"(?:^|[._/\-])pupil(?:[._/\-]|$)|"
    r"eye[_\-.]?track|"
    r"look[_\-.]?at|"
    r"(?:^|[._/\-])(?:uv|pixel)s?(?:[._/\-]|$)|"
    r"image[_\-.]?coord|img[_\-.]?coord|"
    r"(?:coordinates?|coords?|points?|kpts?|positions?|pos)[_.\-]?2d|"
    r"2d[_.\-]?(?:coordinates?|coords?|points?|keypoints?|kpts?|positions?|pos)|"
    r"(?:image|img)[_.\-]?(?:points?|pts|xy)|"
    r"(?:^|[._/\-])(?:keypoint|landmark)s?(?:[._/\-]|$)|"
    r"(?:^|[._/\-])traj(?:ectory)?(?:[._/\-]|$)",
    re.IGNORECASE,
)
_GENERIC_TRAJ_RE = re.compile(
    r"(?:^|[._/\-])traj(?:ectory)?(?:[._/\-]|$)",
    re.IGNORECASE,
)
_SKIP_NAME_RE = re.compile(
    r"(?:^|[._/\-])(?:mask|reward|done|success|valid)(?:[._/\-]|$)|"
    r"^(?:action|observation\.state)$",
    re.IGNORECASE,
)
_EPISODE_IN_NAME_RE = re.compile(r"episode[_\-]?(\d+)", re.IGNORECASE)
_XY_PAIRS = (
    ("x_px", "y_px"),
    ("gaze_x", "gaze_y"),
    ("eye_x", "eye_y"),
    ("pupil_x", "pupil_y"),
    ("pixel_x", "pixel_y"),
    ("coord_x", "coord_y"),
    ("x_norm", "y_norm"),
    ("norm_x", "norm_y"),
    ("px", "py"),
    ("x", "y"),
    ("u", "v"),
)
_TS_NAMES = ("timestamp", "timestamp_s", "timestamps", "time_s", "time", "ts", "t")
_VIDEO_DTYPES = frozenset({"video", "image"})

WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE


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


def _as_path(root: Path, value: str | Path) -> Path | None:
    try:
        path = (root / value).resolve() if not Path(value).is_absolute() else Path(value).resolve()
        if not path.is_relative_to(root.resolve()):
            return None
        return path
    except (OSError, RuntimeError, ValueError):
        return None


def _safe_is_file(path: Path | None) -> bool:
    try:
        return path is not None and path.is_file()
    except OSError:
        return False


def _load_info(root: Path, info: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(info, dict):
        return info
    path = root / V21_INFO_PATH
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _chunks_size(info: dict[str, Any]) -> int:
    try:
        value = int(info.get("chunks_size") or DEFAULT_CHUNK_SIZE)
    except (TypeError, ValueError):
        return DEFAULT_CHUNK_SIZE
    return value if value > 0 else DEFAULT_CHUNK_SIZE


def _episode_length(rec: dict[str, Any]) -> int:
    raw = rec.get("length")
    if raw is not None:
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            pass
    try:
        return max(0, int(rec["dataset_to_index"]) - int(rec["dataset_from_index"]))
    except (KeyError, TypeError, ValueError):
        return 0


def _load_episodes(root: Path, info: dict[str, Any]) -> list[dict[str, Any]]:
    version = str(info.get("codebase_version") or "")
    if version == LEROBOT_V30 or (root / "meta" / "episodes").is_dir():
        try:
            return load_v30_episode_records(root)
        except (OSError, ValueError, KeyError, TypeError, pa.ArrowException):
            if version == LEROBOT_V30:
                return []
    path = root / V21_EPISODES_PATH
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for _lineno, raw in iter_jsonl(path):
            if isinstance(raw, dict) and "episode_index" in raw:
                rows.append(raw)
    except (OSError, ValueError, TypeError, KeyError):
        return []
    try:
        rows.sort(key=lambda rec: int(rec["episode_index"]))
    except (TypeError, ValueError):
        return rows
    return rows


def _video_keys(info: dict[str, Any]) -> list[str]:
    features = info.get("features")
    if not isinstance(features, dict):
        return []
    keys: list[str] = []
    for name, feat in features.items():
        if isinstance(name, str) and isinstance(feat, dict) and feat.get("dtype") == "video":
            keys.append(name)
    return keys


def _feature_dict(info: dict[str, Any], key: str) -> dict[str, Any] | None:
    features = info.get("features")
    if not isinstance(features, dict):
        return None
    feat = features.get(key)
    return feat if isinstance(feat, dict) else None


def _video_meta_fps(info: dict[str, Any], video_key: str) -> float | None:
    meta = video_feature_meta(_feature_dict(info, video_key))
    return _parse_positive_fps(meta.get("video.fps"))


def _feature_explicit_fps(info: dict[str, Any], key: str) -> float | None:
    feat = _feature_dict(info, key)
    if feat is None:
        return None
    return _parse_positive_fps(feat.get("fps"))


def _declared_video_fps(info: dict[str, Any], video_key: str) -> float | None:
    declared = _video_meta_fps(info, video_key)
    if declared is not None:
        return declared
    declared = _feature_explicit_fps(info, video_key)
    if declared is not None:
        return declared
    return _parse_positive_fps(info.get("fps"))


def _video_hw(info: dict[str, Any], video_key: str | None = None) -> tuple[int, int] | None:
    features = info.get("features") if isinstance(info.get("features"), dict) else {}
    if not isinstance(features, dict):
        return None
    keys = [video_key] if video_key else _video_keys(info)
    for key in keys:
        if not key:
            continue
        feat = features.get(key)
        if not isinstance(feat, dict):
            continue
        meta = video_feature_meta(feat)
        try:
            if meta.get("video.height") and meta.get("video.width"):
                return int(meta["video.height"]), int(meta["video.width"])
        except (TypeError, ValueError):
            pass
        shape = feat.get("shape")
        names = feat.get("names")
        if isinstance(shape, list) and len(shape) == 3:
            try:
                if isinstance(names, list) and len(names) == 3:
                    lower = [str(n).lower() for n in names]
                    if "height" in lower and "width" in lower:
                        return int(shape[lower.index("height")]), int(shape[lower.index("width")])
                if shape[0] in (1, 3, 4) and shape[2] not in (1, 3, 4):
                    return int(shape[1]), int(shape[2])
                return int(shape[0]), int(shape[1])
            except (TypeError, ValueError):
                continue
    return None


def _is_v30(info: dict[str, Any], rec: dict[str, Any] | None = None) -> bool:
    version = str(info.get("codebase_version") or "")
    if version == LEROBOT_V30:
        return True
    if version == LEROBOT_V21:
        return False
    return bool(rec and "dataset_from_index" in rec)


def _video_rel(
    info: dict[str, Any], rec: dict[str, Any], video_key: str, chunks_size: int
) -> str | None:
    tpl = str(info.get("video_path") or (
        V30_VIDEO_PATH_TEMPLATE if _is_v30(info, rec) else V21_VIDEO_PATH_TEMPLATE
    ))
    try:
        if _is_v30(info, rec):
            chunk = rec.get(f"videos/{video_key}/chunk_index")
            file_idx = rec.get(f"videos/{video_key}/file_index")
            if chunk is None or file_idx is None:
                return None
            return tpl.format(video_key=video_key, chunk_index=int(chunk), file_index=int(file_idx))
        ep = int(rec["episode_index"])
        return tpl.format(
            video_key=video_key, episode_chunk=ep // max(chunks_size, 1), episode_index=ep
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _data_rel(info: dict[str, Any], rec: dict[str, Any], chunks_size: int) -> str | None:
    tpl = str(info.get("data_path") or (
        V30_DATA_PATH_TEMPLATE if _is_v30(info, rec) else V21_DATA_PATH_TEMPLATE
    ))
    try:
        if _is_v30(info, rec):
            return tpl.format(
                chunk_index=int(rec["data/chunk_index"]), file_index=int(rec["data/file_index"])
            )
        ep = int(rec["episode_index"])
        return tpl.format(episode_chunk=ep // max(chunks_size, 1), episode_index=ep)
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _span_of(rec: dict[str, Any], video_key: str) -> tuple[float, float] | None:
    try:
        start = float(rec[f"videos/{video_key}/from_timestamp"])
        end = float(rec[f"videos/{video_key}/to_timestamp"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end) and end > start):
        return None
    return start, end


def _index_probes(probes: Mapping[Any, Any] | None) -> dict[Any, Any]:
    if not probes:
        return {}
    index: dict[Any, Any] = {}
    for key, value in probes.items():
        index[key] = value
        index[str(key)] = value
        try:
            resolved = Path(key).resolve()
        except (OSError, TypeError, ValueError, RuntimeError):
            continue
        index[resolved] = value
        index[str(resolved)] = value
    return index


def _probe_lookup(probes: Mapping[Any, Any] | None, path: Path) -> Any | None:
    if not probes:
        return None
    for key in (path, str(path)):
        if key in probes:
            return probes[key]
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if resolved in probes:
        return probes[resolved]
    return probes.get(str(resolved))


def _probe_field(probe: Any, name: str, default: Any = None) -> Any:
    if probe is None:
        return default
    if isinstance(probe, Mapping):
        return probe.get(name, default)
    return getattr(probe, name, default)


def _ensure_probe(
    path: Path,
    probes: Mapping[Any, Any] | None,
    cache: dict[Path, Any],
) -> Any | None:
    if path in cache:
        return cache[path]
    existing = _probe_lookup(probes, path)
    if existing is not None:
        # Callers pass probes taken with collect_timestamps=True; missing timestamps are final.
        cache[path] = existing
        return existing
    try:
        probed = probe_video(path, collect_timestamps=True, decode_missing_pts=False)
    except (OSError, ValueError, av.error.FFmpegError):
        cache[path] = None
        return None
    cache[path] = probed
    return probed


def _slice_timestamps(
    timestamps: Sequence[float] | None, span: tuple[float, float] | None, fps: float | None
) -> np.ndarray | None:
    if timestamps is None:
        return None
    arr = np.asarray(timestamps, dtype=np.float64)
    if arr.size == 0:
        return arr
    if span is None:
        return arr
    frame = 1.0 / fps if fps and fps > 0 else 1.0 / 30.0
    tol = 0.51 * frame
    start, end = span
    lo = int(np.searchsorted(arr, start - tol))
    hi = int(np.searchsorted(arr, end - tol))
    return arr[lo:hi]


def _actual_fps_and_count(
    probe: Any, span: tuple[float, float] | None, declared_fps: float | None
) -> tuple[int | None, float | None, float | None]:
    timestamps = _probe_field(probe, "display_timestamps")
    duration_s = _probe_field(probe, "duration_s")
    frame_count = _probe_field(probe, "frame_count")
    sliced = _slice_timestamps(timestamps, span, declared_fps)
    if sliced is not None and sliced.size:
        count = int(sliced.size)
        if count >= 2 and float(sliced[-1]) > float(sliced[0]):
            actual = (count - 1) / float(sliced[-1] - sliced[0])
            duration = float(sliced[-1] - sliced[0]) + (1.0 / actual if actual > 0 else 0.0)
            return count, actual, duration
        if duration_s and span is None and count > 0:
            return count, count / float(duration_s), float(duration_s)
        if span is not None:
            return count, None, float(span[1] - span[0])
        return count, None, float(duration_s) if duration_s else None
    try:
        count = int(frame_count) if frame_count is not None else None
    except (TypeError, ValueError):
        count = None
    try:
        duration = float(duration_s) if duration_s is not None else None
    except (TypeError, ValueError):
        duration = None
    if span is not None:
        duration = float(span[1] - span[0])
        if count is not None and _probe_field(probe, "duration_s"):
            total = float(_probe_field(probe, "duration_s"))
            full = int(frame_count or 0)
            if total > 0 and full > 0:
                count = max(0, round(full * (duration / total)))
    actual = None
    if count and duration and duration > 0:
        # n / duration matches CFR files when packet timestamps are missing.
        actual = count / duration
    return count, actual, duration


def is_auxiliary_feature_name(name: str) -> bool:
    """Return True when a feature or file stem looks like gaze / 2D image coordinates."""
    if not isinstance(name, str) or not name:
        return False
    lowered = name.lower()
    if name in _ORDINARY_FEATURES or lowered in _ORDINARY_FEATURES:
        return False
    if "3d" in lowered:
        return False
    if _SKIP_NAME_RE.search(name) and not _AUX_NAME_RE.search(name):
        return False
    return _AUX_NAME_RE.search(name) is not None


def _names_include_z(feature: Any) -> bool:
    if not isinstance(feature, dict):
        return False
    names = feature.get("names")
    if not isinstance(names, list):
        return False
    for raw in names:
        token = str(raw).lower()
        if token == "z" or token.endswith((".z", "_z")):
            return True
    return False


def _skip_aux_feature(name: str, feature: Any) -> bool:
    if "3d" in name.lower() or _names_include_z(feature):
        return True
    return bool(isinstance(feature, dict) and feature.get("dtype") in _VIDEO_DTYPES)


def _feature_looks_auxiliary(name: str, feature: Any) -> bool:
    if _skip_aux_feature(name, feature):
        return False
    if is_auxiliary_feature_name(name):
        return True
    if not isinstance(feature, dict):
        return False
    frame = feature.get("coordinate_frame") or feature.get("coords") or ""
    if isinstance(frame, str) and re.search(r"pixel|normali[sz]ed|image", frame, re.IGNORECASE):
        names = feature.get("names")
        if isinstance(names, list) and {"x", "y"} <= {str(n).lower() for n in names}:
            return name not in _ORDINARY_FEATURES
    return False


def _is_generic_trajectory_name(name: str) -> bool:
    if not isinstance(name, str) or not name:
        return False
    if re.search(r"gaze|pupil|pixel|coord|keypoint|landmark|look|2d", name, re.IGNORECASE):
        return False
    return _GENERIC_TRAJ_RE.search(name) is not None


def _columns_look_like_image_coords(names: Sequence[str], feature: Any = None) -> bool:
    lowered = {str(n).lower() for n in names}
    if {"x_px", "y_px"} <= lowered or {"u", "v"} <= lowered:
        return True
    if any(n.endswith("_px") or "pixel" in n or "gaze" in n for n in lowered):
        return True
    if isinstance(feature, dict):
        hint = _coord_mode_hint("", feature, names)
        if hint in {"pixel", "normalized"}:
            return True
    return False


def _column_numpy(column: Any) -> np.ndarray | None:
    try:
        arr = column
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        if pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type) or pa.types.is_large_list(
            arr.type
        ):
            values = arr.to_pylist()
            return np.asarray(values, dtype=np.float64)
        return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)
    except (TypeError, ValueError, pa.ArrowException):
        try:
            return np.asarray(column.to_pylist(), dtype=np.float64)
        except (TypeError, ValueError, AttributeError):
            return None


def _parquet_schema_names(path: Path, cache: dict[Path, list[str]] | None = None) -> list[str]:
    if cache is not None and path in cache:
        return cache[path]
    try:
        with pq.ParquetFile(path) as handle:
            names = list(handle.schema_arrow.names)
    except (OSError, ValueError, pa.ArrowException):
        names = []
    if cache is not None:
        cache[path] = names
    return names


def _read_table(
    path: Path,
    columns: list[str] | None = None,
    cache: dict[Path, pa.Table] | None = None,
) -> pa.Table | None:
    if cache is not None and path in cache and columns is None:
        return cache[path]
    try:
        if columns:
            with pq.ParquetFile(path) as handle:
                names = [c for c in columns if c in handle.schema_arrow.names]
                if not names:
                    table = handle.read()
                else:
                    table = handle.read(columns=names)
        else:
            table = pq.read_table(path)
    except (OSError, ValueError, pa.ArrowException):
        return None
    if cache is not None and columns is None:
        cache[path] = table
    return table


def _read_csv_table(path: Path) -> dict[str, np.ndarray] | None:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
            reader = csv.DictReader(handle, dialect=dialect)
            if not reader.fieldnames:
                return None
            cols: dict[str, list[Any]] = {name: [] for name in reader.fieldnames if name}
            for row in reader:
                for name, values in cols.items():
                    values.append(row.get(name))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    out: dict[str, np.ndarray] = {}
    for name, values in cols.items():
        try:
            out[name] = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError):
            continue
    return out or None


def _lower_name_map(names: Sequence[str]) -> dict[str, str]:
    lower: dict[str, str] = {}
    for raw in names:
        key = str(raw).lower()
        if key not in lower:
            lower[key] = str(raw)
    return lower


def _pick_xy(names: Sequence[str]) -> tuple[str, str] | None:
    lower = _lower_name_map(names)
    for x_name, y_name in _XY_PAIRS:
        if x_name in lower and y_name in lower:
            return lower[x_name], lower[y_name]
    return None


def _pick_timestamp(names: Sequence[str]) -> str | None:
    lower = _lower_name_map(names)
    for cand in _TS_NAMES:
        if cand in lower:
            return lower[cand]
    return None


def _paired_aux_prefixes(names: Sequence[str]) -> list[str]:
    lower = _lower_name_map(names)
    found: list[str] = []
    seen: set[str] = set()
    originals = [str(n) for n in names]
    for orig in originals:
        for x_suf, y_suf in (("_x", "_y"), (".x", ".y")):
            if not orig.lower().endswith(x_suf):
                continue
            prefix = orig[: -len(x_suf)]
            if not prefix or prefix in seen:
                continue
            y_key = (prefix + y_suf).lower()
            if y_key not in lower:
                continue
            if is_auxiliary_feature_name(prefix) or is_auxiliary_feature_name(orig):
                found.append(prefix)
                seen.add(prefix)
    return found


def _feature_xy_pair(names: Sequence[str], feature: str) -> tuple[str, str] | None:
    lower = _lower_name_map(names)
    candidates = [
        (f"{feature}.x", f"{feature}.y"),
        (f"{feature}_x", f"{feature}_y"),
    ]
    token = feature.split(".")[-1]
    if token and token != feature:
        candidates.extend(((f"{token}_x", f"{token}_y"), (f"{token}.x", f"{token}.y")))
    for x_name, y_name in candidates:
        if x_name.lower() in lower and y_name.lower() in lower:
            return lower[x_name.lower()], lower[y_name.lower()]
    return None


def _as_xy(values: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 0], arr[:, 1]
    return None


def _missing_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    missing = ~np.isfinite(x) | ~np.isfinite(y)
    missing |= (x == -1) & (y == -1)
    return missing


def _hint_from_text(text: str) -> str | None:
    lowered = text.lower()
    if re.search(r"normali[sz]ed", lowered):
        return "normalized"
    if re.search(r"pixel", lowered):
        return "pixel"
    return None


def _coord_mode_hint(feature_name: str, feature: Any, column_names: Sequence[str]) -> str | None:
    if isinstance(feature, dict):
        for key in ("coordinate_frame", "coords", "units", "unit"):
            raw = feature.get(key)
            texts: list[str] = []
            if isinstance(raw, str):
                texts.append(raw)
            elif isinstance(raw, list):
                texts.extend(str(item) for item in raw)
            for text in texts:
                hint = _hint_from_text(text)
                if hint:
                    return hint
        names = feature.get("names")
        if isinstance(names, list):
            joined = " ".join(str(n) for n in names)
            hint = _hint_from_text(joined)
            if hint:
                return hint
            lowered_names = {str(n).lower() for n in names}
            if {"x_px", "y_px"} <= lowered_names or any(n.endswith("_px") for n in lowered_names):
                return "pixel"
    hint = _hint_from_text(feature_name)
    if hint:
        return hint
    lowered_cols = {str(n).lower() for n in column_names}
    if {"x_px", "y_px"} <= lowered_cols or any(n.endswith("_px") for n in lowered_cols):
        return "pixel"
    return _hint_from_text(" ".join(str(n) for n in column_names))


def _coord_mode(
    x: np.ndarray, y: np.ndarray, valid: np.ndarray, hint: str | None = None
) -> str:
    if hint in {"normalized", "pixel"}:
        return hint
    if not np.any(valid):
        return "unknown"
    median = float(np.nanmedian(np.abs(np.concatenate([x[valid], y[valid]]))))
    return "normalized" if median <= NORM_COORD_LIMIT else "pixel"


def _rebase_timestamps(ts: np.ndarray, expected_duration: float | None) -> np.ndarray:
    finite = ts[np.isfinite(ts)]
    if finite.size == 0:
        return ts
    start = float(finite[0])
    span_hint = expected_duration if expected_duration and expected_duration > 0 else 0.0
    if start > 1e6 or (span_hint > 0 and start > max(span_hint * 5.0, 60.0)):
        return ts - float(np.nanmin(ts))
    return ts


def _check_trajectory_arrays(
    findings: Findings,
    *,
    feature: str,
    episode_index: int | None,
    timestamps: np.ndarray | None,
    x: np.ndarray | None,
    y: np.ndarray | None,
    expected_length: int | None,
    fps: float | None,
    image_hw: tuple[int, int] | None,
    source: str,
    check_timestamps: bool,
    coord_hint: str | None = None,
    check_bounds: bool = True,
    coverage_fps: float | None = None,
    expected_duration: float | None = None,
) -> None:
    where = {"feature": feature, "source": source}
    if episode_index is not None:
        where["episode_index"] = episode_index
    n = 0
    if timestamps is not None:
        n = len(timestamps)
    if x is not None:
        n = max(n, len(x))
    if n <= 0:
        findings.warn(
            "data",
            "TRAJECTORY_FRAME_MISSING",
            f"{_ep_prefix(episode_index)}{feature}: 轨迹为空（{source}）",
            detail={**where, "kind": "empty", "rows": 0},
        )
        return

    reported_head = False
    reported_tail = False
    if x is not None and y is not None and len(x) == len(y):
        missing = _missing_mask(x, y)
        if missing.size:
            head = 0
            while head < len(missing) and bool(missing[head]):
                head += 1
            tail = 0
            while tail < len(missing) - head and bool(missing[len(missing) - 1 - tail]):
                tail += 1
            if head:
                findings.warn(
                    "data",
                    "TRAJECTORY_FRAME_MISSING",
                    f"{_ep_prefix(episode_index)}{feature}: 开头缺失 {head} 帧",
                    detail={**where, "kind": "head", "count": head},
                )
                reported_head = True
            if tail:
                findings.warn(
                    "data",
                    "TRAJECTORY_FRAME_MISSING",
                    f"{_ep_prefix(episode_index)}{feature}: 结尾缺失 {tail} 帧",
                    detail={**where, "kind": "tail", "count": tail},
                )
                reported_tail = True
        valid = ~missing if missing.size else np.zeros(0, dtype=bool)
        if check_bounds and np.any(valid):
            mode = _coord_mode(x, y, valid, coord_hint)
            oob = np.zeros(len(x), dtype=bool)
            if mode == "normalized":
                oob = valid & (
                    (x < -NORM_BOUND_SLACK)
                    | (x > 1.0 + NORM_BOUND_SLACK)
                    | (y < -NORM_BOUND_SLACK)
                    | (y > 1.0 + NORM_BOUND_SLACK)
                )
            elif mode == "pixel" and image_hw is not None:
                height, width = image_hw
                oob = valid & (
                    (x < -PIXEL_BOUND_SLACK)
                    | (x > (width - 1) + PIXEL_BOUND_SLACK)
                    | (y < -PIXEL_BOUND_SLACK)
                    | (y > (height - 1) + PIXEL_BOUND_SLACK)
                )
            count = int(np.count_nonzero(oob))
            if count:
                findings.warn(
                    "data",
                    "TRAJECTORY_COORD_OUT_OF_BOUNDS",
                    f"{_ep_prefix(episode_index)}{feature}: {count} 个坐标越界（{mode}）",
                    detail={
                        **where,
                        "count": count,
                        "mode": mode,
                        "width": None if image_hw is None else image_hw[1],
                        "height": None if image_hw is None else image_hw[0],
                    },
                )

    rows = len(x) if x is not None else n
    if expected_length and expected_length > 0 and rows < expected_length:
        missing_rows = expected_length - rows
        # Timestamp coverage below decides head vs tail when times exist.
        if timestamps is None or not check_timestamps:
            findings.warn(
                "data",
                "TRAJECTORY_FRAME_MISSING",
                f"{_ep_prefix(episode_index)}{feature}: 轨迹行数 {rows} < 期望 {expected_length}",
                detail={**where, "kind": "short", "rows": rows, "expected": expected_length,
                        "missing": missing_rows},
            )

    gap_fps = fps
    cover_fps = coverage_fps or fps
    if not check_timestamps or timestamps is None:
        return
    if (gap_fps is None or gap_fps <= 0) and (cover_fps is None or cover_fps <= 0):
        return
    ts = np.asarray(timestamps, dtype=np.float64)
    duration = expected_duration
    if duration is None and expected_length and cover_fps and cover_fps > 0:
        duration = expected_length / cover_fps
    ts = _rebase_timestamps(ts, duration)
    finite = np.isfinite(ts)
    if ts.size == 0 or not bool(np.any(finite)):
        return
    ts_f = ts[finite]
    if gap_fps and gap_fps > 0 and ts_f.size >= 2:
        gap_limit = GAP_FRAMES / gap_fps
        dt = np.diff(ts_f)
        gaps = int(np.count_nonzero(dt > gap_limit))
        if gaps:
            findings.warn(
                "data",
                "TRAJECTORY_TIMESTAMP_GAP",
                f"{_ep_prefix(episode_index)}{feature}: {gaps} 处时间戳间隔超过 {GAP_FRAMES:g} 帧",
                detail={**where, "count": gaps, "max_gap_s": round(float(np.max(dt)), 6),
                        "limit_s": round(gap_limit, 6)},
            )
    if cover_fps is None or cover_fps <= 0:
        return
    cover_limit = GAP_FRAMES / cover_fps
    cover_step = 1.0 / cover_fps
    if not reported_head and float(ts_f[0]) > cover_limit:
        findings.warn(
            "data",
            "TRAJECTORY_FRAME_MISSING",
            f"{_ep_prefix(episode_index)}{feature}: 起始时间 {float(ts_f[0]):.4f}s，开头缺帧",
            detail={**where, "kind": "head", "start_s": round(float(ts_f[0]), 6)},
        )
    if duration and duration > 0 and not reported_tail:
        uncovered = duration - (float(ts_f[-1]) + cover_step)
        if uncovered > cover_limit:
            findings.warn(
                "data",
                "TRAJECTORY_FRAME_MISSING",
                f"{_ep_prefix(episode_index)}{feature}: 末尾约 {uncovered:.3f}s 无轨迹",
                detail={**where, "kind": "tail", "uncovered_s": round(uncovered, 6)},
            )


def _ep_prefix(episode_index: int | None) -> str:
    return f"Episode {episode_index} " if episode_index is not None else ""


def _column_as_1d(columns: Mapping[str, Any], name: str) -> np.ndarray | None:
    raw = columns[name]
    arr = raw if isinstance(raw, np.ndarray) else _column_numpy(raw)
    if arr is None:
        return None
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def _extract_xy_from_mapping(
    columns: Mapping[str, Any],
    feature: str | None = None,
    *,
    allow_bare_xy: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    names = list(columns)
    ts_name = _pick_timestamp(names)
    timestamps = None
    if ts_name is not None:
        raw = columns[ts_name]
        timestamps = raw if isinstance(raw, np.ndarray) else _column_numpy(raw)
    pair = _feature_xy_pair(names, feature) if feature else None
    if pair is None and allow_bare_xy:
        pair = _pick_xy(names)
    if pair:
        x = _column_as_1d(columns, pair[0])
        y = _column_as_1d(columns, pair[1])
        if x is not None and y is not None:
            return timestamps, x, y
    if feature and feature in columns:
        raw = columns[feature]
        xy = _as_xy(raw if isinstance(raw, np.ndarray) else _column_numpy(raw))
        if xy:
            return timestamps, xy[0], xy[1]
    return timestamps, None, None


def _table_columns(table: pa.Table) -> dict[str, Any]:
    return {name: table.column(name) for name in table.column_names}


def _iter_bounded(root: Path, *, want_audio: bool, want_sidecar: bool) -> tuple[list[Path], list[Path]]:
    audio: list[Path] = []
    sidecars: list[Path] = []
    seen = 0
    stack = [root]
    while stack and seen < MAX_DISCOVERY_ENTRIES:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if seen > MAX_DISCOVERY_ENTRIES:
                break
            try:
                name = entry.name
                if entry.is_dir():
                    if name in _SKIP_DIR_NAMES or name.startswith("."):
                        continue
                    rel_parts = entry.relative_to(root).parts
                    if "export" in rel_parts or "media" in rel_parts:
                        continue
                    # Stay near the dataset layout: data/, audio(s)/, gaze/, and top-level extras.
                    if (
                        current == root
                        or name in _AUDIO_DIR_NAMES
                        or name.lower() in _SIDECAR_DIR_NAMES
                        or rel_parts[0] in {
                            "data", "audio", "audios", "sound", "sounds",
                            "gaze", "gazes", "trajectory", "trajectories", "traj",
                        }
                    ):
                        stack.append(entry)
                    continue
                if not entry.is_file():
                    continue
            except OSError:
                continue
            suffix = entry.suffix.lower()
            if want_audio and suffix in AUDIO_EXTENSIONS:
                audio.append(entry)
            if want_sidecar and suffix in SIDECAR_EXTENSIONS and _is_sidecar_path(root, entry):
                sidecars.append(entry)
    audio.sort()
    sidecars.sort()
    return audio, sidecars


def _cap_discovered(root: Path, paths: list[Path], sampled: set[int], limit: int) -> list[Path]:
    """Keep files of sampled episodes (and unnumbered files) first when over the cap."""
    if len(paths) <= limit:
        return paths
    ranked = sorted(paths, key=lambda p: _episode_index_from_name(p, root) not in sampled | {None})
    return sorted(ranked[:limit])


def _relative_to_root(root: Path, path: Path) -> Path:
    if path.is_relative_to(root):
        return path.relative_to(root)
    try:
        return path.resolve().relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return Path(path.name)


def _is_sidecar_path(root: Path, path: Path) -> bool:
    rel = _relative_to_root(root, path)
    if any(part.lower() in _SIDECAR_DIR_NAMES for part in rel.parts[:-1]):
        return True
    return is_auxiliary_feature_name(path.stem) or is_auxiliary_feature_name(rel.as_posix())


def _episode_index_from_name(path: Path, root: Path) -> int | None:
    rel = _relative_to_root(root, path)
    match = _EPISODE_IN_NAME_RE.search(rel.as_posix())
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def parse_wav_header(path: Path) -> dict[str, Any]:
    """Parse a RIFF/WAVE header without decoding samples. Never raises."""
    result: dict[str, Any] = {
        "ok": False,
        "path": str(path),
        "format_tag": None,
        "channels": None,
        "sample_rate": None,
        "bits_per_sample": None,
        "block_align": None,
        "declared_data_bytes": None,
        "available_data_bytes": None,
        "declared_frames": None,
        "readable_frames": None,
        "duration_s": None,
        "truncated": False,
        "corrupt": False,
        "reason": None,
    }
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            header = handle.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                result.update(corrupt=True, reason="not_riff_wave")
                return result
            fmt: dict[str, int] | None = None
            data_declared: int | None = None
            data_available: int | None = None
            while handle.tell() + 8 <= size:
                chunk_hdr = handle.read(8)
                if len(chunk_hdr) < 8:
                    break
                chunk_id, chunk_len = struct.unpack("<4sI", chunk_hdr)
                payload_pos = handle.tell()
                if chunk_len < 0 or payload_pos > size:
                    result.update(corrupt=True, reason="invalid_chunk")
                    return result
                if chunk_id == b"fmt ":
                    payload = handle.read(min(chunk_len, 40))
                    parsed = _parse_fmt_chunk(payload)
                    if parsed is None:
                        result.update(corrupt=True, reason="invalid_fmt")
                        return result
                    fmt = parsed
                elif chunk_id == b"data":
                    data_declared = int(chunk_len)
                    data_available = max(0, size - payload_pos)
                    break
                next_pos = payload_pos + chunk_len + (chunk_len % 2)
                if next_pos < payload_pos:
                    result.update(corrupt=True, reason="invalid_chunk_length")
                    return result
                handle.seek(min(next_pos, size))
            if fmt is None:
                result.update(corrupt=True, reason="missing_fmt")
                return result
            if data_declared is None or data_available is None:
                result.update(corrupt=True, reason="missing_data")
                return result
            if data_declared == 0:
                result.update(corrupt=True, reason="empty_data")
                return result
            block = fmt["block_align"]
            rate = fmt["sample_rate"]
            if block <= 0 or rate <= 0 or fmt["channels"] <= 0:
                result.update(corrupt=True, reason="invalid_fmt_values")
                return result
            declared_frames = data_declared // block
            readable_bytes = min(data_declared, data_available)
            readable_frames = readable_bytes // block
            truncated = data_declared > data_available
            duration = readable_frames / rate if rate else None
            result.update(
                ok=not truncated and declared_frames > 0,
                format_tag=fmt["format_tag"],
                channels=fmt["channels"],
                sample_rate=rate,
                bits_per_sample=fmt["bits_per_sample"],
                block_align=block,
                declared_data_bytes=data_declared,
                available_data_bytes=data_available,
                declared_frames=declared_frames,
                readable_frames=readable_frames,
                duration_s=duration,
                truncated=truncated,
                corrupt=False,
                reason="truncated" if truncated else None,
            )
            return result
    except OSError as exc:
        result.update(corrupt=True, reason=f"unreadable:{exc}")
        return result


def _parse_fmt_chunk(payload: bytes) -> dict[str, int] | None:
    if len(payload) < 16:
        return None
    format_tag, channels, sample_rate, _byte_rate, block_align, bits = struct.unpack_from(
        "<HHIIHH", payload, 0
    )
    if format_tag == WAVE_FORMAT_EXTENSIBLE:
        if len(payload) < 40:
            return None
        subformat = struct.unpack_from("<H", payload, 24)[0]
        format_tag = subformat
    if (
        format_tag not in {WAVE_FORMAT_PCM, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_EXTENSIBLE}
        and block_align <= 0
    ):
        return None
    if block_align <= 0 and channels > 0 and bits > 0:
        block_align = channels * max(bits // 8, 1)
    return {
        "format_tag": int(format_tag),
        "channels": int(channels),
        "sample_rate": int(sample_rate),
        "block_align": int(block_align),
        "bits_per_sample": int(bits),
    }


def _probe_audio_pyav(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"ok": False, "duration_s": None, "reason": None}
    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.audio:
                info["reason"] = "no_audio_stream"
                return info
            stream = container.streams.audio[0]
            duration = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)
            info.update(ok=duration is not None and duration > 0, duration_s=duration)
            return info
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        info["reason"] = str(exc)
        return info


def _all_episodes_duration(episodes: list[dict[str, Any]], info: dict[str, Any]) -> float | None:
    fps = _parse_positive_fps(info.get("fps"))
    if not fps:
        return None
    total = 0.0
    found = False
    for rec in episodes:
        length = _episode_length(rec)
        if length:
            total += length / fps
            found = True
    return total if found else None


def _episode_video_duration(
    root: Path,
    info: dict[str, Any],
    rec: dict[str, Any],
    video_keys: list[str],
    chunks_size: int,
    probes: Mapping[Any, Any] | None,
    cache: dict[Path, Any],
    declared_fps: float | None,
) -> float | None:
    length = _episode_length(rec)
    fps = declared_fps or _parse_positive_fps(info.get("fps"))
    fallback = (length / fps) if fps and length else None
    for vk in video_keys:
        rel = _video_rel(info, rec, vk, chunks_size)
        if rel is None:
            continue
        path = _as_path(root, rel)
        if not _safe_is_file(path):
            continue
        probe = _ensure_probe(path, probes, cache)
        span = _span_of(rec, vk) if _is_v30(info, rec) else None
        _count, _fps, duration = _actual_fps_and_count(probe, span, fps)
        if duration and duration > 0:
            return duration
        if span is not None:
            return span[1] - span[0]
    return fallback


def _check_videos(
    findings: Findings,
    root: Path,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    sample_pos: list[int],
    video_probes: Mapping[Any, Any] | None,
    cache: dict[Path, Any],
) -> dict[str, Any]:
    video_keys = _video_keys(info)
    chunks_size = _chunks_size(info)
    checked = 0
    items: list[dict[str, Any]] = []
    if not video_keys or not sample_pos:
        return {"checked": 0, "items": items}
    for pos in sample_pos:
        rec = episodes[pos]
        try:
            ep_idx = int(rec["episode_index"])
        except (KeyError, TypeError, ValueError):
            continue
        expected_len = _episode_length(rec)
        for vk in video_keys:
            declared = _declared_video_fps(info, vk)
            rel = _video_rel(info, rec, vk, chunks_size)
            if rel is None:
                continue
            path = _as_path(root, rel)
            if not _safe_is_file(path):
                continue
            probe = _ensure_probe(path, video_probes, cache)
            if probe is None:
                findings.warn(
                    "video",
                    "VIDEO_REAL_FPS_UNREADABLE",
                    f"Episode {ep_idx} [{vk}]: 无法读取视频包时间戳",
                    detail={"episode_index": ep_idx, "camera": vk, "path": rel},
                )
                continue
            span = _span_of(rec, vk) if _is_v30(info, rec) else None
            count, actual_fps, duration = _actual_fps_and_count(probe, span, declared)
            checked += 1
            item = {
                "episode_index": ep_idx,
                "camera": vk,
                "path": rel,
                "frame_count": count,
                "actual_fps": None if actual_fps is None else round(float(actual_fps), 6),
                "declared_fps": declared,
                "duration_s": None if duration is None else round(float(duration), 6),
                "expected_length": expected_len,
            }
            items.append(item)
            info_fps = _parse_positive_fps(info.get("fps"))
            feature_fps = _feature_explicit_fps(info, vk)
            fps_flagged = False
            if declared is not None and actual_fps is not None and not _fps_close(
                float(actual_fps), declared
            ):
                findings.warn(
                    "video",
                    "VIDEO_REAL_FPS_MISMATCH",
                    f"Episode {ep_idx} [{vk}]: 由包时间戳得到的实际帧率 "
                    f"({actual_fps:.3f}) 与声明 fps ({declared:g}) 不一致",
                    detail={
                        "episode_index": ep_idx,
                        "camera": vk,
                        "actual_fps": round(float(actual_fps), 6),
                        "declared_fps": declared,
                        "frame_count": count,
                        "duration_s": item["duration_s"],
                    },
                )
                fps_flagged = True
            elif (
                actual_fps is not None
                and info_fps is not None
                and feature_fps is None
                and declared is not None
                and _fps_close(float(actual_fps), declared)
                and not _fps_close(float(actual_fps), info_fps)
            ):
                findings.warn(
                    "video",
                    "VIDEO_REAL_FPS_MISMATCH",
                    f"Episode {ep_idx} [{vk}]: 由包时间戳得到的实际帧率 "
                    f"({actual_fps:.3f}) 与 info.json fps ({info_fps:g}) 不一致",
                    detail={
                        "episode_index": ep_idx,
                        "camera": vk,
                        "actual_fps": round(float(actual_fps), 6),
                        "declared_fps": info_fps,
                        "video_fps": declared,
                        "frame_count": count,
                        "duration_s": item["duration_s"],
                    },
                )
                fps_flagged = True
            expected_count = expected_len or None
            scale_fps = declared or feature_fps
            if (
                expected_count
                and scale_fps
                and info_fps
                and not _fps_close(scale_fps, info_fps)
            ):
                expected_count = max(0, round(expected_count * scale_fps / info_fps))
            if (
                count is not None
                and expected_count
                and abs(int(count) - int(expected_count)) > FRAME_COUNT_SLACK
                and not (
                    fps_flagged
                    and expected_len
                    and abs(int(count) - int(expected_len)) <= FRAME_COUNT_SLACK
                )
            ):
                findings.warn(
                    "video",
                    "VIDEO_REAL_FRAME_COUNT_MISMATCH",
                    f"Episode {ep_idx} [{vk}]: 实际帧数 ({count}) 与 episode length "
                    f"({expected_count}) 不一致",
                    detail={
                        "episode_index": ep_idx,
                        "camera": vk,
                        "frame_count": count,
                        "expected": expected_count,
                        "declared_fps": declared,
                        "duration_s": item["duration_s"],
                    },
                )
    return {"checked": checked, "items": items}


def _episode_table_path(
    root: Path, info: dict[str, Any], rec: dict[str, Any], chunks_size: int
) -> Path | None:
    rel = _data_rel(info, rec, chunks_size)
    if rel is None:
        return None
    path = _as_path(root, rel)
    return path if _safe_is_file(path) else None


def _load_episode_table(
    root: Path,
    info: dict[str, Any],
    rec: dict[str, Any],
    chunks_size: int,
    episode_tables: Mapping[int, Any] | None,
    table_cache: dict[Path, pa.Table] | None = None,
) -> pa.Table | None:
    try:
        ep_idx = int(rec["episode_index"])
    except (KeyError, TypeError, ValueError):
        return None
    if episode_tables and ep_idx in episode_tables:
        table = episode_tables[ep_idx]
        return table if isinstance(table, pa.Table) else None
    path = _episode_table_path(root, info, rec, chunks_size)
    if path is None:
        return None
    table = _read_table(path, cache=table_cache)
    if table is None:
        return None
    if _is_v30(info, rec):
        try:
            start = int(rec["dataset_from_index"])
            end = int(rec["dataset_to_index"])
        except (KeyError, TypeError, ValueError):
            return table
        # Shared shards are indexed from the file start; convert using min from_index if needed.
        file_start = start
        # When the caller already sliced the table, keep it.
        if table.num_rows == max(0, end - start):
            return table
        # If this is the full shard, slice by global index minus the shard's first index.
        # We cannot know the shard offset without other episodes; use frame_index if present.
        if "index" in table.column_names:
            try:
                index = np.asarray(table.column("index").to_numpy(zero_copy_only=False))
                mask = (index >= start) & (index < end)
                if np.any(mask):
                    return table.filter(pa.array(mask))
            except (TypeError, ValueError, pa.ArrowException):
                pass
        if "episode_index" in table.column_names:
            try:
                epi = np.asarray(table.column("episode_index").to_numpy(zero_copy_only=False))
                mask = epi == ep_idx
                if np.any(mask):
                    return table.filter(pa.array(mask))
            except (TypeError, ValueError, pa.ArrowException):
                pass
        length = max(0, end - start)
        if 0 <= file_start and file_start + length <= table.num_rows and start == 0:
            return table.slice(0, length)
    return table


def _aux_features_in_info(info: dict[str, Any]) -> list[str]:
    features = info.get("features")
    if not isinstance(features, dict):
        return []
    names: list[str] = []
    for name, feat in features.items():
        if isinstance(name, str) and _feature_looks_auxiliary(name, feat):
            names.append(name)
    return names


def _episode_video_stats(
    root: Path,
    info: dict[str, Any],
    rec: dict[str, Any],
    video_keys: list[str],
    chunks_size: int,
    probes: Mapping[Any, Any] | None,
    cache: dict[Path, Any],
) -> tuple[float | None, float | None]:
    dataset_fps = _parse_positive_fps(info.get("fps"))
    for vk in video_keys:
        rel = _video_rel(info, rec, vk, chunks_size)
        if rel is None:
            continue
        path = _as_path(root, rel)
        if not _safe_is_file(path):
            continue
        probe = _ensure_probe(path, probes, cache)
        span = _span_of(rec, vk) if _is_v30(info, rec) else None
        declared = _declared_video_fps(info, vk) or dataset_fps
        _count, actual_fps, duration = _actual_fps_and_count(probe, span, declared)
        if (actual_fps and actual_fps > 0) or (duration and duration > 0):
            return actual_fps, duration
    length = _episode_length(rec)
    fallback = (length / dataset_fps) if dataset_fps and length else None
    return dataset_fps, fallback


def _sidecar_is_empty(path: Path) -> bool:
    try:
        if path.stat().st_size == 0:
            return True
    except OSError:
        return False
    return False


def _check_trajectories(
    findings: Findings,
    root: Path,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    sample_pos: list[int],
    episode_tables: Mapping[int, Any] | None,
    sidecars: list[Path],
    video_probes: Mapping[Any, Any] | None,
    probe_cache: dict[Path, Any],
    table_cache: dict[Path, pa.Table],
) -> dict[str, Any]:
    features = info.get("features") if isinstance(info.get("features"), dict) else {}
    aux_declared = _aux_features_in_info(info)
    chunks_size = _chunks_size(info)
    image_hw = _video_hw(info)
    global_fps = _parse_positive_fps(info.get("fps"))
    video_keys = _video_keys(info)
    checked: list[str] = []
    sampled_ids = set()
    rec_by_ep: dict[int, dict[str, Any]] = {}
    for rec in episodes:
        try:
            rec_by_ep[int(rec["episode_index"])] = rec
        except (KeyError, TypeError, ValueError):
            continue

    for pos in sample_pos:
        rec = episodes[pos]
        try:
            ep_idx = int(rec["episode_index"])
        except (KeyError, TypeError, ValueError):
            continue
        sampled_ids.add(ep_idx)
        expected_len = _episode_length(rec)
        table = _load_episode_table(
            root, info, rec, chunks_size, episode_tables, table_cache
        )
        columns = _table_columns(table) if table is not None else {}
        candidate_names = set(aux_declared)
        candidate_names.update(
            name for name in columns
            if is_auxiliary_feature_name(name) and not _skip_aux_feature(
                name, features.get(name) if isinstance(features, dict) else None
            )
        )
        for prefix in _paired_aux_prefixes(list(columns)):
            if any(
                prefix == existing or existing.endswith(("." + prefix, "_" + prefix))
                for existing in candidate_names
            ):
                continue
            candidate_names.add(prefix)
        video_fps, video_duration = _episode_video_stats(
            root, info, rec, video_keys, chunks_size, video_probes, probe_cache
        )
        episode_ts = None
        if "timestamp" in columns:
            raw_ts = columns["timestamp"]
            episode_ts = raw_ts if isinstance(raw_ts, np.ndarray) else _column_numpy(raw_ts)
        expected_duration = video_duration
        if expected_duration is None and expected_len and global_fps:
            expected_duration = expected_len / global_fps
        coverage_fps = global_fps or video_fps
        for name in sorted(candidate_names):
            feat = features.get(name) if isinstance(features, dict) else None
            if _skip_aux_feature(name, feat):
                continue
            # In-table rows share the episode clock; native feature fps applies to sidecars.
            gap_fps = coverage_fps or video_fps or global_fps
            _ts, x, y = _extract_xy_from_mapping(columns, name, allow_bare_xy=False)
            if x is None or y is None:
                continue
            timestamps = _ts if _ts is not None else episode_ts
            hint = _coord_mode_hint(name, feat, list(columns))
            generic = _is_generic_trajectory_name(name)
            check_bounds = (not generic) or _columns_look_like_image_coords(list(columns), feat)
            _check_trajectory_arrays(
                findings,
                feature=name,
                episode_index=ep_idx,
                timestamps=timestamps,
                x=x,
                y=y,
                expected_length=expected_len or (table.num_rows if table is not None else None),
                fps=gap_fps,
                image_hw=image_hw,
                source="parquet",
                check_timestamps=timestamps is not None,
                coord_hint=hint,
                check_bounds=check_bounds,
                coverage_fps=coverage_fps,
                expected_duration=expected_duration,
            )
            checked.append(f"{ep_idx}:{name}:parquet")

    n_episodes = len(rec_by_ep)
    for path in sidecars:
        ep_idx = _episode_index_from_name(path, root)
        if ep_idx is not None and sampled_ids and ep_idx not in sampled_ids:
            continue
        rec = rec_by_ep.get(ep_idx) if ep_idx is not None else None
        if rec is None and n_episodes == 1:
            only = next(iter(rec_by_ep))
            rec = rec_by_ep.get(only)
            ep_idx = only
        expected_len = _episode_length(rec) if rec else None
        feature = path.stem
        feat = features.get(feature) if isinstance(features, dict) else None
        if _skip_aux_feature(feature, feat):
            continue
        feature_fps = _parse_positive_fps(feat.get("fps")) if isinstance(feat, dict) else None
        video_fps = video_duration = None
        if rec is not None:
            video_fps, video_duration = _episode_video_stats(
                root, info, rec, video_keys, chunks_size, video_probes, probe_cache
            )
        gap_fps = feature_fps or video_fps or global_fps
        coverage_fps = global_fps or video_fps
        expected_duration = video_duration
        if expected_duration is None and expected_len and global_fps:
            expected_duration = expected_len / global_fps
        timestamps = x = y = None
        column_names: list[str] = []
        source = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
        if _sidecar_is_empty(path):
            findings.warn(
                "data",
                "TRAJECTORY_FRAME_MISSING",
                f"{_ep_prefix(ep_idx)}{feature}: 轨迹为空（{source}）",
                detail={"feature": feature, "source": source, "kind": "empty", "rows": 0,
                        **({"episode_index": ep_idx} if ep_idx is not None else {})},
            )
            checked.append(f"{ep_idx}:{feature}:sidecar")
            continue
        if path.suffix.lower() == ".parquet":
            table = _read_table(path, cache=table_cache)
            if table is None:
                findings.warn(
                    "data",
                    "TRAJECTORY_UNREADABLE",
                    f"无法读取轨迹文件: {path.name}",
                    detail={"path": str(path), "feature": feature},
                )
                continue
            column_names = list(table.column_names)
            if table.num_rows == 0:
                findings.warn(
                    "data",
                    "TRAJECTORY_FRAME_MISSING",
                    f"{_ep_prefix(ep_idx)}{feature}: 轨迹为空（{source}）",
                    detail={"feature": feature, "source": source, "kind": "empty", "rows": 0,
                            **({"episode_index": ep_idx} if ep_idx is not None else {})},
                )
                checked.append(f"{ep_idx}:{feature}:sidecar")
                continue
            timestamps, x, y = _extract_xy_from_mapping(
                _table_columns(table), feature, allow_bare_xy=True
            )
        else:
            mapping = _read_csv_table(path)
            if mapping is None:
                findings.warn(
                    "data",
                    "TRAJECTORY_UNREADABLE",
                    f"无法读取轨迹文件: {path.name}",
                    detail={"path": str(path), "feature": feature},
                )
                continue
            column_names = list(mapping)
            timestamps, x, y = _extract_xy_from_mapping(mapping, feature, allow_bare_xy=True)
            if not any(len(values) for values in mapping.values()):
                findings.warn(
                    "data",
                    "TRAJECTORY_FRAME_MISSING",
                    f"{_ep_prefix(ep_idx)}{feature}: 轨迹为空（{source}）",
                    detail={"feature": feature, "source": source, "kind": "empty", "rows": 0,
                            **({"episode_index": ep_idx} if ep_idx is not None else {})},
                )
                checked.append(f"{ep_idx}:{feature}:sidecar")
                continue
        if (x is None or y is None) and timestamps is None:
            continue
        generic = _is_generic_trajectory_name(feature) or _is_generic_trajectory_name(
            _relative_to_root(root, path).as_posix()
        )
        check_bounds = (not generic) or _columns_look_like_image_coords(column_names, feat)
        hint = _coord_mode_hint(feature, feat, column_names)
        _check_trajectory_arrays(
            findings,
            feature=feature,
            episode_index=ep_idx,
            timestamps=timestamps,
            x=x,
            y=y,
            expected_length=expected_len,
            fps=gap_fps,
            image_hw=image_hw,
            source=source,
            check_timestamps=timestamps is not None,
            coord_hint=hint,
            check_bounds=check_bounds and x is not None and y is not None,
            coverage_fps=coverage_fps,
            expected_duration=expected_duration,
        )
        checked.append(f"{ep_idx}:{feature}:sidecar")
    sidecar_features = {p.stem for p in sidecars}
    return {"checked": checked, "features": sorted(set(aux_declared) | sidecar_features)}


def _check_audio(
    findings: Findings,
    root: Path,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    sample_pos: list[int],
    audio_files: list[Path],
    video_probes: Mapping[Any, Any] | None,
    cache: dict[Path, Any],
    tolerance_s: float,
) -> dict[str, Any]:
    if not audio_files:
        return {"checked": 0, "files": []}
    video_keys = _video_keys(info)
    chunks_size = _chunks_size(info)
    fps = _parse_positive_fps(info.get("fps"))
    rec_by_ep: dict[int, dict[str, Any]] = {}
    for rec in episodes:
        try:
            rec_by_ep[int(rec["episode_index"])] = rec
        except (KeyError, TypeError, ValueError):
            continue
    sampled_recs = [episodes[p] for p in sample_pos] if sample_pos else episodes
    checked_files: list[dict[str, Any]] = []

    video_durations: dict[int, float] = {}
    for rec in sampled_recs:
        try:
            ep_idx = int(rec["episode_index"])
        except (KeyError, TypeError, ValueError):
            continue
        duration = _episode_video_duration(
            root, info, rec, video_keys, chunks_size, video_probes, cache, fps
        )
        if duration:
            video_durations[ep_idx] = duration

    for path in audio_files:
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
        suffix = path.suffix.lower()
        duration_s: float | None = None
        item: dict[str, Any] = {"path": rel}
        if suffix in WAV_EXTENSIONS:
            parsed = parse_wav_header(path)
            item.update({k: parsed[k] for k in (
                "declared_frames", "readable_frames", "sample_rate", "duration_s",
                "truncated", "corrupt", "reason", "format_tag",
            )})
            if parsed["corrupt"]:
                findings.warn(
                    "audio",
                    "AUDIO_WAV_CORRUPT",
                    f"WAV 文件损坏或无法解析: {rel}（{parsed['reason']}）",
                    detail={"path": rel, "reason": parsed["reason"]},
                )
                checked_files.append(item)
                continue
            if parsed["truncated"]:
                findings.warn(
                    "audio",
                    "AUDIO_WAV_TRUNCATED",
                    f"WAV 声明长度超过实际可读数据: {rel} "
                    f"（声明 {parsed['declared_frames']} 帧，可读 {parsed['readable_frames']} 帧）",
                    detail={
                        "path": rel,
                        "declared_frames": parsed["declared_frames"],
                        "readable_frames": parsed["readable_frames"],
                        "declared_data_bytes": parsed["declared_data_bytes"],
                        "available_data_bytes": parsed["available_data_bytes"],
                    },
                )
            duration_s = parsed.get("duration_s")
        else:
            probed = _probe_audio_pyav(path)
            item.update(probed)
            if not probed["ok"]:
                findings.warn(
                    "audio",
                    "AUDIO_UNREADABLE",
                    f"音频文件无法读取: {rel}",
                    detail={"path": rel, "reason": probed.get("reason")},
                )
                checked_files.append(item)
                continue
            duration_s = probed.get("duration_s")

        ep_idx = _episode_index_from_name(path, root)
        paired_duration = None
        pair_ep = None
        if ep_idx is not None and ep_idx in video_durations:
            paired_duration = video_durations[ep_idx]
            pair_ep = ep_idx
        elif ep_idx is not None and ep_idx in rec_by_ep:
            paired_duration = _episode_video_duration(
                root, info, rec_by_ep[ep_idx], video_keys, chunks_size, video_probes, cache, fps
            )
            pair_ep = ep_idx
        elif ep_idx is None and len(rec_by_ep) > 1:
            paired_duration = _all_episodes_duration(episodes, info)
        elif len(video_durations) == 1 or (
            video_durations and ep_idx is None and len(rec_by_ep) == 1
        ):
            pair_ep, paired_duration = next(iter(video_durations.items()))
        if (
            duration_s is not None
            and paired_duration is not None
            and abs(float(duration_s) - float(paired_duration)) > tolerance_s
        ):
            delta = abs(float(duration_s) - float(paired_duration))
            findings.warn(
                "audio",
                "AUDIO_VIDEO_DURATION_MISMATCH",
                f"音频时长 ({float(duration_s):.2f}s) 与视频时长 "
                f"({float(paired_duration):.2f}s) 相差 {delta:.2f}s，超过容差 {tolerance_s:g}s",
                detail={
                    "path": rel,
                    "episode_index": pair_ep,
                    "audio_duration_s": round(float(duration_s), 6),
                    "video_duration_s": round(float(paired_duration), 6),
                    "delta_s": round(delta, 6),
                    "tolerance_s": tolerance_s,
                },
            )
        item["paired_episode"] = pair_ep
        checked_files.append(item)
    return {"checked": len(checked_files), "files": checked_files}


def check_lerobot_integrity(
    dataset_dir: str | Path,
    info: dict[str, Any] | None = None,
    findings: Findings | None = None,
    *,
    episodes: list[dict[str, Any]] | None = None,
    sampled_episodes: Sequence[int] | None = None,
    sample_episodes: int = DEFAULT_SAMPLE_EPISODES,
    check_all_episodes: bool = False,
    video_probes: Mapping[Any, Any] | None = None,
    episode_tables: Mapping[int, Any] | None = None,
    audio_duration_tolerance_s: float = DEFAULT_AUDIO_DURATION_TOLERANCE_S,
) -> dict[str, Any] | None:
    """Run cheap read-only integrity checks and append WARN findings.

    Returns a JSON-serializable summary, or ``None`` when no video, auxiliary
    trajectory, or audio check applied. Malformed inputs never raise.
    """
    collector = findings if findings is not None else Findings()
    try:
        return _check_lerobot_integrity(
            dataset_dir,
            info,
            collector,
            findings_were_passed=findings is not None,
            episodes=episodes,
            sampled_episodes=sampled_episodes,
            sample_episodes=sample_episodes,
            check_all_episodes=check_all_episodes,
            video_probes=video_probes,
            episode_tables=episode_tables,
            audio_duration_tolerance_s=audio_duration_tolerance_s,
        )
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        struct.error,
        csv.Error,
        pa.ArrowException,
        av.error.FFmpegError,
    ):
        return None


def _check_lerobot_integrity(
    dataset_dir: str | Path,
    info: dict[str, Any] | None,
    collector: Findings,
    *,
    findings_were_passed: bool,
    episodes: list[dict[str, Any]] | None,
    sampled_episodes: Sequence[int] | None,
    sample_episodes: int,
    check_all_episodes: bool,
    video_probes: Mapping[Any, Any] | None,
    episode_tables: Mapping[int, Any] | None,
    audio_duration_tolerance_s: float,
) -> dict[str, Any] | None:
    try:
        root = Path(dataset_dir).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    try:
        if not root.is_dir():
            return None
    except OSError:
        return None

    loaded = _load_info(root, info)
    if loaded is None:
        loaded = {}
    records = episodes if episodes is not None else _load_episodes(root, loaded)
    if not isinstance(records, list):
        records = []

    sample_pos: list[int] = []
    if records:
        if sampled_episodes is not None:
            wanted = []
            for value in sampled_episodes:
                try:
                    wanted.append(int(value))
                except (TypeError, ValueError):
                    continue
            index_map = {}
            for i, rec in enumerate(records):
                try:
                    index_map[int(rec["episode_index"])] = i
                except (KeyError, TypeError, ValueError):
                    continue
            sample_pos = [index_map[ep] for ep in wanted if ep in index_map]
        else:
            sample_pos = select_sample_indices(len(records), sample_episodes, check_all_episodes)

    audio_files, sidecars = _iter_bounded(
        root, want_audio=True, want_sidecar=True
    )
    if len(audio_files) > MAX_AUDIO_FILES or len(sidecars) > MAX_SIDECAR_FILES:
        sampled = {int(records[pos]["episode_index"]) for pos in sample_pos}
        audio_files = _cap_discovered(root, audio_files, sampled, MAX_AUDIO_FILES)
        sidecars = _cap_discovered(root, sidecars, sampled, MAX_SIDECAR_FILES)
    video_keys = _video_keys(loaded)
    aux_declared = _aux_features_in_info(loaded)
    has_video = bool(video_keys) and bool(sample_pos)
    has_traj = bool(aux_declared) or bool(sidecars)
    schema_cache: dict[Path, list[str]] = {}
    table_cache: dict[Path, pa.Table] = {}
    # In-table undeclared gaze columns: read parquet schema only, once per shard.
    if not has_traj and sample_pos:
        chunks_size = _chunks_size(loaded)
        seen_paths: set[Path] = set()
        for pos in sample_pos:
            rec = records[pos]
            try:
                ep_idx = int(rec["episode_index"])
            except (KeyError, TypeError, ValueError):
                ep_idx = None
            names: list[str] = []
            if episode_tables and ep_idx is not None and ep_idx in episode_tables:
                table = episode_tables[ep_idx]
                if isinstance(table, pa.Table):
                    names = list(table.column_names)
            else:
                path = _episode_table_path(root, loaded, rec, chunks_size)
                if path is not None and path not in seen_paths:
                    seen_paths.add(path)
                    names = _parquet_schema_names(path, schema_cache)
                elif path is not None:
                    names = schema_cache.get(path, [])
            if any(is_auxiliary_feature_name(n) for n in names) or _paired_aux_prefixes(names):
                has_traj = True
                break
    has_audio = bool(audio_files)
    if not (has_video or has_traj or has_audio):
        return None

    before = len(collector)
    cache: dict[Path, Any] = {}
    probe_index = _index_probes(video_probes)
    try:
        tolerance = float(audio_duration_tolerance_s)
    except (TypeError, ValueError):
        tolerance = DEFAULT_AUDIO_DURATION_TOLERANCE_S
    video_summary = (
        _check_videos(collector, root, loaded, records, sample_pos, probe_index, cache)
        if has_video
        else {"checked": 0, "items": []}
    )
    traj_summary = (
        _check_trajectories(
            collector,
            root,
            loaded,
            records,
            sample_pos,
            episode_tables,
            sidecars,
            probe_index,
            cache,
            table_cache,
        )
        if has_traj
        else {"checked": [], "features": []}
    )
    audio_summary = (
        _check_audio(
            collector,
            root,
            loaded,
            records,
            sample_pos,
            audio_files,
            probe_index,
            cache,
            tolerance,
        )
        if has_audio
        else {"checked": 0, "files": []}
    )
    added = collector[before:]
    summary = {
        "videos_checked": video_summary["checked"],
        "videos": video_summary["items"],
        "trajectories_checked": traj_summary["checked"],
        "trajectory_features": traj_summary["features"],
        "audio_files_checked": audio_summary["checked"],
        "audio_files": [
            {k: v for k, v in item.items() if k != "files"} for item in audio_summary["files"]
        ],
        "findings_added": len(added),
        "finding_codes": [f.code for f in added],
    }
    if not findings_were_passed:
        summary["findings"] = [f.model_dump(mode="json") for f in collector]
    return summary


# Re-export for type checkers / inspect wiring; probe objects are accepted duck-typed.
__all__ = [
    "AUDIO_EXTENSIONS",
    "DEFAULT_AUDIO_DURATION_TOLERANCE_S",
    "FRAME_COUNT_SLACK",
    "GAP_FRAMES",
    "VideoProbeInfo",
    "check_lerobot_integrity",
    "is_auxiliary_feature_name",
    "parse_wav_header",
]
