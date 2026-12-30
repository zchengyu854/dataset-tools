"""Read-only LeRobot stereo pairing, boundary sync, calibration, and optional alignment.

These checks complement ``inspect.py`` and must not import it. Ordinary datasets
without a stereo pair return ``None`` and add no findings.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from dataset_tools.analysis.lerobot.integrity import (
    _actual_fps_and_count,
    _as_path,
    _chunks_size,
    _declared_video_fps,
    _ensure_probe,
    _index_probes,
    _is_v30,
    _load_episodes,
    _load_info,
    _probe_field,
    _safe_is_file,
    _slice_timestamps,
    _span_of,
    _video_rel,
)
from dataset_tools.analysis.stereo.calibration import RECTIFIER_REGISTRY, inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.double_sphere import camera_ds_error
from dataset_tools.analysis.stereo.models import CalibrationReport
from dataset_tools.analysis.stereo.rectify_core import (
    AlignmentThresholds,
    apply_crop,
    build_rectification,
    center_crop_box,
    evaluate_rectified_pair,
)
from dataset_tools.common.findings import Findings
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.convert.lerobot.convert_io import iter_jsonl
from dataset_tools.convert.lerobot.schema import video_feature_meta

DEFAULT_SAMPLE_EPISODES = 3
DEFAULT_MAX_BOUNDARY_DIFF_FRAMES = 2.0
MAX_CALIB_BYTES = 5 * 1024 * 1024
_CALIB_EXTS = frozenset({".yaml", ".yml", ".json"})
_SKIP_DIR_TOKENS = frozenset({
    "wrist", "hand", "gripper", "arm",
})
_PREFERRED_PAIR_TOKENS = frozenset({"stereo", "head", "headband", "front", "ego"})
_IGNORE_CALIB_NAMES = re.compile(
    r"(?:^source_params)|(?:^rectify_params)|(?:manifest)|(?:^rectify_metadata\.json$)",
    re.IGNORECASE,
)
_BOUNDARY_EPS = 1e-6
_LEFT_KEYS = ("left", "cam_left", "camera_left", "cam0")
_RIGHT_KEYS = ("right", "cam_right", "camera_right", "cam1")
_FLAT_LEFT_K = ("K1", "M1", "K_left", "camera_matrix_left", "camera_matrix_0")
_FLAT_RIGHT_K = ("K2", "M2", "K_right", "camera_matrix_right", "camera_matrix_1")
_CALIB_CANDIDATE_NAME = re.compile(
    r"camchain|stereo[_-]?calib|calib|calibration",
    re.IGNORECASE,
)
_NESTED_CALIB_KEYS = (
    "calibration",
    "camchain",
    "camera-camchain",
    "camera_imu-camchain-imucam",
    "calibrations",
    "ego_headband",
    "stereo",
    "cameras",
    "camera_imu",
)
_TS_COLUMNS = ("timestamp", "timestamp_s", "timestamps", "time_s", "time", "ts", "t")
_DISTORTION_SIZES = {
    ("pinhole", "none"): {0, 4, 5, 8, 12, 14},
    ("pinhole", "zero"): {0, 4, 5, 8, 12, 14},
    ("pinhole", "radtan"): {0, 4, 5, 8, 12, 14},
    ("pinhole", "rational_polynomial"): {8, 12, 14},
    ("fisheye", "equidistant"): {0, 4},
}
_ROT_ATOL = 1e-4
_IDENTITY_ATOL = 1e-3


def _tokens(key: str) -> list[str]:
    return [part for part in re.split(r"[._-]", key.lower()) if part]


def _is_depth_feature(key: str, feat: Mapping[str, Any]) -> bool:
    meta = video_feature_meta(dict(feat))
    if meta.get("video.is_depth_map") is True:
        return True
    return "depth" in _tokens(key)


def _skip_stereo_key(key: str, feat: Mapping[str, Any]) -> bool:
    if _is_depth_feature(key, feat):
        return True
    for token in _tokens(key):
        if token in _SKIP_DIR_TOKENS or token.startswith("outer"):
            return True
    return False


def _video_features(info: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    features = info.get("features")
    if not isinstance(features, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, feat in features.items():
        if isinstance(name, str) and isinstance(feat, dict) and feat.get("dtype") == "video":
            out[name] = feat
    return out


def _pair_kind(tokens: Sequence[str], key: str) -> str | None:
    has_stereo = "stereo" in tokens
    has_eye = "eye" in tokens
    if "left" in tokens and "right" not in tokens:
        return "left"
    if "right" in tokens and "left" not in tokens:
        return "right"
    if has_stereo or has_eye:
        if "l" in tokens and "r" not in tokens:
            return "left"
        if "r" in tokens and "l" not in tokens:
            return "right"
    if has_stereo:
        if "cam0" in tokens and "cam1" not in tokens:
            return "left"
        if "cam1" in tokens and "cam0" not in tokens:
            return "right"
    return None


def _counterpart_tokens(tokens: Sequence[str], side: str) -> tuple[str, ...] | None:
    swap = {
        "left": ("left", "right"),
        "right": ("right", "left"),
        "l": ("l", "r"),
        "r": ("r", "l"),
        "cam0": ("cam0", "cam1"),
        "cam1": ("cam1", "cam0"),
    }
    wanted = "left" if side == "left" else "right"
    for idx, token in enumerate(tokens):
        pair = swap.get(token)
        if pair is None:
            continue
        src, dst = pair
        if (wanted == "left" and src in {"left", "l", "cam0"}) or (
            wanted == "right" and src in {"right", "r", "cam1"}
        ):
            replaced = list(tokens)
            replaced[idx] = dst
            return tuple(replaced)
    return None


def find_stereo_pairs(info: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """Return ``(left_key, right_key)`` stereo pairs from LeRobot feature metadata."""
    if not isinstance(info, Mapping):
        return []
    videos = _video_features(info)
    usable: dict[str, tuple[str, ...]] = {}
    sides: dict[str, str] = {}
    for key, feat in videos.items():
        if _skip_stereo_key(key, feat):
            continue
        tokens = tuple(_tokens(key))
        side = _pair_kind(tokens, key)
        if side is None:
            continue
        usable[key] = tokens
        sides[key] = side

    pairs: list[tuple[str, str]] = []
    used: set[str] = set()
    left_keys = sorted(k for k, side in sides.items() if side == "left")
    for left in left_keys:
        if left in used:
            continue
        target = _counterpart_tokens(usable[left], "left")
        if target is None:
            continue
        match = None
        for right, tokens in usable.items():
            if sides.get(right) != "right" or right in used:
                continue
            if tokens == target:
                match = right
                break
        if match is None:
            continue
        used.add(left)
        used.add(match)
        pairs.append((left, match))

    def _rank(pair: tuple[str, str]) -> tuple[int, str, str]:
        blob = f"{pair[0]} {pair[1]}".lower()
        preferred = 0 if any(tok in blob for tok in _PREFERRED_PAIR_TOKENS) else 1
        return preferred, pair[0], pair[1]

    pairs.sort(key=_rank)
    return pairs


def _sample_positions(
    records: list[dict[str, Any]],
    sampled_episodes: Sequence[int] | None,
    sample_episodes: int,
    check_all_episodes: bool,
) -> list[int]:
    if not records:
        return []
    if sampled_episodes is not None:
        wanted: list[int] = []
        for value in sampled_episodes:
            try:
                wanted.append(int(value))
            except (TypeError, ValueError):
                continue
        index_map: dict[int, int] = {}
        for i, rec in enumerate(records):
            try:
                index_map[int(rec["episode_index"])] = i
            except (KeyError, TypeError, ValueError):
                continue
        return [index_map[ep] for ep in wanted if ep in index_map]
    try:
        count = int(sample_episodes)
    except (TypeError, ValueError):
        count = DEFAULT_SAMPLE_EPISODES
    return select_sample_indices(len(records), count, bool(check_all_episodes))


def _episode_index(rec: Mapping[str, Any]) -> int | None:
    try:
        return int(rec["episode_index"])
    except (KeyError, TypeError, ValueError):
        return None


def _real_fps(probe: Any, span: tuple[float, float] | None, declared: float | None) -> float | None:
    _count, actual, _duration = _actual_fps_and_count(probe, span, declared)
    if actual is not None and math.isfinite(actual) and actual > 0:
        return float(actual)
    if declared is not None and declared > 0:
        return float(declared)
    avg = _probe_field(probe, "avg_fps")
    try:
        value = float(avg)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _probe_timestamps(probe: Any, span: tuple[float, float] | None, fps: float | None) -> np.ndarray | None:
    timestamps = _probe_field(probe, "display_timestamps")
    sliced = _slice_timestamps(timestamps, span, fps)
    if sliced is None or sliced.size == 0:
        return None
    finite = sliced[np.isfinite(sliced)]
    return finite if finite.size else None


def _feature_parquet_path(root: Path, info: dict[str, Any], rec: dict[str, Any], feature: str) -> Path | None:
    chunks_size = _chunks_size(info)
    ep = _episode_index(rec)
    if ep is None:
        return None
    chunk = ep // max(chunks_size, 1)
    candidates = [
        root / "data" / f"chunk-{chunk:03d}" / f"episode_{ep:06d}" / f"{feature}.parquet",
    ]
    tpl = str(info.get("data_path") or "")
    if "{feature_key}" in tpl or "{feature}" in tpl:
        try:
            rel = tpl.format(
                episode_chunk=chunk,
                episode_index=ep,
                feature_key=feature,
                feature=feature,
                chunk_index=int(rec.get("data/chunk_index") or chunk),
                file_index=int(rec.get("data/file_index") or 0),
            )
            path = _as_path(root, rel)
            if path is not None:
                candidates.insert(0, path)
        except (KeyError, TypeError, ValueError, IndexError):
            pass
    for path in candidates:
        if _safe_is_file(path):
            return path
    try:
        matches = sorted(root.glob(f"data/chunk-*/episode_{ep:06d}/{feature}.parquet"))
    except OSError:
        matches = []
    for path in matches:
        if _safe_is_file(path):
            return path
    return None


def _read_timestamp_column(path: Path) -> np.ndarray | None:
    try:
        schema = pq.read_schema(path)
    except (OSError, ValueError, pa.ArrowException):
        return None
    names = list(schema.names)
    column = next((name for name in _TS_COLUMNS if name in names), None)
    if column is None:
        return None
    try:
        table = pq.read_table(path, columns=[column])
        values = table.column(0).to_numpy(zero_copy_only=False)
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except (OSError, ValueError, TypeError, pa.ArrowException):
        return None
    finite = arr[np.isfinite(arr)]
    return finite if finite.size else None


def _boundary_source_timestamps(
    root: Path,
    info: dict[str, Any],
    rec: dict[str, Any],
    feature: str,
    probe: Any,
    span: tuple[float, float] | None,
    fps: float | None,
) -> tuple[np.ndarray | None, str]:
    parquet = _feature_parquet_path(root, info, rec, feature)
    if parquet is not None:
        stamps = _read_timestamp_column(parquet)
        if stamps is not None:
            return stamps, "feature_parquet"
    stamps = _probe_timestamps(probe, span, fps)
    if stamps is not None:
        if span is not None:
            return stamps, "v30_span"
        return stamps, "packet_timestamps"
    return None, "unavailable"


def _frame_diffs(
    left_ts: np.ndarray,
    right_ts: np.ndarray,
    fps: float,
    *,
    left_origin: float = 0.0,
    right_origin: float = 0.0,
) -> tuple[float, float]:
    first = abs((float(left_ts[0]) - left_origin) - (float(right_ts[0]) - right_origin)) * fps
    last = abs((float(left_ts[-1]) - left_origin) - (float(right_ts[-1]) - right_origin)) * fps
    return first, last


def _is_ignored_calib_name(name: str) -> bool:
    return _IGNORE_CALIB_NAMES.search(name) is not None


def _looks_like_calib_candidate(path: Path) -> bool:
    return _CALIB_CANDIDATE_NAME.search(path.name) is not None


def _safe_file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _read_mapping_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _is_imu_only_mapping(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if _is_stereo_mapping(data):
        return False
    return "imu0" in data or "imu" in data


def _is_stereo_mapping(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if "cam0" in data and "cam1" in data:
        return True
    if any(isinstance(data.get(key), dict) for key in _LEFT_KEYS) and any(
        isinstance(data.get(key), dict) for key in _RIGHT_KEYS
    ):
        return True
    return any(key in data for key in _FLAT_LEFT_K) and any(key in data for key in _FLAT_RIGHT_K)


def _is_opencv_filestorage(path: Path) -> bool:
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:512]
    except OSError:
        return False
    return "%YAML" in head or "!!opencv-matrix" in head


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _camera_K(cam: Any) -> np.ndarray:
    raw = getattr(cam, "_raw_K", None)
    source = cam.K if raw is None else raw
    return np.asarray(source, dtype=np.float64).reshape(3, 3)


def _extract_stereo_mapping(data: Any, *, depth: int = 0) -> dict[str, Any] | None:
    if depth > 6 or not isinstance(data, dict):
        return None
    if _is_stereo_mapping(data):
        return data
    for key in _NESTED_CALIB_KEYS:
        if key in data:
            found = _extract_stereo_mapping(data[key], depth=depth + 1)
            if found is not None:
                return found
    for value in data.values():
        if isinstance(value, dict):
            found = _extract_stereo_mapping(value, depth=depth + 1)
            if found is not None:
                return found
    return None


def _declared_calib_paths(root: Path, info: dict[str, Any], pair: tuple[str, str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    features = info.get("features") if isinstance(info.get("features"), dict) else {}
    for key in pair:
        feat = features.get(key) if isinstance(features, dict) else None
        if not isinstance(feat, dict):
            continue
        raw = feat.get("calibration_path")
        if not isinstance(raw, str) or not raw.strip():
            continue
        path = _as_path(root, raw.strip())
        if path is None or path in seen:
            continue
        seen.add(path)
        paths.append(path)
    return paths


def _list_calib_dir(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    try:
        entries = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _CALIB_EXTS]
    except OSError:
        return []
    camchain = sorted(p for p in entries if "camchain" in p.name.lower())
    rest = sorted(p for p in entries if p not in camchain)
    return camchain + rest


def _root_calib_globs(root: Path) -> list[Path]:
    patterns = (
        "calib*.yaml", "calib*.yml", "calib*.json",
        "*camchain*.yaml", "*camchain*.yml", "*camchain*.json",
        "stereo_calib*",
    )
    found: list[Path] = []
    seen: set[Path] = set()
    for base in (root, root / "meta"):
        if not base.is_dir():
            continue
        for pattern in patterns:
            try:
                matches = sorted(base.glob(pattern))
            except OSError:
                continue
            for path in matches:
                if path.is_file() and path.suffix.lower() in _CALIB_EXTS and path not in seen:
                    seen.add(path)
                    found.append(path)
    return found


def _jsonl_rows(path: Path) -> list[dict[str, Any]] | None:
    rows: list[dict[str, Any]] = []
    try:
        for _lineno, raw in iter_jsonl(path):
            if isinstance(raw, dict):
                rows.append(raw)
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return rows


def _jsonl_mapping_for_episode(rows: list[dict[str, Any]], episode_index: int | None) -> dict[str, Any] | None:
    chosen: dict[str, Any] | None = None
    fallback: dict[str, Any] | None = None
    for row in rows:
        mapping = _extract_stereo_mapping(row)
        if mapping is None:
            continue
        raw_ep = row.get("episode_index")
        if raw_ep is None:
            if fallback is None:
                fallback = mapping
            continue
        try:
            ep = int(raw_ep)
        except (TypeError, ValueError):
            continue
        if episode_index is not None and ep == episode_index:
            chosen = mapping
            break
        if fallback is None:
            fallback = mapping
    return chosen or fallback


def _write_temp_calib(mapping: dict[str, Any]) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="lerobot_stereo_calib_", delete=False, encoding="utf-8"
    ) as handle:
        json.dump(mapping, handle)
        handle.flush()
        return Path(handle.name)


def _inspect_calib_path(path: Path) -> tuple[CalibrationReport | None, list[Any], str | None]:
    try:
        report, findings = inspect_calibration(path, AuditConfig())
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError, json.JSONDecodeError):
        return None, [], "标定文件解析失败"
    parse_fail = next((f for f in findings if getattr(f, "code", "") == "CALIB_PARSE_ERROR"), None)
    if report is None:
        message = parse_fail.message if parse_fail is not None else "标定文件解析失败"
        return None, findings, message
    return report, findings, None


def _rotation_error(report: CalibrationReport) -> str | None:
    if report.R is None:
        return "标定文件缺少左右目旋转矩阵 R"
    try:
        R = np.asarray(report.R, dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return "标定旋转矩阵 R 无法解析为 3x3"
    if not np.isfinite(R).all():
        return "标定旋转矩阵 R 含非有限值"
    det = float(np.linalg.det(R))
    if not (
        np.allclose(R.T @ R, np.eye(3), rtol=0, atol=_ROT_ATOL)
        and np.isclose(det, 1.0, rtol=0, atol=_ROT_ATOL)
    ):
        return f"外参 R 不是有效旋转矩阵（需满足 RᵀR≈I 且 det(R)≈+1，det(R)={det:.6g}）"
    return None


def _intrinsics_error(cam: Any) -> str | None:
    name = str(getattr(cam, "name", "camera"))
    model = str(getattr(cam, "camera_model", "") or "")
    distortion = str(getattr(cam, "distortion_model", "") or "")
    if model == "double_sphere":
        err = camera_ds_error(cam)
        if err is not None:
            return err
        try:
            K = _camera_K(cam)
        except (TypeError, ValueError):
            return f"{name} 的内参矩阵 K 无法解析"
        if not np.isfinite(K).all():
            return f"{name} 的内参或畸变系数含非有限值"
        return None
    sizes = _DISTORTION_SIZES.get((model, distortion))
    plugin = model.lower() in RECTIFIER_REGISTRY
    if sizes is None and not plugin:
        return f"不支持的相机模型 {model}+{distortion}（{name}）"
    D = list(getattr(cam, "D", []) or [])
    if sizes is not None and len(D) not in sizes:
        return f"{name} 的 {distortion} 畸变系数数量无效: {len(D)}"
    if sizes is not None and distortion in {"none", "zero"} and any(D):
        return f"{name} 声明为 {distortion} 畸变，但畸变系数非零"
    try:
        K = _camera_K(cam)
        d_arr = np.asarray(D, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return f"{name} 的内参或畸变系数无法解析"
    if not np.isfinite(K).all() or (d_arr.size and not np.isfinite(d_arr).all()):
        return f"{name} 的内参或畸变系数含非有限值"
    if K[0, 0] <= 0:
        return f"{name} 的焦距 fx 必须为正，收到 {K[0, 0]:g}"
    if K[1, 1] <= 0:
        return f"{name} 的焦距 fy 必须为正，收到 {K[1, 1]:g}"
    if K[0, 1] != 0:
        return f"{name} 的内参矩阵 K 含非零斜切系数 {K[0, 1]:g}"
    if K[1, 0] != 0 or K[2, 0] != 0 or K[2, 1] != 0 or K[2, 2] != 1:
        return f"{name} 的内参矩阵 K 形式无效"
    return None


def _validate_report(
    report: CalibrationReport, inspect_findings: Sequence[Any]
) -> list[tuple[str, str, dict[str, Any]]]:
    issues: list[tuple[str, str, dict[str, Any]]] = []
    codes = {getattr(item, "code", "") for item in inspect_findings}
    if report.left is None or report.right is None:
        issues.append((
            "LEROBOT_STEREO_CALIB_INTRINSICS",
            "标定文件缺少左右相机内参",
            {"reason": "missing_intrinsics"},
        ))
        return issues
    if report.left.camera_model != report.right.camera_model:
        issues.append((
            "LEROBOT_STEREO_CALIB_MODEL",
            "左右相机模型不一致",
            {"left": report.left.camera_model, "right": report.right.camera_model},
        ))
    if (report.left.width, report.left.height) != (report.right.width, report.right.height):
        issues.append((
            "LEROBOT_STEREO_CALIB_INTRINSICS",
            "左右目标定分辨率不同",
            {
                "left": [report.left.width, report.left.height],
                "right": [report.right.width, report.right.height],
            },
        ))
    for cam in (report.left, report.right):
        err = _intrinsics_error(cam)
        if err is None:
            continue
        code = (
            "LEROBOT_STEREO_CALIB_MODEL"
            if "不支持的相机模型" in err or "double_sphere" in err or "相机模型" in err
            else "LEROBOT_STEREO_CALIB_INTRINSICS"
        )
        issues.append((code, err, {"camera": cam.name}))
    if "CALIB_DOUBLE_SPHERE_INVALID" in codes:
        ds_msg = next(
            (f.message for f in inspect_findings if getattr(f, "code", "") == "CALIB_DOUBLE_SPHERE_INVALID"),
            "double_sphere 标定无效",
        )
        if not any(item[0] == "LEROBOT_STEREO_CALIB_MODEL" and "double_sphere" in item[1] for item in issues):
            issues.append(("LEROBOT_STEREO_CALIB_MODEL", ds_msg, {"reason": "double_sphere"}))
    backend = str(report.rectify_backend or "")
    plugin = backend.startswith("plugin:") or str(report.camera_model or "").lower() in RECTIFIER_REGISTRY
    if (
        not report.rectifiable
        and not plugin
        and report.camera_model not in {"pinhole", "fisheye", "double_sphere"}
    ):
        issues.append((
            "LEROBOT_STEREO_CALIB_MODEL",
            f"不支持的相机模型 {report.camera_model}/{report.distortion_model}",
            {"camera_model": report.camera_model, "distortion_model": report.distortion_model},
        ))
    rot_err = _rotation_error(report)
    if rot_err is not None:
        issues.append(("LEROBOT_STEREO_CALIB_ROTATION", rot_err, {"reason": "rotation"}))
    baseline = _finite_number(report.baseline_m)
    baseline_bad = (
        baseline is None
        or baseline <= 1e-5
        or "CALIB_ZERO_BASELINE" in codes
    )
    if baseline_bad:
        issues.append((
            "LEROBOT_STEREO_CALIB_BASELINE",
            "标定基线长度接近 0 或无效，无法构成有效双目立体几何",
            {"baseline_m": baseline},
        ))
    # Deduplicate identical code+message pairs.
    unique: list[tuple[str, str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for item in issues:
        key = (item[0], item[1])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _calib_is_valid(report: CalibrationReport | None, issues: Sequence[Any]) -> bool:
    return report is not None and not issues and bool(report.rectifiable)


def _calib_describes_raw(report: CalibrationReport) -> bool:
    if report.camera_model != "pinhole":
        return True
    if report.distortion_model not in {"none", "zero", "radtan"}:
        return True
    for cam in (report.left, report.right):
        if cam is None:
            return True
        if any(abs(float(v)) > 1e-9 for v in (cam.D or [])):
            return True
    if report.R is None:
        return True
    try:
        R = np.asarray(report.R, dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return True
    return not bool(np.allclose(R, np.eye(3), rtol=0, atol=_IDENTITY_ATOL))


def _pair_already_rectified(left_key: str, right_key: str) -> bool:
    return "rectified" in left_key.lower() or "rectified" in right_key.lower()


def _decode_first_frame(path: Path, start_s: float | None = None) -> np.ndarray | None:
    """Decode the first display frame, optionally at/after ``start_s``. Returns BGR."""
    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        tb = stream.time_base
        if start_s is not None and tb is not None and start_s > 0:
            try:
                container.seek(max(0, int(start_s / tb)), stream=stream, backward=True)
            except (av.error.FFmpegError, OSError, ValueError):
                pass
        for frame in container.decode(stream):
            if start_s is not None and frame.pts is not None and tb is not None:
                stamp = float(frame.pts * tb)
                if stamp + 1e-4 < start_s:
                    continue
            return frame.to_ndarray(format="bgr24")
    return None


def _as_thresholds(raw: Any) -> AlignmentThresholds:
    if isinstance(raw, AlignmentThresholds):
        return raw
    if isinstance(raw, Mapping):
        kwargs: dict[str, Any] = {}
        for key in ("min_matches", "min_cells", "p95_warn_px", "p95_fail_px"):
            if key in raw and raw[key] is not None:
                kwargs[key] = raw[key]
        try:
            return AlignmentThresholds(**kwargs)
        except (TypeError, ValueError):
            return AlignmentThresholds()
    return AlignmentThresholds()


def _rectify_image(image: np.ndarray, map1: np.ndarray, map2: np.ndarray) -> np.ndarray:
    return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)


def _prepare_eye(
    image: np.ndarray, calib_w: int, calib_h: int
) -> tuple[np.ndarray | None, str | None]:
    height, width = image.shape[:2]
    try:
        crop = center_crop_box(width, height, calib_w, calib_h)
    except ValueError as exc:
        return None, str(exc)
    return apply_crop(image, crop), None


def _alignment_for_episode(
    left_img: np.ndarray,
    right_img: np.ndarray,
    report: CalibrationReport,
    left_key: str,
    right_key: str,
    thresholds: AlignmentThresholds,
    maps_cache: dict[tuple[Any, ...], Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    if report.left is None:
        return None, "标定文件缺少左右相机内参"
    calib_w, calib_h = int(report.left.width), int(report.left.height)
    evaluate_direct = _pair_already_rectified(left_key, right_key) and _calib_describes_raw(report)
    if evaluate_direct:
        metrics = evaluate_rectified_pair(left_img, right_img, thresholds)
    else:
        left_c, err_l = _prepare_eye(left_img, calib_w, calib_h)
        right_c, err_r = _prepare_eye(right_img, calib_w, calib_h)
        if left_c is None or right_c is None:
            return None, err_l or err_r
        cache_key = (id(report), calib_w, calib_h)
        rect = maps_cache.get(cache_key) if maps_cache is not None else None
        if rect is None:
            try:
                rect = build_rectification(report, (calib_w, calib_h), alpha=0.0, compute_maps=True)
            except (ValueError, RuntimeError, cv2.error) as exc:
                return None, str(exc)
            if maps_cache is not None:
                maps_cache[cache_key] = rect
        if rect.maps is None:
            return None, "无法构建校正映射"
        m1l, m2l, m1r, m2r = rect.maps
        left_r = _rectify_image(left_c, m1l, m2l)
        right_r = _rectify_image(right_c, m1r, m2r)
        metrics = evaluate_rectified_pair(left_r, right_r, thresholds)
    payload = {
        "match_count": int(metrics.match_count),
        "grid_coverage": int(metrics.grid_coverage),
        "p95_dy": None if metrics.p95_dy is None else round(float(metrics.p95_dy), 6),
        "verdict": metrics.verdict,
        "direct": evaluate_direct,
    }
    return payload, None


def _try_load_candidate(
    path: Path, findings: Findings, *, required: bool
) -> tuple[CalibrationReport | None, list[tuple[str, str, dict[str, Any]]], str | None]:
    size = _safe_file_size(path)
    candidate = required or _looks_like_calib_candidate(path)
    if size is None or size <= 0 or size > MAX_CALIB_BYTES:
        if candidate:
            findings.warn(
                "calibration",
                "LEROBOT_STEREO_CALIB_UNREADABLE",
                f"标定文件无法读取: {path.name}",
                detail={"path": str(path.name)},
            )
            return None, [], str(path)
        return None, [], None
    if _is_ignored_calib_name(path.name):
        return None, [], None
    parsed: Any = None
    parse_error = False
    opencv = path.suffix.lower() in {".yaml", ".yml"} and _is_opencv_filestorage(path)
    if not opencv:
        try:
            parsed = _read_mapping_file(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError, TypeError, ValueError):
            parse_error = True
    if parse_error:
        if candidate:
            findings.warn(
                "calibration",
                "LEROBOT_STEREO_CALIB_UNREADABLE",
                f"标定文件无法解析: {path.name}",
                detail={"path": str(path.name)},
            )
            return None, [], str(path)
        return None, [], None
    if not opencv and _is_imu_only_mapping(parsed):
        return None, [], None
    mapping = None if opencv else (_extract_stereo_mapping(parsed) if isinstance(parsed, dict) else None)
    inspect_path = path
    temp_path: Path | None = None
    try:
        if mapping is not None and mapping is not parsed:
            temp_path = _write_temp_calib(mapping)
            inspect_path = temp_path
        elif mapping is None and not opencv and not candidate:
            return None, [], None
        report, inspect_findings, err = _inspect_calib_path(inspect_path)
        if report is None:
            if candidate:
                findings.warn(
                    "calibration",
                    "LEROBOT_STEREO_CALIB_UNREADABLE",
                    f"标定文件无法解析 ({path.name}): {err or '未知错误'}",
                    detail={"path": str(path.name)},
                )
                return None, [], str(path)
            return None, [], None
        issues = _validate_report(report, inspect_findings)
        return report, issues, str(path)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _discover_calibration(
    root: Path,
    info: dict[str, Any],
    pair: tuple[str, str],
    findings: Findings,
    episode_index: int | None,
) -> tuple[CalibrationReport | None, list[tuple[str, str, dict[str, Any]]], str | None, bool]:
    """Return report, validation issues, source path, and whether a candidate was seen."""
    declared = _declared_calib_paths(root, info, pair)
    for path in declared:
        if not _safe_is_file(path):
            findings.warn(
                "calibration",
                "LEROBOT_STEREO_CALIB_UNREADABLE",
                f"声明的标定文件不存在: {path.name}",
                detail={"path": str(path.name), "left": pair[0], "right": pair[1]},
            )
            return None, [], str(path), True
        report, issues, source = _try_load_candidate(path, findings, required=True)
        if report is not None or source is not None:
            return report, issues, source, True

    for directory in (root / "calibrations", root / "calibration"):
        for path in _list_calib_dir(directory):
            if _is_ignored_calib_name(path.name):
                continue
            report, issues, source = _try_load_candidate(
                path, findings, required=_looks_like_calib_candidate(path)
            )
            if report is not None:
                return report, issues, source, True
            if source is not None:
                return None, [], source, True

    jsonl = root / "meta" / "calibrations.jsonl"
    if _safe_is_file(jsonl):
        rows = _jsonl_rows(jsonl)
        if rows is None:
            findings.warn(
                "calibration",
                "LEROBOT_STEREO_CALIB_UNREADABLE",
                "meta/calibrations.jsonl 无法解析",
                detail={"path": "meta/calibrations.jsonl"},
            )
            return None, [], "meta/calibrations.jsonl", True
        mapping = _jsonl_mapping_for_episode(rows, episode_index)
        if mapping is not None:
            temp_path = _write_temp_calib(mapping)
            try:
                report, inspect_findings, _err = _inspect_calib_path(temp_path)
                if report is None:
                    findings.warn(
                        "calibration",
                        "LEROBOT_STEREO_CALIB_UNREADABLE",
                        "meta/calibrations.jsonl 中的标定无法解析",
                        detail={"path": "meta/calibrations.jsonl"},
                    )
                    return None, [], "meta/calibrations.jsonl", True
                issues = _validate_report(report, inspect_findings)
                return report, issues, "meta/calibrations.jsonl", True
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    for path in _root_calib_globs(root):
        report, issues, source = _try_load_candidate(path, findings, required=True)
        if report is not None:
            return report, issues, source, True
        if source is not None:
            return None, [], source, True
    return None, [], None, False


def _video_path(
    root: Path, info: dict[str, Any], rec: dict[str, Any], key: str
) -> Path | None:
    rel = _video_rel(info, rec, key, _chunks_size(info))
    if rel is None:
        return None
    path = _as_path(root, rel)
    return path if _safe_is_file(path) else None


def _display_path(root: Path, source: str | None) -> str | None:
    if not source:
        return source
    try:
        path = Path(source)
        if path.is_absolute():
            return str(path.resolve().relative_to(root))
    except (OSError, RuntimeError, ValueError):
        return source
    return source


def _calib_summary_dict(
    report: CalibrationReport | None,
    issues: Sequence[tuple[str, str, dict[str, Any]]],
    source: str | None,
    valid: bool,
) -> dict[str, Any]:
    return {
        "path": source,
        "valid": valid,
        "rectifiable": bool(valid and report.rectifiable) if report is not None else False,
        "camera_model": None if report is None else report.camera_model,
        "baseline_m": None if report is None else _finite_number(report.baseline_m),
        "issues": [item[0] for item in issues],
    }


def _packet_boundary_timestamps(
    probe: Any, span: tuple[float, float] | None, fps: float | None
) -> tuple[np.ndarray | None, str]:
    stamps = _probe_timestamps(probe, span, fps)
    if stamps is None:
        return None, "unavailable"
    if span is not None:
        return stamps, "v30_span"
    return stamps, "packet_timestamps"


def _probe_frame_count(probe: Any) -> int | None:
    raw = _probe_field(probe, "frame_count")
    try:
        count = int(raw)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def _emit_calib_issues(
    findings: Findings,
    issues: Sequence[tuple[str, str, dict[str, Any]]],
    source: str | None,
    pair: tuple[str, str],
) -> None:
    for code, message, detail in issues:
        findings.warn(
            "calibration",
            code,
            message,
            detail={"path": source, "left": pair[0], "right": pair[1], **detail},
        )


def check_lerobot_stereo(
    dataset_dir: str | Path,
    info: dict[str, Any] | None = None,
    findings: Findings | None = None,
    *,
    episodes: list[dict[str, Any]] | None = None,
    sampled_episodes: Sequence[int] | None = None,
    sample_episodes: int = DEFAULT_SAMPLE_EPISODES,
    check_all_episodes: bool = False,
    video_probes: Mapping[Any, Any] | None = None,
    decode_media: bool = False,
    max_boundary_diff_frames: float = DEFAULT_MAX_BOUNDARY_DIFF_FRAMES,
    alignment_thresholds: Any = None,
) -> dict[str, Any] | None:
    """Run read-only stereo consistency checks and append WARN findings.

    Returns ``None`` when the dataset has no stereo pair. Malformed inputs never raise.
    """
    collector = findings if findings is not None else Findings()
    before = len(collector)
    try:
        return _check_lerobot_stereo(
            dataset_dir,
            info,
            collector,
            findings_were_passed=findings is not None,
            episodes=episodes,
            sampled_episodes=sampled_episodes,
            sample_episodes=sample_episodes,
            check_all_episodes=check_all_episodes,
            video_probes=video_probes,
            decode_media=decode_media,
            max_boundary_diff_frames=max_boundary_diff_frames,
            alignment_thresholds=alignment_thresholds,
        )
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        pa.ArrowException,
        av.error.FFmpegError,
        cv2.error,
        yaml.YAMLError,
        json.JSONDecodeError,
    ):
        added = collector[before:]
        if not added:
            return None
        summary = {
            "pairs": [],
            "episodes_checked": [],
            "calibration": None,
            "boundary": [],
            "alignment": [],
            "decode_media": bool(decode_media),
            "max_boundary_diff_frames": DEFAULT_MAX_BOUNDARY_DIFF_FRAMES,
            "findings_added": len(added),
            "finding_codes": [item.code for item in added],
        }
        if findings is None:
            summary["findings"] = [item.model_dump(mode="json") for item in collector]
        return summary


def _check_lerobot_stereo(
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
    decode_media: bool,
    max_boundary_diff_frames: float,
    alignment_thresholds: Any,
) -> dict[str, Any] | None:
    loaded_info = info if isinstance(info, dict) else None
    if loaded_info is not None:
        pairs = find_stereo_pairs(loaded_info)
        if not pairs:
            return None

    try:
        root = Path(dataset_dir).resolve()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    try:
        if not root.is_dir():
            return None
    except OSError:
        return None

    if loaded_info is None:
        loaded_info = _load_info(root, None)
        if loaded_info is None:
            loaded_info = {}
        pairs = find_stereo_pairs(loaded_info)
        if not pairs:
            return None

    try:
        threshold = float(max_boundary_diff_frames)
    except (TypeError, ValueError):
        threshold = DEFAULT_MAX_BOUNDARY_DIFF_FRAMES
    if not math.isfinite(threshold) or threshold < 0:
        threshold = DEFAULT_MAX_BOUNDARY_DIFF_FRAMES
    thresholds = _as_thresholds(alignment_thresholds)

    records = episodes if isinstance(episodes, list) else _load_episodes(root, loaded_info)
    if not isinstance(records, list):
        records = []
    sample_pos = _sample_positions(records, sampled_episodes, sample_episodes, check_all_episodes)

    before = len(collector)
    probe_index = _index_probes(video_probes)
    cache: dict[Path, Any] = {}
    pair_summaries: list[dict[str, Any]] = []
    boundary_items: list[dict[str, Any]] = []
    alignment_items: list[dict[str, Any]] = []
    calib_summary: dict[str, Any] | None = None
    emitted_calib: set[tuple] = set()
    maps_cache: dict[tuple[Any, ...], Any] = {}

    for pair in pairs:
        left_key, right_key = pair
        pair_calib: dict[str, Any] | None = None
        report: CalibrationReport | None = None
        issues: list[tuple[str, str, dict[str, Any]]] = []
        source: str | None = None
        seen_candidate = False

        episode_indices = []
        for pos in sample_pos:
            ep = _episode_index(records[pos])
            if ep is not None:
                episode_indices.append(ep)
        discover_eps = episode_indices or [None]

        report, issues, source, seen_candidate = _discover_calibration(
            root, loaded_info, pair, collector, discover_eps[0]
        )
        source = _display_path(root, source)
        valid = _calib_is_valid(report, issues)
        jsonl_source = source == "meta/calibrations.jsonl"
        if issues and (not jsonl_source or not sample_pos):
            key = (pair[0], source or "", tuple(item[0] for item in issues))
            if key not in emitted_calib:
                _emit_calib_issues(collector, issues, source, pair)
                emitted_calib.add(key)
        if report is not None or seen_candidate:
            pair_calib = _calib_summary_dict(report, issues, source, valid)
            calib_summary = pair_calib

        for pos in sample_pos:
            rec = records[pos]
            ep_idx = _episode_index(rec)
            if ep_idx is None:
                continue
            if jsonl_source and report is not None:
                report, issues, source, seen_candidate = _discover_calibration(
                    root, loaded_info, pair, collector, ep_idx
                )
                source = _display_path(root, source)
                valid = _calib_is_valid(report, issues)
                if issues:
                    key = (pair[0], source or "", tuple(item[0] for item in issues), ep_idx)
                    if key not in emitted_calib:
                        _emit_calib_issues(collector, issues, source, pair)
                        emitted_calib.add(key)
                if report is not None or seen_candidate:
                    pair_calib = _calib_summary_dict(report, issues, source, valid)
                    calib_summary = pair_calib
            left_path = _video_path(root, loaded_info, rec, left_key)
            right_path = _video_path(root, loaded_info, rec, right_key)
            left_probe = _ensure_probe(left_path, probe_index, cache) if left_path else None
            right_probe = _ensure_probe(right_path, probe_index, cache) if right_path else None
            left_span = _span_of(rec, left_key) if _is_v30(loaded_info, rec) else None
            right_span = _span_of(rec, right_key) if _is_v30(loaded_info, rec) else None
            left_decl = _declared_video_fps(loaded_info, left_key)
            right_decl = _declared_video_fps(loaded_info, right_key)
            left_fps = _real_fps(left_probe, left_span, left_decl) if left_probe is not None else left_decl
            right_fps = _real_fps(right_probe, right_span, right_decl) if right_probe is not None else right_decl
            fps_vals = [v for v in (left_fps, right_fps) if v is not None and v > 0]
            fps = float(sum(fps_vals) / len(fps_vals)) if fps_vals else None

            left_ts, left_src = _boundary_source_timestamps(
                root, loaded_info, rec, left_key, left_probe, left_span, left_fps
            )
            right_ts, right_src = _boundary_source_timestamps(
                root, loaded_info, rec, right_key, right_probe, right_span, right_fps
            )
            if left_src != right_src:
                left_ts, left_src = _packet_boundary_timestamps(left_probe, left_span, left_fps)
                right_ts, right_src = _packet_boundary_timestamps(right_probe, right_span, right_fps)
            source_name = left_src if left_src == right_src else f"{left_src}+{right_src}"
            left_count = int(left_ts.size) if left_ts is not None else _probe_frame_count(left_probe)
            right_count = int(right_ts.size) if right_ts is not None else _probe_frame_count(right_probe)
            item: dict[str, Any] = {
                "episode_index": ep_idx,
                "left": left_key,
                "right": right_key,
                "source": source_name,
                "fps": None if fps is None else round(fps, 6),
                "left_frames": left_count,
                "right_frames": right_count,
                "first_diff_frames": None,
                "last_diff_frames": None,
            }
            if left_ts is not None and right_ts is not None and fps is not None:
                left_origin = 0.0
                right_origin = 0.0
                # v3.0 shared files: compare relative start / span, not absolute file offsets.
                if (
                    left_src != "feature_parquet"
                    and _is_v30(loaded_info, rec)
                    and left_span is not None
                    and right_span is not None
                ):
                    left_origin = float(left_span[0])
                    right_origin = float(right_span[0])
                first_diff, last_diff = _frame_diffs(
                    left_ts, right_ts, fps, left_origin=left_origin, right_origin=right_origin
                )
                item["first_diff_frames"] = round(first_diff, 6)
                item["last_diff_frames"] = round(last_diff, 6)
                if first_diff > threshold + _BOUNDARY_EPS or last_diff > threshold + _BOUNDARY_EPS:
                    collector.warn(
                        "video",
                        "LEROBOT_STEREO_BOUNDARY_MISMATCH",
                        f"Episode {ep_idx} [{left_key}|{right_key}]: 左右目边界时间差 "
                        f"首帧 {first_diff:.2f} 帧 / 末帧 {last_diff:.2f} 帧，超过 {threshold:g} 帧",
                        detail={
                            "episode_index": ep_idx,
                            "left": left_key,
                            "right": right_key,
                            "first_diff_frames": item["first_diff_frames"],
                            "last_diff_frames": item["last_diff_frames"],
                            "threshold_frames": threshold,
                            "source": source_name,
                            "fps": item["fps"],
                        },
                    )
            elif (
                not _is_v30(loaded_info, rec)
                and left_count is not None
                and right_count is not None
                and abs(left_count - right_count) > threshold + _BOUNDARY_EPS
            ):
                diff = abs(left_count - right_count)
                item["last_diff_frames"] = float(diff)
                collector.warn(
                    "video",
                    "LEROBOT_STEREO_BOUNDARY_MISMATCH",
                    f"Episode {ep_idx} [{left_key}|{right_key}]: 左右目帧数相差 {diff}，超过 {threshold:g} 帧",
                    detail={
                        "episode_index": ep_idx,
                        "left": left_key,
                        "right": right_key,
                        "left_frames": left_count,
                        "right_frames": right_count,
                        "threshold_frames": threshold,
                        "source": source_name,
                    },
                )
            boundary_items.append(item)

            if not decode_media or not valid or report is None or left_path is None or right_path is None:
                continue
            start_l = float(left_span[0]) if left_span is not None else None
            start_r = float(right_span[0]) if right_span is not None else None
            try:
                left_img = _decode_first_frame(left_path, start_l)
                right_img = _decode_first_frame(right_path, start_r)
            except (OSError, ValueError, av.error.FFmpegError):
                left_img = None
                right_img = None
            if left_img is None or right_img is None:
                alignment_items.append({
                    "episode_index": ep_idx,
                    "left": left_key,
                    "right": right_key,
                    "grid_coverage": None,
                    "p95_dy": None,
                    "verdict": None,
                    "error": "decode_failed",
                })
                continue
            payload, error = _alignment_for_episode(
                left_img, right_img, report, left_key, right_key, thresholds, maps_cache
            )
            if error is not None:
                if "小于标定" in error:
                    collector.warn(
                        "video",
                        "LEROBOT_STEREO_FRAME_TOO_SMALL",
                        f"Episode {ep_idx} [{left_key}|{right_key}]: {error}",
                        detail={
                            "episode_index": ep_idx,
                            "left": left_key,
                            "right": right_key,
                            "reason": error,
                        },
                    )
                alignment_items.append({
                    "episode_index": ep_idx,
                    "left": left_key,
                    "right": right_key,
                    "grid_coverage": None,
                    "p95_dy": None,
                    "verdict": None,
                    "error": error,
                })
                continue
            assert payload is not None
            alignment_items.append({
                "episode_index": ep_idx,
                "left": left_key,
                "right": right_key,
                **payload,
            })
            if payload["verdict"] in {"warn", "fail"}:
                kind = "错位失败" if payload["verdict"] == "fail" else "错位告警"
                p95 = payload["p95_dy"]
                p95_txt = "n/a" if p95 is None else f"{float(p95):.1f}"
                collector.warn(
                    "video",
                    "LEROBOT_STEREO_ALIGNMENT",
                    f"Episode {ep_idx} [{left_key}|{right_key}]: {kind} "
                    f"(P95 垂直误差 {p95_txt} px, 4x3 网格覆盖 {payload['grid_coverage']}/12)",
                    detail={
                        "episode_index": ep_idx,
                        "left": left_key,
                        "right": right_key,
                        "verdict": payload["verdict"],
                        "p95_dy": payload["p95_dy"],
                        "grid_coverage": payload["grid_coverage"],
                        "match_count": payload["match_count"],
                    },
                )

        pair_summaries.append({
            "left": left_key,
            "right": right_key,
            "calibration": pair_calib,
        })

    added = collector[before:]
    summary: dict[str, Any] = {
        "pairs": [{"left": p["left"], "right": p["right"]} for p in pair_summaries],
        "episodes_checked": [
            ep for ep in (_episode_index(records[pos]) for pos in sample_pos) if ep is not None
        ],
        "calibration": calib_summary,
        "boundary": boundary_items,
        "alignment": alignment_items,
        "decode_media": bool(decode_media),
        "max_boundary_diff_frames": threshold,
        "findings_added": len(added),
        "finding_codes": [item.code for item in added],
    }
    if not findings_were_passed:
        summary["findings"] = [item.model_dump(mode="json") for item in collector]
    return summary


__all__ = [
    "DEFAULT_MAX_BOUNDARY_DIFF_FRAMES",
    "check_lerobot_stereo",
    "find_stereo_pairs",
]
