"""Objective dataset-shape classification and Stage 2 command recommendations."""

from __future__ import annotations

import json
import math
import re
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

import orjson

from dataset_tools.discovery import (
    _LEFT_PATTERNS,
    _RIGHT_PATTERNS,
    _SBS_HINTS,
    _TB_HINTS,
    _match_eye_score,
)
from dataset_tools.inspect.models import (
    CATEGORY_LABELS,
    CalibrationSummaryInfo,
    CategorySummary,
    DatasetShapeHint,
    ImageGroupReport,
    InspectAnomaly,
    LeRobotFeatureSpec,
    LeRobotMetaSummary,
    ModalityCategory,
    VideoGroupReport,
)
from dataset_tools.inspect.probes import STRUCTURED_FULL_PARSE_MAX_BYTES
from dataset_tools.inspect.scanner import ScannedFile, ScanResult

_UNSET = object()
_LEROBOT_HEAD_READ_BYTES = 64 * 1024
_CODEBASE_VERSION_RE = re.compile(r'"codebase_version"\s*:\s*"([^"]+)"')
_SINGLE_CATEGORY_NAMES: dict[ModalityCategory, str] = {
    ModalityCategory.VIDEO: "视频数据集",
    ModalityCategory.IMAGE: "图像数据集",
    ModalityCategory.TABULAR: "表格 / 列式数据集",
    ModalityCategory.STRUCTURED: "结构化数据 / 配置集合",
    ModalityCategory.NUMPY: "NumPy 数值数组数据集",
    ModalityCategory.CALIBRATION: "相机标定文件集合",
    ModalityCategory.TIMESTAMPS: "时间戳文件集合",
    ModalityCategory.TEXT: "纯文本文档集合",
}


def _safe_opt_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    return None


def _safe_opt_float(val: Any) -> float | None:
    if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def _normalize_feature_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, list):
        return [str(x) for x in raw_names]
    if isinstance(raw_names, dict):
        return [
            f"{k}:{item}" if isinstance(v, list) else f"{k}:{v}"
            for k, v in raw_names.items()
            for item in (v if isinstance(v, list) else [v])
        ]
    return []


def _record_anomaly_once(anomalies: list[InspectAnomaly], path: str, message: str) -> None:
    if not any(a.code == "UNREADABLE_FILE" and a.path == path and a.message == message for a in anomalies):
        anomalies.append(InspectAnomaly(code="UNREADABLE_FILE", path=path, message=message))


def _parse_lerobot_feature(
    fname: Any, fspec: Any, rel_path: str, anomalies: list[InspectAnomaly]
) -> LeRobotFeatureSpec | None:
    if not isinstance(fspec, dict):
        _record_anomaly_once(anomalies, rel_path, f"LeRobot 特征 '{fname}' 定义非法（非对象）")
        return None
    shape_raw = fspec.get("shape")
    shape: list[int] = []
    if isinstance(shape_raw, list):
        parsed_dims = [_safe_opt_int(x) for x in shape_raw]
        if any(d is None for d in parsed_dims):
            _record_anomaly_once(anomalies, rel_path, f"LeRobot 特征 '{fname}' 的 shape 包含非法维度: {shape_raw!r}")
        else:
            shape = [d for d in parsed_dims if d is not None]
    elif shape_raw is not None:
        _record_anomaly_once(anomalies, rel_path, f"LeRobot 特征 '{fname}' 的 shape 类型非法: {type(shape_raw).__name__}")

    raw_dtype = fspec.get("dtype")
    return LeRobotFeatureSpec(
        name=str(fname),
        dtype=raw_dtype if isinstance(raw_dtype, str) else "unknown",
        shape=shape,
        names=_normalize_feature_names(fspec.get("names")),
        video_info=fspec.get("info") if isinstance(fspec.get("info"), dict) else {},
    )


def _parse_lerobot_meta_summary(
    info_file: ScannedFile, *, anomalies: list[InspectAnomaly], preloaded: Any = _UNSET
) -> tuple[LeRobotMetaSummary | None, list[str]]:
    rel_path = info_file.relative_path
    notes: list[str] = []

    if preloaded is not _UNSET:
        data = preloaded
    elif info_file.size_bytes > STRUCTURED_FULL_PARSE_MAX_BYTES:
        try:
            with info_file.abs_path.open("rb") as f:
                head = f.read(_LEROBOT_HEAD_READ_BYTES).decode("utf-8", errors="replace")
        except OSError as exc:
            _record_anomaly_once(anomalies, rel_path, f"读取 LeRobot 元数据失败: {exc}")
            return None, notes
        m = _CODEBASE_VERSION_RE.search(head)
        if not m:
            return None, notes
        notes.append("meta/info.json 超过 2 MB 解析上限，已降级仅识别版本")
        return LeRobotMetaSummary(info_path=rel_path, codebase_version=m.group(1), features=[]), notes
    else:
        try:
            raw = info_file.abs_path.read_bytes()
            try:
                data = orjson.loads(raw)
            except orjson.JSONDecodeError:
                data = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, orjson.JSONDecodeError, json.JSONDecodeError) as exc:
            if not any(a.code == "UNREADABLE_FILE" and a.path == rel_path for a in anomalies):
                anomalies.append(InspectAnomaly(code="UNREADABLE_FILE", path=rel_path, message=f"LeRobot 元数据解析失败: {exc}"))
            return None, notes

    if not isinstance(data, dict) or "codebase_version" not in data:
        return None, notes
    raw_ver = data.get("codebase_version")
    if not isinstance(raw_ver, str) or not raw_ver.strip():
        _record_anomaly_once(anomalies, rel_path, f"LeRobot codebase_version 字段类型非法: {raw_ver!r}")
        return None, notes

    features_raw = data.get("features")
    features: list[LeRobotFeatureSpec] = []
    if features_raw is not None and not isinstance(features_raw, dict):
        _record_anomaly_once(anomalies, rel_path, f"LeRobot features 字段应为对象，实际为 {type(features_raw).__name__}")
    elif isinstance(features_raw, dict):
        features = [
            ft for fn, fs in features_raw.items()
            if (ft := _parse_lerobot_feature(fn, fs, rel_path, anomalies)) is not None
        ]

    return LeRobotMetaSummary(
        info_path=rel_path,
        codebase_version=raw_ver.strip(),
        robot_type=data["robot_type"] if isinstance(data.get("robot_type"), str) else None,
        fps=_safe_opt_float(data.get("fps")),
        total_episodes=_safe_opt_int(data.get("total_episodes")),
        total_frames=_safe_opt_int(data.get("total_frames")),
        total_tasks=_safe_opt_int(data.get("total_tasks")),
        chunks_size=_safe_opt_int(data.get("chunks_size")),
        total_chunks=_safe_opt_int(data.get("total_chunks")),
        features=features,
    ), notes


def _eye_side(name: str) -> str | None:
    left_s, right_s = _match_eye_score(name, _LEFT_PATTERNS), _match_eye_score(name, _RIGHT_PATTERNS)
    if left_s > right_s and left_s > 0:
        return "left"
    return "right" if (right_s > left_s and right_s > 0) else None


def _names_have_stereo_pair(names: list[str]) -> bool:
    if len(names) >= 2 and any(_eye_side(n) == "left" for n in names) and any(_eye_side(n) == "right" for n in names):
        return True
    return any(_SBS_HINTS.search(n) or _TB_HINTS.search(n) for n in names)


def _analyze_video_hierarchy(
    video_dirs: dict[str, list[str]], calibrations: list[CalibrationSummaryInfo]
) -> tuple[bool, bool, list[str]]:
    """Analyze scanned video directories in memory (zero disk I/O)."""
    if not video_dirs:
        return False, False, []
    calib_dirs = {("." if "/" not in c.relative_path else c.relative_path.rsplit("/", 1)[0]) for c in calibrations}

    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for vdir in video_dirs:
        if vdir != ".":
            parent = "." if "/" not in vdir else vdir.rsplit("/", 1)[0]
            children_by_parent[parent].append(vdir)

    eye_pair_parents: set[str] = set()
    consumed_eye_children: set[str] = set()
    for parent, kids in children_by_parent.items():
        sides = {_eye_side(k.rsplit("/", 1)[-1]) for k in kids}
        if {"left", "right"} <= sides:
            eye_pair_parents.add(parent)
            consumed_eye_children.update(k for k in kids if _eye_side(k.rsplit("/", 1)[-1]) is not None)

    root_is_eye_pair = "." in eye_pair_parents
    has_lr_root = root_is_eye_pair or _names_have_stereo_pair(video_dirs.get(".", []))
    stereo_seq_dirs = sorted(p for p in eye_pair_parents if p != ".")
    for vdir, vnames in sorted(video_dirs.items()):
        if vdir == "." or vdir in consumed_eye_children or vdir in stereo_seq_dirs:
            continue
        has_local_calib = vdir in calib_dirs or any(cd.startswith(f"{vdir}/") for cd in calib_dirs)
        if _names_have_stereo_pair(vnames) or has_local_calib:
            stereo_seq_dirs.append(vdir)
    return root_is_eye_pair, has_lr_root, sorted(set(stereo_seq_dirs))


def classify_dataset_shape(
    *,
    target_path: Path,
    scan: ScanResult,
    categories: list[CategorySummary],
    video_groups: list[VideoGroupReport],
    image_groups: list[ImageGroupReport],
    calibrations: list[CalibrationSummaryInfo],
    parsed_json_cache: dict[str, Any],
    anomalies: list[InspectAnomaly],
) -> DatasetShapeHint:
    """Classify the raw dataset shape objectively in memory and suggest Stage 2 commands."""
    qpath = shlex.quote(str(target_path))
    if scan.input_kind == "file":
        cat = categories[0].category if categories else ModalityCategory.OTHER
        return DatasetShapeHint(
            dataset_type=f"单文件 · {CATEGORY_LABELS[cat]}", tags=[cat.value], evidence=[f"单文件输入: {target_path.name}"],
        )
    if scan.total_files == 0:
        return DatasetShapeHint(dataset_type="空目录", tags=["empty"], evidence=["目录内未发现任何非隐藏文件"])

    tags = [c.category.value for c in categories]

    # 1. Direct LeRobot dataset
    direct_info = next((f for f in scan.lerobot_info_files if f.relative_path == "meta/info.json"), None)
    if direct_info is not None:
        lr, notes = _parse_lerobot_meta_summary(
            direct_info, anomalies=anomalies, preloaded=parsed_json_cache.get("meta/info.json", _UNSET)
        )
        if lr is not None:
            ver = lr.codebase_version
            ev = [f"检测到 meta/info.json (codebase_version={ver})", *([f"共声明 {len(lr.features)} 个特征字段"] if lr.features else []), *notes]
            cmds = [f"dtools lerobot inspect {qpath}", *([f"dtools lerobot convert {qpath}"] if ver == "v3.0" else [])]
            return DatasetShapeHint(dataset_type=f"LeRobot {ver} 数据集", tags=["lerobot", ver, *tags], evidence=ev, suggested_commands=cmds, lerobot_summary=lr)

    # 2. Nested LeRobot parent directory
    nested_vers = [
        summary.codebase_version
        for inf in scan.lerobot_info_files if inf.relative_path.endswith("/meta/info.json")
        for summary, _ in [_parse_lerobot_meta_summary(inf, anomalies=anomalies, preloaded=parsed_json_cache.get(inf.relative_path, _UNSET))]
        if summary is not None
    ]
    if nested_vers:
        versions = sorted(set(nested_vers))
        cmds = [f"dtools lerobot inspect {qpath} --batch", *([f"dtools lerobot convert {qpath} --batch"] if "v3.0" in versions else [])]
        return DatasetShapeHint(
            dataset_type=f"LeRobot 多数据集父目录 ({len(nested_vers)} 个)",
            tags=["lerobot", "batch", *tags],
            evidence=[f"发现 {len(nested_vers)} 个 LeRobot 子数据集（版本: {', '.join(versions)}）"],
            suggested_commands=cmds,
        )

    # 3. Stereo vision dataset vs multi-sequence stereo parent
    total_videos = sum(g.file_count for g in video_groups)
    if total_videos > 0:
        root_is_eye_pair, has_lr_root, stereo_seq_dirs = _analyze_video_hierarchy(scan.video_dirs, calibrations)
        if len(stereo_seq_dirs) >= 2 and not root_is_eye_pair:
            ev = [f"发现 {len(stereo_seq_dirs)} 个含双目/标定视频的子序列目录", *([f"包含 {len(calibrations)} 个标定文件"] if calibrations else [])]
            return DatasetShapeHint(
                dataset_type=f"多序列视频 / 双目父目录 ({len(stereo_seq_dirs)} 个序列)",
                tags=["stereo_batch", *tags], evidence=ev, suggested_commands=[f"dtools audit {qpath} --batch"],
            )
        if calibrations:
            return DatasetShapeHint(
                dataset_type="双目视觉数据集 (Stereo)", tags=["stereo", *tags],
                evidence=[f"发现 {total_videos} 个视频文件与 {len(calibrations)} 个标定文件"],
                suggested_commands=[f"dtools audit {qpath}"],
            )
        if has_lr_root:
            return DatasetShapeHint(
                dataset_type="疑似双目视频数据集（无标定）", tags=["stereo_candidate", *tags],
                evidence=["发现成对左右目视频结构（未检测到标定文件）"],
                suggested_commands=[f"dtools audit {qpath}"],
            )

    # 4. General modality-based classification
    has_depth = any(im.is_depth_suspected for grp in image_groups for im in grp.sampled)
    non_other = [c for c in categories if c.category != ModalityCategory.OTHER]
    if has_depth and len(non_other) == 1 and non_other[0].category == ModalityCategory.IMAGE:
        return DatasetShapeHint(dataset_type="RGB-D / 图像与深度数据集", tags=["rgbd", *tags], evidence=["检测到包含 16-bit/浮点或深度命名的图像组"])
    if len(non_other) == 1:
        single = non_other[0]
        return DatasetShapeHint(
            dataset_type=_SINGLE_CATEGORY_NAMES.get(single.category, "单模态数据集"),
            tags=tags,
            evidence=[f"主要内容为 {CATEGORY_LABELS[single.category]}（共 {single.file_count} 个文件）"],
        )
    if not non_other:
        exts = ", ".join(c.extensions[0] for c in categories if c.extensions)
        return DatasetShapeHint(dataset_type="其他 / 专有格式文件目录", tags=tags, evidence=[f"仅包含暂未深度解析的扩展名文件（{exts}）"])

    ev = [
        *(["检测到包含 16-bit/浮点或深度命名的图像组"] if has_depth else []),
        "包含多种模态: " + " / ".join(CATEGORY_LABELS[c.category].split(" ")[0] for c in non_other[:4]),
    ]
    return DatasetShapeHint(dataset_type="混合多模态数据集", tags=["multimodal", *tags], evidence=ev)
