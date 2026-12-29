"""Objective dataset-shape classification and Stage 2 command recommendations."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from dataset_tools.discovery import (
    _LEFT_PATTERNS,
    _RIGHT_PATTERNS,
    _match_eye_score,
    discover_sequence_dirs,
)
from dataset_tools.inspect.models import (
    CATEGORY_LABELS,
    CalibrationSummaryInfo,
    CategorySummary,
    DatasetShapeHint,
    ImageGroupReport,
    LeRobotFeatureSpec,
    LeRobotMetaSummary,
    ModalityCategory,
    VideoGroupReport,
)
from dataset_tools.inspect.scanner import ScannedFile


def _normalize_feature_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, list):
        return [str(x) for x in raw_names]
    if isinstance(raw_names, dict):
        out: list[str] = []
        for k, v in raw_names.items():
            if isinstance(v, list):
                out.extend(f"{k}:{item}" for item in v)
            else:
                out.append(f"{k}:{v}")
        return out
    return []


def _parse_lerobot_meta_summary(info_path: Path, rel_path: str) -> LeRobotMetaSummary | None:
    try:
        data = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "codebase_version" not in data:
        return None

    features_raw = data.get("features")
    features: list[LeRobotFeatureSpec] = []
    if isinstance(features_raw, dict):
        for fname, fspec in features_raw.items():
            if not isinstance(fspec, dict):
                continue
            shape_raw = fspec.get("shape")
            shape = [int(x) for x in shape_raw] if isinstance(shape_raw, list) else []
            video_info = fspec.get("info") if isinstance(fspec.get("info"), dict) else {}
            features.append(
                LeRobotFeatureSpec(
                    name=str(fname),
                    dtype=str(fspec.get("dtype", "unknown")),
                    shape=shape,
                    names=_normalize_feature_names(fspec.get("names")),
                    video_info=video_info,
                )
            )

    def _opt_int(key: str) -> int | None:
        v = data.get(key)
        return int(v) if isinstance(v, (int, float)) else None

    def _opt_float(key: str) -> float | None:
        v = data.get(key)
        return float(v) if isinstance(v, (int, float)) else None

    return LeRobotMetaSummary(
        info_path=rel_path,
        codebase_version=str(data.get("codebase_version", "unknown")),
        robot_type=str(data["robot_type"]) if data.get("robot_type") is not None else None,
        fps=_opt_float("fps"),
        total_episodes=_opt_int("total_episodes"),
        total_frames=_opt_int("total_frames"),
        total_tasks=_opt_int("total_tasks"),
        chunks_size=_opt_int("chunks_size"),
        total_chunks=_opt_int("total_chunks"),
        features=features,
    )


def _quote_path(path: Path) -> str:
    return shlex.quote(str(path))


def classify_dataset_shape(
    *,
    target_path: Path,
    input_kind: str,
    files: list[ScannedFile],
    categories: list[CategorySummary],
    video_groups: list[VideoGroupReport],
    image_groups: list[ImageGroupReport],
    calibrations: list[CalibrationSummaryInfo],
) -> DatasetShapeHint:
    """Classify the raw dataset shape objectively and suggest Stage 2 analysis commands."""
    qpath = _quote_path(target_path)

    if input_kind == "file":
        cat = categories[0].category if categories else ModalityCategory.OTHER
        label = CATEGORY_LABELS[cat]
        return DatasetShapeHint(
            dataset_type=f"单文件 · {label}",
            tags=[cat.value],
            evidence=[f"单文件输入: {target_path.name}"],
            suggested_commands=[],
        )

    if not files:
        return DatasetShapeHint(
            dataset_type="空目录",
            tags=["empty"],
            evidence=["目录内未发现任何非隐藏文件"],
            suggested_commands=[],
        )

    tags = [c.category.value for c in categories]
    evidence: list[str] = []
    suggested: list[str] = []

    # 1. Direct LeRobot dataset (meta/info.json at root)
    direct_info = target_path / "meta" / "info.json"
    if direct_info.is_file():
        lr_summary = _parse_lerobot_meta_summary(direct_info, "meta/info.json")
        if lr_summary is not None:
            ver = lr_summary.codebase_version
            evidence.append(f"检测到 meta/info.json (codebase_version={ver})")
            if lr_summary.features:
                evidence.append(f"共声明 {len(lr_summary.features)} 个特征字段")
            suggested.append(f"dtools lerobot inspect {qpath}")
            if ver == "v3.0":
                suggested.append(f"dtools lerobot convert {qpath}")
            return DatasetShapeHint(
                dataset_type=f"LeRobot {ver} 数据集",
                tags=["lerobot", ver, *tags],
                evidence=evidence,
                suggested_commands=suggested,
                lerobot_summary=lr_summary,
            )

    # 2. Parent directory of multiple LeRobot datasets
    nested_lr_dirs: list[tuple[Path, str]] = []
    for f in files:
        if f.relative_path.endswith("/meta/info.json"):
            summary = _parse_lerobot_meta_summary(f.abs_path, f.relative_path)
            if summary is not None:
                nested_lr_dirs.append((f.abs_path.parent.parent, summary.codebase_version))
    if nested_lr_dirs:
        versions = sorted({v for _, v in nested_lr_dirs})
        evidence.append(f"发现 {len(nested_lr_dirs)} 个 LeRobot 子数据集（版本: {', '.join(versions)}）")
        suggested.append(f"dtools lerobot inspect {qpath} --batch")
        if "v3.0" in versions:
            suggested.append(f"dtools lerobot convert {qpath} --batch")
        return DatasetShapeHint(
            dataset_type=f"LeRobot 多数据集父目录 ({len(nested_lr_dirs)} 个)",
            tags=["lerobot", "batch", *tags],
            evidence=evidence,
            suggested_commands=suggested,
        )

    # 3. Stereo vision dataset / multi-sequence video parent
    total_videos = sum(g.file_count for g in video_groups)
    has_lr_video_names = False
    video_files = [f for f in files if f.base_category == ModalityCategory.VIDEO]
    if len(video_files) >= 2:
        has_l = any(_match_eye_score(f.relative_path, _LEFT_PATTERNS) > 0 for f in video_files)
        has_r = any(_match_eye_score(f.relative_path, _RIGHT_PATTERNS) > 0 for f in video_files)
        has_lr_video_names = has_l and has_r

    if total_videos > 0:
        seq_dirs = discover_sequence_dirs(target_path)
        if len(seq_dirs) >= 2:
            evidence.append(f"发现 {len(seq_dirs)} 个含视频的子序列目录")
            if calibrations:
                evidence.append(f"包含 {len(calibrations)} 个标定文件")
            suggested.append(f"dtools audit {qpath} --batch")
            return DatasetShapeHint(
                dataset_type=f"多序列视频 / 双目父目录 ({len(seq_dirs)} 个序列)",
                tags=["stereo_batch", *tags],
                evidence=evidence,
                suggested_commands=suggested,
            )

        if calibrations:
            evidence.append(f"发现 {total_videos} 个视频文件与 {len(calibrations)} 个标定文件")
            suggested.append(f"dtools audit {qpath}")
            return DatasetShapeHint(
                dataset_type="双目视觉数据集 (Stereo)",
                tags=["stereo", *tags],
                evidence=evidence,
                suggested_commands=suggested,
            )

        if has_lr_video_names:
            evidence.append("发现成对左右目命名视频（未检测到标定文件）")
            suggested.append(f"dtools audit {qpath}")
            return DatasetShapeHint(
                dataset_type="疑似双目视频数据集（无标定）",
                tags=["stereo_candidate", *tags],
                evidence=evidence,
                suggested_commands=suggested,
            )

    # 4. General modality-based classification
    has_depth = any(
        im.is_depth_suspected for grp in image_groups for im in grp.sampled
    )
    non_other = [c for c in categories if c.category != ModalityCategory.OTHER]
    primary_cats = [c.category for c in non_other]

    if has_depth and ModalityCategory.IMAGE in primary_cats:
        evidence.append("检测到包含 16-bit/浮点或深度命名的图像组")
        if len(primary_cats) == 1:
            return DatasetShapeHint(
                dataset_type="RGB-D / 图像与深度数据集",
                tags=["rgbd", *tags],
                evidence=evidence,
                suggested_commands=suggested,
            )

    if len(non_other) == 1:
        single_cat = non_other[0].category
        name_map = {
            ModalityCategory.VIDEO: "视频数据集",
            ModalityCategory.IMAGE: "图像数据集",
            ModalityCategory.TABULAR: "表格 / 列式数据集",
            ModalityCategory.STRUCTURED: "结构化数据 / 配置集合",
            ModalityCategory.NUMPY: "NumPy 数值数组数据集",
            ModalityCategory.CALIBRATION: "相机标定文件集合",
            ModalityCategory.TIMESTAMPS: "时间戳文件集合",
            ModalityCategory.TEXT: "纯文本文档集合",
        }
        evidence.append(f"主要内容为 {CATEGORY_LABELS[single_cat]}（共 {non_other[0].file_count} 个文件）")
        return DatasetShapeHint(
            dataset_type=name_map.get(single_cat, "单模态数据集"),
            tags=tags,
            evidence=evidence,
            suggested_commands=suggested,
        )

    if not non_other:
        exts = ", ".join(c.extensions[0] for c in categories if c.extensions)
        evidence.append(f"仅包含暂未深度解析的扩展名文件（{exts}）")
        return DatasetShapeHint(
            dataset_type="其他 / 专有格式文件目录",
            tags=tags,
            evidence=evidence,
            suggested_commands=suggested,
        )

    evidence.append(
        "包含多种模态: " + " / ".join(CATEGORY_LABELS[c.category].split(" ")[0] for c in non_other[:4])
    )
    return DatasetShapeHint(
        dataset_type="混合多模态数据集",
        tags=["multimodal", *tags],
        evidence=evidence,
        suggested_commands=suggested,
    )
