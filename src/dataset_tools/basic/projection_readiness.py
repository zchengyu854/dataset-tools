"""Bounded 3D-projection readiness precheck for Stage 1 inspect."""

from __future__ import annotations

import csv
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dataset_tools.analysis.stereo.projection import (
    DEFAULT_FRAMES_FILE,
    DEFAULT_POINTS_FILE,
    DEFAULT_RAW_LABELS_FILE,
    DEFAULT_RECT_LABELS_FILE,
    _parse_dataset_float,
    _parse_frame_index,
    validate_projection_calibration_report,
    validate_projection_rectification,
)
from dataset_tools.basic.models import (
    CalibrationSummaryInfo,
    ImageGroupReport,
    ProjectionReadinessReport,
    TabularFileInfo,
    TabularGroupReport,
)
from dataset_tools.basic.probes import inspect_calibration_parsed
from dataset_tools.basic.scanner import IMAGE_EXTENSIONS, eye_side
from dataset_tools.common.discovery import _pick_calibration

_OUTPUT_ARTIFACTS = frozenset({
    "projection.csv", "rectified.png", "raw_overlay.png", "rectified_overlay.png",
})
_DATASET_POINTS = ("frame_index", "id", "x", "y", "z")
_DATASET_LABELS = ("frame_index", "id", "u", "v")
_IMAGE_POINTS = ("id", "x", "y", "z")
_IMAGE_LABELS = ("id", "u", "v")
_CSV_EXTS = {".csv", ".tsv"}
_STANDARD_FILES = {
    DEFAULT_POINTS_FILE: "points_dataset",
    DEFAULT_RAW_LABELS_FILE: "raw_labels",
    DEFAULT_RECT_LABELS_FILE: "rect_labels",
    DEFAULT_FRAMES_FILE: "frames",
}
_LEFT_IMAGE_STEMS = ("left", "cam0", "image_0", "000000")
_PREFIX_DATA_ROWS = 3


def _csv_delim(path: Path) -> str:
    return "\t" if path.suffix.lower() == ".tsv" else ","


def read_csv_header(path: Path) -> list[str] | None:
    """Read only the first CSV/TSV record; never scan the table body."""
    header, _ = read_csv_prefix(path, max_data_rows=0)
    return header


def read_csv_prefix(
    path: Path, max_data_rows: int = _PREFIX_DATA_ROWS
) -> tuple[list[str] | None, list[tuple[int, list[str]]]]:
    """Read the header and a few data rows; never scan a large table body."""
    delim = _csv_delim(path)
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header: list[str] | None = None
            rows: list[tuple[int, list[str]]] = []
            line_no = 0
            while True:
                raw = handle.readline()
                if raw == "":
                    break
                line_no += 1
                try:
                    parsed = next(csv.reader([raw], delimiter=delim), [])
                except csv.Error:
                    parsed = []
                if header is None:
                    header = [cell.strip() for cell in parsed]
                    if max_data_rows <= 0:
                        break
                    continue
                if not parsed:
                    continue
                rows.append((line_no, parsed))
                if len(rows) >= max_data_rows:
                    break
    except (OSError, UnicodeError):
        return None, []
    if header is None:
        return [], []
    return header, rows


def projection_tabular_role(relative_path: str, columns: list[str] | None) -> str | None:
    """Return the projection CSV role, or None for ordinary tables and output artifacts."""
    name = Path(relative_path).name
    if name in _OUTPUT_ARTIFACTS:
        return None
    cols = set(columns or [])
    lower = name.lower()
    if name == DEFAULT_POINTS_FILE or set(_DATASET_POINTS) <= cols:
        return "points_dataset"
    if name == DEFAULT_RAW_LABELS_FILE:
        return "raw_labels"
    if name == DEFAULT_RECT_LABELS_FILE:
        return "rect_labels"
    if name == DEFAULT_FRAMES_FILE or (cols == {"frame_index"} and "frame" in lower):
        return "frames"
    if set(_IMAGE_POINTS) <= cols and "frame_index" not in cols:
        return "points_image"
    if set(_IMAGE_LABELS) <= cols and "x" not in cols:
        if "rect" in lower:
            return "rect_labels"
        if "raw" in lower:
            return "raw_labels"
        return "labels_image"
    if set(_DATASET_LABELS) <= cols:
        return "rect_labels" if "rect" in lower else "raw_labels"
    return None


def _rel(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _header_issue(path: Path, header: list[str] | None, required: tuple[str, ...], dataset: bool) -> str | None:
    if header is None:
        return f"{path.name} 无法读取表头"
    if "" in header:
        return f"{path.name} 第 1 行存在空列名"
    duplicates = [name for name in header if header.count(name) > 1]
    if duplicates:
        loc = "第 1 行" if dataset else ""
        return f"{path.name} {loc}存在重复列名: {', '.join(dict.fromkeys(duplicates))}"
    missing = [col for col in required if col not in header]
    if missing:
        loc = "第 1 行" if dataset else ""
        return f"{path.name} {loc}缺少列: {', '.join(missing)}"
    return None


def _row_len_issue(path: Path, header: list[str], line: int, row: list[str]) -> str | None:
    if len(row) != len(header):
        return f"{path.name} 第 {line} 行有 {len(row)} 个字段，表头有 {len(header)} 列"
    return None


def _prefix_dataset_points_issue(
    path: Path, header: list[str], rows: list[tuple[int, list[str]]]
) -> str | None:
    index = {col: header.index(col) for col in _DATASET_POINTS}
    seen: set[tuple[int, str]] = set()
    for line, row in rows:
        issue = _row_len_issue(path, header, line, row)
        if issue:
            return issue
        try:
            frame_idx = _parse_frame_index(row[index["frame_index"]].strip(), path, line)
        except ValueError as exc:
            return str(exc)
        point_id = row[index["id"]].strip()
        if not point_id:
            return f"{path.name} 第 {line} 行缺少 id"
        key = (frame_idx, point_id)
        if key in seen:
            return f"{path.name} 第 {line} 行存在重复 (frame_index={frame_idx}, id={point_id})"
        seen.add(key)
        for col in ("x", "y", "z"):
            text = row[index[col]].strip()
            if not text:
                continue
            try:
                float(text)
            except ValueError:
                try:
                    _parse_dataset_float(text, path, line, frame_idx, point_id, col)
                except ValueError as exc:
                    return str(exc)
    return None


def _prefix_dataset_labels_issue(
    path: Path, header: list[str], rows: list[tuple[int, list[str]]]
) -> str | None:
    index = {col: header.index(col) for col in _DATASET_LABELS}
    seen: set[tuple[int, str]] = set()
    for line, row in rows:
        issue = _row_len_issue(path, header, line, row)
        if issue:
            return issue
        try:
            frame_idx = _parse_frame_index(row[index["frame_index"]].strip(), path, line)
        except ValueError as exc:
            return str(exc)
        point_id = row[index["id"]].strip()
        if not point_id:
            return f"{path.name} 第 {line} 行缺少 id"
        key = (frame_idx, point_id)
        if key in seen:
            return f"{path.name} 第 {line} 行存在重复 (frame_index={frame_idx}, id={point_id})"
        seen.add(key)
        for col in ("u", "v"):
            text = row[index[col]].strip()
            if not text:
                continue
            try:
                float(text)
            except ValueError:
                try:
                    _parse_dataset_float(text, path, line, frame_idx, point_id, col)
                except ValueError as exc:
                    return str(exc)
    return None


def _prefix_frames_issue(
    path: Path, header: list[str], rows: list[tuple[int, list[str]]]
) -> str | None:
    index = header.index("frame_index")
    seen: set[int] = set()
    for line, row in rows:
        issue = _row_len_issue(path, header, line, row)
        if issue:
            return issue
        try:
            frame_idx = _parse_frame_index(row[index].strip(), path, line)
        except ValueError as exc:
            return str(exc)
        if frame_idx in seen:
            return f"{path.name} 第 {line} 行存在重复 frame_index={frame_idx}"
        seen.add(frame_idx)
    return None


def _prefix_image_table_issue(
    path: Path, header: list[str], rows: list[tuple[int, list[str]]], columns: tuple[str, ...]
) -> str | None:
    index = {col: header.index(col) for col in ("id", *columns)}
    seen: set[str] = set()
    for line, row in rows:
        issue = _row_len_issue(path, header, line, row)
        if issue:
            return issue
        key = row[index["id"]].strip()
        if not key:
            return f"{path.name} 第 {line} 行缺少 id"
        if key in seen:
            return f"{path.name} 中存在重复 ID: {key}"
        seen.add(key)
        for col in columns:
            text = row[index[col]].strip()
            if not text:
                continue
            try:
                float(text)
            except ValueError:
                return f"{path.name} 中 ID {key} 的 {col} 不是数值: {text!r}"
    return None


def _table_issue(
    path: Path, required: tuple[str, ...], dataset: bool, kind: str
) -> str | None:
    header, rows = read_csv_prefix(path)
    issue = _header_issue(path, header, required, dataset)
    if issue or header is None:
        return issue
    if kind == "points_dataset":
        return _prefix_dataset_points_issue(path, header, rows)
    if kind == "labels_dataset":
        return _prefix_dataset_labels_issue(path, header, rows)
    if kind == "frames":
        return _prefix_frames_issue(path, header, rows)
    if kind == "points_image":
        return _prefix_image_table_issue(path, header, rows, ("x", "y", "z"))
    if kind == "labels_image":
        return _prefix_image_table_issue(path, header, rows, ("u", "v"))
    return None


def _pick_unique(paths: list[Path], label: str, issues: list[str]) -> Path | None:
    unique = list(dict.fromkeys(paths))
    if len(unique) > 1:
        names = ", ".join(p.name for p in unique)
        issues.append(f"发现多个{label}，无法唯一确定: {names}")
        return None
    return unique[0] if unique else None


def _image_size_or_issue(path: Path) -> tuple[tuple[int, int] | None, str | None]:
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    except OSError:
        return None, f"无法读取图像: {path}"
    if image is None:
        return None, f"无法读取图像: {path}"
    if image.dtype != np.uint8:
        return None, f"仅支持 8 位图像，{path.name} 的类型为 {image.dtype}"
    height, width = image.shape[:2]
    return (width, height), None


def _left_image_candidates(files: list[Path]) -> tuple[list[Path], list[Path]]:
    lefts: list[Path] = []
    unlabeled: list[Path] = []
    for path in files:
        if path.suffix.lower() not in IMAGE_EXTENSIONS or path.name in _OUTPUT_ARTIFACTS:
            continue
        side = eye_side(path.name)
        if side == "right":
            continue
        if side == "left":
            lefts.append(path)
        else:
            unlabeled.append(path)
    return lefts, unlabeled


def _parsed_calib(path: Path, cache: dict[str, tuple[Any, Any]]) -> tuple[Any, Any]:
    key = str(path.resolve())
    if key not in cache:
        cache[key] = inspect_calibration_parsed(path)
    return cache[key]


def _tabular_columns(info: TabularFileInfo) -> list[str]:
    return [col.name for col in info.columns]


def _collect_tabular_candidates(
    root: Path, tabular_groups: list[TabularGroupReport]
) -> tuple[dict[Path, list[str] | None], dict[str, str], dict[str, list[Path]]]:
    headers: dict[Path, list[str] | None] = {}
    roles: dict[str, str] = {}
    by_role: dict[str, list[Path]] = defaultdict(list)

    def _remember(path: Path, header: list[str] | None, role: str | None) -> None:
        headers[path] = header
        if role is None:
            return
        rel = _rel(root, path)
        roles[rel] = role
        if path not in by_role[role]:
            by_role[role].append(path)

    for group in tabular_groups:
        if group.extension not in _CSV_EXTS:
            continue
        for info in group.sampled:
            path = root / info.relative_path
            header = _tabular_columns(info)
            role = projection_tabular_role(info.relative_path, header)
            if role is None and path.name in _STANDARD_FILES and group.directory == ".":
                role = _STANDARD_FILES[path.name]
            _remember(path, header, role)

    for name, role in {
        **_STANDARD_FILES,
        "points.csv": "points_image",
        "raw.csv": "raw_labels",
    }.items():
        path = root / name
        if path in headers or not path.is_file():
            continue
        header = read_csv_header(path)
        detected = projection_tabular_role(name, header) or role
        _remember(path, header, detected)

    return headers, roles, by_role


def _collect_image_candidates(root: Path, image_groups: list[ImageGroupReport]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for group in image_groups:
        for info in group.sampled:
            path = root / info.relative_path
            if path not in seen:
                seen.add(path)
                files.append(path)
    for stem in _LEFT_IMAGE_STEMS:
        for ext in IMAGE_EXTENSIONS:
            path = root / f"{stem}{ext}"
            if path not in seen and path.is_file():
                seen.add(path)
                files.append(path)
    files.sort(key=lambda p: p.as_posix())
    return files


def _pick_calib_path(
    root: Path,
    calibrations: list[CalibrationSummaryInfo],
    issues: list[str],
    candidate_paths: list[Path] | None = None,
) -> Path | None:
    known = [root / item.relative_path for item in calibrations]
    pool = known or [Path(path) for path in (candidate_paths or []) if Path(path).is_file()]
    if not pool:
        return None
    picked = _pick_calibration(root, pool, exclude=set())
    if picked is not None:
        return picked
    if len(pool) == 1:
        return pool[0]
    issues.append(
        "发现多个标定文件，无法唯一确定: " + ", ".join(_rel(root, path) for path in pool)
    )
    return None


def assess_projection_readiness(
    *,
    root: Path,
    input_kind: str,
    calibrations: list[CalibrationSummaryInfo],
    parsed_calibrations: dict[str, tuple[Any, Any]] | None = None,
    calib_candidate_paths: list[Path] | None = None,
    tabular_groups: list[TabularGroupReport] | None = None,
    image_groups: list[ImageGroupReport] | None = None,
) -> tuple[ProjectionReadinessReport | None, dict[str, str]]:
    """Return a readiness report when projection clues exist, else None."""
    if input_kind != "directory":
        return None, {}

    cache = parsed_calibrations if parsed_calibrations is not None else {}
    candidate_paths = list(calib_candidate_paths or [])
    if not candidate_paths and cache:
        candidate_paths = [Path(path) for path in cache]
    _, roles, by_role = _collect_tabular_candidates(root, tabular_groups or [])
    if not roles and not calibrations and not candidate_paths:
        return None, roles

    issues: list[str] = []
    missing: list[str] = []
    dataset_points = by_role.get("points_dataset", [])
    image_points = by_role.get("points_image", [])
    if dataset_points and image_points:
        issues.append("同时发现目录模式和单图模式的 3D 点表，无法唯一确定投影模式")
        mode: str = "unknown"
    elif dataset_points or (root / DEFAULT_POINTS_FILE).is_file():
        mode = "dataset"
    elif image_points:
        mode = "image"
    else:
        mode = "unknown"

    points_path = None
    if mode == "dataset":
        points_path = _pick_unique(
            dataset_points or (
                [root / DEFAULT_POINTS_FILE] if (root / DEFAULT_POINTS_FILE).is_file() else []
            ),
            "目录模式 3D 点表",
            issues,
        )
        if points_path is None and not dataset_points:
            missing.append("缺少 3D 点表")
        elif points_path is not None:
            issue = _table_issue(points_path, _DATASET_POINTS, True, "points_dataset")
            if issue:
                issues.append(issue)
    elif mode == "image":
        points_path = _pick_unique(image_points, "单图模式 3D 点表", issues)
        if points_path is None and not image_points:
            missing.append("缺少 3D 点表")
        elif points_path is not None:
            issue = _table_issue(points_path, _IMAGE_POINTS, False, "points_image")
            if issue:
                issues.append(issue)
    else:
        missing.append("缺少 3D 点表")

    raw_labels = _pick_unique(by_role.get("raw_labels", []), "原图标注表", issues)
    rect_labels = _pick_unique(by_role.get("rect_labels", []), "校正图标注表", issues)
    unlabeled_labels = by_role.get("labels_image", [])
    if unlabeled_labels:
        if raw_labels is None and len(unlabeled_labels) == 1 and mode == "image":
            raw_labels = unlabeled_labels[0]
        else:
            issues.append(
                "标注表文件名未能区分原图/校正图: " + ", ".join(p.name for p in unlabeled_labels)
            )
    frames_path = _pick_unique(by_role.get("frames", []), "帧清单表", issues)

    label_required = _DATASET_LABELS if mode == "dataset" else _IMAGE_LABELS
    label_kind = "labels_dataset" if mode == "dataset" else "labels_image"
    for path, required in ((raw_labels, label_required), (rect_labels, label_required)):
        if path is None:
            continue
        issue = _table_issue(path, required, mode == "dataset", label_kind)
        if issue:
            issues.append(issue)
    if frames_path is not None:
        issue = _table_issue(frames_path, ("frame_index",), True, "frames")
        if issue:
            issues.append(issue)

    image_path = None
    image_size = None
    if mode == "image":
        lefts, unlabeled = _left_image_candidates(_collect_image_candidates(root, image_groups or []))
        if lefts:
            image_path = _pick_unique(lefts, "原始左图", issues)
        elif unlabeled:
            image_path = _pick_unique(unlabeled, "原始左图", issues)
        else:
            missing.append("缺少原始左图")
        if image_path is not None:
            image_size, image_issue = _image_size_or_issue(image_path)
            if image_issue:
                issues.append(image_issue)

    calib_path = _pick_calib_path(root, calibrations, issues, candidate_paths)
    if calib_path is None and not any("标定" in item for item in issues):
        missing.append("缺少双目标定文件")

    if calib_path is not None:
        calib, findings = _parsed_calib(calib_path, cache)
        checked = validate_projection_calibration_report(calib, findings)
        if not checked.ok:
            issues.append(checked.reason or "标定未通过投影校验")
        elif checked.calib is not None and checked.calib.left is not None:
            if mode == "image" and image_size is not None:
                expected = (checked.calib.left.width, checked.calib.left.height)
                if image_size != expected:
                    issues.append(
                        f"原图分辨率 {image_size[0]}x{image_size[1]} 与左目标定分辨率 "
                        f"{expected[0]}x{expected[1]} 不一致"
                    )
                else:
                    try:
                        rect = validate_projection_rectification(checked.calib, image_size)
                    except (cv2.error, ValueError, RuntimeError) as exc:
                        issues.append(str(exc))
                    else:
                        if not rect.ok:
                            issues.append(rect.reason or "立体校正未通过投影校验")
            elif mode in {"dataset", "unknown"} or (
                mode == "image" and image_size is None and "缺少原始左图" not in missing
            ):
                size = (checked.calib.left.width, checked.calib.left.height)
                try:
                    rect = validate_projection_rectification(checked.calib, size)
                except (cv2.error, ValueError, RuntimeError) as exc:
                    issues.append(str(exc))
                else:
                    if not rect.ok:
                        issues.append(rect.reason or "立体校正未通过投影校验")

    ready = mode in {"dataset", "image"} and not missing and not issues
    command = None
    if ready:
        if mode == "dataset":
            parts = ["dtools", "check-projection", shlex.quote(str(root.resolve()))]
            default_calib = _pick_calib_path(root, calibrations, [], candidate_paths)
            if calib_path is not None and (
                default_calib is None or calib_path.resolve() != default_calib.resolve()
            ):
                parts.extend(["--calib", shlex.quote(str(calib_path.resolve()))])
            if points_path is not None and points_path.name != DEFAULT_POINTS_FILE:
                parts.extend(["--points", shlex.quote(str(points_path.resolve()))])
            if raw_labels is not None and raw_labels.name != DEFAULT_RAW_LABELS_FILE:
                parts.extend(["--raw-labels", shlex.quote(str(raw_labels.resolve()))])
            if rect_labels is not None and rect_labels.name != DEFAULT_RECT_LABELS_FILE:
                parts.extend(["--rect-labels", shlex.quote(str(rect_labels.resolve()))])
            command = " ".join(parts)
        else:
            parts = [
                "dtools", "check-projection", shlex.quote(str(image_path.resolve())),
                "--calib", shlex.quote(str(calib_path.resolve())),
                "--points", shlex.quote(str(points_path.resolve())),
            ]
            if raw_labels is not None:
                parts.extend(["--raw-labels", shlex.quote(str(raw_labels.resolve()))])
            if rect_labels is not None:
                parts.extend(["--rect-labels", shlex.quote(str(rect_labels.resolve()))])
            command = " ".join(parts)

    report = ProjectionReadinessReport(
        ready=ready,
        mode=mode,  # type: ignore[arg-type]
        calib_path=_rel(root, calib_path) if calib_path is not None else None,
        image_path=_rel(root, image_path) if image_path is not None else None,
        points_path=_rel(root, points_path) if points_path is not None else None,
        raw_labels_path=_rel(root, raw_labels) if raw_labels is not None else None,
        rect_labels_path=_rel(root, rect_labels) if rect_labels is not None else None,
        frames_path=_rel(root, frames_path) if frames_path is not None else None,
        missing_items=missing,
        issues=issues,
        suggested_command=command,
    )
    return report, roles
