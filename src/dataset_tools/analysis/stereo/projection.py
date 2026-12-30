"""Two-stage projection audit of 3D points onto a raw and a rectified left image."""

from __future__ import annotations

import codecs
import contextlib
import csv
import io
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload

import cv2
import numpy as np

from dataset_tools.analysis.stereo.calibration import inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.models import CalibrationReport
from dataset_tools.analysis.stereo.stereo_qa import (
    _rectify_map,
    _stereo_rectify,
    _to_opencv_extrinsics,
)
from dataset_tools.common.discovery import discover_assets
from dataset_tools.common.findings import Severity

OUTPUT_FILES = ("projection.csv", "rectified.png", "raw_overlay.png", "rectified_overlay.png")
DATASET_OUTPUT_FILES = ("projection.csv",)
DEFAULT_POINTS_FILE = "projection_points.csv"
DEFAULT_RAW_LABELS_FILE = "projection_raw_labels.csv"
DEFAULT_RECT_LABELS_FILE = "projection_rect_labels.csv"
DEFAULT_FRAMES_FILE = "projection_frames.csv"
UNVERIFIED = "偏移未验证"
INPUT_PRESENT = "present"
INPUT_MISSING_3D = "missing_3d"

_DISTORTION_SIZES = {
    ("pinhole", "none"): {0, 4, 5, 8, 12, 14},
    ("pinhole", "zero"): {0, 4, 5, 8, 12, 14},
    ("pinhole", "radtan"): {0, 4, 5, 8, 12, 14},
    ("pinhole", "rational_polynomial"): {8, 12, 14},
    ("fisheye", "equidistant"): {0, 4},
}

COLUMNS = [
    "id", "x", "y", "z",
    *(f"{stage}_{name}" for stage in ("raw", "rect", "crop") for name in ("u", "v", "status")),
    *(
        f"{stage}_{name}"
        for stage in ("raw", "crop")
        for name in ("label_u", "label_v", "du", "dv", "error", "offset_status")
    ),
]
DATASET_COLUMNS = ["frame_index", "input_status", *COLUMNS]


_CSV_SPECIAL_RE = re.compile(r'[,"\r\n]')
_CSV_CHUNK_SIZE = 4096
_Payload = bytes | Callable[[Path], None]


@dataclass(frozen=True)
class ProjectionResult:
    output_dir: Path
    rows: Sequence[dict[str, Any]]
    crop: tuple[int, int, int, int]
    mode: str = "image"
    calib_path: Path | None = None
    notes: tuple[str, ...] = ()
    _counts: dict[str, Counter[str]] | None = field(default=None, repr=False, compare=False)

    def counts(self, column: str) -> Counter[str]:
        if self._counts is not None and column in self._counts:
            return self._counts[column].copy()
        return Counter(row[column] for row in self.rows)


class _DatasetRowView(Sequence[dict[str, Any]]):
    """Compact on-demand row view for dataset-mode ProjectionResult."""

    __slots__ = (
        "_crop_status",
        "_crop_uv",
        "_keys",
        "_raw_ref",
        "_raw_status",
        "_raw_uv",
        "_rect_ref",
        "_rect_status",
        "_rect_uv",
        "_row_point_idx",
        "_threshold",
        "_xyz",
    )

    def __init__(
        self,
        keys: list[tuple[int, str]],
        row_point_idx: np.ndarray | None,
        xyz: np.ndarray,
        raw_uv: np.ndarray,
        raw_status: np.ndarray,
        rect_uv: np.ndarray,
        rect_status: np.ndarray,
        crop_uv: np.ndarray,
        crop_status: np.ndarray,
        raw_ref: dict[tuple[int, str], tuple[float, float]],
        rect_ref: dict[tuple[int, str], tuple[float, float]],
        threshold: float | None,
    ) -> None:
        self._keys = keys
        self._row_point_idx = row_point_idx
        self._xyz = xyz
        self._raw_uv = raw_uv
        self._raw_status = raw_status
        self._rect_uv = rect_uv
        self._rect_status = rect_status
        self._crop_uv = crop_uv
        self._crop_status = crop_status
        self._raw_ref = raw_ref
        self._rect_ref = rect_ref
        self._threshold = threshold

    def __len__(self) -> int:
        return len(self._keys)

    def _row_at(self, i: int) -> dict[str, Any]:
        key = self._keys[i]
        frame_idx, point_id = key
        pt_idx = i if self._row_point_idx is None else int(self._row_point_idx[i])
        if pt_idx >= 0:
            return _row_from_projection(
                DATASET_COLUMNS,
                [frame_idx, INPUT_PRESENT],
                point_id,
                self._xyz[pt_idx],
                self._raw_uv[pt_idx],
                self._raw_status[pt_idx],
                self._rect_uv[pt_idx],
                self._rect_status[pt_idx],
                self._crop_uv[pt_idx],
                self._crop_status[pt_idx],
                self._raw_ref.get(key),
                self._rect_ref.get(key),
                self._threshold,
            )
        nan_uv = _NAN_UV
        return _row_from_projection(
            DATASET_COLUMNS,
            [frame_idx, INPUT_MISSING_3D],
            point_id,
            _EMPTY_XYZ,
            nan_uv,
            INPUT_MISSING_3D,
            nan_uv,
            INPUT_MISSING_3D,
            nan_uv,
            INPUT_MISSING_3D,
            self._raw_ref.get(key),
            self._rect_ref.get(key),
            self._threshold,
        )

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self._row_at(i) for i in range(*index.indices(len(self._keys)))]
        if index < 0:
            index += len(self._keys)
        if index < 0 or index >= len(self._keys):
            raise IndexError(index)
        return self._row_at(index)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for i in range(len(self._keys)):
            yield self._row_at(i)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        if len(self) != len(other):
            return False
        return all(a == b for a, b in zip(self, other, strict=True))


_NAN_UV = np.array([math.nan, math.nan], dtype=np.float64)
_EMPTY_XYZ = np.array([math.nan, math.nan, math.nan], dtype=np.float64)


def _read_image(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"无法读取图像: {path}")
    if image.dtype != np.uint8:
        raise ValueError(f"仅支持 8 位图像，{path.name} 的类型为 {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _load_calibration(path: Path, config: AuditConfig) -> CalibrationReport:
    calib, findings = inspect_calibration(path, config)
    if calib is None:
        raise ValueError(findings[0].message)
    if calib.left is None or calib.right is None:
        raise ValueError("标定文件缺少左右相机内参")
    for cam in (calib.left, calib.right):
        model = (cam.camera_model, cam.distortion_model)
        sizes = _DISTORTION_SIZES.get(model)
        if sizes is None:
            raise ValueError(f"不支持的相机模型 {model[0]}+{model[1]}（{cam.name}）")
        if len(cam.D) not in sizes:
            raise ValueError(f"{cam.name} 的 {model[1]} 畸变系数数量无效: {len(cam.D)}")
        if model[1] in {"none", "zero"} and any(cam.D):
            raise ValueError(f"{cam.name} 声明为 {model[1]} 畸变，但畸变系数非零")
        K = np.asarray(cam.K if cam._raw_K is None else cam._raw_K, float)
        if not np.isfinite(K).all() or not np.isfinite(cam.D).all():
            raise ValueError(f"{cam.name} 的内参或畸变系数含非有限值")
        for label, focal in (("fx", K[0, 0]), ("fy", K[1, 1])):
            if focal <= 0:
                raise ValueError(f"{cam.name} 的焦距 {label} 必须为正，收到 {focal:g}")
        if K[0, 1] != 0:
            raise ValueError(f"{cam.name} 的内参矩阵 K 含非零斜切系数 {K[0, 1]:g}")
        if K[1, 0] != 0 or K[2, 0] != 0 or K[2, 1] != 0 or K[2, 2] != 1:
            raise ValueError(f"{cam.name} 的内参矩阵 K 形式无效: {K.tolist()}")
    left, right = calib.left, calib.right
    if left.camera_model != right.camera_model:
        raise ValueError("左右相机模型不一致")
    if (left.width, left.height) != (right.width, right.height):
        raise ValueError(
            f"左右目标定分辨率不同: {left.name} {left.width}x{left.height}, "
            f"{right.name} {right.width}x{right.height}"
        )
    if calib.R is None or calib.t is None:
        raise ValueError("标定文件缺少左右目外参 R/t")
    failure = next((f for f in findings if f.severity == Severity.FAIL), None)
    if failure is not None:
        raise ValueError(failure.message)
    if not np.isfinite(calib.R).all() or not np.isfinite(calib.t).all():
        raise ValueError("标定外参含非有限值")
    R = np.asarray(calib.R, float).reshape(3, 3)
    det = float(np.linalg.det(R))
    if not (
        np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-4)
        and np.isclose(det, 1.0, rtol=0, atol=1e-4)
    ):
        raise ValueError(f"外参 R 不是有效旋转矩阵（需满足 RᵀR≈I 且 det(R)≈+1，det(R)={det:.6g}）")
    return calib


def _rectification(
    calib: CalibrationReport, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the left camera K, D and the R1, P1 used for rectification."""
    R, t = _to_opencv_extrinsics(calib)
    K1, D1, _, _, R1, _, P1, _ = _stereo_rectify(calib, size, R, t, 0.0)
    return K1, D1, np.asarray(R1, np.float64), np.asarray(P1, np.float64)


def _validate_crop(crop: Any, size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    if crop is None:
        return 0, 0, w, h
    values = tuple(crop)
    if len(values) != 4 or not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values
    ):
        raise ValueError(f"裁剪参数必须是四个整数 (x0, y0, width, height)，收到 {crop!r}")
    x0, y0, cw, ch = (int(v) for v in values)
    if x0 < 0 or y0 < 0 or cw <= 0 or ch <= 0 or x0 + cw > w or y0 + ch > h:
        raise ValueError(f"裁剪矩形 {(x0, y0, cw, ch)} 无效或超出校正画布 {w}x{h}")
    return x0, y0, cw, ch


def parse_crop(text: str) -> tuple[int, int, int, int]:
    parts = [p.strip() for p in text.split(",")]
    try:
        if len(parts) != 4:
            raise ValueError
        x0, y0, w, h = (int(p) for p in parts)
    except ValueError:
        raise ValueError(f"裁剪参数格式应为 x0,y0,width,height（整数），收到 {text!r}") from None
    return x0, y0, w, h


def _advance_line_count(data: bytes, line: int, pending_cr: bool) -> tuple[int, bool]:
    if not data:
        return line, pending_cr
    if pending_cr and data.startswith(b"\n"):
        data = data[1:]
    if not data:
        return line, False
    crlf = data.count(b"\r\n")
    line += data.count(b"\n") + data.count(b"\r") - crlf
    return line, data.endswith(b"\r")


def _find_utf8_error(path: Path) -> tuple[int, UnicodeDecodeError]:
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="strict")
    line = 1
    pending_cr = False
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            try:
                decoder.decode(chunk, final=False)
            except UnicodeDecodeError as exc:
                line, _ = _advance_line_count(exc.object[: exc.start], line, pending_cr)
                return line, exc
            line, pending_cr = _advance_line_count(chunk, line, pending_cr)
    try:
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        return line, exc
    raise RuntimeError(f"无法定位 {path.name} 的 UTF-8 解码错误")


def _utf8_decode_error(path: Path) -> ValueError:
    error_line, exc = _find_utf8_error(path)
    return ValueError(f"{path.name} 第 {error_line} 行存在非法 UTF-8 编码: {exc.reason}")


def _read_header(
    reader: Any, path: Path, required: tuple[str, ...], *, include_line: bool = False
) -> tuple[list[str], dict[str, int]]:
    header = [name.strip() for name in next(reader, [])]
    header_line = 1
    if "" in header:
        raise ValueError(f"{path.name} 第 {reader.line_num} 行存在空列名")
    duplicates = [name for name, count in Counter(header).items() if count > 1]
    if duplicates:
        location = f"第 {header_line} 行" if include_line else ""
        raise ValueError(f"{path.name} {location}存在重复列名: {', '.join(duplicates)}")
    missing = [c for c in required if c not in header]
    if missing:
        location = f"第 {header_line} 行" if include_line else ""
        raise ValueError(f"{path.name} {location}缺少列: {', '.join(missing)}")
    return header, {c: header.index(c) for c in required}


def _parse_frame_index(text: str, path: Path, line: int) -> int:
    if not text or not text.isascii() or not text.isdigit():
        raise ValueError(f"{path.name} 第 {line} 行 frame_index 必须是非负整数，收到 {text!r}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(
            f"{path.name} 第 {line} 行 frame_index 超出整数转换上限: {exc}"
        ) from None


def _read_table(path: Path, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    table: dict[str, np.ndarray] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, strict=True)
        line = 1
        try:
            header, index = _read_header(reader, path, ("id", *columns))
            while True:
                line = reader.line_num + 1
                row = next(reader, None)
                if row is None:
                    break
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(
                        f"{path.name} 第 {line} 行有 {len(row)} 个字段，表头有 {len(header)} 列"
                    )
                key = row[index["id"]].strip()
                if not key:
                    raise ValueError(f"{path.name} 第 {reader.line_num} 行缺少 id")
                if key in table:
                    raise ValueError(f"{path.name} 中存在重复 ID: {key}")
                values = []
                for c in columns:
                    text = row[index[c]].strip()
                    try:
                        values.append(float(text) if text else math.nan)
                    except ValueError:
                        raise ValueError(
                            f"{path.name} 中 ID {key} 的 {c} 不是数值: {text!r}"
                        ) from None
                table[key] = np.array(values, dtype=np.float64)
        except csv.Error as exc:
            raise ValueError(f"{path.name} 第 {line} 行 CSV 格式错误: {exc}") from None
    return table


@contextlib.contextmanager
def _open_dataset_csv(
    path: Path, required: tuple[str, ...]
) -> Iterator[tuple[dict[str, int], Iterator[tuple[int, list[str]]]]]:
    """Open a dataset CSV with shared header validation, CSV error, and UTF-8 line diagnostics."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle, strict=True)
            line = 1
            try:
                header, index = _read_header(reader, path, required, include_line=True)
                header_len = len(header)

                def _rows() -> Iterator[tuple[int, list[str]]]:
                    nonlocal line
                    while True:
                        line = reader.line_num + 1
                        row = next(reader, None)
                        if row is None:
                            break
                        if not row:
                            continue
                        if len(row) != header_len:
                            raise ValueError(
                                f"{path.name} 第 {line} 行有 {len(row)} 个字段，表头有 {header_len} 列"
                            )
                        yield line, row

                yield index, _rows()
            except csv.Error as exc:
                raise ValueError(f"{path.name} 第 {line} 行 CSV 格式错误: {exc}") from None
    except UnicodeDecodeError:
        raise _utf8_decode_error(path) from None


def _parse_dataset_float(
    text: str, path: Path, line: int, frame_idx: int, point_id: str, col_name: str
) -> float:
    if not text:
        return math.nan
    try:
        return float(text)
    except ValueError:
        raise ValueError(
            f"{path.name} 第 {line} 行 (frame_index={frame_idx}, id={point_id}) "
            f"的 {col_name} 不是数值: {text!r}"
        ) from None


def _read_dataset_points(
    path: Path,
) -> tuple[list[tuple[int, str]], np.ndarray, dict[tuple[int, str], int], bool, bool]:
    """Read dataset 3D points directly into contiguous coordinates and a key index."""
    keys: list[tuple[int, str]] = []
    coords: list[tuple[float, float, float]] = []
    point_idx: dict[tuple[int, str], int] = {}
    is_sorted = True
    has_special_id = False
    prev_key: tuple[int, str] | None = None
    append_key = keys.append
    append_coord = coords.append
    special_search = _CSV_SPECIAL_RE.search
    nan = math.nan

    with _open_dataset_csv(path, ("frame_index", "id", "x", "y", "z")) as (index, rows):
        fc = index["frame_index"]
        ic = index["id"]
        xc = index["x"]
        yc = index["y"]
        zc = index["z"]
        for line, row in rows:
            frame_idx = _parse_frame_index(row[fc].strip(), path, line)
            point_id = row[ic].strip()
            if not point_id:
                raise ValueError(f"{path.name} 第 {line} 行缺少 id")
            key = (frame_idx, point_id)
            if key in point_idx:
                raise ValueError(
                    f"{path.name} 第 {line} 行存在重复 (frame_index={frame_idx}, id={point_id})"
                )
            xt, yt, zt = row[xc].strip(), row[yc].strip(), row[zc].strip()
            try:
                x = float(xt) if xt else nan
                y = float(yt) if yt else nan
                z = float(zt) if zt else nan
            except ValueError:
                x = _parse_dataset_float(xt, path, line, frame_idx, point_id, "x")
                y = _parse_dataset_float(yt, path, line, frame_idx, point_id, "y")
                z = _parse_dataset_float(zt, path, line, frame_idx, point_id, "z")
            point_idx[key] = len(coords)
            append_key(key)
            append_coord((x, y, z))
            if is_sorted and prev_key is not None and key < prev_key:
                is_sorted = False
            prev_key = key
            if not has_special_id and special_search(point_id) is not None:
                has_special_id = True

    xyz = np.array(coords, dtype=np.float64).reshape(-1, 3)
    return keys, xyz, point_idx, is_sorted, has_special_id


def _read_frames_file(path: Path | None) -> set[int]:
    if path is None:
        return set()
    frames: set[int] = set()
    with _open_dataset_csv(path, ("frame_index",)) as (index, rows):
        fc = index["frame_index"]
        for line, row in rows:
            frame_idx = _parse_frame_index(row[fc].strip(), path, line)
            if frame_idx in frames:
                raise ValueError(f"{path.name} 第 {line} 行存在重复 frame_index={frame_idx}")
            frames.add(frame_idx)
    return frames


def _inside(uv: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    return (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)


def _read_labels(
    path: Path | None, points: dict[str, np.ndarray], size: tuple[int, int]
) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    labels = _read_table(path, ("u", "v"))
    for key, uv in labels.items():
        if key not in points:
            raise ValueError(f"{path.name} 中的 ID {key} 不在 3D 点表中")
        if not np.isfinite(uv).all() or not _inside(uv[None], size)[0]:
            raise ValueError(
                f"{path.name} 中 ID {key} 的标注 ({uv[0]:g}, {uv[1]:g}) 无效或超出 {size[0]}x{size[1]}"
            )
    return labels


def _read_dataset_labels(
    path: Path | None, size: tuple[int, int]
) -> tuple[dict[tuple[int, str], tuple[float, float]], bool]:
    if path is None:
        return {}, False
    w, h = size
    labels: dict[tuple[int, str], tuple[float, float]] = {}
    has_special_id = False
    isfinite = math.isfinite
    nan = math.nan
    special_search = _CSV_SPECIAL_RE.search

    with _open_dataset_csv(path, ("frame_index", "id", "u", "v")) as (index, rows):
        fc = index["frame_index"]
        ic = index["id"]
        uc = index["u"]
        vc = index["v"]
        for line, row in rows:
            frame_idx = _parse_frame_index(row[fc].strip(), path, line)
            point_id = row[ic].strip()
            if not point_id:
                raise ValueError(f"{path.name} 第 {line} 行缺少 id")
            key = (frame_idx, point_id)
            if key in labels:
                raise ValueError(
                    f"{path.name} 第 {line} 行存在重复 (frame_index={frame_idx}, id={point_id})"
                )
            ut, vt = row[uc].strip(), row[vc].strip()
            try:
                u = float(ut) if ut else nan
                v = float(vt) if vt else nan
            except ValueError:
                u = _parse_dataset_float(ut, path, line, frame_idx, point_id, "u")
                v = _parse_dataset_float(vt, path, line, frame_idx, point_id, "v")
            if not (isfinite(u) and isfinite(v) and 0.0 <= u < w and 0.0 <= v < h):
                raise ValueError(
                    f"{path.name} 第 {line} 行 (frame_index={frame_idx}, id={point_id}) "
                    f"的标注 ({u:g}, {v:g}) 无效或超出 {w}x{h}"
                )
            labels[key] = (u, v)
            if not has_special_id and special_search(point_id) is not None:
                has_special_id = True
    return labels, has_special_id


def _classify(uv: np.ndarray, status: np.ndarray, size: tuple[int, int]) -> None:
    pending = status == ""
    finite = np.isfinite(uv).all(axis=1)
    status[pending & ~finite] = "invalid_projection"
    uv[pending & ~finite] = np.nan
    inside = _inside(uv, size)
    status[pending & finite & inside] = "ok"
    status[pending & finite & ~inside] = "out_of_bounds"


def _project_raw(
    xyz: np.ndarray, K: np.ndarray, D: np.ndarray, fisheye: bool, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    uv = np.full((len(xyz), 2), np.nan)
    status = np.full(len(xyz), "", dtype=object)
    finite = np.isfinite(xyz).all(axis=1)
    status[~finite] = "invalid_xyz"
    front = finite & (xyz[:, 2] > 0)
    status[finite & ~front] = "outside_model_domain" if fisheye else "non_positive_depth"
    if front.any():
        pts = np.ascontiguousarray(xyz[front]).reshape(-1, 1, 3)
        zero = np.zeros(3)
        project = cv2.fisheye.projectPoints if fisheye else cv2.projectPoints
        uv[front] = project(pts, zero, zero, K, D)[0].reshape(-1, 2)
    _classify(uv, status, size)
    return uv, status


def _project_rect(
    xyz: np.ndarray, R1: np.ndarray, P1: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    uv = np.full((len(xyz), 2), np.nan)
    status = np.full(len(xyz), "", dtype=object)
    finite = np.isfinite(xyz).all(axis=1)
    status[~finite] = "invalid_xyz"
    rect = np.full_like(xyz, np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rect[finite] = xyz[finite] @ R1.T
        front = finite & (rect[:, 2] > 0)
        status[finite & ~front] = "non_positive_depth"
        proj = rect[front] @ P1[:, :3].T
        uv[front] = proj[:, :2] / proj[:, 2:3]
    _classify(uv, status, size)
    return uv, status


def _crop_points(
    uv: np.ndarray, status: np.ndarray, crop: tuple[int, int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, w, h = crop
    out = uv - np.array([x0, y0], dtype=np.float64)
    cropped = status.copy()
    cropped[(status == "ok") | (status == "out_of_bounds")] = ""
    _classify(out, cropped, (w, h))
    return out, cropped


def _offset(
    uv: np.ndarray,
    label: np.ndarray | tuple[float, float] | None,
    threshold: float | None,
) -> list[Any]:
    if label is None:
        return [None, None, None, None, None, UNVERIFIED]
    if not np.isfinite(uv).all():
        return [label[0], label[1], None, None, None, "no_projection"]
    du, dv = float(uv[0] - label[0]), float(uv[1] - label[1])
    error = math.hypot(du, dv)
    if threshold is None:
        state = "measured"
    else:
        state = "exceeded" if error > threshold else "ok"
    return [label[0], label[1], du, dv, error, state]


def _overlay(image: np.ndarray, rows: list[dict[str, Any]], stage: str) -> np.ndarray:
    canvas = image.copy()
    radius = max(2, min(canvas.shape[:2]) // 120)
    for row in rows:
        label = None
        if row[f"{stage}_label_u"] is not None:
            label = (math.floor(row[f"{stage}_label_u"]), math.floor(row[f"{stage}_label_v"]))
            cv2.drawMarker(canvas, label, (255, 200, 0), cv2.MARKER_CROSS, radius * 4, 1)
        if row[f"{stage}_status"] != "ok":
            continue
        point = (math.floor(row[f"{stage}_u"]), math.floor(row[f"{stage}_v"]))
        color = (0, 0, 255) if row[f"{stage}_offset_status"] == "exceeded" else (0, 220, 0)
        if label is not None:
            cv2.line(canvas, label, point, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, point, radius, color, 1, cv2.LINE_AA)
        cv2.putText(
            canvas, str(row["id"]), (point[0] + radius + 1, point[1] - radius),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA,
        )
    return canvas


def _check_outputs(
    out: Path,
    inputs: list[Path],
    overwrite: bool,
    output_files: tuple[str, ...] = OUTPUT_FILES,
) -> None:
    if out.exists() and not out.is_dir():
        raise ValueError(f"输出路径不是目录: {out}")
    sources = {p.resolve() for p in inputs}
    conflicts = []
    for name in output_files:
        target = out / name
        if target.resolve() in sources:
            raise ValueError(f"输出文件会覆盖输入文件: {target}")
        if target.is_dir() and not target.is_symlink():
            raise ValueError(f"输出文件位置已被目录占用: {target}")
        if target.exists() or target.is_symlink():
            conflicts.append(name)
    if conflicts and not overwrite:
        raise FileExistsError(
            f"输出目录 {out} 中已存在 {', '.join(conflicts)}；请更换输出目录或使用 --overwrite"
        )


def _write_outputs(
    out: Path,
    payloads: dict[str, _Payload],
    inputs: list[Path],
    overwrite: bool,
    output_files: tuple[str, ...] = OUTPUT_FILES,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    lock = out / ".projection.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise FileExistsError(
            f"输出目录 {out} 正被其他 check-projection 调用占用（锁 {lock} 已存在）"
        ) from None
    try:
        _check_outputs(out, inputs, overwrite, output_files=output_files)
        _publish_outputs(out, payloads)
    finally:
        lock.rmdir()


def _publish_outputs(out: Path, payloads: dict[str, _Payload]) -> None:
    work = Path(tempfile.mkdtemp(dir=out, prefix=".projection-"))
    staged, backup = work / "new", work / "backup"
    saved: set[str] = set()
    published: list[str] = []
    keep = False
    try:
        staged.mkdir()
        backup.mkdir()
        for name, data in payloads.items():
            staged_file = staged / name
            if isinstance(data, bytes):
                staged_file.write_bytes(data)
            else:
                data(staged_file)
            os.chmod(staged_file, 0o644)
        for name in payloads:
            target = out / name
            if target.exists() or target.is_symlink():
                shutil.copy2(target, backup / name, follow_symlinks=False)
                saved.add(name)
        for name in payloads:
            os.replace(staged / name, out / name)
            published.append(name)
    except BaseException as exc:
        failures = []
        for name in reversed(published):
            try:
                if name in saved:
                    os.replace(backup / name, out / name)
                else:
                    (out / name).unlink()
            except OSError as restore_exc:
                failures.append(f"{name}: {restore_exc}")
        if failures:
            keep = bool(saved)
            where = f"；备份保留在 {backup}" if keep else ""
            raise OSError(
                f"发布输出失败（{exc}），且无法恢复原有文件（{'; '.join(failures)}）{where}"
            ) from exc
        raise
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def _png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG 编码失败")
    return buf.tobytes()


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return repr(float(value)) if math.isfinite(value) else ""
    return value


def _validate_threshold(threshold: float | None) -> None:
    if threshold is not None and not (math.isfinite(threshold) and threshold >= 0):
        raise ValueError(f"误差阈值必须是非负有限值，收到 {threshold!r}")


def _prepare_rectification(
    calib: CalibrationReport, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    K1, D1, R1, P1 = _rectification(calib, size)
    for name, matrix in (("R1", R1), ("P1", P1)):
        if not np.isfinite(matrix).all():
            raise ValueError(f"校正矩阵 {name} 含非有限值")
    if P1[0, 0] <= 0 or P1[1, 1] <= 0:
        raise ValueError(f"校正矩阵 P1 的焦距无效: fx={P1[0, 0]:g}, fy={P1[1, 1]:g}")
    if not np.allclose(P1[:, 3], 0, rtol=0, atol=1e-9):
        raise ValueError(f"左目投影矩阵 P1 不满足参考原点约定，第四列为 {P1[:, 3].tolist()}")
    return K1, D1, R1, P1


def _row_from_projection(
    columns: list[str],
    prefix: list[Any],
    key: Any,
    xyz: np.ndarray,
    raw_uv: np.ndarray,
    raw_status: Any,
    rect_uv: np.ndarray,
    rect_status: Any,
    crop_uv: np.ndarray,
    crop_status: Any,
    raw_label: np.ndarray | tuple[float, float] | None,
    rect_label: np.ndarray | tuple[float, float] | None,
    threshold: float | None,
) -> dict[str, Any]:
    values: list[Any] = [
        *prefix,
        key,
        *xyz,
        raw_uv[0], raw_uv[1], raw_status,
        rect_uv[0], rect_uv[1], rect_status,
        crop_uv[0], crop_uv[1], crop_status,
        *_offset(raw_uv, raw_label, threshold),
        *_offset(crop_uv, rect_label, threshold),
    ]
    return {
        c: None if isinstance(v, (float, np.floating)) and not math.isfinite(v) else v
        for c, v in zip(columns, values, strict=True)
    }


def _serialize_csv(columns: list[str], rows: list[dict[str, Any]]) -> bytes:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows([_cell(row[c]) for c in columns] for row in rows)
    return text.getvalue().encode("utf-8")


def _resolve_optional_file(explicit: str | Path | None, default: Path, label: str) -> Path | None:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"未找到{label}: {path}")
        return path
    if default.exists() or default.is_symlink():
        if not default.is_file():
            raise ValueError(f"{label}路径不是普通文件: {default}")
        return default
    return None


def _csv_quote(value: str) -> str:
    if "," in value or '"' in value or "\n" in value or "\r" in value:
        return '"' + value.replace('"', '""') + '"'
    return value


def _format_offset_csv(
    u: float,
    v: float,
    label: tuple[float, float] | None,
    threshold: float | None,
    counts: Counter[str],
    no_label_part: str,
) -> str:
    if label is None:
        return no_label_part
    lu, lv = label
    if math.isfinite(u) and math.isfinite(v):
        du = u - lu
        dv = v - lv
        err = math.hypot(du, dv)
        state = "measured" if threshold is None else ("exceeded" if err > threshold else "ok")
        counts[state] += 1
        return f",{lu!r},{lv!r},{du!r},{dv!r},{err!r},{state}"
    counts["no_projection"] += 1
    return f",{lu!r},{lv!r},,,,no_projection"


def _write_dataset_csv(
    target: Path,
    ordered_keys: list[tuple[int, str]],
    row_point_idx: np.ndarray | None,
    xyz: np.ndarray,
    raw_uv: np.ndarray,
    raw_status: np.ndarray,
    rect_uv: np.ndarray,
    rect_status: np.ndarray,
    crop_uv: np.ndarray,
    crop_status: np.ndarray,
    raw_ref: dict[tuple[int, str], tuple[float, float]],
    rect_ref: dict[tuple[int, str], tuple[float, float]],
    threshold: float | None,
    *,
    same_crop: bool,
    has_special_id: bool,
) -> dict[str, Counter[str]]:
    """Stream dataset projection rows directly to disk in chunks and return status counters."""
    total_rows = len(ordered_keys)
    n_present = len(xyz)
    n_missing = total_rows - n_present

    c_input: Counter[str] = Counter()
    if n_present:
        c_input[INPUT_PRESENT] = n_present
    if n_missing:
        c_input[INPUT_MISSING_3D] = n_missing

    c_raw = Counter(raw_status.tolist())
    c_rect = Counter(rect_status.tolist())
    c_crop = c_rect.copy() if same_crop else Counter(crop_status.tolist())
    if n_missing:
        c_raw[INPUT_MISSING_3D] += n_missing
        c_rect[INPUT_MISSING_3D] += n_missing
        c_crop[INPUT_MISSING_3D] += n_missing

    c_raw_off: Counter[str] = Counter()
    c_crop_off: Counter[str] = Counter()

    isfinite = math.isfinite
    has_raw_ref = bool(raw_ref)
    has_rect_ref = bool(rect_ref)
    no_refs = not has_raw_ref and not has_rect_ref
    raw_get = raw_ref.get
    rect_get = rect_ref.get
    present = INPUT_PRESENT
    missing_3d = INPUT_MISSING_3D
    no_one_part = f",,,,,,{UNVERIFIED}"
    no_both_tail = f"{no_one_part}{no_one_part}\n"
    missing_tail_head = f",,,{missing_3d},,,{missing_3d},,,{missing_3d}"

    with target.open("w", encoding="utf-8", newline="") as fh:
        write = fh.write
        write(",".join(DATASET_COLUMNS) + "\n")

        for start in range(0, total_rows, _CSV_CHUNK_SIZE):
            end = min(start + _CSV_CHUNK_SIZE, total_rows)
            chunk_keys = ordered_keys[start:end]
            buf: list[str] = []
            buf_append = buf.append

            if row_point_idx is None and same_crop and no_refs and not has_special_id:
                xyz_c = xyz[start:end].tolist()
                raw_uv_c = raw_uv[start:end].tolist()
                raw_st_c = raw_status[start:end].tolist()
                rect_uv_c = rect_uv[start:end].tolist()
                rect_st_c = rect_status[start:end].tolist()
                for (fr, pid), (x, y, z), (ru, rv), rst, (tu, tv), tst in zip(
                    chunk_keys, xyz_c, raw_uv_c, raw_st_c, rect_uv_c, rect_st_c, strict=True
                ):
                    if rst == "ok" and tst == "ok":
                        ts = f"{tu!r},{tv!r},ok"
                        buf_append(
                            f"{fr},{present},{pid},{x!r},{y!r},{z!r},{ru!r},{rv!r},ok,{ts},{ts}{no_both_tail}"
                        )
                    else:
                        ts = f"{repr(tu) if isfinite(tu) else ''},{repr(tv) if isfinite(tv) else ''},{tst}"
                        buf_append(
                            f"{fr},{present},{pid},"
                            f"{repr(x) if isfinite(x) else ''},{repr(y) if isfinite(y) else ''},{repr(z) if isfinite(z) else ''},"
                            f"{repr(ru) if isfinite(ru) else ''},{repr(rv) if isfinite(rv) else ''},{rst},"
                            f"{ts},{ts}{no_both_tail}"
                        )
                write("".join(buf))
                continue

            if row_point_idx is None:
                p0, p1 = start, end
                pt_indices: Sequence[int] = range(start, end)
            else:
                idx_chunk = row_point_idx[start:end]
                present_pos = idx_chunk[idx_chunk >= 0]
                p0, p1 = (int(present_pos[0]), int(present_pos[-1]) + 1) if len(present_pos) else (0, 0)
                pt_indices = idx_chunk.tolist()

            if p1 > p0:
                xyz_c = xyz[p0:p1].tolist()
                raw_uv_c = raw_uv[p0:p1].tolist()
                raw_st_c = raw_status[p0:p1].tolist()
                rect_uv_c = rect_uv[p0:p1].tolist()
                rect_st_c = rect_status[p0:p1].tolist()
                crop_uv_c = rect_uv_c if same_crop else crop_uv[p0:p1].tolist()
                crop_st_c = rect_st_c if same_crop else crop_status[p0:p1].tolist()
            else:
                xyz_c = raw_uv_c = raw_st_c = rect_uv_c = rect_st_c = crop_uv_c = crop_st_c = []

            for key, pt_idx in zip(chunk_keys, pt_indices, strict=True):
                fr, pid = key
                pid_s = _csv_quote(pid) if has_special_id else pid
                if pt_idx >= 0:
                    j = pt_idx - p0
                    x, y, z = xyz_c[j]
                    ru, rv = raw_uv_c[j]
                    rst = raw_st_c[j]
                    tu, tv = rect_uv_c[j]
                    tst = rect_st_c[j]
                    if same_crop:
                        cu, cv = tu, tv
                        if rst == "ok" and tst == "ok":
                            ts = f"{tu!r},{tv!r},ok"
                            head = f"{fr},{present},{pid_s},{x!r},{y!r},{z!r},{ru!r},{rv!r},ok,{ts},{ts}"
                        else:
                            ts = f"{repr(tu) if isfinite(tu) else ''},{repr(tv) if isfinite(tv) else ''},{tst}"
                            head = (
                                f"{fr},{present},{pid_s},"
                                f"{repr(x) if isfinite(x) else ''},{repr(y) if isfinite(y) else ''},{repr(z) if isfinite(z) else ''},"
                                f"{repr(ru) if isfinite(ru) else ''},{repr(rv) if isfinite(rv) else ''},{rst},"
                                f"{ts},{ts}"
                            )
                    else:
                        cu, cv = crop_uv_c[j]
                        cst = crop_st_c[j]
                        if rst == "ok" and tst == "ok" and cst == "ok":
                            head = (
                                f"{fr},{present},{pid_s},{x!r},{y!r},{z!r},"
                                f"{ru!r},{rv!r},ok,{tu!r},{tv!r},ok,{cu!r},{cv!r},ok"
                            )
                        else:
                            head = (
                                f"{fr},{present},{pid_s},"
                                f"{repr(x) if isfinite(x) else ''},{repr(y) if isfinite(y) else ''},{repr(z) if isfinite(z) else ''},"
                                f"{repr(ru) if isfinite(ru) else ''},{repr(rv) if isfinite(rv) else ''},{rst},"
                                f"{repr(tu) if isfinite(tu) else ''},{repr(tv) if isfinite(tv) else ''},{tst},"
                                f"{repr(cu) if isfinite(cu) else ''},{repr(cv) if isfinite(cv) else ''},{cst}"
                            )
                else:
                    ru = rv = cu = cv = math.nan
                    head = f"{fr},{missing_3d},{pid_s},,,{missing_tail_head}"

                if no_refs:
                    buf_append(head + no_both_tail)
                else:
                    rl = raw_get(key) if has_raw_ref else None
                    cl = rect_get(key) if has_rect_ref else None
                    if rl is None and cl is None:
                        buf_append(head + no_both_tail)
                    else:
                        r_part = _format_offset_csv(ru, rv, rl, threshold, c_raw_off, no_one_part)
                        c_part = _format_offset_csv(cu, cv, cl, threshold, c_crop_off, no_one_part)
                        buf_append(f"{head}{r_part}{c_part}\n")
            write("".join(buf))

    raw_unverified = total_rows - sum(c_raw_off.values())
    if raw_unverified:
        c_raw_off[UNVERIFIED] = raw_unverified
    crop_unverified = total_rows - sum(c_crop_off.values())
    if crop_unverified:
        c_crop_off[UNVERIFIED] = crop_unverified

    return {
        "input_status": c_input,
        "raw_status": c_raw,
        "rect_status": c_rect,
        "crop_status": c_crop,
        "raw_offset_status": c_raw_off,
        "crop_offset_status": c_crop_off,
    }


def check_dataset_projection(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    calib_path: str | Path | None = None,
    points_path: str | Path | None = None,
    raw_labels: str | Path | None = None,
    rect_labels: str | Path | None = None,
    frames_path: str | Path | None = None,
    crop: tuple[int, int, int, int] | None = None,
    threshold: float | None = None,
    overwrite: bool = False,
    config: AuditConfig | None = None,
) -> ProjectionResult:
    """Numeric-only projection check for a dataset directory (writes only projection.csv)."""
    root = Path(dataset_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在: {root}")
    out = Path(output_dir)
    _validate_threshold(threshold)

    cfg = config or AuditConfig()
    if calib_path is not None:
        resolved_calib = Path(calib_path)
        if not resolved_calib.is_file():
            raise FileNotFoundError(f"未找到标定文件: {resolved_calib}")
    else:
        assets = discover_assets(root, cfg)
        if assets.calib_path is None:
            raise FileNotFoundError(
                f"未在数据集目录 {root} 中找到双目标定文件（可用 --calib 手动指定）"
            )
        resolved_calib = assets.calib_path

    resolved_points = Path(points_path) if points_path is not None else root / DEFAULT_POINTS_FILE
    if not resolved_points.is_file():
        raise FileNotFoundError(f"未找到 3D 点表文件: {resolved_points}")

    resolved_raw = _resolve_optional_file(raw_labels, root / DEFAULT_RAW_LABELS_FILE, "原图标注表")
    resolved_rect = _resolve_optional_file(
        rect_labels, root / DEFAULT_RECT_LABELS_FILE, "最终校正图标注表"
    )
    resolved_frames = _resolve_optional_file(frames_path, root / DEFAULT_FRAMES_FILE, "帧清单表")

    inputs = [
        p
        for p in (resolved_calib, resolved_points, resolved_raw, resolved_rect, resolved_frames)
        if p is not None
    ]
    _check_outputs(out, inputs, overwrite, output_files=DATASET_OUTPUT_FILES)

    calib = _load_calibration(resolved_calib, cfg)
    size = (calib.left.width, calib.left.height)
    box = _validate_crop(crop, size)
    _, _, cw, ch = box
    same_crop = box == (0, 0, size[0], size[1])

    keys, xyz, point_idx, is_sorted, special_pts = _read_dataset_points(resolved_points)
    raw_ref, special_raw = _read_dataset_labels(resolved_raw, size)
    rect_ref, special_rect = _read_dataset_labels(resolved_rect, (cw, ch))
    manifest_frames = _read_frames_file(resolved_frames)
    has_special_id = special_pts or special_raw or special_rect

    extra_keys: list[tuple[int, str]] = []
    if raw_ref or rect_ref:
        extra_set: set[tuple[int, str]] = set()
        for ref in (raw_ref, rect_ref):
            for k in ref:
                if k not in point_idx and k not in extra_set:
                    extra_set.add(k)
                    extra_keys.append(k)
    if manifest_frames:
        covered_frames = {frame_idx for frame_idx, _ in keys}
        if extra_keys:
            covered_frames.update(frame_idx for frame_idx, _ in extra_keys)
        for frame_idx in manifest_frames - covered_frames:
            extra_keys.append((frame_idx, ""))
    if not keys and not extra_keys:
        raise ValueError("没有可检查的帧或 3D 点（所有输入表均为空）")

    row_point_idx: np.ndarray | None
    if not extra_keys:
        if is_sorted:
            ordered_keys = keys
        else:
            ordered_keys = sorted(keys)
            perm = np.fromiter(
                (point_idx[k] for k in ordered_keys), dtype=np.intp, count=len(ordered_keys)
            )
            xyz = xyz[perm]
        row_point_idx = None
    else:
        ordered_keys = sorted(keys + extra_keys)
        raw_map = [point_idx.get(k, -1) for k in ordered_keys]
        if not is_sorted and len(xyz):
            present_perm = [i for i in raw_map if i >= 0]
            xyz = xyz[np.asarray(present_perm, dtype=np.intp)]
            seq_idx = 0
            seq_map: list[int] = []
            for i in raw_map:
                if i >= 0:
                    seq_map.append(seq_idx)
                    seq_idx += 1
                else:
                    seq_map.append(-1)
            row_point_idx = np.asarray(seq_map, dtype=np.intp)
        else:
            row_point_idx = np.asarray(raw_map, dtype=np.intp)
    del point_idx

    K1, D1, R1, P1 = _prepare_rectification(calib, size)
    fisheye = calib.rectify_backend == "opencv_fisheye"
    raw_uv, raw_status = _project_raw(xyz, K1, D1, fisheye, size)
    rect_uv, rect_status = _project_rect(xyz, R1, P1, size)
    if same_crop:
        crop_uv, crop_status = rect_uv, rect_status
    else:
        crop_uv, crop_status = _crop_points(rect_uv, rect_status, box)

    status_counts: dict[str, Counter[str]] = {}

    def _stream_csv(target: Path) -> None:
        status_counts.update(
            _write_dataset_csv(
                target,
                ordered_keys,
                row_point_idx,
                xyz,
                raw_uv,
                raw_status,
                rect_uv,
                rect_status,
                crop_uv,
                crop_status,
                raw_ref,
                rect_ref,
                threshold,
                same_crop=same_crop,
                has_special_id=has_special_id,
            )
        )

    _write_outputs(
        out,
        {"projection.csv": _stream_csv},
        inputs,
        overwrite,
        output_files=DATASET_OUTPUT_FILES,
    )
    rows = _DatasetRowView(
        ordered_keys,
        row_point_idx,
        xyz,
        raw_uv,
        raw_status,
        rect_uv,
        rect_status,
        crop_uv,
        crop_status,
        raw_ref,
        rect_ref,
        threshold,
    )
    notes = (
        f"原图边界按左目标定分辨率 ({size[0]}x{size[1]}) 判定，未核验实际媒体尺寸。",
        "未打开或解码图片/视频，未推断缺失 3D 点，未检查遮挡。",
        f"标定文件: {resolved_calib}",
    )
    return ProjectionResult(
        out,
        rows,
        box,
        mode="dataset",
        calib_path=resolved_calib,
        notes=notes,
        _counts=status_counts,
    )


def check_projection(
    image_path: str | Path,
    calib_path: str | Path,
    points_path: str | Path,
    output_dir: str | Path,
    *,
    raw_labels: str | Path | None = None,
    rect_labels: str | Path | None = None,
    crop: tuple[int, int, int, int] | None = None,
    threshold: float | None = None,
    overwrite: bool = False,
    config: AuditConfig | None = None,
) -> ProjectionResult:
    """Project left-camera 3D points onto the raw and the final rectified image."""
    image_path, calib_path, points_path = Path(image_path), Path(calib_path), Path(points_path)
    out = Path(output_dir)
    raw_path = Path(raw_labels) if raw_labels is not None else None
    rect_path = Path(rect_labels) if rect_labels is not None else None
    _validate_threshold(threshold)
    inputs = [p for p in (image_path, calib_path, points_path, raw_path, rect_path) if p]
    _check_outputs(out, inputs, overwrite)

    image = _read_image(image_path)
    calib = _load_calibration(calib_path, config or AuditConfig())
    h, w = image.shape[:2]
    expected = (calib.left.width, calib.left.height)
    if (w, h) != expected:
        raise ValueError(f"原图分辨率 {w}x{h} 与左目标定分辨率 {expected[0]}x{expected[1]} 不一致")
    size = (w, h)
    box = _validate_crop(crop, size)
    x0, y0, cw, ch = box

    points = _read_table(points_path, ("x", "y", "z"))
    raw_ref = _read_labels(raw_path, points, size)
    rect_ref = _read_labels(rect_path, points, (cw, ch))

    K1, D1, R1, P1 = _prepare_rectification(calib, size)

    ids = list(points)
    xyz = np.array([points[k] for k in ids], dtype=np.float64).reshape(-1, 3)
    fisheye = calib.rectify_backend == "opencv_fisheye"
    raw = _project_raw(xyz, K1, D1, fisheye, size)
    rect = _project_rect(xyz, R1, P1, size)
    final = _crop_points(*rect, box)

    rows = [
        _row_from_projection(
            COLUMNS, [], key,
            xyz[i],
            raw[0][i], raw[1][i],
            rect[0][i], rect[1][i],
            final[0][i], final[1][i],
            raw_ref.get(key), rect_ref.get(key),
            threshold,
        )
        for i, key in enumerate(ids)
    ]

    m1, m2 = _rectify_map(calib.rectify_backend, K1, D1, R1, P1, size)
    rectified = cv2.remap(image, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rectified = np.ascontiguousarray(rectified[y0:y0 + ch, x0:x0 + cw])

    _write_outputs(out, {
        "projection.csv": _serialize_csv(COLUMNS, rows),
        "rectified.png": _png(rectified),
        "raw_overlay.png": _png(_overlay(image, rows, "raw")),
        "rectified_overlay.png": _png(_overlay(rectified, rows, "crop")),
    }, inputs, overwrite)
    return ProjectionResult(out, rows, box)
