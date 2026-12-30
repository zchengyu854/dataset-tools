"""Two-stage projection audit of 3D points onto a raw and a rectified left image."""

from __future__ import annotations

import csv
import io
import math
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from dataset_tools.common.findings import Severity

OUTPUT_FILES = ("projection.csv", "rectified.png", "raw_overlay.png", "rectified_overlay.png")
UNVERIFIED = "偏移未验证"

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


@dataclass(frozen=True)
class ProjectionResult:
    output_dir: Path
    rows: list[dict[str, Any]]
    crop: tuple[int, int, int, int]

    def counts(self, column: str) -> Counter[str]:
        return Counter(row[column] for row in self.rows)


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


def _read_table(path: Path, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    table: dict[str, np.ndarray] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, strict=True)
        line = 1
        try:
            header = [name.strip() for name in next(reader, [])]
            if "" in header:
                raise ValueError(f"{path.name} 第 {reader.line_num} 行存在空列名")
            duplicates = [name for name, count in Counter(header).items() if count > 1]
            if duplicates:
                raise ValueError(f"{path.name} 存在重复列名: {', '.join(duplicates)}")
            missing = [c for c in ("id", *columns) if c not in header]
            if missing:
                raise ValueError(f"{path.name} 缺少列: {', '.join(missing)}")
            index = {c: header.index(c) for c in ("id", *columns)}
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
    cropped[np.isin(status, ["ok", "out_of_bounds"])] = ""
    _classify(out, cropped, (w, h))
    return out, cropped


def _offset(uv: np.ndarray, label: np.ndarray | None, threshold: float | None) -> list[Any]:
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


def _check_outputs(out: Path, inputs: list[Path], overwrite: bool) -> None:
    if out.exists() and not out.is_dir():
        raise ValueError(f"输出路径不是目录: {out}")
    sources = {p.resolve() for p in inputs}
    conflicts = []
    for name in OUTPUT_FILES:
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
    out: Path, payloads: dict[str, bytes], inputs: list[Path], overwrite: bool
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
        _check_outputs(out, inputs, overwrite)
        _publish_outputs(out, payloads)
    finally:
        lock.rmdir()


def _publish_outputs(out: Path, payloads: dict[str, bytes]) -> None:
    work = Path(tempfile.mkdtemp(dir=out, prefix=".projection-"))
    staged, backup = work / "new", work / "backup"
    saved: set[str] = set()
    published: list[str] = []
    keep = False
    try:
        staged.mkdir()
        backup.mkdir()
        for name, data in payloads.items():
            (staged / name).write_bytes(data)
            os.chmod(staged / name, 0o644)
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
    if threshold is not None and not (math.isfinite(threshold) and threshold >= 0):
        raise ValueError(f"误差阈值必须是非负有限值，收到 {threshold!r}")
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

    K1, D1, R1, P1 = _rectification(calib, size)
    for name, matrix in (("R1", R1), ("P1", P1)):
        if not np.isfinite(matrix).all():
            raise ValueError(f"校正矩阵 {name} 含非有限值")
    if P1[0, 0] <= 0 or P1[1, 1] <= 0:
        raise ValueError(f"校正矩阵 P1 的焦距无效: fx={P1[0, 0]:g}, fy={P1[1, 1]:g}")
    if not np.allclose(P1[:, 3], 0, rtol=0, atol=1e-9):
        raise ValueError(f"左目投影矩阵 P1 不满足参考原点约定，第四列为 {P1[:, 3].tolist()}")

    ids = list(points)
    xyz = np.array([points[k] for k in ids], dtype=np.float64).reshape(-1, 3)
    fisheye = calib.rectify_backend == "opencv_fisheye"
    raw = _project_raw(xyz, K1, D1, fisheye, size)
    rect = _project_rect(xyz, R1, P1, size)
    final = _crop_points(*rect, box)

    rows = []
    for i, key in enumerate(ids):
        values: list[Any] = [key, *xyz[i]]
        for uv, status in (raw, rect, final):
            values += [uv[i, 0], uv[i, 1], status[i]]
        values += _offset(raw[0][i], raw_ref.get(key), threshold)
        values += _offset(final[0][i], rect_ref.get(key), threshold)
        rows.append({
            c: None if isinstance(v, (float, np.floating)) and not math.isfinite(v) else v
            for c, v in zip(COLUMNS, values, strict=True)
        })

    m1, m2 = _rectify_map(calib.rectify_backend, K1, D1, R1, P1, size)
    rectified = cv2.remap(image, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rectified = np.ascontiguousarray(rectified[y0:y0 + ch, x0:x0 + cw])

    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows([_cell(row[c]) for c in COLUMNS] for row in rows)
    _write_outputs(out, {
        "projection.csv": text.getvalue().encode("utf-8"),
        "rectified.png": _png(rectified),
        "raw_overlay.png": _png(_overlay(image, rows, "raw")),
        "rectified_overlay.png": _png(_overlay(rectified, rows, "crop")),
    }, inputs, overwrite)
    return ProjectionResult(out, rows, box)
