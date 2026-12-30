"""Shared stereo rectification geometry: maps, crop, valid ROI, and alignment metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from dataset_tools.analysis.stereo.double_sphere import (
    build_ds_rectify_map,
    params_from_camera,
    stereo_rectify_ds,
)
from dataset_tools.analysis.stereo.models import CalibrationReport

DEFAULT_MIN_MATCHES = 8
DEFAULT_MIN_CELLS = 4
DEFAULT_P95_WARN_PX = 6.0
DEFAULT_P95_FAIL_PX = 12.0
GRID_COLS = 4
GRID_ROWS = 3
MAP_VALID_TOL = 1e-3
ROI_DOWNSAMPLE = 8
RANSAC_REPROJ_PX = 3.0
RANSAC_CONFIDENCE = 0.99


@dataclass(frozen=True)
class RectificationResult:
    """Unified stereo rectification output for native and plugin backends."""

    R1: np.ndarray | None
    R2: np.ndarray | None
    P1: np.ndarray | None
    P2: np.ndarray | None
    maps: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    backend: str | None


@dataclass(frozen=True)
class AlignmentThresholds:
    min_matches: int = DEFAULT_MIN_MATCHES
    min_cells: int = DEFAULT_MIN_CELLS
    p95_warn_px: float = DEFAULT_P95_WARN_PX
    p95_fail_px: float = DEFAULT_P95_FAIL_PX


@dataclass(frozen=True)
class AlignmentMetrics:
    match_count: int
    grid_coverage: int
    p95_dy: float | None
    verdict: str
    pts_left: np.ndarray
    pts_right: np.ndarray


def to_opencv_extrinsics(calib: CalibrationReport) -> tuple[np.ndarray, np.ndarray]:
    """Convert calibration extrinsics to OpenCV stereoRectify (T_rl, in meters)."""
    if calib.R is None or calib.t is None:
        raise ValueError("标定文件缺少左右目外参 R/t")
    R = np.asarray(calib.R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(calib.t, dtype=np.float64).reshape(3, 1)
    if calib.translation_unit_assumed == "mm":
        t = t / 1000.0
    if calib.extrinsics_convention == "T_lr":
        return R.T, -R.T @ t
    return R, t


def _pinhole_fisheye_rectify(
    calib: CalibrationReport,
    img_size: tuple[int, int],
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if calib.left is None or calib.right is None:
        raise ValueError("标定文件缺少左右相机内参")
    K1 = np.asarray(calib.left.K, dtype=np.float64).reshape(3, 3)
    K2 = np.asarray(calib.right.K, dtype=np.float64).reshape(3, 3)
    D1 = np.asarray(calib.left.D, dtype=np.float64).reshape(-1, 1)
    D2 = np.asarray(calib.right.D, dtype=np.float64).reshape(-1, 1)
    w, h = img_size
    backend = calib.rectify_backend
    if backend == "opencv_pinhole":
        if len(D1) == 0:
            D1 = np.zeros((5, 1), dtype=np.float64)
        if len(D2) == 0:
            D2 = np.zeros((5, 1), dtype=np.float64)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, (w, h), R_rl, t_rl,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha,
        )
        return K1, D1, K2, D2, R1, R2, P1, P2
    if backend == "opencv_fisheye":
        d1_4 = np.zeros((4, 1), dtype=np.float64)
        d2_4 = np.zeros((4, 1), dtype=np.float64)
        d1_4[: min(4, len(D1)), 0] = D1[: min(4, len(D1)), 0]
        d2_4[: min(4, len(D2)), 0] = D2[: min(4, len(D2)), 0]
        R1, R2, P1, P2, _ = cv2.fisheye.stereoRectify(
            K1, d1_4, K2, d2_4, (w, h), R_rl, t_rl,
            flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=(w, h),
            balance=alpha, fov_scale=1.0,
        )
        return K1, d1_4, K2, d2_4, R1, R2, P1, P2
    raise RuntimeError(f"Unsupported rectification backend: {backend}")


def _undistort_maps(
    backend: str | None,
    K: np.ndarray,
    D: np.ndarray,
    R: np.ndarray,
    P: np.ndarray,
    img_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    build = (
        cv2.fisheye.initUndistortRectifyMap
        if backend == "opencv_fisheye"
        else cv2.initUndistortRectifyMap
    )
    return build(K, D, R, P, img_size, cv2.CV_32FC1)


def _plugin_callable(backend: str) -> Any:
    from dataset_tools.analysis.stereo.calibration import RECTIFIER_REGISTRY

    key = backend.split(":", 1)[1]
    if key not in RECTIFIER_REGISTRY:
        raise RuntimeError(f"未注册的校正插件: {key}")
    return RECTIFIER_REGISTRY[key]


def _unpack_plugin_result(
    result: Any,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
]:
    if isinstance(result, dict):
        maps = result.get("maps")
        if maps is None and all(k in result for k in ("map1_left", "map2_left", "map1_right", "map2_right")):
            maps = (
                result["map1_left"], result["map2_left"], result["map1_right"], result["map2_right"],
            )
        return result.get("R1"), result.get("R2"), result.get("P1"), result.get("P2"), maps
    if not isinstance(result, tuple):
        raise TypeError("校正插件必须返回 maps 元组或包含 R1/R2/P1/P2/maps 的字典")
    if len(result) == 4:
        return None, None, None, None, result  # type: ignore[return-value]
    if len(result) == 6:
        R1, R2, P1, P2, maps_l, maps_r = result
        return R1, R2, P1, P2, (maps_l[0], maps_l[1], maps_r[0], maps_r[1])
    if len(result) == 8:
        R1, R2, P1, P2, m1l, m2l, m1r, m2r = result
        return R1, R2, P1, P2, (m1l, m2l, m1r, m2r)
    raise RuntimeError("校正插件返回值长度必须是 4、6 或 8")


def build_rectification(
    calib: CalibrationReport,
    img_size: tuple[int, int],
    alpha: float = 0.0,
    *,
    compute_maps: bool = True,
    R_rl: np.ndarray | None = None,
    t_rl: np.ndarray | None = None,
) -> RectificationResult:
    """Build R1/R2/P1/P2 and optional remap maps for the calibration backend.

    Supported backends: ``opencv_pinhole``, ``opencv_fisheye``,
    ``native_double_sphere``, and ``plugin:*``. ``alpha`` is in ``[0, 1]``.
    """
    if not np.isfinite(alpha) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"校正 alpha 必须在 [0, 1]，收到 {alpha!r}")
    backend = calib.rectify_backend
    if R_rl is None or t_rl is None:
        R_rl, t_rl = to_opencv_extrinsics(calib)
    w, h = int(img_size[0]), int(img_size[1])

    if backend in {"opencv_pinhole", "opencv_fisheye"}:
        K1, D1, K2, D2, R1, R2, P1, P2 = _pinhole_fisheye_rectify(
            calib, (w, h), R_rl, t_rl, float(alpha)
        )
        maps = None
        if compute_maps:
            m1_l, m2_l = _undistort_maps(backend, K1, D1, R1, P1, (w, h))
            m1_r, m2_r = _undistort_maps(backend, K2, D2, R2, P2, (w, h))
            maps = (m1_l, m2_l, m1_r, m2_r)
        return RectificationResult(R1, R2, P1, P2, maps, backend)

    if backend == "native_double_sphere":
        if calib.left is None or calib.right is None:
            raise ValueError("标定文件缺少左右相机内参")
        params_l = params_from_camera(calib.left)
        params_r = params_from_camera(calib.right)
        if params_l is None or params_r is None:
            raise ValueError("double_sphere 标定缺少 xi/alpha")
        R1, R2, P1, P2 = stereo_rectify_ds(params_l, params_r, (w, h), R_rl, t_rl, float(alpha))
        maps = None
        if compute_maps:
            m1_l, m2_l = build_ds_rectify_map(params_l, R1, P1, (w, h))
            m1_r, m2_r = build_ds_rectify_map(params_r, R2, P2, (w, h))
            maps = (m1_l, m2_l, m1_r, m2_r)
        return RectificationResult(R1, R2, P1, P2, maps, backend)

    if backend and str(backend).startswith("plugin:"):
        fn = _plugin_callable(str(backend))
        raw = fn(calib, (w, h), alpha=float(alpha), R_rl=R_rl, t_rl=t_rl)
        R1, R2, P1, P2, maps = _unpack_plugin_result(raw)
        if not compute_maps:
            maps = None
        return RectificationResult(R1, R2, P1, P2, maps, str(backend))

    raise RuntimeError(f"Unsupported rectification backend: {backend}")


def center_crop_box(
    width: int, height: int, calib_width: int, calib_height: int
) -> tuple[int, int, int, int]:
    """Return ``(x0, y0, cw, ch)`` for a centered crop to the calibration size.

    Raises ``ValueError`` when either video side is smaller than calibration.
    """
    w, h = int(width), int(height)
    cw, ch = int(calib_width), int(calib_height)
    if w < cw or h < ch:
        raise ValueError(
            f"图像尺寸 {w}x{h} 小于标定分辨率 {cw}x{ch}，无法中心裁剪且不会自动缩放"
        )
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    return x0, y0, cw, ch


def apply_crop(image: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    """Apply an ``(x0, y0, width, height)`` crop."""
    x0, y0, cw, ch = (int(v) for v in crop)
    return image[y0 : y0 + ch, x0 : x0 + cw]


def _float_remap_maps(map1: np.ndarray, map2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return CV_32FC1 map pair, converting CV_16SC2 / CV_32FC2 inputs."""
    m1 = np.asarray(map1)
    m2 = np.asarray(map2)
    if m1.ndim == 3 or m1.dtype == np.int16:
        m1, m2 = cv2.convertMaps(m1, m2, cv2.CV_32FC1)
    return np.asarray(m1, dtype=np.float32), np.asarray(m2, dtype=np.float32)


def _map_valid_mask(
    map_x: np.ndarray, map_y: np.ndarray, src_size: tuple[int, int]
) -> np.ndarray:
    sw, sh = src_size
    return (
        np.isfinite(map_x)
        & np.isfinite(map_y)
        & (map_x >= -MAP_VALID_TOL)
        & (map_x < sw)
        & (map_y >= -MAP_VALID_TOL)
        & (map_y < sh)
    )


def _largest_rectangle_in_mask(valid: np.ndarray) -> tuple[int, int, int, int]:
    """Largest axis-aligned all-True rectangle as ``(x, y, w, h)``."""
    height, width = valid.shape
    if height == 0 or width == 0 or not valid.any():
        return 0, 0, 0, 0
    heights = np.zeros(width, dtype=np.int32)
    best_area = 0
    best = (0, 0, 0, 0)
    for y in range(height):
        heights = np.where(valid[y], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        hist = heights.tolist()
        hist.append(0)
        for i, bar in enumerate(hist):
            start = i
            while stack and stack[-1][1] > bar:
                idx, bar_h = stack.pop()
                area = bar_h * (i - idx)
                if area > best_area:
                    best_area = area
                    best = (idx, y - bar_h + 1, i - idx, bar_h)
                start = idx
            stack.append((start, bar))
    return best


def _expand_valid_rect(
    valid: np.ndarray, rect: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return 0, 0, 0, 0
    height, width = valid.shape
    x0, y0, x1, y1 = x, y, x + w, y + h
    grew = True
    while grew:
        grew = False
        if x0 > 0 and bool(valid[y0:y1, x0 - 1].all()):
            x0 -= 1
            grew = True
        if x1 < width and bool(valid[y0:y1, x1].all()):
            x1 += 1
            grew = True
        if y0 > 0 and bool(valid[y0 - 1, x0:x1].all()):
            y0 -= 1
            grew = True
        if y1 < height and bool(valid[y1, x0:x1].all()):
            y1 += 1
            grew = True
    return x0, y0, x1 - x0, y1 - y0


def _greedy_inscribed_roi(valid: np.ndarray) -> tuple[int, int, int, int]:
    """Near-largest all-True rectangle by shrinking invalid borders / interior holes."""
    if not valid.any():
        return 0, 0, 0, 0
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    while x1 > x0 and y1 > y0:
        roi = valid[y0:y1, x0:x1]
        if bool(roi.all()):
            return x0, y0, x1 - x0, y1 - y0
        if not bool(roi[0].all()):
            y0 += 1
            continue
        if not bool(roi[-1].all()):
            y1 -= 1
            continue
        if not bool(roi[:, 0].all()):
            x0 += 1
            continue
        if not bool(roi[:, -1].all()):
            x1 -= 1
            continue
        iy, ix = (int(v) for v in np.argwhere(~roi)[0])
        side = min(
            (iy, 0),
            (roi.shape[0] - 1 - iy, 1),
            (ix, 2),
            (roi.shape[1] - 1 - ix, 3),
        )[1]
        if side == 0:
            y0 += 1
        elif side == 1:
            y1 -= 1
        elif side == 2:
            x0 += 1
        else:
            x1 -= 1
    return 0, 0, 0, 0


def _inscribed_valid_roi(valid: np.ndarray) -> tuple[int, int, int, int]:
    """Largest or near-largest rectangle in which every pixel is valid."""
    if valid.size == 0 or not valid.any():
        return 0, 0, 0, 0
    height, width = valid.shape
    factor = ROI_DOWNSAMPLE if min(height, width) >= 64 else 1
    if factor == 1:
        return _largest_rectangle_in_mask(valid)

    ds_h, ds_w = height // factor, width // factor
    if ds_h == 0 or ds_w == 0:
        return _greedy_inscribed_roi(valid)
    down = valid[: ds_h * factor, : ds_w * factor].reshape(ds_h, factor, ds_w, factor)
    down = down.all(axis=(1, 3))
    x, y, w, h = _largest_rectangle_in_mask(down)
    if w <= 0 or h <= 0:
        if height * width <= 640 * 480:
            return _largest_rectangle_in_mask(valid)
        return _greedy_inscribed_roi(valid)
    rect = (x * factor, y * factor, w * factor, h * factor)
    rect = _expand_valid_rect(valid, rect)
    rx, ry, rw, rh = rect
    if rw <= 0 or rh <= 0 or not bool(valid[ry : ry + rh, rx : rx + rw].all()):
        return _greedy_inscribed_roi(valid)
    return rect


def common_valid_roi(
    maps: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    src_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Inscribed ROI ``(x, y, w, h)`` whose pixels are valid in both rectified views.

    Accepts float maps or OpenCV CV_16SC2 fixed-point maps. Returns ``(0, 0, 0, 0)``
    when no pixel is valid in both views.
    """
    m1_l, m2_l = _float_remap_maps(maps[0], maps[1])
    m1_r, m2_r = _float_remap_maps(maps[2], maps[3])
    valid_l = _map_valid_mask(m1_l, m2_l, src_size)
    valid_r = _map_valid_mask(m1_r, m2_r, src_size)
    if valid_l.shape != valid_r.shape:
        hh = min(valid_l.shape[0], valid_r.shape[0])
        ww = min(valid_l.shape[1], valid_r.shape[1])
        valid = valid_l[:hh, :ww] & valid_r[:hh, :ww]
    else:
        valid = valid_l & valid_r
    return _inscribed_valid_roi(valid)


def grid_coverage(
    pts: np.ndarray, image_size: tuple[int, int], cols: int = GRID_COLS, rows: int = GRID_ROWS
) -> int:
    """Count occupied cells of a ``cols x rows`` grid (default 4x3, 0..12)."""
    if pts is None or len(pts) == 0:
        return 0
    w, h = image_size
    if w <= 0 or h <= 0:
        return 0
    xy = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(xy).all(axis=1)
    xy = xy[finite]
    if len(xy) == 0:
        return 0
    gx = np.clip((xy[:, 0] * cols / w).astype(int), 0, cols - 1)
    gy = np.clip((xy[:, 1] * rows / h).astype(int), 0, rows - 1)
    return len({(int(x), int(y)) for x, y in zip(gx, gy, strict=True)})


def alignment_metrics(
    pts_left: np.ndarray,
    pts_right: np.ndarray,
    image_size: tuple[int, int],
    thresholds: AlignmentThresholds | None = None,
) -> AlignmentMetrics:
    """4x3 grid coverage, P95 of ``|dy|``, and a pass/insufficient/warn/fail verdict."""
    th = thresholds or AlignmentThresholds()
    left = np.asarray(pts_left, dtype=np.float64).reshape(-1, 2)
    right = np.asarray(pts_right, dtype=np.float64).reshape(-1, 2)
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    finite = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    left, right = left[finite], right[finite]
    match_count = len(left)
    coverage = grid_coverage(left, image_size)
    p95 = float(np.percentile(np.abs(left[:, 1] - right[:, 1]), 95)) if match_count else None
    if match_count < th.min_matches or coverage < th.min_cells:
        verdict = "insufficient"
    elif p95 is not None and p95 > th.p95_fail_px:
        verdict = "fail"
    elif p95 is not None and p95 > th.p95_warn_px:
        verdict = "warn"
    else:
        verdict = "pass"
    return AlignmentMetrics(match_count, coverage, p95, verdict, left, right)


def _match_features(rect_l: np.ndarray, rect_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY) if rect_l.ndim == 3 else rect_l
    gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY) if rect_r.ndim == 3 else rect_r
    pts_l = np.empty((0, 2), dtype=np.float32)
    pts_r = np.empty((0, 2), dtype=np.float32)
    for method in ("orb", "sift"):
        if method == "orb":
            det = cv2.ORB_create(nfeatures=2500)
            norm = cv2.NORM_HAMMING
        else:
            det = cv2.SIFT_create(nfeatures=2000)
            norm = cv2.NORM_L2
        kp1, des1 = det.detectAndCompute(gray_l, None)
        kp2, des2 = det.detectAndCompute(gray_r, None)
        if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
            continue
        knn = cv2.BFMatcher(norm).knnMatch(des1, des2, k=2)
        good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) >= 12 or method == "sift":
            pts_l = np.float32([kp1[m.queryIdx].pt for m in good])
            pts_r = np.float32([kp2[m.trainIdx].pt for m in good])
            if len(good) >= 12:
                break
    return pts_l, pts_r


def _ransac_inliers(
    pts_l: np.ndarray, pts_r: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Keep fundamental-matrix RANSAC inliers; leave matches unchanged if too few."""
    if len(pts_l) < DEFAULT_MIN_MATCHES:
        return pts_l, pts_r
    _, mask = cv2.findFundamentalMat(
        np.asarray(pts_l, dtype=np.float32),
        np.asarray(pts_r, dtype=np.float32),
        cv2.FM_RANSAC,
        RANSAC_REPROJ_PX,
        RANSAC_CONFIDENCE,
    )
    if mask is None:
        return pts_l, pts_r
    inliers = mask.ravel().astype(bool)
    if int(inliers.sum()) >= DEFAULT_MIN_MATCHES:
        return pts_l[inliers], pts_r[inliers]
    return pts_l, pts_r


def evaluate_rectified_pair(
    rect_left: np.ndarray,
    rect_right: np.ndarray,
    thresholds: AlignmentThresholds | None = None,
) -> AlignmentMetrics:
    """Match features on a rectified pair and return alignment metrics.

    Geometric outliers are rejected with the same fundamental-matrix RANSAC used
    by ``stereo_qa._match_and_measure``. ``alignment_metrics`` itself stays pure.
    """
    if rect_left.shape[:2] != rect_right.shape[:2]:
        empty = np.empty((0, 2), dtype=np.float64)
        return AlignmentMetrics(0, 0, None, "insufficient", empty, empty)
    pts_l, pts_r = _match_features(rect_left, rect_right)
    pts_l, pts_r = _ransac_inliers(pts_l, pts_r)
    h, w = rect_left.shape[:2]
    return alignment_metrics(pts_l, pts_r, (w, h), thresholds)
