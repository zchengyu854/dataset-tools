"""Double Sphere camera model: validation, projection, unprojection, and stereo rectification."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

DS_PARAM_ORDER = ("xi", "alpha", "fx", "fy", "cx", "cy")
_EPS = 1e-12


def ds_invalid_message(camera_name: str, detail: str) -> str:
    """Unified invalid Double Sphere calibration message used by audit, inspect, and projection."""
    return f"{camera_name} 的 double_sphere 标定无效: {detail}"


def validate_ds_params(
    xi: Any,
    alpha: Any,
    fx: Any,
    fy: Any,
    cx: Any,
    cy: Any,
    *,
    camera_name: str = "camera",
    distortion_model: str | None = None,
    distortion: Any = None,
    param_count: int | None = None,
) -> str | None:
    """Return a unified error message, or None when the Double Sphere parameters are valid.

    Kalibr order is ``[xi, alpha, fx, fy, cx, cy]``. Valid ranges: ``-1 < xi <= 1``,
    ``0 <= alpha <= 1``, ``fx > 0``, ``fy > 0``, all finite. Distortion model must be
    ``none`` or ``zero`` and ``D`` must be empty.
    """
    if param_count is not None and param_count not in {4, 6}:
        return ds_invalid_message(
            camera_name,
            f"需要 6 个内参 [xi, alpha, fx, fy, cx, cy] 或 K 加 xi/alpha，收到 {param_count} 个",
        )
    try:
        values = [float(xi), float(alpha), float(fx), float(fy), float(cx), float(cy)]
    except (TypeError, ValueError):
        return ds_invalid_message(camera_name, "xi/alpha/fx/fy/cx/cy 必须是有限数值")
    if not np.isfinite(values).all():
        return ds_invalid_message(camera_name, "xi/alpha/fx/fy/cx/cy 含非有限值")
    xi_f, alpha_f, fx_f, fy_f, _cx_f, _cy_f = values
    if not (-1.0 < xi_f <= 1.0):
        return ds_invalid_message(camera_name, f"xi 必须满足 -1 < xi <= 1，收到 {xi_f:g}")
    if not (0.0 <= alpha_f <= 1.0):
        return ds_invalid_message(camera_name, f"alpha 必须满足 0 <= alpha <= 1，收到 {alpha_f:g}")
    if fx_f <= 0.0:
        return ds_invalid_message(camera_name, f"焦距 fx 必须为正，收到 {fx_f:g}")
    if fy_f <= 0.0:
        return ds_invalid_message(camera_name, f"焦距 fy 必须为正，收到 {fy_f:g}")
    if distortion_model is not None:
        dm = str(distortion_model).strip().lower()
        if dm not in {"none", "zero"}:
            return ds_invalid_message(
                camera_name, f"distortion_model 必须为 none 或 zero，收到 {distortion_model}"
            )
    if distortion is not None:
        d = np.asarray(distortion, dtype=float).reshape(-1)
        if d.size:
            return ds_invalid_message(
                camera_name, f"畸变系数必须为空，收到 {int(d.size)} 个"
            )
    return None


def pack_ds_params(
    xi: float, alpha: float, fx: float, fy: float, cx: float, cy: float
) -> np.ndarray:
    err = validate_ds_params(xi, alpha, fx, fy, cx, cy)
    if err is not None:
        raise ValueError(err)
    return np.array([xi, alpha, fx, fy, cx, cy], dtype=np.float64)


def _as_params(params: Any) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float64).reshape(-1)
    if arr.size != 6:
        raise ValueError(ds_invalid_message("camera", f"需要 6 个内参，收到 {arr.size} 个"))
    err = validate_ds_params(*arr.tolist())
    if err is not None:
        raise ValueError(err)
    return arr


def ds_domain_weights(xi: float, alpha: float) -> tuple[float, float]:
    """Usenko valid-domain weights ``w1``, ``w2``."""
    if alpha <= 0.5:
        w1 = alpha / (1.0 - alpha) if alpha < 1.0 else np.inf
    else:
        w1 = (1.0 - alpha) / alpha
    denom = np.sqrt(2.0 * w1 * xi + xi * xi + 1.0)
    w2 = (w1 + xi) / denom if denom > 0 else 0.0
    return float(w1), float(w2)


def project_points(
    xyz: np.ndarray, params: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points with the Double Sphere model.

    Returns ``(uv, valid)``. Invalid / out-of-domain points have NaN pixels.
    """
    p = _as_params(params)
    xi, alpha, fx, fy, cx, cy = (float(v) for v in p)
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
    valid = np.zeros(len(pts), dtype=bool)
    if len(pts) == 0:
        return uv, valid

    finite = np.isfinite(pts).all(axis=1)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    d1 = np.sqrt(x * x + y * y + z * z)
    k = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + k * k)
    denom = alpha * d2 + (1.0 - alpha) * k
    _w1, w2 = ds_domain_weights(xi, alpha)
    in_domain = finite & (d1 > _EPS) & (denom > _EPS) & (z > -w2 * d1)
    if in_domain.any():
        inv = 1.0 / denom[in_domain]
        uv[in_domain, 0] = fx * x[in_domain] * inv + cx
        uv[in_domain, 1] = fy * y[in_domain] * inv + cy
        finite_uv = np.isfinite(uv[in_domain]).all(axis=1)
        idx = np.flatnonzero(in_domain)
        valid[idx[finite_uv]] = True
        uv[idx[~finite_uv]] = np.nan
    return uv, valid


def unproject_points(
    uv: np.ndarray, params: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject pixels to unit rays. Returns ``(xyz, valid)``."""
    p = _as_params(params)
    xi, alpha, fx, fy, cx, cy = (float(v) for v in p)
    pix = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    xyz = np.full((len(pix), 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(pix), dtype=bool)
    if len(pix) == 0:
        return xyz, valid

    finite = np.isfinite(pix).all(axis=1)
    mx = (pix[:, 0] - cx) / fx
    my = (pix[:, 1] - cy) / fy
    r2 = mx * mx + my * my
    ok = finite.copy()
    if alpha > 0.5:
        ok &= r2 < (1.0 / (2.0 * alpha - 1.0) - 1e-12)
    sqrt_arg = 1.0 - (2.0 * alpha - 1.0) * r2
    ok &= sqrt_arg >= 0.0
    sqrt_arg = np.maximum(sqrt_arg, 0.0)
    mz_den = alpha * np.sqrt(sqrt_arg) + (1.0 - alpha)
    ok &= np.abs(mz_den) > _EPS
    mz = np.zeros_like(r2)
    mz[ok] = (1.0 - alpha * alpha * r2[ok]) / mz_den[ok]
    mz2 = mz * mz
    inner = mz2 + (1.0 - xi * xi) * r2
    ok &= inner >= 0.0
    inner = np.maximum(inner, 0.0)
    scale_den = mz2 + r2
    ok &= scale_den > _EPS
    scale = np.zeros_like(r2)
    scale[ok] = (mz[ok] * xi + np.sqrt(inner[ok])) / scale_den[ok]
    xyz[ok, 0] = mx[ok] * scale[ok]
    xyz[ok, 1] = my[ok] * scale[ok]
    xyz[ok, 2] = mz[ok] * scale[ok] - xi
    norms = np.linalg.norm(xyz, axis=1)
    ok &= np.isfinite(xyz).all(axis=1) & (norms > _EPS)
    xyz[ok] /= norms[ok, None]
    valid = ok
    xyz[~valid] = np.nan
    return xyz, valid


def virtual_pinhole_K(params: Any) -> np.ndarray:
    """Central-ray virtual pinhole intrinsics for a Double Sphere camera."""
    p = _as_params(params)
    xi, _alpha, fx, fy, cx, cy = (float(v) for v in p)
    scale = 1.0 + xi
    return np.array(
        [[fx / scale, 0.0, cx], [0.0, fy / scale, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def stereo_rectify_ds(
    params_l: Any,
    params_r: Any,
    image_size: tuple[int, int],
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rectify a Double Sphere stereo pair onto a virtual pinhole (OpenCV T_rl).

    ``alpha`` in ``[0, 1]`` follows OpenCV: 0 keeps only valid pixels, 1 keeps the
    full field of view. ``P2[0, 3] = f * tx``.
    """
    if not np.isfinite(alpha) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"校正 alpha 必须在 [0, 1]，收到 {alpha!r}")
    K1 = virtual_pinhole_K(params_l)
    K2 = virtual_pinhole_K(params_r)
    w, h = image_size
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K1,
        np.zeros(5, dtype=np.float64),
        K2,
        np.zeros(5, dtype=np.float64),
        (int(w), int(h)),
        np.ascontiguousarray(R_rl, dtype=np.float64).reshape(3, 3),
        np.ascontiguousarray(t_rl, dtype=np.float64).reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=float(alpha),
    )
    return (
        np.asarray(R1, dtype=np.float64),
        np.asarray(R2, dtype=np.float64),
        np.asarray(P1, dtype=np.float64),
        np.asarray(P2, dtype=np.float64),
    )


def build_ds_rectify_map(
    params: Any,
    R: np.ndarray,
    P: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map each rectified virtual-pinhole pixel back into the original DS image.

    Pixels whose source ray is outside the DS valid domain are written as ``-1``
    so ``cv2.remap`` treats them as outside the image.
    """
    w, h = int(image_size[0]), int(image_size[1])
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    ones = np.ones(uu.size, dtype=np.float64)
    pixels = np.column_stack((uu.ravel(), vv.ravel(), ones))
    K_rect = np.asarray(P, dtype=np.float64)[:3, :3]
    R_rect = np.asarray(R, dtype=np.float64).reshape(3, 3)
    rays_rect = pixels @ np.linalg.inv(K_rect).T
    rays_raw = rays_rect @ R_rect
    uv, valid = project_points(rays_raw, params)
    map_x = np.full(uu.size, -1.0, dtype=np.float32)
    map_y = np.full(uu.size, -1.0, dtype=np.float32)
    map_x[valid] = uv[valid, 0].astype(np.float32)
    map_y[valid] = uv[valid, 1].astype(np.float32)
    return map_x.reshape(h, w), map_y.reshape(h, w)


def params_from_camera(cam: Any) -> np.ndarray | None:
    """Read ``[xi, alpha, fx, fy, cx, cy]`` from a CameraIntrinsics-like object."""
    extra = getattr(cam, "extra_params", None) or {}
    if "xi" not in extra or "alpha" not in extra:
        return None
    K = np.asarray(cam.K, dtype=np.float64).reshape(3, 3)
    return np.array(
        [
            float(extra["xi"]),
            float(extra["alpha"]),
            float(K[0, 0]),
            float(K[1, 1]),
            float(K[0, 2]),
            float(K[1, 2]),
        ],
        dtype=np.float64,
    )


def camera_ds_error(cam: Any) -> str | None:
    """Validate a parsed camera record. ``None`` means the camera is not DS or is valid."""
    model = str(getattr(cam, "camera_model", "") or "").strip().lower()
    if model not in {"double_sphere", "ds", "double-sphere", "doublesphere"}:
        return None
    extra = getattr(cam, "extra_params", None) or {}
    name = str(getattr(cam, "name", "camera"))
    count = int(getattr(cam, "intrinsics_param_count", 0) or 0)
    if "xi" not in extra or "alpha" not in extra:
        if count not in {4, 6}:
            return ds_invalid_message(
                name,
                f"需要 6 个内参 [xi, alpha, fx, fy, cx, cy] 或 K 加 xi/alpha，收到 {count} 个",
            )
        return ds_invalid_message(name, "缺少 xi/alpha 参数")
    K = np.asarray(cam.K, dtype=np.float64).reshape(3, 3)
    return validate_ds_params(
        extra["xi"],
        extra["alpha"],
        K[0, 0],
        K[1, 1],
        K[0, 2],
        K[1, 2],
        camera_name=name,
        distortion_model=getattr(cam, "distortion_model", None),
        distortion=getattr(cam, "D", []),
        param_count=count if count else None,
    )
