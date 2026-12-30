"""Module 2: Multi-format stereo calibration parser, baseline calculation, and rectifier registry."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.double_sphere import camera_ds_error
from dataset_tools.analysis.stereo.models import (
    CalibrationReport,
    CameraIntrinsics,
    Finding,
    Findings,
)

# Plugin hook for custom camera models (e.g., Double Sphere / EUCM / Omni rectifiers)
RectifierPlugin = Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
RECTIFIER_REGISTRY: dict[str, RectifierPlugin] = {}


def register_rectifier(model_key: str, fn: RectifierPlugin) -> None:
    """Register a custom rectification map builder for an extended camera model."""
    RECTIFIER_REGISTRY[model_key.lower()] = fn


def _normalize_models(camera_model: str | None, distortion_model: str | None) -> tuple[str, str]:
    cm = (camera_model or "pinhole").strip().lower()
    dm = (distortion_model or "radtan").strip().lower()

    if cm in {"kb", "kb4", "kannala_brandt", "kannala-brandt", "equidistant", "fisheye"} or dm in {
        "equidistant",
        "kannala_brandt",
        "kannala-brandt",
        "kb4",
        "fisheye",
    }:
        cm = "fisheye"
        dm = "equidistant"
    elif cm in {"ds", "double_sphere", "double-sphere", "doublesphere"} or dm in {
        "ds",
        "double_sphere",
        "double-sphere",
        "doublesphere",
    }:
        cm = "double_sphere"
        if dm in {"radtan", "ds", "double_sphere", "double-sphere", "doublesphere"}:
            dm = "none"
    elif cm in {"eucm", "extended_unified", "ucm"}:
        dm = dm if dm != "radtan" else "none"
    elif cm in {"omni", "mei", "catadioptric"}:
        cm = "omni"
    elif dm in {"plumb_bob", "radial_tangential", "radial-tangential", "brown_conrady", "radtan"}:
        dm = "radtan"
    return cm, dm


def _rectify_capability(camera_model: str, distortion_model: str) -> tuple[bool, str | None]:
    if camera_model == "pinhole" and distortion_model in {
        "radtan",
        "rational_polynomial",
        "none",
        "zero",
    }:
        return True, "opencv_pinhole"
    if camera_model == "fisheye" or distortion_model == "equidistant":
        return True, "opencv_fisheye"
    if camera_model in RECTIFIER_REGISTRY:
        return True, f"plugin:{camera_model}"
    if camera_model == "double_sphere" and distortion_model in {"none", "zero"}:
        return True, "native_double_sphere"
    return False, None


def _as_3x3(val: Any) -> list[list[float]]:
    arr = np.asarray(val, dtype=float)
    if arr.size == 9:
        arr = arr.reshape(3, 3)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 matrix, got shape {arr.shape}")
    return arr.tolist()


def _as_vec(val: Any) -> list[float]:
    arr = np.asarray(val, dtype=float).reshape(-1)
    return [float(x) for x in arr]


def _parse_resolution(value: Any, field: str) -> tuple[int, int]:
    error = ValueError(f"{field} 必须是两个正整数，收到 {value!r}")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise error
    dims = []
    for item in value:
        if isinstance(item, bool):
            raise error
        if isinstance(item, str):
            try:
                item = int(item)
            except ValueError:
                raise error from None
        elif isinstance(item, float) and item.is_integer():
            item = int(item)
        if not isinstance(item, int) or item <= 0:
            raise error
        dims.append(item)
    return dims[0], dims[1]


def _intrinsics_from_list(
    name: str,
    camera_model: str,
    distortion_model: str,
    intrinsics: list[float],
    distortion: list[float],
    resolution: tuple[int, int],
) -> CameraIntrinsics:
    cm, dm = _normalize_models(camera_model, distortion_model)
    extra: dict[str, Any] = {}
    raw_K: list[list[float]] | None = None
    if cm == "double_sphere" and len(intrinsics) == 6:
        # Kalibr double sphere order: [xi, alpha, fx, fy, cx, cy]
        extra["xi"] = float(intrinsics[0])
        extra["alpha"] = float(intrinsics[1])
        fx, fy, cx, cy = [float(x) for x in intrinsics[2:6]]
        k_count = 6
    elif cm == "double_sphere" and len(intrinsics) != 6:
        padded = [float(x) for x in intrinsics] + [0.0, 0.0, 0.0, 0.0]
        fx, fy, cx, cy = padded[0], padded[1], padded[2], padded[3]
        k_count = len(intrinsics)
    elif cm in {"eucm"} and len(intrinsics) >= 6:
        # Kalibr EUCM order: [alpha, beta, fx, fy, cx, cy]
        extra["alpha"] = float(intrinsics[0])
        extra["beta"] = float(intrinsics[1])
        fx, fy, cx, cy = [float(x) for x in intrinsics[2:6]]
        k_count = 6
    elif cm in {"omni", "ucm"} and len(intrinsics) >= 5:
        # Kalibr omni order: [xi, fx, fy, cx, cy]
        extra["xi"] = float(intrinsics[0])
        fx, fy, cx, cy = [float(x) for x in intrinsics[1:5]]
        k_count = 5
    elif len(intrinsics) == 9:
        mat = np.asarray(intrinsics, dtype=float).reshape(3, 3)
        raw_K = mat.tolist()
        fx, fy, cx, cy = float(mat[0, 0]), float(mat[1, 1]), float(mat[0, 2]), float(mat[1, 2])
        k_count = 4
    elif len(intrinsics) >= 4:
        fx, fy, cx, cy = [float(x) for x in intrinsics[:4]]
        k_count = len(intrinsics)
    else:
        raise ValueError(f"Unsupported intrinsics vector length ({len(intrinsics)}) for {name}")

    K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    D = [float(x) for x in distortion]
    cam = CameraIntrinsics(
        name=name,
        camera_model=cm,
        distortion_model=dm,
        width=int(resolution[0]),
        height=int(resolution[1]),
        K=K,
        D=D,
        intrinsics_param_count=k_count,
        distortion_param_count=len(D),
        total_param_count=k_count + len(D),
        extra_params=extra,
    )
    cam._raw_K = raw_K
    return cam


def _compute_baseline(
    t: list[float],
    requested_unit: str,
    file_unit_hint: str | None = None,
) -> tuple[float, float, str, list[str]]:
    notes: list[str] = []
    raw_norm = float(np.linalg.norm(np.asarray(t, dtype=float)))
    unit = requested_unit if requested_unit in ("m", "mm") else (file_unit_hint or "auto")
    if unit == "mm":
        return raw_norm / 1000.0, raw_norm, "mm", notes
    if unit == "m":
        return raw_norm, raw_norm, "m", notes
    # Auto heuristic: stereo camera baselines are typically 0.02 m .. 3.0 m; >5.0 strongly indicates mm
    if raw_norm > 5.0:
        notes.append(
            f"Translation norm is {raw_norm:.3f} (> 5.0); auto-interpreted as millimeters -> "
            f"baseline {raw_norm / 1000.0:.4f} m (override with --translation-unit m if truly meters)."
        )
        return raw_norm / 1000.0, raw_norm, "mm", notes
    return raw_norm, raw_norm, "m", notes


def _parse_kalibr_camchain(data: dict[str, Any], config: AuditConfig) -> CalibrationReport:
    cam0 = data["cam0"]
    cam1 = data["cam1"]

    res0 = _parse_resolution(cam0["resolution"], "cam0.resolution")
    res1 = _parse_resolution(cam1["resolution"], "cam1.resolution")
    left = _intrinsics_from_list(
        "cam0",
        cam0.get("camera_model", "pinhole"),
        cam0.get("distortion_model", "radtan"),
        cam0["intrinsics"],
        cam0.get("distortion_coeffs", []),
        res0,
    )
    right = _intrinsics_from_list(
        "cam1",
        cam1.get("camera_model", "pinhole"),
        cam1.get("distortion_model", "radtan"),
        cam1["intrinsics"],
        cam1.get("distortion_coeffs", []),
        res1,
    )

    T = np.asarray(cam1["T_cn_cnm1"], dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 T_cn_cnm1 in Kalibr camchain, got {T.shape}")
    R = T[:3, :3].tolist()
    t = T[:3, 3].tolist()

    conv = config.effective_extrinsics_convention()
    if conv == "auto":
        conv = "T_rl"  # Kalibr T_cn_cnm1 maps points from cam0 (left) into cam1 (right)

    baseline_m, raw_norm, unit_used, notes = _compute_baseline(
        t, config.effective_translation_unit(), data.get("translation_unit")
    )
    rectifiable, backend = _rectify_capability(left.camera_model, left.distortion_model)
    if not rectifiable:
        notes.append(
            f"Model '{left.camera_model}/{left.distortion_model}' parsed successfully, "
            "but OpenCV stereoRectify is unavailable. Register a plugin via "
            "dataset_tools.analysis.stereo.calibration.register_rectifier() to enable custom rectification."
        )

    return CalibrationReport(
        format_detected="kalibr_camchain",
        camera_model=left.camera_model,
        distortion_model=left.distortion_model,
        left=left,
        right=right,
        R=R,
        t=t,
        extrinsics_convention=conv,
        baseline_m=baseline_m,
        raw_translation_norm=raw_norm,
        translation_unit_assumed=unit_used,
        rectifiable=rectifiable,
        rectify_backend=backend,
        notes=notes,
    )


def _get_first(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _parse_camera_dict(
    name: str,
    cam: dict[str, Any],
    fallback_res: tuple[int, int] | None,
    fallback_cm: str | None,
    fallback_dm: str | None,
) -> CameraIntrinsics:
    cm = _get_first(cam, ["camera_model", "model", "projection_model"], fallback_cm or "pinhole")
    dm = _get_first(cam, ["distortion_model", "dist_model"], fallback_dm or "radtan")

    res_key = next((k for k in ("resolution", "image_size", "size") if cam.get(k) is not None), None)
    if res_key is not None:
        res = _parse_resolution(cam[res_key], f"{name}.{res_key}")
    elif "width" in cam and "height" in cam:
        res = _parse_resolution([cam["width"], cam["height"]], f"{name}.width/height")
    elif "image_width" in cam and "image_height" in cam:
        res = _parse_resolution(
            [cam["image_width"], cam["image_height"]], f"{name}.image_width/image_height"
        )
    elif fallback_res is not None:
        res = fallback_res
    else:
        raise ValueError(f"Missing image resolution for camera '{name}'")

    D_raw = _get_first(
        cam,
        ["D", "d", "dist_coeffs", "distortion_coeffs", "distortion_coefficients", "distortion"],
        [],
    )
    if isinstance(D_raw, dict) and "data" in D_raw:
        D_raw = D_raw["data"]
    D = _as_vec(D_raw) if D_raw is not None and len(np.asarray(D_raw).reshape(-1)) > 0 else []

    K_raw = _get_first(cam, ["K", "k", "camera_matrix", "M", "intrinsics_matrix"])
    if isinstance(K_raw, dict) and "data" in K_raw:
        K_raw = K_raw["data"]
    if K_raw is not None:
        K = _as_3x3(K_raw)
        cm_n, dm_n = _normalize_models(cm, dm)
        parsed = CameraIntrinsics(
            name=name,
            camera_model=cm_n,
            distortion_model=dm_n,
            width=res[0],
            height=res[1],
            K=K,
            D=D,
            intrinsics_param_count=4,
            distortion_param_count=len(D),
            total_param_count=4 + len(D),
        )
        return _attach_ds_extra(parsed, cam)

    intr_raw = _get_first(cam, ["intrinsics"])
    if intr_raw is not None:
        return _attach_ds_extra(
            _intrinsics_from_list(name, cm, dm, _as_vec(intr_raw), D, res), cam
        )

    if all(k in cam for k in ("fx", "fy", "cx", "cy")):
        return _attach_ds_extra(
            _intrinsics_from_list(
                name, cm, dm, [cam["fx"], cam["fy"], cam["cx"], cam["cy"]], D, res
            ),
            cam,
        )
    raise ValueError(f"Could not find intrinsics (K / intrinsics / fx,fy,cx,cy) for '{name}'")


def _parse_generic_mapping(
    data: dict[str, Any], fmt: str, config: AuditConfig
) -> CalibrationReport:
    mapping = config.profile.calib_mapping
    left_key = mapping.get("left", "left")
    right_key = mapping.get("right", "right")

    global_cm = _get_first(data, ["camera_model", "model"])
    global_dm = _get_first(data, ["distortion_model", "dist_model"])
    res_key = next((k for k in ("resolution", "image_size") if data.get(k) is not None), None)
    fallback_res: tuple[int, int] | None = None
    if res_key is not None:
        fallback_res = _parse_resolution(data[res_key], res_key)
    elif "image_width" in data and "image_height" in data:
        fallback_res = _parse_resolution(
            [data["image_width"], data["image_height"]], "image_width/image_height"
        )
    elif "width" in data and "height" in data:
        fallback_res = _parse_resolution([data["width"], data["height"]], "width/height")

    # Nested left/right schema
    left_dict = _get_first(data, [left_key, "left", "cam_left", "camera_left", "cam0"])
    right_dict = _get_first(data, [right_key, "right", "cam_right", "camera_right", "cam1"])

    if isinstance(left_dict, dict) and isinstance(right_dict, dict):
        left = _parse_camera_dict("left", left_dict, fallback_res, global_cm, global_dm)
        right = _parse_camera_dict("right", right_dict, fallback_res, global_cm, global_dm)
    else:
        # Flat schema (K1/D1/K2/D2 or M1/D1/M2/D2)
        k1 = _get_first(data, ["K1", "M1", "K_left", "camera_matrix_left", "camera_matrix_0"])
        k2 = _get_first(data, ["K2", "M2", "K_right", "camera_matrix_right", "camera_matrix_1"])
        d1 = _get_first(data, ["D1", "D_left", "dist_coeffs_left", "distortion_left"], [])
        d2 = _get_first(data, ["D2", "D_right", "dist_coeffs_right", "distortion_right"], [])
        if k1 is None or k2 is None:
            raise ValueError("Calibration file missing stereo left/right camera intrinsics.")
        if fallback_res is None:
            raise ValueError("Calibration file missing image resolution / width & height.")
        left = _parse_camera_dict(
            "left", {"K": k1, "D": d1}, fallback_res, global_cm, global_dm
        )
        right = _parse_camera_dict(
            "right", {"K": k2, "D": d2}, fallback_res, global_cm, global_dm
        )

    # Extrinsics R, t or 4x4 T
    R: list[list[float]] | None = None
    t: list[float] | None = None
    conv = config.effective_extrinsics_convention()
    ext = data.get("extrinsics") if isinstance(data.get("extrinsics"), dict) else data
    t_rl_keys = ("T_rl", "T_cn_cnm1", "T_right_from_left", "T_right_left", "T_r_l", "T_cam1_cam0", "T_1_0")
    t_lr_keys = ("T_lr", "T_left_from_right", "T_left_right", "T_l_r", "T_cam0_cam1", "T_0_1")
    t_rl_val = _get_first(ext, list(t_rl_keys))
    t_lr_val = _get_first(ext, list(t_lr_keys))
    if t_rl_val is not None:
        T = np.asarray(t_rl_val, dtype=float).reshape(4, 4)
        R, t = T[:3, :3].tolist(), T[:3, 3].tolist()
        if conv == "auto":
            conv = "T_rl"
    elif t_lr_val is not None:
        T = np.asarray(t_lr_val, dtype=float).reshape(4, 4)
        R, t = T[:3, :3].tolist(), T[:3, 3].tolist()
        if conv == "auto":
            conv = "T_lr"
    else:
        r_raw = _get_first(ext, ["R", "R_rl", "R_lr", "rotation", "rot"])
        t_raw = _get_first(ext, ["T", "t", "t_rl", "t_lr", "translation", "trans"])
        if isinstance(r_raw, dict) and "data" in r_raw:
            r_raw = r_raw["data"]
        if isinstance(t_raw, dict) and "data" in t_raw:
            t_raw = t_raw["data"]
        if r_raw is not None:
            R = _as_3x3(r_raw)
        if t_raw is not None:
            t = _as_vec(t_raw)[:3]
        if conv == "auto":
            conv = "T_lr" if ("R_lr" in ext or "t_lr" in ext) else "T_rl"

    # Fallback: rectified calibration declaring scalar baseline_m without explicit matrix
    if (R is None or t is None) and ("baseline_m" in data or "baseline" in data):
        b_val = float(data.get("baseline_m", data.get("baseline")))
        R = R or np.eye(3).tolist()
        t = t or [-abs(b_val), 0.0, 0.0]
        if conv == "auto":
            conv = "T_rl"

    # If file explicitly indicates null distortion / pre-rectified with empty D, label distortion_model="none"
    if (data.get("rectified") is True or ("distortion" in data and data.get("distortion") is None)) and not left.D and not right.D:
        left.distortion_model = "none"
        right.distortion_model = "none"

    notes: list[str] = []
    baseline_m = None
    raw_norm = None
    unit_used = "m"
    if t is not None:
        file_unit = _get_first(
            ext, ["translation_unit", "unit", "units"], data.get("translation_unit")
        )
        baseline_m, raw_norm, unit_used, notes = _compute_baseline(
            t, config.effective_translation_unit(), file_unit
        )

    rectifiable, backend = _rectify_capability(left.camera_model, left.distortion_model)
    if R is None or t is None:
        rectifiable = False
        backend = None
        notes.append("Missing stereo extrinsics (R, t); cannot perform stereo rectification.")
    elif not rectifiable:
        notes.append(
            f"Model '{left.camera_model}/{left.distortion_model}' parsed successfully, "
            "but OpenCV stereoRectify is unavailable."
        )

    return CalibrationReport(
        format_detected=fmt,
        camera_model=left.camera_model,
        distortion_model=left.distortion_model,
        left=left,
        right=right,
        R=R,
        t=t,
        extrinsics_convention=conv,
        baseline_m=baseline_m,
        raw_translation_norm=raw_norm,
        translation_unit_assumed=unit_used,
        rectifiable=rectifiable,
        rectify_backend=backend,
        notes=notes,
    )


def _parse_opencv_filestorage(path: Path, config: AuditConfig) -> CalibrationReport:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f"OpenCV FileStorage failed to open {path}")
    try:
        def _read_mat(names: list[str]) -> np.ndarray | None:
            for n in names:
                node = fs.getNode(n)
                if not node.empty():
                    mat = node.mat()
                    if mat is not None:
                        return mat
            return None

        def _read_str(names: list[str]) -> str | None:
            for n in names:
                node = fs.getNode(n)
                if not node.empty() and node.isString():
                    return node.string()
            return None

        def _read_int(names: list[str]) -> int | None:
            for n in names:
                node = fs.getNode(n)
                if not node.empty() and (node.isInt() or node.isReal()):
                    return int(node.real())
            return None

        data: dict[str, Any] = {}
        k1 = _read_mat(["K1", "M1", "camera_matrix_left", "K_left", "LEFT.K"])
        k2 = _read_mat(["K2", "M2", "camera_matrix_right", "K_right", "RIGHT.K"])
        d1 = _read_mat(["D1", "dist_coeffs_left", "D_left", "LEFT.D"])
        d2 = _read_mat(["D2", "dist_coeffs_right", "D_right", "RIGHT.D"])
        R = _read_mat(["R", "R_rl", "rotation"])
        T = _read_mat(["T", "t", "T_rl", "translation"])

        if k1 is not None:
            data["K1"] = k1.tolist()
        if k2 is not None:
            data["K2"] = k2.tolist()
        if d1 is not None:
            data["D1"] = d1.reshape(-1).tolist()
        if d2 is not None:
            data["D2"] = d2.reshape(-1).tolist()
        if R is not None:
            data["R"] = R.tolist()
        if T is not None:
            data["T"] = T.reshape(-1).tolist()

        w = _read_int(["image_width", "width", "LEFT.width"])
        h = _read_int(["image_height", "height", "LEFT.height"])
        size_node = fs.getNode("image_size")
        if not size_node.empty() and size_node.isSeq() and size_node.size() >= 2:
            w = int(size_node.at(0).real())
            h = int(size_node.at(1).real())
        if w is not None and h is not None:
            data["resolution"] = [w, h]

        cm = _read_str(["camera_model", "model"])
        dm = _read_str(["distortion_model", "dist_model"])
        if cm:
            data["camera_model"] = cm
        if dm:
            data["distortion_model"] = dm
        unit = _read_str(["translation_unit", "unit"])
        if unit:
            data["translation_unit"] = unit
    finally:
        fs.release()

    return _parse_generic_mapping(data, "opencv_filestorage", config)


def _parse_kitti_txt(path: Path, config: AuditConfig) -> CalibrationReport:
    kv: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val_str = line.split(":", 1)
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", val_str)]
        if nums:
            kv[key.strip()] = nums

    # Format A: KITTI raw calib_cam_to_cam.txt (K_00, D_00, S_00, K_01, D_01, S_01, R_01, T_01)
    if "K_00" in kv and "K_01" in kv:
        res0 = (int(kv["S_00"][0]), int(kv["S_00"][1])) if "S_00" in kv else (1242, 375)
        res1 = (int(kv["S_01"][0]), int(kv["S_01"][1])) if "S_01" in kv else res0
        left = _intrinsics_from_list("cam_00", "pinhole", "radtan", kv["K_00"], kv.get("D_00", []), res0)
        right = _intrinsics_from_list("cam_01", "pinhole", "radtan", kv["K_01"], kv.get("D_01", []), res1)
        R = _as_3x3(kv["R_01"]) if "R_01" in kv else np.eye(3).tolist()
        t = kv["T_01"][:3] if "T_01" in kv else [0.0, 0.0, 0.0]
        baseline_m, raw_norm, unit_used, notes = _compute_baseline(
            t, config.effective_translation_unit()
        )
        return CalibrationReport(
            format_detected="kitti_cam_to_cam_txt",
            camera_model="pinhole",
            distortion_model="radtan",
            left=left,
            right=right,
            R=R,
            t=t,
            extrinsics_convention="T_rl",
            baseline_m=baseline_m,
            raw_translation_norm=raw_norm,
            translation_unit_assumed=unit_used,
            rectifiable=True,
            rectify_backend="opencv_pinhole",
            notes=notes,
        )

    # Format B: KITTI odometry calib.txt (P0/P1 or P2/P3 3x4 projection matrices)
    p_left_key, p_right_key = ("P2", "P3") if ("P2" in kv and "P3" in kv) else ("P0", "P1")
    if p_left_key not in kv or p_right_key not in kv:
        raise ValueError(f"Unrecognized TXT calibration format in {path.name}")
    P_l = np.asarray(kv[p_left_key], dtype=float).reshape(3, 4)
    P_r = np.asarray(kv[p_right_key], dtype=float).reshape(3, 4)
    K_l = P_l[:, :3]
    K_r = P_r[:, :3]
    fx = float(K_r[0, 0])
    # For rectified KITTI projection matrices, P_r[0, 3] = -fx * baseline (with tx_l accounted)
    tx_l = float(P_l[0, 3]) / float(K_l[0, 0])
    tx_r = float(P_r[0, 3]) / fx
    t = [tx_r - tx_l, 0.0, 0.0]
    res = (int(kv["S_rect_00"][0]), int(kv["S_rect_00"][1])) if "S_rect_00" in kv else (
        round(float(K_l[0, 2]) * 2),
        round(float(K_l[1, 2]) * 2),
    )
    left = CameraIntrinsics(
        name=p_left_key,
        camera_model="pinhole",
        distortion_model="none",
        width=res[0],
        height=res[1],
        K=K_l.tolist(),
        D=[0.0, 0.0, 0.0, 0.0, 0.0],
        intrinsics_param_count=4,
        distortion_param_count=0,
        total_param_count=4,
    )
    right = CameraIntrinsics(
        name=p_right_key,
        camera_model="pinhole",
        distortion_model="none",
        width=res[0],
        height=res[1],
        K=K_r.tolist(),
        D=[0.0, 0.0, 0.0, 0.0, 0.0],
        intrinsics_param_count=4,
        distortion_param_count=0,
        total_param_count=4,
    )
    baseline_m, raw_norm, unit_used, notes = _compute_baseline(
        t, config.effective_translation_unit()
    )
    return CalibrationReport(
        format_detected="kitti_projection_txt",
        camera_model="pinhole",
        distortion_model="none",
        left=left,
        right=right,
        R=np.eye(3).tolist(),
        t=t,
        extrinsics_convention="T_rl",
        baseline_m=baseline_m,
        raw_translation_norm=raw_norm,
        translation_unit_assumed=unit_used,
        rectifiable=True,
        rectify_backend="opencv_pinhole",
        notes=notes,
    )


def _find_kalibr_container(data: dict[str, Any]) -> dict[str, Any] | None:
    """Locate a Kalibr cam0/cam1 mapping either at top level or nested under common wrapper keys."""
    if "cam0" in data and "cam1" in data and isinstance(data["cam1"], dict) and "T_cn_cnm1" in data["cam1"]:
        return data
    for key in ("cameras", "camera_imu", "stereo", "calibration"):
        sub = data.get(key)
        if isinstance(sub, dict) and "cam0" in sub and "cam1" in sub and isinstance(sub["cam1"], dict) and "T_cn_cnm1" in sub["cam1"]:
            return sub
    return None


def _ds_extra_from_mapping(cam: dict[str, Any]) -> dict[str, float]:
    extra: dict[str, float] = {}
    nested = cam.get("extra_params") if isinstance(cam.get("extra_params"), dict) else {}
    for key in ("xi", "alpha"):
        for src in (cam, nested):
            if not isinstance(src, dict):
                continue
            if src.get(key) is not None:
                extra[key] = float(src[key])
                break
            alt = f"ds_{key}"
            if src.get(alt) is not None:
                extra[key] = float(src[alt])
                break
    return extra


def _attach_ds_extra(parsed: CameraIntrinsics, cam: dict[str, Any]) -> CameraIntrinsics:
    if parsed.camera_model != "double_sphere":
        return parsed
    extra = dict(parsed.extra_params)
    extra.update(_ds_extra_from_mapping(cam))
    parsed.extra_params = extra
    return parsed


def double_sphere_report_error(report: CalibrationReport | None) -> str | None:
    """Return the unified invalid-DS message for a parsed stereo report, if any."""
    if report is None:
        return None
    for cam in (report.left, report.right):
        if cam is None:
            continue
        err = camera_ds_error(cam)
        if err is not None:
            return err
    return None


def inspect_calibration(
    calib_path: Path | None, config: AuditConfig
) -> tuple[CalibrationReport | None, list[Finding]]:
    """Parse calibration file and return CalibrationReport + audit findings."""
    findings = Findings()
    if calib_path is None:
        findings.fail("calibration", "CALIB_MISSING", "未发现标定文件（可用 --calib 或 profile.yaml 手动指定）。")
        return None, findings

    try:
        ext = calib_path.suffix.lower()
        raw_head = calib_path.read_text(encoding="utf-8", errors="ignore")[:512]
        if ext == ".xml" or "%YAML" in raw_head or "!!opencv-matrix" in raw_head:
            report = _parse_opencv_filestorage(calib_path, config)
        elif ext == ".json":
            data = json.loads(calib_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON calibration root must be an object.")
            kalibr_sub = _find_kalibr_container(data)
            if kalibr_sub is not None:
                report = _parse_kalibr_camchain(kalibr_sub, config)
                report.format_detected = "kalibr_json"
            else:
                report = _parse_generic_mapping(data, "json", config)
        elif ext in {".yaml", ".yml"}:
            data = yaml.safe_load(calib_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("YAML calibration root must be a mapping.")
            kalibr_sub = _find_kalibr_container(data)
            if kalibr_sub is not None:
                report = _parse_kalibr_camchain(kalibr_sub, config)
            else:
                report = _parse_generic_mapping(data, "yaml", config)
        elif ext == ".txt":
            report = _parse_kitti_txt(calib_path, config)
        else:
            raise ValueError(f"Unsupported calibration file extension: {ext}")
        report.path = str(calib_path)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, json.JSONDecodeError, cv2.error) as exc:
        findings.fail("calibration", "CALIB_PARSE_ERROR", f"标定文件解析失败 ({calib_path.name}): {exc}")
        return None, findings

    if report.translation_unit_assumed == "mm" and config.effective_translation_unit() == "auto":
        findings.warn(
            "calibration", "CALIB_TRANSLATION_UNIT_INFERRED_MM",
            f"外参平移模长为 {report.raw_translation_norm:.2f}，已自动按毫米折算基线 "
            f"{report.baseline_m:.4f} m（请核实标定单位）。",
        )

    if report.baseline_m is not None and (report.baseline_m <= 1e-5 or math.isnan(report.baseline_m)):
        findings.fail("calibration", "CALIB_ZERO_BASELINE", "标定基线长度接近 0，无法构成有效双目立体几何。")

    ds_err = double_sphere_report_error(report)
    if ds_err is not None:
        findings.fail("calibration", "CALIB_DOUBLE_SPHERE_INVALID", ds_err)
        report.rectifiable = False
        report.rectify_backend = None

    if not report.rectifiable:
        if report.R is None or report.t is None:
            findings.warn(
                "calibration", "CALIB_MISSING_EXTRINSICS",
                "标定文件缺少左右目外参（R/t 或 4x4 变换矩阵），无法执行双目校正。",
            )
        elif ds_err is None:
            findings.warn(
                "calibration", "CALIB_MODEL_NOT_OPENCV_RECTIFIABLE",
                f"标定模型 {report.camera_model}/{report.distortion_model} 已解析参数，"
                "但暂不支持直接调用 OpenCV stereoRectify（可通过 register_rectifier 注册插件）。",
            )

    return report, findings
