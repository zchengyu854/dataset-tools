"""Tests for Double Sphere projection, rectification, and shared stereo helpers."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from dataset_tools.analysis.stereo.calibration import (
    RECTIFIER_REGISTRY,
    inspect_calibration,
    register_rectifier,
)
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.double_sphere import (
    build_ds_rectify_map,
    camera_ds_error,
    ds_domain_weights,
    pack_ds_params,
    project_points,
    stereo_rectify_ds,
    unproject_points,
    validate_ds_params,
    virtual_pinhole_K,
)
from dataset_tools.analysis.stereo.projection import validate_projection_calibration_path
from dataset_tools.analysis.stereo.rectify_core import (
    AlignmentThresholds,
    alignment_metrics,
    apply_crop,
    build_rectification,
    center_crop_box,
    common_valid_roi,
    evaluate_rectified_pair,
    grid_coverage,
    to_opencv_extrinsics,
)
from dataset_tools.analysis.stereo.stereo_qa import (
    _build_rectify_maps,
    _stereo_rectify,
    _to_opencv_extrinsics,
)

W, H = 320, 240
XI, ALPHA = -0.18, 0.59
FX = FY = 260.0
CX, CY = 160.0, 120.0
PARAMS = np.array([XI, ALPHA, FX, FY, CX, CY], dtype=np.float64)
R_RL = cv2.Rodrigues(np.array([0.02, 0.05, -0.01]))[0]
T_RL = np.array([-0.12, 0.004, 0.002])


def _ref_project(xyz, params=PARAMS):
    xi, alpha, fx, fy, cx, cy = params
    x, y, z = np.asarray(xyz, dtype=float)
    d1 = np.sqrt(x * x + y * y + z * z)
    k = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + k * k)
    denom = alpha * d2 + (1.0 - alpha) * k
    w1 = alpha / (1.0 - alpha) if alpha <= 0.5 else (1.0 - alpha) / alpha
    w2 = (w1 + xi) / np.sqrt(2.0 * w1 * xi + xi * xi + 1.0)
    if d1 <= 0 or denom <= 1e-12 or z <= -w2 * d1:
        return None
    return np.array([fx * x / denom + cx, fy * y / denom + cy])


def _kalibr(intrinsics=None, distortion=None, distortion_model="none", alpha=None):
    vals = list(intrinsics or [XI, ALPHA, FX, FY, CX, CY])
    if alpha is not None:
        vals[1] = alpha
    cam = {
        "camera_model": "ds",
        "distortion_model": distortion_model,
        "intrinsics": vals,
        "distortion_coeffs": [] if distortion is None else distortion,
        "resolution": [W, H],
    }
    T = np.eye(4)
    T[:3, :3] = R_RL
    T[:3, 3] = T_RL
    return {"cam0": cam, "cam1": {**cam, "T_cn_cnm1": T.tolist()}}


def _write_yaml(tmp: Path, data, name="camchain.yaml") -> Path:
    path = tmp / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _set_both(key, value):
    def mutate(data):
        data["cam0"][key] = value
        data["cam1"][key] = value
    return mutate


def _pinhole_calib(tmp: Path, model="radtan") -> Path:
    D = {
        "radtan": [-0.12, 0.03, 0.001, -0.002, 0.0],
        "none": [],
        "equidistant": [0.02, -0.01, 0.002, -0.0005],
    }[model]
    cam = {
        "camera_model": "fisheye" if model == "equidistant" else "pinhole",
        "distortion_model": model,
        "K": [[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]],
        "D": D,
    }
    path = tmp / f"{model}.json"
    path.write_text(json.dumps({
        "resolution": [W, H], "left": cam, "right": cam,
        "R": R_RL.tolist(), "t": T_RL.tolist(), "translation_unit": "m",
    }))
    return path


def test_validate_ds_params_accepts_kalibr_ranges():
    assert validate_ds_params(*PARAMS, distortion_model="none", distortion=[], param_count=6) is None
    pack_ds_params(*PARAMS)


@pytest.mark.parametrize(
    ("kwargs", "token"),
    [
        ({"alpha": 1.2}, "alpha"),
        ({"xi": -1.0}, "xi"),
        ({"xi": -1.2}, "xi"),
        ({"fx": 0.0}, "fx"),
        ({"fy": -3.0}, "fy"),
        ({"distortion": [0.1]}, "畸变系数"),
        ({"distortion_model": "radtan"}, "distortion_model"),
        ({"param_count": 5}, "内参"),
        ({"cx": float("nan")}, "非有限值"),
    ],
)
def test_validate_ds_params_rejects_invalid(kwargs, token):
    values = {"xi": XI, "alpha": ALPHA, "fx": FX, "fy": FY, "cx": CX, "cy": CY}
    extra = {
        "distortion_model": kwargs.pop("distortion_model", "none"),
        "distortion": kwargs.pop("distortion", []),
        "param_count": kwargs.pop("param_count", 6),
    }
    values.update(kwargs)
    err = validate_ds_params(**values, **extra, camera_name="cam0")
    assert err is not None and token in err
    assert err.startswith("cam0 的 double_sphere 标定无效")


def test_project_matches_independent_formula_and_domain_boundary():
    pts = np.array([
        [0.0, 0.0, 1.0],
        [0.1, -0.05, 0.8],
        [-0.12, 0.08, 1.2],
        [0.05, 0.1, 0.9],
    ])
    uv, valid = project_points(pts, PARAMS)
    assert valid.all()
    for p, got in zip(pts, uv, strict=True):
        np.testing.assert_allclose(got, _ref_project(p), atol=1e-12)

    _w1, w2 = ds_domain_weights(XI, ALPHA)
    z_in = -w2 + 1e-4
    z_out = -w2 - 1e-4
    inside = np.array([[np.sqrt(max(0.0, 1.0 - z_in * z_in)), 0.0, z_in]])
    outside = np.array([[np.sqrt(max(0.0, 1.0 - z_out * z_out)), 0.0, z_out]])
    uv_in, v_in = project_points(inside, PARAMS)
    uv_out, v_out = project_points(outside, PARAMS)
    assert v_in[0] and np.isfinite(uv_in[0]).all()
    assert not v_out[0] and np.isnan(uv_out[0]).all()
    _origin_uv, origin_ok = project_points(np.array([[0.0, 0.0, 0.0]]), PARAMS)
    assert not origin_ok[0]


def test_unproject_round_trip():
    pts = np.array([[0.0, 0.0, 1.0], [0.2, -0.1, 1.1], [-0.15, 0.07, 0.8]])
    uv, valid = project_points(pts, PARAMS)
    assert valid.all()
    rays, ok = unproject_points(uv, PARAMS)
    assert ok.all()
    dirs = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    np.testing.assert_allclose(rays, dirs, atol=1e-9)
    uv2, valid2 = project_points(rays, PARAMS)
    assert valid2.all()
    np.testing.assert_allclose(uv2, uv, atol=1e-9)


def test_unproject_rejects_out_of_domain_pixels():
    # Far outside the image for a typical DS camera with alpha>0.5.
    rays, ok = unproject_points(np.array([[1.0e6, 1.0e6]]), PARAMS)
    assert not ok[0]
    assert np.isnan(rays[0]).all()


def test_stereo_rectify_corresponding_points_share_row_and_maps_invalidate_domain():
    R1, R2, P1, P2 = stereo_rectify_ds(PARAMS, PARAMS, (W, H), R_RL, T_RL, alpha=0.0)
    assert P1[0, 0] > 0 and P2[0, 3] < 0
    assert P2[0, 3] < 0
    X = np.array([0.04, -0.03, 1.1])
    Xr = R_RL @ X + T_RL
    pl = P1 @ np.append(R1 @ X, 1.0)
    pr = P2 @ np.append(R2 @ Xr, 1.0)
    ul, vl = pl[0] / pl[2], pl[1] / pl[2]
    ur, vr = pr[0] / pr[2], pr[1] / pr[2]
    assert abs(vl - vr) < 1e-9
    assert ul > ur

    m1, _m2 = build_ds_rectify_map(PARAMS, R1, P1, (W, H))
    assert m1.shape == (H, W)
    # Force an invalid source ray by using a huge virtual focal inverse: pixel far away.
    P_wide = P1.copy()
    P_wide[0, 0] = P_wide[1, 1] = 20.0
    bad_x, bad_y = build_ds_rectify_map(PARAMS, R1, P_wide, (W, H))
    assert np.any(bad_x < 0) and np.any(bad_y < 0)

    _, _, P1_wide, _ = stereo_rectify_ds(PARAMS, PARAMS, (W, H), R_RL, T_RL, alpha=1.0)
    assert P1_wide[0, 0] < P1[0, 0]


def test_kalibr_and_generic_json_ds_are_natively_rectifiable(tmp_path):
    kalibr = inspect_calibration(_write_yaml(tmp_path, _kalibr()), AuditConfig())[0]
    assert kalibr is not None
    assert kalibr.camera_model == "double_sphere"
    assert kalibr.rectifiable and kalibr.rectify_backend == "native_double_sphere"
    assert kalibr.left is not None and kalibr.left.extra_params["xi"] == XI
    assert kalibr.left.intrinsics_param_count == 6

    generic = {
        "resolution": [W, H],
        "camera_model": "double_sphere",
        "distortion_model": "none",
        "left": {"K": [[FX, 0, CX], [0, FY, CY], [0, 0, 1]], "xi": XI, "alpha": ALPHA, "D": []},
        "right": {"fx": FX, "fy": FY, "cx": CX, "cy": CY, "xi": XI, "alpha": ALPHA, "D": []},
        "R": R_RL.tolist(),
        "t": T_RL.tolist(),
        "translation_unit": "m",
    }
    path = tmp_path / "generic.json"
    path.write_text(json.dumps(generic), encoding="utf-8")
    report, findings = inspect_calibration(path, AuditConfig())
    assert report is not None and report.rectify_backend == "native_double_sphere"
    assert report.left is not None and report.left.extra_params["alpha"] == ALPHA
    assert report.right is not None and report.right.extra_params["xi"] == XI
    assert not any(f.severity.value == "FAIL" for f in findings)
    assert validate_projection_calibration_path(path).ok


@pytest.mark.parametrize(
    ("mutate", "token"),
    [
        (_set_both("intrinsics", [XI, 1.5, FX, FY, CX, CY]), "alpha"),
        (_set_both("intrinsics", [-1.0, ALPHA, FX, FY, CX, CY]), "xi"),
        (_set_both("distortion_coeffs", [0.0]), "畸变"),
        (_set_both("intrinsics", [XI, ALPHA, FX, FY, CX]), "内参"),
        (_set_both("intrinsics", [XI, ALPHA, 0.0, FY, CX, CY]), "fx"),
    ],
)
def test_invalid_ds_fail_message_is_shared(tmp_path, mutate, token):
    data = _kalibr()
    mutate(data)
    path = _write_yaml(tmp_path, data, "bad.yaml")
    report, findings = inspect_calibration(path, AuditConfig())
    fail = next(f for f in findings if f.code == "CALIB_DOUBLE_SPHERE_INVALID")
    assert token in fail.message
    checked = validate_projection_calibration_path(path)
    assert checked.ok is False
    assert checked.reason == fail.message
    if report is not None and report.left is not None:
        assert camera_ds_error(report.left) == fail.message or camera_ds_error(report.right) == fail.message


def test_registered_plugin_overrides_native_double_sphere(tmp_path):
    def _plugin(*_a, **_k):
        z = np.zeros((H, W), np.float32)
        return z, z, z, z

    register_rectifier("double_sphere", _plugin)
    try:
        report, _ = inspect_calibration(_write_yaml(tmp_path, _kalibr()), AuditConfig())
        assert report is not None
        assert report.rectify_backend == "plugin:double_sphere"
        rect = build_rectification(report, (W, H), alpha=0.0)
        assert rect.backend == "plugin:double_sphere"
        assert rect.maps is not None
    finally:
        RECTIFIER_REGISTRY.pop("double_sphere", None)


@pytest.mark.parametrize("model", ["radtan", "none", "equidistant"])
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_rectify_core_matches_stereo_qa_for_opencv_backends(tmp_path, model, alpha):
    report, _ = inspect_calibration(_pinhole_calib(tmp_path, model), AuditConfig())
    assert report is not None
    R_a, t_a = _to_opencv_extrinsics(report)
    R_b, t_b = to_opencv_extrinsics(report)
    np.testing.assert_allclose(R_a, R_b)
    np.testing.assert_allclose(t_a, t_b)
    qa = _stereo_rectify(report, (W, H), R_a, t_a, alpha)
    core = build_rectification(report, (W, H), alpha)
    np.testing.assert_allclose(qa[4], core.R1)
    np.testing.assert_allclose(qa[5], core.R2)
    np.testing.assert_allclose(qa[6], core.P1)
    np.testing.assert_allclose(qa[7], core.P2)
    maps = _build_rectify_maps(report, (W, H), R_a, t_a, alpha)
    assert core.maps is not None
    for a, b in zip(maps[:4], core.maps, strict=True):
        np.testing.assert_allclose(a, b)
    bare = build_rectification(report, (W, H), alpha, compute_maps=False)
    assert bare.maps is None
    np.testing.assert_allclose(bare.P1, core.P1)


def test_native_ds_rectify_core_builds_maps(tmp_path):
    report, _ = inspect_calibration(_write_yaml(tmp_path, _kalibr()), AuditConfig())
    assert report is not None
    rect = build_rectification(report, (W, H), alpha=0.0)
    assert rect.backend == "native_double_sphere"
    assert rect.maps is not None and rect.P2 is not None
    assert rect.P2[0, 3] < 0
    roi = common_valid_roi(rect.maps, (W, H))
    assert roi[2] > 0 and roi[3] > 0


def test_center_crop_and_apply():
    assert center_crop_box(400, 300, 320, 240) == (40, 30, 320, 240)
    assert center_crop_box(320, 240, 320, 240) == (0, 0, 320, 240)
    with pytest.raises(ValueError, match="小于标定分辨率"):
        center_crop_box(319, 240, 320, 240)
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    np.testing.assert_array_equal(apply_crop(img, (1, 1, 2, 2)), img[1:3, 1:3])


def _brute_largest_roi(valid: np.ndarray) -> tuple[int, int, int, int]:
    height, width = valid.shape
    best = (0, 0, 0, 0)
    best_area = 0
    for y0 in range(height):
        for y1 in range(y0 + 1, height + 1):
            for x0 in range(width):
                for x1 in range(x0 + 1, width + 1):
                    if valid[y0:y1, x0:x1].all():
                        area = (y1 - y0) * (x1 - x0)
                        if area > best_area:
                            best_area = area
                            best = (x0, y0, x1 - x0, y1 - y0)
    return best


def test_common_valid_roi_from_maps():
    m1 = np.full((6, 8), -1.0, np.float32)
    m2 = np.full((6, 8), -1.0, np.float32)
    m1[1:5, 2:7] = 3.0
    m2[1:5, 2:7] = 3.0
    maps = (m1, m2, m1.copy(), m2.copy())
    assert common_valid_roi(maps, (8, 6)) == (2, 1, 5, 4)
    empty = (np.full((6, 8), -1.0, np.float32),) * 4
    assert common_valid_roi(empty, (8, 6)) == (0, 0, 0, 0)


def test_common_valid_roi_is_inscribed_and_tolerates_identity_noise():
    yy, xx = np.mgrid[0:6, 0:8].astype(np.float32)
    noisy = xx.copy()
    noisy[0, :] = -3e-14
    noisy[:, 0] = -3e-14
    maps = (noisy, yy, noisy.copy(), yy.copy())
    assert common_valid_roi(maps, (8, 6)) == (0, 0, 8, 6)

    holed = xx.copy()
    hole_y = yy.copy()
    holed[0, 0] = -1.0
    valid = np.ones((6, 8), dtype=bool)
    valid[0, 0] = False
    roi = common_valid_roi((holed, hole_y, holed.copy(), hole_y.copy()), (8, 6))
    x, y, w, h = roi
    assert w > 0 and h > 0
    assert valid[y : y + h, x : x + w].all()
    assert roi == _brute_largest_roi(valid)
    # Outer bbox of the holed mask is the full frame, which is not all-valid.
    assert roi != (0, 0, 8, 6)

    fixed1, fixed2 = cv2.convertMaps(xx, yy, cv2.CV_16SC2)
    assert common_valid_roi((fixed1, fixed2, fixed1.copy(), fixed2.copy()), (8, 6)) == (0, 0, 8, 6)


def test_alignment_metrics_grid_p95_and_verdicts():
    # 12 matches, one per 4x3 cell, dy=0 -> pass
    xs = np.array([10, 90, 170, 250] * 3, dtype=float)
    ys = np.array([20] * 4 + [100] * 4 + [180] * 4, dtype=float)
    left = np.column_stack([xs, ys])
    right = left.copy()
    right[:, 0] -= 8
    metrics = alignment_metrics(left, right, (W, H))
    assert metrics.match_count == 12
    assert metrics.grid_coverage == 12
    assert metrics.p95_dy == pytest.approx(0.0)
    assert metrics.verdict == "pass"
    assert grid_coverage(left, (W, H)) == 12

    few = alignment_metrics(left[:3], right[:3], (W, H))
    assert few.verdict == "insufficient"

    warn_r = right.copy()
    warn_r[:, 1] += 8.0
    warn = alignment_metrics(left, warn_r, (W, H))
    assert warn.verdict == "warn"
    fail_r = right.copy()
    fail_r[:, 1] += 13.0
    fail = alignment_metrics(left, fail_r, (W, H))
    assert fail.verdict == "fail"
    tight = alignment_metrics(
        left, fail_r, (W, H), AlignmentThresholds(p95_warn_px=2.0, p95_fail_px=5.0)
    )
    assert tight.verdict == "fail"


def test_evaluate_rectified_pair_matches_shifted_texture():
    rng = np.random.default_rng(0)
    left = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    right = np.zeros_like(left)
    right[:, :-12] = left[:, 12:]
    aligned = evaluate_rectified_pair(left, right)
    assert aligned.match_count >= 8
    assert aligned.verdict == "pass"
    assert aligned.p95_dy is not None and aligned.p95_dy <= 6.0

    shifted = np.zeros_like(left)
    shifted[:-20, :-12] = left[20:, 12:]
    bad = evaluate_rectified_pair(left, shifted)
    assert bad.match_count >= 8
    assert bad.verdict in {"warn", "fail"}
    assert bad.p95_dy is not None and bad.p95_dy > 6.0


def test_virtual_pinhole_uses_central_magnification():
    K = virtual_pinhole_K(PARAMS)
    np.testing.assert_allclose(K[0, 0], FX / (1.0 + XI))
    np.testing.assert_allclose(K[0, 2], CX)
