"""Tests for the two-stage 3D point projection audit."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from dataset_tools.analysis.stereo import projection
from dataset_tools.analysis.stereo.calibration import inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.projection import OUTPUT_FILES, UNVERIFIED, check_projection
from dataset_tools.cli import app

W, H = 320, 240
K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
R_RL = cv2.Rodrigues(np.array([0.02, 0.05, -0.01]))[0]
T_RL = np.array([-0.12, 0.004, 0.002])
MODELS = {
    "none": [],
    "radtan": [-0.12, 0.03, 0.001, -0.002, 0.0],
    "rational_polynomial": [-0.1, 0.02, 0.001, -0.001, 0.0, 0.05, 0.0, 0.0],
    "equidistant": [0.02, -0.01, 0.002, -0.0005],
}
POINTS = {
    "a": (0.0, 0.0, 1.0),
    "b": (0.1, -0.05, 0.8),
    "c": (-0.12, 0.08, 1.2),
    "d": (0.05, 0.1, 0.9),
}


def _csv(path: Path, header: str, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header.split(","))
        writer.writerows(rows)
    return path


def _points(tmp: Path, points=POINTS, name="points.csv") -> Path:
    return _csv(tmp / name, "id,x,y,z", [(k, *v) for k, v in points.items()])


def _labels(tmp: Path, labels, name) -> Path:
    return _csv(tmp / name, "id,u,v", [(k, *v) for k, v in labels.items()])


def _calib(tmp: Path, model="radtan", R=R_RL, t=T_RL, camera="pinhole") -> Path:
    cam = {"camera_model": camera, "distortion_model": model, "K": K.tolist(), "D": MODELS.get(model, [])}
    path = tmp / f"{model}.json"
    path.write_text(json.dumps({
        "resolution": [W, H], "left": cam, "right": cam, "R": np.asarray(R).tolist(),
        "t": list(map(float, t)), "translation_unit": "m",
    }))
    return path


def _image(tmp: Path, size=(W, H)) -> Path:
    rng = np.random.default_rng(0)
    path = tmp / "left.png"
    cv2.imwrite(str(path), rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    return path


def _read(out: Path) -> dict[str, dict[str, str]]:
    with (out / "projection.csv").open(encoding="utf-8") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def _uv(row, stage):
    return np.array([float(row[f"{stage}_u"]), float(row[f"{stage}_v"])])


def _raw_reference(xyz, model):
    x, y, z = xyz
    if model == "equidistant":
        k1, k2, k3, k4 = MODELS[model]
        r = math.hypot(x, y)
        theta = math.atan2(r, z)
        t2 = theta * theta
        td = theta * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        s = td / r if r else 0.0
        xd, yd = x * s, y * s
    else:
        d = (MODELS[model] + [0.0] * 8)[:8]
        k1, k2, p1, p2, k3, k4, k5, k6 = d
        xn, yn = x / z, y / z
        r2 = xn * xn + yn * yn
        radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
        xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    return np.array([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])


def _rect_reference(model):
    D = np.array(MODELS[model] or [0.0] * 5)
    if model == "equidistant":
        R1, _, P1, *_ = cv2.fisheye.stereoRectify(
            K, D, K, D, (W, H), R_RL, T_RL.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=(W, H), balance=0.0, fov_scale=1.0,
        )
    else:
        R1, _, P1, *_ = cv2.stereoRectify(
            K, D, K, D, (W, H), R_RL, T_RL.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
        )
    return R1, P1


def _rect_uv(xyz, R1, P1):
    p = P1[:, :3] @ (R1 @ np.asarray(xyz))
    return p[:2] / p[2]


@pytest.mark.parametrize("model", list(MODELS))
def test_supported_models_match_reference(tmp_path, model):
    out = tmp_path / "out"
    crop = (21, 13, 251, 181)
    check_projection(_image(tmp_path), _calib(tmp_path, model), _points(tmp_path), out, crop=crop)
    rows = _read(out)
    R1, P1 = _rect_reference(model)
    for key, xyz in POINTS.items():
        row = rows[key]
        rect = _rect_uv(xyz, R1, P1)
        np.testing.assert_allclose(_uv(row, "raw"), _raw_reference(xyz, model), rtol=0, atol=1e-6)
        np.testing.assert_allclose(_uv(row, "rect"), rect, rtol=0, atol=1e-6)
        np.testing.assert_allclose(_uv(row, "crop"), rect - crop[:2], rtol=0, atol=1e-6)
        assert row["raw_status"] == row["rect_status"] == row["crop_status"] == "ok"
    assert sorted(p.name for p in out.iterdir()) == sorted(OUTPUT_FILES)
    assert cv2.imread(str(out / "rectified.png")).shape == (181, 251, 3)
    assert cv2.imread(str(out / "rectified_overlay.png")).shape == (181, 251, 3)
    assert cv2.imread(str(out / "raw_overlay.png")).shape == (H, W, 3)


def test_rectified_image_uses_same_rectification(tmp_path):
    image = np.zeros((H, W, 3), np.uint8)
    xyz = (0.15, 0.07, 1.0)
    u, v = _raw_reference(xyz, "radtan")
    cv2.circle(image, (round(u), round(v)), 3, (255, 255, 255), -1)
    path = tmp_path / "dot.png"
    cv2.imwrite(str(path), image)
    out = tmp_path / "out"
    check_projection(path, _calib(tmp_path), _points(tmp_path, {"p": xyz}), out, crop=(10, 20, 280, 200))
    rect = cv2.imread(str(out / "rectified.png"), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(rect > 128)
    np.testing.assert_allclose([xs.mean(), ys.mean()], _uv(_read(out)["p"], "crop"), atol=1.5)


def test_domain_and_depth_are_independent(tmp_path):
    R1, _ = _rect_reference("radtan")
    # A point just in front of the raw camera that falls behind the rectified camera.
    direction = -R1[2, :2] / np.linalg.norm(R1[2, :2])
    behind = (*(direction * 1.0), 0.001)
    assert behind[2] > 0 and (R1 @ np.array(behind))[2] <= 0
    points = {"behind": behind, "back": (0.0, 0.0, -1.0), "nan": (math.nan, 0.0, 1.0)}
    out = tmp_path / "out"
    check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path, points), out)
    rows = _read(out)
    assert rows["behind"]["raw_status"] in {"ok", "out_of_bounds"}
    assert rows["behind"]["rect_status"] == rows["behind"]["crop_status"] == "non_positive_depth"
    assert rows["behind"]["rect_u"] == ""
    assert rows["back"]["raw_status"] == "non_positive_depth"
    assert {rows["nan"][f"{s}_status"] for s in ("raw", "rect", "crop")} == {"invalid_xyz"}

    out2 = tmp_path / "fish"
    check_projection(_image(tmp_path), _calib(tmp_path, "equidistant"), _points(tmp_path, points), out2)
    assert _read(out2)["back"]["raw_status"] == "outside_model_domain"


def test_rect_projection_ignores_raw_status(tmp_path, monkeypatch):
    original = projection._rectification
    turn = cv2.Rodrigues(np.array([0.0, math.pi / 2, 0.0]))[0]

    def rotated(calib, size):
        K1, D1, _, P1 = original(calib, size)
        return K1, D1, turn, P1

    monkeypatch.setattr(projection, "_rectification", rotated)
    xyz = turn.T @ np.array([0.0, 0.0, 1.0])
    xyz[2] = -0.01
    out = tmp_path / "out"
    check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path, {"p": xyz}), out)
    row = _read(out)["p"]
    assert row["raw_status"] == "non_positive_depth"
    assert row["rect_status"] == "ok"


def test_bottom_right_boundary(tmp_path):
    # With no distortion and identity rectification, u = 200 * x + 160.
    points = {
        "edge_x": ((W - 160) / 200, 0.0, 1.0),
        "edge_y": (0.0, (H - 120) / 200, 1.0),
        "inside": ((W - 160.5) / 200, (H - 120.5) / 200, 1.0),
        "origin": (-160 / 200, -120 / 200, 1.0),
    }
    out = tmp_path / "out"
    check_projection(_image(tmp_path), _calib(tmp_path, "none"), _points(tmp_path, points), out)
    rows = _read(out)
    assert rows["edge_x"]["raw_status"] == "out_of_bounds"
    assert float(rows["edge_x"]["raw_u"]) == pytest.approx(W)
    assert rows["edge_y"]["raw_status"] == "out_of_bounds"
    assert float(rows["edge_y"]["raw_v"]) == pytest.approx(H)
    assert rows["inside"]["raw_status"] == rows["origin"]["raw_status"] == "ok"


def test_crop_stage_uses_its_own_bounds(tmp_path):
    out = tmp_path / "out"
    R1, P1 = _rect_reference("radtan")
    u, v = _rect_uv(POINTS["a"], R1, P1)
    crop = (0, 0, int(u), int(v) + 10)
    check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path), out, crop=crop)
    row = _read(out)["a"]
    assert row["rect_status"] == "ok"
    assert row["crop_status"] == "out_of_bounds"
    np.testing.assert_allclose(_uv(row, "crop"), [u, v])


def test_resolution_mismatch(tmp_path):
    with pytest.raises(ValueError, match="160x120.*320x240"):
        check_projection(_image(tmp_path, (160, 120)), _calib(tmp_path), _points(tmp_path), tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_nonzero_projection_translation_is_rejected(tmp_path, monkeypatch):
    original = projection._rectification

    def shifted(calib, size):
        K1, D1, R1, P1 = original(calib, size)
        P1 = P1.copy()
        P1[0, 3] = 5.0
        return K1, D1, R1, P1

    monkeypatch.setattr(projection, "_rectification", shifted)
    with pytest.raises(ValueError, match="参考原点"):
        check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path), tmp_path / "o")


def test_unsupported_model_is_rejected(tmp_path):
    calib = _calib(tmp_path, "none", camera="omni")
    with pytest.raises(ValueError, match="不支持的相机模型"):
        check_projection(_image(tmp_path), calib, _points(tmp_path), tmp_path / "o")


@pytest.mark.parametrize(
    "crop", [(-1, 0, 10, 10), (0, 0, 0, 10), (0, 0, 10, -2), (300, 0, 21, 10), (0, 230, 10, 11),
             (0.5, 0, 10, 10), (0, 0, 10)]
)
def test_invalid_crop_is_rejected(tmp_path, crop):
    with pytest.raises(ValueError, match="裁剪"):
        check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path), tmp_path / "o", crop=crop)


def test_injected_rectification_and_crop_errors(tmp_path, monkeypatch):
    crop = (20, 10, 260, 200)
    R1, P1 = _rect_reference("radtan")
    raw = _labels(tmp_path, {k: _raw_reference(p, "radtan") for k, p in POINTS.items()}, "raw.csv")
    rect = _labels(
        tmp_path, {k: _rect_uv(p, R1, P1) - crop[:2] for k, p in POINTS.items()}, "rect.csv"
    )
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    kw = {"raw_labels": raw, "rect_labels": rect, "threshold": 0.5}

    check_projection(*args, tmp_path / "base", crop=crop, **kw)
    base = _read(tmp_path / "base")
    assert all(r["raw_offset_status"] == r["crop_offset_status"] == "ok" for r in base.values())

    check_projection(*args, tmp_path / "crop", crop=(30, 10, 260, 200), **kw)
    moved = _read(tmp_path / "crop")
    for key in POINTS:
        np.testing.assert_array_equal(_uv(moved[key], "rect"), _uv(base[key], "rect"))
        np.testing.assert_allclose(_uv(moved[key], "crop"), _uv(base[key], "crop") - [10, 0])
        assert moved[key]["raw_offset_status"] == "ok"
        assert moved[key]["crop_offset_status"] == "exceeded"

    original = projection._rectification
    nudge = cv2.Rodrigues(np.array([0.0, 0.03, 0.0]))[0]

    def wrong(calib, size):
        K1, D1, R, P = original(calib, size)
        return K1, D1, nudge @ R, P

    monkeypatch.setattr(projection, "_rectification", wrong)
    check_projection(*args, tmp_path / "r1", crop=crop, **kw)
    bad = _read(tmp_path / "r1")
    for key in POINTS:
        assert np.linalg.norm(_uv(bad[key], "rect") - _uv(base[key], "rect")) > 1
        assert bad[key]["raw_offset_status"] == "ok"
        assert bad[key]["crop_offset_status"] == "exceeded"


def test_table_id_errors(tmp_path):
    image, calib, out = _image(tmp_path), _calib(tmp_path), tmp_path / "o"
    dup = _csv(tmp_path / "dup.csv", "id,x,y,z", [("a", 0, 0, 1), ("a", 0, 0, 2)])
    with pytest.raises(ValueError, match="dup.csv.*a"):
        check_projection(image, calib, dup, out)
    points = _points(tmp_path)
    dup_label = _csv(tmp_path / "dupl.csv", "id,u,v", [("b", 1, 1), ("b", 2, 2)])
    extra = _labels(tmp_path, {"zz": (1, 1)}, "extra.csv")
    for option in ("raw_labels", "rect_labels"):
        with pytest.raises(ValueError, match="dupl.csv.*b"):
            check_projection(image, calib, points, out, **{option: dup_label})
        with pytest.raises(ValueError, match="extra.csv.*zz"):
            check_projection(image, calib, points, out, **{option: extra})


@pytest.mark.parametrize("uv", [(W, 10), (10, H), (-0.1, 0), (math.nan, 0), (0, math.inf)])
def test_invalid_labels_are_rejected(tmp_path, uv):
    labels = _labels(tmp_path, {"a": uv}, "labels.csv")
    with pytest.raises(ValueError, match="labels.csv.*a"):
        check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path), tmp_path / "o",
                         raw_labels=labels)


def test_rect_labels_are_checked_against_crop(tmp_path):
    labels = _labels(tmp_path, {"a": (150, 100)}, "labels.csv")
    with pytest.raises(ValueError, match="100x100"):
        check_projection(_image(tmp_path), _calib(tmp_path), _points(tmp_path), tmp_path / "o",
                         rect_labels=labels, crop=(0, 0, 100, 100))


def test_offset_reporting(tmp_path):
    points = {
        "exact": (0.0, 0.0, 1.0),       # raw (160, 120)
        "over": (0.0, 0.0, 1.0),
        "missing": (0.0, 0.0, 1.0),
        "outside": (1.0, 0.0, 1.0),     # raw (360, 120)
        "back": (0.0, 0.0, -1.0),
    }
    labels = _labels(tmp_path, {
        "exact": (157, 116), "over": (157, 115), "outside": (300, 120), "back": (10, 10),
    }, "labels.csv")
    out = tmp_path / "out"
    check_projection(_image(tmp_path), _calib(tmp_path, "none"), _points(tmp_path, points), out,
                     raw_labels=labels, threshold=5.0)
    rows = _read(out)
    exact = rows["exact"]
    assert (float(exact["raw_du"]), float(exact["raw_dv"]), float(exact["raw_error"])) == (3, 4, 5)
    assert exact["raw_offset_status"] == "ok"
    assert rows["over"]["raw_offset_status"] == "exceeded"
    assert rows["missing"]["raw_offset_status"] == UNVERIFIED
    assert rows["exact"]["crop_offset_status"] == UNVERIFIED
    assert rows["outside"]["raw_status"] == "out_of_bounds"
    assert float(rows["outside"]["raw_u"]) == pytest.approx(360)
    assert float(rows["outside"]["raw_error"]) == pytest.approx(60)
    assert rows["outside"]["raw_offset_status"] == "exceeded"
    assert rows["back"]["raw_offset_status"] == "no_projection"


def test_cli_and_overwrite(tmp_path):
    image, calib, points = _image(tmp_path), _calib(tmp_path), _points(tmp_path)
    out = tmp_path / "out"
    base = ["check-projection", str(image), "--calib", str(calib), "--points", str(points),
            "--crop", "5,7,101,99"]
    runner = CliRunner()
    result = runner.invoke(app, [*base, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert cv2.imread(str(out / "rectified.png")).shape[:2] == (99, 101)
    before = (out / "projection.csv").read_bytes()
    (out / "keep.txt").write_text("keep")

    labels = _labels(tmp_path, {"a": _raw_reference(POINTS["a"], "radtan")}, "raw.csv")
    again = [*base, "--raw-labels", str(labels), "--threshold", "1"]
    result = runner.invoke(app, [*again, "-o", str(out)])
    assert result.exit_code == 1
    assert "--overwrite" in result.output
    assert (out / "projection.csv").read_bytes() == before

    assert runner.invoke(app, [*again, "-o", str(tmp_path / "other")]).exit_code == 0
    assert runner.invoke(app, [*again, "-o", str(out), "--overwrite"]).exit_code == 0
    assert _read(out)["a"]["raw_offset_status"] == "ok"
    assert (out / "keep.txt").read_text() == "keep"

    bad = runner.invoke(app, [*base[:-1], "0,0,1.5,2", "-o", str(tmp_path / "bad")])
    assert bad.exit_code == 1


def test_overwrite_never_replaces_inputs(tmp_path):
    image, calib, points = _image(tmp_path), _calib(tmp_path), _points(tmp_path)
    out = tmp_path / "out"
    check_projection(image, calib, points, out)
    with pytest.raises(ValueError, match="覆盖输入文件"):
        check_projection(out / "raw_overlay.png", calib, points, out, overwrite=True)


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _flat_cli(text: str) -> str:
    return "".join(_ANSI_RE.sub("", text).split())


def _cli(image, calib, points, out, *extra):
    result = CliRunner().invoke(app, [
        "check-projection", str(image), "--calib", str(calib), "--points", str(points),
        "-o", str(out), *extra,
    ])
    return result.exit_code, _flat_cli(result.output)


def _edit_calib(tmp: Path, mutate, name="bad.json") -> Path:
    data = json.loads(_calib(tmp).read_text())
    mutate(data)
    path = tmp / name
    path.write_text(json.dumps(data))
    return path


def _set_k(row, col, value):
    def mutate(data):
        data["right"]["K"][row][col] = value
    return mutate


def _shear(data):
    data["R"][0][1] += 0.1


def _reflect(data):
    data["R"] = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]


def _resize_right(data):
    data["right"]["resolution"] = [640, 480]


@pytest.mark.parametrize(("mutate", "expected"), [
    (_set_k(0, 0, 0.0), ["right", "fx"]),
    (_set_k(1, 1, -5.0), ["right", "fy"]),
    (_set_k(0, 1, 0.5), ["right", "斜切"]),
    (_set_k(2, 2, 2.0), ["right", "K"]),
    (_shear, ["R"]),
    (_reflect, ["R"]),
    (_resize_right, ["320x240", "640x480"]),
])
def test_invalid_calibration_geometry(tmp_path, mutate, expected):
    out = tmp_path / "out"
    code, text = _cli(_image(tmp_path), _edit_calib(tmp_path, mutate), _points(tmp_path), out)
    assert code == 1
    assert all(e in text for e in expected), text
    assert not out.exists()


@pytest.mark.parametrize(("which", "value"), [("R1", math.nan), ("P1", math.nan), ("P1", 0.0)])
def test_invalid_rectification_matrices(tmp_path, monkeypatch, which, value):
    original = projection._rectification

    def broken(calib, size):
        K1, D1, R1, P1 = original(calib, size)
        R1, P1 = R1.copy(), P1.copy()
        (R1 if which == "R1" else P1)[0, 0] = value
        return K1, D1, R1, P1

    monkeypatch.setattr(projection, "_rectification", broken)
    out = tmp_path / "out"
    code, text = _cli(_image(tmp_path), _calib(tmp_path), _points(tmp_path), out)
    assert code == 1
    assert which in text
    assert not out.exists()


@pytest.mark.parametrize(("content", "expected"), [
    ("id,x,y,z,x\na,0,0,1,0.5\n", ["重复列名:x"]),
    ("id,x,y,z, x \na,0,0,1,0.5\n", ["重复列名:x"]),
    ("id,x,y,z,\na,0,0,1,0.5\n", ["空列名"]),
    ('id,x,y,z\n"a"b,0,0,1\n', ["第2行"]),
    ('id,x,y,z\n"a,0,0,1\n', ["第2行"]),
    ("id,x,y,z\na,0,0,1\nb,0,0\n", ["第3行"]),
    ("id,x,y,z\na,0,0,1,9\n", ["第2行"]),
])
def test_malformed_points_csv(tmp_path, content, expected):
    points = tmp_path / "pts.csv"
    points.write_text(content, encoding="utf-8")
    code, text = _cli(_image(tmp_path), _calib(tmp_path), points, tmp_path / "out")
    assert code == 1
    assert "pts.csv" in text and all(e in text for e in expected), text


@pytest.mark.parametrize("option", ["--raw-labels", "--rect-labels"])
@pytest.mark.parametrize(("content", "expected"), [
    ("id,u,v,u\na,180,120,280\n", "重复列名:u"),
    ("id,u,v,u \na,180,120,280\n", "重复列名:u"),
    ('id,u,v\na,"180"x,120\n', "第2行"),
    ("id,u,v\na,180,120,280\n", "第2行"),
])
def test_malformed_labels_csv(tmp_path, option, content, expected):
    labels = tmp_path / "lbl.csv"
    labels.write_text(content, encoding="utf-8")
    code, text = _cli(_image(tmp_path), _calib(tmp_path), _points(tmp_path), tmp_path / "out",
                      option, str(labels))
    assert code == 1
    assert "lbl.csv" in text and expected in text, text


def test_csv_keeps_bom_and_extra_columns(tmp_path):
    points = tmp_path / "bom.csv"
    points.write_text('﻿ id ,x,y,z,note\n"a",0,0,1,"hello, world"\nb,,0,1,\nc,inf,0,1,x\n',
                      encoding="utf-8")
    out = tmp_path / "out"
    check_projection(_image(tmp_path), _calib(tmp_path), points, out)
    rows = _read(out)
    assert [rows[k]["raw_status"] for k in "abc"] == ["ok", "invalid_xyz", "invalid_xyz"]


def _kalibr(resolution):
    cam = {"camera_model": "pinhole", "distortion_model": "radtan",
           "intrinsics": [200, 200, 160, 120], "distortion_coeffs": [0, 0, 0, 0],
           "resolution": resolution}
    T = np.eye(4)
    T[0, 3] = -0.1
    return {"cam0": dict(cam), "cam1": {**cam, "T_cn_cnm1": T.tolist()}}


def _write_calib(tmp: Path, kind: str, resolution) -> Path:
    if kind.startswith("kalibr"):
        data = _kalibr(resolution)
    else:
        data = json.loads(_calib(tmp).read_text())
        if kind.startswith("camera"):
            del data["resolution"]
            data["left"]["resolution"] = resolution
            data["right"]["resolution"] = [W, H]
        else:
            data["resolution"] = resolution
    suffix = kind.rsplit("_", 1)[1]
    path = tmp / f"{kind}.{suffix}"
    path.write_text(json.dumps(data) if suffix == "json" else yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("kind", ["generic_json", "generic_yaml", "camera_json", "camera_yaml",
                                  "kalibr_json", "kalibr_yaml"])
@pytest.mark.parametrize("resolution", [[320], [0, 240], [320.5, 240], "320x240", [320, None],
                                        [True, 240]])
def test_invalid_resolution_is_reported(tmp_path, kind, resolution):
    calib = _write_calib(tmp_path, kind, resolution)
    report, findings = inspect_calibration(calib, AuditConfig())
    assert report is None
    assert [f.code for f in findings] == ["CALIB_PARSE_ERROR"]
    assert "resolution" in findings[0].message and repr(resolution) in findings[0].message
    code, text = _cli(_image(tmp_path), calib, _points(tmp_path), tmp_path / "out")
    assert code == 1
    assert "resolution" in text and "".join(repr(resolution).split()) in text


@pytest.mark.parametrize("kind", ["generic_json", "camera_yaml", "kalibr_json", "kalibr_yaml"])
@pytest.mark.parametrize("resolution", [["320", "240"], [320.0, 240.0]])
def test_integral_resolution_values_are_accepted(tmp_path, kind, resolution):
    report, _ = inspect_calibration(_write_calib(tmp_path, kind, resolution), AuditConfig())
    assert (report.left.width, report.left.height) == (W, H)


def _hashes(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def _fail_second_replace(monkeypatch):
    original = os.replace
    calls = []

    def replace(src, dst, *a, **kw):
        if Path(dst).name in OUTPUT_FILES:
            calls.append(dst)
            if len(calls) == 2:
                raise OSError("injected replace failure")
        return original(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", replace)


def test_failed_first_publish_leaves_nothing(tmp_path, monkeypatch):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    inputs = _hashes(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    before = _hashes(out)
    _fail_second_replace(monkeypatch)
    with pytest.raises(OSError, match="injected"):
        check_projection(*args, out)
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]
    assert _hashes(out) == before
    assert _hashes(tmp_path) == inputs


def test_failed_overwrite_restores_previous_outputs(tmp_path, monkeypatch):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    inputs = _hashes(tmp_path)
    out = tmp_path / "out"
    check_projection(*args, out)
    (out / "keep.txt").write_text("keep")
    before = _hashes(out)
    _fail_second_replace(monkeypatch)
    with pytest.raises(OSError, match="injected"):
        check_projection(*args, out, crop=(10, 10, 200, 150), overwrite=True)
    assert sorted(p.name for p in out.iterdir()) == sorted(before)
    assert _hashes(out) == before
    assert _hashes(tmp_path) == inputs


def test_failed_overwrite_removes_new_files(tmp_path, monkeypatch):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    (out / "rectified.png").write_bytes(b"old")
    before = _hashes(out)
    original = os.replace

    def replace(src, dst, *a, **kw):
        if Path(dst).name == "raw_overlay.png":
            raise OSError("injected replace failure")
        return original(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="injected"):
        check_projection(*args, out, overwrite=True)
    assert sorted(p.name for p in out.iterdir()) == ["rectified.png"]
    assert _hashes(out) == before


def test_failed_staging_write_leaves_outputs_untouched(tmp_path, monkeypatch):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    out = tmp_path / "out"
    check_projection(*args, out)
    before = _hashes(out)
    original = Path.write_bytes

    def write_bytes(self, data):
        if self.name == "rectified.png":
            original(self, data[:10])
            raise OSError("injected write failure")
        return original(self, data)

    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    with pytest.raises(OSError, match="injected"):
        check_projection(*args, out, crop=(0, 0, 100, 100), overwrite=True)
    assert sorted(p.name for p in out.iterdir()) == sorted(before)
    assert _hashes(out) == before


def test_failed_restore_keeps_backup(tmp_path, monkeypatch):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    out = tmp_path / "out"
    check_projection(*args, out)
    old = (out / "projection.csv").read_bytes()
    original = os.replace
    calls = []

    def replace(src, dst, *a, **kw):
        calls.append(dst)
        if len(calls) > 1:
            raise OSError("injected failure")
        return original(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="备份") as info:
        check_projection(*args, out, crop=(0, 0, 100, 100), overwrite=True)
    backups = [p for p in out.rglob("projection.csv") if p.parent != out]
    assert len(backups) == 1 and backups[0].read_bytes() == old
    assert str(backups[0].parent) in str(info.value)


def test_equivalent_extrinsics_conventions(tmp_path):
    image, points = _image(tmp_path), _points(tmp_path)
    rl = _calib(tmp_path)
    data = json.loads(rl.read_text())
    R_lr = R_RL.T
    data["R"], data["t"] = R_lr.tolist(), (-R_lr @ T_RL).tolist()
    lr = tmp_path / "lr.json"
    lr.write_text(json.dumps(data))
    crop = (21, 13, 251, 181)
    check_projection(image, rl, points, tmp_path / "rl", crop=crop)
    check_projection(image, lr, points, tmp_path / "lr", crop=crop,
                     config=AuditConfig(extrinsics_convention="T_lr"))
    a = cv2.imread(str(tmp_path / "rl/rectified.png"))
    b = cv2.imread(str(tmp_path / "lr/rectified.png"))
    assert a.shape[:2] == (181, 251)
    np.testing.assert_array_equal(a, b)
    ra, rb = _read(tmp_path / "rl"), _read(tmp_path / "lr")
    for key in POINTS:
        np.testing.assert_allclose(_uv(ra[key], "crop"), _uv(rb[key], "crop"), rtol=0, atol=1e-6)


def _matrix_calib(tmp: Path, form: str, suffix: str, side="left", matrix=K) -> Path:
    data = json.loads(_calib(tmp, "none").read_text())
    for name in ("left", "right"):
        m = np.asarray(matrix if name == side else K, float)
        cam = data[name]
        del cam["K"]
        cam[form] = m.tolist() if form == "K" else m.reshape(-1).tolist()
    path = tmp / f"{form}_{side}.{suffix}"
    path.write_text(json.dumps(data) if suffix == "json" else yaml.safe_dump(data))
    return path


def _with(row, col, value):
    m = K.copy()
    m[row, col] = value
    return m


@pytest.mark.parametrize("suffix", ["json", "yaml"])
@pytest.mark.parametrize("form", ["K", "intrinsics"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(("matrix", "expected"), [
    (_with(0, 1, 30.0), ["斜切", "30"]),
    (_with(2, 2, 2.0), ["K"]),
    (_with(1, 0, 0.1), ["K"]),
    (_with(0, 1, math.nan), ["非有限值"]),
    (_with(2, 0, math.inf), ["非有限值"]),
    (_with(0, 0, 0.0), ["fx"]),
])
def test_matrix_inputs_share_validation(tmp_path, suffix, form, side, matrix, expected):
    out = tmp_path / "out"
    calib = _matrix_calib(tmp_path, form, suffix, side, matrix)
    points = _points(tmp_path, {"p": (0.1, 0.0, 1.0)})
    code, text = _cli(_image(tmp_path), calib, points, out)
    assert code == 1
    assert all(e in text for e in [side, *expected]), text
    assert not out.exists()


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_legal_matrix_inputs_agree(tmp_path, suffix):
    image, points = _image(tmp_path), _points(tmp_path)
    crop = (21, 13, 251, 181)
    outs = {}
    for form in ("K", "intrinsics"):
        outs[form] = tmp_path / form
        check_projection(image, _matrix_calib(tmp_path, form, suffix), points, outs[form], crop=crop)
    a, b = _read(outs["K"]), _read(outs["intrinsics"])
    for key in POINTS:
        for stage in ("raw", "rect", "crop"):
            np.testing.assert_allclose(_uv(a[key], stage), _uv(b[key], stage), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(
        cv2.imread(str(outs["K"] / "rectified.png")),
        cv2.imread(str(outs["intrinsics"] / "rectified.png")),
    )
    kalibr = tmp_path / f"four.{suffix}"
    data = _kalibr([W, H])
    kalibr.write_text(json.dumps(data) if suffix == "json" else yaml.safe_dump(data))
    check_projection(image, kalibr, points, tmp_path / "four")


def test_raw_matrix_is_private_to_audit_data(tmp_path):
    skewed = _with(0, 1, 30.0)
    report, _ = inspect_calibration(_matrix_calib(tmp_path, "intrinsics", "json", "left", skewed),
                                    AuditConfig())
    dumped = report.left.model_dump()
    assert dumped["K"] == K.tolist() and dumped["intrinsics_param_count"] == 4
    assert not any(k.startswith("_") for k in dumped)
    data = _kalibr([W, H])
    data["cam1"]["intrinsics"] = skewed.reshape(-1).tolist()
    kalibr = tmp_path / "kalibr.yaml"
    kalibr.write_text(yaml.safe_dump(data))
    code, text = _cli(_image(tmp_path), kalibr, _points(tmp_path), tmp_path / "out")
    assert code == 1 and "cam1" in text and "斜切" in text


class _Paused:
    """Run check_projection in thread A, pausing at the first call of a patched function."""

    def __init__(self, monkeypatch, owner, name):
        self.entered, self.release = threading.Event(), threading.Event()
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            if threading.current_thread().name.startswith("A_") and not self.entered.is_set():
                self.entered.set()
                assert self.release.wait(30)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    def start(self, *args, **kwargs):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="A")
        self.future = self.pool.submit(check_projection, *args, **kwargs)
        assert self.entered.wait(30)

    def finish(self):
        self.release.set()
        try:
            return self.future.exception(timeout=30)
        finally:
            self.pool.shutdown(wait=False)


@pytest.mark.parametrize("alias", ["same", "symlink", "relative"])
def test_first_publisher_is_protected(tmp_path, monkeypatch, alias):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    out = tmp_path / "out"
    target = out
    if alias == "symlink":
        out.mkdir()
        target = tmp_path / "link"
        target.symlink_to(out, target_is_directory=True)
    elif alias == "relative":
        monkeypatch.chdir(tmp_path)
        target = Path("out")
    paused = _Paused(monkeypatch, projection, "_png")
    paused.start(*args, target, crop=(0, 0, 100, 100))
    try:
        check_projection(*args, out)
        before = _hashes(out)
    finally:
        error = paused.finish()
    assert isinstance(error, FileExistsError) and "--overwrite" in str(error)
    assert sorted(p.name for p in out.iterdir()) == sorted(OUTPUT_FILES)
    assert _hashes(out) == before


@pytest.mark.parametrize("overwrite", [False, True])
def test_held_lock_rejects_second_publisher(tmp_path, monkeypatch, overwrite):
    args = (_image(tmp_path), _calib(tmp_path), _points(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    link = tmp_path / "link"
    link.symlink_to(out, target_is_directory=True)
    paused = _Paused(monkeypatch, os, "replace")
    paused.start(*args, out)
    try:
        assert (out / ".projection.lock").is_dir()
        with pytest.raises(OSError, match="占用"):
            check_projection(*args, link, crop=(0, 0, 100, 100), overwrite=overwrite)
        assert (out / ".projection.lock").is_dir()
    finally:
        error = paused.finish()
    assert error is None
    assert sorted(p.name for p in out.iterdir()) == sorted([*OUTPUT_FILES, "keep.txt"])
    check_projection(*args, link, crop=(0, 0, 100, 100), overwrite=True)
    assert cv2.imread(str(out / "rectified.png")).shape[:2] == (100, 100)
    assert cv2.imread(str(out / "rectified_overlay.png")).shape[:2] == (100, 100)
    assert (out / "keep.txt").read_text() == "keep"


@pytest.mark.parametrize("extra", [(), ("--overwrite",)])
def test_cli_reports_stale_lock(tmp_path, extra):
    out = tmp_path / "out"
    (out / ".projection.lock").mkdir(parents=True)
    code, text = _cli(_image(tmp_path), _calib(tmp_path), _points(tmp_path), out, *extra)
    assert code == 1 and "占用" in text
    assert [p.name for p in out.iterdir()] == [".projection.lock"]


def _dataset_calib(ds_dir: Path, name: str = "calib.json", model: str = "radtan") -> Path:
    cam = {
        "camera_model": "fisheye" if model == "equidistant" else "pinhole",
        "distortion_model": model,
        "K": K.tolist(),
        "D": MODELS.get(model, []),
    }
    path = ds_dir / name
    path.write_text(
        json.dumps({
            "resolution": [W, H],
            "left": cam,
            "right": cam,
            "R": np.asarray(R_RL).tolist(),
            "t": list(map(float, T_RL)),
            "translation_unit": "m",
        }),
        encoding="utf-8",
    )
    return path


def _read_dataset_csv(out: Path) -> list[dict[str, str]]:
    with (out / "projection.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_dataset_mode_minimal_no_media_no_png_no_remap(tmp_path, monkeypatch):
    """Dataset dir with only calib + projection_points.csv runs purely numerically without PNGs."""
    ds = tmp_path / "ds_minimal"
    ds.mkdir()
    _dataset_calib(ds)
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [
        (0, "p_ok", *POINTS["a"]),
        (0, "p_neg", 0.0, 0.0, -1.0),
        (0, "p_oob", 5.0, 0.0, 1.0),
    ])

    def _forbid(*_args, **_kwargs):
        raise AssertionError("dataset mode must not decode media, call remap, or encode PNGs")

    monkeypatch.setattr(cv2, "imdecode", _forbid)
    monkeypatch.setattr(cv2, "imread", _forbid)
    monkeypatch.setattr(cv2, "remap", _forbid)
    monkeypatch.setattr(cv2, "imencode", _forbid)

    out = tmp_path / "ds_out"
    res = CliRunner().invoke(app, ["check-projection", str(ds), "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert [p.name for p in out.iterdir()] == ["projection.csv"]
    assert "未核验实际媒体尺寸" in res.output
    assert "未打开或解码" in res.output
    assert "遮挡" in res.output

    with (out / "projection.csv").open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["frame_index", "input_status", *projection.COLUMNS]
        rows = list(reader)
    assert [(r["frame_index"], r["id"], r["input_status"]) for r in rows] == [
        ("0", "p_neg", "present"),
        ("0", "p_ok", "present"),
        ("0", "p_oob", "present"),
    ]
    by_id = {r["id"]: r for r in rows}
    R1, P1 = _rect_reference("radtan")
    np.testing.assert_allclose(_uv(by_id["p_ok"], "raw"), _raw_reference(POINTS["a"], "radtan"), atol=1e-6)
    np.testing.assert_allclose(_uv(by_id["p_ok"], "rect"), _rect_uv(POINTS["a"], R1, P1), atol=1e-6)
    assert by_id["p_ok"]["raw_status"] == "ok"
    assert by_id["p_ok"]["raw_offset_status"] == UNVERIFIED
    assert by_id["p_ok"]["crop_offset_status"] == UNVERIFIED
    assert by_id["p_neg"]["raw_status"] == "non_positive_depth"
    assert by_id["p_neg"]["raw_u"] == ""
    assert by_id["p_oob"]["raw_status"] == "out_of_bounds"
    assert float(by_id["p_oob"]["raw_u"]) > W


def test_dataset_mode_reused_ids_unsorted_labels_crop_and_threshold(tmp_path):
    """Same ID across frames, numeric frame order (2 before 10), crop shift, and threshold check."""
    ds = tmp_path / "ds_align"
    ds.mkdir()
    _dataset_calib(ds)
    crop = (20, 15, 250, 180)
    R1, P1 = _rect_reference("radtan")
    raw_a = _raw_reference(POINTS["a"], "radtan")
    crop_a = _rect_uv(POINTS["a"], R1, P1) - crop[:2]
    crop_b = _rect_uv(POINTS["b"], R1, P1) - crop[:2]

    # Construct a point strictly inside full rectified canvas (u=285) but outside crop [20, 270)
    in_rect_out_crop = np.linalg.inv(P1[:, :3] @ R1) @ np.array([285.0, 120.0, 1.0])

    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [
        (10, "same", *POINTS["b"]),
        (2, "same", *POINTS["a"]),
        (2, "oob_crop", *in_rect_out_crop.tolist()),
    ])
    # Deliberately unsorted labels in reverse frame order
    _csv(ds / "projection_raw_labels.csv", "frame_index,id,u,v", [
        (2, "same", raw_a[0] + 0.5, raw_a[1]),
    ])
    _csv(ds / "projection_rect_labels.csv", "frame_index,id,u,v", [
        (10, "same", crop_b[0] + 3.0, crop_b[1]),
        (2, "same", crop_a[0] + 0.5, crop_a[1]),
    ])

    out = tmp_path / "align_out"
    res = CliRunner().invoke(
        app,
        [
            "check-projection", str(ds),
            "--crop", ",".join(map(str, crop)),
            "--threshold", "1.5",
            "-o", str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    rows = _read_dataset_csv(out)
    # Numeric frame order: 2 before 10; within frame 2, "oob_crop" before "same"
    assert [(r["frame_index"], r["id"]) for r in rows] == [
        ("2", "oob_crop"),
        ("2", "same"),
        ("10", "same"),
    ]
    # Frame 2 "same": within threshold on both raw and crop
    r2 = rows[1]
    assert r2["input_status"] == "present"
    assert r2["raw_offset_status"] == "ok"
    assert r2["crop_offset_status"] == "ok"
    np.testing.assert_allclose(float(r2["crop_du"]), -0.5, atol=1e-5)
    # Frame 10 "same": exceeded threshold on crop, unverified on raw
    r10 = rows[2]
    assert r10["raw_offset_status"] == UNVERIFIED
    assert r10["crop_offset_status"] == "exceeded"
    np.testing.assert_allclose(float(r10["crop_error"]), 3.0, atol=1e-5)
    # Out-of-crop finite coordinates preserved (inside full rectified canvas, outside crop)
    assert rows[0]["rect_status"] == "ok"
    assert rows[0]["crop_status"] == "out_of_bounds"
    np.testing.assert_allclose(float(rows[0]["crop_u"]), 285.0 - crop[0], atol=1e-5)


def test_dataset_mode_missing_3d_via_manifest_and_label_only_keys(tmp_path):
    """Manifest frames and label-only keys emit missing_3d; without manifest no gaps are inferred."""
    ds = tmp_path / "ds_missing"
    ds.mkdir()
    _dataset_calib(ds)
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [
        (0, "p0", *POINTS["a"]),
        (3, "p3", *POINTS["a"]),
    ])
    _csv(ds / "projection_raw_labels.csv", "frame_index,id,u,v", [
        (1, "lbl_only", 100.0, 80.0),
    ])

    # Without projection_frames.csv: frame 2 must NOT be inferred
    out_no_manifest = tmp_path / "no_manifest"
    res0 = CliRunner().invoke(app, ["check-projection", str(ds), "-o", str(out_no_manifest)])
    assert res0.exit_code == 0, res0.output
    rows0 = _read_dataset_csv(out_no_manifest)
    assert [(r["frame_index"], r["id"], r["input_status"]) for r in rows0] == [
        ("0", "p0", "present"),
        ("1", "lbl_only", "missing_3d"),
        ("3", "p3", "present"),
    ]
    lbl_row = rows0[1]
    assert float(lbl_row["raw_label_u"]) == 100.0
    assert float(lbl_row["raw_label_v"]) == 80.0
    assert lbl_row["raw_offset_status"] == "no_projection"
    assert lbl_row["crop_offset_status"] == UNVERIFIED

    # With projection_frames.csv: frame 2 IS emitted as missing_3d; frames 0, 1, 3 are not duplicated
    _csv(ds / "projection_frames.csv", "frame_index", [(0,), (1,), (2,), (3,)])
    out_with_manifest = tmp_path / "with_manifest"
    res1 = CliRunner().invoke(app, ["check-projection", str(ds), "-o", str(out_with_manifest)])
    assert res1.exit_code == 0, res1.output
    rows1 = _read_dataset_csv(out_with_manifest)
    assert [(r["frame_index"], r["id"], r["input_status"]) for r in rows1] == [
        ("0", "p0", "present"),
        ("1", "lbl_only", "missing_3d"),
        ("2", "", "missing_3d"),
        ("3", "p3", "present"),
    ]
    assert rows1[2]["raw_status"] == "missing_3d"
    assert rows1[2]["raw_offset_status"] == UNVERIFIED
    assert rows1[2]["crop_offset_status"] == UNVERIFIED


def test_dataset_mode_missing_inputs_and_bad_csv_diagnostics(tmp_path):
    """Missing points, empty combined inputs, duplicates, and invalid frame_index exit 1 with context."""
    runner = CliRunner()

    # Missing calibration
    no_calib = tmp_path / "no_calib"
    no_calib.mkdir()
    _csv(no_calib / "projection_points.csv", "frame_index,id,x,y,z", [(0, "a", *POINTS["a"])])
    res = runner.invoke(app, ["check-projection", str(no_calib), "-o", str(tmp_path / "o1")])
    assert res.exit_code == 1
    assert "标定" in res.output

    # Missing points file
    no_pts = tmp_path / "no_pts"
    no_pts.mkdir()
    _dataset_calib(no_pts)
    res = runner.invoke(app, ["check-projection", str(no_pts), "-o", str(tmp_path / "o2")])
    assert res.exit_code == 1
    assert "projection_points.csv" in _flat_cli(res.output)

    # Valid headers but zero rows across all inputs
    empty_ds = tmp_path / "empty_ds"
    empty_ds.mkdir()
    _dataset_calib(empty_ds)
    _csv(empty_ds / "projection_points.csv", "frame_index,id,x,y,z", [])
    _csv(empty_ds / "projection_frames.csv", "frame_index", [])
    res = runner.invoke(app, ["check-projection", str(empty_ds), "-o", str(tmp_path / "o3")])
    assert res.exit_code == 1
    assert "为空" in res.output

    bad_cases = [
        ("projection_points.csv", "frame_index,id,x,y,z", [(0, "a", 0, 0, 1), (0, "a", 0, 0, 2)], "第 3 行"),
        ("projection_points.csv", "frame_index,id,x,y,z", [(-1, "a", 0, 0, 1)], "第 2 行"),
        ("projection_points.csv", "frame_index,id,x,y,z", [("1.5", "a", 0, 0, 1)], "第 2 行"),
        ("projection_points.csv", "frame_index,id,x,y,z", [(0, "a", "bad", 0, 1)], "第 2 行"),
        ("projection_frames.csv", "frame_index", [(0,), (0,)], "第 3 行"),
        ("projection_frames.csv", "frame_index", [("abc",)], "第 2 行"),
    ]
    for i, (filename, header, rows, expected_line) in enumerate(bad_cases):
        ds = tmp_path / f"bad_{i}"
        ds.mkdir()
        _dataset_calib(ds)
        _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "ok", *POINTS["a"])])
        _csv(ds / filename, header, rows)
        res = runner.invoke(app, ["check-projection", str(ds), "-o", str(tmp_path / f"bo_{i}")])
        assert res.exit_code == 1, (filename, rows, res.output)
        flat = _flat_cli(res.output)
        assert filename in flat
        assert "".join(expected_line.split()) in flat


def test_dataset_mode_preserves_pngs_protects_inputs_and_legacy_missing_options(tmp_path):
    """Directory mode only manages projection.csv, leaves existing PNGs intact, and keeps legacy CLI."""
    ds = tmp_path / "ds_safe"
    ds.mkdir()
    _dataset_calib(ds)
    pts_path = _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "a", *POINTS["a"])])
    orig_pts_bytes = pts_path.read_bytes()

    # Pre-existing PNGs in output dir must not conflict, be overwritten, or be removed
    out = tmp_path / "out_with_pngs"
    out.mkdir()
    sentinel = b"SENTINEL_PNG_BYTES"
    for name in ("rectified.png", "raw_overlay.png", "rectified_overlay.png"):
        (out / name).write_bytes(sentinel)

    runner = CliRunner()
    res = runner.invoke(app, ["check-projection", str(ds), "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / "projection.csv").is_file()
    for name in ("rectified.png", "raw_overlay.png", "rectified_overlay.png"):
        assert (out / name).read_bytes() == sentinel

    # Overwriting existing projection.csv requires --overwrite
    res_dup = runner.invoke(app, ["check-projection", str(ds), "-o", str(out)])
    assert res_dup.exit_code == 1
    res_ow = runner.invoke(app, ["check-projection", str(ds), "-o", str(out), "--overwrite"])
    assert res_ow.exit_code == 0, res_ow.output
    for name in ("rectified.png", "raw_overlay.png", "rectified_overlay.png"):
        assert (out / name).read_bytes() == sentinel

    # Reject symlinked projection.csv pointing at an input file
    sym_out = tmp_path / "sym_out"
    sym_out.mkdir()
    (sym_out / "projection.csv").symlink_to(pts_path)
    res_sym = runner.invoke(app, ["check-projection", str(ds), "-o", str(sym_out), "--overwrite"])
    assert res_sym.exit_code == 1
    assert pts_path.read_bytes() == orig_pts_bytes

    # Stale lock rejects dataset mode
    lock_out = tmp_path / "lock_out"
    (lock_out / ".projection.lock").mkdir(parents=True)
    res_lock = runner.invoke(app, ["check-projection", str(ds), "-o", str(lock_out)])
    assert res_lock.exit_code == 1 and "占用" in res_lock.output

    # Legacy image mode still requires --calib and --points
    img = _image(tmp_path)
    assert runner.invoke(app, ["check-projection", str(img)]).exit_code == 2
    assert runner.invoke(app, ["check-projection", str(img), "--calib", str(ds / "calib.json")]).exit_code == 2


@pytest.mark.parametrize(("filename", "payload", "expected_line"), [
    # Exact acceptance repro case (LF)
    ("projection_points.csv", b"frame_index,id,x,y,z\n2,tip,0,0,1\n3,\xff,0,0,1\n", "第3行"),
    # BOM + CRLF + multiline quoted field before invalid byte
    (
        "projection_raw_labels.csv",
        b'\xef\xbb\xbfframe_index,id,u,v\r\n1,"a\r\nb",10,20\r\n2,\xff,10,20\r\n',
        "第4行",
    ),
    # Invalid byte inside a multiline quoted field (bare CR line endings)
    (
        "projection_rect_labels.csv",
        b'frame_index,id,u,v\r1,"line1\r\xff",10,20\r',
        "第3行",
    ),
    # Frames manifest bad UTF-8
    ("projection_frames.csv", b"frame_index\n0\n1\n\xff\n", "第4行"),
    # BOM immediately followed by newline and invalid byte
    ("projection_points.csv", b"\xef\xbb\xbf\n\xff\n", "第2行"),
    # Chunk boundary: trailing CR (byte 65535) split from LF (byte 65536) before bad UTF-8
    (
        "projection_points.csv",
        b"frame_index,id,x,y,z\n0," + b"a" * (65535 - 29) + b",0,0,1\r\n1,\xff,0,0,1\n",
        "第3行",
    ),
    # Chunk boundary: truncated multibyte UTF-8 byte (byte 65535) split before LF (byte 65536)
    (
        "projection_points.csv",
        b"frame_index,id,x,y,z\n0," + b"a" * (65535 - 23) + b"\xc3\n1,ok,0,0,1\n",
        "第2行",
    ),
])
def test_dataset_mode_bad_utf8_reports_file_and_physical_line(
    tmp_path, filename, payload, expected_line
):
    ds = tmp_path / "ds_utf8"
    ds.mkdir()
    _dataset_calib(ds)
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "ok", *POINTS["a"])])
    (ds / filename).write_bytes(payload)
    out = tmp_path / "out_utf8"
    res = CliRunner().invoke(app, ["check-projection", str(ds), "-o", str(out)])
    assert res.exit_code == 1, res.output
    flat = _flat_cli(res.output)
    assert filename in flat
    assert expected_line in flat
    assert "UTF-8" in flat
    assert not out.exists()


def test_dataset_mode_bom_multiline_header_lines_and_huge_frame_index(tmp_path):
    runner = CliRunner()

    # Valid BOM + multiline quoted field still works normally
    ds_ok = tmp_path / "ds_ok"
    ds_ok.mkdir()
    _dataset_calib(ds_ok)
    (ds_ok / "projection_points.csv").write_bytes(
        b'\xef\xbb\xbfframe_index,id,x,y,z\n2,"tip\nend",0,0,1\n'
    )
    out_ok = tmp_path / "out_ok"
    res_ok = runner.invoke(app, ["check-projection", str(ds_ok), "-o", str(out_ok)])
    assert res_ok.exit_code == 0, res_ok.output
    rows = _read_dataset_csv(out_ok)
    assert len(rows) == 1 and rows[0]["frame_index"] == "2" and rows[0]["id"] == "tip\nend"

    # Missing/duplicate header columns and empty file report line 1 in dataset mode
    header_cases = [
        ("projection_points.csv", b"frame_index,id,x,y\n", "缺少列"),
        ("projection_points.csv", b"frame_index,id,x,y,z,x\n", "重复列名"),
        ("projection_points.csv", b"", "缺少列"),
        ("projection_frames.csv", b"frame_index,frame_index\n", "重复列名"),
        ("projection_frames.csv", b"other\n", "缺少列"),
    ]
    for i, (filename, content, expected_msg) in enumerate(header_cases):
        ds = tmp_path / f"hdr_{i}"
        ds.mkdir()
        _dataset_calib(ds)
        _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "ok", *POINTS["a"])])
        (ds / filename).write_bytes(content)
        out = tmp_path / f"hdr_out_{i}"
        res = runner.invoke(app, ["check-projection", str(ds), "-o", str(out)])
        assert res.exit_code == 1, (filename, content, res.output)
        flat = _flat_cli(res.output)
        assert filename in flat and "第1行" in flat and expected_msg in flat
        assert not out.exists()

    # Pure-digit frame_index exceeding Python int conversion limit reports file and line
    huge = "9" * (sys.get_int_max_str_digits() + 1)
    for filename, header, row in (
        ("projection_points.csv", "frame_index,id,x,y,z", (huge, "a", 0, 0, 1)),
        ("projection_frames.csv", "frame_index", (huge,)),
    ):
        ds = tmp_path / f"huge_{filename}"
        ds.mkdir()
        _dataset_calib(ds)
        _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "ok", *POINTS["a"])])
        _csv(ds / filename, header, [row])
        out = tmp_path / f"huge_out_{filename}"
        res = runner.invoke(app, ["check-projection", str(ds), "-o", str(out)])
        assert res.exit_code == 1, (filename, res.output)
        flat = _flat_cli(res.output)
        assert filename in flat and "第2行" in flat and "上限" in flat
        assert not out.exists()


def test_dataset_mode_row_view_counts_and_special_csv_ids(tmp_path):
    """Dataset result row view, counts(), and CSV quoting match eager semantics on mixed inputs."""
    ds = tmp_path / "ds_view"
    ds.mkdir()
    _dataset_calib(ds)
    special_id = 'a,b"c\nd'
    # Unsorted frames + special CSV chars + label-only key + manifest missing frame
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [
        (5, special_id, *POINTS["a"]),
        (1, "neg", 0.0, 0.0, -1.0),
    ])
    _csv(ds / "projection_raw_labels.csv", "frame_index,id,u,v", [
        (5, special_id, 100.0, 80.0),
        (3, 'lbl,"only"', 120.0, 90.0),
    ])
    _csv(ds / "projection_frames.csv", "frame_index", [(1,), (2,), (3,), (5,)])

    out = tmp_path / "out_view"
    res = projection.check_dataset_projection(ds, out, crop=(10, 10, 260, 180), threshold=2.0)

    assert len(res.rows) == 4
    materialized = list(res.rows)
    assert res.rows == materialized
    assert res.rows[0] == materialized[0]
    assert res.rows[-1] == materialized[-1]
    assert res.rows[1:3] == materialized[1:3]
    assert [(r["frame_index"], r["id"], r["input_status"]) for r in materialized] == [
        (1, "neg", "present"),
        (2, "", "missing_3d"),
        (3, 'lbl,"only"', "missing_3d"),
        (5, special_id, "present"),
    ]
    assert res.rows[1]["x"] is None
    assert res.rows[2]["raw_label_u"] == 120.0
    assert res.rows[2]["raw_offset_status"] == "no_projection"

    # Precomputed status counts match manual iteration and return fresh copies
    for col in (
        "input_status", "raw_status", "rect_status",
        "crop_status", "raw_offset_status", "crop_offset_status", "id",
    ):
        expected_counts = Counter(r[col] for r in materialized)
        got_counts = res.counts(col)
        assert got_counts == expected_counts
        got_counts["mutated"] = 99
        assert "mutated" not in res.counts(col)

    # Round-trip CSV preserves special IDs with commas, quotes, and newlines
    csv_rows = _read_dataset_csv(out)
    assert [(r["frame_index"], r["id"], r["input_status"]) for r in csv_rows] == [
        ("1", "neg", "present"),
        ("2", "", "missing_3d"),
        ("3", 'lbl,"only"', "missing_3d"),
        ("5", special_id, "present"),
    ]


def test_dataset_mode_extreme_error_overflow_and_csv_escaping_roundtrip(tmp_path):
    """Overflowing hypot error writes empty CSV cell matching API None; CR/LF/comma/quote IDs round-trip."""
    ds = tmp_path / "ds_extreme"
    ds.mkdir()
    cam = {
        "camera_model": "pinhole",
        "distortion_model": "none",
        "K": [[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]],
        "D": [],
    }
    (ds / "calib.json").write_text(
        json.dumps({
            "resolution": [320, 240],
            "left": cam,
            "right": cam,
            "R": np.eye(3).tolist(),
            "t": [-0.12, 0.0, 0.0],
            "translation_unit": "m",
        }),
        encoding="utf-8",
    )

    tricky_ids = [
        'extreme,0',
        'q"quote',
        'bare\rcr',
        'lf\nbreak',
        'crlf\r\nbreak',
    ]
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [
        (0, tricky_ids[0], 6.5e305, 6.5e305, 1.0),
        (1, tricky_ids[1], 0.0, 0.0, 1.0),
        (2, tricky_ids[2], 0.0, 0.0, 1.0),
        (3, tricky_ids[3], 0.0, 0.0, 1.0),
        (4, tricky_ids[4], 0.0, 0.0, 1.0),
    ])
    _csv(ds / "projection_raw_labels.csv", "frame_index,id,u,v", [
        (0, tricky_ids[0], 160.0, 120.0),
    ])
    _csv(ds / "projection_rect_labels.csv", "frame_index,id,u,v", [
        (0, tricky_ids[0], 160.0, 120.0),
    ])

    out = tmp_path / "out_extreme"
    res = projection.check_dataset_projection(ds, out, threshold=2.0)

    with (out / "projection.csv").open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))

    assert len(csv_rows) == len(res.rows) == 5
    # Exact overflow point contract: crop_error and raw_error overflow -> None in API and "" in CSV
    api0 = res.rows[0]
    csv0 = csv_rows[0]
    assert api0["crop_status"] == "out_of_bounds"
    assert api0["crop_offset_status"] == "exceeded"
    assert api0["crop_error"] is None
    assert api0["raw_error"] is None
    assert csv0["crop_status"] == "out_of_bounds"
    assert csv0["crop_offset_status"] == "exceeded"
    assert csv0["crop_error"] == ""
    assert csv0["raw_error"] == ""

    # Every single column matches between CSV cells and API row serialization
    for api_row, csv_row in zip(res.rows, csv_rows, strict=True):
        for col in projection.DATASET_COLUMNS:
            assert csv_row[col] == str(projection._cell(api_row[col])), (col, api_row[col], csv_row[col])

    # Special IDs (comma, quote, bare CR, LF, CRLF) round-trip verbatim
    assert [r["id"] for r in csv_rows] == tricky_ids
    assert [r["id"] for r in res.rows] == tricky_ids


def _drop_right(data):
    del data["right"]


def _drop_extrinsics(data):
    del data["R"]
    del data["t"]


def _zero_baseline(data):
    data["t"] = [0.0, 0.0, 0.0]


def _bad_distortion_count(data):
    data["left"]["D"] = [0.1, 0.2]
    data["right"]["D"] = [0.1, 0.2]


def _nonzero_none_distortion(data):
    data["left"]["distortion_model"] = "none"
    data["right"]["distortion_model"] = "none"
    data["left"]["D"] = [0.1, 0.0, 0.0, 0.0]
    data["right"]["D"] = [0.1, 0.0, 0.0, 0.0]


def _nonzero_zero_distortion(data):
    data["left"]["distortion_model"] = "zero"
    data["right"]["distortion_model"] = "zero"
    data["left"]["D"] = [0.0, 0.2, 0.0, 0.0]
    data["right"]["D"] = [0.0, 0.2, 0.0, 0.0]


def _mismatch_camera_model(data):
    data["right"]["camera_model"] = "fisheye"
    data["right"]["distortion_model"] = "equidistant"
    data["right"]["D"] = MODELS["equidistant"]


def _nan_translation(data):
    data["t"] = [math.nan, 0.0, 0.0]


def _nan_rotation(data):
    data["R"][0][0] = math.nan


def _assert_projection_gate_matches(tmp_path, calib_path, expected):
    image, points = _image(tmp_path), _points(tmp_path)
    path_check = projection.validate_projection_calibration_path(calib_path)
    report, findings = inspect_calibration(calib_path, AuditConfig())
    report_check = projection.validate_projection_calibration_report(report, findings)
    assert path_check.ok is False
    assert path_check.reason
    assert all(token in path_check.reason for token in expected), path_check.reason
    if report is None or not report_check.ok:
        assert report_check.reason == path_check.reason
    with pytest.raises(ValueError) as image_exc:
        check_projection(image, calib_path, points, tmp_path / "img_out")
    ds = tmp_path / "ds_gate"
    ds.mkdir()
    copied = ds / Path(calib_path).name
    copied.write_bytes(Path(calib_path).read_bytes())
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "a", *POINTS["a"])])
    with pytest.raises(ValueError) as dataset_exc:
        projection.check_dataset_projection(ds, tmp_path / "ds_out", calib_path=copied)
    assert str(image_exc.value) == path_check.reason
    assert str(dataset_exc.value) == path_check.reason
    return path_check


def test_valid_calibration_gate_matches_check_projection(tmp_path):
    image, points = _image(tmp_path), _points(tmp_path)
    for model in ("none", "zero", "radtan", "rational_polynomial", "equidistant"):
        calib = _calib(tmp_path, model, camera="fisheye" if model == "equidistant" else "pinhole")
        path_check = projection.validate_projection_calibration_path(calib)
        image_check = projection.validate_projection_calibration_path(calib, size=(W, H))
        report, findings = inspect_calibration(calib, AuditConfig())
        report_check = projection.validate_projection_calibration_report(report, findings)
        assert path_check.ok and image_check.ok and report_check.ok
        assert path_check.reason is None and report_check.reason is None
        assert path_check.calib is not None and path_check.P1 is not None
        assert path_check.size == (W, H) and image_check.size == (W, H)
        rect = projection.validate_projection_rectification(path_check.calib, (W, H))
        assert rect.ok and rect.R1 is not None
        check_projection(image, calib, points, tmp_path / f"ok_{model}")


@pytest.mark.parametrize(("mutate", "expected"), [
    (None, ["不支持的相机模型"]),
    (_resize_right, ["左右目标定分辨率不同", "320x240", "640x480"]),
    (_shear, ["外参 R 不是有效旋转矩阵"]),
    (_reflect, ["外参 R 不是有效旋转矩阵"]),
    (_zero_baseline, ["基线长度接近 0"]),
    (_drop_right, ["解析失败", "left/right"]),
    (_drop_extrinsics, ["缺少左右目外参"]),
    (_bad_distortion_count, ["畸变系数数量无效"]),
    (_nonzero_none_distortion, ["畸变系数非零"]),
    (_nonzero_zero_distortion, ["畸变系数非零"]),
    (_mismatch_camera_model, ["左右相机模型不一致"]),
    (_nan_translation, ["基线长度接近 0"]),
    (_nan_rotation, ["外参含非有限值"]),
    (_set_k(0, 0, 0.0), ["fx"]),
    (_set_k(1, 1, -5.0), ["fy"]),
    (_set_k(0, 1, 0.5), ["斜切"]),
    (_set_k(2, 2, 2.0), ["K"]),
    (_set_k(0, 1, math.nan), ["非有限值"]),
])
def test_extracted_calibration_gate_matches_check_projection(tmp_path, mutate, expected):
    if mutate is None:
        calib = _calib(tmp_path, "none", camera="omni")
    else:
        calib = _edit_calib(tmp_path, mutate)
    _assert_projection_gate_matches(tmp_path, calib, expected)


def test_parse_error_gate_matches_check_projection(tmp_path):
    calib = tmp_path / "broken.json"
    calib.write_text("{", encoding="utf-8")
    _assert_projection_gate_matches(tmp_path, calib, ["标定文件解析失败", "broken.json"])


def test_report_gate_rejects_missing_stereo_cameras(tmp_path):
    report, findings = inspect_calibration(_calib(tmp_path), AuditConfig())
    report.right = None
    checked = projection.validate_projection_calibration_report(report, findings)
    assert checked.ok is False
    assert checked.reason == "标定文件缺少左右相机内参"


def test_rectification_gate_matches_check_projection(tmp_path, monkeypatch):
    original = projection._rectification

    def shifted(calib, size):
        K1, D1, R1, P1 = original(calib, size)
        P1 = P1.copy()
        P1[0, 3] = 5.0
        return K1, D1, R1, P1

    monkeypatch.setattr(projection, "_rectification", shifted)
    calib = _calib(tmp_path)
    path_check = projection.validate_projection_calibration_path(calib)
    assert path_check.ok is False
    assert path_check.reason and "参考原点" in path_check.reason
    with pytest.raises(ValueError) as image_exc:
        check_projection(_image(tmp_path), calib, _points(tmp_path), tmp_path / "img_out")
    ds = tmp_path / "ds_rect"
    ds.mkdir()
    _dataset_calib(ds)
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [(0, "a", *POINTS["a"])])
    with pytest.raises(ValueError) as dataset_exc:
        projection.check_dataset_projection(ds, tmp_path / "ds_out")
    assert str(image_exc.value) == path_check.reason
    assert str(dataset_exc.value) == path_check.reason


DS_XI, DS_ALPHA = -0.18, 0.59
DS_FX = DS_FY = 260.0
DS_CX, DS_CY = 160.0, 120.0


def _ds_project(xyz):
    x, y, z = xyz
    d1 = math.sqrt(x * x + y * y + z * z)
    k = DS_XI * d1 + z
    d2 = math.sqrt(x * x + y * y + k * k)
    denom = DS_ALPHA * d2 + (1.0 - DS_ALPHA) * k
    w1 = DS_ALPHA / (1.0 - DS_ALPHA) if DS_ALPHA <= 0.5 else (1.0 - DS_ALPHA) / DS_ALPHA
    w2 = (w1 + DS_XI) / math.sqrt(2.0 * w1 * DS_XI + DS_XI * DS_XI + 1.0)
    if d1 <= 0 or denom <= 1e-12 or z <= -w2 * d1:
        return None
    return np.array([DS_FX * x / denom + DS_CX, DS_FY * y / denom + DS_CY])


def _ds_calib(tmp: Path, name: str = "ds.json") -> Path:
    cam = {
        "camera_model": "ds",
        "distortion_model": "none",
        "intrinsics": [DS_XI, DS_ALPHA, DS_FX, DS_FY, DS_CX, DS_CY],
        "distortion_coeffs": [],
        "resolution": [W, H],
    }
    T = np.eye(4)
    T[:3, :3] = R_RL
    T[:3, 3] = T_RL
    path = tmp / name
    path.write_text(json.dumps({
        "cam0": cam,
        "cam1": {**cam, "T_cn_cnm1": T.tolist()},
    }))
    return path


def test_double_sphere_single_image_matches_independent_projection(tmp_path):
    out = tmp_path / "out"
    crop = (21, 13, 251, 181)
    check_projection(_image(tmp_path), _ds_calib(tmp_path), _points(tmp_path), out, crop=crop)
    rows = _read(out)
    report, _ = inspect_calibration(_ds_calib(tmp_path), AuditConfig())
    checked = projection.validate_projection_rectification(report, (W, H))
    assert checked.ok and checked.R1 is not None and checked.P1 is not None
    for key, xyz in POINTS.items():
        row = rows[key]
        raw = _ds_project(xyz)
        rect = _rect_uv(xyz, checked.R1, checked.P1)
        np.testing.assert_allclose(_uv(row, "raw"), raw, rtol=0, atol=1e-6)
        np.testing.assert_allclose(_uv(row, "rect"), rect, rtol=0, atol=1e-6)
        np.testing.assert_allclose(_uv(row, "crop"), rect - crop[:2], rtol=0, atol=1e-6)
        assert row["raw_status"] == row["rect_status"] == row["crop_status"] == "ok"
    assert cv2.imread(str(out / "rectified.png")).shape == (181, 251, 3)


def test_double_sphere_dataset_projection_and_domain(tmp_path):
    ds = tmp_path / "ds_ds"
    ds.mkdir()
    _ds_calib(ds, "calib.json")
    w1 = DS_ALPHA / (1.0 - DS_ALPHA)
    w2 = (w1 + DS_XI) / math.sqrt(2.0 * w1 * DS_XI + DS_XI * DS_XI + 1.0)
    z_ok = -0.2
    behind_ok = (math.sqrt(1.0 - z_ok * z_ok), 0.0, z_ok)  # d1=1, z > -w2
    assert behind_ok[2] > -w2
    z_bad = -0.9
    behind_bad = (math.sqrt(max(0.0, 1.0 - z_bad * z_bad)), 0.0, z_bad)
    _csv(ds / "projection_points.csv", "frame_index,id,x,y,z", [
        (0, "ok", *POINTS["a"]),
        (0, "behind_ok", *behind_ok),
        (0, "behind_bad", *behind_bad),
        (0, "origin", 0.0, 0.0, 0.0),
    ])
    out = tmp_path / "ds_out"
    projection.check_dataset_projection(ds, out)
    rows = {r["id"]: r for r in _read_dataset_csv(out)}
    np.testing.assert_allclose(_uv(rows["ok"], "raw"), _ds_project(POINTS["a"]), atol=1e-6)
    assert rows["ok"]["raw_status"] == "ok"
    assert rows["behind_ok"]["raw_status"] in {"ok", "out_of_bounds"}
    assert rows["behind_bad"]["raw_status"] == "outside_model_domain"
    assert rows["origin"]["raw_status"] == "outside_model_domain"


def test_invalid_double_sphere_reason_matches_inspect_and_projection(tmp_path):
    cam = {
        "camera_model": "ds",
        "distortion_model": "none",
        "intrinsics": [DS_XI, 1.2, DS_FX, DS_FY, DS_CX, DS_CY],
        "distortion_coeffs": [],
        "resolution": [W, H],
    }
    T = np.eye(4)
    T[0, 3] = -0.12
    path = tmp_path / "bad_ds.yaml"
    path.write_text(yaml.safe_dump({"cam0": cam, "cam1": {**cam, "T_cn_cnm1": T.tolist()}}))
    _report, findings = inspect_calibration(path, AuditConfig())
    fail = next(f for f in findings if f.severity.value == "FAIL")
    checked = projection.validate_projection_calibration_path(path)
    assert checked.ok is False
    assert checked.reason == fail.message
    assert "alpha" in fail.message
    with pytest.raises(ValueError) as exc:
        check_projection(_image(tmp_path), path, _points(tmp_path), tmp_path / "o")
    assert str(exc.value) == fail.message
