"""End-to-end tests for stereo dataset auditing using synthetic textured stereo videos."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from io import StringIO
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from dataset_tools.analysis.stereo.config import AuditConfig, AuditThresholds, DatasetProfile
from dataset_tools.analysis.stereo.models import AuditReport
from dataset_tools.analysis.stereo.pipeline import audit_batch, audit_dataset
from dataset_tools.analysis.stereo.rectify_core import (
    DEFAULT_MIN_CELLS,
    DEFAULT_MIN_MATCHES,
    DEFAULT_P95_FAIL_PX,
    DEFAULT_P95_WARN_PX,
)
from dataset_tools.analysis.stereo.stereo_qa import (
    _build_rectify_maps,
    _rectify_map,
    _stereo_rectify,
    _to_opencv_extrinsics,
)
from dataset_tools.cli import app
from dataset_tools.common.findings import Severity
from dataset_tools.report.stereo.html_report import render_html_report
from dataset_tools.report.stereo.terminal import render_terminal_report

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _make_textured_stereo_pair(
    width: int = 320,
    height: int = 240,
    disparity_px: int = 16,
    distort_k1: float = 0.0,
    black_top: int = 0,
    black_bottom: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a richly textured synthetic stereo pair with exact horizontal positive disparity."""
    rng = np.random.default_rng(seed)
    # Build a wider base canvas so right eye shifts cleanly by disparity_px (x_R = x_L - d)
    canvas = np.full((height, width + abs(disparity_px) + 40, 3), 120, dtype=np.uint8)

    # Rich geometric shapes + checker texture for strong ORB/SIFT matching & straight lines
    for y in range(20, height - 20, 32):
        cv2.line(canvas, (10, y), (canvas.shape[1] - 10, y), (40, 200, 240), 2)
    for x in range(20, canvas.shape[1] - 20, 32):
        cv2.line(canvas, (x, 10), (x, height - 10), (220, 140, 40), 2)

    for _ in range(90):
        cx = int(rng.integers(25, canvas.shape[1] - 25))
        cy = int(rng.integers(25, height - 25))
        r = int(rng.integers(5, 16))
        col = tuple(int(c) for c in rng.integers(30, 250, size=3))
        if rng.random() > 0.5:
            cv2.circle(canvas, (cx, cy), r, col, -1)
            cv2.circle(canvas, (cx, cy), r, (20, 20, 20), 1)
        else:
            cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), col, -1)
            cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), (245, 245, 245), 1)

    # For positive disparity (x_L > x_R): feature at x_canvas appears at x_L = x_canvas - offset_L,
    # x_R = x_canvas - offset_R => x_L - x_R = offset_R - offset_L = disparity_px.
    offset_l = 10
    offset_r = 10 + disparity_px
    left = canvas[:, offset_l : offset_l + width].copy()
    right = canvas[:, offset_r : offset_r + width].copy()

    if abs(distort_k1) > 1e-6:
        # Apply radial distortion cleanly by remapping inverse
        K = np.array([[260.0, 0.0, width / 2.0], [0.0, 260.0, height / 2.0], [0.0, 0.0, 1.0]])
        D = np.array([distort_k1, 0.0, 0.0, 0.0, 0.0])
        map1, map2 = cv2.initUndistortRectifyMap(K, -D, np.eye(3), K, (width, height), cv2.CV_32FC1)
        left = cv2.remap(left, map1, map2, cv2.INTER_LINEAR)
        right = cv2.remap(right, map1, map2, cv2.INTER_LINEAR)

    if black_top > 0:
        left[:black_top, :] = 0
        right[:black_top, :] = 0
    if black_bottom > 0:
        left[-black_bottom:, :] = 0
        right[-black_bottom:, :] = 0

    return left, right


def _write_mp4(path: Path, frames_bgr: list[np.ndarray], fps: int = 30) -> None:
    h, w = frames_bgr[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.codec_context.width = w
        stream.codec_context.height = h
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps * 1000)
        for idx, bgr in enumerate(frames_bgr):
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            frame.pts = idx * 1000
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _kalibr_radtan_yaml(
    width: int = 320,
    height: int = 240,
    baseline_m: float = 0.12,
    invert_t: bool = False,
    k1: float = 0.0,
) -> dict:
    # Standard T_rl has tx = -baseline_m; inverted T_lr has tx = +baseline_m
    tx = baseline_m if invert_t else -baseline_m
    return {
        "cam0": {
            "camera_model": "pinhole",
            "distortion_model": "radtan",
            "intrinsics": [260.0, 260.0, width / 2.0, height / 2.0],
            "distortion_coeffs": [k1, 0.0, 0.0, 0.0],
            "resolution": [width, height],
        },
        "cam1": {
            "camera_model": "pinhole",
            "distortion_model": "radtan",
            "intrinsics": [260.0, 260.0, width / 2.0, height / 2.0],
            "distortion_coeffs": [k1, 0.0, 0.0, 0.0],
            "resolution": [width, height],
            "T_cn_cnm1": [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }


def test_clean_separate_pinhole_dataset_passes(tmp_path: Path) -> None:
    ds = tmp_path / "seq_clean"
    ds.mkdir()

    l_img, r_img = _make_textured_stereo_pair(disparity_px=16, seed=7)
    _write_mp4(ds / "cam0_left.mp4", [l_img] * 12, fps=30)
    _write_mp4(ds / "cam1_right.mp4", [r_img] * 12, fps=30)

    (ds / "camchain.yaml").write_text(
        yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.12)), encoding="utf-8"
    )

    # Synchronized nanosecond timestamps (30 fps = 33.333 ms)
    base_ns = 1_700_000_000_000_000_000
    step_ns = 33_333_333
    (ds / "timestamps_left.csv").write_text(
        "timestamp_ns\n" + "\n".join(str(base_ns + i * step_ns) for i in range(12)),
        encoding="utf-8",
    )
    (ds / "timestamps_right.csv").write_text(
        "timestamp_ns\n" + "\n".join(str(base_ns + i * step_ns + 500_000) for i in range(12)),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_clean"
    report = audit_dataset(ds, config=AuditConfig(output_dir=out_dir))

    assert report.overall_status == Severity.PASS
    assert report.calibration is not None
    assert report.calibration.camera_model == "pinhole"
    assert report.calibration.distortion_model == "radtan"
    assert report.calibration.left is not None and report.calibration.left.total_param_count == 8
    assert abs((report.calibration.baseline_m or 0.0) - 0.12) < 1e-6

    assert report.video is not None and report.video.left is not None and report.video.right is not None
    assert report.video.left.frame_count == 12
    assert report.video.right.frame_count == 12
    assert report.video.left.pixel_format == "yuv420p"
    assert not report.video.left.black_borders.has_black_border

    assert report.timestamps is not None and report.timestamps.left is not None
    assert report.timestamps.left.unit == "ns"
    assert report.timestamps.left.regression_count == 0
    assert report.timestamps.left.jump_count == 0
    assert report.timestamps.sync is not None
    assert report.timestamps.sync.median_offset_ms < 1.0

    assert report.stereo_qa is not None and report.stereo_qa.rectified
    m0 = report.stereo_qa.metrics_alpha0
    assert m0 is not None
    assert m0.epipolar_err_median_px is not None and m0.epipolar_err_median_px < 1.0
    assert m0.positive_disparity_ratio is not None and m0.positive_disparity_ratio > 0.95

    assert (out_dir / "report.html").exists()
    assert (out_dir / "report.json").exists()
    assert (out_dir / "raw_pair.png").exists()
    assert (out_dir / "rect_alpha0.png").exists()
    assert (out_dir / "rect_alpha1.png").exists()
    assert (out_dir / "rect_matches.png").exists()


def test_sbs_black_borders_timestamp_anomalies_and_inverted_extrinsics_diag(tmp_path: Path) -> None:
    ds = tmp_path / "seq_buggy"
    ds.mkdir()

    # SBS video with 16px top/bottom black borders and real positive disparity
    l_img, r_img = _make_textured_stereo_pair(
        disparity_px=18, black_top=16, black_bottom=14, seed=11
    )
    sbs_frame = np.hstack([l_img, r_img])
    _write_mp4(ds / "stereo_sbs.mp4", [sbs_frame] * 10, fps=30)

    # Deliberately invert extrinsics (T_lr stored inside T_cn_cnm1) to verify diagnostic hint!
    (ds / "calib_camchain.yaml").write_text(
        yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.15, invert_t=True)),
        encoding="utf-8",
    )

    # Shared timestamps in ms with 1 regression (frame 4 -> 5) and 1 jump (frame 6 -> 7)
    ts_ms = [0, 33, 66, 99, 132, 120, 165, 290, 323, 356]
    (ds / "timestamps.txt").write_text("\n".join(str(x) for x in ts_ms), encoding="utf-8")

    out_dir = tmp_path / "out_buggy"
    report = audit_dataset(ds, config=AuditConfig(output_dir=out_dir))

    assert report.overall_status == Severity.FAIL
    assert report.video is not None and report.video.layout == "sbs"
    assert report.video.left is not None
    assert report.video.left.eye_width == 320 and report.video.left.eye_height == 240
    assert report.video.left.black_borders.has_black_border
    assert report.video.left.black_borders.top_px >= 14
    assert report.video.left.black_borders.bottom_px >= 12

    assert report.timestamps is not None and report.timestamps.left is not None
    assert report.timestamps.left.unit == "ms"
    assert report.timestamps.left.regression_count == 1
    assert report.timestamps.left.jump_count >= 1

    # Primary QA detects inverted P2[0,3] baseline sign AND background diagnostic identifies invert_extrinsics
    assert report.stereo_qa is not None
    assert report.stereo_qa.metrics_alpha0 is not None
    assert report.stereo_qa.metrics_alpha0.rectified_baseline_sign_ok is False
    assert any(f.code == "STEREO_EXTRINSICS_SIGN_INVERTED" for f in report.findings)
    hyps = {h.hypothesis for h in report.stereo_qa.diagnostic_hints}
    assert "invert_extrinsics" in hyps


def test_swapped_left_right_videos_triggers_negative_disparity_and_diag(tmp_path: Path) -> None:
    ds = tmp_path / "seq_swapped"
    ds.mkdir()
    l_img, r_img = _make_textured_stereo_pair(disparity_px=18, seed=19)
    # Deliberately save right image as left.mp4 and left image as right.mp4
    _write_mp4(ds / "left.mp4", [r_img] * 6, fps=30)
    _write_mp4(ds / "right.mp4", [l_img] * 6, fps=30)
    (ds / "camchain.yaml").write_text(
        yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.12, invert_t=False)),
        encoding="utf-8",
    )

    rep = audit_dataset(ds, config=AuditConfig(output_dir=tmp_path / "out_swapped"))
    assert rep.overall_status == Severity.FAIL
    assert rep.stereo_qa is not None and rep.stereo_qa.metrics_alpha0 is not None
    assert rep.stereo_qa.metrics_alpha0.positive_disparity_ratio is not None
    assert rep.stereo_qa.metrics_alpha0.positive_disparity_ratio < 0.2
    assert any(f.code == "STEREO_DISPARITY_DIRECTION_INVALID" for f in rep.findings)
    assert any(h.hypothesis == "swap_left_right" for h in rep.stereo_qa.diagnostic_hints)


def test_fisheye_and_double_sphere_and_kitti_and_inventory_aggregation(tmp_path: Path) -> None:
    # 1. Fisheye (equidistant 4 params) + OpenCV FileStorage XML + large directory aggregation
    ds_fish = tmp_path / "seq_fisheye"
    ds_fish.mkdir()
    l_img, r_img = _make_textured_stereo_pair(disparity_px=14, seed=21)
    _write_mp4(ds_fish / "left.mp4", [l_img] * 6, fps=20)
    _write_mp4(ds_fish / "right.mp4", [r_img] * 6, fps=20)

    # Create 65 dummy PNG files in a subfolder to trigger inventory aggregation (> 50)
    frames_dir = ds_fish / "extra_frames"
    frames_dir.mkdir()
    for i in range(65):
        (frames_dir / f"img_{i:04d}.png").write_bytes(b"\x89PNG" + b"0" * (20 + i))

    calib_json = {
        "camera_model": "fisheye",
        "distortion_model": "equidistant",
        "resolution": [320, 240],
        "left": {"K": [[260, 0, 160], [0, 260, 120], [0, 0, 1]], "D": [0.0, 0.0, 0.0, 0.0]},
        "right": {"K": [[260, 0, 160], [0, 260, 120], [0, 0, 1]], "D": [0.0, 0.0, 0.0, 0.0]},
        "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "t": [-120.0, 0.0, 0.0],  # mm -> auto-inferred as 0.12 m
    }
    (ds_fish / "stereo_calib.json").write_text(json.dumps(calib_json), encoding="utf-8")

    rep_fish = audit_dataset(ds_fish, config=AuditConfig(output_dir=tmp_path / "out_fish"))
    assert rep_fish.calibration is not None
    assert rep_fish.calibration.camera_model == "fisheye"
    assert rep_fish.calibration.rectify_backend == "opencv_fisheye"
    assert rep_fish.calibration.translation_unit_assumed == "mm"
    assert abs((rep_fish.calibration.baseline_m or 0.0) - 0.12) < 1e-6
    assert rep_fish.stereo_qa is not None and rep_fish.stereo_qa.rectified
    # Verify container PTS fallback was used since no external timestamp file exists
    assert rep_fish.timestamps is not None and rep_fish.timestamps.left is not None
    assert rep_fish.timestamps.left.source == "video_pts"
    assert rep_fish.timestamps.left.unit == "s"
    # Verify large folder was aggregated
    agg_dirs = [d for d in rep_fish.inventory.directories if d.relative_path == "extra_frames"]
    assert len(agg_dirs) == 1 and agg_dirs[0].aggregated and agg_dirs[0].file_count == 65

    # 2. Kalibr Double Sphere -> native rectification and QA metrics
    ds_ds = tmp_path / "seq_ds"
    ds_ds.mkdir()
    _write_mp4(ds_ds / "cam0.mp4", [l_img] * 4, fps=20)
    _write_mp4(ds_ds / "cam1.mp4", [r_img] * 4, fps=20)
    ds_calib = {
        "cam0": {
            "camera_model": "ds",
            "distortion_model": "none",
            "intrinsics": [-0.18, 0.59, 260.0, 260.0, 160.0, 120.0],
            "distortion_coeffs": [],
            "resolution": [320, 240],
        },
        "cam1": {
            "camera_model": "ds",
            "distortion_model": "none",
            "intrinsics": [-0.18, 0.59, 260.0, 260.0, 160.0, 120.0],
            "distortion_coeffs": [],
            "resolution": [320, 240],
            "T_cn_cnm1": [
                [1.0, 0.0, 0.0, -0.10],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }
    (ds_ds / "camchain.yaml").write_text(yaml.safe_dump(ds_calib), encoding="utf-8")
    out_ds = tmp_path / "out_ds"
    rep_ds = audit_dataset(ds_ds, config=AuditConfig(output_dir=out_ds))
    assert rep_ds.calibration is not None
    assert rep_ds.calibration.camera_model == "double_sphere"
    assert rep_ds.calibration.left is not None and rep_ds.calibration.left.intrinsics_param_count == 6
    assert rep_ds.calibration.rectifiable
    assert rep_ds.calibration.rectify_backend == "native_double_sphere"
    assert not any(f.code == "CALIB_MODEL_NOT_OPENCV_RECTIFIABLE" for f in rep_ds.findings)
    assert rep_ds.stereo_qa is not None and rep_ds.stereo_qa.raw_image_path is not None
    assert rep_ds.stereo_qa.rectified
    assert rep_ds.stereo_qa.metrics_alpha0 is not None
    assert (out_ds / "rect_alpha0.png").exists()
    assert (out_ds / "rect_alpha1.png").exists()

    # 3. Omni remains unsupported without a plugin
    ds_omni = tmp_path / "seq_omni"
    ds_omni.mkdir()
    _write_mp4(ds_omni / "cam0.mp4", [l_img] * 4, fps=20)
    _write_mp4(ds_omni / "cam1.mp4", [r_img] * 4, fps=20)
    omni_calib = {
        "cam0": {
            "camera_model": "omni",
            "distortion_model": "radtan",
            "intrinsics": [0.8, 260.0, 260.0, 160.0, 120.0],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0],
            "resolution": [320, 240],
        },
        "cam1": {
            "camera_model": "omni",
            "distortion_model": "radtan",
            "intrinsics": [0.8, 260.0, 260.0, 160.0, 120.0],
            "distortion_coeffs": [0.0, 0.0, 0.0, 0.0],
            "resolution": [320, 240],
            "T_cn_cnm1": [
                [1.0, 0.0, 0.0, -0.10],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }
    (ds_omni / "camchain.yaml").write_text(yaml.safe_dump(omni_calib), encoding="utf-8")
    rep_omni = audit_dataset(ds_omni, config=AuditConfig(output_dir=tmp_path / "out_omni"))
    assert rep_omni.calibration is not None
    assert rep_omni.calibration.camera_model == "omni"
    assert not rep_omni.calibration.rectifiable
    assert any(f.code == "CALIB_MODEL_NOT_OPENCV_RECTIFIABLE" for f in rep_omni.findings)
    assert rep_omni.stereo_qa is not None and not rep_omni.stereo_qa.rectified
    assert rep_omni.stereo_qa.raw_image_path is not None


def test_batch_mode_and_cli_and_profile(tmp_path: Path) -> None:
    batch_root = tmp_path / "datasets_root"
    batch_root.mkdir()
    l_img, r_img = _make_textured_stereo_pair(disparity_px=16, seed=31)

    for idx, inv in enumerate((False, True)):
        seq = batch_root / f"run_{idx}"
        seq.mkdir()
        _write_mp4(seq / "left.mp4", [l_img] * 6, fps=30)
        _write_mp4(seq / "right.mp4", [r_img] * 6, fps=30)
        (seq / "camchain.yaml").write_text(
            yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.11, invert_t=inv)),
            encoding="utf-8",
        )

    prof_path = tmp_path / "my_profile.yaml"
    prof_path.write_text(
        yaml.safe_dump({"name": "test_rig", "left_video": "left.mp4", "right_video": "right.mp4"}),
        encoding="utf-8",
    )
    prof = DatasetProfile.from_file(prof_path)
    assert prof.name == "test_rig"

    out_batch = tmp_path / "batch_reports"
    batch_rep = audit_batch(batch_root, config=AuditConfig(profile=prof, output_dir=out_batch))
    assert batch_rep.total_sequences == 2
    assert batch_rep.pass_count == 1
    assert batch_rep.fail_count == 1
    assert (out_batch / "index.html").exists()
    assert (out_batch / "summary.csv").exists()
    assert (out_batch / "summary.json").exists()

    # Verify CLI invocation via Typer CliRunner
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["audit", str(batch_root / "run_0"), "-o", str(tmp_path / "cli_out"), "--strict"],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "cli_out" / "report.html").exists()

    res_fail = runner.invoke(
        app,
        ["audit", str(batch_root / "run_1"), "-o", str(tmp_path / "cli_out_fail"), "--strict"],
    )
    assert res_fail.exit_code == 1


def test_real_world_nested_kalibr_json_and_frames_csv(tmp_path: Path) -> None:
    l_img, r_img = _make_textured_stereo_pair(disparity_px=16, seed=55)

    # Pattern A: Nested Kalibr JSON under "cameras" (like yeegooai/ego_data)
    ds_a = tmp_path / "seq_nested_kalibr"
    ds_a.mkdir()
    _write_mp4(ds_a / "video_000.mp4", [np.hstack([l_img, r_img])] * 6, fps=30)
    (ds_a / "device_kalibr_calibration.json").write_text(
        json.dumps({"schema_version": "v1", "cameras": _kalibr_radtan_yaml(baseline_m=0.06)}),
        encoding="utf-8",
    )
    rep_a = audit_dataset(ds_a, config=AuditConfig(output_dir=tmp_path / "out_a"))
    assert rep_a.overall_status == Severity.PASS
    assert rep_a.calibration is not None
    assert rep_a.calibration.format_detected == "kalibr_json"
    assert abs((rep_a.calibration.baseline_m or 0.0) - 0.06) < 1e-6

    # Pattern B: T_right_from_left + null distortion + frames.csv (like ropedia-ai/EHLE)
    ds_b = tmp_path / "seq_ehle_like"
    ds_b.mkdir()
    _write_mp4(ds_b / "left.mp4", [l_img] * 6, fps=20)
    _write_mp4(ds_b / "right.mp4", [r_img] * 6, fps=20)
    (ds_b / "calib.json").write_text(
        json.dumps(
            {
                "image_size": [320, 240],
                "rectified": True,
                "camera_model": "pinhole",
                "distortion": None,
                "left": {"fx": 260.0, "fy": 260.0, "cx": 160.0, "cy": 120.0},
                "right": {"fx": 260.0, "fy": 260.0, "cx": 160.0, "cy": 120.0},
                "baseline_m": 0.146,
                "T_right_from_left": [
                    [1, 0, 0, -0.146],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
            }
        ),
        encoding="utf-8",
    )
    (ds_b / "frames.csv").write_text(
        "frame,time_s\n0,0.00\n1,0.04\n2,0.08\n3,0.16\n4,0.20\n5,0.24\n",
        encoding="utf-8",
    )
    rep_b = audit_dataset(ds_b, config=AuditConfig(output_dir=tmp_path / "out_b"))
    assert rep_b.calibration is not None
    assert rep_b.calibration.distortion_model == "none"
    assert abs((rep_b.calibration.baseline_m or 0.0) - 0.146) < 1e-6
    assert rep_b.timestamps is not None and rep_b.timestamps.left is not None
    assert rep_b.timestamps.left.source == "external_file"
    assert rep_b.timestamps.left.unit == "s"
    assert rep_b.timestamps.left.jump_count == 1


def test_batch_report_paths_avoid_collisions_under_sequences_dir(tmp_path: Path) -> None:
    import csv

    batch_root = tmp_path / "stereo_collisions"
    batch_root.mkdir()
    l_img, r_img = _make_textured_stereo_pair(disparity_px=16, seed=71)

    seq_rels = ["run/01", "run__01", "summary.json"]
    expected_paths: dict[str, str] = {}
    for rel in seq_rels:
        seq = batch_root / rel
        seq.mkdir(parents=True)
        _write_mp4(seq / "left.mp4", [l_img] * 6, fps=30)
        _write_mp4(seq / "right.mp4", [r_img] * 6, fps=30)
        (seq / "camchain.yaml").write_text(
            yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.11)),
            encoding="utf-8",
        )
        expected_paths[f"sequences/{rel}/report.html"] = str(seq.resolve())

    out_dir = tmp_path / "batch_out"
    runner = CliRunner()
    res = runner.invoke(app, ["audit", str(batch_root), "--batch", "-o", str(out_dir), "--strict"])
    assert res.exit_code == 0, res.output

    # Summary files remain at batch_out root
    summary_json = out_dir / "summary.json"
    summary_csv = out_dir / "summary.csv"
    index_html = out_dir / "index.html"
    assert summary_json.is_file()
    assert summary_csv.is_file()
    assert index_html.is_file()

    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["total_sequences"] == 3
    assert payload["pass_count"] == 3
    assert payload["fail_count"] == 0

    json_rels = [r["report_html_rel"] for r in payload["rows"]]
    assert sorted(json_rels) == sorted(expected_paths.keys())

    with summary_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert sorted(r["report_html_rel"] for r in csv_rows) == sorted(expected_paths.keys())

    html_text = index_html.read_text(encoding="utf-8")
    for rel_html, expected_ds_path in expected_paths.items():
        report_html = out_dir / rel_html
        report_json = report_html.parent / "report.json"
        assert report_html.is_file()
        assert report_json.is_file()
        assert f'href="{rel_html}"' in html_text
        rep_data = json.loads(report_json.read_text(encoding="utf-8"))
        assert rep_data["dataset_path"] == expected_ds_path


@pytest.mark.parametrize("kind", ["empty", "unrelated_only"])
def test_stereo_empty_batch_cli_message_and_strict_exit(tmp_path: Path, kind: str) -> None:
    root = tmp_path / f"stereo_empty_{kind}"
    root.mkdir()
    if kind == "unrelated_only":
        (root / "notes.txt").write_text("unrelated\n", encoding="utf-8")
        (root / ".hidden").mkdir()
        (root / ".hidden" / "x.txt").write_text("hidden\n", encoding="utf-8")

    out_dir = tmp_path / f"stereo_out_{kind}"
    runner = CliRunner()
    res0 = runner.invoke(app, ["audit", str(root), "--batch", "-o", str(out_dir)])
    assert res0.exit_code == 0, res0.output
    assert "未发现可处理的双目序列" in res0.output
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "index.html").is_file()
    payload = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["total_sequences"] == 0
    assert payload["fail_count"] == 0

    out_dir_strict = tmp_path / f"stereo_out_{kind}_strict"
    res1 = runner.invoke(app, ["audit", str(root), "--batch", "-o", str(out_dir_strict), "--strict"])
    assert res1.exit_code == 1, res1.output
    assert "未发现可处理的双目序列" in res1.output
    assert (out_dir_strict / "summary.json").is_file()
    assert json.loads((out_dir_strict / "summary.json").read_text(encoding="utf-8"))["fail_count"] == 0


def test_batch_html_href_percent_encodes_special_sequence_names(tmp_path: Path) -> None:
    """HTML hrefs URL-encode '#', '?', '%' while JSON/CSV keep real relative filesystem paths."""
    import csv
    from html.parser import HTMLParser
    from urllib.parse import unquote, urljoin, urlsplit

    class _HrefParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.hrefs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "a":
                for name, value in attrs:
                    if name == "href" and value is not None:
                        self.hrefs.append(value)

    batch_root = tmp_path / "stereo_special_chars"
    batch_root.mkdir()
    l_img, r_img = _make_textured_stereo_pair(disparity_px=16, seed=83)

    seq_rels = ["run#1", "run?2", "run%203", "run/01", "run__01", "summary.json"]
    expected_by_rel: dict[str, str] = {}
    for rel in seq_rels:
        seq = batch_root / rel
        seq.mkdir(parents=True)
        _write_mp4(seq / "left.mp4", [l_img] * 6, fps=30)
        _write_mp4(seq / "right.mp4", [r_img] * 6, fps=30)
        (seq / "camchain.yaml").write_text(
            yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.11)),
            encoding="utf-8",
        )
        expected_by_rel[f"sequences/{rel}/report.html"] = str(seq.resolve())

    out_dir = tmp_path / "batch_special_out"
    runner = CliRunner()
    res = runner.invoke(app, ["audit", str(batch_root), "--batch", "-o", str(out_dir), "--strict"])
    assert res.exit_code == 0, res.output

    # JSON and CSV keep raw filesystem relative paths with '/' separators
    payload = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["total_sequences"] == len(seq_rels)
    assert sorted(r["report_html_rel"] for r in payload["rows"]) == sorted(expected_by_rel)

    with (out_dir / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_rels = [r["report_html_rel"] for r in csv.DictReader(fh)]
    assert sorted(csv_rels) == sorted(expected_by_rel)

    # Parse every <a href="..."> in index.html and resolve via URL semantics
    parser = _HrefParser()
    parser.feed((out_dir / "index.html").read_text(encoding="utf-8"))
    assert parser.hrefs
    assert "sequences/run#1/report.html" not in parser.hrefs
    assert "sequences/run?2/report.html" not in parser.hrefs
    assert "sequences/run%203/report.html" not in parser.hrefs

    base_url = out_dir.as_uri() + "/"
    seen_targets: dict[Path, int] = {}
    for raw_href in parser.hrefs:
        resolved_url = urljoin(base_url, raw_href)
        parts = urlsplit(resolved_url)
        assert parts.scheme == "file", raw_href
        assert parts.query == "", raw_href
        assert parts.fragment == "", raw_href
        target_html = Path(unquote(parts.path))
        assert target_html.is_file(), (raw_href, target_html)
        rel_posix = target_html.relative_to(out_dir).as_posix()
        assert rel_posix in expected_by_rel, (raw_href, rel_posix)
        rep_data = json.loads((target_html.parent / "report.json").read_text(encoding="utf-8"))
        assert rep_data["dataset_path"] == expected_by_rel[rel_posix]
        seen_targets[target_html] = seen_targets.get(target_html, 0) + 1

    # Every sequence has at least name link + detail button link (3 links when preview thumb exists)
    assert len(seen_targets) == len(seq_rels)
    assert all(count >= 2 for count in seen_targets.values())


def _pad_stereo_pair(
    left: np.ndarray, right: np.ndarray, pad_x: int, pad_y: int
) -> tuple[np.ndarray, np.ndarray]:
    def _pad(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        canvas = np.full((h + 2 * pad_y, w + 2 * pad_x, 3), 90, dtype=np.uint8)
        canvas[pad_y : pad_y + h, pad_x : pad_x + w] = img
        return canvas

    return _pad(left), _pad(right)


def _shift_vertical(img: np.ndarray, dy: int) -> np.ndarray:
    out = np.full_like(img, 90)
    if dy > 0:
        out[dy:] = img[:-dy]
    elif dy < 0:
        out[:dy] = img[-dy:]
    else:
        out[:] = img
    return out


def _write_clean_pair(ds: Path, left: np.ndarray, right: np.ndarray, frames: int = 6) -> None:
    ds.mkdir(parents=True, exist_ok=True)
    _write_mp4(ds / "left.mp4", [left] * frames, fps=20)
    _write_mp4(ds / "right.mp4", [right] * frames, fps=20)
    (ds / "camchain.yaml").write_text(
        yaml.safe_dump(_kalibr_radtan_yaml(baseline_m=0.12)), encoding="utf-8"
    )


def _terminal_text(report: AuditReport) -> str:
    buf = StringIO()
    render_terminal_report(
        report, Console(file=buf, width=160, force_terminal=False, color_system=None)
    )
    return _ANSI.sub("", buf.getvalue())


def test_align_threshold_defaults_match_rectify_core() -> None:
    th = AuditThresholds()
    assert th.align_min_matches == DEFAULT_MIN_MATCHES
    assert th.align_min_cells == DEFAULT_MIN_CELLS
    assert th.align_p95_warn_px == DEFAULT_P95_WARN_PX
    assert th.align_p95_fail_px == DEFAULT_P95_FAIL_PX
    assert callable(_to_opencv_extrinsics)
    assert callable(_stereo_rectify)
    assert callable(_rectify_map)
    assert callable(_build_rectify_maps)


def test_video_larger_than_calib_is_center_cropped(tmp_path: Path) -> None:
    ds = tmp_path / "seq_crop"
    left, right = _make_textured_stereo_pair(disparity_px=16, seed=91)
    pad_l, pad_r = _pad_stereo_pair(left, right, pad_x=40, pad_y=30)
    _write_clean_pair(ds, pad_l, pad_r)
    out_dir = tmp_path / "out_crop"
    report = audit_dataset(ds, config=AuditConfig(output_dir=out_dir))

    assert report.video is not None
    assert report.video.left is not None
    assert report.video.left.eye_width == 400 and report.video.left.eye_height == 300
    assert report.video.resolution_matches_calib is False
    assert report.video.center_crop_box == [40, 30, 320, 240]
    assert not any(f.code == "VIDEO_CALIB_RES_MISMATCH" for f in report.findings)
    assert report.stereo_qa is not None and report.stereo_qa.rectified
    assert report.stereo_qa.center_crop_box == [40, 30, 320, 240]
    assert report.stereo_qa.metrics_alpha0 is not None
    assert report.stereo_qa.common_valid_roi is not None
    assert report.stereo_qa.common_valid_roi[2] > 0
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    term = _terminal_text(report)
    assert "中心裁剪" in html and "(40, 30, 320, 240)" in html
    assert "中心裁剪" in term and "(40, 30, 320, 240)" in term


def test_video_smaller_than_calib_is_mismatch_error(tmp_path: Path) -> None:
    ds = tmp_path / "seq_small"
    left, right = _make_textured_stereo_pair(width=240, height=180, disparity_px=12, seed=92)
    ds.mkdir()
    _write_mp4(ds / "left.mp4", [left] * 6, fps=20)
    _write_mp4(ds / "right.mp4", [right] * 6, fps=20)
    (ds / "camchain.yaml").write_text(
        yaml.safe_dump(_kalibr_radtan_yaml(width=320, height=240, baseline_m=0.12)),
        encoding="utf-8",
    )
    report = audit_dataset(ds, config=AuditConfig(output_dir=tmp_path / "out_small"))
    assert report.video is not None
    assert report.video.resolution_matches_calib is False
    assert report.video.center_crop_box is None
    assert any(f.code == "VIDEO_CALIB_RES_MISMATCH" and f.severity == Severity.FAIL for f in report.findings)
    assert report.stereo_qa is not None and not report.stereo_qa.rectified
    html = (tmp_path / "out_small" / "report.html").read_text(encoding="utf-8")
    for text in (_terminal_text(report), html):
        assert "无（分辨率不一致）" in text


def test_zero_calib_size_does_not_crop(tmp_path: Path) -> None:
    from dataset_tools.analysis.stereo.models import CalibrationReport, CameraIntrinsics
    from dataset_tools.analysis.stereo.video import inspect_videos
    from dataset_tools.common.discovery import discover_assets

    ds = tmp_path / "seq_zero_calib"
    left, right = _make_textured_stereo_pair(disparity_px=16, seed=93)
    _write_clean_pair(ds, left, right)
    cam = CameraIntrinsics(
        name="cam0",
        camera_model="pinhole",
        distortion_model="radtan",
        width=0,
        height=0,
        K=[[260.0, 0.0, 160.0], [0.0, 260.0, 120.0], [0.0, 0.0, 1.0]],
        D=[0.0, 0.0, 0.0, 0.0],
        intrinsics_param_count=4,
        distortion_param_count=4,
        total_param_count=8,
    )
    calib = CalibrationReport(left=cam, right=cam, rectifiable=True, rectify_backend="opencv_pinhole")
    assets = discover_assets(ds, AuditConfig())
    out = inspect_videos(assets, calib, AuditConfig())
    assert out.report.center_crop_box is None
    assert out.report.resolution_matches_calib is False
    assert any(f.code == "VIDEO_CALIB_RES_MISMATCH" for f in out.findings)


def test_grid_coverage_p95_and_three_verdicts(tmp_path: Path) -> None:
    left, right = _make_textured_stereo_pair(disparity_px=16, seed=94)

    ds_pass = tmp_path / "seq_pass"
    _write_clean_pair(ds_pass, left, right)
    rep_pass = audit_dataset(ds_pass, config=AuditConfig(output_dir=tmp_path / "out_pass"))
    assert rep_pass.stereo_qa is not None and rep_pass.stereo_qa.metrics_alpha0 is not None
    m_pass = rep_pass.stereo_qa.metrics_alpha0
    assert m_pass.epipolar_err_p95_px is not None
    assert m_pass.grid_coverage is not None and m_pass.grid_coverage >= 4
    assert m_pass.alignment_verdict == "pass"
    assert rep_pass.stereo_qa.alignment_verdict == "pass"
    assert not any(f.code == "STEREO_ALIGNMENT_P95_WARN" for f in rep_pass.findings)

    blank = np.full((240, 320, 3), 40, dtype=np.uint8)
    ds_low = tmp_path / "seq_low"
    _write_clean_pair(ds_low, blank, blank)
    rep_low = audit_dataset(ds_low, config=AuditConfig(output_dir=tmp_path / "out_low"))
    assert rep_low.stereo_qa is not None and rep_low.stereo_qa.metrics_alpha0 is not None
    assert rep_low.stereo_qa.metrics_alpha0.alignment_verdict == "insufficient"
    assert not any(f.code == "STEREO_ALIGNMENT_P95_WARN" for f in rep_low.findings)

    ds_shift = tmp_path / "seq_shift"
    _write_clean_pair(ds_shift, left, _shift_vertical(right, 20))
    rep_shift = audit_dataset(ds_shift, config=AuditConfig(output_dir=tmp_path / "out_shift"))
    assert rep_shift.stereo_qa is not None and rep_shift.stereo_qa.metrics_alpha0 is not None
    verdict = rep_shift.stereo_qa.metrics_alpha0.alignment_verdict
    assert verdict in {"warn", "fail", "insufficient"}
    if verdict in {"warn", "fail"}:
        median_fired = any(
            f.code in {"STEREO_EPIPOLAR_ERROR_HIGH", "STEREO_EPIPOLAR_ERROR_WARN"}
            for f in rep_shift.findings
        )
        p95_fired = any(f.code == "STEREO_ALIGNMENT_P95_WARN" for f in rep_shift.findings)
        if median_fired:
            assert not p95_fired
        else:
            assert p95_fired
            assert all(
                f.severity == Severity.WARN
                for f in rep_shift.findings
                if f.code == "STEREO_ALIGNMENT_P95_WARN"
            )


def test_p95_warn_finding_only_when_median_finding_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataset_tools.analysis.stereo import stereo_qa

    ds = tmp_path / "seq_p95"
    left, right = _make_textured_stereo_pair(disparity_px=16, seed=95)
    _write_clean_pair(ds, left, right)

    real = stereo_qa._match_and_measure

    def _fake(rect_l, rect_r, alpha, p2_tx=None, image_size=None, align_thresholds=None):
        metrics, pts_l, pts_r = real(
            rect_l, rect_r, alpha, p2_tx=p2_tx, image_size=image_size, align_thresholds=align_thresholds
        )
        if metrics.epipolar_err_median_px is not None:
            metrics.epipolar_err_median_px = 0.2
            metrics.epipolar_err_p95_px = 8.0
            metrics.alignment_verdict = "warn"
            metrics.grid_coverage = 9
            metrics.inlier_count = max(metrics.inlier_count, 12)
        return metrics, pts_l, pts_r

    monkeypatch.setattr(stereo_qa, "_match_and_measure", _fake)
    report = audit_dataset(ds, config=AuditConfig(output_dir=tmp_path / "out_p95"))
    codes = {f.code for f in report.findings}
    assert "STEREO_EPIPOLAR_ERROR_WARN" not in codes
    assert "STEREO_EPIPOLAR_ERROR_HIGH" not in codes
    assert "STEREO_ALIGNMENT_P95_WARN" in codes
    finding = next(f for f in report.findings if f.code == "STEREO_ALIGNMENT_P95_WARN")
    assert finding.severity == Severity.WARN
    assert "P95" in finding.message or "p95" in finding.message


def test_terminal_and_html_show_alignment_fields(tmp_path: Path) -> None:
    ds = tmp_path / "seq_render"
    left, right = _make_textured_stereo_pair(disparity_px=16, seed=96)
    _write_clean_pair(ds, left, right)
    out_dir = tmp_path / "out_render"
    report = audit_dataset(ds, config=AuditConfig(output_dir=out_dir))
    assert report.stereo_qa is not None and report.stereo_qa.metrics_alpha0 is not None

    term = _terminal_text(report)
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    for blob in (term, html):
        assert "中心裁剪" in blob
        assert "共同有效 ROI" in blob
        assert "4x3 网格覆盖" in blob
        assert "P95" in blob
        assert "通过" in blob
    cover = report.stereo_qa.metrics_alpha0.grid_coverage
    assert cover is not None
    assert f"{cover}/12" in term
    assert f"{cover}/12" in html
    assert "可校正" in term

    # Old report.json without the new fields must still load.
    payload = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    payload["video"].pop("center_crop_box", None)
    qa = payload["stereo_qa"]
    for key in ("center_crop_box", "common_valid_roi", "grid_coverage", "alignment_verdict"):
        qa.pop(key, None)
    for metrics_key in ("metrics_alpha0", "metrics_alpha1"):
        metrics = qa.get(metrics_key) or {}
        metrics.pop("grid_coverage", None)
        metrics.pop("alignment_verdict", None)
    loaded = AuditReport.model_validate(payload)
    assert loaded.video is not None and loaded.video.center_crop_box is None
    assert loaded.stereo_qa is not None and loaded.stereo_qa.alignment_verdict is None
    html_path = tmp_path / "legacy.html"
    render_html_report(loaded, html_path)
    assert html_path.is_file()
    legacy_term = _terminal_text(loaded)
    assert "共同有效 ROI" in legacy_term


def test_low_feature_and_shift_verdicts_render_chinese(tmp_path: Path) -> None:
    blank = np.full((240, 320, 3), 40, dtype=np.uint8)
    ds_low = tmp_path / "seq_low_render"
    _write_clean_pair(ds_low, blank, blank)
    out_low = tmp_path / "out_low_render"
    rep_low = audit_dataset(ds_low, config=AuditConfig(output_dir=out_low))
    assert "匹配不足待定" in _terminal_text(rep_low)
    assert "匹配不足待定" in (out_low / "report.html").read_text(encoding="utf-8")

    left, right = _make_textured_stereo_pair(disparity_px=16, seed=97)
    ds_shift = tmp_path / "seq_shift_render"
    _write_clean_pair(ds_shift, left, _shift_vertical(right, 20))
    out_shift = tmp_path / "out_shift_render"
    rep_shift = audit_dataset(ds_shift, config=AuditConfig(output_dir=out_shift))
    verdict = None
    if rep_shift.stereo_qa and rep_shift.stereo_qa.metrics_alpha0:
        verdict = rep_shift.stereo_qa.metrics_alpha0.alignment_verdict
    term = _terminal_text(rep_shift)
    html = (out_shift / "report.html").read_text(encoding="utf-8")
    if verdict in {"warn", "fail"}:
        assert "错位告警" in term and "错位告警" in html
    elif verdict == "insufficient":
        assert "匹配不足待定" in term and "匹配不足待定" in html
    else:
        raise AssertionError(f"unexpected shift verdict: {verdict}")




def test_verdict_follows_median_error_below_p95_threshold(tmp_path: Path) -> None:
    left, right = _make_textured_stereo_pair(disparity_px=16, seed=98)
    ds = tmp_path / "seq_small_shift"
    _write_clean_pair(ds, left, _shift_vertical(right, 4))
    report = audit_dataset(ds, config=AuditConfig(output_dir=tmp_path / "out_small_shift"))
    assert report.stereo_qa is not None and report.stereo_qa.metrics_alpha0 is not None
    assert report.stereo_qa.metrics_alpha0.epipolar_err_p95_px <= DEFAULT_P95_WARN_PX
    assert any(f.code == "STEREO_EPIPOLAR_ERROR_HIGH" for f in report.findings)
    assert report.stereo_qa.alignment_verdict == "fail"
