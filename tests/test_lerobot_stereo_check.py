"""Tests for the read-only LeRobot stereo consistency check."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dataset_tools.analysis.lerobot import stereo_check
from dataset_tools.analysis.lerobot.stereo_check import check_lerobot_stereo, find_stereo_pairs
from dataset_tools.analysis.stereo.calibration import RECTIFIER_REGISTRY, register_rectifier
from dataset_tools.common.findings import Findings, Severity

W, H = 320, 240
FPS = 10
FRAMES = 4
LEFT = "observation.images.head_left"
RIGHT = "observation.images.head_right"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _texture(seed: int = 0, shift_y: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    img[20:80, 30:120] = (20, 200, 40)
    img[140:210, 180:280] = (200, 30, 30)
    if shift_y:
        img = np.roll(img, shift_y, axis=0)
    return img


def _write_mp4(
    path: Path,
    frames: int,
    *,
    fps: int = FPS,
    width: int = W,
    height: int = H,
    image: np.ndarray | None = None,
    pts_offset: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps * 1000)
        stream.codec_context.options = {
            "preset": "ultrafast",
            "crf": "18",
            "g": "1",
            "keyint_min": "1",
            "bf": "0",
            "sc_threshold": "0",
        }
        arr = image if image is not None else np.zeros((height, width, 3), dtype=np.uint8)
        if arr.shape[0] != height or arr.shape[1] != width:
            arr = np.zeros((height, width, 3), dtype=np.uint8)
        for idx in range(frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = (idx + pts_offset) * 1000
            frame.time_base = stream.time_base
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _video_feature(fps: float = FPS, width: int = W, height: int = H) -> dict:
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channel"],
        "video_info": {"video.fps": fps, "video.height": height, "video.width": width},
    }


def _base_info(*, version: str, keys: list[str], fps: float = FPS, length: int = FRAMES) -> dict:
    video_path = (
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        if version == "v3.0"
        else "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    data_path = (
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        if version == "v3.0"
        else "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    )
    features = {key: _video_feature(fps) for key in keys}
    features.update({
        "observation.state": {"dtype": "float32", "shape": [2], "names": ["motor_0", "motor_1"]},
        "action": {"dtype": "float32", "shape": [2], "names": ["motor_0", "motor_1"]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    })
    return {
        "codebase_version": version,
        "fps": fps,
        "chunks_size": 1000,
        "total_episodes": 1,
        "total_frames": length,
        "video_path": video_path,
        "data_path": data_path,
        "features": features,
    }


def _write_episode_table(path: Path, length: int, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "observation.state": [[0.1, 0.2] for _ in range(length)],
            "action": [[0.3, 0.4] for _ in range(length)],
            "timestamp": [i / fps for i in range(length)],
            "frame_index": list(range(length)),
            "episode_index": [0] * length,
            "index": list(range(length)),
            "task_index": [0] * length,
        }),
        path,
    )


def _pinhole_calib(*, R=None, t=None, fx: float = 200.0, model: str = "pinhole") -> dict:
    rotation = np.eye(3) if R is None else np.asarray(R, dtype=float)
    translation = [-0.12, 0.0, 0.0] if t is None else list(t)
    cam = {
        "camera_model": model,
        "distortion_model": "none",
        "K": [[fx, 0.0, W / 2], [0.0, fx, H / 2], [0.0, 0.0, 1.0]],
        "D": [],
    }
    return {
        "resolution": [W, H],
        "left": cam,
        "right": cam,
        "R": rotation.tolist(),
        "t": translation,
        "translation_unit": "m",
    }


def _ds_calib(*, xi: float = -0.18, alpha: float = 0.59) -> dict:
    cam = {
        "camera_model": "ds",
        "distortion_model": "none",
        "distortion_coeffs": [],
        "intrinsics": [xi, alpha, 260.0, 260.0, W / 2, H / 2],
        "resolution": [W, H],
    }
    transform = np.eye(4)
    transform[0, 3] = -0.12
    return {"cam0": cam, "cam1": {**cam, "T_cn_cnm1": transform.tolist()}}


def _v21_stereo(
    tmp_path: Path,
    *,
    left_key: str = LEFT,
    right_key: str = RIGHT,
    extra_keys: list[str] | None = None,
    frames: int = FRAMES,
    right_frames: int | None = None,
    left_image: np.ndarray | None = None,
    right_image: np.ndarray | None = None,
    calib: dict | None = None,
    calib_name: str = "camchain.json",
    write_calib: bool = True,
) -> Path:
    root = tmp_path / "stereo_v21"
    keys = [left_key, right_key, *(extra_keys or [])]
    info = _base_info(version="v2.1", keys=keys, length=frames)
    _write_json(root / "meta" / "info.json", info)
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": frames, "tasks": ["pick"]}) + "\n",
        encoding="utf-8",
    )
    _write_episode_table(root / "data" / "chunk-000" / "episode_000000.parquet", frames, FPS)
    _write_mp4(
        root / "videos" / "chunk-000" / left_key / "episode_000000.mp4",
        frames,
        image=left_image,
    )
    _write_mp4(
        root / "videos" / "chunk-000" / right_key / "episode_000000.mp4",
        frames if right_frames is None else right_frames,
        image=right_image if right_image is not None else left_image,
    )
    for key in extra_keys or []:
        _write_mp4(root / "videos" / "chunk-000" / key / "episode_000000.mp4", frames)
    if write_calib:
        payload = calib if calib is not None else _pinhole_calib()
        path = root / "calibrations" / calib_name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in {".yaml", ".yml"}:
            path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
    return root


def _v30_stereo(tmp_path: Path, *, frames: int = FRAMES, right_to: float | None = None) -> Path:
    root = tmp_path / "stereo_v30"
    info = _base_info(version="v3.0", keys=[LEFT, RIGHT], length=frames)
    _write_json(root / "meta" / "info.json", info)
    duration = frames / FPS
    right_end = duration if right_to is None else right_to
    episodes = pa.table({
        "episode_index": [0],
        "length": [frames],
        "dataset_from_index": [0],
        "dataset_to_index": [frames],
        "data/chunk_index": [0],
        "data/file_index": [0],
        f"videos/{LEFT}/chunk_index": [0],
        f"videos/{LEFT}/file_index": [0],
        f"videos/{LEFT}/from_timestamp": [0.0],
        f"videos/{LEFT}/to_timestamp": [duration],
        f"videos/{RIGHT}/chunk_index": [0],
        f"videos/{RIGHT}/file_index": [0],
        f"videos/{RIGHT}/from_timestamp": [0.0],
        f"videos/{RIGHT}/to_timestamp": [right_end],
        "tasks": [["pick"]],
    })
    ep_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(episodes, ep_path)
    _write_episode_table(root / "data" / "chunk-000" / "file-000.parquet", frames, FPS)
    image = _texture()
    _write_mp4(root / "videos" / LEFT / "chunk-000" / "file-000.mp4", frames, image=image)
    right_frames = frames if right_to is None else max(1, round(right_end * FPS))
    _write_mp4(root / "videos" / RIGHT / "chunk-000" / "file-000.mp4", right_frames, image=image)
    calib_path = root / "calibrations" / "camchain.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib_path.write_text(json.dumps(_pinhole_calib()), encoding="utf-8")
    return root


def _run(root: Path, **kwargs) -> tuple[Findings, dict | None]:
    findings = Findings()
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    summary = check_lerobot_stereo(root, info, findings, **kwargs)
    return findings, summary


def _codes(findings: Findings) -> set[str]:
    return {item.code for item in findings}


def test_no_stereo_pair_returns_none_without_touching_videos(tmp_path):
    root = tmp_path / "plain"
    info = _base_info(version="v2.1", keys=["observation.image"])
    _write_json(root / "meta" / "info.json", info)
    findings = Findings()
    summary = check_lerobot_stereo(root, info, findings)
    assert summary is None
    assert findings == []


def test_wrist_cameras_are_not_treated_as_stereo(tmp_path):
    root = tmp_path / "wrist"
    keys = [
        "observation.images.cam_high_rgb",
        "observation.images.cam_left_wrist_rgb",
        "observation.images.cam_right_wrist_rgb",
    ]
    info = _base_info(version="v2.1", keys=keys)
    assert find_stereo_pairs(info) == []
    _write_json(root / "meta" / "info.json", info)
    findings = Findings()
    assert check_lerobot_stereo(root, info, findings) is None
    assert findings == []


def test_valid_stereo_passes(tmp_path):
    image = _texture()
    root = _v21_stereo(tmp_path, left_image=image, right_image=image)
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["pairs"] == [{"left": LEFT, "right": RIGHT}]
    assert summary["calibration"]["valid"] is True
    assert summary["finding_codes"] == []
    assert summary["alignment"] == []


def test_boundary_mismatch_warns(tmp_path):
    root = _v21_stereo(tmp_path, frames=8, right_frames=4)
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" in _codes(findings)
    hit = next(item for item in findings if item.code == "LEROBOT_STEREO_BOUNDARY_MISMATCH")
    assert hit.severity == Severity.WARN
    assert hit.detail["last_diff_frames"] > 2
    assert summary is not None


def test_invalid_rotation_warns(tmp_path):
    bad_r = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    root = _v21_stereo(tmp_path, calib=_pinhole_calib(R=bad_r))
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_ROTATION" in _codes(findings)
    assert summary is not None
    assert summary["calibration"]["valid"] is False


def test_zero_baseline_warns(tmp_path):
    root = _v21_stereo(tmp_path, calib=_pinhole_calib(t=[0.0, 0.0, 0.0]))
    findings, _summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_BASELINE" in _codes(findings)


def test_invalid_double_sphere_warns(tmp_path):
    root = _v21_stereo(tmp_path, calib=_ds_calib(xi=2.0), calib_name="camchain.yaml")
    findings, _summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_MODEL" in _codes(findings)


def test_corrupt_calibration_file_warns(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    path = root / "calibrations" / "camchain.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ this is not valid yaml", encoding="utf-8")
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_UNREADABLE" in _codes(findings)
    assert summary is not None


def test_unrelated_calibration_dir_files_are_ignored(tmp_path):
    image = _texture()
    root = _v21_stereo(tmp_path, left_image=image, right_image=image)
    (root / "calibrations" / "dataset_manifest.json").write_text("{}", encoding="utf-8")
    (root / "calibrations" / "rectify_params.yaml").write_text("R1: []\n", encoding="utf-8")
    (root / "calibrations" / "source_params.yaml").write_text(
        yaml.safe_dump(_pinhole_calib(t=[0.0, 0.0, 0.0])), encoding="utf-8"
    )
    (root / "calibrations" / "camera_imu-imu.yaml").write_text(
        yaml.safe_dump({"imu0": {"model": "calibrated"}}), encoding="utf-8"
    )
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["calibration"]["valid"] is True


def test_meta_calibrations_jsonl(tmp_path):
    image = _texture()
    root = _v21_stereo(tmp_path, left_image=image, right_image=image, write_calib=False)
    chain = _ds_calib()
    row = {
        "episode_index": 0,
        "calibrations": {"ego_headband": {"camera-camchain": chain}},
    }
    (root / "meta" / "calibrations.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["calibration"]["path"] == "meta/calibrations.jsonl"
    assert summary["calibration"]["valid"] is True
    assert summary["calibration"]["camera_model"] == "double_sphere"


def test_decode_media_false_does_not_decode(tmp_path, monkeypatch):
    image = _texture()
    root = _v21_stereo(tmp_path, left_image=image, right_image=image)
    called: list[int] = []

    def _boom(*_args, **_kwargs):
        called.append(1)
        raise AssertionError("decode_media=False must not decode pixels")

    monkeypatch.setattr(stereo_check, "_decode_first_frame", _boom)
    findings, summary = _run(root, decode_media=False)
    assert called == []
    assert findings == []
    assert summary is not None
    assert summary["alignment"] == []


def test_decode_media_misalignment_warns(tmp_path):
    left = _texture(seed=1)
    right = _texture(seed=1, shift_y=20)
    root = _v21_stereo(tmp_path, left_image=left, right_image=right)
    findings, summary = _run(root, decode_media=True)
    assert summary is not None
    assert summary["alignment"]
    verdict = summary["alignment"][0]["verdict"]
    assert verdict in {"warn", "fail"}
    assert "LEROBOT_STEREO_ALIGNMENT" in _codes(findings)
    hit = next(item for item in findings if item.code == "LEROBOT_STEREO_ALIGNMENT")
    assert hit.severity == Severity.WARN
    assert "错位" in hit.message
    assert "P95 垂直误差" in hit.message
    assert "4x3 网格覆盖" in hit.message
    assert summary["alignment"][0]["grid_coverage"] is not None
    assert summary["alignment"][0]["p95_dy"] is not None


def test_decode_media_aligned_pair_passes(tmp_path):
    image = _texture(seed=2)
    root = _v21_stereo(tmp_path, left_image=image, right_image=image)
    findings, summary = _run(root, decode_media=True)
    assert findings == []
    assert summary is not None
    assert summary["alignment"]
    assert summary["alignment"][0]["verdict"] == "pass"


def test_v30_stereo_passes(tmp_path):
    root = _v30_stereo(tmp_path)
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["boundary"]
    assert summary["boundary"][0]["source"] in {"v30_span", "packet_timestamps"}


def test_v30_boundary_mismatch_warns(tmp_path):
    root = _v30_stereo(tmp_path, frames=8, right_to=0.3)
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" in _codes(findings)
    assert summary is not None


def test_no_calibration_is_not_an_error(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["calibration"] is None


def test_malformed_input_does_not_raise(tmp_path):
    assert check_lerobot_stereo(None, None, None) is None
    assert check_lerobot_stereo(tmp_path / "missing", {"features": "bad"}, None) is None
    findings = Findings()
    info = {"features": {LEFT: {"dtype": "video"}, RIGHT: {"dtype": "video"}}}
    summary = check_lerobot_stereo(tmp_path, info, findings, episodes="bad")  # type: ignore[arg-type]
    assert summary is None or isinstance(summary, dict)
    assert all(item.severity == Severity.WARN for item in findings)


def test_feature_parquet_timestamps_are_preferred(tmp_path):
    root = _v21_stereo(tmp_path, frames=6, write_calib=False)
    left_dir = root / "data" / "chunk-000" / "episode_000000"
    left_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"timestamp": [i / FPS for i in range(6)], "episode_index": [0] * 6}),
        left_dir / f"{LEFT}.parquet",
    )
    pq.write_table(
        pa.table({"timestamp": [0.4 + i / FPS for i in range(6)], "episode_index": [0] * 6}),
        left_dir / f"{RIGHT}.parquet",
    )
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" in _codes(findings)
    assert summary is not None
    assert summary["boundary"][0]["source"] == "feature_parquet"
    assert summary["boundary"][0]["first_diff_frames"] == pytest.approx(4.0, abs=0.2)


def test_source_params_calibration_is_ignored(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    path = root / "calibrations" / "source_params.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(_pinhole_calib(t=[0.0, 0.0, 0.0])), encoding="utf-8")
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["calibration"] is None


def test_opencv_filestorage_yaml_is_accepted(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    path = root / "calibrations" / "opencv_calib.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    k = np.array([[200.0, 0.0, W / 2], [0.0, 200.0, H / 2], [0.0, 0.0, 1.0]])
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write("K1", k)
    fs.write("K2", k)
    fs.write("D1", np.zeros(5))
    fs.write("D2", np.zeros(5))
    fs.write("R", np.eye(3))
    fs.write("T", np.array([-0.12, 0.0, 0.0]))
    fs.write("image_width", W)
    fs.write("image_height", H)
    fs.release()
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_UNREADABLE" not in _codes(findings)
    assert summary is not None
    assert summary["calibration"]["valid"] is True


def test_cam_left_layout_in_unnamed_calibration_file(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    cam = _pinhole_calib()["left"]
    payload = {
        "resolution": [W, H],
        "cam_left": cam,
        "cam_right": cam,
        "R": np.eye(3).tolist(),
        "t": [-0.12, 0.0, 0.0],
        "translation_unit": "m",
    }
    path = root / "calibrations" / "params.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["calibration"]["valid"] is True


def test_zero_byte_calib_json_warns_unreadable(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    path = root / "calib.json"
    path.write_text("", encoding="utf-8")
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_UNREADABLE" in _codes(findings)
    assert summary is not None


def test_invalid_jsonl_mapping_does_not_leak_temp_name(tmp_path):
    root = _v21_stereo(tmp_path, write_calib=False)
    row = {"episode_index": 0, "left": {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "right": {"K": []}}
    (root / "meta" / "calibrations.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_CALIB_UNREADABLE" in _codes(findings)
    hit = next(item for item in findings if item.code == "LEROBOT_STEREO_CALIB_UNREADABLE")
    assert "meta/calibrations.jsonl" in hit.message
    assert "lerobot_stereo_calib_" not in hit.message
    assert summary is not None


def test_exactly_two_frame_boundary_diff_does_not_warn(tmp_path):
    root = _v21_stereo(tmp_path, frames=6, right_frames=4, write_calib=False)
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" not in _codes(findings)
    assert summary is not None
    assert summary["boundary"][0]["last_diff_frames"] == pytest.approx(2.0, abs=0.05)


def test_mixed_timestamp_sources_fall_back_to_packets(tmp_path):
    root = _v21_stereo(tmp_path, frames=6, write_calib=False)
    left_dir = root / "data" / "chunk-000" / "episode_000000"
    left_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"timestamp": [0.4 + i / FPS for i in range(6)], "episode_index": [0] * 6}),
        left_dir / f"{LEFT}.parquet",
    )
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" not in _codes(findings)
    assert summary is not None
    assert summary["boundary"][0]["source"] == "packet_timestamps"


def test_missing_packet_timestamps_still_compare_frame_counts(tmp_path, monkeypatch):
    root = _v21_stereo(tmp_path, frames=8, right_frames=4, write_calib=False)
    monkeypatch.setattr(stereo_check, "_probe_timestamps", lambda *_args, **_kwargs: None)
    findings, summary = _run(root)
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" in _codes(findings)
    assert summary is not None


def test_video_smaller_than_calibration_warns(tmp_path):
    image = _texture()
    calib = _pinhole_calib()
    calib["resolution"] = [W + 16, H + 16]
    root = _v21_stereo(tmp_path, left_image=image, right_image=image, calib=calib)
    findings, summary = _run(root, decode_media=True)
    assert "LEROBOT_STEREO_FRAME_TOO_SMALL" in _codes(findings)
    assert summary is not None
    assert summary["alignment"][0]["error"]


def test_registered_plugin_model_is_not_unsupported(tmp_path):
    model = "task6_plugin_cam"

    def _plugin(*_args, **_kwargs):
        raise RuntimeError("plugin maps unused in this check")

    register_rectifier(model, _plugin)
    try:
        root = _v21_stereo(tmp_path, calib=_pinhole_calib(model=model))
        findings, summary = _run(root)
        assert "LEROBOT_STEREO_CALIB_MODEL" not in _codes(findings)
        assert summary is not None
        assert summary["calibration"]["valid"] is True
    finally:
        RECTIFIER_REGISTRY.pop(model, None)
