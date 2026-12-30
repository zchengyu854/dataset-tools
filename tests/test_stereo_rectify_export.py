"""Tests for stereo rectification export."""

from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction
from io import StringIO
from pathlib import Path

import av
import cv2
import jsonlines
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from dataset_tools.analysis.lerobot.inspect import inspect_lerobot_dataset
from dataset_tools.analysis.stereo.calibration import inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.rectify_core import build_rectification, evaluate_rectified_pair
from dataset_tools.analysis.stereo.rectify_export import (
    StereoRectifyReport,
    rectify_stereo,
    render_rectify_report,
)
from dataset_tools.cli import app
from dataset_tools.convert.lerobot.schema import InspectConfig
from dataset_tools.convert.lerobot.video import probe_video

W, H = 320, 240
FPS = 10
N_FRAMES = 4
DS_XI, DS_ALPHA = -0.18, 0.59


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_tree(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(root))] = _sha256(path)
    return out


def _textured_pair(
    width: int = W,
    height: int = H,
    disparity_px: int = 12,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width + abs(disparity_px) + 40, 3), 120, dtype=np.uint8)
    for y in range(16, height - 16, 28):
        cv2.line(canvas, (8, y), (canvas.shape[1] - 8, y), (40, 200, 240), 2)
    for x in range(16, canvas.shape[1] - 16, 28):
        cv2.line(canvas, (x, 8), (x, height - 8), (220, 140, 40), 2)
    for _ in range(70):
        cx = int(rng.integers(20, canvas.shape[1] - 20))
        cy = int(rng.integers(20, height - 20))
        r = int(rng.integers(5, 14))
        col = tuple(int(c) for c in rng.integers(30, 250, size=3))
        cv2.circle(canvas, (cx, cy), r, col, -1)
    offset_l, offset_r = 10, 10 + disparity_px
    left = canvas[:, offset_l : offset_l + width].copy()
    right = canvas[:, offset_r : offset_r + width].copy()
    return left, right


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = FPS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width = w
        stream.codec_context.height = h
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps * 1000)
        stream.codec_context.options = {"preset": "ultrafast", "crf": "18", "bf": "0"}
        for idx, bgr in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            frame.pts = idx * 1000
            frame.time_base = stream.time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _decode_bgr(path: Path) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="bgr24"))
    return frames


def _kalibr_pinhole(
    width: int = W,
    height: int = H,
    *,
    k1: float = 0.0,
    baseline: float = 0.12,
) -> dict:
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
                [1.0, 0.0, 0.0, -baseline],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }


def _kalibr_fisheye(width: int = W, height: int = H) -> dict:
    cam = {
        "camera_model": "fisheye",
        "distortion_model": "equidistant",
        "intrinsics": [120.0, 120.0, width / 2.0, height / 2.0],
        "distortion_coeffs": [0.2, 0.05, 0.0, 0.0],
        "resolution": [width, height],
    }
    return {
        "cam0": dict(cam),
        "cam1": {
            **cam,
            "T_cn_cnm1": [
                [1.0, 0.0, 0.0, -0.12],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }


def _kalibr_ds(width: int = W, height: int = H) -> dict:
    cam = {
        "camera_model": "ds",
        "distortion_model": "none",
        "intrinsics": [DS_XI, DS_ALPHA, 260.0, 260.0, width / 2.0, height / 2.0],
        "distortion_coeffs": [],
        "resolution": [width, height],
    }
    return {
        "cam0": dict(cam),
        "cam1": {
            **cam,
            "T_cn_cnm1": [
                [1.0, 0.0, 0.0, -0.12],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }


def _write_plain_dataset(
    root: Path,
    *,
    left: np.ndarray,
    right: np.ndarray,
    calib: dict,
    n_frames: int = N_FRAMES,
    right_frames: int | None = None,
    sbs: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if sbs:
        sbs_frames = [np.concatenate([left, right], axis=1)] * n_frames
        _write_mp4(root / "stereo_sbs.mp4", sbs_frames)
    else:
        _write_mp4(root / "cam0_left.mp4", [left] * n_frames)
        _write_mp4(root / "cam1_right.mp4", [right] * (right_frames or n_frames))
    (root / "camchain.yaml").write_text(yaml.safe_dump(calib), encoding="utf-8")
    return root


def _assert_video(path: Path, width: int, height: int, frames: int) -> list[np.ndarray]:
    probe = probe_video(path)
    assert probe.width == width
    assert probe.height == height
    assert probe.frame_count == frames
    decoded = _decode_bgr(path)
    assert len(decoded) == frames
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
    counted = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        counted += 1
    cap.release()
    assert counted == frames
    return decoded


def _write_episode_table(path: Path, length: int, ep_idx: int, fps: float, index0: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(
                    [[float(ep_idx), float(i)] for i in range(length)],
                    type=pa.list_(pa.float32(), 2),
                ),
                "action": pa.array(
                    [[float(ep_idx) + 0.5, float(i) * 0.1] for i in range(length)],
                    type=pa.list_(pa.float32(), 2),
                ),
                "episode_index": pa.array([ep_idx] * length, type=pa.int64()),
                "frame_index": pa.array(list(range(length)), type=pa.int64()),
                "timestamp": pa.array([i / fps for i in range(length)], type=pa.float32()),
                "index": pa.array(list(range(index0, index0 + length)), type=pa.int64()),
                "task_index": pa.array([0] * length, type=pa.int64()),
            }
        ),
        path,
    )


def _video_feature(height: int, width: int, fps: float) -> dict:
    return {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "camera_model": "pinhole",
        "distortion_model": "radtan",
        "intrinsics": [260.0, 260.0, width / 2.0, height / 2.0],
        "info": {
            "video.fps": float(fps),
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.height": height,
            "video.width": width,
        },
    }


def _write_v21_stereo(root: Path, left: np.ndarray, right: np.ndarray, calib: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    length = N_FRAMES
    fps = float(FPS)
    with jsonlines.open(root / "meta" / "tasks.jsonl", mode="w") as writer:
        writer.write({"task_index": 0, "task": "pick"})
    episodes = []
    for ep in range(2):
        _write_episode_table(
            root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet",
            length,
            ep,
            fps,
            ep * length,
        )
        episodes.append({"episode_index": ep, "tasks": ["pick"], "length": length})
        _write_mp4(
            root / "videos" / "chunk-000" / "observation.images.left" / f"episode_{ep:06d}.mp4",
            [left] * length,
        )
        _write_mp4(
            root / "videos" / "chunk-000" / "observation.images.right" / f"episode_{ep:06d}.mp4",
            [right] * length,
        )
    with jsonlines.open(root / "meta" / "episodes.jsonl", mode="w") as writer:
        writer.write_all(episodes)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "synthetic",
        "total_episodes": 2,
        "total_frames": 2 * length,
        "total_tasks": 1,
        "total_videos": 4,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "observation.images.left": _video_feature(left.shape[0], left.shape[1], fps),
            "observation.images.right": _video_feature(right.shape[0], right.shape[1], fps),
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (root / "calib.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return root


def _write_v30_stereo(root: Path, left: np.ndarray, right: np.ndarray, calib: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    lengths = [N_FRAMES, N_FRAMES]
    fps = FPS
    rows = []
    episode_rows = []
    index0 = 0
    for ep, length in enumerate(lengths):
        for i in range(length):
            rows.append(
                {
                    "observation.state": [float(ep), float(i)],
                    "action": [float(ep) + 0.5, float(i) * 0.1],
                    "episode_index": ep,
                    "frame_index": i,
                    "timestamp": float(i) / float(fps),
                    "index": index0 + i,
                    "task_index": 0,
                }
            )
        rec = {
            "episode_index": ep,
            "tasks": ["pick"],
            "length": length,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": index0,
            "dataset_to_index": index0 + length,
        }
        for key in ("observation.images.left", "observation.images.right"):
            rec[f"videos/{key}/chunk_index"] = 0
            rec[f"videos/{key}/file_index"] = 0
            rec[f"videos/{key}/from_timestamp"] = index0 / float(fps)
            rec[f"videos/{key}/to_timestamp"] = (index0 + length) / float(fps)
        episode_rows.append(rec)
        index0 += length
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(
                    [r["observation.state"] for r in rows], type=pa.list_(pa.float32(), 2)
                ),
                "action": pa.array([r["action"] for r in rows], type=pa.list_(pa.float32(), 2)),
                "episode_index": pa.array([r["episode_index"] for r in rows], type=pa.int64()),
                "frame_index": pa.array([r["frame_index"] for r in rows], type=pa.int64()),
                "timestamp": pa.array([r["timestamp"] for r in rows], type=pa.float32()),
                "index": pa.array([r["index"] for r in rows], type=pa.int64()),
                "task_index": pa.array([r["task_index"] for r in rows], type=pa.int64()),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(pa.Table.from_pylist(episode_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    import pandas as pd

    pd.DataFrame({"task_index": [0]}, index=pd.Index(["pick"])).to_parquet(root / "meta" / "tasks.parquet")
    _write_mp4(root / "videos" / "observation.images.left" / "chunk-000" / "file-000.mp4", [left] * index0)
    _write_mp4(root / "videos" / "observation.images.right" / "chunk-000" / "file-000.mp4", [right] * index0)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "synthetic",
        "total_episodes": 2,
        "total_frames": index0,
        "total_tasks": 1,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2], "fps": fps},
            "action": {"dtype": "float32", "shape": [2], "fps": fps},
            "episode_index": {"dtype": "int64", "shape": [1], "fps": fps},
            "frame_index": {"dtype": "int64", "shape": [1], "fps": fps},
            "timestamp": {"dtype": "float32", "shape": [1], "fps": fps},
            "index": {"dtype": "int64", "shape": [1], "fps": fps},
            "task_index": {"dtype": "int64", "shape": [1], "fps": fps},
            "observation.images.left": _video_feature(left.shape[0], left.shape[1], float(fps)),
            "observation.images.right": _video_feature(right.shape[0], right.shape[1], float(fps)),
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (root / "calibrations").mkdir()
    (root / "calibrations" / "camera-camchain.yaml").write_text(yaml.safe_dump(calib), encoding="utf-8")
    (root / "calibrations" / "imu.yaml").write_text("imu0:\n  rate: 200\n", encoding="utf-8")
    return root


def _fail_codes(report) -> set[str]:
    return {f.code for f in report.findings if str(f.severity) == "FAIL" or getattr(f.severity, "value", f.severity) == "FAIL"}


def _warn_codes(report) -> set[str]:
    return {
        f.code
        for f in report.findings
        if str(f.severity) == "WARN" or getattr(f.severity, "value", f.severity) == "WARN"
    }


def test_plain_pinhole_export_and_row_alignment(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "seq", left=left, right=right, calib=_kalibr_pinhole())
    before = _hash_tree(src)
    out = tmp_path / "seq_out"
    report = rectify_stereo(src, out)
    assert isinstance(report, StereoRectifyReport)
    assert report.mode == "plain"
    assert report.frame_count == N_FRAMES
    assert report.output_size == [W, H]
    left_frames = _assert_video(out / "left_rectified.mp4", W, H, N_FRAMES)
    right_frames = _assert_video(out / "right_rectified.mp4", W, H, N_FRAMES)
    meta = json.loads((out / "rectify_metadata.json").read_text(encoding="utf-8"))
    for key in (
        "crop_box",
        "valid_roi",
        "roi_crop_applied",
        "output_size",
        "R1",
        "R2",
        "P1",
        "P2",
        "baseline_m",
        "frame_count",
        "fps",
        "encoding",
        "source_paths",
        "calibration",
    ):
        assert key in meta
    metrics = evaluate_rectified_pair(left_frames[0], right_frames[0])
    assert metrics.match_count >= 8
    assert metrics.p95_dy is not None and metrics.p95_dy < 6.0
    assert _hash_tree(src) == before

    buf = StringIO()
    render_rectify_report(report, Console(file=buf, force_terminal=False, width=100))
    text = buf.getvalue()
    assert "双目校正导出" in text
    assert "完成" in text


def test_plain_double_sphere_export(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=11)
    src = _write_plain_dataset(tmp_path / "ds", left=left, right=right, calib=_kalibr_ds())
    out = tmp_path / "ds_out"
    report = rectify_stereo(src, out)
    assert report.calibration["camera_model"] == "double_sphere"
    assert report.calibration["rectify_backend"] == "native_double_sphere"
    _assert_video(out / "left_rectified.mp4", report.output_size[0], report.output_size[1], N_FRAMES)
    _assert_video(out / "right_rectified.mp4", report.output_size[0], report.output_size[1], N_FRAMES)


def test_sbs_and_default_output_dir(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=3)
    src = _write_plain_dataset(
        tmp_path / "sbs_seq", left=left, right=right, calib=_kalibr_pinhole(), sbs=True
    )
    report = rectify_stereo(src)
    assert report.layout == "sbs"
    assert Path(report.output_dir) == (tmp_path / "sbs_seq_rectified")
    _assert_video(Path(report.output_dir) / "left_rectified.mp4", W, H, N_FRAMES)


def test_center_crop_when_frame_larger_than_calibration(tmp_path: Path) -> None:
    left, right = _textured_pair(width=W + 20, height=H + 16, seed=5)
    src = _write_plain_dataset(
        tmp_path / "crop", left=left, right=right, calib=_kalibr_pinhole(W, H)
    )
    out = tmp_path / "crop_out"
    report = rectify_stereo(src, out)
    assert report.crop_box == [10, 8, W, H]
    assert report.output_size == [W, H]
    _assert_video(out / "left_rectified.mp4", W, H, N_FRAMES)


def test_valid_roi_crop_adjusts_principal_point(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=9)
    src = _write_plain_dataset(
        tmp_path / "roi", left=left, right=right, calib=_kalibr_fisheye()
    )
    out = tmp_path / "roi_out"
    report = rectify_stereo(src, out, crop_valid_roi=True, alpha=1.0)
    assert report.roi_crop_applied is True
    vx, vy, vw, vh = report.valid_roi
    assert vw < W or vh < H
    ow, oh = report.output_size
    assert ow <= vw and oh <= vh
    assert ow % 2 == 0 and oh % 2 == 0
    calib, _ = inspect_calibration(src / "camchain.yaml", AuditConfig())
    assert calib is not None
    rect = build_rectification(calib, (W, H), alpha=1.0, compute_maps=False)
    assert rect.P1 is not None and report.P1 is not None
    assert report.P1[0][2] == pytest.approx(float(rect.P1[0, 2]) - vx)
    assert report.P1[1][2] == pytest.approx(float(rect.P1[1, 2]) - vy)
    assert report.P2 is not None and rect.P2 is not None
    assert report.P2[0][2] == pytest.approx(float(rect.P2[0, 2]) - vx)
    _assert_video(out / "left_rectified.mp4", ow, oh, N_FRAMES)


def test_smaller_than_calibration_raises(tmp_path: Path) -> None:
    left, right = _textured_pair(width=W - 20, height=H - 10, seed=2)
    src = _write_plain_dataset(
        tmp_path / "small", left=left, right=right, calib=_kalibr_pinhole(W, H)
    )
    with pytest.raises(ValueError, match="小于标定分辨率"):
        rectify_stereo(src, tmp_path / "small_out")


def test_odd_uncropped_yuv420_raises(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(
        tmp_path / "odd", left=left, right=right, calib=_kalibr_pinhole(W - 1, H - 1)
    )
    with pytest.raises(ValueError, match="奇数"):
        rectify_stereo(src, tmp_path / "odd_out")


def test_frame_count_mismatch_raises(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(
        tmp_path / "mismatch",
        left=left,
        right=right,
        calib=_kalibr_pinhole(),
        n_frames=N_FRAMES,
        right_frames=N_FRAMES + 1,
    )
    with pytest.raises(ValueError, match="帧数不一致"):
        rectify_stereo(src, tmp_path / "mismatch_out")


def test_overwrite_refusal_and_plain_overwrite_keeps_other_files(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "ow", left=left, right=right, calib=_kalibr_pinhole())
    out = tmp_path / "ow_out"
    rectify_stereo(src, out)
    (out / "keep_me.txt").write_text("stay", encoding="utf-8")
    with pytest.raises(FileExistsError, match="输出目录已存在"):
        rectify_stereo(src, out)
    report = rectify_stereo(src, out, overwrite=True)
    assert report.frame_count == N_FRAMES
    assert (out / "keep_me.txt").read_text(encoding="utf-8") == "stay"


def test_refuse_output_inside_source(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "safe", left=left, right=right, calib=_kalibr_pinhole())
    with pytest.raises(ValueError, match="输出目录不能"):
        rectify_stereo(src, src / "nested")


def test_invalid_calibration_uses_finding_message(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "badcal", left=left, right=right, calib=_kalibr_pinhole())
    (src / "camchain.yaml").write_text("cam0: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="标定文件解析失败"):
        rectify_stereo(src, tmp_path / "badcal_out")


def test_lerobot_v21_export_inspects_cleanly(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=13)
    src = _write_v21_stereo(tmp_path / "lr_v21", left, right, _kalibr_pinhole())
    before = _hash_tree(src)
    src_inspect = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True, sample_episodes=2))
    out = tmp_path / "lr_v21_out"
    report = rectify_stereo(src, out, crop_valid_roi=False)
    assert report.mode == "lerobot"
    assert report.pair == {"left": "observation.images.left", "right": "observation.images.right"}
    assert _hash_tree(src) == before
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    feat = info["features"]["observation.images.left"]
    assert feat["shape"] == [report.output_size[1], report.output_size[0], 3]
    assert feat["info"]["video.width"] == report.output_size[0]
    assert feat["info"]["video.height"] == report.output_size[1]
    assert feat["camera_model"] == "pinhole"
    assert feat["distortion_model"] == "none"
    decoded = _assert_video(
        out / "videos" / "chunk-000" / "observation.images.left" / "episode_000000.mp4",
        report.output_size[0],
        report.output_size[1],
        N_FRAMES,
    )
    assert decoded
    rect_cal, findings = inspect_calibration(out / "calib.json", AuditConfig())
    assert rect_cal is not None and rect_cal.rectifiable
    assert rect_cal.camera_model == "pinhole"
    assert rect_cal.distortion_model == "none"
    assert not any(f.severity.value == "FAIL" for f in findings)
    kept = list(out.glob("source_params*"))
    assert kept
    dst_inspect = inspect_lerobot_dataset(out, InspectConfig(check_all_episodes=True, sample_episodes=2))
    assert _fail_codes(dst_inspect) <= _fail_codes(src_inspect)
    assert _warn_codes(dst_inspect) <= _warn_codes(src_inspect)


def test_lerobot_v30_preserves_timestamps(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=17)
    src = _write_v30_stereo(tmp_path / "lr_v30", left, right, _kalibr_pinhole())
    src_inspect = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True, sample_episodes=2))
    out = tmp_path / "lr_v30_out"
    report = rectify_stereo(
        src,
        out,
        left_video="observation.images.left",
        right_video="observation.images.right",
    )
    assert report.mode == "lerobot"
    probe = probe_video(
        out / "videos" / "observation.images.left" / "chunk-000" / "file-000.mp4",
        collect_timestamps=True,
    )
    assert probe.frame_count == 2 * N_FRAMES
    assert probe.display_timestamps is not None
    assert probe.display_timestamps[0] == pytest.approx(0.0, abs=1e-3)
    dst_inspect = inspect_lerobot_dataset(out, InspectConfig(check_all_episodes=True, sample_episodes=2))
    assert _fail_codes(dst_inspect) <= _fail_codes(src_inspect)
    assert _warn_codes(dst_inspect) <= _warn_codes(src_inspect)
    rect_cal, _ = inspect_calibration(out / "calibrations" / "camera-camchain.yaml", AuditConfig())
    assert rect_cal is not None and rect_cal.camera_model == "pinhole"
    assert (out / "calibrations" / "source_params.yaml").is_file()


def test_lerobot_overwrite_refuses_unrelated_dir(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_v21_stereo(tmp_path / "lr_ow", left, right, _kalibr_pinhole())
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("nope", encoding="utf-8")
    with pytest.raises(FileExistsError):
        rectify_stereo(src, unrelated)
    with pytest.raises(ValueError, match="无关目录"):
        rectify_stereo(src, unrelated, overwrite=True)
    assert (unrelated / "notes.txt").read_text(encoding="utf-8") == "nope"


def test_lerobot_missing_pair_or_calibration(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_v21_stereo(tmp_path / "lr_miss", left, right, _kalibr_pinhole())
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"].pop("observation.images.right")
    (src / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="未在 LeRobot 数据集中找到左右目视频特征对"):
        rectify_stereo(src, tmp_path / "lr_miss_out")

    src2 = _write_v21_stereo(tmp_path / "lr_nocal", left, right, _kalibr_pinhole())
    (src2 / "calib.json").unlink()
    with pytest.raises(ValueError, match="未在 LeRobot 数据集中找到双目标定"):
        rectify_stereo(src2, tmp_path / "lr_nocal_out")


def test_relative_calib_resolves_against_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "data", left=left, right=right, calib=_kalibr_pinhole())
    monkeypatch.chdir(tmp_path)
    report = rectify_stereo(src, tmp_path / "cwd_out", calib_path="data/camchain.yaml")
    assert report.frame_count == N_FRAMES
    assert Path(report.source_paths["calib"]).resolve() == (src / "camchain.yaml").resolve()


def test_nested_plain_output_dir(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "nest", left=left, right=right, calib=_kalibr_pinhole())
    out = tmp_path / "a" / "b" / "c"
    report = rectify_stereo(src, out)
    assert report.frame_count == N_FRAMES
    assert (out / "left_rectified.mp4").is_file()
    assert (out.stat().st_mode & 0o777) == 0o755


def test_bad_codec_and_pix_fmt_raise(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "codec", left=left, right=right, calib=_kalibr_pinhole())
    with pytest.raises(ValueError, match="未知编码器"):
        rectify_stereo(src, tmp_path / "codec_out", vcodec="not_a_codec")
    with pytest.raises(ValueError, match="不支持像素格式"):
        rectify_stereo(src, tmp_path / "codec_out", pix_fmt="rgb24")


def test_refuse_source_file_inside_output(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(tmp_path / "inside", left=left, right=right, calib=_kalibr_pinhole())
    dst = tmp_path / "dst_box"
    dst.mkdir()
    calib = dst / "camchain.yaml"
    calib.write_text((src / "camchain.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="源文件位于输出目录内"):
        rectify_stereo(src, dst, calib_path=calib, overwrite=True)


def test_symlinked_source_dir_untouched(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=21)
    real = _write_v21_stereo(tmp_path / "real_ds", left, right, _kalibr_pinhole())
    external = tmp_path / "external_keep"
    external.mkdir()
    (external / "secret.txt").write_text("keep", encoding="utf-8")
    (real / "extra_link").symlink_to(external, target_is_directory=True)
    link = tmp_path / "via_link"
    link.symlink_to(real, target_is_directory=True)
    before_real = _hash_tree(real)
    before_ext = _hash_tree(external)
    out = tmp_path / "link_out"
    rectify_stereo(link, out)
    assert _hash_tree(real) == before_real
    assert _hash_tree(external) == before_ext
    copied = out / "extra_link" / "secret.txt"
    assert copied.is_file()
    copied.write_text("changed", encoding="utf-8")
    assert (external / "secret.txt").read_text(encoding="utf-8") == "keep"


def test_export_rediscover_external_calib_and_jsonl(tmp_path: Path) -> None:
    left, right = _textured_pair(seed=23)
    src = _write_v21_stereo(tmp_path / "extcal", left, right, _kalibr_pinhole())
    external = tmp_path / "external_calib.json"
    external.write_text((src / "calib.json").read_text(encoding="utf-8"), encoding="utf-8")
    out = tmp_path / "extcal_out"
    report = rectify_stereo(src, out, calib_path=external)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    rel = info["features"]["observation.images.left"]["calibration_path"]
    rect_cal, findings = inspect_calibration(out / rel, AuditConfig())
    assert rect_cal is not None and rect_cal.camera_model == "pinhole"
    assert rect_cal.distortion_model == "none"
    assert not any(f.severity.value == "FAIL" for f in findings)
    assert report.rectified_calibration == rel
    meta = json.loads((out / "rectify_metadata.json").read_text(encoding="utf-8"))
    assert meta["rectified_calibration"] == rel

    src2 = _write_v21_stereo(tmp_path / "jsonlcal", left, right, _kalibr_pinhole())
    (src2 / "calib.json").unlink()
    (src2 / "meta" / "calibrations.jsonl").write_text(
        json.dumps({"calibration": _kalibr_pinhole()}) + "\n", encoding="utf-8"
    )
    out2 = tmp_path / "jsonlcal_out"
    report2 = rectify_stereo(src2, out2)
    assert report2.calibration["path"].endswith("calibrations.jsonl")
    info2 = json.loads((out2 / "meta" / "info.json").read_text(encoding="utf-8"))
    rel2 = info2["features"]["observation.images.left"].get("calibration_path") or "calibrations/stereo_calib.json"
    rect2, _ = inspect_calibration(out2 / rel2, AuditConfig())
    assert rect2 is not None and rect2.distortion_model == "none"
    picked = out2 / "calibrations" / "stereo_calib.json"
    assert picked.is_file()


def test_short_clip_cfr_duration_and_fps(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_plain_dataset(
        tmp_path / "short", left=left, right=right, calib=_kalibr_pinhole(), n_frames=2
    )
    out = tmp_path / "short_out"
    report = rectify_stereo(src, out)
    probe = probe_video(out / "left_rectified.mp4")
    assert probe.frame_count == 2
    assert report.frame_count == 2
    assert probe.avg_fps is not None and probe.avg_fps == pytest.approx(float(FPS), abs=0.05)
    assert probe.duration_s is not None and probe.duration_s == pytest.approx(2 / FPS, abs=0.05)


def _lerobot_videos(root: Path, eye: str) -> list[Path]:
    return sorted((root / "videos").rglob(f"**/observation.images.{eye}/**/*.mp4"))


def _retime(paths: list[Path], frame: np.ndarray, fps: int) -> None:
    for path in paths:
        _write_mp4(path, [frame] * probe_video(path).frame_count, fps=fps)


@pytest.mark.parametrize("make", [_write_v21_stereo, _write_v30_stereo], ids=["v2.1", "v3.0"])
@pytest.mark.parametrize(
    ("left_fps", "right_fps", "reason"),
    [
        (10, 15, "左右视频帧率不一致: 左=10.0，右=15.0"),
        (15, 15, "视频实际帧率与数据集声明不一致: 实际=15.0，meta/info.json 声明的 fps=10"),
    ],
    ids=["left-right", "declared"],
)
def test_lerobot_fps_mismatch_is_rejected_before_writing(
    tmp_path: Path, make, left_fps: int, right_fps: int, reason: str
) -> None:
    left, right = _textured_pair()
    src = make(tmp_path / "src", left, right, _kalibr_pinhole())
    out = tmp_path / "out"
    rectify_stereo(src, out)
    before = _hash_tree(out)

    # Only the last pair is broken, so every pair must be checked.
    _retime(_lerobot_videos(src, "left")[-1:], left, left_fps)
    _retime(_lerobot_videos(src, "right")[-1:], right, right_fps)

    with pytest.raises(ValueError, match=reason):
        rectify_stereo(src, tmp_path / "fresh")
    with pytest.raises(ValueError, match=reason):
        rectify_stereo(src, out, overwrite=True)
    assert _hash_tree(out) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "src"]


@pytest.mark.parametrize("make", [_write_v21_stereo, _write_v30_stereo], ids=["v2.1", "v3.0"])
@pytest.mark.parametrize("meta_key", ["info", "video_info"])
def test_lerobot_video_fps_mismatch_exits_nonzero(tmp_path: Path, make, meta_key: str) -> None:
    left, right = _textured_pair()
    src = make(tmp_path / "src", left, right, _kalibr_pinhole())
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    feat = info["features"]["observation.images.right"]
    feat[meta_key] = {**feat.pop("info"), "video.fps": 15.0}
    info_path.write_text(json.dumps(info), encoding="utf-8")

    result = CliRunner().invoke(app, ["stereo", "rectify", str(src), "-o", str(tmp_path / "out")])
    assert result.exit_code == 1
    text = re.sub(r"\x1b\[[0-9;]*m|\s", "", result.output)
    assert "video.fps=15" in text
    assert [p.name for p in tmp_path.iterdir()] == ["src"]


def test_lerobot_v30_episode_fps_mismatch_inside_shared_file(tmp_path: Path) -> None:
    left, right = _textured_pair()
    src = _write_v30_stereo(tmp_path / "src", left, right, _kalibr_pinhole())
    # First episode runs fast and the second slow, so the whole file still averages 10 fps.
    stamps = [0, 60, 120, 180, 400, 540, 620, 700]
    with av.open(str(_lerobot_videos(src, "right")[0]), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        ctx = stream.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = W, H, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.options = {"preset": "ultrafast", "bf": "0"}
        for pts in stamps:
            frame = av.VideoFrame.from_ndarray(right, format="bgr24")
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    with pytest.raises(ValueError, match="左右视频帧率不一致.*Episode 0"):
        rectify_stereo(src, tmp_path / "out")
    assert [p.name for p in tmp_path.iterdir()] == ["src"]


@pytest.mark.parametrize("make", [_write_v21_stereo, _write_v30_stereo], ids=["v2.1", "v3.0"])
def test_lerobot_invalid_declared_fps_is_rejected(tmp_path: Path, make) -> None:
    left, right = _textured_pair()
    src = make(tmp_path / "src", left, right, _kalibr_pinhole())
    out = tmp_path / "out"
    rectify_stereo(src, out)
    before = _hash_tree(out)
    info_path = src / "meta" / "info.json"
    original = info_path.read_text(encoding="utf-8")

    bad_values = [("10", "类型错误"), (None, "类型错误"), (True, "类型错误"), (False, "类型错误")]
    bad_values += [(v, "有限正数") for v in (0, -5, float("nan"), float("inf"), 10**400)]
    for where in ("top", "feature", "info", "video_info"):
        for value, reason in bad_values:
            info = json.loads(original)
            feat = info["features"]["observation.images.right"]
            if where == "top":
                info["fps"] = value
            elif where == "feature":
                feat["fps"] = value
            else:
                feat[where] = {**feat.pop("info"), "video.fps": value}
            info_path.write_text(json.dumps(info), encoding="utf-8")
            with pytest.raises(ValueError, match=f"fps 非法: .*{reason}"):
                rectify_stereo(src, tmp_path / "fresh")
            with pytest.raises(ValueError, match=f"fps 非法: .*{reason}"):
                rectify_stereo(src, out, overwrite=True)
    assert _hash_tree(out) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "src"]

    # Absent optional fields are still allowed.
    info = json.loads(original)
    for key in ("observation.images.left", "observation.images.right"):
        info["features"][key]["info"].pop("video.fps")
    info_path.write_text(json.dumps(info), encoding="utf-8")
    assert rectify_stereo(src, out, overwrite=True).mode == "lerobot"
