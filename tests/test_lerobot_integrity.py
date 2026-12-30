"""Tests for LeRobot video/trajectory/audio integrity checks."""

from __future__ import annotations

import json
import struct
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_tools.analysis.lerobot.integrity import (
    check_lerobot_integrity,
    is_auxiliary_feature_name,
    parse_wav_header,
)
from dataset_tools.common.findings import Findings, Severity
from dataset_tools.convert.lerobot.video import probe_video


def _write_mp4(path: Path, frames: int, *, fps: int = 10, width: int = 64, height: int = 48) -> None:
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
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 1] = 80
        for idx in range(frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = idx * 1000
            frame.time_base = stream.time_base
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _base_info(*, version: str, fps: float, length: int, video_key: str = "observation.image") -> dict:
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
    return {
        "codebase_version": version,
        "fps": fps,
        "chunks_size": 1000,
        "total_episodes": 1,
        "total_frames": length,
        "video_path": video_path,
        "data_path": data_path,
        "features": {
            video_key: {
                "dtype": "video",
                "shape": [48, 64, 3],
                "names": ["height", "width", "channel"],
                "video_info": {"video.fps": fps, "video.height": 48, "video.width": 64},
            },
            "observation.state": {"dtype": "float32", "shape": [2], "names": ["motor_0", "motor_1"]},
            "action": {"dtype": "float32", "shape": [2], "names": ["motor_0", "motor_1"]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "next.reward": {"dtype": "float32", "shape": [1]},
            "next.done": {"dtype": "bool", "shape": [1]},
        },
    }


def _write_episode_table(path: Path, length: int, fps: float, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "observation.state": [[0.1, 0.2] for _ in range(length)],
        "action": [[0.3, 0.4] for _ in range(length)],
        "timestamp": [i / fps for i in range(length)],
        "frame_index": list(range(length)),
        "episode_index": [0] * length,
        "index": list(range(length)),
        "task_index": [0] * length,
        "next.reward": [0.0] * length,
        "next.done": [False] * length,
    }
    if extra:
        data.update(extra)
    pq.write_table(pa.table(data), path)


def _v21_dataset(tmp_path: Path, *, frames: int = 12, fps: float = 10.0, declared_fps: float | None = None) -> Path:
    root = tmp_path / "v21"
    info = _base_info(version="v2.1", fps=declared_fps or fps, length=frames)
    _write_json(root / "meta" / "info.json", info)
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": frames, "tasks": ["pick"]}) + "\n",
        encoding="utf-8",
    )
    _write_episode_table(root / "data" / "chunk-000" / "episode_000000.parquet", frames, fps)
    _write_mp4(
        root / "videos" / "chunk-000" / "observation.image" / "episode_000000.mp4",
        frames,
        fps=int(fps),
    )
    return root


def _v21_multi_dataset(
    tmp_path: Path, *, episodes: int = 4, frames: int = 12, fps: float = 10.0, length: int | None = None
) -> Path:
    root = tmp_path / "v21_multi"
    ep_length = frames if length is None else length
    info = _base_info(version="v2.1", fps=fps, length=ep_length * episodes)
    info["total_episodes"] = episodes
    info["total_frames"] = ep_length * episodes
    _write_json(root / "meta" / "info.json", info)
    lines = []
    for ep in range(episodes):
        lines.append(json.dumps({"episode_index": ep, "length": ep_length, "tasks": ["pick"]}))
        table_path = root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        _write_episode_table(table_path, frames, fps)
        table = pq.read_table(table_path)
        table = table.set_column(
            table.schema.get_field_index("episode_index"),
            "episode_index",
            pa.array([ep] * frames),
        )
        pq.write_table(table, table_path)
        _write_mp4(
            root / "videos" / "chunk-000" / "observation.image" / f"episode_{ep:06d}.mp4",
            frames,
            fps=int(fps),
        )
    (root / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _v30_dataset(tmp_path: Path, *, frames: int = 12, fps: float = 10.0) -> Path:
    root = tmp_path / "v30"
    info = _base_info(version="v3.0", fps=fps, length=frames)
    _write_json(root / "meta" / "info.json", info)
    duration = frames / fps
    episodes = pa.table({
        "episode_index": [0],
        "length": [frames],
        "dataset_from_index": [0],
        "dataset_to_index": [frames],
        "data/chunk_index": [0],
        "data/file_index": [0],
        "videos/observation.image/chunk_index": [0],
        "videos/observation.image/file_index": [0],
        "videos/observation.image/from_timestamp": [0.0],
        "videos/observation.image/to_timestamp": [duration],
        "tasks": [["pick"]],
    })
    ep_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(episodes, ep_path)
    _write_episode_table(root / "data" / "chunk-000" / "file-000.parquet", frames, fps)
    _write_mp4(
        root / "videos" / "observation.image" / "chunk-000" / "file-000.mp4",
        frames,
        fps=int(fps),
    )
    return root


def _write_wav(path: Path, *, duration_s: float, rate: int = 8000, frames_override: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = round(duration_s * rate) if frames_override is None else frames_override
    payload = (np.zeros(n, dtype=np.int16)).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(payload)


def _write_float_wav(path: Path, *, duration_s: float, rate: int = 8000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = round(duration_s * rate)
    samples = np.zeros(n, dtype="<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    data_size = len(samples)
    riff_size = 4 + (8 + len(fmt)) + (8 + data_size)
    with path.open("wb") as handle:
        handle.write(b"RIFF")
        handle.write(struct.pack("<I", riff_size))
        handle.write(b"WAVE")
        handle.write(b"fmt ")
        handle.write(struct.pack("<I", len(fmt)))
        handle.write(fmt)
        handle.write(b"data")
        handle.write(struct.pack("<I", data_size))
        handle.write(samples)


def _codes(findings: Findings) -> set[str]:
    return {item.code for item in findings}


def _run(root: Path, **kwargs) -> tuple[Findings, dict | None]:
    findings = Findings()
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    summary = check_lerobot_integrity(root, info, findings, **kwargs)
    return findings, summary


def test_ordinary_v21_dataset_produces_no_findings(tmp_path):
    root = _v21_dataset(tmp_path)
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["videos_checked"] == 1
    assert summary["audio_files_checked"] == 0
    assert summary["finding_codes"] == []


def test_ordinary_v30_shared_video_produces_no_findings(tmp_path):
    root = _v30_dataset(tmp_path)
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["videos_checked"] == 1


def test_real_fps_deviation_warns(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0, declared_fps=30.0)
    findings, summary = _run(root)
    assert "VIDEO_REAL_FPS_MISMATCH" in _codes(findings)
    hit = next(item for item in findings if item.code == "VIDEO_REAL_FPS_MISMATCH")
    assert hit.severity == Severity.WARN
    assert hit.detail["declared_fps"] == 30.0
    assert hit.detail["actual_fps"] < 15
    assert summary is not None


def test_already_probed_video_info_is_reused(tmp_path):
    root = _v21_dataset(tmp_path)
    video = root / "videos" / "chunk-000" / "observation.image" / "episode_000000.mp4"
    probe = probe_video(video, collect_timestamps=True, decode_missing_pts=False)
    findings, summary = _run(root, video_probes={video: probe})
    assert findings == []
    assert summary is not None
    assert summary["videos"][0]["frame_count"] == 12


def test_head_and_tail_missing_gaze_frames(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["eye_gaze_predict"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "fps": 10.0,
        "coordinate_frame": "observation.image pixels",
    }
    _write_json(root / "meta" / "info.json", info)
    ts = [0.3 + i / 10.0 for i in range(6)]  # starts late and ends early
    table = pa.table({
        "timestamp": ts,
        "episode_index": [0] * len(ts),
        "x": [10.0] * len(ts),
        "y": [12.0] * len(ts),
    })
    pq.write_table(table, root / "eye_gaze_predict.parquet")
    findings, _summary = _run(root)
    missing = [item for item in findings if item.code == "TRAJECTORY_FRAME_MISSING"]
    kinds = {item.detail.get("kind") for item in missing}
    assert "head" in kinds
    assert "tail" in kinds
    assert all(item.severity == Severity.WARN for item in missing)


def test_internal_timestamp_gap_over_1_5_frames(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    ts = [0.0, 0.1, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
    sidecar = root / "data" / "chunk-000" / "episode_000000" / "eye_gaze_predict.parquet"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "timestamp": ts,
            "episode_index": [0] * len(ts),
            "x": [8.0] * len(ts),
            "y": [9.0] * len(ts),
        }),
        sidecar,
    )
    findings, _summary = _run(root)
    assert "TRAJECTORY_TIMESTAMP_GAP" in _codes(findings)
    gap = next(item for item in findings if item.code == "TRAJECTORY_TIMESTAMP_GAP")
    assert gap.severity == Severity.WARN
    assert gap.detail["count"] >= 1


def test_out_of_bounds_pixel_coordinates(tmp_path):
    root = _v21_dataset(tmp_path, frames=8, fps=10.0)
    table_path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(table_path)
    gaze = [[10.0, 10.0] for _ in range(8)]
    gaze[3] = [1000.0, 10.0]
    table = table.append_column("observation.gaze", pa.array(gaze, type=pa.list_(pa.float32(), 2)))
    pq.write_table(table, table_path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "coordinate_frame": "observation.image pixels",
    }
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" in _codes(findings)
    hit = next(item for item in findings if item.code == "TRAJECTORY_COORD_OUT_OF_BOUNDS")
    assert hit.severity == Severity.WARN
    assert hit.detail["count"] >= 1


def test_normalized_coordinates_out_of_bounds(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    csv_path = root / "gaze.csv"
    lines = ["timestamp,x,y"]
    for i in range(6):
        x = 1.4 if i == 2 else 0.4
        lines.append(f"{i / 10.0:.1f},{x},0.5")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" in _codes(findings)
    hit = next(item for item in findings if item.code == "TRAJECTORY_COORD_OUT_OF_BOUNDS")
    assert hit.detail["mode"] == "normalized"


def test_ordinary_timestamp_column_is_not_rechecked(tmp_path):
    root = _v21_dataset(tmp_path, frames=10, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    stamps = [0.0, 0.1, 0.2, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    table = table.set_column(table.schema.get_field_index("timestamp"), "timestamp", pa.array(stamps))
    pq.write_table(table, path)
    findings, _summary = _run(root)
    assert "TRAJECTORY_TIMESTAMP_GAP" not in _codes(findings)
    assert "TIMESTAMP_INTERVAL_INVALID" not in _codes(findings)
    assert findings == []


def test_normal_wav_passes(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    _write_wav(root / "audio" / "episode_000000.wav", duration_s=1.2)
    parsed = parse_wav_header(root / "audio" / "episode_000000.wav")
    assert parsed["ok"] is True
    assert parsed["truncated"] is False
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["audio_files_checked"] == 1


def test_float_wav_passes(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    _write_float_wav(root / "audio" / "episode_000000.wav", duration_s=1.2)
    parsed = parse_wav_header(root / "audio" / "episode_000000.wav")
    assert parsed["format_tag"] == 3
    assert parsed["ok"] is True
    findings, _summary = _run(root)
    assert findings == []


def test_no_audio_is_silently_skipped(tmp_path):
    root = _v21_dataset(tmp_path)
    findings, summary = _run(root)
    assert summary is not None
    assert summary["audio_files_checked"] == 0
    assert not any(code.startswith("AUDIO_") for code in _codes(findings))


def test_truncated_wav_warns(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    path = root / "audio" / "episode_000000.wav"
    _write_wav(path, duration_s=1.2)
    data = path.read_bytes()
    path.write_bytes(data[: max(44, len(data) // 3)])
    parsed = parse_wav_header(path)
    assert parsed["truncated"] is True
    findings, _summary = _run(root)
    assert "AUDIO_WAV_TRUNCATED" in _codes(findings)
    hit = next(item for item in findings if item.code == "AUDIO_WAV_TRUNCATED")
    assert hit.severity == Severity.WARN


def test_corrupt_wav_warns(tmp_path):
    root = _v21_dataset(tmp_path)
    path = root / "audio" / "episode_000000.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"this is not a wav file")
    findings, _summary = _run(root)
    assert "AUDIO_WAV_CORRUPT" in _codes(findings)
    hit = next(item for item in findings if item.code == "AUDIO_WAV_CORRUPT")
    assert hit.severity == Severity.WARN


def test_audio_video_duration_mismatch(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    _write_wav(root / "audio" / "episode_000000.wav", duration_s=8.0)
    findings, _summary = _run(root)
    assert "AUDIO_VIDEO_DURATION_MISMATCH" in _codes(findings)
    hit = next(item for item in findings if item.code == "AUDIO_VIDEO_DURATION_MISMATCH")
    assert hit.severity == Severity.WARN
    assert hit.detail["delta_s"] > 5.0


def test_export_sidecars_are_ignored(tmp_path):
    root = _v21_dataset(tmp_path)
    export = root / "export"
    export.mkdir()
    pq.write_table(
        pa.table({"frame": [0], "u": [1.0], "v": [2.0], "x": [0.1], "y": [0.2], "z": [0.3]}),
        export / "hands.parquet",
    )
    (export / "gaze.csv").write_text("timestamp,x,y\n0,999,999\n", encoding="utf-8")
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["trajectories_checked"] == []


def test_ordinary_feature_names_are_not_recognized():
    for name in (
        "action",
        "observation.state",
        "next.reward",
        "next.done",
        "observation.hand_mask",
        "observation.hand_valid",
        "timestamp",
    ):
        assert is_auxiliary_feature_name(name) is False
    assert is_auxiliary_feature_name("eye_gaze_predict") is True
    assert is_auxiliary_feature_name("observation.gaze") is True
    assert is_auxiliary_feature_name("coords_2d") is True
    assert is_auxiliary_feature_name("points_2d") is True
    assert is_auxiliary_feature_name("keypoints2d") is True
    assert is_auxiliary_feature_name("gaze2d") is True
    assert is_auxiliary_feature_name("trajectory") is True
    assert is_auxiliary_feature_name("gaze3d") is False


def test_malformed_inputs_do_not_raise(tmp_path):
    findings = Findings()
    assert check_lerobot_integrity(tmp_path / "missing", {"fps": "bad"}, findings) is None
    root = tmp_path / "broken"
    root.mkdir()
    (root / "meta").mkdir()
    (root / "meta" / "info.json").write_text("{", encoding="utf-8")
    (root / "audio").mkdir()
    (root / "audio" / "x.wav").write_bytes(b"RIFF")
    summary = check_lerobot_integrity(root, None, findings)
    assert summary is None or isinstance(summary, dict)
    assert all(item.severity == Severity.WARN for item in findings)


def test_no_applicable_checks_returns_none(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    _write_json(root / "meta" / "info.json", {"codebase_version": "v2.1", "fps": 10, "features": {}})
    findings = Findings()
    assert check_lerobot_integrity(root, None, findings) is None
    assert findings == []


def _append_list_chunk(path: Path) -> None:
    payload = b"INFOISFT" + struct.pack("<I", 4) + b"test"
    if len(payload) % 2:
        payload += b"\x00"
    path.write_bytes(path.read_bytes() + b"LIST" + struct.pack("<I", len(payload)) + payload)


def test_wav_trailing_list_chunk_is_not_truncated(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    path = root / "audio" / "episode_000000.wav"
    _write_wav(path, duration_s=1.2)
    _append_list_chunk(path)
    parsed = parse_wav_header(path)
    assert parsed["truncated"] is False
    assert parsed["ok"] is True
    findings, _summary = _run(root)
    assert "AUDIO_WAV_TRUNCATED" not in _codes(findings)
    assert findings == []


def test_empty_wav_data_is_corrupt(tmp_path):
    root = _v21_dataset(tmp_path)
    path = root / "audio" / "episode_000000.wav"
    _write_wav(path, duration_s=0.0, frames_override=0)
    parsed = parse_wav_header(path)
    assert parsed["corrupt"] is True
    findings, _summary = _run(root)
    assert "AUDIO_WAV_CORRUPT" in _codes(findings)


def test_unpaired_session_wav_uses_all_episode_durations(tmp_path):
    root = _v21_multi_dataset(tmp_path, episodes=4, frames=12, fps=10.0, length=100)
    _write_wav(root / "audio" / "session.wav", duration_s=40.0)
    findings, _summary = _run(root, sample_episodes=3)
    assert "AUDIO_VIDEO_DURATION_MISMATCH" not in _codes(findings)


def test_frame_count_compares_episode_length(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 20, "tasks": ["pick"]}) + "\n",
        encoding="utf-8",
    )
    findings, _summary = _run(root)
    assert "VIDEO_REAL_FRAME_COUNT_MISMATCH" in _codes(findings)
    hit = next(item for item in findings if item.code == "VIDEO_REAL_FRAME_COUNT_MISMATCH")
    assert hit.detail["frame_count"] == 12
    assert hit.detail["expected"] == 20
    assert info["fps"] == 10.0


def test_fps_mismatch_does_not_restate_as_frame_count(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0, declared_fps=30.0)
    findings, _summary = _run(root)
    assert "VIDEO_REAL_FPS_MISMATCH" in _codes(findings)
    assert "VIDEO_REAL_FRAME_COUNT_MISMATCH" not in _codes(findings)


def test_toplevel_fps_mismatch_when_video_fps_matches_file(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["fps"] = 30.0
    info["features"]["observation.image"]["video_info"]["video.fps"] = 10.0
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "VIDEO_REAL_FPS_MISMATCH" in _codes(findings)
    hit = next(item for item in findings if item.code == "VIDEO_REAL_FPS_MISMATCH")
    assert hit.detail["declared_fps"] == 30.0


def test_explicit_feature_fps_is_respected(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["fps"] = 30.0
    info["features"]["observation.image"]["video_info"]["video.fps"] = 10.0
    info["features"]["observation.image"]["fps"] = 10.0
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "VIDEO_REAL_FPS_MISMATCH" not in _codes(findings)


def test_in_table_gaze_checks_episode_timestamp_gap(tmp_path):
    root = _v21_dataset(tmp_path, frames=10, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    stamps = [0.0, 0.1, 0.2, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    table = table.set_column(table.schema.get_field_index("timestamp"), "timestamp", pa.array(stamps))
    gaze = [[10.0, 12.0] for _ in range(10)]
    table = table.append_column("observation.gaze", pa.array(gaze, type=pa.list_(pa.float32(), 2)))
    pq.write_table(table, path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "coordinate_frame": "observation.image pixels",
    }
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_TIMESTAMP_GAP" in _codes(findings)


def test_gaze_xy_scalar_columns_are_paired(tmp_path):
    root = _v21_dataset(tmp_path, frames=8, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    table = table.append_column("gaze_x", pa.array([10.0] * 7 + [1000.0]))
    table = table.append_column("gaze_y", pa.array([12.0] * 8))
    pq.write_table(table, path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "coordinate_frame": "observation.image pixels",
    }
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" in _codes(findings)


def test_observation_gaze_dot_xy_columns_are_paired(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    table = table.append_column("observation.gaze.x", pa.array([0.2] * 6))
    table = table.append_column("observation.gaze.y", pa.array([0.3] * 5 + [1.8]))
    pq.write_table(table, path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "coordinate_frame": "normalized",
    }
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" in _codes(findings)


def test_one_dimensional_gaze_column_is_not_reshaped(tmp_path):
    root = _v21_dataset(tmp_path, frames=8, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    table = table.append_column("observation.gaze", pa.array([1000.0] * 8))
    pq.write_table(table, path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {"dtype": "float32", "shape": [1]}
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" not in _codes(findings)


def test_unrelated_xy_columns_are_not_borrowed(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    table = table.append_column("x", pa.array([1000.0] * 6))
    table = table.append_column("y", pa.array([1000.0] * 6))
    gaze = [[10.0, 12.0] for _ in range(6)]
    table = table.append_column("observation.gaze", pa.array(gaze, type=pa.list_(pa.float32(), 2)))
    pq.write_table(table, path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "coordinate_frame": "observation.image pixels",
    }
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" not in _codes(findings)


def test_3d_gaze_feature_is_skipped(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    path = root / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(path)
    gaze = [[1000.0, 1000.0, 1.0] for _ in range(6)]
    table = table.append_column("observation.gaze", pa.array(gaze, type=pa.list_(pa.float32(), 3)))
    pq.write_table(table, path)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.gaze3d"] = {
        "dtype": "float32",
        "shape": [3],
        "names": ["x", "y", "z"],
    }
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [3],
        "names": ["x", "y", "z"],
    }
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" not in _codes(findings)
    assert findings == []


def test_normalized_mode_uses_median_not_outlier(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    csv_path = root / "gaze.csv"
    lines = ["timestamp,x,y"]
    for i in range(6):
        x = 2.0 if i == 2 else 0.4
        lines.append(f"{i / 10.0:.1f},{x},0.5")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    findings, _summary = _run(root)
    hit = next(item for item in findings if item.code == "TRAJECTORY_COORD_OUT_OF_BOUNDS")
    assert hit.detail["mode"] == "normalized"


def test_minus_fifty_sentinel_is_out_of_bounds(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    csv_path = root / "gaze.csv"
    lines = ["timestamp,x,y"]
    for i in range(6):
        if i == 2:
            lines.append(f"{i / 10.0:.1f},-50,-50")
        else:
            lines.append(f"{i / 10.0:.1f},10,12")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.image"]["video_info"]["video.fps"] = 10.0
    _write_json(root / "meta" / "info.json", info)
    findings, _summary = _run(root)
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" in _codes(findings)
    missing = [item for item in findings if item.code == "TRAJECTORY_FRAME_MISSING"]
    assert not any(item.detail.get("kind") in {"head", "tail"} for item in missing)


def test_coords_2d_and_gaze_dir_and_px_columns(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    gaze_dir = root / "gaze"
    gaze_dir.mkdir()
    (gaze_dir / "coords_2d.csv").write_text(
        "timestamp_s,x_px,y_px\n"
        + "\n".join(f"{i / 10.0:.1f},10,12" for i in range(6))
        + "\n",
        encoding="utf-8",
    )
    findings, summary = _run(root)
    assert findings == []
    assert summary is not None
    assert summary["trajectories_checked"]


def test_empty_sidecar_is_missing(tmp_path):
    root = _v21_dataset(tmp_path)
    (root / "gaze.csv").write_text("timestamp,x,y\n", encoding="utf-8")
    findings, _summary = _run(root)
    missing = [item for item in findings if item.code == "TRAJECTORY_FRAME_MISSING"]
    assert missing
    assert missing[0].detail["kind"] == "empty"


def test_epoch_timestamps_do_not_create_head_gap(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    start = 1_700_000_000.0
    lines = ["timestamp,x,y"]
    for i in range(6):
        lines.append(f"{start + i / 10.0:.1f},10,12")
    (root / "gaze.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    findings, _summary = _run(root)
    missing = [item for item in findings if item.code == "TRAJECTORY_FRAME_MISSING"]
    assert not any(item.detail.get("kind") == "head" for item in missing)


def test_unpaired_sidecar_on_multi_episode_ignores_total_frames(tmp_path):
    root = _v21_multi_dataset(tmp_path, episodes=4, frames=12, fps=10.0)
    lines = ["timestamp,x,y"]
    for i in range(12):
        lines.append(f"{i / 10.0:.1f},10,12")
    (root / "gaze.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    findings, _summary = _run(root, sample_episodes=3)
    missing = [item for item in findings if item.code == "TRAJECTORY_FRAME_MISSING"]
    assert not any(item.detail.get("kind") == "short" for item in missing)
    assert not any(item.detail.get("expected") == 48 for item in missing)


def test_generic_trajectory_skips_bounds_without_image_coords(tmp_path):
    root = _v21_dataset(tmp_path, frames=6, fps=10.0)
    lines = ["timestamp,x,y"]
    for i in range(6):
        lines.append(f"{i / 10.0:.1f},1000,1000")
    (root / "trajectory.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    findings, summary = _run(root)
    assert summary is not None
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" not in _codes(findings)


def test_head_and_tail_are_not_double_reported(tmp_path):
    root = _v21_dataset(tmp_path, frames=12, fps=10.0)
    ts = [0.3 + i / 10.0 for i in range(4)]
    pq.write_table(
        pa.table({
            "timestamp": ts,
            "x": [float("nan"), 10.0, 10.0, 10.0],
            "y": [float("nan"), 12.0, 12.0, 12.0],
        }),
        root / "eye_gaze_predict.parquet",
    )
    findings, _summary = _run(root)
    heads = [
        item for item in findings
        if item.code == "TRAJECTORY_FRAME_MISSING" and item.detail.get("kind") == "head"
    ]
    tails = [
        item for item in findings
        if item.code == "TRAJECTORY_FRAME_MISSING" and item.detail.get("kind") == "tail"
    ]
    assert len(heads) == 1
    assert len(tails) == 1


def test_common_2d_names_and_unknown_csv_columns(tmp_path):
    for name in ("observation.2d_coords", "image_points", "position_2d", "coordinates_2d"):
        assert is_auxiliary_feature_name(name) is True
    root = _v21_dataset(tmp_path)
    (root / "gaze.csv").write_text("foo,bar\n1,2\n3,4\n", encoding="utf-8")
    findings, _summary = _run(root)
    assert "TRAJECTORY_FRAME_MISSING" not in _codes(findings)


def test_sidecar_cap_keeps_sampled_episode(tmp_path, monkeypatch):
    from dataset_tools.analysis.lerobot import integrity

    monkeypatch.setattr(integrity, "MAX_SIDECAR_FILES", 1)
    root = _v21_multi_dataset(tmp_path, episodes=2)
    (root / "gaze").mkdir()
    for ep in range(2):
        (root / "gaze" / f"episode_{ep:06d}.csv").write_text("timestamp,x,y\n", encoding="utf-8")
    _findings, summary = _run(root, sampled_episodes=[1])
    assert summary["trajectories_checked"] == ["1:episode_000001:sidecar"]
