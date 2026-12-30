"""Tests for extended LeRobot metadata, signal, and media inspection."""

from __future__ import annotations

import io
import json
import shutil
import tracemalloc
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from test_lerobot_acceptance import (
    ALL,
    _col,
    _data,
    _eps,
    _find,
    _info,
    _one,
    _replace_feature,
    _set_col,
    _stats_json,
    _v21,
    _v30,
    _write_info,
    _write_jsonl,
    _write_stats_json,
)
from typer.testing import CliRunner

from dataset_tools.analysis.lerobot import inspect as inspector
from dataset_tools.analysis.lerobot import visual
from dataset_tools.analysis.lerobot.quality import SignalAudit, detect_action_spike
from dataset_tools.analysis.lerobot.visual import ImageColumns, VisualAudit
from dataset_tools.cli import app
from dataset_tools.common.findings import Findings, Severity
from dataset_tools.convert.lerobot.schema import InspectConfig, InspectProfile
from dataset_tools.lerobot import inspect_lerobot_dataset
from dataset_tools.report.lerobot import _display_findings

N, L = 12, 80


def _motion(n: int = N, length: int = L, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        steps = rng.normal(0, 0.01, (length, 2))
        kernel = np.ones(5) / 5
        smooth = np.stack([np.convolve(steps[:, c], kernel, "same") for c in range(2)], 1)
        out.append(rng.uniform(-0.5, 0.5, 2) + np.cumsum(smooth, axis=0))
    return np.array(out)


def _dataset(tmp_path: Path, action: np.ndarray, state: np.ndarray | None = None, **kw) -> Path:
    n, length, _ = action.shape
    root = _v30(tmp_path, lengths=[length] * n, **kw)
    _set_col(_eps(root), "tasks", pa.array([["pick up cube"]] * n))
    _set_col(_data(root), "task_index", pa.array([0] * (n * length), pa.int64()))
    _replace_feature(root, "action", action.reshape(n * length, -1))
    _replace_feature(root, "observation.state", (action if state is None else state).reshape(n * length, -1))
    return root


def _codes(report) -> set[str]:
    return {f.code for f in report.findings}


def test_clean_motion_dataset_passes(tmp_path):
    report = inspect_lerobot_dataset(_dataset(tmp_path, _motion()), ALL)
    assert report.findings == []
    assert set(report.not_checked) == {"limits", "gripper_chatter", "tracking_stall"}


def test_sampled_inspection_lists_skipped_checks(tmp_path):
    root = _v30(tmp_path, video_keys=["observation.images.top"])
    skipped = inspect_lerobot_dataset(root).not_checked
    assert {"media_decode", "dataset_calibration", "action_state_lag", "duplicate_episode"} <= set(skipped)


# ---------------------------------------------------------------- metadata


@pytest.mark.parametrize("text", ["test", "task1", "default_task", "123", "测试"])
def test_placeholder_task_text(tmp_path, text):
    root = _v21(tmp_path, tasks=[text])
    finding = _one(inspect_lerobot_dataset(root), "PLACEHOLDER_TASK_TEXT", Severity.WARN)
    assert finding.detail["tasks"] == [text]


@pytest.mark.parametrize(
    "splits", [{"train": "0:9"}, {"train": "abc"}, {"train": "0:2", "val": "1:3"}, ["0:3"]]
)
def test_invalid_splits(tmp_path, splits):
    root = _v30(tmp_path)
    info = _info(root)
    info["splits"] = splits
    _write_info(root, info)
    _one(inspect_lerobot_dataset(root), "SPLITS_INVALID", Severity.WARN)


def test_total_videos_and_feature_names(tmp_path):
    root = _v21(tmp_path, video_keys=["observation.images.top"])
    info = _info(root)
    info["total_videos"] = 99
    info["features"]["action"]["names"] = ["only_one"]
    info["features"]["observation.state"]["names"] = {"motors": ["a", "b"]}
    _write_info(root, info)
    report = inspect_lerobot_dataset(root)
    assert _one(report, "TOTAL_VIDEOS_MISMATCH", Severity.WARN).detail["actual"] == 3
    assert _one(report, "FEATURE_NAMES_MISMATCH", Severity.WARN).detail["features"] == ["action"]


@pytest.mark.parametrize("version", ["v21", "v30"])
def test_unreferenced_files(tmp_path, version):
    make = _v21 if version == "v21" else _v30
    root = make(tmp_path, video_keys=["observation.images.top"])
    data = next((root / "data").rglob("*.parquet"))
    video = next((root / "videos").rglob("*.mp4"))
    shutil.copy(data, data.with_name("extra.parquet"))
    shutil.copy(video, video.with_name("extra.mp4"))
    (root / "data" / ".hidden.parquet").write_bytes(b"")
    finding = _one(inspect_lerobot_dataset(root), "UNREFERENCED_FILES", Severity.WARN)
    assert finding.detail["count"] == 2


def test_extra_shard_rows(tmp_path):
    root = _v30(tmp_path)
    table = pq.read_table(_data(root))
    pq.write_table(pa.concat_tables([table, table.slice(0, 2)]), _data(root))
    finding = _one(inspect_lerobot_dataset(root), "DATA_SHARD_ROWS_MISMATCH", Severity.WARN)
    assert finding.detail["files"][0]["rows"] == finding.detail["files"][0]["expected"] + 2


def test_unreadable_shard_is_reported_by_default(tmp_path):
    root = _v30(tmp_path, lengths=[12] * 7)
    table = pq.read_table(_data(root))
    for i in range(7):
        pq.write_table(table.slice(i * 12, 12), _data(root).with_name(f"file-{i:03d}.parquet"))
    _set_col(_eps(root), "data/file_index", pa.array(range(7), pa.int64()))
    assert inspect_lerobot_dataset(root).findings == []
    _data(root).with_name("file-001.parquet").write_bytes(b"not a parquet")
    report = inspect_lerobot_dataset(root)
    assert 1 not in report.sampled_episode_indices
    finding = _one(report, "DATA_SHARD_UNREADABLE", Severity.FAIL)
    assert finding.detail["files"][0]["path"] == "data/chunk-000/file-001.parquet"


def test_quantile_checks(tmp_path):
    root = _v30(tmp_path)
    stats = _stats_json(root)
    stats["action"]["q01"] = stats["action"]["max"]
    stats["action"]["q99"] = stats["action"]["min"]
    _write_stats_json(root, stats)
    finding = _one(inspect_lerobot_dataset(root, ALL), "STATS_QUANTILE_INVALID", Severity.WARN)
    assert finding.detail["source"] == "meta/stats.json"

    root = _v30(tmp_path, "ep")
    values = np.array(_col(_data(root), "action"))
    parts = np.split(values, np.cumsum(_col(_eps(root), "length"))[:-1])
    good = [np.percentile(p, 50, axis=0).tolist() for p in parts]
    _set_col(_eps(root), "stats/action/q50", pa.array(good))
    assert inspect_lerobot_dataset(root, ALL).findings == []
    good[0] = parts[0].max(axis=0).tolist()
    _set_col(_eps(root), "stats/action/q50", pa.array(good))
    finding = _one(inspect_lerobot_dataset(root), "STATS_QUANTILE_MISMATCH", Severity.WARN)
    assert finding.detail["episode_index"] == 0


# ---------------------------------------------------------------- signals


def test_action_state_lag(tmp_path):
    action = _motion()
    state = action.copy()
    state[3, 6:] = action[3, :-6]
    state[3, :6] = action[3, 0]
    finding = _one(inspect_lerobot_dataset(_dataset(tmp_path, action, state), ALL),
                   "ACTION_STATE_LAG", Severity.WARN)
    assert [(e["episode_index"], e["lag_frames"]) for e in finding.detail["episodes"]] == [(3, 6)]


def test_lag_pairs_channels_by_name(tmp_path):
    action = np.concatenate([_motion(), _motion(seed=1)], axis=2)
    state = np.concatenate([np.roll(action, 6, axis=1), _motion(seed=2)], axis=2)
    root = _dataset(tmp_path, action, state)
    assert "action_state_lag" in inspect_lerobot_dataset(root).not_checked
    info = _info(root)
    info["features"]["action"]["names"] = [f"leader_j{i}" for i in range(4)]
    info["features"]["observation.state"]["names"] = [f"follower_j{i}" for i in range(6)]
    _write_info(root, info)
    finding = _one(inspect_lerobot_dataset(root), "ACTION_STATE_LAG", Severity.WARN)
    assert finding.detail["median_lag_frames"] == 6


def test_calibrated_glitch_and_clipping(tmp_path):
    action = _motion()
    action[2, 40, 0] += 0.3
    finding = _one(inspect_lerobot_dataset(_dataset(tmp_path, action), ALL),
                   "SIGNAL_GLITCH", Severity.WARN)
    assert finding.detail["episode_index"] == 2
    assert finding.detail["channels"] == [0]
    assert finding.detail["channel_names"] == ["0"]
    assert finding.detail["jump"] > finding.detail["abs_threshold"]
    assert finding.detail["jump"] > finding.detail["ratio_threshold"]
    assert finding.detail["jumps"] == [finding.detail["jump"]]

    action = _motion()
    ceiling = action[..., 1].max() + 0.1
    action[0, 10, 1] = action[1, 10, 1] = ceiling
    action[4, :50, 1] = ceiling
    finding = _one(inspect_lerobot_dataset(_dataset(tmp_path / "c", action), ALL),
                   "SIGNAL_CLIPPED", Severity.WARN)
    assert finding.detail == {"episode_index": 4, "channels": [1]}


def test_relative_low_motion(tmp_path):
    action = _motion()
    action[5] = action[5, 0] + (action[5] - action[5, 0]) * 0.02
    finding = _one(inspect_lerobot_dataset(_dataset(tmp_path, action), ALL),
                   "EPISODE_LOW_MOTION", Severity.WARN)
    assert finding.detail["episode_index"] == 5


def test_systematic_warnings_keep_per_episode_detail(tmp_path):
    action = _motion()
    for ep in range(N):
        action[ep, :, ep % 2] = 0.1
    report = inspect_lerobot_dataset(_dataset(tmp_path, action), ALL)
    found = [f for f in _find(report, "FEATURE_DEAD_CHANNEL") if f.detail["feature"] == "action"]
    assert [(f.detail["episode_index"], f.detail["channels"]) for f in found] == [
        (ep, [ep % 2]) for ep in range(N)
    ]
    shown = [m for f, m in _display_findings(report.findings, N) if f.code == "FEATURE_DEAD_CHANNEL"]
    assert len(shown) == 2
    assert all(m.startswith(f"{N}/{N} 条 episode") for m in shown)


def test_near_duplicate_episode(tmp_path):
    action = _motion()
    action[7] = action[1] + 1e-4
    report = inspect_lerobot_dataset(_dataset(tmp_path, action), ALL)
    assert _one(report, "NEAR_DUPLICATE_EPISODE", Severity.WARN).detail["pairs"] == [[1, 7]]
    assert "DUPLICATE_EPISODE" not in _codes(report)

    action[2:6] = action[1]
    report = inspect_lerobot_dataset(_dataset(tmp_path / "d", action), ALL)
    assert _one(report, "DUPLICATE_EPISODE", Severity.WARN).detail["groups"] == [[1, 2, 3, 4, 5]]
    assert _one(report, "NEAR_DUPLICATE_EPISODE", Severity.WARN).detail["pairs"] == [[1, 7]]


def test_near_duplicate_memory_is_bounded():
    mat = _motion(1)[0]
    stats = {"action": {"min": mat.min(axis=0), "max": mat.max(axis=0)}}
    audit = SignalAudit(ALL, {"action": {}}, 10.0, {})
    findings = Findings()
    for ep in range(800):
        audit.observe(findings, ep, "t", {"action": mat}, stats)
    low, span = stats["action"]["min"], np.ptp(mat, axis=0)
    for dups in ([], [list(range(800))]):
        tracemalloc.start()
        audit._finish_near_duplicates(findings, audit.signals, low, span, dups)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 8 * 2**20
    assert not findings


def _stuck_action(kind: str, length: int = 80) -> np.ndarray:
    action = _motion(n=1, length=length)
    if kind == "constant":
        action[0, :, 0] = 0.25
    elif kind == "step":
        action[0, :, 0] = 0.25
        action[0, length // 2, 0] = 0.35
    elif kind == "hold":
        action[0, :, 0] = np.where(np.arange(length) < length // 2, 0.25, 0.35)
    elif kind == "noise":
        rng = np.random.default_rng(0)
        action[0, :, 0] = 0.25 + rng.uniform(-1e-4, 1e-4, length)
    else:
        action[0, :, 0] = 0.25 + np.arange(length) * 1e-7
    return action


@pytest.mark.parametrize("kind", ["drift", "step", "hold", "noise"])
def test_near_frozen_channel_is_flagged(tmp_path, kind):
    report = inspect_lerobot_dataset(_dataset(tmp_path, _stuck_action(kind)), ALL)
    finding = _one(report, "SIGNAL_NEAR_FROZEN", Severity.WARN)
    assert finding.detail["episode_index"] == 0
    assert finding.detail["feature"] == "action"
    assert finding.detail["channels"] == [0]
    assert finding.detail["near_zero_fraction"][0] >= 0.97


def _channels(report, code: str) -> list[tuple[int, list[int]]]:
    return [
        (f.detail["episode_index"], f.detail["channels"])
        for f in _find(report, code)
        if f.detail["feature"] == "action"
    ]


@pytest.mark.parametrize("n", [1, 3, N])
def test_constant_channel_is_only_reported_as_dead(tmp_path, n):
    action = _motion(n=n)
    action[..., 0] = 3.0
    report = inspect_lerobot_dataset(_dataset(tmp_path, action), ALL)
    assert _channels(report, "FEATURE_DEAD_CHANNEL") == [(ep, [0]) for ep in range(n)]
    assert "SIGNAL_NEAR_FROZEN" not in _codes(report)


@pytest.mark.parametrize("cfg", [ALL, InspectConfig()], ids=["all", "sampled"])
def test_channel_constant_in_one_episode_is_only_reported_as_dead(tmp_path, cfg):
    action = _motion(n=3)
    action[1] = _stuck_action("constant")[0]
    report = inspect_lerobot_dataset(_dataset(tmp_path, action), cfg)
    assert _channels(report, "FEATURE_DEAD_CHANNEL") == [(1, [0])]
    assert "SIGNAL_NEAR_FROZEN" not in _codes(report)


@pytest.mark.parametrize("kind", ["drift", "step", "hold"])
def test_single_near_frozen_episode_is_flagged(tmp_path, kind):
    action = _motion(n=3)
    action[1] = _stuck_action(kind)[0]
    report = inspect_lerobot_dataset(_dataset(tmp_path, action), ALL)
    assert _channels(report, "SIGNAL_NEAR_FROZEN") == [(1, [0])]
    assert "FEATURE_DEAD_CHANNEL" not in _codes(report)


def test_near_frozen_keeps_other_channels_beside_dead_ones(tmp_path):
    action = np.concatenate([_motion(n=3, seed=i) for i in range(6)], axis=2)
    action[..., :9] = 3.0  # more dead channels than one finding lists
    action[2, :, 10] = 0.5
    action[:, :, 11] = 0.25 + np.arange(L) * 1e-5
    report = inspect_lerobot_dataset(_dataset(tmp_path, action), ALL)
    assert _channels(report, "SIGNAL_NEAR_FROZEN") == [(ep, [11]) for ep in range(3)]


def test_globally_zero_signal_keeps_all_zero(tmp_path):
    report = inspect_lerobot_dataset(_dataset(tmp_path, np.zeros((3, L, 2)), _motion(n=3)), ALL)
    assert [f.detail["episode_index"] for f in _find(report, "SIGNAL_ALL_ZERO")] == [0, 1, 2]
    assert "SIGNAL_NEAR_FROZEN" not in _codes(report)


def test_all_zero_signal_is_reported(tmp_path):
    action = np.zeros((1, 80, 2))
    state = _motion(n=1, length=80)
    report = inspect_lerobot_dataset(_dataset(tmp_path, action, state), ALL)
    finding = _one(report, "SIGNAL_ALL_ZERO", Severity.WARN)
    assert finding.detail == {"episode_index": 0, "feature": "action"}
    assert "SIGNAL_NEAR_FROZEN" not in {
        f.code for f in report.findings if f.detail.get("feature") == "action"
    }


def test_normal_signals_are_not_near_frozen_or_all_zero(tmp_path):
    report = inspect_lerobot_dataset(_dataset(tmp_path, _motion()), ALL)
    assert "SIGNAL_NEAR_FROZEN" not in _codes(report)
    assert "SIGNAL_ALL_ZERO" not in _codes(report)
    assert detect_action_spike(_motion(n=1)[0], names=["motor_0", "motor_1"]) is None


def test_short_episode_is_not_near_frozen(tmp_path):
    report = inspect_lerobot_dataset(_dataset(tmp_path, _stuck_action("drift", 12)), ALL)
    assert "SIGNAL_NEAR_FROZEN" not in _codes(report)


def test_dual_threshold_spike_detects_channel_jump():
    mat = _motion(n=1, length=40)[0]
    mat[20, 0] += 80.0
    hit = detect_action_spike(mat, names=["joint_0", "joint_1"])
    assert hit is not None
    assert hit["channels"] == [0]
    assert hit["channel_names"] == ["joint_0"]
    assert hit["jump"] > hit["abs_threshold"]
    assert hit["jump"] > hit["ratio_threshold"]
    assert hit["max_step"] >= hit["jump"]
    assert hit["abs_threshold"] == 1.0


def test_flat_channel_isolated_spike_is_flagged():
    mat = np.column_stack([np.full(40, 0.3), np.linspace(0, 1, 40)])
    mat[20, 0] = 80.0
    hit = detect_action_spike(mat, names=["joint_0", "joint_1"])
    assert hit is not None
    assert hit["channels"] == [0]
    assert hit["typical_step"] == 0.0
    assert hit["jump"] > hit["abs_threshold"]
    assert hit["ratio_threshold"] == 0.0


def test_dual_threshold_spike_ignores_smooth_pixels_gripper_and_holds():
    frames = 60
    pixels = np.column_stack([
        200 + np.linspace(0, 80, frames),
        300 + 12 * np.sin(np.linspace(0, 6, frames)),
    ])
    assert detect_action_spike(pixels) is None

    gripper = np.column_stack([
        np.linspace(0, 1, frames),
        np.where(np.arange(frames) < 30, 0.0, 1.0),
    ])
    assert detect_action_spike(gripper, names=["joint", "gripper"]) is None

    assert detect_action_spike(np.where(np.arange(frames) < 30, -1.0, 1.0)) is None
    assert detect_action_spike(np.where(np.arange(frames) < 30, 0.0, 80.0)) is not None

    held = np.repeat(np.linspace(100, 160, 20), 4)
    held = np.column_stack([held, held + 8])
    assert detect_action_spike(held) is None


def test_profile_checks(tmp_path):
    action = _motion()
    state = action.copy()
    action[0, :, 0] = np.where((np.arange(L) // 2) % 2, 1.0, 0.0)
    state[0, :, 0] = action[0, :, 0]
    action[1, :, 1] = np.clip(np.linspace(-1, 2, L), 0, 1)
    state[1, :, 1] = 0.0
    root = _dataset(tmp_path, action, state)
    profile = InspectProfile(
        limits={"action": {"min": -10, "max": [0.9, 10], "max_delta": 0.5}},
        gripper_dims=[0],
        tracking_pairs=[(1, 1)],
    )
    report = inspect_lerobot_dataset(root, InspectConfig(check_all_episodes=True, profile=profile))
    assert _one(report, "FEATURE_OUT_OF_RANGE", Severity.WARN).detail["channels"] == [0]
    assert _one(report, "FEATURE_DISCONTINUITY", Severity.WARN).detail["episode_index"] == 0
    assert _one(report, "GRIPPER_CHATTER", Severity.WARN).detail["episode_index"] == 0
    assert _one(report, "TRACKING_STALL", Severity.WARN).detail["episode_index"] == 1

    bad = InspectProfile(limits={"action": {"max": [1, 2, 3]}, "nope": {"min": 0}}, gripper_dims=[9])
    report = inspect_lerobot_dataset(root, InspectConfig(profile=bad))
    keys = {f.detail["key"] for f in _find(report, "INSPECT_PROFILE_INVALID")}
    assert keys == {"limits.action", "limits.nope", "gripper_dims"}
    assert {"limits.action", "limits.nope", "gripper_chatter"} <= set(report.not_checked)


def test_unusable_profile_entries_are_reported(tmp_path):
    cam = "observation.images.top"
    root = _v30(tmp_path, lengths=[6, 6, 6], video_keys=[cam])
    profile = InspectProfile(limits={cam: {"max": 1}}, tracking_pairs=[(0, 0)])
    report = inspect_lerobot_dataset(root, InspectConfig(profile=profile))
    finding = _one(report, "INSPECT_PROFILE_INVALID", Severity.WARN)
    assert finding.detail["key"] == f"limits.{cam}"
    assert {f"limits.{cam}", "tracking_stall"} <= set(report.not_checked)


@pytest.mark.parametrize(
    "limit", [{"min": 1, "max": -1}, {"min": [0, 2], "max": 1}, {"max_delta": -1}]
)
def test_contradictory_limits_are_rejected(tmp_path, limit):
    root = _v30(tmp_path)
    report = inspect_lerobot_dataset(root, InspectConfig(profile={"limits": {"action": limit}}))
    assert _codes(report) == {"INSPECT_PROFILE_INVALID"}
    assert "limits.action" in report.not_checked


# ---------------------------------------------------------------- media


def _scene(kind: str, i: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:48, 0:64]
    base = (xx * 2 + yy) if kind == "a" else (200 - yy * 3 + xx // 4)
    img = base.astype(np.float64) + rng.normal(0, 12, base.shape)
    img[10:20, (i * 2) % 50:(i * 2) % 50 + 10] = 255
    return np.clip(img, 0, 255).astype(np.uint8)


def _frames(kind: str, length: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if kind == "black":
        return [np.zeros((48, 64), np.uint8)] * length
    if kind == "frozen":
        return [_scene("a", 0, rng)] * length
    if kind == "blur":
        return [np.full((48, 64), 100 + i % 20, np.uint8) for i in range(length)]
    return [_scene(kind, i, rng) for i in range(length)]


def _write_video(path: Path, frames: list[np.ndarray], stamps: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=10)
        ctx = stream.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = 64, 48, "yuv420p"
        ctx.options = {"crf": "12", "preset": "ultrafast", "g": "10", "keyint_min": "10", "bf": "0", "sc_threshold": "0"}
        stream.time_base = Fraction(1, 10000)
        for i, gray in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(np.repeat(gray[..., None], 3, 2), format="rgb24")
            frame.pts = (stamps[i] if stamps else i) * 1000
            frame.time_base = stream.time_base
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _video_dataset(tmp_path: Path, kinds: dict[str, list[str]]) -> Path:
    n = len(next(iter(kinds.values())))
    root = _dataset(tmp_path, _motion(n, 30), video_keys=list(kinds))
    for cam, seq in kinds.items():
        frames = [f for e, kind in enumerate(seq) for f in _frames(kind, 30, e)]
        _write_video(root / "videos" / cam / "chunk-000" / "file-000.mp4", frames)
    return root


DECODE = InspectConfig(check_all_episodes=True, decode_media=True)


def test_media_decode_is_opt_in_and_flags_defects(tmp_path):
    seq = ["a"] * 10
    seq[1], seq[4], seq[7] = "black", "frozen", "blur"
    root = _video_dataset(tmp_path, {"observation.images.top": seq})
    assert not any(c.startswith("VIDEO_") for c in _codes(inspect_lerobot_dataset(root, ALL)))
    report = inspect_lerobot_dataset(root, DECODE)
    assert _one(report, "VIDEO_BLACK", Severity.WARN).detail["episode_index"] == 1
    assert _one(report, "VIDEO_FROZEN", Severity.WARN).detail["episode_index"] == 4
    assert _one(report, "VIDEO_BLUR", Severity.WARN).detail["episode_index"] == 7
    assert "media_decode" not in report.not_checked


def test_decode_runs_without_video_timestamps(tmp_path, monkeypatch):
    root = _video_dataset(tmp_path, {"observation.images.top": ["a", "black", "a"]})
    probe = inspector.probe_video
    monkeypatch.setattr(
        inspector, "probe_video", lambda path, **kw: replace(probe(path, **kw), display_timestamps=None)
    )
    report = inspect_lerobot_dataset(root, DECODE)
    assert _one(report, "VIDEO_BLACK", Severity.WARN).detail["episode_index"] == 1
    assert "video_timing" in report.not_checked
    assert "media_decode" not in report.not_checked


def test_decode_without_timestamps_follows_frame_times_once(tmp_path, monkeypatch):
    cam = "observation.images.top"
    root = _video_dataset(tmp_path, {cam: ["a", "black", "b"]})
    path = root / "videos" / cam / "chunk-000" / "file-000.mp4"
    frames = [f for e, kind in enumerate(["a", "black", "b"]) for f in _frames(kind, 30, e)]
    _write_video(path, frames, [i + 1 for i in range(90)])

    seen: dict[int, tuple[list[int], list[np.ndarray]]] = {}
    observe = VisualAudit.observe

    def capture(self, findings, ep, camera, indices, samples, motion):
        seen[ep] = (list(indices), samples)
        observe(self, findings, ep, camera, indices, samples, motion)

    monkeypatch.setattr(VisualAudit, "observe", capture)
    inspect_lerobot_dataset(root, DECODE)
    expected = dict(seen)
    seen.clear()

    probe = inspector.probe_video
    monkeypatch.setattr(
        inspector, "probe_video", lambda p, **kw: replace(probe(p, **kw), display_timestamps=None)
    )
    inspect_lerobot_dataset(root, DECODE)
    assert seen.keys() == expected.keys() == {0, 1, 2}
    for ep, (idx, samples) in expected.items():
        assert seen[ep][0] == idx
        assert all(np.array_equal(a, b) for a, b in zip(seen[ep][1], samples, strict=True))
    assert all(s.mean() > 8 for s in seen[0][1])
    assert seen[1][1][-1].mean() < 8


def test_interleaved_shards_without_timestamps_decode_once(tmp_path, monkeypatch):
    cam = "observation.images.top"
    root = _video_dataset(tmp_path, {cam: ["a", "black", "b", "a", "black", "b"]})
    folder = root / "videos" / cam / "chunk-000"
    for shard, kinds in enumerate((["a", "b", "black"], ["black", "a", "b"])):
        frames = [f for e, kind in enumerate(kinds) for f in _frames(kind, 30, e)]
        _write_video(folder / f"file-{shard:03d}.mp4", frames)
    _set_col(_eps(root), f"videos/{cam}/file_index", pa.array([0, 1] * 3, pa.int64()))
    starts = [3.0 * (i // 2) for i in range(6)]
    _set_col(_eps(root), f"videos/{cam}/from_timestamp", pa.array(starts))
    _set_col(_eps(root), f"videos/{cam}/to_timestamp", pa.array([s + 3.0 for s in starts]))

    probe = inspector.probe_video
    monkeypatch.setattr(
        inspector, "probe_video", lambda p, **kw: replace(probe(p, **kw), display_timestamps=None)
    )
    opens = []
    original = av.open

    def counted(file, *a, **kw):
        opens.append(Path(file).name)
        return original(file, *a, **kw)

    monkeypatch.setattr(av, "open", counted)
    report = inspect_lerobot_dataset(root, DECODE)
    # Each shard is opened once for probing and once for decoding.
    assert sorted(opens) == ["file-000.mp4"] * 2 + ["file-001.mp4"] * 2
    assert [f.detail["episode_index"] for f in _find(report, "VIDEO_BLACK")] == [1, 4]


@pytest.mark.parametrize("alias", ["string", "symlink"])
def test_fallback_decode_groups_by_resolved_video(tmp_path, monkeypatch, alias):
    cam = "observation.images.top"
    root = _video_dataset(tmp_path, {cam: ["a", "black"] * 3})
    column = f"videos/{cam}/file_index"
    if alias == "symlink":
        folder = root / "videos" / cam / "chunk-000"
        (folder / "file-001.mp4").symlink_to(folder / "file-000.mp4")
        _set_col(_eps(root), column, pa.array([0, 1] * 3, pa.int64()))
    else:
        load = inspector.load_v30_episode_records

        def mixed(path):
            records = load(path)
            for rec in records[1::2]:
                rec[column] = "0"
            return records

        monkeypatch.setattr(inspector, "load_v30_episode_records", mixed)
    probe = inspector.probe_video
    monkeypatch.setattr(
        inspector, "probe_video", lambda p, **kw: replace(probe(p, **kw), display_timestamps=None)
    )
    report = inspect_lerobot_dataset(root, DECODE)
    assert [f.detail["episode_index"] for f in _find(report, "VIDEO_BLACK")] == [1, 3, 5]
    assert "media_decode" not in report.not_checked


def test_fallback_decode_keeps_only_samples(tmp_path, monkeypatch):
    path = tmp_path / "long.mp4"
    _write_video(path, _frames("black", 300))
    prepared = []
    original = visual._prepare
    monkeypatch.setattr(visual, "_prepare", lambda g: prepared.append(1) or original(g))
    out = visual.decode_shard_samples(path, {0: (0.0, 30.0)}, 10.0, {0: 300})
    assert len(out[0][1]) == len(prepared) == 6


def test_still_scene_without_motion_is_not_frozen(tmp_path):
    root = _video_dataset(tmp_path, {"observation.images.top": ["frozen"] * 3})
    still = np.zeros((90, 2))
    _replace_feature(root, "action", still)
    assert "VIDEO_FROZEN" not in _codes(inspect_lerobot_dataset(root, DECODE))


def test_camera_swap_and_view_change(tmp_path):
    a, b = ["a"] * 12, ["b"] * 12
    a[5], b[5] = "b", "a"
    root = _video_dataset(tmp_path, {"observation.images.top": a, "observation.images.wrist": b})
    finding = _one(inspect_lerobot_dataset(root, DECODE), "CAMERA_SWAPPED", Severity.WARN)
    assert finding.detail["episodes"] == [5]

    root = _video_dataset(tmp_path / "m", {"observation.images.top": ["a"] * 6 + ["b"] * 6})
    finding = _one(inspect_lerobot_dataset(root, DECODE), "CAMERA_VIEW_CHANGED", Severity.WARN)
    assert finding.detail["episode_index"] == 6


def test_video_timing_gap(tmp_path):
    root = _v21(tmp_path, lengths=[12, 12, 12], video_keys=["observation.images.top"])
    path = root / "videos/chunk-000/observation.images.top/episode_000001.mp4"
    _write_video(path, _frames("a", 12), [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13])
    finding = _one(inspect_lerobot_dataset(root, ALL), "VIDEO_TIMING_MISMATCH", Severity.WARN)
    assert finding.detail["episode_index"] == 1
    assert finding.detail["gaps"] == 1


@pytest.mark.parametrize("shift", [1, -1])
def test_video_shifted_by_one_frame(tmp_path, shift):
    cam = "observation.images.top"
    root = _v30(tmp_path, video_keys=[cam])
    path = root / "videos" / cam / "chunk-000" / "file-000.mp4"
    _write_video(path, _frames("a", 42))
    assert inspect_lerobot_dataset(root, ALL).findings == []
    _write_video(path, _frames("a", 42), [i + shift for i in range(42)])
    finding = _one(inspect_lerobot_dataset(root, ALL), "VIDEO_TIMING_MISMATCH", Severity.WARN)
    assert finding.detail["frames"] == finding.detail["expected"] - 1
    key = "start_offset" if shift > 0 else "end_offset"
    assert finding.detail[key] == pytest.approx(0.1 * shift)


def _png(gray: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="PNG")
    return buf.getvalue()


def _add_images(root: Path, blobs: list[bytes]) -> None:
    info = _info(root)
    info["features"]["observation.image"] = {"dtype": "image", "shape": [48, 64, 1]}
    _write_info(root, info)
    typ = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    _set_col(_data(root), "observation.image", pa.array([{"bytes": b, "path": None} for b in blobs], typ))


def test_image_feature_checks(tmp_path):
    root = _dataset(tmp_path, _motion(3, 30))
    blobs = [_png(f) for e in range(3) for f in _frames("a", 30, e)]
    _add_images(root, blobs)
    assert inspect_lerobot_dataset(root, DECODE).findings == []

    _add_images(root, [*blobs[:29], _png(_frames("a", 1)[0][:32]), *blobs[30:]])
    finding = _one(inspect_lerobot_dataset(root, DECODE), "IMAGE_RESOLUTION_MISMATCH", Severity.WARN)
    assert (finding.detail["actual"], finding.detail["expected"]) == ([32, 64], [48, 64])

    blobs[30:60] = [b"broken"] * 30
    _add_images(root, blobs)
    finding = _one(inspect_lerobot_dataset(root, DECODE), "VIDEO_DECODE_ERROR", Severity.WARN)
    assert finding.detail["episode_index"] == 1

    pq.write_table(pq.read_table(_data(root)).drop(["observation.image"]), _data(root))
    finding = _one(inspect_lerobot_dataset(root), "IMAGE_COLUMN_MISSING", Severity.WARN)
    assert finding.detail["features"] == ["observation.image"]


def test_shared_image_row_group_is_read_once(tmp_path, monkeypatch):
    root = _dataset(tmp_path, _motion(6, 12))
    blob = _png(_frames("a", 1)[0])
    _add_images(root, [blob] * 72)
    reads = []
    original = pq.ParquetFile.read_row_group

    def counted(self, i, columns=None, **kw):
        reads.append((i, tuple(columns or ())))
        return original(self, i, columns=columns, **kw)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", counted)
    inspect_lerobot_dataset(root, DECODE)
    assert reads == [(0, ("observation.image",))]

    pq.write_table(pq.read_table(_data(root)), _data(root), row_group_size=10)
    images = ImageColumns()
    column = images.read(_data(root), "index", 8, 15)
    images.close()
    assert column.to_pylist() == list(range(8, 23))


def test_cli_decode_and_profile(tmp_path):
    root = _v21(tmp_path, video_keys=["observation.images.top"])
    profile = tmp_path / "profile.yaml"
    profile.write_text("limits:\n  action:\n    max: 0.1\n", encoding="utf-8")
    out = tmp_path / "report.json"
    runner = CliRunner()
    result = runner.invoke(app, ["lerobot", "inspect", str(root), "--decode", "-p", str(profile),
                                 "-o", str(out)])
    assert result.exit_code == 0, result.output
    report = json.loads(out.read_text(encoding="utf-8"))
    codes = {f["code"] for f in report["findings"]}
    assert {"FEATURE_OUT_OF_RANGE", "VIDEO_BLUR"} <= codes
    assert "media_decode" not in report["not_checked"]

    profile.write_text("unknown: 1\n", encoding="utf-8")
    assert runner.invoke(app, ["lerobot", "inspect", str(root), "-p", str(profile)]).exit_code != 0


def test_v21_episode_quantiles_are_checked(tmp_path):
    root = _v21(tmp_path)
    path = root / "meta/episodes_stats.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["stats"]["action"]["q50"] = [999.0, 999.0]
    _write_jsonl(path, rows)
    finding = _one(inspect_lerobot_dataset(root), "STATS_QUANTILE_INVALID", Severity.WARN)
    assert finding.detail["entries"][0]["entry"] == "episode 0:action"

    stats = rows[0]["stats"]["action"]
    del stats["q50"]
    stats["q10"], stats["q90"] = [0.0, 0.0, 0.0], stats["max"]
    _write_jsonl(path, rows)
    finding = _one(inspect_lerobot_dataset(root), "STATS_QUANTILE_INVALID", Severity.WARN)
    assert finding.detail["entries"][0]["reason"] == "分位数 shape 不一致"
    stats["q90"] = stats["q10"]
    _write_jsonl(path, rows)
    finding = _one(inspect_lerobot_dataset(root), "STATS_QUANTILE_INVALID", Severity.WARN)
    assert finding.detail["entries"][0]["reason"] == "分位数 shape 与 min/max 不一致"

    for key in ("q²", "q" + "9" * 5000):
        rows[0]["stats"]["action"] = {**stats, key: stats["max"]}
        _write_jsonl(path, rows)
        finding = _one(inspect_lerobot_dataset(root), "STATS_QUANTILE_INVALID", Severity.WARN)
        assert finding.detail["entries"][0]["reason"].startswith("分位数键名非法")
