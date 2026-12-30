"""End-to-end tests for LeRobot v2.1 <-> v3.0 conversion and v2.1/v3.0 inspection."""

from __future__ import annotations

import json
import re
import wave
from fractions import Fraction
from pathlib import Path

import av
import jsonlines
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from dataset_tools.cli import app
from dataset_tools.common.findings import Severity
from dataset_tools.convert.lerobot import convert_v3_to_v2 as convert_v3_mod
from dataset_tools.convert.lerobot.convert_v3_to_v2 import load_v30_episode_records, load_v30_tasks
from dataset_tools.convert.lerobot.video import (
    EpisodeVideoSpec,
    PacketMeta,
    _index_packets,
    _is_remux_safe,
    _remux_segments_linear,
    probe_video,
)
from dataset_tools.lerobot import (
    ConvertConfig,
    InspectConfig,
    VideoSplitMode,
    convert_lerobot_batch,
    convert_lerobot_dataset,
    inspect_lerobot_batch,
    inspect_lerobot_dataset,
)


def _write_colored_mp4(
    path: Path,
    episode_lengths: list[int],
    episode_colors_rgb: list[tuple[int, int, int]],
    *,
    width: int = 64,
    height: int = 48,
    fps: int = 10,
    vcodec: str = "libx264",
    gop_size: int = 1,
) -> None:
    """Write a concatenated MP4 where each episode has a distinct solid RGB color."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(vcodec, rate=fps)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps * 1000)
        if vcodec == "libx264":
            stream.codec_context.options = {
                "preset": "ultrafast",
                "crf": "18",
                "g": str(gop_size),
                "keyint_min": str(gop_size),
                "bf": "0",
                "sc_threshold": "0",
            }
        else:
            stream.codec_context.gop_size = gop_size

        idx = 0
        for length, rgb in zip(episode_lengths, episode_colors_rgb, strict=True):
            arr = np.zeros((height, width, 3), dtype=np.uint8)
            arr[:, :, 0] = rgb[0]
            arr[:, :, 1] = rgb[1]
            arr[:, :, 2] = rgb[2]
            for _ in range(length):
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                frame.pts = idx * 1000
                frame.time_base = stream.time_base
                for pkt in stream.encode(frame):
                    container.mux(pkt)
                idx += 1

        for pkt in stream.encode():
            container.mux(pkt)


def _read_first_frame_mean_rgb(path: Path) -> np.ndarray:
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            return rgb.mean(axis=(0, 1))
    raise RuntimeError(f"No frames decoded from {path}")


def _create_synthetic_v30_dataset(
    root: Path,
    *,
    episode_lengths: list[int] | None = None,
    fps: int = 10,
    gop_size: int = 1,
    vcodec: str = "libx264",
    include_stats: bool = True,
    video_keys: list[str] | None = None,
    chunks_size: int = 1000,
) -> Path:
    """Create a realistic synthetic LeRobot v3.0 dataset on disk."""
    from dataset_tools.convert.lerobot.video import canonical_codec_name

    lengths = episode_lengths or [10, 12, 10, 10, 10]
    vkeys = video_keys if video_keys is not None else ["observation.images.top", "observation.images.wrist"]
    width, height = 64, 48
    tasks_list = ["pick up cube", "place cube in bin"]

    root.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "images" / "readme.txt").write_text("ancillary", encoding="utf-8")

    # 1. meta/tasks.parquet (pandas index format used by LeRobot v3.0)
    tasks_df = pd.DataFrame({"task_index": [0, 1]}, index=pd.Index(tasks_list))
    tasks_df.to_parquet(root / "meta" / "tasks.parquet")

    # 2. Concatenated data parquet & episode metadata rows
    data_rows: list[dict] = []
    episode_rows: list[dict] = []
    global_idx = 0

    # Distinct colors per episode (R, G, B)
    palette = [
        (220, 30, 30),
        (30, 220, 30),
        (30, 30, 220),
        (220, 220, 30),
        (220, 30, 220),
        (30, 220, 220),
    ]
    colors = [palette[i % len(palette)] for i in range(len(lengths))]

    for ep_idx, ep_len in enumerate(lengths):
        task_idx = ep_idx % len(tasks_list)
        from_idx = global_idx
        to_idx = global_idx + ep_len
        ep_states: list[list[float]] = []
        ep_actions: list[list[float]] = []
        for fi in range(ep_len):
            state = [float(ep_idx) + float(fi) * 0.05, float(fi) * 0.1]
            action = [float(ep_idx) + 0.5 + float(fi) * 0.07, float(fi) * 0.2]
            ep_states.append(state)
            ep_actions.append(action)
            data_rows.append(
                {
                    "observation.state": state,
                    "action": action,
                    "episode_index": ep_idx,
                    "frame_index": fi,
                    "timestamp": float(fi) / float(fps),
                    "index": global_idx,
                    "task_index": task_idx,
                }
            )
            global_idx += 1

        ep_rec: dict = {
            "episode_index": ep_idx,
            "tasks": [tasks_list[task_idx]],
            "length": ep_len,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": from_idx,
            "dataset_to_index": to_idx,
        }
        from_ts = from_idx / float(fps)
        to_ts = to_idx / float(fps)
        for vk in vkeys:
            ep_rec[f"videos/{vk}/chunk_index"] = 0
            ep_rec[f"videos/{vk}/file_index"] = 0
            ep_rec[f"videos/{vk}/from_timestamp"] = from_ts
            ep_rec[f"videos/{vk}/to_timestamp"] = to_ts

        if include_stats:
            action_arr = np.asarray(ep_actions, dtype=np.float64)
            state_arr = np.asarray(ep_states, dtype=np.float64)
            ep_rec["stats/action/min"] = action_arr.min(axis=0).tolist()
            ep_rec["stats/action/max"] = action_arr.max(axis=0).tolist()
            ep_rec["stats/action/mean"] = action_arr.mean(axis=0).tolist()
            ep_rec["stats/action/std"] = action_arr.std(axis=0).tolist()
            ep_rec["stats/action/count"] = [ep_len]
            ep_rec["stats/observation.state/min"] = state_arr.min(axis=0).tolist()
            ep_rec["stats/observation.state/max"] = state_arr.max(axis=0).tolist()
            ep_rec["stats/observation.state/mean"] = state_arr.mean(axis=0).tolist()
            ep_rec["stats/observation.state/std"] = state_arr.std(axis=0).tolist()
            ep_rec["stats/observation.state/count"] = [ep_len]

        episode_rows.append(ep_rec)

    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(
                    [row["observation.state"] for row in data_rows],
                    type=pa.list_(pa.float32(), 2),
                ),
                "action": pa.array(
                    [row["action"] for row in data_rows], type=pa.list_(pa.float32(), 2)
                ),
                "episode_index": pa.array(
                    [row["episode_index"] for row in data_rows], type=pa.int64()
                ),
                "frame_index": pa.array(
                    [row["frame_index"] for row in data_rows], type=pa.int64()
                ),
                "timestamp": pa.array(
                    [row["timestamp"] for row in data_rows], type=pa.float32()
                ),
                "index": pa.array([row["index"] for row in data_rows], type=pa.int64()),
                "task_index": pa.array(
                    [row["task_index"] for row in data_rows], type=pa.int64()
                ),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(episode_rows),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )

    # 3. Concatenated videos per video_key
    for vk in vkeys:
        vid_path = root / "videos" / vk / "chunk-000" / "file-000.mp4"
        _write_colored_mp4(
            vid_path,
            lengths,
            colors,
            width=width,
            height=height,
            fps=fps,
            vcodec=vcodec,
            gop_size=gop_size,
        )

    # 4. meta/stats.json
    if data_rows:
        all_actions = np.asarray([row["action"] for row in data_rows], dtype=np.float64)
        all_states = np.asarray([row["observation.state"] for row in data_rows], dtype=np.float64)
        stats_json = {
            "action": {
                "min": all_actions.min(axis=0).tolist(),
                "max": all_actions.max(axis=0).tolist(),
                "mean": all_actions.mean(axis=0).tolist(),
                "std": all_actions.std(axis=0).tolist(),
                "count": [len(data_rows)],
            },
            "observation.state": {
                "min": all_states.min(axis=0).tolist(),
                "max": all_states.max(axis=0).tolist(),
                "mean": all_states.mean(axis=0).tolist(),
                "std": all_states.std(axis=0).tolist(),
                "count": [len(data_rows)],
            },
        }
    else:
        stats_json = {}
    (root / "meta" / "stats.json").write_text(json.dumps(stats_json, indent=2), encoding="utf-8")

    # 5. meta/info.json
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": [2], "fps": fps},
        "action": {"dtype": "float32", "shape": [2], "fps": fps},
        "episode_index": {"dtype": "int64", "shape": [1], "fps": fps},
        "frame_index": {"dtype": "int64", "shape": [1], "fps": fps},
        "timestamp": {"dtype": "float32", "shape": [1], "fps": fps},
        "index": {"dtype": "int64", "shape": [1], "fps": fps},
        "task_index": {"dtype": "int64", "shape": [1], "fps": fps},
    }
    for vk in vkeys:
        features[vk] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": float(fps),
                "video.height": height,
                "video.width": width,
                "video.channels": 3,
                "video.codec": canonical_codec_name(vcodec),
                "video.pix_fmt": "yuv420p",
                "has_audio": False,
            },
        }

    info = {
        "codebase_version": "v3.0",
        "robot_type": "so101",
        "total_episodes": len(lengths),
        "total_frames": sum(lengths),
        "total_tasks": len(tasks_list),
        "total_chunks": 1,
        "chunks_size": chunks_size,
        "fps": fps,
        "splits": {"train": f"0:{len(lengths)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        if vkeys
        else None,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
    return root


def test_convert_v30_to_v21_keyframe_aligned_auto_copy(tmp_path: Path) -> None:
    """When episodes align on keyframes (gop=1), auto mode performs fast lossless copy."""
    src = _create_synthetic_v30_dataset(tmp_path / "demo_ds", gop_size=1)
    dst = tmp_path / "demo_ds_out"

    report = convert_lerobot_dataset(src, dst, ConvertConfig(workers=2))

    assert report.overall_status == Severity.PASS
    assert report.source_version == "v3.0"
    assert report.target_version == "v2.1"
    assert report.total_episodes == 5
    assert report.total_frames == 52
    assert report.total_tasks == 2

    # Source remains untouched (non-destructive)
    src_info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    assert src_info["codebase_version"] == "v3.0"

    # Auto mode should have used lossless copy for all 5 episodes on both cameras
    assert len(report.video_stats) == 2
    for vs in report.video_stats:
        assert vs.episodes_total == 5
        assert vs.episodes_copied == 5
        assert vs.episodes_reencoded == 0

    # Check v2.1 meta/info.json fields
    dst_info = json.loads((dst / "meta" / "info.json").read_text(encoding="utf-8"))
    assert dst_info["codebase_version"] == "v2.1"
    assert dst_info["data_path"] == "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    assert (
        dst_info["video_path"]
        == "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    assert "data_files_size_in_mb" not in dst_info
    assert "video_files_size_in_mb" not in dst_info
    assert "fps" not in dst_info["features"]["action"]
    assert dst_info["total_videos"] == 10
    assert dst_info["total_chunks"] == 1

    # Check tasks.jsonl, episodes.jsonl, episodes_stats.jsonl, ancillary files
    with jsonlines.open(dst / "meta" / "tasks.jsonl") as r:
        tasks = list(r)
    assert tasks == [
        {"task_index": 0, "task": "pick up cube"},
        {"task_index": 1, "task": "place cube in bin"},
    ]
    with jsonlines.open(dst / "meta" / "episodes.jsonl") as r:
        eps = list(r)
    assert [e["length"] for e in eps] == [10, 12, 10, 10, 10]
    with jsonlines.open(dst / "meta" / "episodes_stats.jsonl") as r:
        ep_stats = list(r)
    assert len(ep_stats) == 5
    assert ep_stats[2]["stats"]["action"]["count"] == [10]
    assert (dst / "meta" / "stats.json").is_file()
    assert (dst / "images" / "readme.txt").read_text(encoding="utf-8") == "ancillary"

    # Verification defaulted to 3 sampled episodes: [0, 2, 4]
    assert report.verification is not None
    assert report.verification.sampled_episode_indices == [0, 2, 4]
    assert report.verification.checked_all_episodes is False

    # Full inspection (--all) also passes across every single episode
    full_inspect = inspect_lerobot_dataset(dst, InspectConfig(check_all_episodes=True))
    assert full_inspect.overall_status == Severity.PASS
    assert full_inspect.sampled_episode_indices == [0, 1, 2, 3, 4]
    assert full_inspect.checked_all_episodes is True


def test_convert_v30_to_v21_non_keyframe_gop_auto_reencode_exact_frames(tmp_path: Path) -> None:
    """Reproduces NVIDIA issue #828 (GOP=250): auto mode re-encodes with exact frame accuracy."""
    lengths = [10, 12, 10, 10]
    src = _create_synthetic_v30_dataset(
        tmp_path / "gop250_ds",
        episode_lengths=lengths,
        gop_size=250,
        video_keys=["observation.images.top"],
    )
    dst_auto = tmp_path / "gop250_v21_auto"

    report = convert_lerobot_dataset(
        src, dst_auto, ConvertConfig(video_mode=VideoSplitMode.AUTO, verify_all=True)
    )
    assert report.overall_status == Severity.PASS
    assert report.video_stats[0].episodes_reencoded >= 3

    # Verify EVERY episode has exact frame count AND starts on its own color (no early start!)
    expected_dominant_channel = [0, 1, 2]  # ep0=Red, ep1=Green, ep2=Blue
    for ep_idx, expected_len in enumerate(lengths):
        vid = (
            dst_auto
            / "videos"
            / "chunk-000"
            / "observation.images.top"
            / f"episode_{ep_idx:06d}.mp4"
        )
        vp = probe_video(vid)
        assert vp.frame_count == expected_len
        if ep_idx < 3:
            mean_rgb = _read_first_frame_mean_rgb(vid)
            dom = expected_dominant_channel[ep_idx]
            assert mean_rgb[dom] > 180, f"Episode {ep_idx} started early! mean_rgb={mean_rgb}"

    # Contrast: explicit COPY mode warns about keyframe snap-back
    dst_copy = tmp_path / "gop250_v21_copy"
    copy_report = convert_lerobot_dataset(
        src, dst_copy, ConvertConfig(video_mode=VideoSplitMode.COPY, verify=False)
    )
    assert any(f.code == "VIDEO_SPLIT_WARNING" for f in copy_report.findings)


def test_missing_stats_warn_and_strict_fail(tmp_path: Path) -> None:
    """Missing stats/* emits WARN by default, and fails cleanly under --strict."""
    src = _create_synthetic_v30_dataset(
        tmp_path / "no_stats_ds",
        episode_lengths=[6, 6],
        include_stats=False,
        video_keys=[],
    )

    # Default (non-strict): succeeds with WARN and writes empty stats
    dst_warn = tmp_path / "no_stats_out"
    rep = convert_lerobot_dataset(src, dst_warn, ConvertConfig(strict=False))
    assert rep.overall_status == Severity.WARN
    assert any(f.code == "EPISODE_STATS_MISSING" for f in rep.findings)
    with jsonlines.open(dst_warn / "meta" / "episodes_stats.jsonl") as r:
        stats_rows = list(r)
    assert all(row["stats"] == {} for row in stats_rows)

    # Strict mode: raises ValueError and leaves no partial output directory
    dst_strict = tmp_path / "no_stats_strict"
    with pytest.raises(ValueError, match="--strict"):
        convert_lerobot_dataset(src, dst_strict, ConvertConfig(strict=True))
    assert not dst_strict.exists()


def test_overwrite_guard(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "guard_ds", episode_lengths=[12, 12], video_keys=[]
    )
    dst = tmp_path / "guard_out"
    convert_lerobot_dataset(src, dst)

    with pytest.raises(FileExistsError):
        convert_lerobot_dataset(src, dst, ConvertConfig(overwrite=False))

    rep = convert_lerobot_dataset(src, dst, ConvertConfig(overwrite=True))
    assert rep.overall_status == Severity.PASS


def test_inspect_v30_and_corrupted_v21(tmp_path: Path) -> None:
    """Inspect supports both v3.0 and v2.1, and catches corrupted/missing files."""
    src = _create_synthetic_v30_dataset(
        tmp_path / "v3_ds", episode_lengths=[12, 12, 12, 12, 12], video_keys=["observation.images.top"]
    )
    v3_report = inspect_lerobot_dataset(src)
    assert v3_report.codebase_version == "v3.0"
    assert v3_report.overall_status == Severity.PASS
    assert v3_report.sampled_episode_indices == [0, 2, 4]

    dst = tmp_path / "v21_ds"
    convert_lerobot_dataset(src, dst, ConvertConfig(verify=False))

    # Delete episode 3's video file -> fast full existence scan catches it even when sampling [0,2,4]!
    ep3_vid = dst / "videos" / "chunk-000" / "observation.images.top" / "episode_000003.mp4"
    ep3_vid.unlink()

    bad_report = inspect_lerobot_dataset(dst)
    assert bad_report.overall_status == Severity.FAIL
    assert any(f.code == "VIDEO_FILE_MISSING" for f in bad_report.findings)


def test_batch_convert_and_sampled_vs_all_inspect(tmp_path: Path) -> None:
    """Batch convert converts all 5 datasets; batch inspect samples 3 by default and all with --all."""
    parent = tmp_path / "batch_v3"
    for i in range(5):
        _create_synthetic_v30_dataset(
            parent / f"ds_{i:02d}",
            episode_lengths=[12, 12, 12, 12],
            video_keys=["observation.images.top"],
        )

    out_root = tmp_path / "batch_v21"
    batch_conv = convert_lerobot_batch(parent, output_root=out_root)
    assert batch_conv.total_datasets == 5
    assert batch_conv.pass_count == 5
    assert batch_conv.fail_count == 0

    # Default batch inspect samples 3 datasets (0, 2, 4)
    batch_insp_sample = inspect_lerobot_batch(out_root)
    assert batch_insp_sample.discovered_datasets == 5
    assert batch_insp_sample.inspected_datasets == 3
    assert batch_insp_sample.checked_all_datasets is False
    assert batch_insp_sample.pass_count == 3

    # Full batch inspect checks all 5 datasets and all 4 episodes each
    report_json = tmp_path / "batch_inspect.json"
    batch_insp_all = inspect_lerobot_batch(
        out_root,
        config=InspectConfig(check_all_datasets=True, check_all_episodes=True),
        output_json=report_json,
    )
    assert batch_insp_all.inspected_datasets == 5
    assert batch_insp_all.checked_all_datasets is True
    assert all(r.checked_all_episodes for r in batch_insp_all.reports)
    assert report_json.is_file()
    loaded = json.loads(report_json.read_text(encoding="utf-8"))
    assert loaded["inspected_datasets"] == 5


def test_cli_lerobot_convert_and_inspect(tmp_path: Path) -> None:
    runner = CliRunner()
    src = _create_synthetic_v30_dataset(
        tmp_path / "cli_v3", episode_lengths=[12, 12, 12, 12], video_keys=["observation.images.top"]
    )
    dst = tmp_path / "cli_v21"
    out_json = tmp_path / "inspect.json"

    res_conv = runner.invoke(app, ["lerobot", "convert", str(src), "-o", str(dst), "--strict"])
    assert res_conv.exit_code == 0, res_conv.output
    assert (dst / "meta" / "episodes.jsonl").is_file()

    res_insp = runner.invoke(
        app, ["lerobot", "inspect", str(dst), "--all", "-o", str(out_json), "--strict"]
    )
    assert res_insp.exit_code == 0, res_insp.output
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["codebase_version"] == "v2.1"
    assert payload["checked_all_episodes"] is True
    assert payload["overall_status"] == "PASS"


def test_av1_libdav1d_lossless_remux_and_codec_normalization(tmp_path: Path) -> None:
    """AV1 videos (decoded by libdav1d) remux losslessly with opaque=True and canonicalize to av1."""
    src = _create_synthetic_v30_dataset(
        tmp_path / "av1_v3",
        episode_lengths=[12, 12, 12],
        gop_size=1,
        vcodec="libsvtav1",
        video_keys=["observation.images.top"],
    )
    dst = tmp_path / "av1_v21"
    report = convert_lerobot_dataset(src, dst, ConvertConfig(verify_all=True))

    assert report.overall_status == Severity.PASS
    assert report.video_stats[0].output_codecs == ["av1"]
    assert report.video_stats[0].episodes_copied == 3
    assert report.video_stats[0].episodes_reencoded == 0
    assert report.verification is not None
    assert report.verification.overall_status == Severity.PASS


def test_output_path_overlap_guard(tmp_path: Path) -> None:
    """Reject output directories that equal, contain, or reside inside source_dir."""
    src = _create_synthetic_v30_dataset(
        tmp_path / "parent" / "src_ds", episode_lengths=[4, 4], video_keys=[]
    )
    cfg = ConvertConfig(overwrite=True)

    for bad_dst in (src, src.parent, src / "nested_out"):
        with pytest.raises(ValueError, match="non-destructive"):
            convert_lerobot_dataset(src, bad_dst, cfg)

    # Source dataset must remain completely intact
    assert (src / "meta" / "info.json").is_file()


def test_v30_omitted_video_path_populates_v21_template(tmp_path: Path) -> None:
    """If v3.0 info.json omits video_path but has video features, v2.1 info.json sets template."""
    src = _create_synthetic_v30_dataset(
        tmp_path / "no_vpath_v3",
        episode_lengths=[12, 12],
        video_keys=["observation.images.top"],
    )
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["video_path"] = None
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    dst = tmp_path / "no_vpath_v21"
    report = convert_lerobot_dataset(src, dst, ConvertConfig(verify_all=True))
    assert report.overall_status == Severity.PASS
    dst_info = json.loads((dst / "meta" / "info.json").read_text(encoding="utf-8"))
    assert (
        dst_info["video_path"]
        == "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )


def test_inspect_v21_malformed_jsonl_and_bad_template_returns_fail(tmp_path: Path) -> None:
    """Malformed JSONL and invalid path templates yield structured FAIL reports without crashing."""
    src = _create_synthetic_v30_dataset(
        tmp_path / "ok_v3", episode_lengths=[5, 5], video_keys=[]
    )
    dst = tmp_path / "bad_v21"
    convert_lerobot_dataset(src, dst, ConvertConfig(verify=False))

    # Corrupt data_path template with unknown placeholder + corrupt tasks.jsonl
    info_path = dst / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["data_path"] = "data/{bad_placeholder}/episode_{episode_index:06d}.parquet"
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    (dst / "meta" / "tasks.jsonl").write_text("{not-valid-json\n", encoding="utf-8")

    rep1 = inspect_lerobot_dataset(dst)
    assert rep1.overall_status == Severity.FAIL
    codes1 = {f.code for f in rep1.findings}
    assert "V21_INVALID_DATA_PATH_TEMPLATE" in codes1
    assert "TASKS_FILE_INVALID" in codes1

    # Also corrupt episodes.jsonl
    (dst / "meta" / "episodes.jsonl").write_text("corrupted line\n", encoding="utf-8")
    rep2 = inspect_lerobot_dataset(dst)
    assert rep2.overall_status == Severity.FAIL
    assert any(f.code == "EPISODES_FILE_INVALID" for f in rep2.findings)


def _v21_from_synthetic_v30(tmp_path: Path, name: str, **kwargs) -> tuple[Path, Path]:
    src_v3 = _create_synthetic_v30_dataset(tmp_path / f"{name}_v3", **kwargs)
    dst_v21 = tmp_path / f"{name}_v21"
    convert_lerobot_dataset(src_v3, dst_v21, ConvertConfig(verify=False))
    return src_v3, dst_v21


def test_roundtrip_v30_to_v21_to_v30(tmp_path: Path) -> None:
    src_v3, dst_v21 = _v21_from_synthetic_v30(
        tmp_path,
        "roundtrip",
        episode_lengths=[12, 14, 16],
        video_keys=["observation.images.top"],
        gop_size=1,
    )
    dst_v3 = tmp_path / "roundtrip_back_v3"
    report = convert_lerobot_dataset(
        dst_v21, dst_v3, ConvertConfig(to_version="v3.0", verify_all=True)
    )
    assert report.overall_status == Severity.PASS
    assert report.source_version == "v2.1"
    assert report.target_version == "v3.0"
    assert report.total_episodes == 3
    assert report.total_frames == 42

    inspect = inspect_lerobot_dataset(dst_v3, InspectConfig(check_all_episodes=True))
    assert inspect.overall_status == Severity.PASS
    assert inspect.codebase_version == "v3.0"
    assert inspect.total_episodes == 3
    assert inspect.total_frames == 42
    assert inspect.total_tasks == 2

    info = json.loads((dst_v3 / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v3.0"
    assert info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    assert info["video_path"] == "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    assert info["data_files_size_in_mb"] == 100
    assert info["video_files_size_in_mb"] == 500
    assert info["features"]["action"]["fps"] == 10

    tasks = load_v30_tasks(dst_v3)
    assert tasks == [(0, "pick up cube"), (1, "place cube in bin")]
    tasks_df = pd.read_parquet(dst_v3 / "meta" / "tasks.parquet")
    assert list(tasks_df.index) == ["pick up cube", "place cube in bin"]
    assert list(tasks_df.columns) == ["task_index"]
    assert int(tasks_df.loc["pick up cube", "task_index"]) == 0
    assert int(tasks_df.loc["place cube in bin", "task_index"]) == 1
    records = load_v30_episode_records(dst_v3)
    assert [r["length"] for r in records] == [12, 14, 16]
    running = 0
    fps = 10.0
    frames_before = 0
    for rec in records:
        assert rec["dataset_from_index"] == running
        running += int(rec["length"])
        assert rec["dataset_to_index"] == running
        from_ts = float(rec["videos/observation.images.top/from_timestamp"])
        to_ts = float(rec["videos/observation.images.top/to_timestamp"])
        assert from_ts == frames_before / fps
        assert to_ts == (frames_before + int(rec["length"])) / fps
        frames_before += int(rec["length"])

    vid = dst_v3 / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    assert vid.is_file()
    assert probe_video(vid).frame_count == 42
    assert (dst_v3 / "data" / "chunk-000" / "file-000.parquet").is_file()
    assert (dst_v3 / "meta" / "stats.json").is_file()
    src_info = json.loads((src_v3 / "meta" / "info.json").read_text(encoding="utf-8"))
    assert src_info["codebase_version"] == "v3.0"


def test_convert_v21_to_v30_explicit_and_auto(tmp_path: Path) -> None:
    _, dst_v21 = _v21_from_synthetic_v30(
        tmp_path,
        "direct",
        episode_lengths=[12, 12],
        video_keys=["observation.images.top"],
    )

    explicit = tmp_path / "direct_explicit_v3"
    rep_explicit = convert_lerobot_dataset(
        dst_v21, explicit, ConvertConfig(to_version="v3.0", verify_all=True)
    )
    assert rep_explicit.overall_status == Severity.PASS
    assert rep_explicit.target_version == "v3.0"
    assert inspect_lerobot_dataset(explicit, InspectConfig(check_all_episodes=True)).overall_status == (
        Severity.PASS
    )

    auto_out = tmp_path / "direct_auto_v3"
    rep_auto = convert_lerobot_dataset(dst_v21, auto_out, ConvertConfig(verify_all=True))
    assert rep_auto.overall_status == Severity.PASS
    assert rep_auto.source_version == "v2.1"
    assert rep_auto.target_version == "v3.0"


def test_roundtrip_preserves_frame_counts_and_colors(tmp_path: Path) -> None:
    lengths = [6, 7, 5]
    src_v3, dst_v21 = _v21_from_synthetic_v30(
        tmp_path,
        "colors",
        episode_lengths=lengths,
        video_keys=["observation.images.top"],
        gop_size=1,
    )
    dst_v3 = tmp_path / "colors_back_v3"
    convert_lerobot_dataset(dst_v21, dst_v3, ConvertConfig(to_version="v3.0", verify_all=True))
    records = load_v30_episode_records(dst_v3)
    fps = 10.0
    for rec, expected_len in zip(records, lengths, strict=True):
        from_ts = float(rec["videos/observation.images.top/from_timestamp"])
        to_ts = float(rec["videos/observation.images.top/to_timestamp"])
        assert abs(round((to_ts - from_ts) * fps) - expected_len) <= 1

    back_v21 = tmp_path / "colors_back_v21"
    convert_lerobot_dataset(dst_v3, back_v21, ConvertConfig(verify_all=True))
    expected_dominant_channel = [0, 1, 2]
    for ep_idx, expected_len in enumerate(lengths):
        vid = (
            back_v21
            / "videos"
            / "chunk-000"
            / "observation.images.top"
            / f"episode_{ep_idx:06d}.mp4"
        )
        assert probe_video(vid).frame_count == expected_len
        mean_rgb = _read_first_frame_mean_rgb(vid)
        assert mean_rgb[expected_dominant_channel[ep_idx]] > 180
        orig = (
            dst_v21
            / "videos"
            / "chunk-000"
            / "observation.images.top"
            / f"episode_{ep_idx:06d}.mp4"
        )
        assert probe_video(orig).frame_count == expected_len
    assert src_v3.is_dir()


def test_cli_convert_v21_to_v30(tmp_path: Path) -> None:
    _, dst_v21 = _v21_from_synthetic_v30(
        tmp_path,
        "cli_v21",
        episode_lengths=[4, 4, 4],
        video_keys=["observation.images.top"],
    )
    dst_v3 = tmp_path / "cli_v30"
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["lerobot", "convert", str(dst_v21), "-o", str(dst_v3), "--to-version", "v3.0", "--strict"],
    )
    assert res.exit_code == 0, res.output
    info = json.loads((dst_v3 / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v3.0"
    assert (dst_v3 / "meta" / "tasks.parquet").is_file()
    assert (dst_v3 / "meta" / "episodes" / "chunk-000" / "file-000.parquet").is_file()


def test_same_version_conversion_rejected(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "same_v3", episode_lengths=[4, 4], video_keys=[]
    )
    with pytest.raises(ValueError, match="Same-version"):
        convert_lerobot_dataset(src, tmp_path / "same_out", ConvertConfig(to_version="v3.0"))


def test_v21_to_v30_shard_rollover_keeps_boundary_episode_on_new_file(tmp_path: Path) -> None:
    """Size-limit rollover must assign the boundary episode to the new shard."""
    _, dst_v21 = _v21_from_synthetic_v30(
        tmp_path,
        "shard",
        episode_lengths=[12, 14, 16, 18],
        video_keys=["observation.images.top"],
        gop_size=1,
    )
    def _uncompressed_mb(path: Path) -> float:
        metadata = pq.read_metadata(path)
        total = 0
        for row_group in range(metadata.num_row_groups):
            group = metadata.row_group(row_group)
            for column in range(group.num_columns):
                total += group.column(column).total_uncompressed_size
        return total / (1024 * 1024)

    data_sizes = [
        _uncompressed_mb(dst_v21 / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        for i in range(4)
    ]
    video_sizes = [
        (
            dst_v21 / "videos" / "chunk-000" / "observation.images.top" / f"episode_{i:06d}.mp4"
        ).stat().st_size
        / (1024 * 1024)
        for i in range(4)
    ]
    data_limit = (data_sizes[0] + data_sizes[1] + data_sizes[2]) * 0.99
    video_limit = (video_sizes[0] + video_sizes[1] + video_sizes[2]) * 0.99
    assert data_sizes[0] + data_sizes[1] < data_limit
    assert video_sizes[0] + video_sizes[1] < video_limit

    info_path = dst_v21 / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["data_files_size_in_mb"] = data_limit
    info["video_files_size_in_mb"] = video_limit
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    dst_v3 = tmp_path / "shard_back_v3"
    report = convert_lerobot_dataset(
        dst_v21, dst_v3, ConvertConfig(to_version="v3.0", verify_all=True)
    )
    assert report.overall_status == Severity.PASS

    records = load_v30_episode_records(dst_v3)
    assert [int(rec["data/file_index"]) for rec in records] == [0, 0, 1, 1]
    assert [int(rec["videos/observation.images.top/file_index"]) for rec in records] == [0, 0, 1, 1]
    assert float(records[2]["videos/observation.images.top/from_timestamp"]) == 0.0

    table0 = pq.read_table(dst_v3 / "data" / "chunk-000" / "file-000.parquet")
    table1 = pq.read_table(dst_v3 / "data" / "chunk-000" / "file-001.parquet")
    assert set(table0.column("episode_index").to_pylist()) == {0, 1}
    assert set(table1.column("episode_index").to_pylist()) == {2, 3}
    assert inspect_lerobot_dataset(dst_v3, InspectConfig(check_all_episodes=True)).overall_status == (
        Severity.PASS
    )


def test_v30_to_v21_aligned_split_closes_writer_per_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "many_eps_v3",
        episode_lengths=[2] * 40,
        video_keys=[],
    )
    source_table = pq.read_table(src / "data" / "chunk-000" / "file-000.parquet")
    dst = tmp_path / "many_eps_v21"

    real_writer = pq.ParquetWriter
    state = {"open": 0, "peak": 0}

    class TrackingWriter:
        def __init__(self, *args, **kwargs):
            state["open"] += 1
            state["peak"] = max(state["peak"], state["open"])
            self._inner = real_writer(*args, **kwargs)
            self._closed = False

        def write_batch(self, *args, **kwargs):
            return self._inner.write_batch(*args, **kwargs)

        def write_table(self, *args, **kwargs):
            return self._inner.write_table(*args, **kwargs)

        def close(self):
            if not self._closed:
                state["open"] -= 1
                self._closed = True
            return self._inner.close()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(convert_v3_mod.pq, "ParquetWriter", TrackingWriter)
    report = convert_lerobot_dataset(src, dst, ConvertConfig(to_version="v2.1", verify=False))
    assert report.overall_status != Severity.FAIL
    assert state["peak"] <= 1
    assert state["open"] == 0

    records = load_v30_episode_records(src)
    for rec in records:
        ep = int(rec["episode_index"])
        start = int(rec["dataset_from_index"])
        stop = int(rec["dataset_to_index"])
        expected = source_table.slice(start, stop - start)
        got = pq.read_table(dst / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        assert got.num_rows == 2
        assert got.column("episode_index").to_pylist() == [ep, ep]
        assert got.to_pylist() == expected.to_pylist()


def test_v30_convert_data_closes_parquet_on_invalid_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pq.write_table(pa.table({"row": [0, 1, 2, 3]}), tmp_path / "data.parquet")
    records = [
        {
            "data/chunk_index": 0,
            "data/file_index": 0,
            "episode_index": 0,
            "dataset_from_index": 0,
            "dataset_to_index": 0,
        }
    ]
    closed = {"n": 0}
    real_parquet_file = convert_v3_mod.pq.ParquetFile

    class TrackingParquetFile:
        def __init__(self, path):
            self._inner = real_parquet_file(path)

        def close(self):
            closed["n"] += 1
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(convert_v3_mod.pq, "ParquetFile", TrackingParquetFile)
    with pytest.raises(ValueError, match="Invalid episode length"):
        convert_v3_mod._convert_data(tmp_path, tmp_path, records, 1000, "data.parquet")
    assert closed["n"] == 1


def test_v30_overlapping_ranges_without_episode_index_keep_shared_rows(tmp_path: Path) -> None:
    pq.write_table(pa.table({"row": list(range(6))}), tmp_path / "data.parquet")
    records = [
        {
            "data/chunk_index": 0,
            "data/file_index": 0,
            "episode_index": 0,
            "dataset_from_index": 0,
            "dataset_to_index": 4,
        },
        {
            "data/chunk_index": 0,
            "data/file_index": 0,
            "episode_index": 1,
            "dataset_from_index": 2,
            "dataset_to_index": 6,
        },
    ]
    convert_v3_mod._convert_data(tmp_path, tmp_path, records, 1000, "data.parquet")
    ep0 = pq.read_table(tmp_path / "data" / "chunk-000" / "episode_000000.parquet")
    ep1 = pq.read_table(tmp_path / "data" / "chunk-000" / "episode_000001.parquet")
    assert ep0.column("row").to_pylist() == [0, 1, 2, 3]
    assert ep1.column("row").to_pylist() == [2, 3, 4, 5]


def _bframe_packets() -> list[PacketMeta]:
    # Decode order I, P, B with PTS/DTS reordering inside the first GOP.
    return [
        PacketMeta(0, 0, 0, 0.0, 1, True),
        PacketMeta(1, 2, 1, 0.2, 1, False),
        PacketMeta(2, 1, 2, 0.1, 1, False),
        PacketMeta(3, 3, 3, 0.3, 1, True),
        PacketMeta(4, 5, 4, 0.5, 1, False),
        PacketMeta(5, 4, 5, 0.4, 1, False),
    ]


def test_is_remux_safe_rejects_bframe_gop_crossing_non_keyframe() -> None:
    packets = _bframe_packets()
    spec = EpisodeVideoSpec(0, Path("ep0.mp4"), 0.0, 0.2, expected_length=2)
    safe, reason = _is_remux_safe(packets, 0, 2, spec, 10.0)
    assert safe is False
    assert reason is not None and "B-frame" in reason


def test_is_remux_safe_allows_bframe_slice_before_keyframe_or_eof() -> None:
    packets = _bframe_packets()
    before_key = EpisodeVideoSpec(0, Path("ep0.mp4"), 0.0, 0.3, expected_length=3)
    safe, reason = _is_remux_safe(packets, 0, 3, before_key, 10.0)
    assert safe is True and reason is None

    to_eof = EpisodeVideoSpec(0, Path("ep0.mp4"), 0.0, 0.6, expected_length=6)
    safe, reason = _is_remux_safe(packets, 0, 6, to_eof, 10.0)
    assert safe is True and reason is None


def _write_bframe_mp4(path: Path, n_frames: int = 12, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps * 1000)
        stream.codec_context.options = {
            "preset": "ultrafast",
            "crf": "18",
            "g": "6",
            "keyint_min": "6",
            "bf": "2",
            "sc_threshold": "0",
        }
        arr = np.zeros((48, 64, 3), dtype=np.uint8)
        arr[:, :, 1] = 180
        for i in range(n_frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = i * 1000
            frame.time_base = stream.time_base
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _demux_pts_dts(path: Path) -> tuple[list[int], list[int]]:
    pts_vals: list[int] = []
    dts_vals: list[int] = []
    with av.open(str(path), mode="r") as container:
        for pkt in container.demux(video=0):
            if pkt.dts is None:
                continue
            dts_vals.append(int(pkt.dts))
            pts_vals.append(int(pkt.pts if pkt.pts is not None else pkt.dts))
    return pts_vals, dts_vals


def test_remux_bframe_slice_keeps_pts_ahead_of_strictly_increasing_dts(tmp_path: Path) -> None:
    src = tmp_path / "bframes.mp4"
    _write_bframe_mp4(src)
    packets, _fps, _tb, codec, pix_fmt, _w, _h = _index_packets(src)
    assert any(pkt.pts != pkt.dts for pkt in packets)

    start_idx = next(i for i, pkt in enumerate(packets) if pkt.is_keyframe and i > 0)
    end_idx = next(
        (i for i, pkt in enumerate(packets) if i > start_idx and pkt.is_keyframe),
        len(packets),
    )
    assert any(pkt.pts != pkt.dts for pkt in packets[start_idx:end_idx])

    dest = tmp_path / "split.mp4"
    spec = EpisodeVideoSpec(
        0,
        dest,
        packets[start_idx].pts_s,
        packets[end_idx - 1].pts_s + 0.1,
        expected_length=end_idx - start_idx,
    )
    results = _remux_segments_linear(src, [(spec, start_idx, end_idx, None)], codec, pix_fmt)
    assert results[0].method == "copy"
    assert results[0].frame_count == end_idx - start_idx

    pts_vals, dts_vals = _demux_pts_dts(dest)
    assert pts_vals and dts_vals
    assert all(pts >= dts for pts, dts in zip(pts_vals, dts_vals, strict=True))
    assert all(dts_vals[i] < dts_vals[i + 1] for i in range(len(dts_vals) - 1))


def test_empty_v30_episodes_and_tasks_are_rejected(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(tmp_path / "empty_v30", episode_lengths=[4], video_keys=[])
    ep_path = next((src / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    pq.write_table(pq.read_table(ep_path).slice(0, 0), ep_path)
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    info["total_episodes"] = 0
    info["total_frames"] = 0
    (src / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    dst = tmp_path / "empty_v30_out"
    with pytest.raises(ValueError, match="episode metadata is empty"):
        convert_lerobot_dataset(src, dst, ConvertConfig(to_version="v2.1", verify=False))
    assert not dst.exists()
    assert list(tmp_path.glob(".empty_v30_out_*")) == []

    src_tasks = _create_synthetic_v30_dataset(
        tmp_path / "empty_v30_tasks", episode_lengths=[4], video_keys=[]
    )
    tasks_path = src_tasks / "meta" / "tasks.parquet"
    pq.write_table(pq.read_table(tasks_path).slice(0, 0), tasks_path)
    info = json.loads((src_tasks / "meta" / "info.json").read_text(encoding="utf-8"))
    info["total_tasks"] = 0
    (src_tasks / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    dst_tasks = tmp_path / "empty_v30_tasks_out"
    with pytest.raises(ValueError, match="tasks parquet is empty"):
        convert_lerobot_dataset(
            src_tasks, dst_tasks, ConvertConfig(to_version="v2.1", verify=False)
        )
    assert not dst_tasks.exists()
    assert list(tmp_path.glob(".empty_v30_tasks_out_*")) == []


def _finding_codes(report) -> set[str]:
    return {finding.code for finding in report.findings}


def test_inspect_full_scan_catches_unsampled_length_errors(tmp_path: Path) -> None:
    src_v3 = _create_synthetic_v30_dataset(
        tmp_path / "len_v3", episode_lengths=[5, 5, 5, 5, 5], video_keys=[]
    )
    dst_v21 = tmp_path / "len_v21"
    convert_lerobot_dataset(src_v3, dst_v21, ConvertConfig(verify=False))

    episodes_path = dst_v21 / "meta" / "episodes.jsonl"
    with jsonlines.open(episodes_path) as reader:
        episodes = list(reader)
    episodes[1]["length"] = 0
    with jsonlines.open(episodes_path, mode="w") as writer:
        writer.write_all(episodes)

    v21_report = inspect_lerobot_dataset(dst_v21)
    assert v21_report.sampled_episode_indices == [0, 2, 4]
    assert v21_report.overall_status == Severity.FAIL
    assert "EPISODE_LENGTH_INVALID" in _finding_codes(v21_report)

    ep_path = next((src_v3 / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(ep_path)
    lengths = table.column("length").to_pylist()
    lengths[1] = 4
    table = table.set_column(
        table.schema.get_field_index("length"), "length", pa.array(lengths, type=pa.int64())
    )
    pq.write_table(table, ep_path)

    v30_report = inspect_lerobot_dataset(src_v3)
    assert v30_report.sampled_episode_indices == [0, 2, 4]
    assert v30_report.overall_status == Severity.FAIL
    assert "EPISODE_LENGTH_INDEX_MISMATCH" in _finding_codes(v30_report)

    missing_cols = tmp_path / "missing_cols_v3"
    _create_synthetic_v30_dataset(missing_cols, episode_lengths=[5, 5], video_keys=[])
    ep_path = next((missing_cols / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(ep_path).drop(["length", "dataset_from_index", "dataset_to_index"])
    pq.write_table(table, ep_path)
    missing_report = inspect_lerobot_dataset(missing_cols)
    assert missing_report.overall_status == Severity.FAIL
    assert "EPISODE_LENGTH_INDEX_MISMATCH" in _finding_codes(missing_report)


def test_inspect_fps_shape_and_video_info_checks(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "meta_v3",
        episode_lengths=[12, 12, 12, 12, 12],
        video_keys=["observation.images.top"],
    )
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))

    bad_fps = json.loads(json.dumps(info))
    bad_fps["fps"] = "not_a_number"
    info_path.write_text(json.dumps(bad_fps), encoding="utf-8")
    fps_report = inspect_lerobot_dataset(src)
    assert fps_report.overall_status == Severity.FAIL
    assert "FPS_INVALID" in _finding_codes(fps_report)

    missing_fps = json.loads(json.dumps(info))
    missing_fps.pop("fps")
    missing_fps["features"]["observation.images.top"]["info"].pop("video.fps")
    info_path.write_text(json.dumps(missing_fps), encoding="utf-8")
    missing_report = inspect_lerobot_dataset(src)
    assert missing_report.overall_status == Severity.FAIL
    assert "FPS_MISSING" in _finding_codes(missing_report)
    assert "VIDEO_FPS_MISMATCH" not in _finding_codes(missing_report)

    bad_video_fps_value = json.loads(json.dumps(info))
    bad_video_fps_value["features"]["observation.images.top"]["info"]["video.fps"] = "abc"
    info_path.write_text(json.dumps(bad_video_fps_value), encoding="utf-8")
    bad_video_fps_report = inspect_lerobot_dataset(src)
    assert bad_video_fps_report.overall_status == Severity.FAIL
    assert any(
        "video.fps 非法" in issue
        for detail in bad_video_fps_report.episode_details
        for issue in detail.issues
    )

    bad_shape = json.loads(json.dumps(info))
    bad_shape["features"]["action"]["shape"] = [3]
    info_path.write_text(json.dumps(bad_shape), encoding="utf-8")
    shape_report = inspect_lerobot_dataset(src)
    assert shape_report.overall_status == Severity.FAIL
    assert "EPISODE_CHECK_FAILED" in _finding_codes(shape_report)
    assert any("shape" in issue for detail in shape_report.episode_details for issue in detail.issues)

    bad_video_fps = json.loads(json.dumps(info))
    feature = bad_video_fps["features"]["observation.images.top"]
    feature["video_info"] = feature.pop("info")
    feature["video_info"]["video.fps"] = 30.0
    info_path.write_text(json.dumps(bad_video_fps), encoding="utf-8")
    video_fps_report = inspect_lerobot_dataset(src)
    assert video_fps_report.overall_status == Severity.FAIL
    assert "VIDEO_FPS_MISMATCH" in _finding_codes(video_fps_report)

    official_meta = json.loads(json.dumps(info))
    feature = official_meta["features"]["observation.images.top"]
    feature["video_info"] = feature.pop("info")
    feature["video_info"].pop("video.fps")
    info_path.write_text(json.dumps(official_meta), encoding="utf-8")
    ok_report = inspect_lerobot_dataset(src)
    assert ok_report.overall_status == Severity.PASS

    dst = tmp_path / "meta_v21"
    convert_lerobot_dataset(
        src, dst, ConvertConfig(video_mode=VideoSplitMode.REENCODE, verify=False)
    )
    dst_info = json.loads((dst / "meta" / "info.json").read_text(encoding="utf-8"))
    dst_feature = dst_info["features"]["observation.images.top"]
    assert "video_info" in dst_feature
    assert dst_feature["video_info"]["video.codec"] == "h264"
    assert inspect_lerobot_dataset(dst).overall_status == Severity.PASS


def _v30_data_path(root: Path) -> Path:
    return root / "data" / "chunk-000" / "file-000.parquet"


def _rewrite_v30_column(root: Path, column: str, values: list) -> None:
    path = _v30_data_path(root)
    table = pq.read_table(path)
    idx = table.schema.get_field_index(column)
    field = table.schema.field(column)
    table = table.set_column(idx, field, pa.array(values, type=field.type))
    pq.write_table(table, path)


def _episode_row_slice(table: pa.Table, episode_index: int) -> tuple[int, int]:
    ep = table.column("episode_index").to_pylist()
    start = ep.index(episode_index)
    end = start
    while end < len(ep) and ep[end] == episode_index:
        end += 1
    return start, end


def test_inspect_flags_nonfinite_action_and_observation(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "nan_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(src))
    actions = table.column("action").to_pylist()
    states = table.column("observation.state").to_pylist()
    actions[0] = [float("nan"), actions[0][1]]
    states[1] = [float("inf"), states[1][1]]
    _rewrite_v30_column(src, "action", actions)
    _rewrite_v30_column(src, "observation.state", states)

    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert report.overall_status == Severity.FAIL
    assert "FEATURE_NONFINITE" in _finding_codes(report)


def test_inspect_flags_feature_dtype_mismatch(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "dtype_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"]["action"]["dtype"] = "int64"
    info_path.write_text(json.dumps(info), encoding="utf-8")

    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert report.overall_status == Severity.FAIL
    assert "FEATURE_DTYPE_MISMATCH" in _finding_codes(report)


def test_inspect_flags_timestamp_fps_drop_and_drift(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "ts_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(src))
    timestamps = table.column("timestamp").to_pylist()
    start, _ = _episode_row_slice(table, 0)
    timestamps[start + 3] = timestamps[start + 2]  # dropped interval / zero dt
    timestamps[start + 8] = float(timestamps[start + 8]) + 0.25  # drift vs 1/fps
    _rewrite_v30_column(src, "timestamp", timestamps)

    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert report.overall_status == Severity.FAIL
    assert "TIMESTAMP_INTERVAL_INVALID" in _finding_codes(report)


def test_inspect_flags_frozen_idle_dead_saturated_and_spiky_actions(tmp_path: Path) -> None:
    frozen = _create_synthetic_v30_dataset(
        tmp_path / "frozen_v3", episode_lengths=[24, 24, 24], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(frozen))
    actions = table.column("action").to_pylist()
    start, end = _episode_row_slice(table, 0)
    frozen_value = list(actions[start])
    for i in range(start, end):
        actions[i] = list(frozen_value)
    _rewrite_v30_column(frozen, "action", actions)
    frozen_report = inspect_lerobot_dataset(frozen, InspectConfig(check_all_episodes=True))
    assert "ACTION_FROZEN" in _finding_codes(frozen_report)

    idle = _create_synthetic_v30_dataset(
        tmp_path / "idle_v3", episode_lengths=[40, 40, 40], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(idle))
    actions = table.column("action").to_pylist()
    start, end = _episode_row_slice(table, 0)
    idle_value = list(actions[start])
    for i in range(start, start + 8):
        actions[i] = list(idle_value)
    end_value = list(actions[end - 1])
    for i in range(end - 8, end):
        actions[i] = list(end_value)
    mid = start + 16
    mid_value = list(actions[mid])
    for i in range(mid, mid + 12):
        actions[i] = list(mid_value)
    _rewrite_v30_column(idle, "action", actions)
    idle_report = inspect_lerobot_dataset(idle, InspectConfig(check_all_episodes=True))
    idle_codes = _finding_codes(idle_report)
    assert "ACTION_IDLE" in idle_codes
    assert "ACTION_FROZEN" in idle_codes

    dead = _create_synthetic_v30_dataset(
        tmp_path / "dead_v3", episode_lengths=[24, 24, 24], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(dead))
    actions = table.column("action").to_pylist()
    start, end = _episode_row_slice(table, 0)
    for i in range(start, end):
        actions[i] = [1.25, actions[i][1]]
    _rewrite_v30_column(dead, "action", actions)
    dead_report = inspect_lerobot_dataset(dead, InspectConfig(check_all_episodes=True))
    assert "FEATURE_DEAD_CHANNEL" in _finding_codes(dead_report)

    sat = _create_synthetic_v30_dataset(
        tmp_path / "sat_v3", episode_lengths=[24, 24, 24], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(sat))
    actions = table.column("action").to_pylist()
    start, end = _episode_row_slice(table, 0)
    for i in range(start, end):
        #  channel 0 sits on the clip limit for most frames, channel 1 still moves
        actions[i] = [10.0 if i < end - 2 else 10.0 + 0.1 * (i - start), float(i - start)]
    _rewrite_v30_column(sat, "action", actions)
    sat_report = inspect_lerobot_dataset(sat, InspectConfig(check_all_episodes=True))
    assert "ACTION_SATURATED" in _finding_codes(sat_report)

    spike = _create_synthetic_v30_dataset(
        tmp_path / "spike_v3", episode_lengths=[24, 24, 24], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(spike))
    actions = table.column("action").to_pylist()
    start, _ = _episode_row_slice(table, 0)
    actions[start + 10] = [actions[start + 10][0] + 80.0, actions[start + 10][1]]
    _rewrite_v30_column(spike, "action", actions)
    spike_report = inspect_lerobot_dataset(spike, InspectConfig(check_all_episodes=True))
    assert "ACTION_SPIKE" in _finding_codes(spike_report)


def test_inspect_flags_stats_mismatch_and_zero_std(tmp_path: Path) -> None:
    mismatch = _create_synthetic_v30_dataset(
        tmp_path / "stats_mismatch_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    ep_path = next((mismatch / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(ep_path)
    means = table.column("stats/action/mean").to_pylist()
    means[0] = [999.0, 999.0]
    table = table.set_column(
        table.schema.get_field_index("stats/action/mean"),
        "stats/action/mean",
        pa.array(means),
    )
    pq.write_table(table, ep_path)
    mismatch_report = inspect_lerobot_dataset(mismatch, InspectConfig(check_all_episodes=True))
    assert "STATS_VALUE_MISMATCH" in _finding_codes(mismatch_report)

    zero_std = _create_synthetic_v30_dataset(
        tmp_path / "stats_zero_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    ep_path = next((zero_std / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(ep_path)
    stds = table.column("stats/action/std").to_pylist()
    stds[0] = [0.0, 0.0]
    table = table.set_column(
        table.schema.get_field_index("stats/action/std"),
        "stats/action/std",
        pa.array(stds),
    )
    pq.write_table(table, ep_path)
    zero_report = inspect_lerobot_dataset(zero_std, InspectConfig(check_all_episodes=True))
    assert "STATS_STD_ZERO" in _finding_codes(zero_report)


def test_inspect_flags_short_duplicate_episodes_and_empty_task(tmp_path: Path) -> None:
    short = _create_synthetic_v30_dataset(
        tmp_path / "short_v3", episode_lengths=[5, 12, 12], video_keys=[]
    )
    short_report = inspect_lerobot_dataset(short)
    assert "EPISODE_TOO_SHORT" in _finding_codes(short_report)

    dup = _create_synthetic_v30_dataset(
        tmp_path / "dup_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(dup))
    actions = table.column("action").to_pylist()
    states = table.column("observation.state").to_pylist()
    start0, end0 = _episode_row_slice(table, 0)
    start1, end1 = _episode_row_slice(table, 1)
    assert end0 - start0 == end1 - start1
    actions[start1:end1] = [list(row) for row in actions[start0:end0]]
    states[start1:end1] = [list(row) for row in states[start0:end0]]
    _rewrite_v30_column(dup, "action", actions)
    _rewrite_v30_column(dup, "observation.state", states)
    dup_report = inspect_lerobot_dataset(dup, InspectConfig(check_all_episodes=True))
    assert "DUPLICATE_EPISODE" in _finding_codes(dup_report)

    empty_task = _create_synthetic_v30_dataset(
        tmp_path / "empty_task_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    tasks_df = pd.DataFrame({"task_index": [0, 1]}, index=pd.Index(["", "place cube in bin"]))
    tasks_df.to_parquet(empty_task / "meta" / "tasks.parquet")
    empty_report = inspect_lerobot_dataset(empty_task)
    assert "EMPTY_TASK_TEXT" in _finding_codes(empty_report)

    dst = tmp_path / "empty_task_v21"
    convert_lerobot_dataset(empty_task, dst, ConvertConfig(verify=False))
    with jsonlines.open(dst / "meta" / "tasks.jsonl", mode="w") as writer:
        writer.write({"task_index": 0, "task": "   "})
        writer.write({"task_index": 1, "task": "place cube in bin"})
    v21_report = inspect_lerobot_dataset(dst)
    assert "EMPTY_TASK_TEXT" in _finding_codes(v21_report)


def test_inspect_clean_synthetic_training_checks_pass(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "clean_v3", episode_lengths=[12, 14, 16], video_keys=[]
    )
    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert report.overall_status == Severity.PASS
    assert report.findings == []





def test_inspect_binary_gripper_is_not_saturated(tmp_path: Path) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "gripper_v3", episode_lengths=[24, 24, 24], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(src))
    actions = table.column("action").to_pylist()
    start, end = _episode_row_slice(table, 0)
    for i in range(start, end):
        actions[i] = [0.0 if i < start + 12 else 1.0, actions[i][1]]
    _rewrite_v30_column(src, "action", actions)

    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert "ACTION_SATURATED" not in _finding_codes(report)


def test_inspect_skips_duplicate_check_without_numeric_features(tmp_path: Path) -> None:
    from dataset_tools.analysis.lerobot.inspect import _episode_fingerprint

    src = _create_synthetic_v30_dataset(
        tmp_path / "video_only_v3",
        episode_lengths=[12, 12, 12],
        video_keys=["observation.images.top"],
        include_stats=False,
    )
    path = _v30_data_path(src)
    pq.write_table(pq.read_table(path).drop(["action", "observation.state"]), path)
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"].pop("action")
    info["features"].pop("observation.state")
    info_path.write_text(json.dumps(info), encoding="utf-8")

    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert "DUPLICATE_EPISODE" not in _finding_codes(report)

    wide = pa.table({"action": [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]})
    tall = pa.table({"action": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]})
    assert _episode_fingerprint(wide, ["action"]) != _episode_fingerprint(tall, ["action"])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_inspect_flags_nonfinite_timestamp(tmp_path: Path, bad_value: float) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "nan_ts_v3", episode_lengths=[12, 12, 12], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(src))
    timestamps = table.column("timestamp").to_pylist()
    timestamps[4] = bad_value
    _rewrite_v30_column(src, "timestamp", timestamps)

    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert report.overall_status == Severity.FAIL
    assert "TIMESTAMP_INTERVAL_INVALID" in _finding_codes(report)
    issues = report.episode_details[0].issues
    assert any("NaN/Inf" in issue for issue in issues)
    assert not any("倒退" in issue for issue in issues)


def test_inspect_global_stats_merge_incrementally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _create_synthetic_v30_dataset(
        tmp_path / "global_stats_v3", episode_lengths=[12, 20, 30], video_keys=[]
    )

    def _no_concat(*_args, **_kwargs):
        raise AssertionError("global stats should be merged incrementally")

    monkeypatch.setattr(np, "concatenate", _no_concat)
    report = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert report.findings == []

    stats_path = src / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["action"]["std"] = [value * 2 for value in stats["action"]["std"]]
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    bad = inspect_lerobot_dataset(src, InspectConfig(check_all_episodes=True))
    assert [f.detail for f in bad.findings if f.code == "STATS_VALUE_MISMATCH"] == [
        {"feature": "action", "fields": ["std"]}
    ]


@pytest.mark.parametrize("dtype", ["int8", "uint16", "uint32", "uint64"])
def test_inspect_declared_integer_dtype_matches(dtype: str) -> None:
    from dataset_tools.analysis.lerobot.inspect import _declared_dtype_matches

    assert _declared_dtype_matches(dtype, pa.from_numpy_dtype(dtype))
    assert not _declared_dtype_matches(dtype, pa.float32())


def test_v21_jsonl_utf8_bom_and_line_compat(tmp_path: Path) -> None:
    """v2.1 metadata JSONL files with UTF-8 BOM inspect and convert cleanly."""
    from dataset_tools.convert.lerobot.convert_io import read_jsonl

    _, v21_dir = _v21_from_synthetic_v30(
        tmp_path, "bom_v21", episode_lengths=[12, 12], video_keys=[]
    )
    for rel in ("meta/tasks.jsonl", "meta/episodes.jsonl", "meta/episodes_stats.jsonl"):
        p = v21_dir / rel
        p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())

    report = inspect_lerobot_dataset(v21_dir, InspectConfig(check_all_episodes=True))
    assert report.overall_status == Severity.PASS
    assert report.findings == []
    assert report.total_tasks == 2
    assert report.total_episodes == 2

    dst_v3 = tmp_path / "bom_to_v3"
    conv = convert_lerobot_dataset(v21_dir, dst_v3, ConvertConfig(to_version="v3.0", verify_all=True))
    assert conv.published is True
    assert conv.overall_status == Severity.PASS

    # Edge cases matching jsonlines reader: per-line BOM, RFC7464 RS, CR-only, BOM-only empty file
    edge_file = tmp_path / "edge.jsonl"
    edge_file.write_bytes(
        b'\xef\xbb\xbf{"k": 1}\r\xef\xbb\xbf{"k": 2}\r\x1e{"k": 3}\r'
    )
    assert read_jsonl(edge_file) == [{"k": 1}, {"k": 2}, {"k": 3}]

    empty_bom = tmp_path / "empty_bom.jsonl"
    empty_bom.write_bytes(b"\xef\xbb\xbf")
    assert read_jsonl(empty_bom) == []

    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b'{"k": 1}\n\xff\xfe\n')
    with pytest.raises(ValueError):
        read_jsonl(bad_utf8)


@pytest.mark.parametrize(
    ("rel_path", "expected_code"),
    [
        ("meta/tasks.jsonl", "TASKS_FILE_INVALID"),
        ("meta/episodes.jsonl", "EPISODES_FILE_INVALID"),
        ("meta/episodes_stats.jsonl", "EPISODES_STATS_INVALID"),
    ],
)
@pytest.mark.parametrize(
    ("corrupt_line", "expected_substr"),
    [
        ("{broken-json\n", "(line 2)"),
        ("\n", "(line 2)"),
        ("null\n", "line contains null value (line 2)"),
    ],
)
def test_v21_jsonl_invalid_line_diagnostics_and_null_line(
    tmp_path: Path,
    rel_path: str,
    expected_code: str,
    corrupt_line: str,
    expected_substr: str,
) -> None:
    """Invalid, blank, or null JSONL lines report structured FAIL findings with 1-based line number."""
    _, v21_dir = _v21_from_synthetic_v30(
        tmp_path, "diag_v21", episode_lengths=[12, 12], video_keys=[]
    )
    target = v21_dir / rel_path
    first_line = target.read_text(encoding="utf-8").splitlines()[0]
    target.write_text(f"{first_line}\n{corrupt_line}", encoding="utf-8")

    report = inspect_lerobot_dataset(v21_dir)
    assert report.overall_status == Severity.FAIL
    matched = [f for f in report.findings if f.code == expected_code]
    assert len(matched) == 1
    assert matched[0].severity == Severity.FAIL
    assert matched[0].detail == {}
    assert expected_substr in matched[0].message


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_v21_jsonl_nonfinite_read_write_behavior(tmp_path: Path, bad_val: float) -> None:
    """write_jsonl preserves non-finite floats (not null) and read_jsonl/verify rejects them."""
    from dataset_tools.convert.lerobot.convert_io import read_jsonl, write_jsonl

    jsonl_path = tmp_path / "nonfinite.jsonl"
    write_jsonl(jsonl_path, [{"ok": 1}, {"val": bad_val}])
    raw = jsonl_path.read_text(encoding="utf-8")
    assert "null" not in raw
    with pytest.raises(ValueError, match=r"\(line 2\)"):
        read_jsonl(jsonl_path)

    # End-to-end v3.0 -> v2.1: non-finite episode stats must not be silently turned into null
    src_v3 = _create_synthetic_v30_dataset(
        tmp_path / "nonfinite_v3", episode_lengths=[12, 12], video_keys=[]
    )
    ep_pq = src_v3 / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    rows = pq.read_table(ep_pq).to_pylist()
    rows[0]["stats/action/mean"] = [bad_val] * len(rows[0]["stats/action/mean"])
    pq.write_table(pa.Table.from_pylist(rows), ep_pq)

    dst_verified = tmp_path / "nonfinite_v21_verified"
    conv_verified = convert_lerobot_dataset(src_v3, dst_verified, ConvertConfig(verify=True))
    assert conv_verified.published is False
    assert conv_verified.overall_status == Severity.FAIL
    assert not dst_verified.exists()
    codes = {f.code for f in conv_verified.findings}
    assert "VERIFY_EPISODES_STATS_INVALID" in codes
    assert "CONVERT_OUTPUT_UNPUBLISHED" in codes

    with pytest.raises(ValueError, match="strict"):
        convert_lerobot_dataset(
            src_v3, tmp_path / "nonfinite_v21_strict", ConvertConfig(strict=True, verify=False)
        )

    dst_unverified = tmp_path / "nonfinite_v21_unverified"
    conv_unverified = convert_lerobot_dataset(src_v3, dst_unverified, ConvertConfig(verify=False))
    assert conv_unverified.published is True
    stats_text = (dst_unverified / "meta" / "episodes_stats.jsonl").read_text(encoding="utf-8")
    assert '"mean": [null' not in stats_text
    assert '"mean":[null' not in stats_text
    rep = inspect_lerobot_dataset(dst_unverified)
    assert rep.overall_status == Severity.FAIL
    assert any(
        f.code == "EPISODES_STATS_INVALID" and f.severity == Severity.FAIL and "(line 1)" in f.message
        for f in rep.findings
    )


def test_inspect_output_path_protection_symlinks_hardlinks_and_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protect input datasets (including unsampled batch items) from report overwrites."""
    import os

    from dataset_tools.convert.lerobot.convert_io import write_json_atomic

    _, ds = _v21_from_synthetic_v30(tmp_path, "protect_single", episode_lengths=[12, 12], video_keys=[])
    info_path = ds / "meta" / "info.json"
    orig_info_bytes = info_path.read_bytes()
    orig_info_ino = info_path.stat().st_ino

    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    ext_sym_to_info = ext_dir / "sym_to_info.json"
    ext_sym_to_info.symlink_to(info_path)
    ext_sym_to_ds = ext_dir / "sym_to_ds"
    ext_sym_to_ds.symlink_to(ds)
    ext_real_out = ext_dir / "real_out.json"
    ext_real_out.write_text('{"old": true}\n', encoding="utf-8")
    inside_sym_to_ext = ds / "sym_to_ext.json"
    inside_sym_to_ext.symlink_to(ext_real_out)
    inside_sym_dir_to_ext = ds / "sym_dir_to_ext"
    inside_sym_dir_to_ext.symlink_to(ext_dir)
    ext_dangling_to_inside = ext_dir / "dangling_inside.json"
    ext_dangling_to_inside.symlink_to(ds / "new_sub" / "report.json")

    dangerous_targets = [
        info_path,
        ds / "report.json",
        ds,
        ext_sym_to_info,
        ext_sym_to_ds / "meta" / "info.json",
        inside_sym_to_ext,
        inside_sym_dir_to_ext / "escaped.json",
        ext_dangling_to_inside,
        ext_dir,
    ]
    runner = CliRunner()
    for target in dangerous_targets:
        with pytest.raises(ValueError):
            inspect_lerobot_dataset(ds, output_json=target)
        res = runner.invoke(app, ["lerobot", "inspect", str(ds), "-o", str(target)])
        assert res.exit_code == 1, (target, res.output)
        assert "Traceback" not in res.output
        assert info_path.read_bytes() == orig_info_bytes

    # Trailing-slash string rejected at API level (Typer Path coerces trailing slashes away)
    with pytest.raises(ValueError):
        inspect_lerobot_dataset(ds, output_json=f"{ext_dir / 'trailing_slash'}/")

    assert not (ds / "report.json").exists()
    assert not (ds / "new_sub").exists()
    assert ext_real_out.read_text(encoding="utf-8") == '{"old": true}\n'
    assert not (ext_dir / "escaped.json").exists()

    # Hardlink to source file: atomic os.replace swaps the entry without truncating source inode
    ext_hardlink = ext_dir / "hardlink_to_info.json"
    os.link(info_path, ext_hardlink)
    assert ext_hardlink.stat().st_ino == orig_info_ino
    res_hl = runner.invoke(app, ["lerobot", "inspect", str(ds), "-o", str(ext_hardlink)])
    assert res_hl.exit_code == 0, res_hl.output
    assert info_path.read_bytes() == orig_info_bytes
    assert info_path.stat().st_ino == orig_info_ino
    assert ext_hardlink.stat().st_ino != orig_info_ino
    assert json.loads(ext_hardlink.read_text(encoding="utf-8"))["overall_status"] == "PASS"

    # Existing external report & external symlink to external report remain writable
    ext_sym_to_ext = ext_dir / "sym_to_ext.json"
    ext_sym_to_ext.symlink_to(ext_real_out)
    res_ext = runner.invoke(app, ["lerobot", "inspect", str(ds), "-o", str(ext_sym_to_ext)])
    assert res_ext.exit_code == 0, res_ext.output
    assert json.loads(ext_real_out.read_text(encoding="utf-8"))["overall_status"] == "PASS"

    # Temp file cleanup when os.replace fails
    atomic_target = ext_dir / "atomic_fail.json"
    atomic_target.write_text('{"keep": 1}\n', encoding="utf-8")

    def _boom_replace(_src: Path, _dst: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        write_json_atomic(atomic_target, {"keep": 2})
    assert atomic_target.read_text(encoding="utf-8") == '{"keep": 1}\n'
    assert not list(ext_dir.glob(".atomic_fail.json.*.tmp"))
    monkeypatch.undo()

    # Batch protection covers ALL discovered datasets (including unsampled ds_01)
    parent = tmp_path / "batch_protect"
    info_bytes_map: dict[Path, bytes] = {}
    for i in range(5):
        _, b_ds = _v21_from_synthetic_v30(
            tmp_path / f"bp_{i}", f"ds_{i:02d}", episode_lengths=[4, 4], video_keys=[]
        )
        dst_ds = parent / f"ds_{i:02d}"
        dst_ds.parent.mkdir(parents=True, exist_ok=True)
        b_ds.rename(dst_ds)
        p = dst_ds / "meta" / "info.json"
        info_bytes_map[p] = p.read_bytes()

    unsampled_info = parent / "ds_01" / "meta" / "info.json"
    unsampled_link = ext_dir / "link_unsampled.json"
    unsampled_link.symlink_to(unsampled_info)

    for bad_out in (
        parent / "ds_00" / "meta" / "info.json",
        unsampled_info,
        unsampled_link,
    ):
        res_b = runner.invoke(app, ["lerobot", "inspect", str(parent), "--batch", "-o", str(bad_out)])
        assert res_b.exit_code == 1, (bad_out, res_b.output)
        assert "Traceback" not in res_b.output
    for p, content in info_bytes_map.items():
        assert p.read_bytes() == content

    # Single dataset inspected with --batch also protects its own files
    res_single_batch = runner.invoke(app, ["lerobot", "inspect", str(ds), "--batch", "-o", str(info_path)])
    assert res_single_batch.exit_code == 1, res_single_batch.output
    assert info_path.read_bytes() == orig_info_bytes

    # Writing batch summary inside scan parent dir (outside datasets) is allowed
    parent_summary = parent / "batch_summary.json"
    res_ok = runner.invoke(app, ["lerobot", "inspect", str(parent), "--batch", "-o", str(parent_summary)])
    assert res_ok.exit_code == 0, res_ok.output
    assert json.loads(parent_summary.read_text(encoding="utf-8"))["inspected_datasets"] == 3


@pytest.mark.parametrize(
    ("rel_path", "expected_code", "bad_line"),
    [
        ("meta/tasks.jsonl", "TASKS_FILE_INVALID", "[1, 2]\n"),
        ("meta/tasks.jsonl", "TASKS_FILE_INVALID", '{"task": "missing index"}\n'),
        ("meta/tasks.jsonl", "TASKS_FILE_INVALID", '{"task_index": true, "task": "x"}\n'),
        ("meta/episodes.jsonl", "EPISODES_FILE_INVALID", "[1, 2]\n"),
        ("meta/episodes.jsonl", "EPISODES_FILE_INVALID", '{"length": 6, "tasks": ["t"]}\n'),
        ("meta/episodes.jsonl", "EPISODES_FILE_INVALID", '{"episode_index": true, "length": 6}\n'),
        ("meta/episodes_stats.jsonl", "EPISODES_STATS_INVALID", "[1, 2, 3]\n"),
        ("meta/episodes_stats.jsonl", "EPISODES_STATS_INVALID", "123\n"),
        ("meta/episodes_stats.jsonl", "EPISODES_STATS_INVALID", '"abc"\n'),
        ("meta/episodes_stats.jsonl", "EPISODES_STATS_INVALID", '{"stats": {"action": {}}}\n'),
        ("meta/episodes_stats.jsonl", "EPISODES_STATS_INVALID", '{"episode_index": 0, "stats": "bad"}\n'),
    ],
)
def test_v21_jsonl_non_object_and_invalid_fields_report_line_number(
    tmp_path: Path, rel_path: str, expected_code: str, bad_line: str
) -> None:
    _, ds = _v21_from_synthetic_v30(tmp_path, "bad_obj", episode_lengths=[6, 6], video_keys=[])
    target = ds / rel_path
    first_line = target.read_text(encoding="utf-8").splitlines()[0]
    target.write_text(f"{first_line}\n{bad_line}", encoding="utf-8")

    out_json = tmp_path / "report.json"
    runner = CliRunner()
    res = runner.invoke(app, ["lerobot", "inspect", str(ds), "-o", str(out_json)])
    assert res.exit_code == 0, res.output
    res_strict = runner.invoke(app, ["lerobot", "inspect", str(ds), "--strict"])
    assert res_strict.exit_code == 1

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["overall_status"] == "FAIL"
    matched = [f for f in payload["findings"] if f["code"] == expected_code]
    assert len(matched) == 1
    assert matched[0]["severity"] == "FAIL"
    assert matched[0]["detail"] == {}
    assert rel_path in matched[0]["message"]
    assert "(line 2)" in matched[0]["message"]


@pytest.mark.parametrize("bad_length", ['"not_a_number"', "[10]", "{}", "true", "1.5", '""'])
def test_v21_episodes_invalid_length_preserves_unsorted_line_number(
    tmp_path: Path, bad_length: str
) -> None:
    _, ds = _v21_from_synthetic_v30(tmp_path, "bad_len", episode_lengths=[6, 6], video_keys=[])
    ep_path = ds / "meta" / "episodes.jsonl"
    lines = ep_path.read_text(encoding="utf-8").splitlines()
    # Write unsorted so line 1 is episode_index=1 (valid) and line 2 is episode_index=0 (invalid length)
    row1 = json.loads(lines[1])
    row0 = json.loads(lines[0])
    row0_text = json.dumps(row0).replace(f'"length": {row0["length"]}', f'"length": {bad_length}')
    ep_path.write_text(f"{json.dumps(row1)}\n{row0_text}\n", encoding="utf-8")

    out_json = tmp_path / "bad_len.json"
    runner = CliRunner()
    res = runner.invoke(app, ["lerobot", "inspect", str(ds), "-o", str(out_json)])
    assert res.exit_code == 0, res.output
    res_strict = runner.invoke(app, ["lerobot", "inspect", str(ds), "--strict"])
    assert res_strict.exit_code == 1

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    matched = [f for f in payload["findings"] if f["code"] == "EPISODES_FILE_INVALID"]
    assert len(matched) == 1
    assert matched[0]["severity"] == "FAIL"
    assert matched[0]["detail"] == {}
    assert "meta/episodes.jsonl" in matched[0]["message"]
    assert "(line 2)" in matched[0]["message"]


@pytest.mark.parametrize("bad_bytes", [b"[1, 2]", b"123", b"\xff\xfe"])
def test_info_json_non_object_and_invalid_utf8_export_fail_report(
    tmp_path: Path, bad_bytes: bytes
) -> None:
    _, ds = _v21_from_synthetic_v30(tmp_path, "bad_info", episode_lengths=[6], video_keys=[])
    (ds / "meta" / "info.json").write_bytes(bad_bytes)

    out_json = tmp_path / "bad_info.json"
    runner = CliRunner()
    res = runner.invoke(app, ["lerobot", "inspect", str(ds), "-o", str(out_json)])
    assert res.exit_code == 0, res.output
    res_strict = runner.invoke(app, ["lerobot", "inspect", str(ds), "--strict"])
    assert res_strict.exit_code == 1

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["overall_status"] == "FAIL"
    assert payload["codebase_version"] == "unknown"
    assert any(f["code"] == "INFO_JSON_INVALID" and f["severity"] == "FAIL" for f in payload["findings"])


def test_batch_inspect_isolates_bad_metadata_and_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataset_tools.analysis.lerobot.pipeline as lerobot_pipeline

    parent = tmp_path / "batch_mix"
    names = ["01_stats_array", "02_bad_length", "03_bad_info", "04_healthy"]
    for name in names:
        _, ds = _v21_from_synthetic_v30(tmp_path / f"src_{name}", name, episode_lengths=[12, 12], video_keys=[])
        dst = parent / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        ds.rename(dst)

    # 01: array line in episodes_stats.jsonl
    p1 = parent / "01_stats_array" / "meta" / "episodes_stats.jsonl"
    p1.write_text(p1.read_text(encoding="utf-8").splitlines()[0] + "\n[1, 2, 3]\n", encoding="utf-8")
    # 02: invalid length in episodes.jsonl
    p2 = parent / "02_bad_length" / "meta" / "episodes.jsonl"
    ep0 = json.loads(p2.read_text(encoding="utf-8").splitlines()[0])
    ep0["length"] = "oops"
    p2.write_text(json.dumps(ep0) + "\n", encoding="utf-8")
    # 03: non-object info.json
    (parent / "03_bad_info" / "meta" / "info.json").write_bytes(b"\xff\xfe")

    out_json = tmp_path / "batch_mix_report.json"
    runner = CliRunner()
    res = runner.invoke(app, ["lerobot", "inspect", str(parent), "--batch", "--all", "-o", str(out_json)])
    assert res.exit_code == 0, res.output
    res_strict = runner.invoke(
        app, ["lerobot", "inspect", str(parent), "--batch", "--all", "--strict"]
    )
    assert res_strict.exit_code == 1

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["inspected_datasets"] == 4
    assert payload["fail_count"] == 3
    assert payload["pass_count"] == 1
    by_name = {r["dataset_name"]: r for r in payload["rows"]}
    assert by_name["01_stats_array"]["status"] == "FAIL"
    assert "EPISODES_STATS_INVALID" in by_name["01_stats_array"]["findings_summary"]
    assert by_name["02_bad_length"]["status"] == "FAIL"
    assert "EPISODES_FILE_INVALID" in by_name["02_bad_length"]["findings_summary"]
    assert by_name["03_bad_info"]["status"] == "FAIL"
    assert "INFO_JSON_INVALID" in by_name["03_bad_info"]["findings_summary"]
    assert by_name["04_healthy"]["status"] == "PASS"

    # Unexpected exception isolation
    iso_parent = tmp_path / "iso_batch"
    for name in ("01_boom", "02_ok"):
        _, ds = _v21_from_synthetic_v30(tmp_path / f"iso_{name}", name, episode_lengths=[12], video_keys=[])
        dst = iso_parent / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        ds.rename(dst)

    orig_inspect = lerobot_pipeline.inspect_lerobot_dataset

    def _boom_on_first(ds_dir: Path, config: InspectConfig | None = None, output_json=None):
        if Path(ds_dir).name == "01_boom":
            raise RuntimeError("boom")
        return orig_inspect(ds_dir, config=config, output_json=output_json)

    monkeypatch.setattr(lerobot_pipeline, "inspect_lerobot_dataset", _boom_on_first)
    iso_json = tmp_path / "iso_report.json"
    res_iso = runner.invoke(
        app, ["lerobot", "inspect", str(iso_parent), "--batch", "--all", "-o", str(iso_json)]
    )
    assert res_iso.exit_code == 0, res_iso.output
    res_iso_strict = runner.invoke(
        app, ["lerobot", "inspect", str(iso_parent), "--batch", "--all", "--strict"]
    )
    assert res_iso_strict.exit_code == 1
    iso_payload = json.loads(iso_json.read_text(encoding="utf-8"))
    assert iso_payload["inspected_datasets"] == 2
    assert iso_payload["fail_count"] == 1
    assert iso_payload["pass_count"] == 1
    iso_rows = {r["dataset_name"]: r for r in iso_payload["rows"]}
    assert iso_rows["01_boom"]["findings_summary"] == "INSPECT_INTERNAL_ERROR"
    assert iso_rows["02_ok"]["status"] == "PASS"


@pytest.mark.parametrize("kind", ["empty", "unrelated_only"])
def test_lerobot_empty_batch_cli_message_and_strict_exit(tmp_path: Path, kind: str) -> None:
    root = tmp_path / f"empty_{kind}"
    root.mkdir()
    if kind == "unrelated_only":
        (root / "notes.txt").write_text("not a dataset\n", encoding="utf-8")
        (root / ".hidden").mkdir()
        (root / ".hidden" / "x.txt").write_text("hidden\n", encoding="utf-8")

    runner = CliRunner()
    insp_json = tmp_path / f"insp_{kind}.json"
    res_i0 = runner.invoke(app, ["lerobot", "inspect", str(root), "--batch", "-o", str(insp_json)])
    assert res_i0.exit_code == 0, res_i0.output
    assert "未发现可处理的 LeRobot 数据集" in res_i0.output
    data = json.loads(insp_json.read_text(encoding="utf-8"))
    assert data["discovered_datasets"] == 0
    assert data["fail_count"] == 0

    res_i1 = runner.invoke(
        app, ["lerobot", "inspect", str(root), "--batch", "-o", str(insp_json), "--strict"]
    )
    assert res_i1.exit_code == 1, res_i1.output
    assert "未发现可处理的 LeRobot 数据集" in res_i1.output
    assert json.loads(insp_json.read_text(encoding="utf-8"))["fail_count"] == 0

    conv_out = tmp_path / f"conv_{kind}"
    res_c0 = runner.invoke(app, ["lerobot", "convert", str(root), "--batch", "-o", str(conv_out)])
    assert res_c0.exit_code == 0, res_c0.output
    assert "未发现可处理的 LeRobot 数据集" in res_c0.output
    assert conv_out.is_dir()
    assert list(conv_out.iterdir()) == []

    conv_out_strict = tmp_path / f"conv_{kind}_strict"
    res_c1 = runner.invoke(
        app, ["lerobot", "convert", str(root), "--batch", "-o", str(conv_out_strict), "--strict"]
    )
    assert res_c1.exit_code == 1, res_c1.output
    assert "未发现可处理的 LeRobot 数据集" in res_c1.output
    assert conv_out_strict.is_dir()
    assert list(conv_out_strict.iterdir()) == []


def test_validate_output_path_symlink_roots_and_unsorted_valid_episodes(tmp_path: Path) -> None:
    """Path precheck catches symlinked dataset roots/parents; unsorted valid episodes sort cleanly."""
    from dataset_tools.convert.lerobot.convert_io import validate_inspect_output_path

    real_parent = tmp_path / "real_parent"
    real_ds = real_parent / "ds_real"
    (real_ds / "meta").mkdir(parents=True)
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)
    leaf_link_parent = tmp_path / "links"
    leaf_link_parent.mkdir()
    leaf_sym_ds = leaf_link_parent / "ds_link"
    leaf_sym_ds.symlink_to(real_ds)

    # Both symlinked parent and symlinked leaf root must protect the resolved target directory
    with pytest.raises(ValueError):
        validate_inspect_output_path(real_ds / "meta" / "info.json", [leaf_sym_ds])
    with pytest.raises(ValueError):
        validate_inspect_output_path(real_ds / "meta" / "info.json", [sym_parent / "ds_real"])
    safe = validate_inspect_output_path(tmp_path / "safe.json", [leaf_sym_ds, sym_parent / "ds_real"])
    assert safe == (tmp_path / "safe.json").resolve()

    # Unsorted valid episodes.jsonl still sorts episodes and lengths together
    _, ds = _v21_from_synthetic_v30(tmp_path, "unsorted_ok", episode_lengths=[10, 14, 18], video_keys=[])
    ep_path = ds / "meta" / "episodes.jsonl"
    lines = ep_path.read_text(encoding="utf-8").splitlines()
    ep_path.write_text(f"{lines[2]}\n{lines[0]}\n{lines[1]}\n", encoding="utf-8")
    rep = inspect_lerobot_dataset(ds, InspectConfig(check_all_episodes=True))
    assert rep.overall_status == Severity.PASS
    assert [d.episode_index for d in rep.episode_details] == [0, 1, 2]
    assert [d.expected_length for d in rep.episode_details] == [10, 14, 18]


def test_validate_output_path_symlink_with_parent_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protected roots containing symlink + '..' resolve symlinks before '..' traversal."""
    from dataset_tools.convert.lerobot.convert_io import validate_inspect_output_path

    real_child = tmp_path / "real" / "child"
    real_data = tmp_path / "real" / "data"
    real_child.mkdir(parents=True)
    (real_data / "meta").mkdir(parents=True)
    dotdot_name_ds = tmp_path / "ds..1"
    (dotdot_name_ds / "meta").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real_child)

    traversal_root = alias / ".." / "data"
    target_info = real_data / "meta" / "info.json"

    # Must reject writing into real/data when protected root uses alias/../data
    with pytest.raises(ValueError, match="protected dataset directory"):
        validate_inspect_output_path(target_info, [traversal_root])

    # Trailing '..' after symlink resolves to real/ and also protects real/data
    with pytest.raises(ValueError, match="protected dataset directory"):
        validate_inspect_output_path(target_info, [alias / ".."])

    # Lexical form (tmp_path/data) remains protected just like baseline
    with pytest.raises(ValueError, match="protected dataset directory"):
        validate_inspect_output_path(tmp_path / "data" / "meta" / "info.json", [traversal_root])

    # Relative symlink + '..' root also resolves to real/data
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="protected dataset directory"):
        validate_inspect_output_path(target_info, [Path("alias/../data")])

    # Regular directory whose name contains '..' and external safe output both work
    with pytest.raises(ValueError, match="protected dataset directory"):
        validate_inspect_output_path(dotdot_name_ds / "meta" / "info.json", [dotdot_name_ds])
    safe_out = tmp_path / "outside_report.json"
    assert validate_inspect_output_path(safe_out, [traversal_root, dotdot_name_ds]) == safe_out.resolve()


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_NEW_INSPECT_CODES = {
    "SIGNAL_NEAR_FROZEN", "SIGNAL_ALL_ZERO",
    "VIDEO_REAL_FPS_MISMATCH", "VIDEO_REAL_FRAME_COUNT_MISMATCH", "VIDEO_REAL_FPS_UNREADABLE",
    "TRAJECTORY_FRAME_MISSING", "TRAJECTORY_TIMESTAMP_GAP", "TRAJECTORY_COORD_OUT_OF_BOUNDS",
    "TRAJECTORY_UNREADABLE",
    "AUDIO_WAV_TRUNCATED", "AUDIO_WAV_CORRUPT", "AUDIO_UNREADABLE", "AUDIO_VIDEO_DURATION_MISMATCH",
    "LEROBOT_STEREO_BOUNDARY_MISMATCH", "LEROBOT_STEREO_CALIB_UNREADABLE",
    "LEROBOT_STEREO_CALIB_MODEL", "LEROBOT_STEREO_CALIB_INTRINSICS",
    "LEROBOT_STEREO_CALIB_ROTATION", "LEROBOT_STEREO_CALIB_BASELINE",
    "LEROBOT_STEREO_ALIGNMENT", "LEROBOT_STEREO_FRAME_TOO_SMALL",
}


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _cli_inspect(path: Path, *args: str, json_path: Path | None = None):
    runner = CliRunner()
    cmd = ["lerobot", "inspect", str(path), *args]
    if json_path is not None:
        cmd.extend(["-o", str(json_path)])
    result = runner.invoke(app, cmd)
    payload = json.loads(json_path.read_text(encoding="utf-8")) if json_path and json_path.is_file() else None
    return result, _plain(result.output), payload


def _codes_from_payload(payload: dict) -> set[str]:
    return {item["code"] for item in payload.get("findings") or []}


def _write_wav(path: Path, *, duration_s: float, rate: int = 8000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = round(duration_s * rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.zeros(n, dtype=np.int16)).tobytes())


def _v21_with_video(tmp_path: Path, name: str = "v21") -> Path:
    src = _create_synthetic_v30_dataset(
        tmp_path / f"{name}_src",
        episode_lengths=[12, 12, 12],
        video_keys=["observation.images.top"],
    )
    dst = tmp_path / name
    convert_lerobot_dataset(src, dst, ConvertConfig(verify=False))
    return dst


def test_cli_ordinary_v21_v30_have_no_new_findings(tmp_path: Path) -> None:
    v30 = _create_synthetic_v30_dataset(
        tmp_path / "plain_v30",
        episode_lengths=[12, 12, 12],
        video_keys=["observation.images.top"],
    )
    v21 = _v21_with_video(tmp_path, "plain_v21")
    for root, version in ((v30, "v3.0"), (v21, "v2.1")):
        out = tmp_path / f"{root.name}.json"
        result, text, payload = _cli_inspect(root, "--all", json_path=out)
        assert result.exit_code == 0, text
        assert payload is not None
        assert payload["codebase_version"] == version
        assert payload["overall_status"] == "PASS"
        assert _codes_from_payload(payload).isdisjoint(_NEW_INSPECT_CODES)
        assert payload.get("stereo") is None
        assert "integrity" in payload
        assert "视频真实帧率" in text
        assert "双目一致性" not in text
        assert "辅助轨迹" not in text
        assert "音频" not in text.split("3. 告警")[0]


def test_cli_old_report_json_without_new_fields_loads() -> None:
    from dataset_tools.convert.lerobot.schema import LeRobotInspectReport

    report = LeRobotInspectReport.model_validate(
        {
            "dataset_name": "legacy",
            "dataset_path": "/tmp/legacy",
            "generated_at": "2026-01-01T00:00:00+00:00",
            "overall_status": "PASS",
        }
    )
    assert report.integrity is None
    assert report.stereo is None


def test_cli_stereo_boundary_calib_and_decode_alignment(tmp_path: Path) -> None:
    from test_lerobot_stereo_check import _pinhole_calib, _texture, _v21_stereo, _v30_stereo

    mismatch = _v21_stereo(tmp_path / "bound", frames=8, right_frames=4)
    out = tmp_path / "bound.json"
    result, text, payload = _cli_inspect(mismatch, json_path=out)
    assert result.exit_code == 0, text
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" in _codes_from_payload(payload)
    assert "双目一致性" in text
    assert "--decode" in text

    bad_r = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    bad_calib = _v21_stereo(tmp_path / "calib", calib=_pinhole_calib(R=bad_r))
    result, text, payload = _cli_inspect(bad_calib, json_path=tmp_path / "calib.json")
    assert result.exit_code == 0, text
    assert "LEROBOT_STEREO_CALIB_ROTATION" in _codes_from_payload(payload)
    assert "无效" in text

    image = _texture()
    shifted = _v21_stereo(
        tmp_path / "align",
        left_image=image,
        right_image=_texture(shift_y=20),
    )
    result, text, payload = _cli_inspect(shifted, json_path=tmp_path / "align_off.json")
    assert "LEROBOT_STEREO_ALIGNMENT" not in _codes_from_payload(payload)
    assert payload["stereo"]["decode_media"] is False
    result, text, payload = _cli_inspect(shifted, "--decode", json_path=tmp_path / "align_on.json")
    assert result.exit_code == 0, text
    assert "LEROBOT_STEREO_ALIGNMENT" in _codes_from_payload(payload)
    assert payload["stereo"]["decode_media"] is True
    assert any(token in text for token in ("错位告警", "通过", "匹配不足待定"))

    v30 = _v30_stereo(tmp_path / "v30s", frames=8, right_to=0.4)
    result, text, payload = _cli_inspect(v30, json_path=tmp_path / "v30s.json")
    assert result.exit_code == 0, text
    assert "LEROBOT_STEREO_BOUNDARY_MISMATCH" in _codes_from_payload(payload)


def test_cli_signal_near_frozen_all_zero_and_dual_threshold_spike(tmp_path: Path) -> None:
    frozen = _create_synthetic_v30_dataset(
        tmp_path / "near_frozen", episode_lengths=[40, 40, 40], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(frozen))
    actions = table.column("action").to_pylist()
    start, end = _episode_row_slice(table, 0)
    hold = actions[start][0]
    for i in range(start, end):
        actions[i] = [hold + (i - start) * 1e-4, actions[i][1]]
    _rewrite_v30_column(frozen, "action", actions)
    result, text, payload = _cli_inspect(frozen, "--all", json_path=tmp_path / "frozen.json")
    assert result.exit_code == 0, text
    hit = next(item for item in payload["findings"] if item["code"] == "SIGNAL_NEAR_FROZEN")
    assert hit["severity"] == "WARN"
    assert hit["detail"]["episode_index"] == 0
    assert "feature" in hit["detail"]
    assert "SIGNAL_NEAR_FROZEN" in text or "接近冻结" in text

    zeros = _create_synthetic_v30_dataset(
        tmp_path / "all_zero", episode_lengths=[16, 16, 16], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(zeros))
    actions = [[0.0, 0.0] for _ in table.column("action").to_pylist()]
    _rewrite_v30_column(zeros, "action", actions)
    result, text, payload = _cli_inspect(zeros, "--all", json_path=tmp_path / "zero.json")
    assert "SIGNAL_ALL_ZERO" in _codes_from_payload(payload)
    hit = next(item for item in payload["findings"] if item["code"] == "SIGNAL_ALL_ZERO")
    assert hit["detail"]["episode_index"] in {0, 1, 2}
    assert hit["detail"]["feature"] == "action"

    spike = _create_synthetic_v30_dataset(
        tmp_path / "spike", episode_lengths=[24, 24, 24], video_keys=[]
    )
    table = pq.read_table(_v30_data_path(spike))
    actions = table.column("action").to_pylist()
    start, _ = _episode_row_slice(table, 0)
    actions[start + 10] = [actions[start + 10][0] + 80.0, actions[start + 10][1]]
    _rewrite_v30_column(spike, "action", actions)
    result, text, payload = _cli_inspect(spike, "--all", json_path=tmp_path / "spike.json")
    hit = next(item for item in payload["findings"] if item["code"] == "ACTION_SPIKE")
    assert hit["severity"] == "WARN"
    assert hit["detail"]["episode_index"] == 0
    assert "max_step" in hit["detail"]
    assert "abs_threshold" in hit["detail"]
    assert "ratio_threshold" in hit["detail"]
    assert "channels" in hit["detail"]
    assert "尖峰跳变" in text


def test_cli_integrity_fps_trajectory_and_audio(tmp_path: Path) -> None:
    fps_ds = _v21_with_video(tmp_path, "fps_v21")
    info_path = fps_ds / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["fps"] = 30
    feat = info["features"]["observation.images.top"]
    meta = feat.get("info") or feat.get("video_info") or {}
    meta["video.fps"] = 30
    if "info" in feat:
        feat["info"] = meta
    else:
        feat["video_info"] = meta
    info_path.write_text(json.dumps(info), encoding="utf-8")
    result, text, payload = _cli_inspect(fps_ds, json_path=tmp_path / "fps.json")
    assert result.exit_code == 0, text
    assert "VIDEO_REAL_FPS_MISMATCH" in _codes_from_payload(payload)
    assert "视频真实帧率" in text

    gaze = _v21_with_video(tmp_path, "gaze_v21")
    info_path = gaze / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"]["eye_gaze_predict"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "fps": 10.0,
        "coordinate_frame": "observation.images.top pixels",
    }
    info_path.write_text(json.dumps(info), encoding="utf-8")
    ts = [0.3 + i / 10.0 for i in range(6)]
    sidecar = gaze / "data" / "chunk-000" / "episode_000000" / "eye_gaze_predict.parquet"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "timestamp": ts,
            "episode_index": [0] * len(ts),
            "x": [10.0] * len(ts),
            "y": [12.0] * len(ts),
        }),
        sidecar,
    )
    result, text, payload = _cli_inspect(gaze, json_path=tmp_path / "gaze.json")
    missing = [item for item in payload["findings"] if item["code"] == "TRAJECTORY_FRAME_MISSING"]
    kinds = {item["detail"].get("kind") for item in missing}
    assert "head" in kinds and "tail" in kinds
    assert "辅助轨迹" in text

    gap = _v21_with_video(tmp_path, "gap_v21")
    sidecar = gap / "data" / "chunk-000" / "episode_000000" / "eye_gaze_predict.parquet"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "timestamp": [0.0, 0.1, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            "episode_index": [0] * 10,
            "x": [8.0] * 10,
            "y": [9.0] * 10,
        }),
        sidecar,
    )
    result, text, payload = _cli_inspect(gap, json_path=tmp_path / "gap.json")
    assert "TRAJECTORY_TIMESTAMP_GAP" in _codes_from_payload(payload)

    oob = _v21_with_video(tmp_path, "oob_v21")
    table_path = oob / "data" / "chunk-000" / "episode_000000.parquet"
    table = pq.read_table(table_path)
    gaze_xy = [[10.0, 10.0] for _ in range(table.num_rows)]
    gaze_xy[3] = [1000.0, 10.0]
    table = table.append_column(
        "observation.gaze", pa.array(gaze_xy, type=pa.list_(pa.float32(), 2))
    )
    pq.write_table(table, table_path)
    info_path = oob / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"]["observation.gaze"] = {
        "dtype": "float32",
        "shape": [2],
        "names": ["x", "y"],
        "coordinate_frame": "observation.images.top pixels",
    }
    info_path.write_text(json.dumps(info), encoding="utf-8")
    result, text, payload = _cli_inspect(oob, json_path=tmp_path / "oob.json")
    assert "TRAJECTORY_COORD_OUT_OF_BOUNDS" in _codes_from_payload(payload)

    trunc = _v21_with_video(tmp_path, "wav_trunc")
    wav = trunc / "audio" / "episode_000000.wav"
    _write_wav(wav, duration_s=1.2)
    wav.write_bytes(wav.read_bytes()[: max(44, wav.stat().st_size // 3)])
    result, text, payload = _cli_inspect(trunc, json_path=tmp_path / "trunc.json")
    assert "AUDIO_WAV_TRUNCATED" in _codes_from_payload(payload)
    assert "音频" in text

    corrupt = _v21_with_video(tmp_path, "wav_corrupt")
    bad = corrupt / "audio" / "episode_000000.wav"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"this is not a wav file")
    result, text, payload = _cli_inspect(corrupt, json_path=tmp_path / "corrupt.json")
    assert "AUDIO_WAV_CORRUPT" in _codes_from_payload(payload)

    av_mis = _v21_with_video(tmp_path, "wav_av")
    _write_wav(av_mis / "audio" / "episode_000000.wav", duration_s=8.0)
    result, text, payload = _cli_inspect(av_mis, json_path=tmp_path / "av.json")
    assert "AUDIO_VIDEO_DURATION_MISMATCH" in _codes_from_payload(payload)
