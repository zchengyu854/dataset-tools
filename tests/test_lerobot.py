"""End-to-end tests for LeRobot v3.0 -> v2.1 conversion and v2.1/v3.0 inspection."""

from __future__ import annotations

import json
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
from dataset_tools.lerobot import (
    ConvertConfig,
    InspectConfig,
    VideoSplitMode,
    convert_lerobot_batch,
    convert_lerobot_dataset,
    inspect_lerobot_batch,
    inspect_lerobot_dataset,
)
from dataset_tools.lerobot.video import probe_video
from dataset_tools.models import Severity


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
    from dataset_tools.lerobot.video import canonical_codec_name

    lengths = episode_lengths or [10, 12, 8, 10, 10]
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
        for fi in range(ep_len):
            data_rows.append(
                {
                    "observation.state": [float(ep_idx), float(fi) * 0.1],
                    "action": [float(ep_idx) + 0.5, float(fi) * 0.2],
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
            ep_rec["stats/action/min"] = [float(ep_idx), 0.0]
            ep_rec["stats/action/max"] = [float(ep_idx) + 1.0, float(ep_len) * 0.2]
            ep_rec["stats/action/mean"] = [float(ep_idx) + 0.5, float(ep_len) * 0.1]
            ep_rec["stats/action/std"] = [0.1, 0.1]
            ep_rec["stats/action/count"] = [ep_len]

        episode_rows.append(ep_rec)

    pq.write_table(
        pa.Table.from_pylist(data_rows),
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
    (root / "meta" / "stats.json").write_text(
        json.dumps({"action": {"mean": [1.0, 0.5]}}, indent=2), encoding="utf-8"
    )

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
    assert report.total_frames == 50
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
    assert [e["length"] for e in eps] == [10, 12, 8, 10, 10]
    with jsonlines.open(dst / "meta" / "episodes_stats.jsonl") as r:
        ep_stats = list(r)
    assert len(ep_stats) == 5
    assert ep_stats[2]["stats"]["action"]["count"] == [8]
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
    lengths = [10, 12, 8, 10]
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
        tmp_path / "guard_ds", episode_lengths=[5, 5], video_keys=[]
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
        tmp_path / "v3_ds", episode_lengths=[6, 6, 6, 6, 6], video_keys=["observation.images.top"]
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
            episode_lengths=[5, 5, 5, 5],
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
        tmp_path / "cli_v3", episode_lengths=[6, 6, 6, 6], video_keys=["observation.images.top"]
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
        episode_lengths=[6, 6, 6],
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
        episode_lengths=[5, 5],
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


