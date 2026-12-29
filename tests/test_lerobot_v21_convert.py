"""Independent LeRobot v2.1 fixtures and regression tests for v2.1 -> v3.0 conversion."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import jsonlines
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset_tools.analysis.lerobot.inspect import inspect_lerobot_dataset
from dataset_tools.common.findings import Finding, Severity
from dataset_tools.convert.lerobot import convert_v2_to_v3 as convert_v2_mod
from dataset_tools.convert.lerobot.convert_v2_to_v3 import (
    aggregate_episode_stats,
    convert_v21_to_v30,
)
from dataset_tools.convert.lerobot.convert_v3_to_v2 import load_v30_episode_records, load_v30_tasks
from dataset_tools.convert.lerobot.pipeline import convert_lerobot_batch, convert_lerobot_dataset
from dataset_tools.convert.lerobot.schema import (
    ConvertConfig,
    InspectConfig,
    LeRobotInspectReport,
    VideoSplitMode,
)
from dataset_tools.convert.lerobot.video import concat_video_files, probe_video

PALETTE = [
    (220, 30, 30),
    (30, 220, 30),
    (30, 30, 220),
    (220, 220, 30),
    (220, 30, 220),
]


def _sha256_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _write_mp4(
    path: Path,
    n_frames: int,
    color: tuple[int, int, int],
    *,
    fps: float = 10.0,
    width: int = 64,
    height: int = 48,
    time_base: Fraction | None = None,
    gop: int = 1,
    bf: int = 0,
    start_pts: int = 0,
    vcodec: str = "libx264",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tb = time_base or Fraction(1, round(fps * 1000))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(vcodec, rate=Fraction(fps).limit_denominator(1001))
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = tb
        if vcodec == "libx264":
            stream.codec_context.options = {
                "preset": "ultrafast",
                "crf": "18",
                "g": str(gop),
                "keyint_min": str(gop),
                "bf": str(bf),
                "sc_threshold": "0",
            }
        else:
            stream.codec_context.gop_size = gop
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = color
        ticks = max(1, round((1 / float(tb)) / fps))
        for i in range(n_frames):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = start_pts + i * ticks
            frame.time_base = tb
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _decode_frames(path: Path) -> list[tuple[float, np.ndarray]]:
    frames: list[tuple[float, np.ndarray]] = []
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(video=0):
            ts = float(frame.pts * frame.time_base) if frame.pts is not None else float("nan")
            frames.append((ts, frame.to_ndarray(format="rgb24").mean(axis=(0, 1))))
    return frames


def create_v21_dataset(
    root: Path,
    *,
    episode_lengths: list[int] | None = None,
    fps: float = 10.0,
    video_keys: list[str] | None = None,
    include_stats: bool = True,
    include_stats_json: bool = False,
    tasks: list[str] | None = None,
    chunks_size: int = 1000,
    data_limit_mb: float | None = None,
    video_limit_mb: float | None = None,
    time_bases: list[Fraction] | None = None,
    gop: int = 1,
    bf: int = 0,
    start_pts: int = 0,
    custom_episode_fields: dict[int, dict] | None = None,
    image_feature: bool = False,
    video_info_key: str = "info",
) -> Path:
    """Build a native v2.1 dataset without going through the reverse converter."""
    lengths = episode_lengths or [6, 8, 5]
    vkeys = video_keys if video_keys is not None else []
    task_list = tasks or ["pick", "place"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)

    with jsonlines.open(root / "meta" / "tasks.jsonl", mode="w") as writer:
        for idx, task in enumerate(task_list):
            writer.write({"task_index": idx, "task": task})

    episodes = []
    stats_rows = []
    global_index = 0
    for ep_idx, length in enumerate(lengths):
        task_idx = ep_idx % len(task_list)
        states = [[float(ep_idx) + float(i) * 0.05, float(i) * 0.1] for i in range(length)]
        actions = [[float(ep_idx) + 0.5 + float(i) * 0.07, float(i) * 0.2] for i in range(length)]
        rows = {
            "observation.state": states,
            "action": actions,
            "episode_index": [ep_idx] * length,
            "frame_index": list(range(length)),
            "timestamp": [i / float(fps) for i in range(length)],
            "index": list(range(global_index, global_index + length)),
            "task_index": [task_idx] * length,
        }
        if image_feature:
            rows["observation.image.rgb"] = [
                {"bytes": bytes([ep_idx, i, 7]), "path": f"ep{ep_idx}_{i}.png"} for i in range(length)
            ]
        chunk = ep_idx // chunks_size
        data_path = root / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "observation.state": pa.array(states, type=pa.list_(pa.float32(), 2)),
            "action": pa.array(actions, type=pa.list_(pa.float32(), 2)),
            "episode_index": pa.array(rows["episode_index"], type=pa.int64()),
            "frame_index": pa.array(rows["frame_index"], type=pa.int64()),
            "timestamp": pa.array(rows["timestamp"], type=pa.float32()),
            "index": pa.array(rows["index"], type=pa.int64()),
            "task_index": pa.array(rows["task_index"], type=pa.int64()),
        }
        if image_feature:
            arrays["observation.image.rgb"] = pa.array(rows["observation.image.rgb"])
        pq.write_table(pa.table(arrays), data_path)

        rec = {"episode_index": ep_idx, "tasks": [task_list[task_idx]], "length": length}
        if custom_episode_fields and ep_idx in custom_episode_fields:
            rec.update(custom_episode_fields[ep_idx])
        episodes.append(rec)

        if include_stats:
            stats_rows.append(
                {
                    "episode_index": ep_idx,
                    "stats": {
                        "action": {
                            "min": np.asarray(actions, dtype=np.float64).min(axis=0).tolist(),
                            "max": np.asarray(actions, dtype=np.float64).max(axis=0).tolist(),
                            "mean": np.asarray(actions, dtype=np.float64).mean(axis=0).tolist(),
                            "std": np.asarray(actions, dtype=np.float64).std(axis=0).tolist(),
                            "count": [length],
                        },
                        "observation.state": {
                            "min": np.asarray(states, dtype=np.float64).min(axis=0).tolist(),
                            "max": np.asarray(states, dtype=np.float64).max(axis=0).tolist(),
                            "mean": np.asarray(states, dtype=np.float64).mean(axis=0).tolist(),
                            "std": np.asarray(states, dtype=np.float64).std(axis=0).tolist(),
                            "count": [length],
                        },
                        "next.done": {
                            "min": [False],
                            "max": [ep_idx == len(lengths) - 1],
                            "mean": [0.1],
                            "std": [0.3],
                            "count": [length],
                        },
                        "observation.images.top": {
                            "min": [[[0.1]], [[0.2]], [[0.3]]],
                            "max": [[[0.9]], [[0.8]], [[0.7]]],
                            "mean": [[[0.4]], [[0.5]], [[0.6]]],
                            "std": [[[0.1]], [[0.1]], [[0.1]]],
                            "count": [length],
                        },
                    },
                }
            )

        for cam_i, vk in enumerate(vkeys):
            tb = None
            if time_bases:
                tb = time_bases[ep_idx % len(time_bases)]
            vid = root / "videos" / f"chunk-{chunk:03d}" / vk / f"episode_{ep_idx:06d}.mp4"
            _write_mp4(
                vid,
                length,
                PALETTE[ep_idx % len(PALETTE)],
                fps=fps,
                time_base=tb,
                gop=gop,
                bf=bf,
                start_pts=start_pts,
            )
            _ = cam_i
        global_index += length

    with jsonlines.open(root / "meta" / "episodes.jsonl", mode="w") as writer:
        writer.write_all(episodes)
    if include_stats:
        with jsonlines.open(root / "meta" / "episodes_stats.jsonl", mode="w") as writer:
            writer.write_all(stats_rows)
    if include_stats_json:
        (root / "meta" / "stats.json").write_text(
            json.dumps({"action": {"mean": [999.0, 999.0]}}), encoding="utf-8"
        )

    features: dict = {
        "observation.state": {"dtype": "float32", "shape": [2]},
        "action": {"dtype": "float32", "shape": [2]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    if image_feature:
        features["observation.image.rgb"] = {"dtype": "image", "shape": [3]}
    for vk in vkeys:
        features[vk] = {
            "dtype": "video",
            "shape": [48, 64, 3],
            "names": ["height", "width", "channels"],
            video_info_key: {
                "video.fps": float(fps),
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.height": 48,
                "video.width": 64,
            },
        }
    info = {
        "codebase_version": "v2.1",
        "robot_type": "synthetic",
        "total_episodes": len(lengths),
        "total_frames": sum(lengths),
        "total_tasks": len(task_list),
        "total_videos": len(lengths) * len(vkeys),
        "total_chunks": math.ceil(len(lengths) / chunks_size) if lengths else 0,
        "chunks_size": chunks_size,
        "fps": fps,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            if vkeys
            else None
        ),
        "features": features,
    }
    if data_limit_mb is not None:
        info["data_files_size_in_mb"] = data_limit_mb
    if video_limit_mb is not None:
        info["video_files_size_in_mb"] = video_limit_mb
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (root / "images").mkdir(exist_ok=True)
    (root / "images" / "note.txt").write_text("keep-me", encoding="utf-8")
    return root


def test_independent_v21_numeric_and_video_convert(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "native_v21",
        episode_lengths=[12, 14, 16],
        video_keys=["observation.images.top", "observation.images.wrist"],
        include_stats_json=True,
        video_info_key="video_info",
    )
    dst = tmp_path / "native_v30"
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify_all=True, workers=2))
    assert report.overall_status == Severity.PASS
    assert report.total_frames == 42
    assert (dst / "meta" / "stats.json").is_file()
    stats = json.loads((dst / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert stats["action"]["count"] == [42]
    assert stats["action"]["mean"] != [999.0, 999.0]
    assert (dst / "images" / "note.txt").read_text(encoding="utf-8") == "keep-me"
    assert load_v30_tasks(dst) == [(0, "pick"), (1, "place")]

    table = pq.read_table(dst / "data" / "chunk-000" / "file-000.parquet")
    assert table.num_rows == 42
    assert table.column("index").to_pylist() == list(range(42))
    records = load_v30_episode_records(dst)
    assert [r["dataset_from_index"] for r in records] == [0, 12, 26]
    frames = _decode_frames(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(frames) == 42
    assert frames[0][1][0] > 150
    assert frames[12][1][1] > 150
    assert abs(frames[12][0] - 1.2) < 0.06


def test_stats_aggregation_weighted_and_bool_image() -> None:
    stats = {
        0: {
            "action": {
                "min": [0.0, 1.0],
                "max": [2.0, 3.0],
                "mean": [1.0, 2.0],
                "std": [0.0, 0.0],
                "count": [2],
            },
            "next.done": {
                "min": [False],
                "max": [False],
                "mean": [0.0],
                "std": [0.0],
                "count": [2],
            },
            "observation.image": {
                "min": [[[0.1]], [[0.2]], [[0.3]]],
                "max": [[[0.4]], [[0.5]], [[0.6]]],
                "mean": [[[0.2]], [[0.3]], [[0.4]]],
                "std": [[[0.0]], [[0.0]], [[0.0]]],
                "count": [2],
            },
        },
        1: {
            "action": {
                "min": [1.0, 0.0],
                "max": [4.0, 5.0],
                "mean": [3.0, 4.0],
                "std": [1.0, 1.0],
                "count": [6],
            },
            "next.done": {
                "min": [False],
                "max": [True],
                "mean": [0.5],
                "std": [0.5],
                "count": [6],
            },
            "observation.image": {
                "min": [[[0.0]], [[0.1]], [[0.2]]],
                "max": [[[0.9]], [[0.8]], [[0.7]]],
                "mean": [[[0.6]], [[0.5]], [[0.4]]],
                "std": [[[0.2]], [[0.2]], [[0.2]]],
                "count": [6],
            },
        },
    }
    agg = aggregate_episode_stats(stats, [0, 1])
    assert agg["action"]["count"] == [8]
    assert agg["action"]["mean"][0] == pytest.approx((2 * 1.0 + 6 * 3.0) / 8)
    expected_var = (2 * (0.0 + (1.0 - 2.5) ** 2) + 6 * (1.0 + (3.0 - 2.5) ** 2)) / 8
    assert agg["action"]["std"][0] == pytest.approx(math.sqrt(expected_var))
    assert agg["action"]["min"] == [0.0, 0.0]
    assert agg["action"]["max"] == [4.0, 5.0]
    assert agg["next.done"]["min"] == [False]
    assert agg["next.done"]["max"] == [True]
    assert agg["observation.image"]["min"][0][0][0] == pytest.approx(0.0)
    assert agg["observation.image"]["max"][2][0][0] == pytest.approx(0.7)


def test_missing_and_partial_stats(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "no_stats", include_stats=False, video_keys=[])
    dst = tmp_path / "no_stats_out"
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    assert report.overall_status == Severity.WARN
    codes = {f.code for f in report.findings}
    assert "EPISODE_STATS_MISSING" in codes
    assert "GLOBAL_STATS_UNAVAILABLE" in codes
    assert not (dst / "meta" / "stats.json").exists()

    src2 = create_v21_dataset(tmp_path / "partial", episode_lengths=[4, 4, 4], video_keys=[])
    stats_path = src2 / "meta" / "episodes_stats.jsonl"
    rows = list(jsonlines.open(stats_path))
    rows[0]["stats"] = {}
    with jsonlines.open(stats_path, mode="w") as writer:
        writer.write_all(rows)
    dst2 = tmp_path / "partial_out"
    report2 = convert_v21_to_v30(src2, dst2, ConvertConfig(verify_all=True))
    assert any(f.code == "GLOBAL_STATS_INCOMPLETE" for f in report2.findings)
    records = load_v30_episode_records(dst2)
    assert "stats/action/min" in records[1]
    assert records[0].get("stats/action/min") is None

    with pytest.raises(ValueError, match="strict"):
        convert_v21_to_v30(src2, tmp_path / "partial_strict", ConvertConfig(strict=True, verify=False))


def test_episode_schema_union_keeps_later_fields(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "schema",
        episode_lengths=[4, 4, 4],
        video_keys=[],
        custom_episode_fields={2: {"operator": "alice"}},
    )
    stats_path = src / "meta" / "episodes_stats.jsonl"
    rows = list(jsonlines.open(stats_path))
    rows[0]["stats"] = {}
    with jsonlines.open(stats_path, mode="w") as writer:
        writer.write_all(rows)
    dst = tmp_path / "schema_out"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    table = pq.read_table(next((dst / "meta" / "episodes").glob("chunk-*/file-*.parquet")))
    assert "stats/action/min" in table.column_names
    assert "operator" in table.column_names
    records = table.to_pylist()
    assert records[0]["stats/action/min"] is None
    assert records[1]["stats/action/min"] is not None
    assert records[2]["operator"] == "alice"


def test_concat_time_base_bframes_and_nonzero_pts(tmp_path: Path) -> None:
    a = tmp_path / "a.mp4"
    b = tmp_path / "b.mp4"
    _write_mp4(a, 10, (200, 0, 0), time_base=Fraction(1, 10), gop=10, bf=2)
    _write_mp4(b, 10, (0, 200, 0), time_base=Fraction(1, 90000), gop=10, bf=2)
    copy_out = tmp_path / "copy.mp4"
    copied_mixed = concat_video_files([a, b], copy_out, mode=VideoSplitMode.COPY)
    assert copied_mixed.method == "copy"
    frames = _decode_frames(copy_out)
    assert len(frames) == 20
    assert abs(frames[10][0] - 1.0) < 0.06
    assert frames[10][1][1] > 150
    auto_out = tmp_path / "auto.mp4"
    result = concat_video_files([a, b], auto_out, mode=VideoSplitMode.AUTO)
    assert result.method == "copy"
    frames = _decode_frames(auto_out)
    assert len(frames) == 20
    assert abs(frames[10][0] - 1.0) < 0.06
    assert frames[10][1][1] > 150

    c = tmp_path / "c.mp4"
    d = tmp_path / "d.mp4"
    _write_mp4(c, 10, (200, 0, 0), time_base=Fraction(1, 10000), gop=10, bf=2, start_pts=5000)
    _write_mp4(d, 10, (0, 0, 200), time_base=Fraction(1, 10000), gop=10, bf=2)
    merged = tmp_path / "merged.mp4"
    copied = concat_video_files([c, d], merged, mode=VideoSplitMode.COPY)
    assert copied.method == "copy"
    frames = _decode_frames(merged)
    assert [round(ts, 1) for ts, _ in frames] == [round(i / 10, 1) for i in range(20)]
    assert frames[0][1][0] > 150
    assert frames[10][1][2] > 150


def test_v21_mixed_time_base_conversion_preserves_timeline(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "mixed_tb",
        episode_lengths=[10, 10],
        video_keys=["observation.images.top"],
        time_bases=[Fraction(1, 10), Fraction(1, 90000)],
        gop=10,
        bf=2,
    )
    dst = tmp_path / "mixed_tb_out"
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify_all=True, workers=1))
    assert report.video_stats[0].episodes_copied == 2
    assert report.video_stats[0].episodes_reencoded == 0
    frames = _decode_frames(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(frames) == 20
    assert abs(frames[10][0] - 1.0) < 0.06
    records = load_v30_episode_records(dst)
    assert float(records[1]["videos/observation.images.top/from_timestamp"]) == 1.0


def test_batch_path_conflict_does_not_overwrite_sources(tmp_path: Path) -> None:
    parent = tmp_path / "datasets"
    train = create_v21_dataset(parent / "train", episode_lengths=[5, 5], video_keys=[])
    sibling = create_v21_dataset(parent / "train_v3.0", episode_lengths=[6, 6, 6], video_keys=[])
    info = json.loads((sibling / "meta" / "info.json").read_text(encoding="utf-8"))
    # Keep sibling as a distinct source dataset that occupies the default v3 output name.
    before_train = _sha256_tree(train)
    before_sibling = _sha256_tree(sibling)
    with pytest.raises(ValueError, match="path conflict"):
        convert_lerobot_batch(parent, config=ConvertConfig(overwrite=True, verify=False))
    assert _sha256_tree(train) == before_train
    assert _sha256_tree(sibling) == before_sibling
    assert info["total_frames"] == 18

    out_root = tmp_path / "out"
    other = create_v21_dataset(parent / "other", episode_lengths=[4], video_keys=[])
    with pytest.raises(ValueError, match="path conflict"):
        convert_lerobot_batch(
            parent,
            output_root=parent / "train",
            config=ConvertConfig(overwrite=True, verify=False),
        )
    assert other.is_dir()

    link_root = tmp_path / "links"
    link_root.mkdir()
    real = create_v21_dataset(tmp_path / "real_src", episode_lengths=[4, 4], video_keys=[])
    (link_root / "cam").symlink_to(real, target_is_directory=True)
    (link_root / "cam_alias").symlink_to(real, target_is_directory=True)
    before_real = _sha256_tree(real)
    with pytest.raises(ValueError, match="path conflict"):
        convert_lerobot_batch(link_root, config=ConvertConfig(overwrite=True, verify=False))
    assert _sha256_tree(real) == before_real
    assert out_root.exists() is False


def _create_native_v30_numeric(root: Path, lengths: list[int]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame({"task_index": [0]}, index=pd.Index(["native"], name="task")).to_parquet(
        root / "meta" / "tasks.parquet"
    )
    rows = []
    records = []
    index = 0
    for ep, length in enumerate(lengths):
        for fi in range(length):
            rows.append(
                {
                    "observation.state": [float(ep) + float(fi) * 0.05, float(fi) * 0.1],
                    "action": [float(ep) + 0.1 + float(fi) * 0.07, float(fi) * 0.2],
                    "episode_index": ep,
                    "frame_index": fi,
                    "timestamp": fi / 10.0,
                    "index": index,
                    "task_index": 0,
                }
            )
            index += 1
        records.append(
            {
                "episode_index": ep,
                "tasks": ["native"],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": index - length,
                "dataset_to_index": index,
            }
        )
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(
                    [row["observation.state"] for row in rows], type=pa.list_(pa.float32(), 2)
                ),
                "action": pa.array(
                    [row["action"] for row in rows], type=pa.list_(pa.float32(), 2)
                ),
                "episode_index": pa.array([row["episode_index"] for row in rows], type=pa.int64()),
                "frame_index": pa.array([row["frame_index"] for row in rows], type=pa.int64()),
                "timestamp": pa.array([row["timestamp"] for row in rows], type=pa.float32()),
                "index": pa.array([row["index"] for row in rows], type=pa.int64()),
                "task_index": pa.array([row["task_index"] for row in rows], type=pa.int64()),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(records),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    info = {
        "codebase_version": "v3.0",
        "total_episodes": len(lengths),
        "total_frames": sum(lengths),
        "total_tasks": 1,
        "chunks_size": 1000,
        "fps": 10,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2], "fps": 10},
            "action": {"dtype": "float32", "shape": [2], "fps": 10},
            "episode_index": {"dtype": "int64", "shape": [1], "fps": 10},
            "frame_index": {"dtype": "int64", "shape": [1], "fps": 10},
            "timestamp": {"dtype": "float32", "shape": [1], "fps": 10},
            "index": {"dtype": "int64", "shape": [1], "fps": 10},
            "task_index": {"dtype": "int64", "shape": [1], "fps": 10},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return root


def test_batch_non_conflicting_mixed_versions(tmp_path: Path) -> None:
    parent = tmp_path / "mixed"
    create_v21_dataset(parent / "alpha", episode_lengths=[4, 4], video_keys=[])
    _create_native_v30_numeric(parent / "beta", [3, 3])
    report = convert_lerobot_batch(
        parent, output_root=tmp_path / "mixed_out", config=ConvertConfig(verify=False)
    )
    assert report.total_datasets == 2
    assert report.fail_count == 0
    assert (tmp_path / "mixed_out" / "alpha" / "meta" / "info.json").is_file()
    assert (tmp_path / "mixed_out" / "beta" / "meta" / "info.json").is_file()


def test_transactional_verify_fail_keeps_existing_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = create_v21_dataset(tmp_path / "txn_src", episode_lengths=[4, 4], video_keys=[])
    dst = tmp_path / "txn_dst"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    before = _sha256_tree(dst)

    from dataset_tools.analysis.lerobot import inspect as inspect_mod

    def boom(*_args, **_kwargs):
        raise RuntimeError("injected verify crash")

    monkeypatch.setattr(inspect_mod, "inspect_lerobot_dataset", boom)
    with pytest.raises(RuntimeError, match="injected verify crash"):
        convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=True))
    assert _sha256_tree(dst) == before
    leftovers = list(tmp_path.glob(".txn_dst_*"))
    assert leftovers == []


def test_invalid_inputs_are_rejected(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "bad", episode_lengths=[4, 4], video_keys=[])
    episodes = list(jsonlines.open(src / "meta" / "episodes.jsonl"))
    episodes.append({"episode_index": 1, "tasks": ["pick"], "length": 4})
    with jsonlines.open(src / "meta" / "episodes.jsonl", mode="w") as writer:
        writer.write_all(episodes)
    with pytest.raises(ValueError, match="Duplicate episode_index"):
        convert_v21_to_v30(src, tmp_path / "bad_out", ConvertConfig(verify=False))

    src2 = create_v21_dataset(tmp_path / "bad_len", episode_lengths=[4, 4], video_keys=[])
    table = pq.read_table(src2 / "data" / "chunk-000" / "episode_000000.parquet")
    pq.write_table(table.slice(0, 3), src2 / "data" / "chunk-000" / "episode_000000.parquet")
    with pytest.raises(ValueError, match="parquet row count"):
        convert_v21_to_v30(src2, tmp_path / "bad_len_out", ConvertConfig(verify=False))

    src3 = create_v21_dataset(tmp_path / "missing", episode_lengths=[4], video_keys=[])
    (src3 / "data" / "chunk-000" / "episode_000000.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        convert_v21_to_v30(src3, tmp_path / "missing_out", ConvertConfig(verify=False))


def test_empty_episodes_and_tasks_are_rejected(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "empty_eps", episode_lengths=[4], video_keys=[])
    (src / "meta" / "episodes.jsonl").write_text("", encoding="utf-8")
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    info["total_episodes"] = 0
    info["total_frames"] = 0
    (src / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    dst = tmp_path / "empty_eps_out"
    with pytest.raises(ValueError, match="episodes jsonl is empty"):
        convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    assert not dst.exists()
    assert list(tmp_path.glob(".empty_eps_out_*")) == []

    src_tasks = create_v21_dataset(tmp_path / "empty_tasks", episode_lengths=[4], video_keys=[])
    (src_tasks / "meta" / "tasks.jsonl").write_text("", encoding="utf-8")
    info = json.loads((src_tasks / "meta" / "info.json").read_text(encoding="utf-8"))
    info["total_tasks"] = 0
    (src_tasks / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    dst_tasks = tmp_path / "empty_tasks_out"
    with pytest.raises(ValueError, match="tasks jsonl is empty"):
        convert_v21_to_v30(src_tasks, dst_tasks, ConvertConfig(verify=False))
    assert not dst_tasks.exists()
    assert list(tmp_path.glob(".empty_tasks_out_*")) == []


def test_source_data_path_cannot_escape_dataset_root(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "escape", episode_lengths=[4], video_keys=[])
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    info["data_path"] = "../outside_{episode_index}.parquet"
    (src / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes dataset root"):
        convert_v21_to_v30(src, tmp_path / "escape_out", ConvertConfig(verify=False))


def test_roundtrip_independent_v21_content(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "rt_v21",
        episode_lengths=[5, 7],
        video_keys=["observation.images.top"],
        image_feature=True,
    )
    mid = tmp_path / "rt_v30"
    convert_lerobot_dataset(src, mid, ConvertConfig(to_version="v3.0", verify_all=True))
    back = tmp_path / "rt_back"
    convert_lerobot_dataset(mid, back, ConvertConfig(to_version="v2.1", verify_all=True))
    src_table = pq.read_table(src / "data" / "chunk-000" / "episode_000001.parquet")
    back_table = pq.read_table(back / "data" / "chunk-000" / "episode_000001.parquet")
    assert src_table.column("action").to_pylist() == back_table.column("action").to_pylist()
    assert src_table.column("timestamp").to_pylist() == back_table.column("timestamp").to_pylist()
    src_frames = _decode_frames(
        src / "videos" / "chunk-000" / "observation.images.top" / "episode_000001.mp4"
    )
    back_frames = _decode_frames(
        back / "videos" / "chunk-000" / "observation.images.top" / "episode_000001.mp4"
    )
    assert len(src_frames) == len(back_frames) == 7
    assert back_frames[0][1][1] > 150


def test_episode_metadata_shards_follow_chunks_size(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "many",
        episode_lengths=[3, 3, 3, 3],
        video_keys=[],
        chunks_size=2,
    )
    dst = tmp_path / "many_out"
    convert_v21_to_v30(src, dst, ConvertConfig(verify_all=True))
    records = load_v30_episode_records(dst)
    assert [r["meta/episodes/chunk_index"] for r in records] == [0, 0, 0, 0]
    assert [r["meta/episodes/file_index"] for r in records] == [0, 0, 0, 0]
    assert (dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet").is_file()
    assert not (dst / "meta" / "episodes" / "chunk-001" / "file-000.parquet").exists()
    assert [r["dataset_to_index"] for r in records] == [3, 6, 9, 12]


def test_custom_path_template_and_multichunk(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "tmpl",
        episode_lengths=[4, 4, 4],
        video_keys=["observation.images.top"],
        chunks_size=2,
    )
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info_path.write_text(json.dumps(info), encoding="utf-8")
    dst = tmp_path / "tmpl_out"
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify_all=True))
    assert report.overall_status in {Severity.PASS, Severity.WARN}
    records = load_v30_episode_records(dst)
    assert records[2]["data/chunk_index"] in {0, 1}


def test_video_modes_and_non_keyframe_fallback(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "modes",
        episode_lengths=[6, 6],
        video_keys=["observation.images.top"],
        gop=1,
    )
    copy_out = tmp_path / "modes_copy"
    copy_report = convert_v21_to_v30(
        src, copy_out, ConvertConfig(video_mode=VideoSplitMode.COPY, verify_all=True, workers=1)
    )
    assert copy_report.video_stats[0].episodes_copied == 2

    re_out = tmp_path / "modes_re"
    re_report = convert_v21_to_v30(
        src, re_out, ConvertConfig(video_mode=VideoSplitMode.REENCODE, verify_all=True, workers=1)
    )
    assert re_report.video_stats[0].episodes_reencoded == 2
    frames = _decode_frames(re_out / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(frames) == 12
    assert frames[6][1][1] > 150


def test_h265_concat_when_supported(tmp_path: Path) -> None:
    try:
        av.codec.Codec("libx265", "w")
    except av.FFmpegError:
        pytest.skip("libx265 encoder unavailable")
    src = create_v21_dataset(
        tmp_path / "hevc",
        episode_lengths=[5, 5],
        video_keys=["observation.images.top"],
    )
    for vid in (src / "videos").rglob("*.mp4"):
        vid.unlink()
    for ep, color in enumerate(PALETTE[:2]):
        _write_mp4(
            src / "videos" / "chunk-000" / "observation.images.top" / f"episode_{ep:06d}.mp4",
            5,
            color,
            vcodec="libx265",
        )
    dst = tmp_path / "hevc_out"
    report = convert_v21_to_v30(
        src, dst, ConvertConfig(video_mode=VideoSplitMode.AUTO, verify_all=True, workers=1)
    )
    assert report.video_stats[0].episodes_total == 2
    assert probe_video(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4").frame_count == 10


def test_publish_rename_failure_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = create_v21_dataset(tmp_path / "roll_src", episode_lengths=[4, 4], video_keys=[])
    dst = tmp_path / "roll_dst"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    before = _sha256_tree(dst)

    orig_rename = Path.rename

    def flaky(self: Path, target: Path):
        if self.name.startswith(".roll_dst_tmp_"):
            raise OSError("injected rename failure")
        return orig_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(OSError, match="injected rename failure"):
        convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=False))
    assert dst.is_dir()
    assert _sha256_tree(dst) == before


def test_overwrite_false_and_true_preserves_source(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "ow_src", episode_lengths=[4, 5], video_keys=[])
    dst = tmp_path / "ow_dst"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    source_hash = _sha256_tree(src)
    with pytest.raises(FileExistsError):
        convert_v21_to_v30(src, dst, ConvertConfig(overwrite=False, verify=False))
    convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=False))
    assert _sha256_tree(src) == source_hash


def test_parquet_row_groups_are_not_per_episode(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "rg_src", episode_lengths=[8] * 20, video_keys=[])
    dst = tmp_path / "rg_dst"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    meta = pq.ParquetFile(dst / "data" / "chunk-000" / "file-000.parquet").metadata
    assert meta.num_rows == 160
    assert meta.num_row_groups == 1


def test_stats_quantiles_are_count_weighted(tmp_path: Path) -> None:
    stats = {
        0: {
            "action": {
                "min": [0.0],
                "max": [1.0],
                "mean": [0.5],
                "std": [0.1],
                "count": [2],
                "q50": [0.4],
            }
        },
        1: {
            "action": {
                "min": [0.0],
                "max": [2.0],
                "mean": [1.0],
                "std": [0.2],
                "count": [6],
                "q50": [1.2],
            }
        },
    }
    agg = aggregate_episode_stats(stats, [0, 1])
    assert agg["action"]["q50"][0] == pytest.approx((2 * 0.4 + 6 * 1.2) / 8)

    bad = {
        0: {
            "action": {
                "min": [0.0],
                "max": [1.0],
                "mean": [float("nan")],
                "std": [0.1],
                "count": [2],
            }
        }
    }
    with pytest.raises(ValueError, match="Non-finite"):
        aggregate_episode_stats(bad, [0])
    bad[0]["action"]["mean"] = [float("inf")]
    with pytest.raises(ValueError, match="Non-finite"):
        aggregate_episode_stats(bad, [0])
    bad[0]["action"]["mean"] = [0.5]
    bad[0]["action"]["count"] = [0]
    with pytest.raises(ValueError, match="Illegal count"):
        aggregate_episode_stats(bad, [0])


def test_partial_stats_middle_and_last_episode(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "mid_stats", episode_lengths=[4, 4, 4], video_keys=[])
    rows = list(jsonlines.open(src / "meta" / "episodes_stats.jsonl"))
    rows[1]["stats"] = {}
    rows[2]["stats"] = {}
    with jsonlines.open(src / "meta" / "episodes_stats.jsonl", mode="w") as writer:
        writer.write_all(rows)
    dst = tmp_path / "mid_stats_out"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    records = pq.read_table(next((dst / "meta" / "episodes").glob("chunk-*/file-*.parquet"))).to_pylist()
    assert records[0]["stats/action/min"] is not None
    assert records[1]["stats/action/min"] is None
    assert records[2]["stats/action/min"] is None


def test_incompatible_episode_metadata_types_fail(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "bad_meta",
        episode_lengths=[3, 3],
        video_keys=[],
        custom_episode_fields={0: {"operator": 1}, 1: {"operator": "alice"}},
    )
    with pytest.raises(ValueError, match="Incompatible episode metadata"):
        convert_v21_to_v30(src, tmp_path / "bad_meta_out", ConvertConfig(verify=False))


def test_non_integer_fps_and_long_concat_timeline(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "fps2997",
        episode_lengths=[12, 12, 12],
        fps=29.97,
        video_keys=["observation.images.top"],
        gop=6,
        bf=2,
    )
    dst = tmp_path / "fps2997_out"
    convert_v21_to_v30(src, dst, ConvertConfig(verify_all=True, workers=1))
    frames = _decode_frames(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(frames) == 36
    assert abs(frames[12][0] - 12 / 29.97) < 0.04
    assert abs(frames[-1][0] - 35 / 29.97) < 0.05
    records = load_v30_episode_records(dst)
    assert float(records[1]["videos/observation.images.top/from_timestamp"]) == pytest.approx(12 / 29.97)


def test_mixed_resolution_auto_warns_and_updates_info(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "mix_res",
        episode_lengths=[5, 5],
        video_keys=["observation.images.top"],
    )
    _write_mp4(
        src / "videos" / "chunk-000" / "observation.images.top" / "episode_000001.mp4",
        5,
        PALETTE[1],
        width=80,
        height=48,
    )
    dst = tmp_path / "mix_res_out"
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify=False, workers=1))
    assert report.video_stats[0].episodes_reencoded == 2
    assert any(f.code == "VIDEO_CONCAT_WARNING" for f in report.findings)
    info = json.loads((dst / "meta" / "info.json").read_text(encoding="utf-8"))
    probe = probe_video(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    video_meta = info["features"]["observation.images.top"]["info"]
    assert video_meta["video.width"] == probe.width
    assert video_meta["video.height"] == probe.height
    frames = _decode_frames(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(frames) == 10
    assert frames[5][1][1] > 150


def test_shard_threshold_and_oversized_episode(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "shard_eq", episode_lengths=[6, 6, 6], video_keys=[])
    sizes = [
        _parquet_uncompressed_mb(src / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        for i in range(3)
    ]
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["data_files_size_in_mb"] = sizes[0] + sizes[1]
    info_path.write_text(json.dumps(info), encoding="utf-8")
    dst = tmp_path / "shard_eq_out"
    convert_v21_to_v30(src, dst, ConvertConfig(verify_all=True))
    records = load_v30_episode_records(dst)
    assert records[0]["data/file_index"] == 0
    assert records[1]["data/file_index"] == 1
    assert (dst / "data" / "chunk-000" / "file-001.parquet").is_file()

    src2 = create_v21_dataset(tmp_path / "oversized", episode_lengths=[20], video_keys=[])
    info2 = json.loads((src2 / "meta" / "info.json").read_text(encoding="utf-8"))
    info2["data_files_size_in_mb"] = 0.000001
    (src2 / "meta" / "info.json").write_text(json.dumps(info2), encoding="utf-8")
    dst2 = tmp_path / "oversized_out"
    convert_v21_to_v30(src2, dst2, ConvertConfig(verify_all=True))
    table = pq.read_table(dst2 / "data" / "chunk-000" / "file-000.parquet")
    assert table.num_rows == 20


def test_cameras_can_have_different_shard_boundaries(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "cam_shard",
        episode_lengths=[8, 8, 8],
        video_keys=["observation.images.top", "observation.images.wrist"],
    )
    wrist = src / "videos" / "chunk-000" / "observation.images.wrist"
    for ep, color in enumerate(PALETTE[:3]):
        _write_mp4(wrist / f"episode_{ep:06d}.mp4", 8, color, width=160, height=120)
    top_sizes = [
        (src / "videos" / "chunk-000" / "observation.images.top" / f"episode_{i:06d}.mp4").stat().st_size
        / (1024 * 1024)
        for i in range(3)
    ]
    wrist_sizes = [
        (wrist / f"episode_{i:06d}.mp4").stat().st_size / (1024 * 1024) for i in range(3)
    ]
    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    # Keep two small top videos in one shard, but force the larger wrist videos apart.
    info["video_files_size_in_mb"] = max(sum(top_sizes[:2]) + 1e-6, wrist_sizes[0] + 1e-6)
    info_path.write_text(json.dumps(info), encoding="utf-8")
    dst = tmp_path / "cam_shard_out"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False, workers=1))
    records = load_v30_episode_records(dst)
    top_files = [r["videos/observation.images.top/file_index"] for r in records]
    wrist_files = [r["videos/observation.images.wrist/file_index"] for r in records]
    assert top_files[0] == top_files[1]
    assert wrist_files[0] != wrist_files[1]


def test_verify_fail_and_write_errors_keep_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = create_v21_dataset(
        tmp_path / "fail_src",
        episode_lengths=[4, 4],
        video_keys=["observation.images.top"],
    )
    dst = tmp_path / "fail_dst"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    before = _sha256_tree(dst)

    from dataset_tools.analysis.lerobot import inspect as inspect_mod

    def fail_inspect(*_args, **_kwargs):
        return LeRobotInspectReport(
            dataset_name="fail_dst",
            dataset_path=str(dst),
            generated_at="t",
            overall_status=Severity.FAIL,
            findings=[
                Finding(code="INJECTED", severity=Severity.FAIL, category="verify", message="fail")
            ],
        )

    monkeypatch.setattr(inspect_mod, "inspect_lerobot_dataset", fail_inspect)
    report = convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=True))
    assert report.overall_status == Severity.FAIL
    assert report.published is False
    assert report.output_path == str(dst)
    assert any(f.code == "CONVERT_OUTPUT_UNPUBLISHED" for f in report.findings)
    assert _sha256_tree(dst) == before
    assert list(tmp_path.glob(".fail_dst_*")) == []

    monkeypatch.undo()
    from dataset_tools.convert.lerobot import convert_v2_to_v3 as conv

    def boom_video(*_args, **_kwargs):
        raise RuntimeError("injected video failure")

    monkeypatch.setattr(conv, "concat_video_files", boom_video)
    with pytest.raises(RuntimeError, match="injected video failure"):
        convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=False, workers=1))
    assert _sha256_tree(dst) == before

    monkeypatch.undo()

    def boom_meta(*_args, **_kwargs):
        raise RuntimeError("injected metadata failure")

    monkeypatch.setattr(conv, "_write_episode_metadata", boom_meta)
    with pytest.raises(RuntimeError, match="injected metadata failure"):
        convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=False))
    assert _sha256_tree(dst) == before

    monkeypatch.undo()
    orig_writer = pq.ParquetWriter

    class BoomWriter:
        def __init__(self, *args, **kwargs):
            raise OSError("injected parquet failure")

    monkeypatch.setattr(pq, "ParquetWriter", BoomWriter)
    with pytest.raises(OSError, match="injected parquet failure"):
        convert_v21_to_v30(src, dst, ConvertConfig(overwrite=True, verify=False))
    assert _sha256_tree(dst) == before
    monkeypatch.setattr(pq, "ParquetWriter", orig_writer)
    assert list(tmp_path.glob(".fail_dst_*")) == []


def test_av1_v21_concat_when_supported(tmp_path: Path) -> None:
    try:
        av.codec.Codec("libsvtav1", "w")
    except av.FFmpegError:
        pytest.skip("libsvtav1 encoder unavailable")
    src = create_v21_dataset(
        tmp_path / "av1",
        episode_lengths=[5, 5],
        video_keys=["observation.images.top"],
    )
    for vid in (src / "videos").rglob("*.mp4"):
        vid.unlink()
    for ep, color in enumerate(PALETTE[:2]):
        _write_mp4(
            src / "videos" / "chunk-000" / "observation.images.top" / f"episode_{ep:06d}.mp4",
            5,
            color,
            vcodec="libsvtav1",
        )
    dst = tmp_path / "av1_out"
    report = convert_v21_to_v30(
        src, dst, ConvertConfig(video_mode=VideoSplitMode.AUTO, verify_all=True, workers=1)
    )
    assert report.video_stats[0].episodes_total == 2
    frames = _decode_frames(dst / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4")
    assert len(frames) == 10
    assert frames[5][1][1] > 150


def test_roundtrip_v30_to_v21_to_v30_native(tmp_path: Path) -> None:
    src = _create_native_v30_numeric(tmp_path / "native_v30", [12, 14])
    mid = tmp_path / "native_v21"
    convert_lerobot_dataset(src, mid, ConvertConfig(to_version="v2.1", verify_all=True))
    back = tmp_path / "native_v30_back"
    convert_lerobot_dataset(mid, back, ConvertConfig(to_version="v3.0", verify_all=True))
    src_table = pq.read_table(src / "data" / "chunk-000" / "file-000.parquet")
    back_table = pq.read_table(back / "data" / "chunk-000" / "file-000.parquet")
    assert src_table.column("action").to_pylist() == back_table.column("action").to_pylist()
    assert src_table.column("timestamp").to_pylist() == back_table.column("timestamp").to_pylist()
    assert src_table.column("index").to_pylist() == back_table.column("index").to_pylist()


def test_verify_fail_first_conversion_reports_unpublished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = create_v21_dataset(tmp_path / "first_fail_src", episode_lengths=[4, 4], video_keys=[])
    dst = tmp_path / "first_fail_dst"

    from dataset_tools.analysis.lerobot import inspect as inspect_mod

    def fail_inspect(*_args, **_kwargs):
        return LeRobotInspectReport(
            dataset_name="first_fail_dst",
            dataset_path=str(dst),
            generated_at="t",
            overall_status=Severity.FAIL,
            findings=[
                Finding(code="INJECTED", severity=Severity.FAIL, category="verify", message="fail")
            ],
        )

    monkeypatch.setattr(inspect_mod, "inspect_lerobot_dataset", fail_inspect)
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify=True))
    assert report.overall_status == Severity.FAIL
    assert report.published is False
    assert report.output_path == ""
    assert not dst.exists()
    assert any(f.code == "CONVERT_OUTPUT_UNPUBLISHED" for f in report.findings)

    from typer.testing import CliRunner

    from dataset_tools.cli import app

    runner = CliRunner()
    cli_dst = tmp_path / "first_fail_cli"
    result = runner.invoke(app, ["lerobot", "convert", str(src), "-o", str(cli_dst)])
    assert result.exit_code == 1, result.output
    assert not cli_dst.exists()


def test_root_ancillary_files_survive_roundtrip(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "ancillary_src",
        episode_lengths=[4, 4],
        video_keys=[],
        image_feature=True,
    )
    (src / "README.md").write_text("dataset card\n", encoding="utf-8")
    (src / ".gitattributes").write_text("*.parquet filter=lfs\n", encoding="utf-8")
    images = src / "images" / "observation.images.top"
    images.mkdir(parents=True)
    (images / "frame.png").write_bytes(b"png")

    mid = tmp_path / "ancillary_v30"
    convert_lerobot_dataset(src, mid, ConvertConfig(to_version="v3.0", verify=False))
    assert (mid / "README.md").read_text(encoding="utf-8") == "dataset card\n"
    assert (mid / ".gitattributes").read_text(encoding="utf-8") == "*.parquet filter=lfs\n"
    assert (mid / "images" / "observation.images.top" / "frame.png").read_bytes() == b"png"

    back = tmp_path / "ancillary_v21"
    convert_lerobot_dataset(mid, back, ConvertConfig(to_version="v2.1", verify=False))
    assert (back / "README.md").read_text(encoding="utf-8") == "dataset card\n"
    assert (back / ".gitattributes").read_text(encoding="utf-8") == "*.parquet filter=lfs\n"
    assert (back / "images" / "observation.images.top" / "frame.png").read_bytes() == b"png"


def test_probe_display_timestamps_follow_decode_order(tmp_path: Path) -> None:
    path = tmp_path / "bframes.mp4"
    _write_mp4(path, 12, (20, 40, 60), gop=12, bf=2)
    probe = probe_video(path, collect_timestamps=True)
    decoded = [ts for ts, _ in _decode_frames(path)]
    assert probe.display_timestamps is not None
    assert list(probe.display_timestamps) == decoded
    assert decoded == sorted(decoded)


def _assert_official_tasks_parquet(path: Path, expected: list[tuple[int, str]]) -> None:
    frame = pd.read_parquet(path)
    texts = [text for _, text in expected]
    assert list(frame.index) == texts
    assert list(frame.columns) == ["task_index"]
    table = pq.read_table(path)
    assert table.column_names == ["task_index", "__index_level_0__"]
    for task_index, text in expected:
        assert text in frame.index
        assert int(frame.loc[text, "task_index"]) == task_index
    assert load_v30_tasks(path.parent.parent) == expected


def test_v21_to_v30_writes_official_tasks_parquet_index(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "tasks_src",
        episode_lengths=[4, 4, 4],
        video_keys=[],
        tasks=["pick", "place"],
    )
    dst = tmp_path / "tasks_v30"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    _assert_official_tasks_parquet(dst / "meta" / "tasks.parquet", [(0, "pick"), (1, "place")])


def test_duplicate_task_text_fails_v21_to_v30(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "dup_tasks",
        episode_lengths=[4, 4],
        video_keys=[],
        tasks=["same", "same"],
    )
    with pytest.raises(ValueError, match="Duplicate task text"):
        convert_v21_to_v30(src, tmp_path / "dup_out", ConvertConfig(verify=False))


def test_load_and_inspect_accept_official_and_legacy_tasks_parquet(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "legacy_src", episode_lengths=[12, 12], video_keys=[])
    official = tmp_path / "legacy_v30"
    convert_v21_to_v30(src, official, ConvertConfig(verify_all=True))
    assert inspect_lerobot_dataset(official, InspectConfig(check_all_episodes=True)).overall_status == (
        Severity.PASS
    )
    assert load_v30_tasks(official) == [(0, "pick"), (1, "place")]

    legacy = tmp_path / "legacy_task_col"
    convert_v21_to_v30(src, legacy, ConvertConfig(verify=False, overwrite=True))
    pq.write_table(
        pa.table(
            {
                "task_index": pa.array([0, 1], type=pa.int64()),
                "task": pa.array(["pick", "place"], type=pa.string()),
            }
        ),
        legacy / "meta" / "tasks.parquet",
    )
    assert load_v30_tasks(legacy) == [(0, "pick"), (1, "place")]
    assert inspect_lerobot_dataset(legacy, InspectConfig(check_all_episodes=True)).overall_status == (
        Severity.PASS
    )


def test_tasks_parquet_roundtrip_keeps_official_index(tmp_path: Path) -> None:
    src = create_v21_dataset(tmp_path / "rt_src", episode_lengths=[4, 5], video_keys=[])
    mid = tmp_path / "rt_v30"
    back = tmp_path / "rt_v21"
    again = tmp_path / "rt_v30_again"
    convert_lerobot_dataset(src, mid, ConvertConfig(to_version="v3.0", verify=False))
    convert_lerobot_dataset(mid, back, ConvertConfig(to_version="v2.1", verify=False))
    convert_lerobot_dataset(back, again, ConvertConfig(to_version="v3.0", verify=False))
    _assert_official_tasks_parquet(again / "meta" / "tasks.parquet", [(0, "pick"), (1, "place")])


def test_v21_to_v30_no_verify_does_not_decode_output_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = create_v21_dataset(
        tmp_path / "nodecode_src",
        episode_lengths=[6, 6],
        video_keys=["observation.images.top"],
        gop=6,
        bf=2,
    )

    def _boom(path: Path) -> tuple[float, ...]:
        raise AssertionError(f"decode_display_timestamps called for {path}")

    monkeypatch.setattr("dataset_tools.convert.lerobot.video.decode_display_timestamps", _boom)
    dst = tmp_path / "nodecode_v30"
    report = convert_v21_to_v30(src, dst, ConvertConfig(verify=False, workers=1))
    assert report.video_stats[0].episodes_copied == 2


def _rewrite_video_timestamps(path: Path, *, shift_ticks: int = 0, gap_after: int | None = None) -> None:
    tmp = path.with_name(path.stem + "_rewritten.mp4")
    with av.open(str(path), mode="r") as inp:
        in_stream = inp.streams.video[0]
        time_base = in_stream.time_base
        fps = float(in_stream.average_rate or 10)
        gap_ticks = round((2.0 / fps) / float(time_base)) if time_base else 0
        with av.open(str(tmp), mode="w") as out:
            out_stream = out.add_stream_from_template(in_stream, opaque=True)
            out_stream.time_base = time_base
            seen = 0
            for pkt in inp.demux(in_stream):
                if pkt.dts is None:
                    continue
                extra = shift_ticks
                if gap_after is not None and seen >= gap_after:
                    extra += gap_ticks
                pts = pkt.pts if pkt.pts is not None else pkt.dts
                pkt.pts = pts + extra
                pkt.dts = pkt.dts + extra
                pkt.stream = out_stream
                out.mux(pkt)
                seen += 1
    path.unlink()
    tmp.rename(path)


def _convert_with_rewritten_concat(src: Path, dst: Path, monkeypatch: pytest.MonkeyPatch, **rewrite):
    original = convert_v2_mod.concat_video_files

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        _rewrite_video_timestamps(result.dest_path, **rewrite)
        return replace(result, output_probe=None)

    monkeypatch.setattr(convert_v2_mod, "concat_video_files", wrapped)
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False, workers=1))


def test_shifted_or_gapped_output_timestamps_fail_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = create_v21_dataset(
        tmp_path / "bad_ts_src",
        episode_lengths=[8, 8],
        video_keys=["observation.images.top"],
    )
    with pytest.raises(RuntimeError, match="timestamp|video bounds"):
        _convert_with_rewritten_concat(src, tmp_path / "shifted", monkeypatch, shift_ticks=5000)

    src2 = create_v21_dataset(
        tmp_path / "gap_ts_src",
        episode_lengths=[8, 8],
        video_keys=["observation.images.top"],
    )
    with pytest.raises(RuntimeError, match="timestamp|video bounds"):
        _convert_with_rewritten_concat(src2, tmp_path / "gapped", monkeypatch, gap_after=3)


def test_schema_mismatch_closes_all_parquet_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = create_v21_dataset(tmp_path / "schema_src", episode_lengths=[4, 4], video_keys=[])
    good_ep1 = pq.read_table(src / "data" / "chunk-000" / "episode_000001.parquet")
    bad = good_ep1.set_column(
        good_ep1.schema.get_field_index("action"),
        "action",
        pa.array([[1, 2], [3, 4], [5, 6], [7, 8]], type=pa.list_(pa.int64())),
    )
    pq.write_table(bad, src / "data" / "chunk-000" / "episode_000001.parquet")

    real = pq.ParquetFile
    counts = {"open": 0, "close": 0}

    class CountingParquetFile:
        def __init__(self, *args, **kwargs):
            counts["open"] += 1
            self._inner = real(*args, **kwargs)

        def close(self):
            counts["close"] += 1
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(convert_v2_mod.pq, "ParquetFile", CountingParquetFile)
    with pytest.raises(ValueError, match="schema mismatch"):
        convert_v21_to_v30(src, tmp_path / "schema_bad", ConvertConfig(verify=False))
    assert counts["open"] == counts["close"]
    assert counts["open"] >= 2

    pq.write_table(good_ep1, src / "data" / "chunk-000" / "episode_000001.parquet")
    counts["open"] = 0
    counts["close"] = 0
    report = convert_v21_to_v30(src, tmp_path / "schema_ok", ConvertConfig(verify=False))
    assert report.total_episodes == 2
    assert counts["open"] == counts["close"]
    assert counts["open"] >= 2


def _parquet_uncompressed_mb(path: Path) -> float:
    metadata = pq.read_metadata(path)
    total = 0
    for row_group in range(metadata.num_row_groups):
        group = metadata.row_group(row_group)
        for column in range(group.num_columns):
            total += group.column(column).total_uncompressed_size
    return total / (1024 * 1024)


def test_data_shard_rollover_uses_uncompressed_parquet_size(tmp_path: Path) -> None:
    src = create_v21_dataset(
        tmp_path / "uncomp_src",
        episode_lengths=[80, 80, 80],
        video_keys=[],
    )
    for ep in range(3):
        path = src / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"
        table = pq.read_table(path)
        blob = pa.array(["compressible-payload-" + ("x" * 20000)] * table.num_rows)
        pq.write_table(table.append_column("blob", blob), path)

    compressed = [
        (src / "data" / "chunk-000" / f"episode_{i:06d}.parquet").stat().st_size / (1024 * 1024)
        for i in range(3)
    ]
    uncompressed = [
        _parquet_uncompressed_mb(src / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        for i in range(3)
    ]
    limit = (uncompressed[0] + uncompressed[1]) * 0.99
    assert compressed[0] + compressed[1] + compressed[2] < limit
    assert uncompressed[0] + uncompressed[1] >= limit

    info_path = src / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["data_files_size_in_mb"] = limit
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    dst = tmp_path / "uncomp_v30"
    convert_v21_to_v30(src, dst, ConvertConfig(verify=False))
    records = load_v30_episode_records(dst)
    assert [int(rec["data/file_index"]) for rec in records] == [0, 1, 2]


def _optional_dataset_dir(env_name: str) -> Path | None:
    raw = os.getenv(env_name)
    return Path(raw) if raw else None


PUSHT_V21 = _optional_dataset_dir("LEROBOT_PUSHT_V21_DIR")
PUSHT_V30 = _optional_dataset_dir("LEROBOT_PUSHT_V30_DIR")


@pytest.mark.skipif(
    PUSHT_V21 is None
    or PUSHT_V30 is None
    or not PUSHT_V21.is_dir()
    or not PUSHT_V30.is_dir(),
    reason="official pusht missing",
)
def test_pusht_v21_to_v30_tasks_and_single_data_shard(tmp_path: Path) -> None:
    assert PUSHT_V21 is not None and PUSHT_V30 is not None
    before = _sha256_tree(PUSHT_V21)
    dst = tmp_path / "pusht_v30"
    convert_lerobot_dataset(PUSHT_V21, dst, ConvertConfig(to_version="v3.0", verify=False))
    official = pd.read_parquet(PUSHT_V30 / "meta" / "tasks.parquet")
    got = pd.read_parquet(dst / "meta" / "tasks.parquet")
    assert list(got.index) == list(official.index)
    assert list(got.columns) == ["task_index"]
    text = str(official.index[0])
    assert text in got.index
    assert int(got.loc[text, "task_index"]) == int(official.loc[text, "task_index"])
    records = load_v30_episode_records(dst)
    assert len(records) == 206
    assert [int(rec["data/file_index"]) for rec in records] == [0] * 206
    assert _sha256_tree(PUSHT_V21) == before
    info = json.loads((PUSHT_V21 / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v2.1"

