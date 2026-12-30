"""Tests for Stage 1 universal raw dataset content inspection (`dtools inspect`)."""

from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import shlex
import struct
import subprocess
import sys
import termios
from io import StringIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from rich.console import Console
from test_stereo_audit import _write_mp4
from typer.testing import CliRunner

from dataset_tools import RawInspectConfig, inspect_raw_dataset
from dataset_tools.analysis.stereo.projection import check_dataset_projection, check_projection
from dataset_tools.basic.models import ModalityCategory
from dataset_tools.basic.probes import probe_video_fast
from dataset_tools.cli import app
from dataset_tools.report.basic import render_raw_inspect_report

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _flat(text: str) -> str:
    return re.sub(r"[\s│┃|]+", "", _plain(text))


def _render_plain(report) -> str:
    buf = StringIO()
    render_raw_inspect_report(report, console=Console(file=buf, color_system=None, width=120))
    return buf.getvalue()


def _write_kalibr_yaml(path: Path, width: int = 320, height: int = 240, baseline: float = 0.12) -> None:
    data = {
        "cam0": {
            "camera_model": "pinhole",
            "distortion_model": "radtan",
            "intrinsics": [280.0, 280.0, width / 2.0, height / 2.0],
            "distortion_coeffs": [-0.05, 0.01, 0.0, 0.0],
            "resolution": [width, height],
        },
        "cam1": {
            "camera_model": "pinhole",
            "distortion_model": "radtan",
            "intrinsics": [280.0, 280.0, width / 2.0, height / 2.0],
            "distortion_coeffs": [-0.05, 0.01, 0.0, 0.0],
            "resolution": [width, height],
            "T_cn_cnm1": [
                [1.0, 0.0, 0.0, -baseline],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def _build_rich_multimodal_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)

    # 1. Video
    (root / "videos").mkdir()
    frames = [np.full((64, 96, 3), i * 10, dtype=np.uint8) for i in range(12)]
    _write_mp4(root / "videos" / "clip.mp4", frames, fps=30)

    # 2. RGB images & 16-bit depth image
    (root / "rgb").mkdir()
    for i in range(4):
        Image.fromarray(np.full((48, 64, 3), 80 + i * 10, dtype=np.uint8), mode="RGB").save(
            root / "rgb" / f"{i:04d}.png"
        )
    (root / "depth").mkdir()
    depth_arr = np.zeros((48, 64), dtype=np.uint16)
    depth_arr[10:40, 10:50] = 1500
    depth_arr[20:30, 20:35] = 3200
    Image.fromarray(depth_arr).save(root / "depth" / "0000.png")

    # 3. Parquet, CSV, Excel
    (root / "tables").mkdir()
    pq.write_table(
        pa.table({"frame_id": [0, 1, 2, 3], "speed": [0.1, 0.2, 0.3, 0.4], "label": ["a", "b", "c", "d"]}),
        root / "tables" / "metrics.parquet",
    )
    (root / "tables" / "records.csv").write_text(
        "id,name,score\n1,alpha,9.5\n2,beta,8.0\n3,gamma,7.25\n",
        encoding="utf-8",
    )
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "summary"
    ws.append(["episode", "status", "frames"])
    ws.append([0, "ok", 100])
    ws.append([1, "ok", 120])
    wb.save(root / "tables" / "sheet.xlsx")

    # 4. Structured: JSON, JSONL, YAML, XML
    (root / "meta").mkdir()
    (root / "meta" / "config.json").write_text(
        json.dumps({"env": "sim", "camera": {"fps": 30, "exposure": 12.5}, "tags": ["a", "b"]}),
        encoding="utf-8",
    )
    (root / "meta" / "episodes.jsonl").write_text(
        '{"episode_index": 0, "length": 100}\n{"episode_index": 1, "length": 120}\n',
        encoding="utf-8",
    )
    (root / "meta" / "params.yaml").write_text("robot: arm_v2\njoints: [j1, j2, j3]\n", encoding="utf-8")
    (root / "meta" / "scene.xml").write_text(
        '<scene version="1.0"><object id="1"/><object id="2"/><light name="sun"/></scene>',
        encoding="utf-8",
    )

    # 5. NumPy .npy & .npz
    (root / "tensors").mkdir()
    np.save(root / "tensors" / "poses.npy", np.linspace(0.0, 10.0, 12, dtype=np.float32).reshape(3, 4))
    np.savez(
        root / "tensors" / "bundle.npz",
        actions=np.ones((5, 7), dtype=np.float32),
        states=np.zeros((5, 14), dtype=np.float64),
    )

    # 6. Calibration & Timestamps
    _write_kalibr_yaml(root / "camchain.yaml", width=96, height=64, baseline=0.12)
    (root / "timestamps.csv").write_text(
        "timestamp_ms\n1000.0\n1033.333\n1066.667\n1100.0\n",
        encoding="utf-8",
    )

    # 7. Plain text & Other / Unparsed & Empty & Hidden
    (root / "notes.txt").write_text("Dataset notes line 1\nSecond line\n", encoding="utf-8")
    (root / "extra").mkdir()
    (root / "extra" / "raw.h5").write_bytes(b"fake-hdf5-bytes")
    (root / "extra" / "cloud.pcd").write_bytes(b"fake-pcd-bytes")
    (root / "extra" / "empty.bin").write_bytes(b"")
    (root / ".hidden_marker").write_text("ignore me", encoding="utf-8")

    return root


def test_multimodal_full_enumeration(tmp_path: Path):
    ds = _build_rich_multimodal_dir(tmp_path / "rich_ds")
    report = inspect_raw_dataset(ds)

    assert report.input_kind == "directory"
    assert report.skipped_hidden_files == 1
    assert sum(c.file_count for c in report.categories) == report.total_files
    assert report.dataset_shape.dataset_type in {"双目视觉数据集 (Stereo)", "混合多模态数据集"}

    # Video
    assert len(report.video_groups) == 1
    v = report.video_groups[0].sampled[0]
    assert (v.width, v.height) == (96, 64)
    assert v.frame_count == 12
    assert v.avg_fps is not None

    # RGB + 16-bit depth
    assert len(report.image_groups) == 2
    by_dir = {g.directory: g for g in report.image_groups}
    assert by_dir["rgb"].file_count == 4
    assert by_dir["rgb"].sampled[0].mode == "RGB"
    depth_info = by_dir["depth"].sampled[0]
    assert depth_info.is_depth_suspected is True
    assert depth_info.depth_min == 0.0
    assert depth_info.depth_max == 3200.0
    assert depth_info.depth_nonzero_ratio is not None and 0.0 < depth_info.depth_nonzero_ratio < 1.0

    # Tabular
    tab_formats = {g.sampled[0].format for g in report.tabular_groups}
    assert tab_formats == {"parquet", "csv", "excel"}
    pq_info = next(g.sampled[0] for g in report.tabular_groups if g.sampled[0].format == "parquet")
    assert pq_info.row_count == 4
    assert [c.name for c in pq_info.columns] == ["frame_id", "speed", "label"]
    assert len(pq_info.sample_rows) == 3

    # Structured
    str_formats = {g.sampled[0].format for g in report.structured_groups}
    assert str_formats == {"json", "jsonl", "yaml", "xml"}
    xml_info = next(g.sampled[0] for g in report.structured_groups if g.sampled[0].format == "xml")
    assert xml_info.xml_root_tag == "scene"
    assert xml_info.xml_child_tags == {"object": 2, "light": 1}

    # NumPy
    np_formats = {g.sampled[0].format for g in report.numpy_groups}
    assert np_formats == {"npy", "npz"}
    npz_info = next(g.sampled[0] for g in report.numpy_groups if g.sampled[0].format == "npz")
    assert {a.name: a.shape for a in npz_info.arrays} == {"actions": [5, 7], "states": [5, 14]}

    # Calibration & Timestamps
    assert len(report.calibrations) == 1
    assert report.calibrations[0].baseline_m == 0.12
    assert report.calibrations[0].left is not None and report.calibrations[0].left.fx == 280.0
    assert len(report.timestamps) == 1
    assert report.timestamps[0].streams[0].unit == "ms"
    assert report.timestamps[0].streams[0].count == 4

    # Other / Unparsed & Empty anomaly
    other_exts = {og.extension: og for og in report.other_groups}
    assert ".h5" in other_exts and "HDF5" in (other_exts[".h5"].hint or "")
    assert ".pcd" in other_exts and "点云" in (other_exts[".pcd"].hint or "")
    assert ".bin" in other_exts
    assert any(a.code == "EMPTY_FILE" and a.path == "extra/empty.bin" for a in report.anomalies)


def test_single_file_inputs(tmp_path: Path):
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"x": [1, 2, 3], "y": ["a", "b", "c"]}), pq_path)
    rep = inspect_raw_dataset(pq_path)
    assert rep.input_kind == "file"
    assert rep.directory_tree is None
    assert rep.total_files == 1
    assert rep.categories[0].category == ModalityCategory.TABULAR
    assert rep.tabular_groups[0].sampled[0].row_count == 3

    npz_path = tmp_path / "arrs.npz"
    np.savez(npz_path, q=np.zeros((2, 3), dtype=np.float32))
    rep2 = inspect_raw_dataset(npz_path)
    assert rep2.input_kind == "file"
    assert rep2.numpy_groups[0].sampled[0].arrays[0].shape == [2, 3]


def test_dataset_shape_classification_lerobot_and_stereo(tmp_path: Path):
    # 1. LeRobot v3.0
    lr_dir = tmp_path / "lerobot_v3"
    (lr_dir / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "so100",
        "fps": 30,
        "total_episodes": 2,
        "total_frames": 60,
        "total_tasks": 1,
        "chunks_size": 1000,
        "total_chunks": 1,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [6], "names": ["j1", "j2", "j3", "j4", "j5", "j6"]},
            "action": {"dtype": "float32", "shape": [6], "names": {"motors": ["m1", "m2"]}},
            "observation.images.top": {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.codec": "av1", "video.fps": 30},
            },
        },
    }
    (lr_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    rep_lr = inspect_raw_dataset(lr_dir)
    assert rep_lr.dataset_shape.dataset_type == "LeRobot v3.0 数据集"
    assert rep_lr.dataset_shape.lerobot_summary is not None
    assert len(rep_lr.dataset_shape.lerobot_summary.features) == 3
    assert any("dtools lerobot inspect" in cmd for cmd in rep_lr.dataset_shape.suggested_commands)
    assert any("dtools lerobot convert" in cmd for cmd in rep_lr.dataset_shape.suggested_commands)

    # 2. Stereo dataset
    st_dir = tmp_path / "stereo_seq"
    st_dir.mkdir()
    frames = [np.full((64, 96, 3), 120, dtype=np.uint8) for _ in range(8)]
    _write_mp4(st_dir / "left.mp4", frames)
    _write_mp4(st_dir / "right.mp4", frames)
    _write_kalibr_yaml(st_dir / "camchain.yaml", width=96, height=64)
    rep_st = inspect_raw_dataset(st_dir)
    assert rep_st.dataset_shape.dataset_type == "双目视觉数据集 (Stereo)"
    assert any("dtools audit" in cmd for cmd in rep_st.dataset_shape.suggested_commands)

    # 3. Parent of multiple LeRobot datasets + depth truncation
    parent = tmp_path / "multi_lr"
    for name in ("ds_a", "ds_b"):
        (parent / name / "meta").mkdir(parents=True)
        (parent / name / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    rep_parent = inspect_raw_dataset(parent, RawInspectConfig(max_depth=1))
    assert "父目录" in rep_parent.dataset_shape.dataset_type
    assert any("--batch" in cmd for cmd in rep_parent.dataset_shape.suggested_commands)
    assert rep_parent.directory_tree is not None
    assert all(ch.truncated_children >= 1 for ch in rep_parent.directory_tree.children)


def test_lerobot_summary_reads_official_video_info(tmp_path: Path):
    lr_dir = tmp_path / "lerobot_video_info"
    (lr_dir / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "fps": 10,
        "features": {
            "observation.image": {
                "dtype": "video",
                "shape": [96, 96, 3],
                "names": ["height", "width", "channel"],
                "video_info": {"video.codec": "av1", "video.fps": 10.0, "video.pix_fmt": "yuv420p"},
            }
        },
    }
    (lr_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    report = inspect_raw_dataset(lr_dir)
    assert report.dataset_shape.lerobot_summary is not None
    feature = report.dataset_shape.lerobot_summary.features[0]
    assert feature.video_info["video.codec"] == "av1"
    assert feature.video_info["video.fps"] == 10.0


def test_structured_group_compares_series_files_only(tmp_path: Path):
    mixed = tmp_path / "mixed_meta"
    (mixed / "meta").mkdir(parents=True)
    (mixed / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 10}), encoding="utf-8")
    (mixed / "meta" / "stats.json").write_text(json.dumps({"action": {"mean": [0.0]}}), encoding="utf-8")
    mixed_report = inspect_raw_dataset(mixed)
    assert not any(
        a.code == "GROUP_INCONSISTENT" and "顶层键集合不一致" in a.message for a in mixed_report.anomalies
    )

    series = tmp_path / "camera_series"
    series.mkdir()
    (series / "cam0.json").write_text(json.dumps({"fx": 1.0, "fy": 1.0}), encoding="utf-8")
    (series / "cam1.json").write_text(json.dumps({"fx": 1.0, "cx": 0.5}), encoding="utf-8")
    series_report = inspect_raw_dataset(series)
    assert any(
        a.code == "GROUP_INCONSISTENT" and "顶层键集合不一致" in a.message for a in series_report.anomalies
    )

    numeric = tmp_path / "numeric_series"
    numeric.mkdir()
    (numeric / "0001.json").write_text(json.dumps({"fx": 1.0, "fy": 1.0}), encoding="utf-8")
    (numeric / "0002.json").write_text(json.dumps({"fx": 1.0, "cx": 0.5}), encoding="utf-8")
    numeric_report = inspect_raw_dataset(numeric)
    assert any(
        a.code == "GROUP_INCONSISTENT" and "顶层键集合不一致" in a.message
        for a in numeric_report.anomalies
    )


def test_corrupt_files_and_group_inconsistencies(tmp_path: Path):
    ds = tmp_path / "broken_and_mixed"
    (ds / "imgs").mkdir(parents=True)
    Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8)).save(ds / "imgs" / "a.png")
    Image.fromarray(np.zeros((96, 128, 3), dtype=np.uint8)).save(ds / "imgs" / "b.png")
    (ds / "bad.json").write_text("{not valid json", encoding="utf-8")
    (ds / "bad.parquet").write_bytes(b"not a parquet")
    (ds / "bad.mp4").write_bytes(b"not a video")

    (ds / "tabs").mkdir()
    pq.write_table(pa.table({"a": [1, 2]}), ds / "tabs" / "t1.parquet")
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), ds / "tabs" / "t2.parquet")

    report = inspect_raw_dataset(ds)
    codes = {a.code for a in report.anomalies}
    assert "UNREADABLE_FILE" in codes
    assert "GROUP_INCONSISTENT" in codes
    unreadable_paths = {a.path for a in report.anomalies if a.code == "UNREADABLE_FILE"}
    assert {"bad.json", "bad.parquet", "bad.mp4"} <= unreadable_paths
    assert len(report.image_groups[0].inconsistencies) >= 1
    assert any(g.directory == "tabs" and g.inconsistencies for g in report.tabular_groups)


def test_sampling_cap_and_fast_performance(tmp_path: Path, monkeypatch):
    img_dir = tmp_path / "many_images"
    img_dir.mkdir()
    sample_png = img_dir / "0000.png"
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(sample_png)
    raw_bytes = sample_png.read_bytes()
    for i in range(1, 300):
        (img_dir / f"{i:04d}.png").write_bytes(raw_bytes)

    opened_count = 0
    orig_open = Image.open

    def counting_open(*args, **kwargs):
        nonlocal opened_count
        opened_count += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    t0 = perf_counter()
    report = inspect_raw_dataset(img_dir, RawInspectConfig(samples_per_group=3))
    elapsed = perf_counter() - t0

    assert report.total_files == 300
    assert opened_count == 3
    assert elapsed < 1.5


def test_video_probe_does_not_demux_or_decode(tmp_path: Path, monkeypatch):
    vid = tmp_path / "v.mp4"
    _write_mp4(vid, [np.full((64, 96, 3), 50, dtype=np.uint8) for _ in range(10)])

    import av

    orig_open = av.open

    class GuardContainer:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __getattr__(self, name):
            if name in {"demux", "decode"}:
                raise AssertionError(f"probe_video_fast must not call container.{name}()")
            return getattr(self._inner, name)

    monkeypatch.setattr(av, "open", lambda *a, **kw: GuardContainer(orig_open(*a, **kw)))
    info = probe_video_fast(vid, "v.mp4", vid.stat().st_size)
    assert (info.width, info.height) == (96, 64)
    assert info.frame_count == 10


def test_cli_inspect_default_and_verbose(tmp_path: Path):
    ds = _build_rich_multimodal_dir(tmp_path / "cli_ds")
    runner = CliRunner()

    res_default = runner.invoke(app, ["inspect", str(ds)])
    assert res_default.exit_code == 0, res_default.output
    default_out = _plain(res_default.output)
    assert "Raw Dataset Basic Inspection" in default_out
    assert "内容分类汇总" in default_out
    assert "其他 / 未解析文件清单" in default_out
    assert "-v" in default_out

    res_verbose = runner.invoke(app, ["inspect", str(ds), "-v"])
    assert res_verbose.exit_code == 0, res_verbose.output
    verbose_out = _plain(res_verbose.output)
    assert "fx=280.0" in verbose_out
    assert "列定义:" in verbose_out
    assert "前几行样本:" in verbose_out
    assert "min=0.0" in verbose_out
    assert "list[str](len=2)" in verbose_out
    assert "[shared]" in verbose_out
    assert "[1]" in verbose_out

    # Verify LeRobot feature names=[...] is not stripped by Rich markup
    lr_dir = tmp_path / "lr_cli"
    (lr_dir / "meta").mkdir(parents=True)
    (lr_dir / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "so100",
                "fps": 30,
                "total_episodes": 1,
                "total_frames": 10,
                "total_tasks": 1,
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [2], "names": ["j1", "j2"]},
                },
            }
        ),
        encoding="utf-8",
    )
    res_lr = runner.invoke(app, ["inspect", str(lr_dir)])
    assert res_lr.exit_code == 0, res_lr.output
    assert "names=[j1, j2]" in _plain(res_lr.output)


# ---------------------------------------------------------------------------
# Regression & Budget Tests (P1 / P2 / Perf / Compatibility)
# ---------------------------------------------------------------------------


def test_lerobot_non_utf8_info_json_does_not_crash(tmp_path: Path):
    ds = tmp_path / "bad_utf8_lr"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_bytes(b"\xff\xfe\x80\x81 invalid utf8")
    (ds / "notes.txt").write_text("still readable\n", encoding="utf-8")

    report = inspect_raw_dataset(ds)
    assert report.total_files == 2
    assert any(a.code == "UNREADABLE_FILE" and a.path == "meta/info.json" for a in report.anomalies)
    assert len(report.text_groups) == 1
    assert report.text_groups[0].sampled[0].preview_lines == ["still readable"]


def test_lerobot_invalid_feature_shape_and_types_do_not_crash(tmp_path: Path):
    ds = tmp_path / "bad_shape_lr"
    (ds / "meta").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": 12345,
        "fps": "not_a_number",
        "total_episodes": True,
        "total_frames": float("nan"),
        "features": {
            "bad_feat": {"dtype": "float32", "shape": [None, 3], "names": ["x", "y"]},
            "good_feat": {"dtype": "float32", "shape": [6], "names": ["j1", "j2"]},
        },
    }
    (ds / "meta" / "info.json").write_text(json.dumps(info, allow_nan=True), encoding="utf-8")
    (ds / "ok.txt").write_text("alive\n", encoding="utf-8")

    report = inspect_raw_dataset(ds)
    assert report.total_files == 2
    assert report.dataset_shape.lerobot_summary is not None
    by_name = {ft.name: ft for ft in report.dataset_shape.lerobot_summary.features}
    assert by_name["good_feat"].shape == [6]
    assert report.dataset_shape.lerobot_summary.total_episodes is None
    assert report.dataset_shape.lerobot_summary.fps is None
    assert any(a.path == "meta/info.json" for a in report.anomalies)
    assert len(report.text_groups) == 1


def test_invalid_timestamp_unit_and_values_fallback_safely(tmp_path: Path):
    ds = tmp_path / "bad_ts_ds"
    ds.mkdir()
    (ds / "timestamps.json").write_text(
        json.dumps({"timestamps": [1, 2], "unit": ["ms"]}),
        encoding="utf-8",
    )
    (ds / "timestamps_nan.json").write_text(
        '{"timestamps": [1.0, null, "bad", [3]], "unit": "s"}',
        encoding="utf-8",
    )
    (ds / "ok.txt").write_text("ok\n", encoding="utf-8")

    report = inspect_raw_dataset(ds)
    assert report.total_files == 3
    assert report.timestamps == []
    # Both invalid timestamp JSONs should fall back to generic structured JSON probing
    probed_json = {s.relative_path for g in report.structured_groups for s in g.sampled}
    assert {"timestamps.json", "timestamps_nan.json"} <= probed_json
    assert any(a.path == "timestamps.json" for a in report.anomalies)
    assert len(report.text_groups) == 1


def test_single_stereo_cam0_cam1_directory_not_batch(tmp_path: Path):
    ds = tmp_path / "stereo_cam01"
    (ds / "cam0").mkdir(parents=True)
    (ds / "cam1").mkdir(parents=True)
    frames = [np.full((64, 96, 3), 120, dtype=np.uint8) for _ in range(6)]
    _write_mp4(ds / "cam0" / "video.mp4", frames)
    _write_mp4(ds / "cam1" / "video.mp4", frames)

    report = inspect_raw_dataset(ds)
    assert "--batch" not in " ".join(report.dataset_shape.suggested_commands)
    assert any("dtools audit " in cmd for cmd in report.dataset_shape.suggested_commands)
    assert "多序列" not in report.dataset_shape.dataset_type


def test_multi_sequence_nested_cam0_cam1_recommends_batch(tmp_path: Path):
    root = tmp_path / "multi_stereo"
    frames = [np.full((64, 96, 3), 120, dtype=np.uint8) for _ in range(6)]
    for seq in ("seq001", "seq002"):
        (root / seq / "cam0").mkdir(parents=True)
        (root / seq / "cam1").mkdir(parents=True)
        _write_mp4(root / seq / "cam0" / "video.mp4", frames)
        _write_mp4(root / seq / "cam1" / "video.mp4", frames)

    report = inspect_raw_dataset(root)
    assert any("--batch" in cmd and "dtools audit" in cmd for cmd in report.dataset_shape.suggested_commands)
    assert "2 个序列" in report.dataset_shape.dataset_type


def test_ordinary_multi_video_subdirs_not_misclassified_as_stereo_batch(tmp_path: Path):
    root = tmp_path / "ordinary_videos"
    frames = [np.full((64, 96, 3), 80, dtype=np.uint8) for _ in range(6)]
    for split in ("train", "val"):
        (root / split).mkdir(parents=True)
        _write_mp4(root / split / "clip.mp4", frames)

    report = inspect_raw_dataset(root)
    assert "--batch" not in " ".join(report.dataset_shape.suggested_commands)
    assert report.dataset_shape.dataset_type == "视频数据集"


def test_imu_csv_with_timestamp_column_stays_tabular(tmp_path: Path):
    ds = tmp_path / "imu_ds"
    ds.mkdir()
    (ds / "imu.csv").write_text(
        "timestamp,ax,ay,az\n1,0.1,0.2,0.3\n2,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    (ds / "imu_timestamps.csv").write_text(
        "timestamp,ax,ay,az\n1,0.1,0.2,0.3\n2,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    # Pure frame+timestamp CSV and L/R timestamp CSV should still be recognized as timestamps
    (ds / "frames_ts.csv").write_text(
        "frame_id,timestamp_ms\n0,1000.0\n1,1033.3\n2,1066.6\n",
        encoding="utf-8",
    )
    (ds / "stereo_timestamps.csv").write_text(
        "left_ts_ms,right_ts_ms\n1000.0,1000.5\n1033.3,1033.8\n",
        encoding="utf-8",
    )

    report = inspect_raw_dataset(ds)
    tab_files = {t.relative_path: t for g in report.tabular_groups for t in g.sampled}
    ts_files = {t.relative_path for t in report.timestamps}
    assert "imu.csv" in tab_files
    assert "imu_timestamps.csv" in tab_files
    assert [c.name for c in tab_files["imu.csv"].columns] == ["timestamp", "ax", "ay", "az"]
    assert {"frames_ts.csv", "stereo_timestamps.csv"} == ts_files


def test_csv_quoted_newlines_and_bom_logical_record_count(tmp_path: Path):
    csv_path = tmp_path / "multiline.csv"
    content = '\ufeffid,note,score\n1,"hello\nworld\nline3",9.5\n\n2,"a""b\nc",8.0\n'
    csv_path.write_text(content, encoding="utf-8")

    report = inspect_raw_dataset(csv_path)
    info = report.tabular_groups[0].sampled[0]
    assert info.row_count == 2
    assert info.row_count_estimated is False
    assert [c.name for c in info.columns] == ["id", "note", "score"]
    assert info.sample_rows[0]["id"] == "1"
    assert info.sample_rows[1]["id"] == "2"


def test_npz_same_key_shape_and_dtype_inconsistency(tmp_path: Path):
    ds_shape = tmp_path / "npz_shape"
    ds_shape.mkdir()
    np.savez(ds_shape / "a.npz", state=np.zeros((4, 6), dtype=np.float32), action=np.zeros((4, 2), dtype=np.float32))
    np.savez(ds_shape / "b.npz", state=np.zeros((5, 6), dtype=np.float32), action=np.zeros((4, 2), dtype=np.float32))
    rep_shape = inspect_raw_dataset(ds_shape)
    assert any(a.code == "GROUP_INCONSISTENT" and "state" in a.message and "shape" in a.message for a in rep_shape.anomalies)

    ds_dtype = tmp_path / "npz_dtype"
    ds_dtype.mkdir()
    np.savez(ds_dtype / "a.npz", state=np.zeros((4, 6), dtype=np.float32))
    np.savez(ds_dtype / "b.npz", state=np.zeros((4, 6), dtype=np.float64))
    rep_dtype = inspect_raw_dataset(ds_dtype)
    assert any(a.code == "GROUP_INCONSISTENT" and "state" in a.message and "dtype" in a.message for a in rep_dtype.anomalies)


def test_oversized_single_line_jsonl_and_txt_respect_read_budget(tmp_path: Path, monkeypatch):
    import builtins

    ds = tmp_path / "huge_lines"
    ds.mkdir()
    # 2MB single-line valid JSONL and 2MB single-line TXT
    big_payload = "x" * (2 * 1024 * 1024)
    jsonl_path = ds / "huge.jsonl"
    jsonl_path.write_text('{"blob": "' + big_payload + '"}\n{"ok": 1}\n', encoding="utf-8")
    txt_path = ds / "huge.txt"
    txt_path.write_text(big_payload + "\nsecond line\n", encoding="utf-8")

    bytes_read_by_file: dict[str, int] = {}
    orig_open = builtins.open

    class BudgetTracker:
        def __init__(self, inner, key: str):
            self._inner = inner
            self._key = key

        def read(self, *args, **kwargs):
            data = self._inner.read(*args, **kwargs)
            bytes_read_by_file[self._key] = bytes_read_by_file.get(self._key, 0) + (
                len(data.encode("utf-8")) if isinstance(data, str) else len(data)
            )
            return data

        def readline(self, *args, **kwargs):
            data = self._inner.readline(*args, **kwargs)
            bytes_read_by_file[self._key] = bytes_read_by_file.get(self._key, 0) + (
                len(data.encode("utf-8")) if isinstance(data, str) else len(data)
            )
            return data

        def __iter__(self):
            return self

        def __next__(self):
            ln = next(self._inner)
            bytes_read_by_file[self._key] = bytes_read_by_file.get(self._key, 0) + (
                len(ln.encode("utf-8")) if isinstance(ln, str) else len(ln)
            )
            return ln

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def tracked_open(file, *args, **kwargs):
        inner = orig_open(file, *args, **kwargs)
        if isinstance(file, (str, Path)) and Path(file).name in {"huge.jsonl", "huge.txt"}:
            return BudgetTracker(inner, Path(file).name)
        return inner

    monkeypatch.setattr(builtins, "open", tracked_open)
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: tracked_open(self, *a, **kw))
    report = inspect_raw_dataset(ds)

    # Neither file should be falsely flagged as corrupt UNREADABLE_FILE
    assert not any(a.code == "UNREADABLE_FILE" for a in report.anomalies)
    assert bytes_read_by_file.get("huge.jsonl", 0) <= 600 * 1024
    assert bytes_read_by_file.get("huge.txt", 0) <= 600 * 1024
    assert report.structured_groups[0].sampled[0].truncated_large_file is True
    assert report.text_groups[0].sampled[0].line_count_estimated is True


def test_oversized_lerobot_meta_info_json_respects_budget_and_degrades(tmp_path: Path, monkeypatch):
    import builtins

    ds = tmp_path / "big_lerobot"
    (ds / "meta").mkdir(parents=True)
    # Build > 2.2 MB meta/info.json with codebase_version near top
    big_info = {
        "codebase_version": "v3.0",
        "robot_type": "so100",
        "fps": 30,
        "padding": "a" * (2_300_000),
    }
    (ds / "meta" / "info.json").write_text(json.dumps(big_info), encoding="utf-8")

    bytes_read = 0
    orig_open = builtins.open
    orig_read_text = Path.read_text
    orig_read_bytes = Path.read_bytes

    class CountingFile:
        def __init__(self, inner):
            self._inner = inner

        def read(self, *args, **kwargs):
            nonlocal bytes_read
            data = self._inner.read(*args, **kwargs)
            bytes_read += len(data.encode("utf-8")) if isinstance(data, str) else len(data)
            return data

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def tracked_open(file, *args, **kwargs):
        inner = orig_open(file, *args, **kwargs)
        if isinstance(file, (str, Path)) and Path(file).name == "info.json":
            return CountingFile(inner)
        return inner

    def tracked_read_text(self, *args, **kwargs):
        nonlocal bytes_read
        text = orig_read_text(self, *args, **kwargs)
        if self.name == "info.json":
            bytes_read += len(text.encode("utf-8", errors="ignore"))
        return text

    def tracked_read_bytes(self):
        nonlocal bytes_read
        data = orig_read_bytes(self)
        if self.name == "info.json":
            bytes_read += len(data)
        return data

    monkeypatch.setattr(builtins, "open", tracked_open)
    monkeypatch.setattr(Path, "open", lambda self, *a, **kw: tracked_open(self, *a, **kw))
    monkeypatch.setattr(Path, "read_text", tracked_read_text)
    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)
    report = inspect_raw_dataset(ds)

    assert bytes_read <= 256 * 1024
    assert "LeRobot v3.0" in report.dataset_shape.dataset_type
    assert report.structured_groups[0].sampled[0].truncated_large_file is True


def test_single_pass_directory_scan_and_no_unnecessary_csv_opens(tmp_path: Path, monkeypatch):
    import builtins
    import os

    ds = tmp_path / "scan_budget_ds"
    (ds / "cam0").mkdir(parents=True)
    (ds / "cam1").mkdir(parents=True)
    frames = [np.full((64, 96, 3), 100, dtype=np.uint8) for _ in range(4)]
    _write_mp4(ds / "cam0" / "video.mp4", frames)
    _write_mp4(ds / "cam1" / "video.mp4", frames)

    (ds / "imu").mkdir()
    for i in range(50):
        (ds / "imu" / f"sensor_{i:03d}.csv").write_text(
            "timestamp,ax,ay,az\n1,0.1,0.2,0.3\n",
            encoding="utf-8",
        )

    scandir_calls = 0
    iterdir_calls = 0
    csv_opens = 0
    orig_scandir = os.scandir
    orig_iterdir = Path.iterdir
    orig_open = builtins.open

    def count_scandir(*args, **kwargs):
        nonlocal scandir_calls
        scandir_calls += 1
        return orig_scandir(*args, **kwargs)

    def count_iterdir(self):
        nonlocal iterdir_calls
        iterdir_calls += 1
        return orig_iterdir(self)

    def count_open(file, *args, **kwargs):
        nonlocal csv_opens
        if isinstance(file, (str, Path)) and str(file).endswith(".csv"):
            csv_opens += 1
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", count_scandir)
    monkeypatch.setattr(Path, "iterdir", count_iterdir)
    monkeypatch.setattr(builtins, "open", count_open)

    report = inspect_raw_dataset(ds, RawInspectConfig(samples_per_group=3))
    # 4 directories total: root, cam0, cam1, imu -> must be scanned exactly once (4 calls), 0 iterdir
    assert scandir_calls == 4
    assert iterdir_calls == 0
    # Only the 3 sampled CSV files should be opened (not all 50!)
    assert csv_opens <= 3
    assert report.total_files == 52


# ---------------------------------------------------------------------------
# Round 3 Regression Tests (TDD Red Phase against bea9382)
# ---------------------------------------------------------------------------


def test_r3_timestamp_csv_counts_1_2_3_10_100(tmp_path: Path):
    """Pure timestamp CSV classification must not depend on a <=2 file count cap."""
    ts_csv = "timestamp_ms\n1000\n1033\n1066\n"
    for n in (1, 2, 3, 10, 100):
        d = tmp_path / f"ts_{n}"
        d.mkdir()
        for i in range(n):
            (d / f"seq_{i:03d}.csv").write_text(ts_csv, encoding="utf-8")

        report = inspect_raw_dataset(d, RawInspectConfig(samples_per_group=3))
        assert report.total_files == n
        assert sum(c.file_count for c in report.categories) == n
        assert sum(c.total_bytes for c in report.categories) == report.total_bytes
        if n <= 3:
            assert len(report.timestamps) == n
            assert report.tabular_groups == []
        else:
            # Only probed samples (3) are deterministically classified as timestamps;
            # remaining unprobed files stay in tabular without fabricating classification.
            assert len(report.timestamps) == 3
            assert sum(g.file_count for g in report.tabular_groups) == n - 3


def test_r3_timestamp_csv_formats_and_mixed_dir(tmp_path: Path):
    d = tmp_path / "mixed_ts_csv"
    d.mkdir()
    cases = {
        "a_ts.csv": "timestamp\n1.0\n2.0\n3.0\n",
        "b_ms.csv": "timestamp_ms\n1000\n1033\n1066\n",
        "c_ns.csv": "timestamp_ns\n1000000000\n1033333333\n",
        "d_frame.csv": "frame,timestamp_ns\n0,1000000000\n1,2000000000\n",
        "e_frame_id.csv": "frame_id,timestamp_ms\n0,1000\n1,1033\n",
        "f_frame_index.csv": "frame_index,timestamp\n0,0.0\n1,0.033\n",
        "g_lr.csv": "left_timestamp,right_timestamp\n1.0,1.001\n2.0,2.001\n",
        "h_lr_ms.csv": "left_ts_ms,right_ts_ms\n1000,1001\n1033,1034\n",
    }
    for name, body in cases.items():
        (d / name).write_text(body, encoding="utf-8")

    # Individual single-file / small-dir check for each format (including non-timestamp filenames)
    for name, body in cases.items():
        sub = tmp_path / f"single_{name}"
        sub.mkdir()
        (sub / "data.csv").write_text(body, encoding="utf-8")
        rep = inspect_raw_dataset(sub)
        assert len(rep.timestamps) == 1, f"{name} ({body.splitlines()[0]}) was not classified as timestamps"
        assert rep.tabular_groups == []

    # Filename contains 'timestamp' but content is IMU/business data
    mixed = tmp_path / "mixed_business"
    mixed.mkdir()
    (mixed / "timing.csv").write_text("frame,timestamp_ns\n0,1000000000\n1,2000000000\n", encoding="utf-8")
    (mixed / "imu_timestamps.csv").write_text(
        "timestamp,ax,ay,az\n1,0.1,0.2,0.3\n2,0.2,0.3,0.4\n", encoding="utf-8"
    )
    rep_m = inspect_raw_dataset(mixed)
    assert {t.relative_path for t in rep_m.timestamps} == {"timing.csv"}
    tab_paths = {t.relative_path for g in rep_m.tabular_groups for t in g.sampled}
    assert tab_paths == {"imu_timestamps.csv"}
    assert [c.name for c in rep_m.tabular_groups[0].sampled[0].columns] == ["timestamp", "ax", "ay", "az"]
    assert sum(c.file_count for c in rep_m.categories) == 2
    assert sum(c.total_bytes for c in rep_m.categories) == rep_m.total_bytes


def test_r3_numpy_integrity_default_and_verbose(tmp_path: Path):
    import zipfile

    # 1. Valid NPY, truncated NPY (header intact, last 8 bytes removed), corrupt header NPY
    d = tmp_path / "npy_checks"
    d.mkdir()
    ok = d / "ok.npy"
    np.save(ok, np.arange(16, dtype=np.float32).reshape(4, 4))
    (d / "truncated.npy").write_bytes(ok.read_bytes()[:-8])
    (d / "bad_header.npy").write_bytes(b"\x93NUMPY\x01\x00\x05\x00not-a-dict")

    # Empty array (0 elements) & 0-D scalar array & Fortran order & structured dtype
    np.save(d / "empty.npy", np.empty((0, 3), dtype=np.float32))
    np.save(d / "scalar.npy", np.array(3.14, dtype=np.float64))
    np.save(d / "fortran.npy", np.asfortranarray(np.arange(6, dtype=np.int32).reshape(2, 3)))
    struct_arr = np.array([(1, 2.5), (3, 4.5)], dtype=[("id", "i4"), ("val", "f4")])
    np.save(d / "struct.npy", struct_arr)

    # 2. Truncated member inside NPZ
    npz_path = d / "bad_member.npz"
    good_member = ok.read_bytes()
    with zipfile.ZipFile(npz_path, "w") as zf:
        zf.writestr("arr.npy", good_member[:-8])

    # Run BOTH default (collect_details=False) and verbose (collect_details=True)
    for cfg in (
        RawInspectConfig(verbose=False, collect_details=False),
        RawInspectConfig(verbose=True, collect_details=True),
    ):
        rep = inspect_raw_dataset(d, cfg)
        unreadable = {a.path for a in rep.anomalies if a.code == "UNREADABLE_FILE"}
        assert "truncated.npy" in unreadable
        assert "bad_header.npy" in unreadable
        assert "bad_member.npz" in unreadable
        # Valid edge-case arrays must NOT be flagged
        assert "ok.npy" not in unreadable
        assert "empty.npy" not in unreadable
        assert "scalar.npy" not in unreadable
        assert "fortran.npy" not in unreadable
        assert "struct.npy" not in unreadable


def test_r3_numpy_object_dtype_never_unpickled(tmp_path: Path):
    import io

    p = tmp_path / "obj.npy"
    buf = io.BytesIO()
    np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    p.write_bytes(buf.getvalue())

    rep = inspect_raw_dataset(p, RawInspectConfig(verbose=True, collect_details=True))
    assert rep.numpy_groups[0].sampled[0].arrays[0].dtype == "object"
    assert rep.numpy_groups[0].sampled[0].arrays[0].mean_val is None


def test_r3_stereo_detection_beyond_20_videos(tmp_path: Path):
    # Single dir with 25 ordinary videos + left.mp4 + right.mp4 (beyond index 20!)
    d = tmp_path / "many_plus_stereo"
    d.mkdir()
    seed = d / "00.mp4"
    _write_mp4(seed, [np.full((32, 48, 3), 100, dtype=np.uint8) for _ in range(3)])
    raw = seed.read_bytes()
    for i in range(1, 25):
        (d / f"{i:02d}.mp4").write_bytes(raw)
    (d / "left.mp4").write_bytes(raw)
    (d / "right.mp4").write_bytes(raw)

    rep = inspect_raw_dataset(d)
    assert "双目" in rep.dataset_shape.dataset_type
    assert any("dtools audit" in c for c in rep.dataset_shape.suggested_commands)

    # 1000 ordinary videos + 1 stereo pair
    d1k = tmp_path / "thousand_plus_stereo"
    d1k.mkdir()
    for i in range(1000):
        (d1k / f"v_{i:04d}.mp4").write_bytes(raw)
    (d1k / "z_left.mp4").write_bytes(raw)
    (d1k / "z_right.mp4").write_bytes(raw)
    rep1k = inspect_raw_dataset(d1k)
    assert "双目" in rep1k.dataset_shape.dataset_type
    assert rep1k.total_files == 1002

    # Multi-sequence with many ordinary videos per sequence
    multi = tmp_path / "multi_many_vids"
    for seq in ("seq1", "seq2"):
        sd = multi / seq
        sd.mkdir(parents=True)
        for i in range(30):
            (sd / f"{i:02d}.mp4").write_bytes(raw)
        (sd / "left.mp4").write_bytes(raw)
        (sd / "right.mp4").write_bytes(raw)
    rep_m = inspect_raw_dataset(multi)
    assert "2 个序列" in rep_m.dataset_shape.dataset_type
    assert any("--batch" in c for c in rep_m.dataset_shape.suggested_commands)

    # Ordinary 30 videos with NO stereo tokens must NOT be misclassified
    ord_dir = tmp_path / "ordinary_30"
    ord_dir.mkdir()
    for i in range(30):
        (ord_dir / f"{i:02d}.mp4").write_bytes(raw)
    rep_ord = inspect_raw_dataset(ord_dir)
    assert rep_ord.dataset_shape.dataset_type == "视频数据集"
    assert not any("dtools audit" in c for c in rep_ord.dataset_shape.suggested_commands)


def test_r3_csv_preserves_valid_empty_field_records(tmp_path: Path):
    p = tmp_path / "empty_fields.csv"
    p.write_text("\ufeffid,value\r\n1,2\r\n,\r\n\r\n3,4\r\n", encoding="utf-8")
    rep = inspect_raw_dataset(p)
    info = rep.tabular_groups[0].sampled[0]
    assert info.row_count == 3
    assert info.row_count_estimated is False

    p_tsv = tmp_path / "empty_fields.tsv"
    p_tsv.write_text("a\tb\tc\n1\t2\t3\n\t\t\n4\t5\t6\n", encoding="utf-8")
    rep_tsv = inspect_raw_dataset(p_tsv)
    assert rep_tsv.tabular_groups[0].sampled[0].row_count == 3

    p_quoted = tmp_path / "quoted_empty.csv"
    p_quoted.write_text('a,b\n"",""\n"1","2"\n', encoding="utf-8")
    rep_q = inspect_raw_dataset(p_quoted)
    assert rep_q.tabular_groups[0].sampled[0].row_count == 2


def test_r3_python_api_default_collects_details_and_cli_default_is_lightweight(tmp_path: Path):
    d = tmp_path / "api_compat"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"env": "sim", "camera": {"fps": 30}}), encoding="utf-8"
    )
    (d / "items.jsonl").write_text('{"k": 1, "v": "a"}\n{"k": 2, "v": "b"}\n', encoding="utf-8")
    (d / "params.yaml").write_text("robot: arm\ndof: 6\n", encoding="utf-8")
    np.save(d / "arr.npy", np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.savez(d / "bundle.npz", q=np.array([2.0, 4.0], dtype=np.float32))
    (d / "data.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    pq.write_table(pa.table({"x": [1, 2], "y": ["a", "b"]}), d / "tbl.parquet")

    # Default Python API MUST preserve full details (matching d7d6891 contract)
    rep = inspect_raw_dataset(d)
    by_fmt_str = {s.format: s for g in rep.structured_groups for s in g.sampled}
    assert by_fmt_str["json"].schema_nodes
    assert by_fmt_str["json"].sample_previews
    assert by_fmt_str["jsonl"].schema_nodes
    assert by_fmt_str["jsonl"].sample_previews
    assert by_fmt_str["yaml"].schema_nodes
    assert by_fmt_str["yaml"].sample_previews

    by_fmt_np = {n.format: n for g in rep.numpy_groups for n in g.sampled}
    assert by_fmt_np["npy"].arrays[0].mean_val == 2.0
    assert by_fmt_np["npz"].arrays[0].mean_val == 3.0

    by_fmt_tab = {t.format: t for g in rep.tabular_groups for t in g.sampled}
    assert by_fmt_tab["csv"].sample_rows
    assert by_fmt_tab["parquet"].sample_rows

    # Explicit lightweight mode skips expensive details
    rep_lite = inspect_raw_dataset(d, RawInspectConfig(collect_details=False))
    by_fmt_str_lite = {s.format: s for g in rep_lite.structured_groups for s in g.sampled}
    assert by_fmt_str_lite["json"].schema_nodes == []
    by_fmt_np_lite = {n.format: n for g in rep_lite.numpy_groups for n in g.sampled}
    assert by_fmt_np_lite["npy"].arrays[0].mean_val is None


def test_r3_timestamp_files_respect_read_budget(tmp_path: Path, monkeypatch):
    import builtins
    import io

    d = tmp_path / "ts_budget"
    d.mkdir()
    big = "x" * (2 * 1024 * 1024)
    (d / "timestamps.jsonl").write_text('{"timestamp": 1.0, "blob": "' + big + '"}\n{"timestamp": 2.0}\n', encoding="utf-8")
    (d / "timestamps.txt").write_text(("1000\n" * 500_000), encoding="utf-8")
    (d / "timestamps.csv").write_text("timestamp_ms\n" + ("1000.0\n" * 300_000), encoding="utf-8")
    (d / "timestamps.json").write_text('{"timestamps": [' + ",".join(str(i) for i in range(400_000)) + '], "unit": "ms"}', encoding="utf-8")

    bytes_read_by_file: dict[str, int] = {}
    orig_open = builtins.open
    orig_io_open = io.open
    orig_path_open = Path.open
    orig_read_text = Path.read_text
    orig_read_bytes = Path.read_bytes

    def _add(name: str, data):
        n = len(data.encode("utf-8", errors="ignore")) if isinstance(data, str) else len(data)
        bytes_read_by_file[name] = bytes_read_by_file.get(name, 0) + n
        return data

    class Tracker:
        def __init__(self, inner, name: str):
            self._inner = inner
            self._name = name

        def read(self, *a, **kw):
            return _add(self._name, self._inner.read(*a, **kw))

        def readline(self, *a, **kw):
            return _add(self._name, self._inner.readline(*a, **kw))

        def readlines(self, *a, **kw):
            res = self._inner.readlines(*a, **kw)
            for ln in res:
                _add(self._name, ln)
            return res

        def __iter__(self):
            return self

        def __next__(self):
            return _add(self._name, next(self._inner))

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    tracked = {"timestamps.jsonl", "timestamps.txt", "timestamps.csv", "timestamps.json"}

    def t_open(file, *a, **kw):
        inner = orig_open(file, *a, **kw)
        if isinstance(file, (str, Path)) and Path(file).name in tracked:
            return Tracker(inner, Path(file).name)
        return inner

    def t_path_open(self, *a, **kw):
        inner = orig_path_open(self, *a, **kw)
        if self.name in tracked and not isinstance(inner, Tracker):
            return Tracker(inner, self.name)
        return inner

    def t_read_text(self, *a, **kw):
        s = orig_read_text(self, *a, **kw)
        if self.name in tracked:
            _add(self.name, s)
        return s

    def t_read_bytes(self):
        b = orig_read_bytes(self)
        if self.name in tracked:
            _add(self.name, b)
        return b

    monkeypatch.setattr(builtins, "open", t_open)
    monkeypatch.setattr(io, "open", t_open)
    monkeypatch.setattr(Path, "open", t_path_open)
    monkeypatch.setattr(Path, "read_text", t_read_text)
    monkeypatch.setattr(Path, "read_bytes", t_read_bytes)

    report = inspect_raw_dataset(d)
    # Confirm instrumentation actually captured reads on every single tracked file
    for fname in tracked:
        assert bytes_read_by_file.get(fname, 0) > 0, f"no reads captured for {fname}"
        assert bytes_read_by_file[fname] <= 512 * 1024 + 64, (
            f"{fname} exceeded read budget: {bytes_read_by_file[fname]} bytes"
        )
    # Truncated valid files must NOT be reported as corrupt UNREADABLE_FILE
    assert not any(a.code == "UNREADABLE_FILE" for a in report.anomalies)
    # Any recognized large timestamp file must mark its count as estimated/truncated
    for ts in report.timestamps:
        for s in ts.streams:
            assert s.count_estimated is True
    assert sum(c.file_count for c in report.categories) == 4
    assert sum(c.total_bytes for c in report.categories) == report.total_bytes
    _ = orig_io_open


def test_r3_npz_consistency_across_partial_overlapping_keys(tmp_path: Path):
    d = tmp_path / "npz_partial"
    d.mkdir()
    np.savez(d / "a.npz", x=np.zeros((3,), dtype=np.float64))
    np.savez(d / "b.npz", x=np.zeros((4,), dtype=np.int32))
    np.savez(d / "c.npz", y=np.zeros((5,), dtype=np.float64))

    rep = inspect_raw_dataset(d)
    msgs = " | ".join(a.message for a in rep.anomalies if a.code == "GROUP_INCONSISTENT")
    assert "键集合不一致" in msgs
    assert "'x' shape" in msgs
    assert "'x' dtype" in msgs


def test_r3_deterministic_candidate_selection_and_conservation(tmp_path: Path):
    d = tmp_path / "many_calib_ts"
    d.mkdir()
    for i in range(25):
        (d / f"timestamps_{i:03d}.csv").write_text("timestamp_ms\n1000\n1033\n", encoding="utf-8")
        (d / f"calib_{i:03d}.yaml").write_text("not_calib: true\n", encoding="utf-8")

    rep = inspect_raw_dataset(d)
    assert rep.total_files == 50
    assert sum(c.file_count for c in rep.categories) == 50
    assert sum(c.total_bytes for c in rep.categories) == rep.total_bytes
    # Lexicographically smallest 20 timestamp files selected deterministically as ts_candidates
    from dataset_tools.basic.scanner import scan_target

    scan = scan_target(d, RawInspectConfig())
    assert [f.relative_path for f in scan.ts_candidates] == [f"timestamps_{i:03d}.csv" for i in range(20)]

    # And the remaining 5 overflow CSVs sample first/mid/last (020, 022, 024), promoted to timestamps;
    # the 2 unprobed files (021, 023) remain in tabular without fabricating classification.
    ts_paths = [t.relative_path for t in rep.timestamps]
    assert ts_paths == [f"timestamps_{i:03d}.csv" for i in range(20)] + [
        "timestamps_020.csv",
        "timestamps_022.csv",
        "timestamps_024.csv",
    ]
    assert sum(g.file_count for g in rep.tabular_groups) == 2


def test_r3_timestamp_fallback_cumulative_budget(tmp_path: Path, monkeypatch):
    """When timestamp probe fails on a huge file, fallback probe must share the remaining byte budget."""
    import builtins
    import io

    d = tmp_path / "ts_fallback_budget"
    d.mkdir()
    big_bad = '{"timestamp": "not-a-number", "pad": "' + ("a" * (2 * 1024 * 1024)) + '"}\n'
    (d / "timestamps.jsonl").write_text(big_bad, encoding="utf-8")

    read_bytes = 0
    orig_open = builtins.open

    class CounterReader:
        def __init__(self, inner):
            self._inner = inner

        def read(self, *a, **kw):
            nonlocal read_bytes
            data = self._inner.read(*a, **kw)
            read_bytes += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
            return data

        def readline(self, *a, **kw):
            nonlocal read_bytes
            data = self._inner.readline(*a, **kw)
            read_bytes += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
            return data

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def t_io_open(file, *a, **kw):
        inner = orig_open(file, *a, **kw)
        if isinstance(file, (str, Path)) and Path(file).name == "timestamps.jsonl":
            return CounterReader(inner)
        return inner

    monkeypatch.setattr(io, "open", t_io_open)
    rep = inspect_raw_dataset(d)
    assert 0 < read_bytes <= 512 * 1024
    assert sum(c.file_count for c in rep.categories) == 1
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)


def test_r3_oversized_jsonl_valid_timestamp_extracted_as_estimated(tmp_path: Path):
    """Verify large-line JSONL is parsed structurally without regex scraping.

    Note (Round 4 update): The 200 KiB file fits entirely inside the 512 KiB
    file probe budget, so both complete records are now parsed accurately
    (`truncated=False`, `count_estimated=False`) instead of truncating line 1
    at 64 KiB and regex-scraping `"timestamp"`. A genuinely >512 KiB JSONL is
    also verified below to confirm honest truncation with zero false errors.
    """
    d = tmp_path / "ts_jsonl_big"
    d.mkdir()
    line1 = '{"timestamp": 1000.0, "payload": "' + ("x" * (200 * 1024)) + '"}\n'
    line2 = '{"timestamp": 1033.0, "payload": "ok"}\n'
    (d / "timestamps.jsonl").write_text(line1 + line2, encoding="utf-8")

    rep = inspect_raw_dataset(d)
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    assert len(rep.timestamps) == 1
    assert rep.timestamps[0].truncated is False
    assert rep.timestamps[0].streams[0].count == 2
    assert rep.timestamps[0].streams[0].total_count == 2

    # Genuinely oversized (> 512 KiB) JSONL must truncate cleanly without corrupting stats
    d_trunc = tmp_path / "ts_jsonl_over_budget"
    d_trunc.mkdir()
    rows = [f'{{"timestamp": {1000 + i * 33}, "payload": "{"p" * 200}"}}\n' for i in range(3000)]
    (d_trunc / "timestamps.jsonl").write_text("".join(rows), encoding="utf-8")
    rep_t = inspect_raw_dataset(d_trunc)
    assert not any(a.code == "UNREADABLE_FILE" for a in rep_t.anomalies)
    assert len(rep_t.timestamps) == 1
    assert rep_t.timestamps[0].truncated is True
    assert rep_t.timestamps[0].streams[0].count_estimated is True
    assert rep_t.timestamps[0].streams[0].total_count is None


def test_r3_cli_default_is_lightweight_and_verbose_is_detailed(tmp_path: Path, monkeypatch):
    from dataset_tools import cli as cli_mod

    d = tmp_path / "cli_mode"
    d.mkdir()
    (d / "a.json").write_text('{"k": 1}', encoding="utf-8")
    seen: list[bool] = []
    orig_inspect = cli_mod.inspect_raw_dataset

    def spy_inspect(path, config=None):
        seen.append(bool(config.collect_details) if config else True)
        return orig_inspect(path, config=config)

    monkeypatch.setattr(cli_mod, "inspect_raw_dataset", spy_inspect)
    runner = CliRunner()
    assert runner.invoke(app, ["inspect", str(d)]).exit_code == 0
    assert runner.invoke(app, ["inspect", str(d), "-v"]).exit_code == 0
    assert seen == [False, True]


def test_r3_merge_fallback_preserves_collapsed_middle_sample(tmp_path: Path):
    """Verify fallback merge recomputes exact first/middle/last sample indices.

    Note (Round 4 update): The Round 3 test asserted that the stale middle
    sample (`a050.yaml`) stayed unchanged after fallback insertion — which was
    actually a bug when fallback files shifted the true midpoint index (P2-2).
    Here we verify exact `select_sample_indices` semantics via `deferred_buckets`
    on a real directory case (`a0..a6` + `timestamps_a`, `timestamps_b`).
    """
    d = tmp_path / "exact_fallback_merge"
    d.mkdir()
    for i in range(7):
        (d / f"a{i}.csv").write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    (d / "timestamps_a.csv").write_text("col_a,col_b\n3,4\n", encoding="utf-8")
    (d / "timestamps_b.csv").write_text("col_a,col_b\n5,6\n", encoding="utf-8")

    rep = inspect_raw_dataset(d, RawInspectConfig(samples_per_group=3))
    assert rep.timestamps == []
    grp = rep.tabular_groups[0]
    assert grp.file_count == 9
    # Sorted: [a0, a1, a2, a3, a4, a5, a6, timestamps_a, timestamps_b] -> indices [0, 4, 8]
    assert [s.relative_path for s in grp.sampled] == ["a0.csv", "a4.csv", "timestamps_b.csv"]


# ---------------------------------------------------------------------------
# 3D projection readiness: inspect report, CLI, and check-projection口径
# ---------------------------------------------------------------------------

_PROJ_W, _PROJ_H = 320, 240
_PROJ_K = [[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]]


def _write_proj_calib(path: Path, *, camera: str = "pinhole", model: str = "none", **overrides) -> Path:
    cam = {"camera_model": camera, "distortion_model": model, "K": _PROJ_K, "D": []}
    data = {
        "resolution": [_PROJ_W, _PROJ_H],
        "left": dict(cam),
        "right": dict(cam),
        "R": np.eye(3).tolist(),
        "t": [-0.12, 0.0, 0.0],
        "translation_unit": "m",
    }
    data.update(overrides)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_u8_image(path: Path, size: tuple[int, int] = (_PROJ_W, _PROJ_H)) -> Path:
    cv2.imwrite(str(path), np.full((size[1], size[0], 3), 80, dtype=np.uint8))
    return path


def _run_suggested_command(command: str, out: Path) -> None:
    args = shlex.split(command)
    assert args[0] == "dtools"
    result = CliRunner().invoke(app, [*args[1:], "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "projection.csv").is_file()


def test_inspect_projection_dataset_ready_and_command_runs(tmp_path: Path):
    ds = _dataset_mode_dir(tmp_path / "projection_dataset")
    _write_proj_calib(ds / "calib.json")
    (ds / "projection_raw_labels.csv").write_text(
        "frame_index,id,u,v\n0,p,160.0,120.0\n", encoding="utf-8"
    )
    report = inspect_raw_dataset(ds)
    ready = report.projection_readiness
    assert ready is not None
    assert ready.ready is True
    assert ready.mode == "dataset"
    assert ready.calib_path == "calib.json"
    assert ready.points_path == "projection_points.csv"
    assert ready.suggested_command is not None
    assert "dtools check-projection" in ready.suggested_command
    assert ready.suggested_command in report.dataset_shape.suggested_commands
    assert not any(a.code == "GROUP_INCONSISTENT" for a in report.anomalies)

    text = _render_plain(report)
    assert "3D 投影就绪检查" in text
    assert "可运行（数据集目录模式）" in text
    assert "projection_points.csv" in text
    assert ready.suggested_command.replace(" ", "") in _flat(text)

    cli = CliRunner().invoke(app, ["inspect", str(ds)])
    assert cli.exit_code == 0, cli.output
    cli_out = _plain(cli.output)
    assert "3D 投影就绪检查" in cli_out
    assert "可运行（数据集目录模式）" in cli_out
    assert "dtools check-projection" in cli_out
    assert ready.suggested_command.replace(" ", "") in _flat(cli.output)

    _run_suggested_command(ready.suggested_command, tmp_path / "ds_out")


def test_inspect_projection_image_missing_calib_and_ready(tmp_path: Path):
    demo = _image_mode_dir(tmp_path / "projection_demo")
    missing = inspect_raw_dataset(demo)
    ready = missing.projection_readiness
    assert ready is not None
    assert ready.ready is False
    assert ready.mode == "image"
    assert ready.image_path == "left.png"
    assert ready.points_path == "points.csv"
    assert ready.raw_labels_path == "raw.csv"
    assert "缺少双目标定文件" in ready.missing_items
    assert ready.suggested_command is None
    assert not any(a.code == "GROUP_INCONSISTENT" for a in missing.anomalies)
    text = _render_plain(missing)
    assert "3D 投影就绪检查" in text
    assert "暂不可运行" in text
    assert "缺少双目标定文件" in text
    assert "left.png" in text and "points.csv" in text and "raw.csv" in text

    cli = CliRunner().invoke(app, ["inspect", str(demo)])
    assert cli.exit_code == 0, cli.output
    cli_out = _plain(cli.output)
    assert "暂不可运行" in cli_out
    assert "缺少双目标定文件" in cli_out

    _write_proj_calib(demo / "calib.json")
    complete = inspect_raw_dataset(demo)
    ok = complete.projection_readiness
    assert ok is not None and ok.ready is True and ok.mode == "image"
    assert ok.suggested_command is not None
    assert "--calib" in ok.suggested_command
    assert "--points" in ok.suggested_command
    assert "--raw-labels" in ok.suggested_command
    ready_text = _render_plain(complete)
    assert "可运行（单帧图片模式）" in ready_text
    assert ok.suggested_command.replace(" ", "") in _flat(ready_text)
    _run_suggested_command(ok.suggested_command, tmp_path / "img_out")


def _image_mode_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_u8_image(root / "left.png")
    (root / "points.csv").write_text("id,x,y,z\np,0.0,0.0,1.0\n", encoding="utf-8")
    (root / "raw.csv").write_text("id,u,v\np,160.0,120.0\n", encoding="utf-8")
    return root


def _dataset_mode_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "projection_points.csv").write_text(
        "frame_index,id,x,y,z\n0,p,0.0,0.0,1.0\n", encoding="utf-8"
    )
    return root


@pytest.mark.parametrize(
    ("kind", "mutate"),
    [
        ("dataset", "omni"),
        ("dataset", "resolution"),
        ("dataset", "bad_R"),
        ("image", "uint16"),
        ("image", "size_mismatch"),
    ],
)
def test_inspect_projection_invalid_reasons_match_check_projection(tmp_path: Path, kind: str, mutate: str):
    ds = tmp_path / f"{kind}_{mutate}"
    if kind == "dataset":
        _dataset_mode_dir(ds)
    else:
        _image_mode_dir(ds)
    calib = ds / "calib.json"
    if mutate == "omni":
        _write_proj_calib(calib, camera="omni")
    elif mutate == "resolution":
        _write_proj_calib(calib)
        data = json.loads(calib.read_text(encoding="utf-8"))
        data["right"] = dict(data["right"])
        data["right"]["resolution"] = [640, 480]
        # generic JSON uses top-level resolution for both unless cameras carry their own
        data["left"] = dict(data["left"])
        data["left"]["resolution"] = [_PROJ_W, _PROJ_H]
        calib.write_text(json.dumps(data), encoding="utf-8")
    elif mutate == "bad_R":
        bad_r = np.eye(3)
        bad_r[0, 0] = 1.2
        _write_proj_calib(calib, R=bad_r.tolist())
    else:
        _write_proj_calib(calib)
        if mutate == "uint16":
            cv2.imwrite(str(ds / "left.png"), np.full((_PROJ_H, _PROJ_W), 1000, dtype=np.uint16))
        elif mutate == "size_mismatch":
            _write_u8_image(ds / "left.png", (160, 120))

    report = inspect_raw_dataset(ds)
    ready = report.projection_readiness
    assert ready is not None
    assert ready.ready is False
    assert ready.issues
    inspect_reason = ready.issues[0]

    if kind == "dataset":
        with pytest.raises(ValueError) as exc:
            check_dataset_projection(ds, tmp_path / "bad_ds_out", calib_path=calib)
    else:
        with pytest.raises(ValueError) as exc:
            check_projection(ds / "left.png", calib, ds / "points.csv", tmp_path / "bad_img_out")
    assert inspect_reason == str(exc.value)
    text = _render_plain(report)
    assert "暂不可运行" in text
    assert inspect_reason in text


def test_inspect_unrelated_dirs_hide_projection_and_keep_csv_contract(tmp_path: Path):
    ordinary = tmp_path / "ordinary_csv"
    ordinary.mkdir()
    (ordinary / "a.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (ordinary / "b.csv").write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    ordinary_rep = inspect_raw_dataset(ordinary)
    assert ordinary_rep.projection_readiness is None
    assert any(
        a.code == "GROUP_INCONSISTENT" and a.message == "同组表格不一致: 列数不一致: [2, 3]"
        for a in ordinary_rep.anomalies
    )
    ordinary_text = _render_plain(ordinary_rep)
    assert "3D 投影就绪检查" not in ordinary_text
    assert "GROUP_INCONSISTENT" in ordinary_text

    lerobot = tmp_path / "lerobot_plain"
    (lerobot / "meta").mkdir(parents=True)
    (lerobot / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "so100",
                "fps": 30,
                "total_episodes": 1,
                "total_frames": 10,
                "total_tasks": 1,
                "features": {"observation.state": {"dtype": "float32", "shape": [2], "names": ["j1", "j2"]}},
            }
        ),
        encoding="utf-8",
    )
    lr_rep = inspect_raw_dataset(lerobot)
    assert lr_rep.projection_readiness is None
    lr_text = _render_plain(lr_rep)
    assert "3D 投影就绪检查" not in lr_text
    cli = CliRunner().invoke(app, ["inspect", str(lerobot)])
    assert cli.exit_code == 0, cli.output
    assert "3D 投影就绪检查" not in _plain(cli.output)


def _render_width(report, width: int) -> str:
    buf = StringIO()
    render_raw_inspect_report(report, console=Console(file=buf, color_system=None, width=width))
    return buf.getvalue()


def _extract_check_projection_command(text: str) -> str:
    hits = [
        line.strip()
        for line in _plain(text).replace("\r", "").splitlines()
        if line.strip().startswith("dtools check-projection")
    ]
    assert len(hits) == 1, text
    command = hits[0]
    assert "│" not in command and "╭" not in command and "╮" not in command
    return command


def _venv_bin() -> Path:
    return Path(sys.executable).parent


def _dtools_bin() -> str:
    candidate = _venv_bin() / "dtools"
    return str(candidate) if candidate.is_file() else "dtools"


def _tool_env(*, columns: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    env["PATH"] = str(_venv_bin()) + os.pathsep + env.get("PATH", "")
    env.pop("FORCE_COLOR", None)
    if columns is not None:
        env["COLUMNS"] = columns
        env["LINES"] = "24"
    return env


def _bash_run_suggested(command: str, out: Path) -> None:
    proc = subprocess.run(
        ["bash", "-c", f"{command} -o {shlex.quote(str(out))}"],
        env=_tool_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (out / "projection.csv").is_file()


def _pty_inspect(path: Path, width: int = 80) -> str:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, width, 0, 0))
    proc = subprocess.Popen(
        [_dtools_bin(), "inspect", str(path)],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=_tool_env(columns=str(width)),
        close_fds=True,
    )
    os.close(slave)
    chunks: list[bytes] = []
    while True:
        try:
            data = os.read(master, 8192)
        except OSError:
            break
        if not data:
            break
        chunks.append(data)
    os.close(master)
    assert proc.wait() == 0
    return b"".join(chunks).decode("utf-8", "replace")


def test_inspect_projection_80col_command_is_copyable(tmp_path: Path):
    ds = _dataset_mode_dir(tmp_path / "projection dataset with spaces")
    _write_proj_calib(ds / "calib.json")
    report = inspect_raw_dataset(ds)
    ready = report.projection_readiness
    assert ready is not None and ready.ready and ready.suggested_command
    rendered = _render_width(report, 80)
    extracted = _extract_check_projection_command(rendered)
    assert extracted == ready.suggested_command
    _bash_run_suggested(extracted, tmp_path / "ds80_out")

    cli = subprocess.run(
        [_dtools_bin(), "inspect", str(ds)],
        env=_tool_env(columns="80"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0, cli.stdout + cli.stderr
    cli_cmd = _extract_check_projection_command(cli.stdout)
    assert cli_cmd == ready.suggested_command
    _bash_run_suggested(cli_cmd, tmp_path / "ds80_cli_out")

    pty_cmd = _extract_check_projection_command(_pty_inspect(ds, 80))
    assert pty_cmd == ready.suggested_command
    _bash_run_suggested(pty_cmd, tmp_path / "ds80_pty_out")

    img = _image_mode_dir(tmp_path / "img path's [demo]")
    _write_proj_calib(img / "calib.json")
    image_report = inspect_raw_dataset(img)
    image_ready = image_report.projection_readiness
    assert image_ready is not None and image_ready.ready and image_ready.suggested_command
    image_cmd = _extract_check_projection_command(_render_width(image_report, 80))
    assert image_cmd == image_ready.suggested_command
    _bash_run_suggested(image_cmd, tmp_path / "img80_out")
    image_pty_cmd = _extract_check_projection_command(_pty_inspect(img, 80))
    assert image_pty_cmd == image_ready.suggested_command
    _bash_run_suggested(image_pty_cmd, tmp_path / "img80_pty_out")


def test_inspect_projection_bad_sample_row_and_empty_points_match_check_projection(tmp_path: Path):
    bad = _dataset_mode_dir(tmp_path / "bad_row")
    _write_proj_calib(bad / "calib.json")
    (bad / "projection_points.csv").write_text(
        "frame_index,id,x,y,z\n0,a,oops,0,1\n", encoding="utf-8"
    )
    bad_report = inspect_raw_dataset(bad)
    bad_ready = bad_report.projection_readiness
    assert bad_ready is not None and bad_ready.ready is False
    assert bad_ready.suggested_command is None
    with pytest.raises(ValueError) as bad_exc:
        check_dataset_projection(bad, tmp_path / "bad_row_out", calib_path=bad / "calib.json")
    assert bad_ready.issues[0] == str(bad_exc.value)
    assert "不是数值: 'oops'" in bad_ready.issues[0]
    assert "暂不可运行" in _render_plain(bad_report)

    empty = _dataset_mode_dir(tmp_path / "empty_points")
    _write_proj_calib(empty / "calib.json")
    (empty / "projection_points.csv").write_bytes(b"")
    empty_report = inspect_raw_dataset(empty)
    empty_ready = empty_report.projection_readiness
    assert empty_ready is not None and empty_ready.ready is False
    with pytest.raises(ValueError) as empty_exc:
        check_dataset_projection(empty, tmp_path / "empty_out", calib_path=empty / "calib.json")
    assert empty_ready.issues[0] == str(empty_exc.value)
    assert empty_ready.issues[0] == "projection_points.csv 第 1 行缺少列: frame_index, id, x, y, z"
    assert "无法读取表头" not in "".join(empty_ready.issues)

    image_empty = _image_mode_dir(tmp_path / "empty_image_points")
    _write_proj_calib(image_empty / "calib.json")
    (image_empty / "points.csv").write_bytes(b"")
    image_report = inspect_raw_dataset(image_empty)
    image_ready = image_report.projection_readiness
    assert image_ready is not None and image_ready.ready is False
    with pytest.raises(ValueError) as image_exc:
        check_projection(
            image_empty / "left.png",
            image_empty / "calib.json",
            image_empty / "points.csv",
            tmp_path / "empty_img_out",
        )
    assert image_ready.issues[0] == str(image_exc.value)
    assert image_ready.issues[0] == "points.csv 缺少列: id, x, y, z"


def test_inspect_projection_corrupt_calib_matches_check_projection(tmp_path: Path):
    ds = _dataset_mode_dir(tmp_path / "bad_calib")
    (ds / "calib.json").write_text("{invalid json", encoding="utf-8")
    report = inspect_raw_dataset(ds)
    ready = report.projection_readiness
    assert ready is not None and ready.ready is False
    assert ready.calib_path == "calib.json"
    assert "缺少双目标定文件" not in ready.missing_items
    with pytest.raises(ValueError) as exc:
        check_dataset_projection(ds, tmp_path / "bad_calib_out")
    assert ready.issues[0] == str(exc.value)
    assert ready.issues[0].startswith("标定文件解析失败 (calib.json):")
    text = _render_plain(report)
    assert "calib.json" in text
    assert "缺少双目标定文件" not in text
    assert ready.issues[0] in text


_DS_XI, _DS_ALPHA = -0.18, 0.59
_DS_FX = _DS_FY = 260.0


def _kalibr_ds_dict(
    *,
    width: int = _PROJ_W,
    height: int = _PROJ_H,
    xi: float = _DS_XI,
    alpha: float = _DS_ALPHA,
    distortion: list[float] | None = None,
    distortion_model: str = "none",
    intrinsics: list[float] | None = None,
) -> dict:
    cam = {
        "camera_model": "ds",
        "distortion_model": distortion_model,
        "intrinsics": list(intrinsics or [xi, alpha, _DS_FX, _DS_FY, width / 2.0, height / 2.0]),
        "distortion_coeffs": [] if distortion is None else list(distortion),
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


def _write_kalibr_ds(path: Path, **kwargs) -> Path:
    path.write_text(yaml.safe_dump(_kalibr_ds_dict(**kwargs)), encoding="utf-8")
    return path


def test_inspect_projection_double_sphere_ready_dataset_and_image(tmp_path: Path):
    ds = _dataset_mode_dir(tmp_path / "ds_projection_dataset")
    _write_kalibr_ds(ds / "camchain.yaml")
    report = inspect_raw_dataset(ds)
    ready = report.projection_readiness
    assert ready is not None and ready.ready is True and ready.mode == "dataset"
    assert ready.calib_path == "camchain.yaml"
    assert ready.suggested_command is not None
    assert "dtools check-projection" in ready.suggested_command
    text = _render_plain(report)
    assert "可运行（数据集目录模式）" in text
    wide = _render_width(report, 200)
    assert "可校正 / 后端" in wide and "是 (native_double_sphere)" in wide
    assert "OpenCV 可校正" not in wide
    _run_suggested_command(ready.suggested_command, tmp_path / "ds_ds_out")

    img = _image_mode_dir(tmp_path / "ds_projection_image")
    _write_kalibr_ds(img / "camchain.yaml")
    image_report = inspect_raw_dataset(img)
    image_ready = image_report.projection_readiness
    assert image_ready is not None and image_ready.ready is True and image_ready.mode == "image"
    assert image_ready.suggested_command is not None
    assert "--calib" in image_ready.suggested_command
    assert "--points" in image_ready.suggested_command
    image_text = _render_plain(image_report)
    assert "可运行（单帧图片模式）" in image_text
    _run_suggested_command(image_ready.suggested_command, tmp_path / "ds_img_out")


@pytest.mark.parametrize(
    ("kind", "mutate"),
    [
        ("dataset", "alpha"),
        ("dataset", "xi"),
        ("dataset", "distortion"),
        ("dataset", "param_count"),
        ("image", "alpha"),
    ],
)
def test_inspect_projection_invalid_double_sphere_matches_check_projection(
    tmp_path: Path, kind: str, mutate: str
):
    root = tmp_path / f"{kind}_ds_{mutate}"
    if kind == "dataset":
        _dataset_mode_dir(root)
    else:
        _image_mode_dir(root)
    kwargs: dict = {}
    if mutate == "alpha":
        kwargs["alpha"] = 1.2
    elif mutate == "xi":
        kwargs["xi"] = -1.0
    elif mutate == "distortion":
        kwargs["distortion"] = [0.1, 0.0, 0.0, 0.0]
    else:
        kwargs["intrinsics"] = [_DS_XI, _DS_ALPHA, _DS_FX, _DS_FY, _PROJ_W / 2.0]
    calib = _write_kalibr_ds(root / "camchain.yaml", **kwargs)

    report = inspect_raw_dataset(root)
    ready = report.projection_readiness
    assert ready is not None and ready.ready is False
    assert ready.issues
    inspect_reason = ready.issues[0]
    assert "double_sphere 标定无效" in inspect_reason

    if kind == "dataset":
        with pytest.raises(ValueError) as exc:
            check_dataset_projection(root, tmp_path / "bad_ds_ds_out", calib_path=calib)
    else:
        with pytest.raises(ValueError) as exc:
            check_projection(root / "left.png", calib, root / "points.csv", tmp_path / "bad_ds_img_out")
    assert inspect_reason == str(exc.value)
    assert inspect_reason in _render_plain(report)


def test_inspect_projection_double_sphere_80col_command_is_copyable(tmp_path: Path):
    ds = _dataset_mode_dir(tmp_path / "ds projection with spaces")
    _write_kalibr_ds(ds / "camchain.yaml")
    report = inspect_raw_dataset(ds)
    ready = report.projection_readiness
    assert ready is not None and ready.ready and ready.suggested_command
    extracted = _extract_check_projection_command(_render_width(report, 80))
    assert extracted == ready.suggested_command
    _bash_run_suggested(extracted, tmp_path / "ds80_ds_out")

    cli = subprocess.run(
        [_dtools_bin(), "inspect", str(ds)],
        env=_tool_env(columns="80"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0, cli.stdout + cli.stderr
    cli_cmd = _extract_check_projection_command(cli.stdout)
    assert cli_cmd == ready.suggested_command
    _bash_run_suggested(cli_cmd, tmp_path / "ds80_ds_cli_out")

    pty_cmd = _extract_check_projection_command(_pty_inspect(ds, 80))
    assert pty_cmd == ready.suggested_command
    _bash_run_suggested(pty_cmd, tmp_path / "ds80_ds_pty_out")


_RECT_W, _RECT_H, _RECT_N = 64, 48, 2


def _write_rectify_plain(root: Path, *, width: int = _RECT_W, height: int = _RECT_H) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    left = np.full((height, width, 3), 40, dtype=np.uint8)
    right = np.full((height, width, 3), 90, dtype=np.uint8)
    left[8:24, 8:24] = (20, 180, 220)
    right[8:24, 12:28] = (20, 180, 220)
    _write_mp4(root / "left.mp4", [left] * _RECT_N, fps=10)
    _write_mp4(root / "right.mp4", [right] * _RECT_N, fps=10)
    _write_kalibr_yaml(root / "camchain.yaml", width=width, height=height)
    return root


def _cli_plain(result) -> str:
    return _plain(result.output + (result.stderr or ""))


def test_cli_stereo_rectify_success_and_crop_valid_roi(tmp_path: Path):
    src = _write_rectify_plain(tmp_path / "stereo_src")
    out = tmp_path / "stereo_out"
    result = CliRunner().invoke(app, ["stereo", "rectify", str(src), "-o", str(out)])
    text = _cli_plain(result)
    assert result.exit_code == 0, text
    assert "Traceback" not in text
    assert (out / "left_rectified.mp4").is_file()
    assert (out / "right_rectified.mp4").is_file()
    meta = json.loads((out / "rectify_metadata.json").read_text(encoding="utf-8"))
    assert meta["roi_crop_applied"] is False
    assert meta["frame_count"] == _RECT_N

    crop_out = tmp_path / "stereo_crop_out"
    cropped = CliRunner().invoke(
        app, ["stereo", "rectify", str(src), "-o", str(crop_out), "--crop-valid-roi"]
    )
    crop_text = _cli_plain(cropped)
    assert cropped.exit_code == 0, crop_text
    crop_meta = json.loads((crop_out / "rectify_metadata.json").read_text(encoding="utf-8"))
    assert crop_meta["roi_crop_applied"] is True
    assert (crop_out / "left_rectified.mp4").is_file()


def test_cli_stereo_rectify_friendly_errors(tmp_path: Path):
    src = _write_rectify_plain(tmp_path / "stereo_err")
    runner = CliRunner()

    missing = runner.invoke(
        app,
        ["stereo", "rectify", str(src), "-o", str(tmp_path / "missing_out"), "--calib", "no_such_calib.yaml"],
    )
    missing_text = _cli_plain(missing)
    assert missing.exit_code == 1, missing_text
    assert "Traceback" not in missing_text
    assert "双目校正失败" in missing_text

    out = tmp_path / "exists_out"
    first = runner.invoke(app, ["stereo", "rectify", str(src), "-o", str(out)])
    assert first.exit_code == 0, _cli_plain(first)
    again = runner.invoke(app, ["stereo", "rectify", str(src), "-o", str(out)])
    again_text = _cli_plain(again)
    assert again.exit_code == 1, again_text
    assert "Traceback" not in again_text
    assert "--overwrite" in again_text

    bad_codec = runner.invoke(
        app,
        ["stereo", "rectify", str(src), "-o", str(tmp_path / "codec_out"), "--vcodec", "not_a_codec"],
    )
    codec_text = _cli_plain(bad_codec)
    assert bad_codec.exit_code == 1, codec_text
    assert "Traceback" not in codec_text
    assert "编码器" in codec_text

    small = tmp_path / "small_src"
    small.mkdir()
    frame = np.full((24, 32, 3), 50, dtype=np.uint8)
    _write_mp4(small / "left.mp4", [frame] * _RECT_N, fps=10)
    _write_mp4(small / "right.mp4", [frame] * _RECT_N, fps=10)
    _write_kalibr_yaml(small / "camchain.yaml", width=_RECT_W, height=_RECT_H)
    smaller = runner.invoke(app, ["stereo", "rectify", str(small), "-o", str(tmp_path / "small_out")])
    small_text = _cli_plain(smaller)
    assert smaller.exit_code == 1, small_text
    assert "Traceback" not in small_text
    assert "小于标定" in small_text

    bad_layout = runner.invoke(
        app, ["stereo", "rectify", str(src), "-o", str(tmp_path / "layout_out"), "--layout", "diagonal"]
    )
    layout_text = _cli_plain(bad_layout)
    assert bad_layout.exit_code == 1, layout_text
    assert "Traceback" not in layout_text

    bad_alpha = runner.invoke(
        app, ["stereo", "rectify", str(src), "-o", str(tmp_path / "alpha_out"), "--alpha", "1.5"]
    )
    alpha_text = _cli_plain(bad_alpha)
    assert bad_alpha.exit_code == 1, alpha_text
    assert "Traceback" not in alpha_text

    bad_crf = runner.invoke(
        app, ["stereo", "rectify", str(src), "-o", str(tmp_path / "crf_out"), "--crf", "99"]
    )
    crf_text = _cli_plain(bad_crf)
    assert bad_crf.exit_code == 1, crf_text
    assert "Traceback" not in crf_text
