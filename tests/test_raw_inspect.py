"""Tests for Stage 1 universal raw dataset content inspection (`dtools inspect`)."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image
from test_stereo_audit import _write_mp4
from typer.testing import CliRunner

from dataset_tools import RawInspectConfig, inspect_raw_dataset
from dataset_tools.cli import app
from dataset_tools.inspect.models import ModalityCategory
from dataset_tools.inspect.probes import probe_video_fast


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
    assert "Raw Dataset Basic Inspection" in res_default.output
    assert "内容分类汇总" in res_default.output
    assert "其他 / 未解析文件清单" in res_default.output
    assert "-v" in res_default.output

    res_verbose = runner.invoke(app, ["inspect", str(ds), "-v"])
    assert res_verbose.exit_code == 0, res_verbose.output
    assert "fx=280.0" in res_verbose.output
    assert "列定义:" in res_verbose.output
    assert "前几行样本:" in res_verbose.output
    assert "min=0.0" in res_verbose.output
    assert "list[str](len=2)" in res_verbose.output
    assert "[shared]" in res_verbose.output
    assert "[1]" in res_verbose.output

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
    assert "names=[j1, j2]" in res_lr.output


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
