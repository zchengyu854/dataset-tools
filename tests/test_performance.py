"""Operation-count regressions. Run with pytest -s to time planning without media I/O."""

import os
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from test_stereo_audit import _write_mp4

from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.pipeline import audit_dataset
from dataset_tools.convert.lerobot import convert_v3_to_v2 as convert
from dataset_tools.convert.lerobot import video


def test_packet_planning_single_pass(monkeypatch):
    class Packets(list):
        visits = 0

        def __iter__(self):
            for packet in super().__iter__():
                self.visits += 1
                yield packet

        def __getitem__(self, key):
            result = super().__getitem__(key)
            self.visits += len(result) if isinstance(key, slice) else 1
            return result

    n = int(os.getenv("BENCH_EPISODES", "100"))
    packets = Packets(video.PacketMeta(i, i, i, i / 30, 1, i % 100 == 0) for i in range(n * 100))
    specs = [
        video.EpisodeVideoSpec(i, Path(str(i)), i * 100 / 30, (i + 1) * 100 / 30, 100)
        for i in reversed(range(n))
    ]
    plans = []
    monkeypatch.setattr(video, "_index_packets", lambda _: (packets, 30, None, "", "", 0, 0))
    monkeypatch.setattr(video, "_remux_segments_linear", lambda _, p, *_args: plans.extend(p) or [])
    if n > 100:
        packets = list(packets)
    start = perf_counter()
    video.split_video_file(Path("synthetic"), specs)
    print("planning seconds", perf_counter() - start)
    assert [(a, b) for _, a, b, _ in plans] == [(100 * i, 100 * i + 100) for i in range(n)]
    if isinstance(packets, Packets):
        assert packets.visits < 4 * len(packets)


def test_offset_fallback_preserves_order(tmp_path, monkeypatch):
    ids = [2, 0, 1, 2, 1, 0]
    pq.write_table(pa.table({"episode_index": ids, "row": range(6)}), tmp_path / "data.parquet")
    records = [
        {
            "data/chunk_index": 0,
            "data/file_index": 0,
            "episode_index": i,
            "dataset_from_index": 2 * i,
            "dataset_to_index": 2 * i + 2,
        }
        for i in range(3)
    ]
    scans = []
    equal = convert.pc.equal

    def count(column, value):
        scans.append(len(column))
        return equal(column, value)

    monkeypatch.setattr(convert.pc, "equal", count)
    total, warnings = convert._convert_data(tmp_path, tmp_path, records, 1000, "data.parquet")
    assert total == 6 and len(warnings) == 3
    for i in range(3):
        path = tmp_path / convert.V21_DATA_PATH_TEMPLATE.format(episode_chunk=0, episode_index=i)
        assert pq.read_table(path)["row"].to_pylist() == [j for j, v in enumerate(ids) if v == i]
    assert sum(scans) <= len(ids)
    records[-1]["episode_index"] = 99
    total, warnings = convert._convert_data(tmp_path, tmp_path, records, 1000, "data.parquet")
    assert total == 4
    assert warnings[-1].code == "DATA_SLICE_FALLBACK_LENGTH_MISMATCH"


def test_decode_once_per_eye(tmp_path, monkeypatch):
    frames = [np.full((64, 96, 3), i * 6, np.uint8) for i in range(32)]
    for eye in ("left", "right"):
        _write_mp4(tmp_path / f"{eye}.mp4", frames)
    original = av.open
    opened = []

    def track(path, *args, **kwargs):
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(av, "open", track)
    report = audit_dataset(tmp_path, AuditConfig(output_dir=tmp_path / "out", frame_index=17))
    assert report.stereo_qa.samples[0].frame_index == 17
    assert len(opened) == 4  # One packet scan and one pixel decode per eye.


def test_corrupt_video_is_reported(tmp_path):
    (tmp_path / "cam0_left.mp4").write_bytes(b"broken")
    (tmp_path / "cam1_right.mp4").write_bytes(b"broken")
    report = audit_dataset(tmp_path, AuditConfig(output_dir=tmp_path / "out"))
    assert "VIDEO_LEFT_READ_ERROR" in {finding.code for finding in report.findings}


def test_forced_reencode_skips_packet_index(tmp_path, monkeypatch):
    src = tmp_path / "src.mp4"
    _write_mp4(src, [np.full((64, 96, 3), i * 6, np.uint8) for i in range(32)])
    spec = video.EpisodeVideoSpec(0, tmp_path / "out.mp4", 0, 1, 30)

    def unexpected(*args):
        raise AssertionError("forced reencoding does not need remux planning")

    monkeypatch.setattr(video, "_index_packets", unexpected)
    result = video.split_video_file(src, [spec], mode=video.VideoSplitMode.REENCODE, fps_override=30)
    assert result[0].frame_count == 30
    assert video.probe_video(spec.dest_path).frame_count == 30


def test_unequal_eyes_use_common_frame_range(tmp_path):
    frames = [np.full((64, 96, 3), i * 6, np.uint8) for i in range(32)]
    _write_mp4(tmp_path / "left.mp4", frames)
    _write_mp4(tmp_path / "right.mp4", frames[:15])
    report = audit_dataset(tmp_path, AuditConfig(output_dir=tmp_path / "out", frame_index=29))
    assert report.stereo_qa.samples[0].frame_index == 14


def test_packet_spans_with_reordering_and_overlap():
    pts = [0, 3, 1, 2, 6, 4, 5, 7]
    packets = [video.PacketMeta(i, t, i, t / 30, 1, True) for i, t in enumerate(pts)]
    cursor = 0
    for i in range(8):
        spec = video.EpisodeVideoSpec(i, Path(str(i)), i / 30, (i + 3) / 30)
        cursor, stop = video._find_packet_span(packets, spec, 30, cursor)
        start = next(j for j, t in enumerate(pts) if t >= i)
        end = next((j for j, t in enumerate(pts) if j > start and t >= i + 3), len(pts))
        assert (cursor, stop) == (start, end)
