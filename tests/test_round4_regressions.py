"""Round 4 TDD regression tests covering P1/P2 fixes, unification, and cross-stage consistency."""

from __future__ import annotations

import builtins
import io
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest
from test_stereo_audit import _write_mp4
from typer.testing import CliRunner

from dataset_tools import RawInspectConfig, inspect_raw_dataset
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.timestamps import inspect_timestamps
from dataset_tools.basic.models import ModalityCategory
from dataset_tools.basic.probes import probe_timestamp_bounded
from dataset_tools.cli import app
from dataset_tools.common.discovery import DiscoveredAssets

# ---------------------------------------------------------------------------
# P1-1: Exception isolation per file
# ---------------------------------------------------------------------------


def test_p1_1_permission_error_isolated(tmp_path: Path, monkeypatch):
    ds = tmp_path / "perm_ds"
    ds.mkdir()
    bad = ds / "timestamps_locked.csv"
    bad.write_text("timestamp_ms\n1000\n1033\n", encoding="utf-8")
    good = ds / "ok.txt"
    good.write_text("still readable\n", encoding="utf-8")
    good_ts = ds / "timestamps_ok.csv"
    good_ts.write_text("timestamp_ms\n1000\n1033\n1066\n", encoding="utf-8")

    # Use monkeypatch so test works reliably even under root/privileged containers
    orig_open = Path.open

    def deny_locked(self, *args, **kwargs):
        if self.name == "timestamps_locked.csv":
            raise PermissionError(13, "Permission denied", str(self))
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_locked)
    if os.geteuid() != 0:
        bad.chmod(0)
    try:
        rep = inspect_raw_dataset(ds)
    finally:
        if os.geteuid() != 0:
            bad.chmod(stat.S_IRUSR | stat.S_IWUSR)

    assert rep.total_files == 3
    bad_anoms = [a for a in rep.anomalies if a.code == "UNREADABLE_FILE" and a.path == "timestamps_locked.csv"]
    assert len(bad_anoms) == 1  # No duplicate UNREADABLE_FILE for the same file
    assert any(t.relative_path == "timestamps_ok.csv" for t in rep.timestamps)
    assert any(t.relative_path == "ok.txt" for g in rep.text_groups for t in g.sampled)


def test_p1_1_file_deleted_after_scan_isolated(tmp_path: Path, monkeypatch):
    ds = tmp_path / "vanished_ds"
    ds.mkdir()
    gone = ds / "timestamps_gone.csv"
    gone.write_text("timestamp_ms\n1000\n1033\n", encoding="utf-8")
    good = ds / "notes.txt"
    good.write_text("hello world\n", encoding="utf-8")

    from dataset_tools.basic import pipeline as pipe_mod

    orig_scan = pipe_mod.scan_target

    def scan_then_unlink(target, cfg):
        res = orig_scan(target, cfg)
        gone.unlink()
        return res

    monkeypatch.setattr(pipe_mod, "scan_target", scan_then_unlink)
    rep = inspect_raw_dataset(ds)

    bad_anoms = [a for a in rep.anomalies if a.code == "UNREADABLE_FILE" and a.path == "timestamps_gone.csv"]
    assert len(bad_anoms) == 1
    assert any(t.relative_path == "notes.txt" for g in rep.text_groups for t in g.sampled)


def test_p1_1_oversized_and_multiline_csv_field_isolated(tmp_path: Path):
    ds = tmp_path / "huge_csv_field"
    ds.mkdir()
    # Multiline quoted CSV field exceeding csv.field_size_limit() (131072 bytes)
    multiline_lines = ['timestamp_ms,note']
    multiline_lines.append('1000,"' + ("x" * 60_000))
    multiline_lines.append("y" * 60_000)
    multiline_lines.append("z" * 40_000 + '"')
    multiline_lines.append("1033,ok")
    (ds / "timestamps_multiline.csv").write_text("\n".join(multiline_lines) + "\n", encoding="utf-8")

    # Single-line field > 131072 bytes
    (ds / "timestamps_longline.csv").write_text(
        "timestamp_ms,note\n1000," + ("a" * 150_000) + "\n1033,ok\n", encoding="utf-8"
    )
    (ds / "timestamps_good.csv").write_text("timestamp_ms\n1000\n1033\n1066\n", encoding="utf-8")
    (ds / "ok.txt").write_text("alive\n", encoding="utf-8")

    rep = inspect_raw_dataset(ds)
    assert rep.total_files == 4
    assert any(t.relative_path == "timestamps_good.csv" for t in rep.timestamps)
    assert any(t.relative_path == "ok.txt" for g in rep.text_groups for t in g.sampled)
    # Must not crash and must not duplicate anomalies for the same path
    paths = [a.path for a in rep.anomalies if a.code == "UNREADABLE_FILE"]
    assert len(paths) == len(set(paths))


def test_p1_1_non_utf8_timestamp_files_isolated(tmp_path: Path):
    ds = tmp_path / "non_utf8_ts"
    ds.mkdir()
    (ds / "timestamps_bad.csv").write_bytes(b"timestamp_ms\n\xff\xfe\x80\x81\n1033\n")
    (ds / "timestamps_bad.json").write_bytes(b"\xff\xfe\x80\x81")
    (ds / "timestamps_bad.jsonl").write_bytes(b"\xff\xfe\x80\x81\n")
    (ds / "timestamps_bad.txt").write_bytes(b"\xff\xfe\x80\x81\n1033\n")
    (ds / "timestamps_ok.txt").write_text("1000\n1033\n1066\n", encoding="utf-8")

    rep = inspect_raw_dataset(ds)
    assert rep.total_files == 5
    assert any(t.relative_path == "timestamps_ok.txt" for t in rep.timestamps)
    # Direct probe call must also not raise
    for fname in ("timestamps_bad.csv", "timestamps_bad.json", "timestamps_bad.jsonl", "timestamps_bad.txt"):
        p = ds / fname
        info, err, consumed = probe_timestamp_bounded(p, fname, p.stat().st_size)
        assert info is None
        assert consumed >= 0
        assert err is not None


# ---------------------------------------------------------------------------
# P1-2: Restore previously supported timestamp formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "content", "expected_streams", "expected_unit"),
    [
        (
            "timestamps.json",
            json.dumps([{"timestamp": 1}, {"timestamp": 2}]),
            {"shared": [1.0, 2.0]},
            "s",
        ),
        (
            "timestamps.json",
            json.dumps([
                {"frame": 0, "timestamp": 1000},
                {"frame": 1, "timestamp": 1033},
                {"frame": 2, "timestamp": 1066},
            ]),
            {"shared": [1000.0, 1033.0, 1066.0]},
            "ms",
        ),
        (
            "timestamps.jsonl",
            '{"left": 1, "right": 2}\n{"left": 3, "right": 4}\n',
            {"left": [1.0, 3.0], "right": [2.0, 4.0]},
            "ms",
        ),
        (
            "timestamps.txt",
            "timestamp_ms\n1000\n1033\n1066\n",
            {"shared": [1000.0, 1033.0, 1066.0]},
            "ms",
        ),
        (
            "timestamps.json",
            json.dumps([1000, 1033, 1066]),
            {"shared": [1000.0, 1033.0, 1066.0]},
            "ms",
        ),
        (
            "timestamps.json",
            json.dumps({"timestamps": [1000, 1033, 1066], "unit": "ms"}),
            {"shared": [1000.0, 1033.0, 1066.0]},
            "ms",
        ),
        (
            "timestamps.json",
            json.dumps({"left": [1000, 1033], "right": [1001, 1034], "unit": "ms"}),
            {"left": [1000.0, 1033.0], "right": [1001.0, 1034.0]},
            "ms",
        ),
        (
            "timestamps.txt",
            "\ufeff# timestamp_us\r\n\r\n1000000\r\n1033333\r\n1066666\r\n",
            {"shared": [1000000.0, 1033333.0, 1066666.0]},
            "us",
        ),
        (
            "timestamps.csv",
            "\ufeff# comment line\r\n\r\nframe,timestamp_ns\r\n0,1000000000\r\n1,1033333333\r\n",
            {"shared": [1000000000.0, 1033333333.0]},
            "ns",
        ),
        (
            "timestamps.tsv",
            "\ufeffleft_ts_ms\tright_ts_ms\r\n1000\t1001\r\n1033\t1034\r\n",
            {"left": [1000.0, 1033.0], "right": [1001.0, 1034.0]},
            "ms",
        ),
        (
            "timestamps.json",
            json.dumps({"cam0": [1000, 1033], "cam1": [1001, 1034], "unit": "ms"}),
            {"left": [1000.0, 1033.0], "right": [1001.0, 1034.0]},
            "ms",
        ),
        (
            "timestamps.jsonl",
            '{"frame": 0, "t": 0.0}\n{"frame": 1, "t": 0.033}\n{"frame": 2, "t": 0.066}\n',
            {"shared": [0.0, 0.033, 0.066]},
            "s",
        ),
        (
            "timestamps.json",
            json.dumps({"times": [0.0, 0.5, 1.0], "unit": "s"}),
            {"shared": [0.0, 0.5, 1.0]},
            "s",
        ),
    ],
)
def test_p1_2_formats_and_cross_stage_consistency(
    tmp_path: Path, filename: str, content: str, expected_streams: dict[str, list[float]], expected_unit: str
):
    d = tmp_path / "fmt"
    d.mkdir()
    fpath = d / filename
    fpath.write_text(content, encoding="utf-8")

    # Stage 1: inspect
    insp = inspect_raw_dataset(d)
    assert len(insp.timestamps) == 1, f"failed to detect {filename}: {content!r}"
    s1_streams = {s.label: s for s in insp.timestamps[0].streams}
    assert set(s1_streams) == set(expected_streams)

    # Stage 2: audit
    assets = DiscoveredAssets(root=d, shared_timestamps=fpath)
    ts_rep, _ = inspect_timestamps(assets, None, [], [], AuditConfig())
    s2_list = [r for r in (ts_rep.left, ts_rep.right) if r is not None]
    s2_streams = {r.label: r for r in s2_list}
    assert set(s2_streams) == set(expected_streams)

    for lbl, vals in expected_streams.items():
        s1, s2 = s1_streams[lbl], s2_streams[lbl]
        assert s1.count == s2.count == len(vals)
        assert s1.unit == s2.unit == expected_unit
        assert s1.start_raw == s2.start_raw == vals[0]
        assert s1.end_raw == s2.end_raw == vals[-1]
        assert s1.duration_s == s2.duration_s
        assert s1.effective_fps == s2.effective_fps
        assert s1.truncated is False
        assert s1.total_count == len(vals)


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("timestamps.json", '{"timestamps": [1.0, NaN, 3.0], "unit": "s"}'),
        ("timestamps.json", '{"timestamps": [1.0, Infinity, 3.0], "unit": "s"}'),
        ("timestamps.json", '{"timestamps": [1.0, null, 3.0], "unit": "s"}'),
        ("timestamps.json", '{"timestamps": [1.0, [2.0], 3.0], "unit": "s"}'),
        ("timestamps.json", '{"timestamps": [1.0, 2.0], "unit": "invalid_unit"}'),
        ("timestamps.jsonl", '{"timestamp": 1.0}\n{"timestamp": null}\n'),
        ("timestamps.csv", "timestamp_ms\n1000\nNaN\n1066\n"),
        ("timestamps.txt", "1000\ninf\n1066\n"),
    ],
)
def test_p1_2_invalid_values_reported_not_silently_dropped(tmp_path: Path, filename: str, content: str):
    d = tmp_path / "invalid_ts"
    d.mkdir()
    (d / filename).write_text(content, encoding="utf-8")

    rep = inspect_raw_dataset(d)
    assert rep.timestamps == []
    assert any(a.code == "UNREADABLE_FILE" and a.path == filename for a in rep.anomalies)


# ---------------------------------------------------------------------------
# P1-3: Headerless frame index must NOT be misclassified as left/right
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected_labels", "expected_counts", "expected_starts"),
    [
        ("0,1000\n1,1033\n2,1066\n", ["shared"], [3], [1000.0]),
        ("1,1000\n2,1033\n3,1066\n", ["shared"], [3], [1000.0]),
        ("1000,1001\n1033,1034\n1066,1067\n", ["left", "right"], [3, 3], [1000.0, 1001.0]),
        ("frame,timestamp_ns\n0,1000000000\n1,1033000000\n", ["shared"], [2], [1000000000.0]),
        ("left_timestamp,right_timestamp\n1000,1001\n1033,1034\n", ["left", "right"], [2, 2], [1000.0, 1001.0]),
        # Single-column sequential numbers MUST NOT be dropped
        ("0\n1\n2\n3\n", ["shared"], [4], [0.0]),
    ],
)
def test_p1_3_frame_index_vs_stereo_streams(
    tmp_path: Path,
    content: str,
    expected_labels: list[str],
    expected_counts: list[int],
    expected_starts: list[float],
):
    d = tmp_path / "idx_test"
    d.mkdir()
    p = d / "timestamps.csv"
    p.write_text(content, encoding="utf-8")

    insp = inspect_raw_dataset(d)
    assert len(insp.timestamps) == 1
    assert [s.label for s in insp.timestamps[0].streams] == expected_labels
    assert [s.count for s in insp.timestamps[0].streams] == expected_counts
    assert [s.start_raw for s in insp.timestamps[0].streams] == expected_starts

    assets = DiscoveredAssets(root=d, shared_timestamps=p)
    ts_rep, _ = inspect_timestamps(assets, None, [], [], AuditConfig())
    s2 = [r for r in (ts_rep.left, ts_rep.right) if r is not None]
    assert [r.label for r in s2] == expected_labels
    assert [r.count for r in s2] == expected_counts
    assert [r.start_raw for r in s2] == expected_starts


# ---------------------------------------------------------------------------
# P1-4: Large JSON must parse structurally, never regex-scrape numbers
# ---------------------------------------------------------------------------


def test_p1_4_large_json_object_array_only_extracts_timestamp_field(tmp_path: Path):
    d = tmp_path / "big_json_obj"
    d.mkdir()
    # > 600 KiB JSON object array with frame, position, action, timestamp, and tricky strings
    records = [
        {
            "frame": i,
            "id": i + 100,
            "position": [i * 0.1, i * 0.2, i * 0.3],
            "action": [1.5, -2.5],
            "note": 'quoted "timestamp": 999999 and [1, 2, 3] and {braces}',
            "timestamp": 1000 + i * 33,
        }
        for i in range(4000)
    ]
    p = d / "timestamps.json"
    p.write_text(json.dumps(records), encoding="utf-8")
    assert p.stat().st_size > 512 * 1024

    rep = inspect_raw_dataset(d)
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    assert len(rep.timestamps) == 1
    ts = rep.timestamps[0]
    assert ts.truncated is True
    assert len(ts.streams) == 1
    s = ts.streams[0]
    assert s.label == "shared"
    assert s.start_raw == 1000.0
    # Must NOT have extracted 0, 100, 0.1, 1.5, 999999, etc.
    assert s.effective_fps is not None and 25.0 <= s.effective_fps <= 35.0
    assert s.sampled_count is not None and s.sampled_count == s.count
    assert s.total_count is None
    assert s.duration_s is None
    assert s.sample_duration_s is not None and s.sample_duration_s > 0


def test_p1_4_large_json_numeric_and_stereo_arrays(tmp_path: Path):
    d = tmp_path / "big_json_arrs"
    d.mkdir()
    # Large numeric array
    arr_p = d / "timestamps_arr.json"
    arr_p.write_text(json.dumps([1000 + i * 10 for i in range(100_000)]), encoding="utf-8")
    assert arr_p.stat().st_size > 512 * 1024

    # Large stereo JSON with timestamp key after metadata & escaped strings
    lr_p = d / "timestamps_lr.json"
    prefix_obj = {"meta": 'note with "timestamps": [999, 998]', "unit": "ms"}
    left_vals = ",".join(str(1000 + i * 33) for i in range(60_000))
    right_vals = ",".join(str(1001 + i * 33) for i in range(60_000))
    lr_p.write_text(
        json.dumps(prefix_obj)[:-1] + f', "left": [{left_vals}], "right": [{right_vals}]}}',
        encoding="utf-8",
    )
    assert lr_p.stat().st_size > 512 * 1024

    rep = inspect_raw_dataset(d)
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    by_path = {t.relative_path: t for t in rep.timestamps}
    assert "timestamps_arr.json" in by_path
    s_arr = by_path["timestamps_arr.json"].streams[0]
    assert s_arr.start_raw == 1000.0
    assert s_arr.unit == "ms"
    assert s_arr.effective_fps is not None and 95.0 <= s_arr.effective_fps <= 105.0
    assert "timestamps_lr.json" in by_path
    s_lr = by_path["timestamps_lr.json"].streams[0]
    assert s_lr.label == "left"
    assert s_lr.start_raw == 1000.0
    assert s_lr.unit == "ms"


# ---------------------------------------------------------------------------
# P2-1: Unified cumulative read budget (including CSV fallback + UTF-8 multibyte)
# ---------------------------------------------------------------------------


def test_p2_1_csv_fallback_shares_read_budget_and_keeps_schema(tmp_path: Path, monkeypatch):
    d = tmp_path / "imu_fallback"
    d.mkdir()
    lines = ["timestamp,ax,ay,az\n"]
    lines.extend(f"{1000 + i * 10},0.1,0.2,0.3\n" for i in range(40_000))
    p = d / "imu_timestamps.csv"
    p.write_text("".join(lines), encoding="utf-8")
    assert p.stat().st_size > 700_000

    bytes_read = 0
    open_count = 0
    orig_open = builtins.open

    class Tracker:
        def __init__(self, inner):
            self._inner = inner

        def read(self, *a, **kw):
            nonlocal bytes_read
            data = self._inner.read(*a, **kw)
            bytes_read += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
            return data

        def readline(self, *a, **kw):
            nonlocal bytes_read
            data = self._inner.readline(*a, **kw)
            bytes_read += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
            return data

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def t_open(file, *a, **kw):
        nonlocal open_count
        inner = orig_open(file, *a, **kw)
        if isinstance(file, (str, Path)) and Path(file).name == "imu_timestamps.csv":
            open_count += 1
            return Tracker(inner)
        return inner

    monkeypatch.setattr(builtins, "open", t_open)
    monkeypatch.setattr(io, "open", t_open)

    rep = inspect_raw_dataset(d)
    assert 0 < bytes_read <= 512 * 1024
    assert open_count == 1
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    assert rep.timestamps == []
    # Must preserve schema, column names, and sample rows via prefix reuse!
    assert len(rep.tabular_groups) == 1
    tb = rep.tabular_groups[0].sampled[0]
    assert [c.name for c in tb.columns] == ["timestamp", "ax", "ay", "az"]
    assert tb.sample_rows
    assert tb.row_count_estimated is True


def test_p2_1_multibyte_utf8_budget_counted_in_bytes(tmp_path: Path, monkeypatch):
    d = tmp_path / "utf8_budget"
    d.mkdir()
    # 3-byte Chinese chars in each row
    lines = ["timestamp,描述\n"]
    lines.extend(f"{1000 + i * 10},机器人关节状态测试数据_{i}\n" for i in range(20_000))
    p = d / "imu_timestamps.csv"
    p.write_text("".join(lines), encoding="utf-8")
    assert p.stat().st_size > 700_000

    bytes_read = 0
    orig_open = builtins.open

    class Tracker:
        def __init__(self, inner):
            self._inner = inner

        def read(self, *a, **kw):
            nonlocal bytes_read
            data = self._inner.read(*a, **kw)
            bytes_read += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
            return data

        def readline(self, *a, **kw):
            nonlocal bytes_read
            data = self._inner.readline(*a, **kw)
            bytes_read += len(data) if isinstance(data, (bytes, bytearray)) else len(data.encode("utf-8"))
            return data

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def t_open(file, *a, **kw):
        inner = orig_open(file, *a, **kw)
        if isinstance(file, (str, Path)) and Path(file).name == "imu_timestamps.csv":
            return Tracker(inner)
        return inner

    monkeypatch.setattr(builtins, "open", t_open)
    monkeypatch.setattr(io, "open", t_open)

    rep = inspect_raw_dataset(d)
    assert 0 < bytes_read <= 512 * 1024
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    assert [c.name for c in rep.tabular_groups[0].sampled[0].columns] == ["timestamp", "描述"]


# ---------------------------------------------------------------------------
# P2-2: Exact first/middle/last sampling after fallback merge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 5, 10, 20])
def test_p2_2_exact_sampling_after_timestamp_fallback(tmp_path: Path, k: int):
    from dataset_tools.common.sampling import select_sample_indices

    d = tmp_path / f"sample_k_{k}"
    d.mkdir()
    names = [f"a{i}.csv" for i in range(7)] + ["timestamps_a.csv", "timestamps_b.csv"]
    for name in names:
        (d / name).write_text("col_a,col_b\n1,2\n", encoding="utf-8")

    rep = inspect_raw_dataset(d, RawInspectConfig(samples_per_group=k))
    assert rep.timestamps == []
    assert len(rep.tabular_groups) == 1
    grp = rep.tabular_groups[0]
    assert grp.file_count == len(names)
    expected_idxs = select_sample_indices(len(names), k, False)
    expected = [sorted(names)[i] for i in expected_idxs]
    actual = [s.relative_path for s in grp.sampled]
    assert actual == expected


def test_p2_2_multiple_fallbacks_head_mid_tail_and_order_independent(tmp_path: Path, monkeypatch):
    d = tmp_path / "order_indep"
    d.mkdir()
    names = [
        "00_timestamps_head.csv",
        "a0.csv", "a1.csv", "a2.csv", "a3.csv", "a4.csv", "a5.csv", "a6.csv",
        "m_timestamps_mid.csv",
        "timestamps_tail1.csv",
        "timestamps_tail2.csv",
    ]
    for n in names:
        (d / n).write_text("x,y\n1,2\n", encoding="utf-8")

    expected = ["00_timestamps_head.csv", "a4.csv", "timestamps_tail2.csv"]
    rep1 = inspect_raw_dataset(d, RawInspectConfig(samples_per_group=3))
    assert [s.relative_path for s in rep1.tabular_groups[0].sampled] == expected

    # Reverse os.scandir order
    orig_scandir = os.scandir

    class ReverseScan:
        def __init__(self, path):
            self._entries = list(reversed(list(orig_scandir(path))))

        def __enter__(self):
            return iter(self._entries)

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(os, "scandir", ReverseScan)
    rep2 = inspect_raw_dataset(d, RawInspectConfig(samples_per_group=3))
    assert [s.relative_path for s in rep2.tabular_groups[0].sampled] == expected


# ---------------------------------------------------------------------------
# P2-3: Distinguish sampled count vs total count & sample span vs full duration
# ---------------------------------------------------------------------------


def test_p2_3_sampled_vs_total_count_and_duration(tmp_path: Path):
    d = tmp_path / "count_semantics"
    d.mkdir()
    # 40,000 timestamps at 10ms interval -> actual total duration = 399.99s
    p = d / "timestamps.csv"
    p.write_text("timestamp_ms\n" + "\n".join(str(i * 10) for i in range(40_000)) + "\n", encoding="utf-8")
    # Small complete file
    small = d / "timestamps_small.csv"
    small.write_text("timestamp_ms\n0\n10\n20\n30\n", encoding="utf-8")

    rep = inspect_raw_dataset(d)
    by_path = {t.relative_path: t for t in rep.timestamps}

    # Truncated file
    big_s = by_path["timestamps.csv"].streams[0]
    assert big_s.truncated is True
    assert big_s.total_count is None
    assert big_s.sampled_count == big_s.count
    assert big_s.estimated_total_count is None
    assert big_s.duration_s is None
    assert big_s.sample_duration_s is not None and big_s.sample_duration_s < 399.0
    assert big_s.effective_fps is not None and 99.0 <= big_s.effective_fps <= 101.0

    # Complete file
    small_s = by_path["timestamps_small.csv"].streams[0]
    assert small_s.truncated is False
    assert small_s.total_count == 4
    assert small_s.sampled_count == 4
    assert small_s.duration_s == 0.03
    assert small_s.effective_fps == 100.0

    # CLI rendering must be honest about sampled vs total
    runner = CliRunner()
    res = runner.invoke(app, ["inspect", str(d)])
    assert res.exit_code == 0, res.output
    assert "已抽样" in res.output
    assert "总量未知" in res.output
    assert "样本跨度" in res.output
    assert "约" in res.output


# ---------------------------------------------------------------------------
# P2-4: Ordinary JSON numeric arrays must NOT be misclassified as timestamps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"positions": [10, 20]},
        {"joint_positions": [0.1, 0.2], "actions": [1, 2], "velocity": [3, 4]},
        {"actions": [1, 2, 3]},
    ],
)
def test_p2_4_ordinary_json_numeric_arrays_stay_structured(tmp_path: Path, payload: dict):
    d = tmp_path / "biz_json"
    d.mkdir()
    (d / "timestamps.json").write_text(json.dumps(payload), encoding="utf-8")

    rep = inspect_raw_dataset(d)
    assert rep.timestamps == []
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    assert len(rep.structured_groups) == 1
    st = rep.structured_groups[0].sampled[0]
    assert set(st.top_keys) == set(payload.keys())


def test_p2_4_stereo_video_and_other_modalities_conservation(tmp_path: Path):
    d = tmp_path / "mix_cons"
    d.mkdir()
    _write_mp4(d / "left.mp4", [np.full((32, 48, 3), 80, dtype=np.uint8)] * 4)
    _write_mp4(d / "right.mp4", [np.full((32, 48, 3), 80, dtype=np.uint8)] * 4)
    (d / "timestamps.csv").write_text("timestamp_ms\n0\n33\n66\n99\n", encoding="utf-8")
    (d / "raw.h5").write_bytes(b"h5")

    rep = inspect_raw_dataset(d)
    assert sum(c.file_count for c in rep.categories) == rep.total_files == 4
    assert sum(c.total_bytes for c in rep.categories) == rep.total_bytes
    assert any(c.category == ModalityCategory.TIMESTAMPS for c in rep.categories)


# ---------------------------------------------------------------------------
# Round 4.1 Review Fixes: 4 P1 bugs found in 3451b37
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "content", "expected_units"),
    [
        (
            "timestamps.json",
            json.dumps([{"timestamp_ns": 10}, {"timestamp_ns": 20}, {"timestamp_ns": 30}]),
            {"shared": "ns"},
        ),
        (
            "timestamps.json",
            json.dumps([{"timestamp_ms": 0.1}, {"timestamp_ms": 0.2}, {"timestamp_ms": 0.3}]),
            {"shared": "ms"},
        ),
        (
            "timestamps.json",
            json.dumps([
                {"left_ts_us": 1, "right_ts_us": 2},
                {"left_ts_us": 11, "right_ts_us": 12},
            ]),
            {"left": "us", "right": "us"},
        ),
        (
            "timestamps.jsonl",
            '{"timestamp_ns": 10}\n{"timestamp_ns": 20}\n{"timestamp_ns": 30}\n',
            {"shared": "ns"},
        ),
        (
            "timestamps.jsonl",
            '{"left_ts_ms": 0.1, "right_ts_ms": 0.2}\n{"left_ts_ms": 0.3, "right_ts_ms": 0.4}\n',
            {"left": "ms", "right": "ms"},
        ),
        (
            "timestamps.json",
            json.dumps({"timestamps": [1, 2, 3], "UNIT": "us"}),
            {"shared": "us"},
        ),
        (
            "timestamps.json",
            json.dumps([{"timestamp": 1, "unit": "ms"}, {"timestamp": 2, "unit": "ms"}]),
            {"shared": "ms"},
        ),
        (
            "timestamps.jsonl",
            '{"timestamp": 1, "unit": "ns"}\n{"timestamp": 2, "unit": "ns"}\n',
            {"shared": "ns"},
        ),
    ],
)
def test_p1_json_and_jsonl_preserve_explicit_and_key_units(
    tmp_path: Path, filename: str, content: str, expected_units: dict[str, str]
):
    d = tmp_path / "json_unit_keep"
    d.mkdir()
    fpath = d / filename
    fpath.write_text(content, encoding="utf-8")

    # Stage 1: inspect
    insp = inspect_raw_dataset(d)
    assert len(insp.timestamps) == 1
    s1 = {s.label: (s.unit, s.unit_confidence) for s in insp.timestamps[0].streams}
    assert {k: v[0] for k, v in s1.items()} == expected_units
    assert all(v[1] == "header" for v in s1.values())

    # Stage 2: audit
    assets = DiscoveredAssets(root=d, shared_timestamps=fpath)
    ts_rep, _ = inspect_timestamps(assets, None, [], [], AuditConfig())
    s2 = {r.label: (r.unit, r.unit_confidence) for r in (ts_rep.left, ts_rep.right) if r is not None}
    assert {k: v[0] for k, v in s2.items()} == expected_units
    assert all(v[1] == "header" for v in s2.values())


@pytest.mark.parametrize(
    ("filename", "content", "expected_label", "expected_count", "expected_unit"),
    [
        # IMU / multi-column CSV explicitly provided to audit
        (
            "imu.csv",
            "timestamp,ax,ay,az\n1000,0.1,0.2,0.3\n1033,0.2,0.3,0.4\n1066,0.3,0.4,0.5\n",
            "shared",
            3,
            "ms",
        ),
        # EuRoC-style commented header with bracketed unit + filename column
        (
            "data.csv",
            "#timestamp [ns],filename\n1700000000000000000,0.png\n1700000000033333333,1.png\n",
            "shared",
            2,
            "ns",
        ),
        # Multi-column CSV with extra exposure/gain/status columns
        (
            "frames.csv",
            "frame,timestamp_ms,exposure,gain,ok\n0,1000,10,1.0,1\n1,1033,10,1.0,1\n",
            "shared",
            2,
            "ms",
        ),
        # Headerless 3-column numeric CSV (index + ts + extra)
        (
            "raw.csv",
            "0,1000,99\n1,1033,99\n2,1066,99\n",
            "shared",
            3,
            "ms",
        ),
        # JSON object array with >2 extra metadata fields
        (
            "events.json",
            json.dumps([
                {"frame": 0, "timestamp": 1000, "a": 1, "b": 2, "c": 3},
                {"frame": 1, "timestamp": 1033, "a": 4, "b": 5, "c": 6},
            ]),
            "shared",
            2,
            "ms",
        ),
        # JSONL with >2 extra metadata fields
        (
            "events.jsonl",
            (
                '{"frame": 0, "timestamp_ms": 1000, "a": 1, "b": 2, "c": 3}\n'
                '{"frame": 1, "timestamp_ms": 1033, "a": 4, "b": 5, "c": 6}\n'
            ),
            "shared",
            2,
            "ms",
        ),
        # JSON dict with extra non-timestamp list alongside timestamps
        (
            "bundle.json",
            json.dumps({"timestamps": [1000, 1033, 1066], "positions": [1, 2, 3], "unit": "ms"}),
            "shared",
            3,
            "ms",
        ),
        # Comment-only / empty CSV should not hard-fail audit (warns TS_SHARED_TOO_FEW like bea9382)
        (
            "empty.csv",
            "# just a comment\n",
            "shared",
            0,
            "unknown",
        ),
    ],
)
def test_p1_audit_preserves_legacy_file_format_compatibility(
    tmp_path: Path,
    filename: str,
    content: str,
    expected_label: str,
    expected_count: int,
    expected_unit: str,
):
    d = tmp_path / "audit_compat"
    d.mkdir()
    fpath = d / filename
    fpath.write_text(content, encoding="utf-8")

    assets = DiscoveredAssets(root=d, shared_timestamps=fpath)
    ts_rep, findings = inspect_timestamps(assets, None, [], [], AuditConfig())
    assert not any(f.code == "TS_PARSE_ERROR" for f in findings), f"unexpected parse error: {findings}"
    assert ts_rep.left is not None
    assert ts_rep.left.label == expected_label
    assert ts_rep.left.count == expected_count
    assert ts_rep.left.unit == expected_unit


def test_p1_truncated_json_number_must_not_pollute_stats(tmp_path: Path):
    """When the 512 KiB budget slices right through a JSON number, drop that partial token."""
    d = tmp_path / "trunc_json_num"
    d.mkdir()
    target_cut = 512 * 1024
    # Put metadata padding right before the array so the 512 KiB cut lands inside the 3rd number (before max_rows=10000)
    tail_prefix = '", "timestamps": [1700000000000000000, 1700000000033333333, 1700000000'
    head_prefix = '{"unit": "ns", "note": "'
    pad_len = target_cut - len(head_prefix) - len(tail_prefix)
    raw = head_prefix + ("p" * pad_len) + tail_prefix + "066666666, 1700000000100000000]}"
    assert len(raw[:target_cut]) == target_cut
    assert raw[target_cut - 1].isdigit() and raw[target_cut].isdigit()
    (d / "timestamps.json").write_text(raw, encoding="utf-8")

    rep = inspect_raw_dataset(d)
    assert not any(a.code == "UNREADABLE_FILE" for a in rep.anomalies)
    assert len(rep.timestamps) == 1
    s = rep.timestamps[0].streams[0]
    assert s.truncated is True
    assert s.unit == "ns"
    # Must contain ONLY the 2 complete timestamps — NEVER the truncated '1700000000'!
    assert s.sampled_count == 2
    assert s.start_raw == 1_700_000_000_000_000_000.0
    assert s.end_raw == 1_700_000_000_033_333_333.0
    assert s.sample_duration_s is not None and s.sample_duration_s > 0


def test_p1_jsonl_and_txt_line_counts_use_consumed_bytes(tmp_path: Path):
    """When line caps stop before EOF, estimation must divide by consumed bytes, not total buffer bytes."""
    d = tmp_path / "line_counts"
    d.mkdir()
    # 5,000 short JSONL lines (~45 KB < 512 KiB, > 2,000 max_lines cap)
    (d / "records.jsonl").write_text('{"a": 1}\n' * 5_000, encoding="utf-8")
    # 50,000 short TXT lines (~200 KB < 512 KiB, > 10,000 max_lines cap)
    (d / "notes.txt").write_text("abc\n" * 50_000, encoding="utf-8")

    rep = inspect_raw_dataset(d)
    jsonl_info = next(s for g in rep.structured_groups for s in g.sampled if s.relative_path == "records.jsonl")
    assert jsonl_info.record_count is not None
    assert 4_800 <= jsonl_info.record_count <= 5_200, f"got {jsonl_info.record_count}"
    assert jsonl_info.record_count_estimated is True

    txt_info = next(t for g in rep.text_groups for t in g.sampled if t.relative_path == "notes.txt")
    assert txt_info.line_count is not None
    assert 48_000 <= txt_info.line_count <= 52_000, f"got {txt_info.line_count}"
    assert txt_info.line_count_estimated is True
