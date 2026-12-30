"""Regression tests for LeRobot inspection correctness and conversion safety."""

from __future__ import annotations

import json
import time
from pathlib import Path

import jsonlines
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_lerobot import _create_synthetic_v30_dataset
from test_lerobot_v21_convert import _sha256_tree, create_v21_dataset

from dataset_tools.common.findings import Severity
from dataset_tools.convert.lerobot.convert_io import assert_batch_path_plan
from dataset_tools.convert.lerobot.convert_v2_to_v3 import aggregate_episode_stats
from dataset_tools.lerobot import (
    ConvertConfig,
    InspectConfig,
    convert_lerobot_dataset,
    inspect_lerobot_dataset,
)

ALL = InspectConfig(check_all_episodes=True)
LENGTHS = [12, 14, 16]


def _v30(tmp_path: Path, name: str = "v30", lengths=None, **kw) -> Path:
    kw.setdefault("video_keys", [])
    return _create_synthetic_v30_dataset(
        tmp_path / name, episode_lengths=list(lengths or LENGTHS), **kw
    )


def _v21(tmp_path: Path, name: str = "v21", lengths=None, **kw) -> Path:
    return create_v21_dataset(tmp_path / name, episode_lengths=list(lengths or LENGTHS), **kw)


def _find(report, code: str):
    return [f for f in report.findings if f.code == code]


def _one(report, code: str, severity: Severity):
    found = _find(report, code)
    assert found, [(f.code, f.message) for f in report.findings]
    assert found[0].severity == severity
    return found[0]


def _data(root: Path) -> Path:
    return root / "data" / "chunk-000" / "file-000.parquet"


def _eps(root: Path) -> Path:
    return root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"


def _set_col(path: Path, name: str, array: pa.Array) -> None:
    table = pq.read_table(path)
    idx = table.schema.get_field_index(name)
    table = table.append_column(name, array) if idx < 0 else table.set_column(idx, name, array)
    pq.write_table(table, path)


def _col(path: Path, name: str) -> list:
    return pq.read_table(path).column(name).to_pylist()


def _info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))


def _write_info(root: Path, info: dict) -> None:
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")


def _stats_json(root: Path) -> dict:
    return json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))


def _write_stats_json(root: Path, stats) -> None:
    (root / "meta" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")


def _jsonl(path: Path) -> list:
    with jsonlines.open(path) as reader:
        return list(reader)


def _write_jsonl(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _stat(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "min": arr.min(0).tolist(),
        "max": arr.max(0).tolist(),
        "mean": arr.mean(0).tolist(),
        "std": arr.std(0).tolist(),
        "count": [len(arr)],
    }


def _nested_type(shape: list[int], kind: str = "fixed") -> pa.DataType:
    typ = pa.float32()
    for dim in reversed(shape):
        if kind == "fixed":
            typ = pa.list_(typ, dim)
        elif kind == "large":
            typ = pa.large_list(typ)
        else:
            typ = pa.list_(typ)
    return typ


def _replace_feature(root: Path, name: str, values: np.ndarray, kind: str = "fixed") -> None:
    """Replace a v3 feature with `values` and rewrite matching stats and info."""
    values = np.asarray(values, dtype=np.float32)
    shape = list(values.shape[1:]) or [1]
    typ = pa.float32() if values.ndim == 1 else _nested_type(shape, kind)
    _set_col(_data(root), name, pa.array(values.tolist(), type=typ))
    info = _info(root)
    info["features"][name]["shape"] = shape
    _write_info(root, info)
    lengths = _col(_eps(root), "length")
    parts = np.split(values.astype(np.float64), np.cumsum(lengths)[:-1])
    per_ep = [_stat(p.reshape(len(p), *shape)) for p in parts]
    for key in per_ep[0]:
        _set_col(_eps(root), f"stats/{name}/{key}", pa.array([s[key] for s in per_ep]))
    stats = _stats_json(root)
    stats[name] = _stat(values.astype(np.float64).reshape(len(values), *shape))
    _write_stats_json(root, stats)


def _ramp(lengths: list[int], shape: tuple[int, ...]) -> np.ndarray:
    width = int(np.prod(shape)) if shape else 1
    rows = []
    for ep, length in enumerate(lengths):
        t = np.arange(length, dtype=np.float64)[:, None]
        c = np.arange(width, dtype=np.float64)[None, :]
        rows.append(ep + 0.5 + t * (0.05 + 0.01 * c))
    out = np.concatenate(rows)
    return out.reshape(len(out), *shape)


# ---------------------------------------------------------------- P1-1


def _corrupt_action(root: Path, mutate, typ=None) -> None:
    values = _col(_data(root), "action")
    mutate(values)
    _set_col(_data(root), "action", pa.array(values, type=typ or pa.list_(pa.float32())))


def _set(idx: int, value):
    def mutate(values):
        values[idx] = value
    return mutate


def _multi(*pairs):
    def mutate(values):
        for idx, value in pairs:
            values[idx] = value
    return mutate


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("cfg", [InspectConfig(), ALL], ids=["sample", "all"])
@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (_set(1, [NAN, 0.3]), {"FEATURE_NONFINITE": 1}),
        (_set(1, [INF, 0.3]), {"FEATURE_NONFINITE": 1}),
        (_set(2, None), {"FEATURE_NULL": 1}),
        (_multi((1, [NAN, 0.3]), (2, None)), {"FEATURE_NONFINITE": 1, "FEATURE_NULL": 1}),
        (_set(3, [None, 0.3]), {"FEATURE_NULL": 1}),
        (_multi((1, [INF, None]), (2, [])), {"FEATURE_NONFINITE": 1, "FEATURE_NULL": 1,
                                              "FEATURE_SHAPE_INVALID": 1}),
        (_set(4, [0.1, 0.2, 0.3]), {"FEATURE_SHAPE_INVALID": 1}),
    ],
    ids=["nan", "inf", "null", "nan_null", "inner_null", "empty_inf_null", "ragged"],
)
def test_invalid_feature_values_are_reported(tmp_path, cfg, mutate, expected):
    root = _v30(tmp_path)
    _corrupt_action(root, mutate)
    report = inspect_lerobot_dataset(root, cfg)
    assert report.overall_status == Severity.FAIL
    for code, count in expected.items():
        finding = _one(report, code, Severity.FAIL)
        assert finding.detail["episode_index"] == 0
        assert finding.detail["feature"] == "action"
        assert finding.detail["count"] == count
    assert not any("读取失败" in i for d in report.episode_details for i in d.issues)


@pytest.mark.parametrize("kind", ["scalar", "fixed", "large", "nested"])
def test_null_and_nonfinite_across_arrow_layouts(tmp_path, kind):
    root = _v30(tmp_path)
    total = sum(LENGTHS)
    info = _info(root)
    if kind == "scalar":
        values = [float(i) for i in range(total)]
        values[1], values[2] = NAN, None
        array, shape = pa.array(values, pa.float32()), [1]
    elif kind == "nested":
        values = [[[float(i), 1.0], [2.0, 3.0]] for i in range(total)]
        values[1][0][0] = NAN
        values[2][1] = None
        array, shape = pa.array(values, _nested_type([2, 2], "list")), [2, 2]
    else:
        values = [[float(i), 1.0] for i in range(total)]
        values[1][0] = NAN
        values[2] = None
        array, shape = pa.array(values, _nested_type([2], kind)), [2]
    _set_col(_data(root), "action", array)
    info["features"]["action"]["shape"] = shape
    _write_info(root, info)
    report = inspect_lerobot_dataset(root)
    assert _one(report, "FEATURE_NONFINITE", Severity.FAIL).detail["count"] == 1
    assert _one(report, "FEATURE_NULL", Severity.FAIL).detail["count"] == 1


def test_invalid_values_in_later_shared_shard_slice(tmp_path):
    root = _v30(tmp_path)
    _corrupt_action(root, _multi((13, [NAN, 0.0]), (14, None)))
    report = inspect_lerobot_dataset(root, ALL)
    for code in ("FEATURE_NONFINITE", "FEATURE_NULL"):
        found = _find(report, code)
        assert [f.detail["episode_index"] for f in found] == [1]


def test_unsupported_feature_type_is_diagnosed(tmp_path):
    root = _v30(tmp_path)
    info = _info(root)
    info["features"]["action"]["dtype"] = "custom"
    _write_info(root, info)
    _set_col(_data(root), "action", pa.array([{"x": 1.0}] * sum(LENGTHS)))
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "FEATURE_TYPE_UNSUPPORTED", Severity.FAIL)
    assert finding.detail["feature"] == "action"
    assert not any("读取失败" in i for d in report.episode_details for i in d.issues)


def test_declared_string_observation_is_allowed(tmp_path):
    root = _v30(tmp_path)
    info = _info(root)
    info["features"]["observation.language"] = {"dtype": "string", "shape": [1]}
    _write_info(root, info)
    _set_col(_data(root), "observation.language", pa.array(["go"] * sum(LENGTHS)))
    report = inspect_lerobot_dataset(root, ALL)
    assert report.findings == []


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_conversion_refuses_nan_with_null(tmp_path, version):
    if version == "v3.0":
        root = _v30(tmp_path)
        _corrupt_action(root, _multi((1, [NAN, 0.3]), (2, None)))
    else:
        root = _v21(tmp_path)
        for path in sorted((root / "data" / "chunk-000").glob("*.parquet")):
            values = _col(path, "action")
            if path.name.endswith("000000.parquet"):
                values[1], values[2] = [NAN, 0.3], None
            _set_col(path, "action", pa.array(values, pa.list_(pa.float32())))
    before = _sha256_tree(root)
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "keep.txt").write_text("old", encoding="utf-8")
    report = convert_lerobot_dataset(root, dst, ConvertConfig(verify_all=True, overwrite=True))
    assert report.published is False
    assert _find(report, "VERIFY_FEATURE_NONFINITE")
    assert _find(report, "VERIFY_FEATURE_NULL")
    assert (dst / "keep.txt").read_text(encoding="utf-8") == "old"
    assert _sha256_tree(root) == before


def test_clean_datasets_have_no_findings(tmp_path):
    v30 = inspect_lerobot_dataset(_v30(tmp_path), ALL)
    v21 = inspect_lerobot_dataset(_v21(tmp_path), ALL)
    assert v30.findings == []
    assert v21.findings == []
    assert v30.stereo is None
    assert v21.stereo is None
    assert v30.integrity is None
    assert v21.integrity is None


def test_old_inspect_report_json_without_integrity_stereo_loads():
    from dataset_tools.convert.lerobot.schema import LeRobotInspectReport

    report = LeRobotInspectReport.model_validate(
        {
            "dataset_name": "legacy",
            "dataset_path": "/tmp/legacy",
            "generated_at": "2026-01-01T00:00:00+00:00",
            "overall_status": "PASS",
            "findings": [],
        }
    )
    assert report.integrity is None
    assert report.stereo is None


# ---------------------------------------------------------------- P1-2


def _set_v30_counts(root: Path, counts: list, feat: str = "action") -> None:
    _set_col(_eps(root), f"stats/{feat}/count", pa.array(counts))


def _set_v21_counts(root: Path, counts: list, feat: str = "action") -> None:
    path = root / "meta" / "episodes_stats.jsonl"
    rows = _jsonl(path)
    for row, count in zip(rows, counts, strict=True):
        row["stats"][feat]["count"] = count
    _write_jsonl(path, rows)


@pytest.mark.parametrize("factors", [(10, 10, 10), (2, 1, 3)])
def test_episode_count_mismatch(tmp_path, factors):
    root = _v30(tmp_path)
    _set_v30_counts(root, [[n * f] for n, f in zip(LENGTHS, factors, strict=True)])
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "STATS_COUNT_MISMATCH", Severity.WARN)
    assert finding.detail["feature"] == "action"
    assert finding.detail["episode_index"] == 0
    assert finding.detail["expected"] == 12
    assert finding.detail["count"] == 12 * factors[0]


@pytest.mark.parametrize(
    "bad",
    [[0], [-3], [12.5], [12, 12], [[12]], [], ["12"], [True], 12, None],
)
def test_illegal_episode_count(tmp_path, bad):
    root = _v21(tmp_path)
    _set_v21_counts(root, [bad, [14], [16]])
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "STATS_COUNT_INVALID", Severity.WARN)
    assert finding.detail["feature"] == "action"
    assert finding.detail["episode_index"] == 0
    stats = {0: {"action": {**_stat(np.ones((2, 2))), "count": bad}}}
    with pytest.raises(ValueError, match="count"):
        aggregate_episode_stats(stats, [0])


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_nonfinite_episode_count(tmp_path, bad):
    root = _v30(tmp_path)
    _set_v30_counts(root, [[bad], [14.0], [16.0]])
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "STATS_COUNT_INVALID", Severity.WARN)
    assert finding.detail["episode_index"] == 0
    stats = {0: {"action": {**_stat(np.ones((2, 2))), "count": [bad]}}}
    with pytest.raises(ValueError, match="count"):
        aggregate_episode_stats(stats, [0])
    with pytest.raises(ValueError, match="strict"):
        convert_lerobot_dataset(root, tmp_path / "s", ConvertConfig(strict=True, verify=False))


def test_image_sampling_count_is_accepted(tmp_path):
    root = _v21(tmp_path, video_keys=["observation.images.top"])
    _set_v21_counts(root, [[5], [6], [7]], feat="observation.images.top")
    assert inspect_lerobot_dataset(root, ALL).findings == []
    dst = tmp_path / "out"
    report = convert_lerobot_dataset(root, dst, ConvertConfig(strict=True, verify_all=True))
    assert report.overall_status == Severity.PASS
    assert _stats_json(dst)["observation.images.top"]["count"] == [18]


def test_global_count_wrong_with_correct_values(tmp_path):
    root = _v30(tmp_path)
    stats = _stats_json(root)
    stats["action"]["count"] = [420]
    _write_stats_json(root, stats)
    report = inspect_lerobot_dataset(root, ALL)
    finding = _one(report, "STATS_COUNT_MISMATCH", Severity.WARN)
    assert finding.detail["feature"] == "action"
    assert finding.detail["count"] == 420
    assert finding.detail["expected"] == 42
    assert not _find(report, "STATS_VALUE_MISMATCH")


def test_global_image_count_matches_episode_sum(tmp_path):
    src = _v21(tmp_path, video_keys=["observation.images.top"])
    _set_v21_counts(src, [[5], [6], [7]], feat="observation.images.top")
    dst = tmp_path / "out"
    convert_lerobot_dataset(src, dst, ConvertConfig(verify=False))
    stats = _stats_json(dst)
    stats["observation.images.top"]["count"] = [17]
    _write_stats_json(dst, stats)
    finding = _one(inspect_lerobot_dataset(dst, ALL), "STATS_COUNT_MISMATCH", Severity.WARN)
    assert finding.detail["feature"] == "observation.images.top"
    assert finding.detail["expected"] == 18


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize(("count", "code"), [([120], "STATS_COUNT_MISMATCH"),
                                              ([0], "STATS_COUNT_INVALID")])
def test_conversion_count_errors_strict_and_lenient(tmp_path, version, count, code):
    counts = [count, [14], [16]]
    if version == "v2.1":
        root = _v21(tmp_path)
        _set_v21_counts(root, counts)
    else:
        root = _v30(tmp_path)
        _set_v30_counts(root, counts)
    before = _sha256_tree(root)
    strict_out = tmp_path / "strict"
    with pytest.raises(ValueError, match="strict"):
        convert_lerobot_dataset(root, strict_out, ConvertConfig(strict=True, verify_all=True))
    assert not strict_out.exists()
    lenient = convert_lerobot_dataset(root, tmp_path / "lenient", ConvertConfig(verify=False))
    assert lenient.published is True
    assert _one(lenient, code, Severity.WARN).detail["feature"] == "action"
    assert _sha256_tree(root) == before


def test_strict_v30_conversion_rejects_wrong_global_count(tmp_path):
    root = _v30(tmp_path)
    stats = _stats_json(root)
    stats["action"]["count"] = [420]
    _write_stats_json(root, stats)
    with pytest.raises(ValueError, match="strict"):
        convert_lerobot_dataset(root, tmp_path / "s", ConvertConfig(strict=True, verify=False))
    report = convert_lerobot_dataset(root, tmp_path / "l", ConvertConfig(verify=False))
    assert _one(report, "STATS_COUNT_MISMATCH", Severity.WARN).detail["count"] == 420


# ---------------------------------------------------------------- P1-3


@pytest.mark.parametrize("shape", [(), (3,), (2, 2), (2, 3, 2)])
@pytest.mark.parametrize("kind", ["fixed", "list", "large"])
def test_valid_feature_shapes(tmp_path, shape, kind):
    root = _v30(tmp_path)
    _replace_feature(root, "action", _ramp(LENGTHS, shape), kind)
    report = inspect_lerobot_dataset(root, ALL)
    assert report.findings == [], [f.message for f in report.findings]


def test_huggingface_array2d_extension_is_supported(tmp_path):
    import datasets

    root = _v30(tmp_path)
    values = _ramp(LENGTHS, (2, 2)).astype(np.float32)
    _replace_feature(root, "action", values)
    ds = datasets.Dataset.from_dict(
        {"action": values.tolist()},
        features=datasets.Features({"action": datasets.Array2D(shape=(2, 2), dtype="float32")}),
    )
    _set_col(_data(root), "action", ds.data.table.column("action").combine_chunks())
    report = inspect_lerobot_dataset(root, ALL)
    assert report.findings == [], [f.message for f in report.findings]


@pytest.mark.parametrize(("declared", "actual"), [([2, 2], (2,)), ([2], (2, 2)), ([4], (2, 2))])
def test_shape_mismatch_is_detected_before_flattening(tmp_path, declared, actual):
    root = _v30(tmp_path)
    _replace_feature(root, "action", _ramp(LENGTHS, actual))
    info = _info(root)
    info["features"]["action"]["shape"] = declared
    _write_info(root, info)
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "FEATURE_SHAPE_MISMATCH", Severity.FAIL)
    assert finding.detail["declared"] == declared
    assert finding.detail["actual"] == list(actual)


def test_irregular_nested_shape(tmp_path):
    root = _v30(tmp_path)
    values = _ramp(LENGTHS, (2, 2)).tolist()
    values[3][1] = [0.5]
    _set_col(_data(root), "action", pa.array(values, _nested_type([2, 2], "list")))
    info = _info(root)
    info["features"]["action"]["shape"] = [2, 2]
    _write_info(root, info)
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "FEATURE_SHAPE_INVALID", Severity.FAIL)
    assert finding.detail["feature"] == "action"
    assert finding.detail["count"] == 1


@pytest.mark.parametrize(
    "code", ["ACTION_FROZEN", "ACTION_IDLE", "ACTION_SATURATED", "ACTION_SPIKE"]
)
def test_multidimensional_action_quality(tmp_path, code):
    lengths = [40, 40, 40]
    root = _v30(tmp_path, lengths=lengths)
    values = _ramp(lengths, (2, 2))
    if code == "ACTION_FROZEN":
        values[:40] = values[0]
    elif code == "ACTION_IDLE":
        values[:8] = values[0]
    elif code == "ACTION_SATURATED":
        values[:38, 1, 1] = 10.0
        values[38:40, 1, 1] = [10.5, 11.0]
    else:
        values[20, 1, 0] += 80.0
    _replace_feature(root, "action", values)
    report = inspect_lerobot_dataset(root)
    finding = _one(report, code, Severity.WARN)
    assert finding.detail["episode_index"] == 0
    assert report.overall_status == Severity.WARN


def test_multidimensional_stats_last_axis_semantics(tmp_path):
    root = _v30(tmp_path)
    values = _ramp(LENGTHS, (2, 3)).astype(np.float32)
    _replace_feature(root, "action", values)
    parts = np.split(values.astype(np.float64), np.cumsum(LENGTHS)[:-1])
    per_ep = []
    for part in parts:
        s = _stat(part.reshape(-1, 3))
        s["count"] = [len(part)]
        per_ep.append(s)
    for key in per_ep[0]:
        _set_col(_eps(root), f"stats/action/{key}", pa.array([s[key] for s in per_ep]))
    stats = _stats_json(root)
    stats["action"] = {**_stat(values.astype(np.float64).reshape(-1, 3)), "count": [42]}
    _write_stats_json(root, stats)
    report = inspect_lerobot_dataset(root, ALL)
    assert report.findings == [], [f.message for f in report.findings]


def test_conversion_preserves_multidimensional_layout(tmp_path):
    root = _v30(tmp_path)
    _replace_feature(root, "action", _ramp(LENGTHS, (2, 2)))
    dst = tmp_path / "out"
    report = convert_lerobot_dataset(root, dst, ConvertConfig(verify_all=True, strict=True))
    assert report.overall_status == Severity.PASS
    out = pq.read_table(dst / "data" / "chunk-000" / "episode_000000.parquet")
    assert out.column("action").type == pq.read_schema(_data(root)).field("action").type


# ---------------------------------------------------------------- P1-4


def test_missing_stats_json_depends_on_version(tmp_path):
    root = _v30(tmp_path)
    (root / "meta" / "stats.json").unlink()
    report = inspect_lerobot_dataset(root, ALL)
    assert _one(report, "STATS_JSON_MISSING", Severity.WARN).detail["path"] == "meta/stats.json"
    assert inspect_lerobot_dataset(_v21(tmp_path), ALL).findings == []


@pytest.mark.parametrize(
    "payload",
    [b"", b"[]", b"null", b"{bad", b"\xff\xfe\x00", b'"text"'],
)
def test_corrupt_stats_json(tmp_path, payload):
    root = _v30(tmp_path)
    (root / "meta" / "stats.json").write_bytes(payload)
    report = inspect_lerobot_dataset(root, ALL)
    assert report.overall_status == Severity.FAIL
    assert _one(report, "STATS_JSON_INVALID", Severity.FAIL).detail["reason"]


def test_unreadable_stats_json(tmp_path, monkeypatch):
    root = _v30(tmp_path)
    original = Path.read_text

    def fake(self, *a, **k):
        if self.name == "stats.json":
            raise PermissionError("denied")
        return original(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", fake)
    report = inspect_lerobot_dataset(root, ALL)
    assert "denied" in _one(report, "STATS_JSON_INVALID", Severity.FAIL).message


@pytest.mark.parametrize("case", ["empty", "feature", "field"])
def test_incomplete_stats_json(tmp_path, case):
    root = _v30(tmp_path)
    stats = _stats_json(root)
    if case == "empty":
        stats = {}
    elif case == "feature":
        stats.pop("action")
    else:
        stats["action"].pop("mean")
    _write_stats_json(root, stats)
    report = inspect_lerobot_dataset(root, ALL)
    _one(report, "STATS_JSON_INCOMPLETE", Severity.WARN)
    finding = next(
        f for f in _find(report, "STATS_JSON_INCOMPLETE") if f.detail["feature"] == "action"
    )
    if case == "field":
        assert finding.detail["fields"] == ["mean"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mean", "abc"),
        ("mean", ["1", "2"]),
        ("mean", 1.0),
        ("std", [NAN, 0.1]),
        ("max", [INF, 1.0]),
        ("min", [0.0]),
        ("min", None),
        ("count", [0]),
        ("count", [1, 2]),
        (None, [1, 2]),
    ],
)
def test_invalid_stats_json_fields(tmp_path, field, value):
    root = _v30(tmp_path)
    stats = _stats_json(root)
    if field is None:
        stats["action"] = value
    else:
        stats["action"][field] = value
    _write_stats_json(root, stats)
    report = inspect_lerobot_dataset(root, ALL)
    finding = _one(report, "STATS_JSON_INVALID", Severity.FAIL)
    assert finding.detail["feature"] == "action"


def test_official_style_stats_json_passes(tmp_path):
    src = _v21(tmp_path, video_keys=["observation.images.top"])
    dst = tmp_path / "out"
    convert_lerobot_dataset(src, dst, ConvertConfig(verify=False))
    stats = _stats_json(dst)
    stats["action"]["q50"] = stats["action"]["mean"]
    _write_stats_json(dst, stats)
    assert inspect_lerobot_dataset(dst, ALL).findings == []


def test_corrupt_stats_json_blocks_conversion(tmp_path):
    root = _v30(tmp_path)
    (root / "meta" / "stats.json").write_bytes(b"\xff")
    before = _sha256_tree(root)
    dst = tmp_path / "out"
    report = convert_lerobot_dataset(root, dst, ConvertConfig(verify_all=True))
    assert report.published is False
    assert _find(report, "VERIFY_STATS_JSON_INVALID")
    assert not dst.exists()
    assert _sha256_tree(root) == before


# ---------------------------------------------------------------- P2-1


def _with_episode_tasks(tmp_path: Path, version: str, tasks) -> Path:
    if version == "v2.1":
        root = _v21(tmp_path)
        path = root / "meta" / "episodes.jsonl"
        rows = _jsonl(path)
        rows[0]["tasks"] = tasks
        _write_jsonl(path, rows)
        return root
    root = _v30(tmp_path)
    _set_col(_eps(root), "tasks", pa.array([tasks] * 3))
    return root


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize("tasks", [[None], [""], ["   "], [], None])
def test_empty_episode_tasks(tmp_path, version, tasks):
    root = _with_episode_tasks(tmp_path, version, tasks)
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "EMPTY_TASK_TEXT", Severity.WARN)
    assert 0 in finding.detail["episodes"]


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize("tasks", [123, "pick", [5], [["pick"]], {"a": "b"}])
def test_illegal_episode_task_types(tmp_path, version, tasks):
    root = _with_episode_tasks(tmp_path, version, tasks)
    report = inspect_lerobot_dataset(root)
    finding = _one(report, "TASK_FIELD_INVALID", Severity.FAIL)
    assert 0 in finding.detail["episodes"]


def test_partially_empty_multi_task(tmp_path):
    root = _with_episode_tasks(tmp_path, "v2.1", ["pick", None])
    assert _find(inspect_lerobot_dataset(root), "EMPTY_TASK_TEXT")
    ok = _with_episode_tasks(tmp_path / "ok", "v2.1", ["pick", "place"])
    assert inspect_lerobot_dataset(ok).findings == []


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize(("value", "code", "severity"), [
    (None, "EMPTY_TASK_TEXT", Severity.WARN),
    (7, "TASK_FIELD_INVALID", Severity.FAIL),
])
def test_task_table_validation(tmp_path, version, value, code, severity):
    if version == "v2.1":
        root = _v21(tmp_path)
        _write_jsonl(root / "meta" / "tasks.jsonl",
                     [{"task_index": 0, "task": value}, {"task_index": 1, "task": "place"}])
    else:
        root = _v30(tmp_path)
        values = [value, "place cube in bin" if value is None else 8]
        pq.write_table(
            pa.table({"task_index": pa.array([0, 1], pa.int64()), "task": pa.array(values)}),
            root / "meta" / "tasks.parquet",
        )
    report = inspect_lerobot_dataset(root)
    assert 0 in _one(report, code, severity).detail["task_indices"]
    with pytest.raises(ValueError, match="task"):
        convert_lerobot_dataset(root, tmp_path / "out", ConvertConfig(verify=False))


# ---------------------------------------------------------------- P2-2


def _duplicate_trajectory(root: Path) -> None:
    for name in ("action", "observation.state"):
        values = _col(_data(root), name)
        values[12:24] = values[:12]
        _set_col(_data(root), name, pa.array(values, pa.list_(pa.float32(), 2)))


def test_duplicate_detection_only_on_full_scan(tmp_path, monkeypatch):
    from dataset_tools.analysis.lerobot import inspect as insp

    root = _v30(tmp_path, lengths=[12, 12, 12])
    _duplicate_trajectory(root)

    def boom(*_a, **_k):
        raise AssertionError("fingerprint computed during sampling")

    monkeypatch.setattr(insp, "_hash_matrix", boom)
    assert not _find(inspect_lerobot_dataset(root), "DUPLICATE_EPISODE")


def test_duplicate_trajectory_semantics(tmp_path):
    root = _v30(tmp_path, lengths=[12, 12, 12], video_keys=["observation.images.top"])
    _duplicate_trajectory(root)
    finding = _one(inspect_lerobot_dataset(root, ALL), "DUPLICATE_EPISODE", Severity.WARN)
    assert finding.detail["groups"] == [[0, 1]]
    assert finding.detail["scope"] == "numeric_trajectory"
    assert finding.detail["video_compared"] is False
    assert finding.detail["tasks_differ"] == [[0, 1]]
    assert "数值轨迹" in finding.message

    same = _v30(tmp_path, "same", lengths=[12, 12, 12])
    _duplicate_trajectory(same)
    _set_col(_eps(same), "tasks", pa.array([["pick up cube"]] * 3))
    _set_col(_data(same), "task_index", pa.array([0] * 36, pa.int64()))
    finding = _one(inspect_lerobot_dataset(same, ALL), "DUPLICATE_EPISODE", Severity.WARN)
    assert finding.detail["groups"] == [[0, 1]]
    assert finding.detail["tasks_differ"] == []


# ---------------------------------------------------------------- P2-3


@pytest.mark.parametrize("reason", ["nonfinite", "null", "invalid_shape", "missing_column"])
def test_incomplete_stats_coverage(tmp_path, reason):
    root = _v21(tmp_path)
    dst = tmp_path / "v30"
    convert_lerobot_dataset(root, dst, ConvertConfig(verify=False))
    (root / "meta" / "stats.json").write_bytes((dst / "meta" / "stats.json").read_bytes())
    path = root / "data" / "chunk-000" / "episode_000001.parquet"
    values = _col(path, "action")
    if reason == "missing_column":
        pq.write_table(pq.read_table(path).drop(["action"]), path)
    else:
        values[0] = {"nonfinite": [NAN, 0.0], "null": None, "invalid_shape": [0.0]}[reason]
        _set_col(path, "action", pa.array(values, pa.list_(pa.float32())))
    report = inspect_lerobot_dataset(root, ALL)
    finding = _one(report, "STATS_COVERAGE_INCOMPLETE", Severity.WARN)
    assert finding.detail["feature"] == "action"
    assert finding.detail["episodes"] == 2
    assert finding.detail["total_episodes"] == 3
    assert finding.detail["frames"] == 28
    assert finding.detail["skipped"] == {reason: 1}
    assert not [f for f in _find(report, "STATS_VALUE_MISMATCH")
                if "episode_index" not in f.detail]


def test_partial_episode_stats_global_count_is_tolerated(tmp_path):
    root = _v21(tmp_path)
    path = root / "meta" / "episodes_stats.jsonl"
    rows = _jsonl(path)
    rows[0]["stats"] = {}
    _write_jsonl(path, rows)
    report = convert_lerobot_dataset(root, tmp_path / "out", ConvertConfig(verify_all=True))
    assert report.published is True
    assert not _find(report, "VERIFY_STATS_COUNT_MISMATCH")


# ---------------------------------------------------------------- performance guards


def test_each_feature_is_converted_once(tmp_path, monkeypatch):
    from dataset_tools.analysis.lerobot import inspect as insp

    root = _v30(tmp_path)
    calls = []
    original = insp._analyze_column

    def counting(*a, **k):
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(insp, "_analyze_column", counting)
    assert inspect_lerobot_dataset(root, ALL).findings == []
    assert len(calls) == 2 * len(LENGTHS)


def test_batch_path_conflicts(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    out = tmp_path / "out"
    cases = [
        ([(a, out), (b, out)], "Duplicate batch output path"),
        ([(a, b), (b, out)], "equals another source dataset"),
        ([(a, b / "x"), (b, out)], "is inside another source dataset"),
        ([(a, tmp_path / "c"), (tmp_path / "c" / "d", out)], "contains another source dataset"),
        ([(a, out), (b, out / "x")], "Batch output paths overlap"),
        ([(a, a / "x")], "non-destructive"),
    ]
    for pairs, text in cases:
        with pytest.raises(ValueError, match="path conflict") as exc:
            assert_batch_path_plan(pairs)
        assert text in str(exc.value)
        with pytest.raises(ValueError) as again:
            assert_batch_path_plan(pairs)
        assert str(again.value) == str(exc.value)

    a.mkdir()
    link = tmp_path / "link"
    link.symlink_to(a, target_is_directory=True)
    with pytest.raises(ValueError, match="equals another source dataset"):
        assert_batch_path_plan([(a, out), (b, link)])
    # Sibling names sharing a string prefix are not nested.
    assert_batch_path_plan([(a, tmp_path / "a2"), (b, tmp_path / "a2-x")])


@pytest.mark.parametrize("n", [100, 1000, 10000])
def test_batch_path_plan_scales(tmp_path, n):
    pairs = [(tmp_path / "src" / f"d{i}", tmp_path / "dst" / f"d{i}") for i in range(n)]
    start = time.perf_counter()
    assert_batch_path_plan(pairs)
    assert time.perf_counter() - start < 10
    pairs[-1] = (pairs[-1][0], pairs[0][0] / "nested")
    with pytest.raises(ValueError, match="is inside another source dataset"):
        assert_batch_path_plan(pairs)


def test_infinite_episode_stat_is_a_mismatch(tmp_path):
    root = _v30(tmp_path)
    means = _col(_eps(root), "stats/action/mean")
    means[0] = [INF, INF]
    _set_col(_eps(root), "stats/action/mean", pa.array(means))
    finding = _one(inspect_lerobot_dataset(root), "STATS_VALUE_MISMATCH", Severity.WARN)
    assert finding.detail == {"episode_index": 0, "feature": "action", "fields": ["mean"]}


def test_empty_nested_vectors_are_rejected(tmp_path):
    root = _v30(tmp_path)
    _set_col(_data(root), "action", pa.array([[]] * sum(LENGTHS), _nested_type([2, 2], "list")))
    info = _info(root)
    info["features"]["action"]["shape"] = [2, 2]
    _write_info(root, info)
    report = inspect_lerobot_dataset(root)
    assert report.overall_status == Severity.FAIL
    _one(report, "FEATURE_SHAPE_MISMATCH", Severity.FAIL)


def test_oversized_integer_stat_does_not_crash(tmp_path):
    root = _v30(tmp_path)
    stats = _stats_json(root)
    stats["action"]["mean"] = [10**400, 1.0]
    _write_stats_json(root, stats)
    _one(inspect_lerobot_dataset(root, ALL), "STATS_JSON_INVALID", Severity.FAIL)


def test_recomputed_global_image_count_is_accepted(tmp_path):
    src = _v21(tmp_path, video_keys=["observation.images.top"])
    _set_v21_counts(src, [[5], [6], [7]], feat="observation.images.top")
    dst = tmp_path / "out"
    convert_lerobot_dataset(src, dst, ConvertConfig(verify=False))
    stats = _stats_json(dst)
    stats["observation.images.top"]["count"] = [sum(LENGTHS)]
    _write_stats_json(dst, stats)
    assert inspect_lerobot_dataset(dst, ALL).findings == []


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_conversion_flags_invalid_episode_tasks(tmp_path, version):
    root = _with_episode_tasks(tmp_path, version, [5])
    if version == "v2.1":
        path = root / "meta" / "episodes.jsonl"
        _write_jsonl(path, [{**row, "tasks": [5]} for row in _jsonl(path)])
    with pytest.raises(ValueError, match="strict"):
        convert_lerobot_dataset(root, tmp_path / "s", ConvertConfig(strict=True, verify=False))
    report = convert_lerobot_dataset(root, tmp_path / "l", ConvertConfig(verify=False))
    assert 0 in _one(report, "TASK_FIELD_INVALID", Severity.WARN).detail["episodes"]


# ---------------------------------------------------------------- index columns

INDEX_COLS = ("episode_index", "frame_index", "index", "task_index")


def _index_dataset(tmp_path: Path, version: str, lengths=None) -> tuple[Path, list[Path]]:
    if version == "v3.0":
        root = _v30(tmp_path, lengths=lengths)
        return root, [_data(root)]
    root = _v21(tmp_path, lengths=lengths)
    return root, sorted((root / "data" / "chunk-000").glob("*.parquet"))


def _edit_index(paths: list[Path], name: str, row: int, value) -> None:
    values = _col(paths[0], name)
    values[row] = value
    _set_col(paths[0], name, pa.array(values, pa.int64()))


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize("name", INDEX_COLS)
def test_null_index_is_rejected(tmp_path, version, name):
    root, paths = _index_dataset(tmp_path, version)
    _edit_index(paths, name, 1, None)
    for cfg in (InspectConfig(), ALL):
        report = inspect_lerobot_dataset(root, cfg)
        assert report.overall_status == Severity.FAIL
        finding = _one(report, "INDEX_INVALID", Severity.FAIL)
        assert finding.detail == {
            "episode_index": 0, "feature": name, "reason": "null", "count": 1,
        }
    before = _sha256_tree(root)
    dst = tmp_path / "out"
    dst.mkdir()
    (dst / "keep.txt").write_text("old", encoding="utf-8")
    for cfg in (
        ConvertConfig(strict=True, verify_all=True, overwrite=True),
        ConvertConfig(verify=False, overwrite=True),
    ):
        with pytest.raises(ValueError, match=name):
            convert_lerobot_dataset(root, dst, cfg)
        assert [p.name for p in dst.iterdir()] == ["keep.txt"]
    assert _sha256_tree(root) == before


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize("name", INDEX_COLS)
@pytest.mark.parametrize("kind", ["float", "string", "bool", "list"])
def test_non_integer_index_is_rejected(tmp_path, version, name, kind):
    root, paths = _index_dataset(tmp_path, version)
    for path in paths:
        values = _col(path, name)
        array = {
            "float": lambda v: pa.array([float(x) for x in v]),
            "string": lambda v: pa.array([str(x) for x in v]),
            "bool": lambda v: pa.array([bool(x) for x in v]),
            "list": lambda v: pa.array([[x] for x in v], pa.list_(pa.int64(), 1)),
        }[kind](values)
        _set_col(path, name, array)
    report = inspect_lerobot_dataset(root, ALL)
    finding = _one(report, "INDEX_INVALID", Severity.FAIL)
    assert finding.detail["feature"] == name and finding.detail["reason"] == "type"
    assert not any("格式错误" in i for d in report.episode_details for i in d.issues)
    dst = tmp_path / "out"
    with pytest.raises(ValueError, match=name):
        convert_lerobot_dataset(root, dst, ConvertConfig(strict=True, verify_all=True))
    assert not dst.exists()


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize(
    ("name", "delta", "reason"),
    [("episode_index", 1, "mismatch"), ("frame_index", 1, "discontinuous"),
     ("index", 1, "discontinuous"), ("task_index", 7, "unknown_task")],
)
def test_inconsistent_index_is_rejected(tmp_path, version, name, delta, reason):
    root, paths = _index_dataset(tmp_path, version)
    _edit_index(paths, name, 3, _col(paths[0], name)[3] + delta)
    report = inspect_lerobot_dataset(root, ALL)
    finding = _one(report, "INDEX_INVALID", Severity.FAIL)
    assert finding.detail["feature"] == name and finding.detail["reason"] == reason
    dst = tmp_path / "out"
    with pytest.raises(ValueError, match=name):
        convert_lerobot_dataset(root, dst, ConvertConfig(strict=True, verify=False))
    assert not dst.exists()


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_unsampled_null_index_blocks_conversion(tmp_path, version):
    root, paths = _index_dataset(tmp_path, version, [12] * 6)
    if version == "v3.0":
        _edit_index(paths, "task_index", 13, None)
    else:
        _edit_index(paths[1:], "task_index", 1, None)
    assert inspect_lerobot_dataset(root).overall_status == Severity.PASS
    finding = _one(inspect_lerobot_dataset(root, ALL), "INDEX_INVALID", Severity.FAIL)
    assert finding.detail["episode_index"] == 1
    dst = tmp_path / "out"
    with pytest.raises(ValueError, match="task_index"):
        convert_lerobot_dataset(root, dst)
    assert not dst.exists()


def test_shifted_global_index_and_fallback_null(tmp_path):
    root = _v30(tmp_path)
    _set_col(_data(root), "index", pa.array(range(1, sum(LENGTHS) + 1), pa.int64()))
    found = _find(inspect_lerobot_dataset(root, ALL), "INDEX_INVALID")
    assert [f.detail["episode_index"] for f in found] == [0, 1, 2]

    other = _v30(tmp_path, "fallback")
    values = _col(_data(other), "episode_index")
    values[0], values[1] = 1, None
    _set_col(_data(other), "episode_index", pa.array(values, pa.int64()))
    with pytest.raises(ValueError, match="episode_index"):
        convert_lerobot_dataset(other, tmp_path / "out", ConvertConfig(verify=False))


def test_index_null_filled_by_schema_union_is_rejected(tmp_path):
    root, paths = _index_dataset(tmp_path, "v2.1")
    pq.write_table(pq.read_table(paths[1]).drop(["task_index"]), paths[1])
    with pytest.raises(ValueError, match="task_index"):
        convert_lerobot_dataset(root, tmp_path / "out", ConvertConfig(verify=False))


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
@pytest.mark.parametrize("name", (*INDEX_COLS, "timestamp"))
@pytest.mark.parametrize("where", ["both", "meta", "parquet"])
def test_missing_required_field_is_rejected(tmp_path, version, name, where):
    root, paths = _index_dataset(tmp_path, version)
    if where != "parquet":
        info = _info(root)
        del info["features"][name]
        _write_info(root, info)
    if where != "meta":
        for path in paths:
            pq.write_table(pq.read_table(path).drop([name]), path)
    for cfg in (InspectConfig(), ALL):
        report = inspect_lerobot_dataset(root, cfg)
        assert report.overall_status == Severity.FAIL
        found = _find(report, "REQUIRED_FIELD_MISSING")
        assert all(f.severity == Severity.FAIL and f.detail["fields"] == [name] for f in found)
        sources = {f.detail["source"] for f in found}
        assert sources == ({"meta", "parquet"} if where == "both" else {where})
    before = _sha256_tree(root)
    dst = tmp_path / "out"
    for cfg in (ConvertConfig(strict=True, verify_all=True), ConvertConfig(verify=False)):
        with pytest.raises(ValueError, match=name):
            convert_lerobot_dataset(root, dst, cfg)
        assert not dst.exists()
    assert _sha256_tree(root) == before
