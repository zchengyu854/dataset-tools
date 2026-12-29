"""Unified timestamp reading, parsing, semantic recognition, and analysis.

Shared by Stage 1 (`dtools inspect`, bounded prefix reads) and Stage 2 (`dtools audit`,
full-file reads) with zero circular dependencies and a single source of truth for:
- bounded/full binary prefix reading and UTF-8 BOM/boundary decoding
- timestamp field, index column, and left/right stream semantic rules
- finite-number and explicit-unit validation
- CSV / TSV / TXT / JSON / JSONL structural parsing (including bounded raw_decode)
- unit inference, interval/FPS/duration analysis, and stereo sync computation
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import orjson

from dataset_tools.analysis.stereo.models import (
    StereoSyncReport,
    TimestampStreamReport,
)
from dataset_tools.common.findings import (
    Finding,
    Findings,
    Severity,
)

MAX_TIMESTAMP_FILE_BYTES = 10 * 1024 * 1024
DEFAULT_PROBE_BUDGET_BYTES = 512 * 1024
DEFAULT_MAX_LINE_BYTES = 64 * 1024
DEFAULT_MAX_SAMPLE_ROWS = 10_000

UNIT_SCALE_TO_SECONDS: dict[str, float] = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}

_UNIT_ALIASES: dict[str, str] = {
    "s": "s", "sec": "s", "second": "s", "seconds": "s",
    "ms": "ms", "msec": "ms", "millisec": "ms", "millisecond": "ms", "milliseconds": "ms",
    "us": "us", "usec": "us", "microsec": "us", "microsecond": "us", "microseconds": "us",
    "ns": "ns", "nsec": "ns", "nanosec": "ns", "nanosecond": "ns", "nanoseconds": "ns",
}

_HEADER_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(^|[_\s(\[])(ns|nsec|nanosec|nanosecond|nanoseconds)([_\s)\]]|$)", re.IGNORECASE), "ns"),
    (re.compile(r"(^|[_\s(\[])(us|usec|microsec|microsecond|microseconds)([_\s)\]]|$)", re.IGNORECASE), "us"),
    (re.compile(r"(^|[_\s(\[])(ms|msec|millisec|millisecond|milliseconds)([_\s)\]]|$)", re.IGNORECASE), "ms"),
    (re.compile(r"(^|[_\s(\[])(s|sec|second|seconds)([_\s)\]]|$)", re.IGNORECASE), "s"),
)

_UNIT_WORDS = r"(?:s|ms|us|ns|sec|msec|usec|nsec|second|seconds|millisecond|milliseconds|microsecond|microseconds|nanosecond|nanoseconds)"
_UNIT_SUFFIX = rf"(?:[_\-.]?{_UNIT_WORDS}|\s*[\(\[]\s*{_UNIT_WORDS}\s*[\)\]])?"
_SHARED_TS_RE = re.compile(
    rf"^(?:timestamp|timestamps|time|times|ts|pts|t|stamp|frame[_\-.]?time|frame[_\-.]?timestamp){_UNIT_SUFFIX}$",
    re.IGNORECASE,
)
_LEFT_TS_RE = re.compile(
    rf"^(?:left|cam0)(?:[_\-.]?(?:ts|time|timestamp|pts|t))?{_UNIT_SUFFIX}$|"
    rf"^(?:ts|time|timestamp|pts)[_\-.]?(?:left|cam0|l){_UNIT_SUFFIX}$|"
    rf"^l[_\-.]?(?:ts|time|timestamp|pts){_UNIT_SUFFIX}$",
    re.IGNORECASE,
)
_RIGHT_TS_RE = re.compile(
    rf"^(?:right|cam1)(?:[_\-.]?(?:ts|time|timestamp|pts|t))?{_UNIT_SUFFIX}$|"
    rf"^(?:ts|time|timestamp|pts)[_\-.]?(?:right|cam1|r){_UNIT_SUFFIX}$|"
    rf"^r[_\-.]?(?:ts|time|timestamp|pts){_UNIT_SUFFIX}$",
    re.IGNORECASE,
)
_INDEX_NAME_RE = re.compile(
    r"^(?:frame|img|image|sample|row|step)$|"
    r"^(?:frame|img|image|sample|row|step)?[_\-.]?(?:id|idx|index|num|no|seq|sequence|filename|file)$",
    re.IGNORECASE,
)
_JSON_META_KEYS = frozenset({
    "unit", "units", "source", "camera", "fps", "description", "note", "version", "name", "label",
})
_NONFINITE_TOKENS = frozenset({
    "nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
})


@dataclass(frozen=True, slots=True)
class FilePrefix:
    """Raw bytes read once from a file (either bounded prefix or full content)."""

    data: bytes
    size_bytes: int
    reached_eof: bool
    budget_used: int
    read_limit: int | None = None


@dataclass(frozen=True, slots=True)
class TimestampParseResult:
    """Outcome of parsing a timestamp candidate file."""

    status: Literal["ok", "mismatch", "error"]
    streams: dict[str, list[float]] = field(default_factory=dict)
    unit_hints: dict[str, str | None] = field(default_factory=dict)
    truncated: bool = False
    error: str | None = None
    prefix: FilePrefix | None = None


# ---------------------------------------------------------------------------
# 1. File Reading & Boundary-Safe Decoding
# ---------------------------------------------------------------------------


def read_file_prefix(
    path: Path,
    size_bytes: int | None = None,
    *,
    max_total_bytes: int | None = DEFAULT_PROBE_BUDGET_BYTES,
) -> FilePrefix:
    """Read at most `max_total_bytes` (or full file when None) in a single open."""
    if size_bytes is None:
        size_bytes = path.stat().st_size
    if max_total_bytes is not None and max_total_bytes <= 0:
        return FilePrefix(b"", size_bytes, size_bytes == 0, 0, 0)
    with path.open("rb") as f:
        if max_total_bytes is None:
            data = f.read()
            reached_eof = True
        else:
            data = f.read(max_total_bytes)
            reached_eof = (size_bytes <= max_total_bytes) and (len(data) < max_total_bytes or size_bytes == len(data))
    return FilePrefix(data, size_bytes, reached_eof, len(data), max_total_bytes)


def decode_utf8_prefix(data: bytes, *, strip_incomplete_tail: bool = False) -> str:
    """Decode UTF-8 (stripping BOM). Only drops an incomplete trailing sequence at a chunk cut."""
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        if strip_incomplete_tail and exc.start >= max(0, len(data) - 4) and exc.end == len(data):
            return data[: exc.start].decode("utf-8")
        raise


def split_bounded_lines(
    prefix: FilePrefix,
    *,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    max_lines: int = 10_000,
) -> tuple[list[tuple[bytes, bool]], bool, int]:
    """Split buffered bytes into `(lines, had_truncation, bytes_consumed)`."""
    buf, n, pos = prefix.data, len(prefix.data), 0
    lines: list[tuple[bytes, bool]] = []
    had_truncation = not prefix.reached_eof
    while pos < n and len(lines) < max_lines:
        nl = buf.find(b"\n", pos)
        end = n if nl < 0 else nl + 1
        chunk = buf[pos:end]
        is_trunc = len(chunk) > max_line_bytes or (nl < 0 and not prefix.reached_eof)
        if is_trunc:
            had_truncation = True
            chunk = chunk[:max_line_bytes]
        lines.append((chunk, is_trunc))
        pos = end
    return lines, had_truncation or pos < n, pos


def trim_to_last_complete_csv_record(text: str) -> tuple[str, bool]:
    """Trim text to the last newline outside double quotes so multiline fields aren't split."""
    if '"' not in text:
        last_nl = text.rfind("\n")
        if last_nl >= 0:
            return text[: last_nl + 1], last_nl + 1 < len(text)
        return text, False
    in_quotes, last_nl, i, n = False, -1, 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            if in_quotes and i + 1 < n and text[i + 1] == '"':
                i += 2
                continue
            in_quotes = not in_quotes
        elif ch == "\n" and not in_quotes:
            last_nl = i
        i += 1
    if last_nl >= 0:
        return text[: last_nl + 1], (last_nl + 1 < n or in_quotes)
    return text, in_quotes


# ---------------------------------------------------------------------------
# 2. Semantic Recognition & Validation (Single Source of Truth)
# ---------------------------------------------------------------------------


def is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def parse_finite_float(token: str) -> float | None:
    try:
        val = float(token.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def normalize_unit(raw: Any) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, f"时间戳单位字段类型非法 ({type(raw).__name__})"
    norm = _UNIT_ALIASES.get(raw.strip().lower())
    return (norm, None) if norm is not None else (None, f"不支持的时间戳单位: {raw!r}")


def infer_unit_from_header(header: str | None) -> str | None:
    if not header:
        return None
    if (norm := _UNIT_ALIASES.get(header.strip().lower())) is not None:
        return norm
    for pat, unit in _HEADER_UNIT_PATTERNS:
        if pat.search(header):
            return unit
    return None


def infer_unit_from_values(values: np.ndarray) -> tuple[str, str]:
    if len(values) == 0:
        return "unknown", "unknown"
    med_val = float(np.median(np.abs(values)))
    # Unix epoch magnitudes (2001 .. 2100)
    for lo, hi, unit in ((1e17, 1e20, "ns"), (1e14, 1e17, "us"), (1e11, 1e14, "ms"), (9e8, 1e11, "s")):
        if lo <= med_val < hi or (unit == "ns" and med_val == hi):
            return unit, "magnitude_heuristic"
    if len(values) >= 2:
        diffs = np.diff(values)
        pos = diffs[diffs > 0]
        if len(pos) > 0:
            med_dt = float(np.median(pos))
            for thresh, unit in ((5e5, "ns"), (5e2, "us"), (2.0, "ms")):
                if med_dt >= thresh:
                    return unit, "magnitude_heuristic"
    return "s", "magnitude_heuristic"


def classify_column_role(name: str) -> Literal["left", "right", "shared", "index", "other"]:
    tok = name.strip()
    if not tok:
        return "other"
    if _LEFT_TS_RE.match(tok):
        return "left"
    if _RIGHT_TS_RE.match(tok):
        return "right"
    if _SHARED_TS_RE.match(tok):
        return "shared"
    return "index" if _INDEX_NAME_RE.match(tok) else "other"


def headers_are_pure_timestamps(col_names: list[str]) -> bool:
    if not col_names or len(col_names) > 4:
        return False
    roles = [classify_column_role(c) for c in col_names]
    return all(r != "other" for r in roles) and any(r in {"left", "right", "shared"} for r in roles)


def is_frame_index_sequence(values: list[float]) -> bool:
    return (
        len(values) >= 3
        and values[0] in (0.0, 1.0)
        and all(abs(values[i + 1] - values[i] - 1.0) < 1e-9 for i in range(len(values) - 1))
    )


def sniff_delimiter(sample_text: str, *, is_tsv: bool = False) -> str | None:
    if is_tsv:
        return "\t"
    first_lines = [ln for ln in sample_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not first_lines:
        return None
    for ch in (",", "\t", ";", "|"):
        if ch in first_lines[0]:
            return ch
    try:
        return csv.Sniffer().sniff("\n".join(first_lines[:10])[:16384], delimiters=",\t;|").delimiter
    except csv.Error:
        return None


def _map_ts_columns(headers: list[str]) -> list[tuple[int, str, str]]:
    ts_cols = [
        (i, h.strip(), classify_column_role(h))
        for i, h in enumerate(headers)
        if classify_column_role(h) in {"left", "right", "shared"}
    ]
    if len(ts_cols) == 1:
        return [(ts_cols[0][0], "shared", ts_cols[0][1])]
    if len(ts_cols) == 2 and {r for _, _, r in ts_cols} == {"left", "right"}:
        return [(i, r, name) for i, name, r in ts_cols]
    if len(ts_cols) == 2:
        return [(ts_cols[0][0], "left", ts_cols[0][1]), (ts_cols[1][0], "right", ts_cols[1][1])]
    return [(i, name if r == "shared" else r, name) for i, name, r in ts_cols]


def extract_headered_ts_rows(
    headers: list[str], rows: list[list[str]], *, strict_schema: bool = True
) -> tuple[Literal["ok", "mismatch", "error"], dict[str, list[float]], dict[str, str | None], str | None]:
    """Extract validated timestamp streams from headered CSV/TSV/TXT rows."""
    if not headers or not rows:
        return "mismatch", {}, {}, None
    if strict_schema and not headers_are_pure_timestamps(headers):
        return "mismatch", {}, {}, None
    mapped = _map_ts_columns(headers)
    if not mapped:
        return "mismatch", {}, {}, None
    streams: dict[str, list[float]] = {lb: [] for _, lb, _ in mapped}
    hints: dict[str, str | None] = {lb: hname for _, lb, hname in mapped}
    for row in rows:
        for col_i, lb, _ in mapped:
            if col_i >= len(row):
                continue
            tok = row[col_i].strip()
            if not tok:
                continue
            val = parse_finite_float(tok)
            if val is None:
                return "error", {}, {}, f"时间戳列 '{hints[lb]}' 包含非数值或 NaN/Inf 元素: {tok!r}"
            streams[lb].append(val)
    if not any(streams.values()):
        return "mismatch", {}, {}, None
    return "ok", streams, hints, None


def _finalize_named_streams(
    entries: list[tuple[str, str, list[float]]], unit: str | None, *, truncated: bool, prefix: FilePrefix
) -> TimestampParseResult:
    has_lr = {r for r, _, _ in entries} >= {"left", "right"}
    streams: dict[str, list[float]] = {}
    hints: dict[str, str | None] = {}
    for role, key, vals in entries:
        label = role if (has_lr and role in {"left", "right"}) else ("shared" if role == "shared" else role)
        streams[label] = vals
        hints[label] = unit if unit is not None else key
    return TimestampParseResult("ok", streams=streams, unit_hints=hints, truncated=truncated, prefix=prefix)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"JSON 时间戳包含非法常量: {token}")


# ---------------------------------------------------------------------------
# 3. Unified Format Parsers (CSV / TSV / TXT / JSON / JSONL)
# ---------------------------------------------------------------------------


def _parse_delimited_timestamp_text(
    text: str,
    *,
    is_tsv: bool,
    is_txt: bool,
    truncated: bool,
    max_rows: int | None,
    prefix: FilePrefix,
    strict_schema: bool = True,
) -> TimestampParseResult:
    if truncated:
        text, _ = trim_to_last_complete_csv_record(text)
    raw_lines = text.splitlines()
    comment_header: str | None = None
    start_idx = 0
    while start_idx < len(raw_lines):
        s = raw_lines[start_idx].strip()
        if not s:
            start_idx += 1
            continue
        if s.startswith("#"):
            if comment_header is None:
                comment_header = s.lstrip("#").strip()
            start_idx += 1
            continue
        break
    body_lines = [ln for ln in raw_lines[start_idx:] if ln.strip() and not ln.lstrip().startswith("#")]
    if not body_lines:
        if not strict_schema:
            return TimestampParseResult("ok", {"shared": []}, {"shared": None}, False, prefix=prefix)
        return TimestampParseResult("mismatch", prefix=prefix)

    delim = sniff_delimiter("\n".join(body_lines[:10]), is_tsv=is_tsv)
    rows: list[list[str]] = []
    first_checked = False
    try:
        it = (
            csv.reader(io.StringIO("\n".join(body_lines), newline=""), delimiter=delim)
            if delim is not None
            else (ln.split() for ln in body_lines)
        )
        for row in it:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if not first_checked:
                first_checked = True
                f0 = [c.strip() for c in row]
                f0_has_num = any(parse_finite_float(t) is not None or t.lower() in _NONFINITE_TOKENS for t in f0)
                if strict_schema:
                    if not f0_has_num and not headers_are_pure_timestamps(f0):
                        return TimestampParseResult("mismatch", prefix=prefix)
                    if f0_has_num and (len(f0) > 2 or (is_txt and len(f0) not in {1, 2})):
                        return TimestampParseResult("mismatch", prefix=prefix)
            rows.append(row)
            if max_rows is not None and len(rows) > max_rows + 1:
                truncated = True
                break
    except csv.Error as exc:
        return TimestampParseResult("error", error=f"CSV 解析失败: {exc}", prefix=prefix)

    if not rows or not rows[0]:
        return TimestampParseResult("mismatch", prefix=prefix)
    first = [c.strip() for c in rows[0]]
    first_has_num = any(parse_finite_float(t) is not None or t.lower() in _NONFINITE_TOKENS for t in first)
    if not first_has_num:
        data_rows = rows[1:]
        if max_rows is not None and len(data_rows) > max_rows:
            data_rows, truncated = data_rows[:max_rows], True
        st, streams, hints, err = extract_headered_ts_rows(first, data_rows, strict_schema=strict_schema)
        if st == "error":
            return TimestampParseResult("error", error=err, prefix=prefix)
        if st != "ok":
            return TimestampParseResult("mismatch", prefix=prefix)
        return TimestampParseResult("ok", streams=streams, unit_hints=hints, truncated=truncated, prefix=prefix)

    # In audit (non-strict) mode, check EuRoC-style commented header line like `#timestamp [ns],filename`
    if not strict_schema and comment_header:
        c_headers = (
            [t.strip() for t in next(csv.reader([comment_header], delimiter=delim))]
            if delim is not None
            else comment_header.split()
        )
        if _map_ts_columns(c_headers):
            if max_rows is not None and len(rows) > max_rows:
                rows, truncated = rows[:max_rows], True
            st, streams, hints, err = extract_headered_ts_rows(c_headers, rows, strict_schema=False)
            if st == "ok":
                return TimestampParseResult("ok", streams=streams, unit_hints=hints, truncated=truncated, prefix=prefix)
            if st == "error":
                return TimestampParseResult("error", error=err, prefix=prefix)

    if strict_schema and (len(first) > 2 or (is_txt and len(first) not in {1, 2})):
        return TimestampParseResult("mismatch", prefix=prefix)
    if max_rows is not None and len(rows) > max_rows:
        rows, truncated = rows[:max_rows], True
    ncols = len(first)
    cols: list[list[float]] = [[] for _ in range(ncols)]
    for row in rows:
        if len(row) != ncols:
            if not strict_schema:
                continue
            return TimestampParseResult("mismatch", prefix=prefix)
        for i in range(ncols):
            tok = row[i].strip()
            val = parse_finite_float(tok)
            if val is None:
                if not strict_schema and i > 0 and ncols >= 3:
                    continue
                kind = "NaN/Inf" if tok.lower() in _NONFINITE_TOKENS else "非数值"
                return TimestampParseResult("error", error=f"时间戳包含{kind}元素: {tok!r}", prefix=prefix)
            cols[i].append(val)

    if ncols == 1:
        return TimestampParseResult("ok", {"shared": cols[0]}, {"shared": comment_header}, truncated, prefix=prefix)
    if ncols >= 3:
        # Legacy audit fallback for headerless 3+ numeric columns: pick first non-index numeric column
        non_empty_cols = [(i, c) for i, c in enumerate(cols) if len(c) == len(rows)]
        if not non_empty_cols:
            return TimestampParseResult("mismatch", prefix=prefix)
        non_idx = [c for _, c in non_empty_cols if not is_frame_index_sequence(c[:20])]
        chosen = non_idx[0] if non_idx else non_empty_cols[-1][1]
        return TimestampParseResult("ok", {"shared": chosen}, {"shared": comment_header}, truncated, prefix=prefix)
    idx0, idx1 = is_frame_index_sequence(cols[0][:20]), is_frame_index_sequence(cols[1][:20])
    if idx0 and not idx1:
        return TimestampParseResult("ok", {"shared": cols[1]}, {"shared": comment_header}, truncated, prefix=prefix)
    if idx1 and not idx0:
        return TimestampParseResult("ok", {"shared": cols[0]}, {"shared": comment_header}, truncated, prefix=prefix)
    if idx0 and idx1:
        return TimestampParseResult("ok", {"shared": cols[1]}, {"shared": comment_header}, truncated, prefix=prefix)
    return TimestampParseResult(
        "ok", {"left": cols[0], "right": cols[1]}, {"left": comment_header, "right": comment_header}, truncated, prefix=prefix
    )


def _extract_object_ts_row(
    obj: dict[str, Any], *, strict_schema: bool = True
) -> tuple[Literal["ok", "mismatch", "error"], dict[str, float], dict[str, str | None], str | None]:
    found: list[tuple[str, str, Any]] = []
    extra = 0
    row_unit: str | None = None
    for k, v in obj.items():
        ks = str(k)
        if ks.lower() == "unit":
            row_unit, uerr = normalize_unit(v)
            if uerr:
                return "error", {}, {}, uerr
            continue
        role = classify_column_role(ks)
        if role in {"left", "right", "shared"}:
            found.append((role, ks, v))
        elif role != "index" and ks.lower() not in _JSON_META_KEYS:
            extra += 1
    if not found or (strict_schema and extra > 2):
        return "mismatch", {}, {}, None
    has_lr = {r for r, _, _ in found} >= {"left", "right"}
    extracted: dict[str, float] = {}
    hints: dict[str, str | None] = {}
    for role, ks, val in found:
        if not is_finite_number(val):
            return "error", {}, {}, f"时间戳字段 '{ks}' 包含非数值或 NaN/Inf 元素"
        label = role if (has_lr and role in {"left", "right"}) else ("shared" if role == "shared" else role)
        extracted[label] = float(val)
        hints[label] = row_unit if row_unit is not None else ks
    return "ok", extracted, hints, None


def _parse_json_list_items(
    items: list[Any], prefix: FilePrefix, *, truncated: bool, strict_schema: bool = True
) -> TimestampParseResult:
    if not items:
        return TimestampParseResult("mismatch", prefix=prefix)
    if isinstance(items[0], dict):
        streams: dict[str, list[float]] = defaultdict(list)
        hints: dict[str, str | None] = {}
        for row in items:
            if not isinstance(row, dict):
                return TimestampParseResult("error", error="时间戳 JSON 对象数组包含非对象元素", prefix=prefix)
            st, vals, row_hints, err = _extract_object_ts_row(row, strict_schema=strict_schema)
            if st != "ok":
                return TimestampParseResult(st, error=err, prefix=prefix)
            for lb, v in vals.items():
                streams[lb].append(v)
                if lb not in hints or hints[lb] is None:
                    hints[lb] = row_hints.get(lb)
        return TimestampParseResult("ok", dict(streams), hints, truncated, prefix=prefix)
    if not all(is_finite_number(x) for x in items):
        return TimestampParseResult("error", error="时间戳 JSON 数值数组包含非数值或 NaN/Inf 元素", prefix=prefix)
    return TimestampParseResult("ok", {"shared": [float(x) for x in items]}, {"shared": None}, truncated, prefix=prefix)


_WS_RE = re.compile(r"[ \t\r\n]*")


def _skip_ws(text: str, pos: int) -> int:
    m = _WS_RE.match(text, pos)
    return m.end() if m is not None else pos


def _decode_array_prefix(
    decoder: json.JSONDecoder, text: str, start_pos: int, *, max_items: int
) -> tuple[list[Any], int, bool, str | None]:
    n, pos, items = len(text), _skip_ws(text, start_pos + 1), []
    if pos < n and text[pos] == "]":
        return items, pos + 1, True, None
    while pos < n and len(items) < max_items:
        try:
            val, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            return items, pos, False, None
        except ValueError as exc:
            return items, pos, False, str(exc)
        pos = _skip_ws(text, end)
        if pos >= n:
            # Token ended right at the chunk boundary; discard it because a number/literal may be cut in half.
            return items, pos, False, None
        if text[pos] == ",":
            items.append(val)
            pos = _skip_ws(text, pos + 1)
            continue
        if text[pos] == "]":
            items.append(val)
            return items, pos + 1, True, None
        return items, pos, False, f"JSON 数组语法非法 (偏移 {pos})"
    return items, pos, False, None


def _parse_json_bounded_prefix(
    text: str, prefix: FilePrefix, *, max_rows: int, strict_schema: bool = True
) -> TimestampParseResult:
    decoder = json.JSONDecoder(parse_constant=_reject_json_constant)
    n, pos = len(text), _skip_ws(text, 0)
    if pos >= n:
        return TimestampParseResult("mismatch", prefix=prefix)
    if text[pos] == "[":
        items, _, _, err = _decode_array_prefix(decoder, text, pos, max_items=max_rows)
        if err:
            return TimestampParseResult("error", error=err, prefix=prefix)
        return _parse_json_list_items(items, prefix, truncated=True, strict_schema=strict_schema)
    if text[pos] != "{":
        return TimestampParseResult("mismatch", prefix=prefix)

    pos = _skip_ws(text, pos + 1)
    unit: str | None = None
    entries: list[tuple[str, str, list[float]]] = []
    while pos < n and text[pos] == '"':
        try:
            key, key_end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        pos = _skip_ws(text, key_end)
        if pos >= n or text[pos] != ":":
            break
        pos = _skip_ws(text, pos + 1)
        if pos >= n:
            break
        ks = str(key)
        if ks.lower() == "unit":
            try:
                uval, end = decoder.raw_decode(text, pos)
            except (json.JSONDecodeError, ValueError):
                break
            pos = _skip_ws(text, end)
            if pos >= n or text[pos] not in ",}":
                break
            unit, uerr = normalize_unit(uval)
            if uerr:
                return TimestampParseResult("error", error=uerr, prefix=prefix)
        elif (role := classify_column_role(ks)) in {"left", "right", "shared"} and text[pos] == "[":
            arr_items, end, closed, err = _decode_array_prefix(decoder, text, pos, max_items=max_rows)
            if err:
                return TimestampParseResult("error", error=err, prefix=prefix)
            if not arr_items:
                if closed:
                    return TimestampParseResult("error", error=f"时间戳流 '{ks}' 为空", prefix=prefix)
                break
            if not all(is_finite_number(x) for x in arr_items):
                return TimestampParseResult("error", error=f"时间戳流 '{ks}' 包含非数值或 NaN/Inf 元素", prefix=prefix)
            entries.append((role, ks, [float(x) for x in arr_items]))
            pos = _skip_ws(text, end)
            if not closed:
                break
        else:
            try:
                val, end = decoder.raw_decode(text, pos)
            except (json.JSONDecodeError, ValueError):
                break
            if strict_schema and ks.lower() not in _JSON_META_KEYS and isinstance(val, (list, dict)):
                return TimestampParseResult("mismatch", prefix=prefix)
            pos = _skip_ws(text, end)
        if pos < n and text[pos] == ",":
            pos = _skip_ws(text, pos + 1)
            continue
        break
    if not entries:
        return TimestampParseResult("mismatch", prefix=prefix)
    return _finalize_named_streams(entries, unit, truncated=True, prefix=prefix)


def _parse_json_timestamp_prefix(
    prefix: FilePrefix, *, max_rows: int | None, strict_schema: bool = True
) -> TimestampParseResult:
    try:
        text = decode_utf8_prefix(prefix.data, strip_incomplete_tail=(not prefix.reached_eof))
    except UnicodeDecodeError as exc:
        return TimestampParseResult("error", error=f"UTF-8 解码失败: {exc}", prefix=prefix)
    if not prefix.reached_eof:
        return _parse_json_bounded_prefix(
            text, prefix, max_rows=max_rows or DEFAULT_MAX_SAMPLE_ROWS, strict_schema=strict_schema
        )
    raw = prefix.data[3:] if prefix.data.startswith(b"\xef\xbb\xbf") else prefix.data
    try:
        try:
            obj = orjson.loads(raw)
        except orjson.JSONDecodeError:
            obj = json.loads(text, parse_constant=_reject_json_constant)
    except (ValueError, json.JSONDecodeError, orjson.JSONDecodeError) as exc:
        return TimestampParseResult("error", error=f"JSON 解析失败: {exc}", prefix=prefix)

    if isinstance(obj, list):
        return _parse_json_list_items(obj, prefix, truncated=False, strict_schema=strict_schema)
    if not isinstance(obj, dict):
        return TimestampParseResult("mismatch", prefix=prefix)
    unit: str | None = None
    for k, v in obj.items():
        if str(k).lower() == "unit":
            unit, uerr = normalize_unit(v)
            if uerr:
                return TimestampParseResult("error", error=uerr, prefix=prefix)
            break
    entries: list[tuple[str, str, list[float]]] = []
    for k, v in obj.items():
        ks = str(k)
        if ks.lower() in _JSON_META_KEYS:
            continue
        role = classify_column_role(ks)
        if role in {"left", "right", "shared"} and isinstance(v, list):
            if not v:
                return TimestampParseResult("error", error=f"时间戳流 '{ks}' 为空", prefix=prefix)
            if not all(is_finite_number(x) for x in v):
                return TimestampParseResult("error", error=f"时间戳流 '{ks}' 包含非数值或 NaN/Inf 元素", prefix=prefix)
            entries.append((role, ks, [float(x) for x in v]))
        elif strict_schema and isinstance(v, (list, dict)):
            return TimestampParseResult("mismatch", prefix=prefix)
    if not entries:
        return TimestampParseResult("mismatch", prefix=prefix)
    return _finalize_named_streams(entries, unit, truncated=False, prefix=prefix)


def _parse_jsonl_timestamp_prefix(
    prefix: FilePrefix, *, max_rows: int | None, strict_schema: bool = True
) -> TimestampParseResult:
    line_cap = prefix.read_limit if prefix.read_limit is not None else max(len(prefix.data), DEFAULT_MAX_LINE_BYTES)
    lines, truncated, _ = split_bounded_lines(
        prefix, max_line_bytes=line_cap, max_lines=max_rows or max(1, len(prefix.data))
    )
    streams: dict[str, list[float]] = defaultdict(list)
    hints: dict[str, str | None] = {}
    for raw_ln, is_trunc in lines:
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if is_trunc:
            truncated = True
            break
        if stripped.startswith(b"\xef\xbb\xbf"):
            stripped = stripped[3:]
        try:
            obj = orjson.loads(stripped)
        except orjson.JSONDecodeError as exc:
            try:
                decoded = stripped.decode("utf-8")
            except UnicodeDecodeError as uexc:
                return TimestampParseResult("error", error=f"UTF-8 解码失败: {uexc}", prefix=prefix)
            try:
                obj = json.loads(decoded, parse_constant=_reject_json_constant)
            except (ValueError, json.JSONDecodeError):
                return TimestampParseResult("error", error=f"JSONL 解析失败: {exc}", prefix=prefix)
        if is_finite_number(obj):
            streams["shared"].append(float(obj))
            hints.setdefault("shared", None)
        elif isinstance(obj, dict):
            st, vals, row_hints, err = _extract_object_ts_row(obj, strict_schema=strict_schema)
            if st != "ok":
                return TimestampParseResult(st, error=err, prefix=prefix)
            for lb, v in vals.items():
                streams[lb].append(v)
                if lb not in hints or hints[lb] is None:
                    hints[lb] = row_hints.get(lb)
        else:
            return TimestampParseResult("mismatch", prefix=prefix)
    if not streams:
        return TimestampParseResult("mismatch", prefix=prefix)
    return TimestampParseResult("ok", dict(streams), hints, truncated, prefix=prefix)


def parse_timestamp_file(
    path: Path,
    *,
    size_bytes: int | None = None,
    max_total_bytes: int | None = DEFAULT_PROBE_BUDGET_BYTES,
    max_rows: int | None = DEFAULT_MAX_SAMPLE_ROWS,
    prefix: FilePrefix | None = None,
    strict_schema: bool = True,
) -> TimestampParseResult:
    """Unified entry point for parsing TXT/CSV/TSV/JSON/JSONL timestamp files."""
    ext = path.suffix.lower()
    if ext not in {".csv", ".tsv", ".txt", ".log", ".json", ".jsonl", ".ndjson"}:
        return TimestampParseResult("mismatch", prefix=prefix)
    try:
        if prefix is None:
            prefix = read_file_prefix(path, size_bytes=size_bytes, max_total_bytes=max_total_bytes)
    except (OSError, ValueError) as exc:
        return TimestampParseResult("error", error=f"无法读取时间戳文件: {exc}")
    if not prefix.data:
        if not strict_schema and ext in {".csv", ".tsv", ".txt", ".log"}:
            return TimestampParseResult("ok", {"shared": []}, {"shared": None}, False, prefix=prefix)
        return TimestampParseResult("mismatch", prefix=prefix)
    if ext == ".json":
        return _parse_json_timestamp_prefix(prefix, max_rows=max_rows, strict_schema=strict_schema)
    if ext in {".jsonl", ".ndjson"}:
        return _parse_jsonl_timestamp_prefix(prefix, max_rows=max_rows, strict_schema=strict_schema)
    try:
        text = decode_utf8_prefix(prefix.data, strip_incomplete_tail=(not prefix.reached_eof))
    except UnicodeDecodeError as exc:
        return TimestampParseResult("error", error=f"UTF-8 解码失败: {exc}", prefix=prefix)
    return _parse_delimited_timestamp_text(
        text, is_tsv=(ext == ".tsv"), is_txt=(ext in {".txt", ".log"}),
        truncated=(not prefix.reached_eof), max_rows=max_rows, prefix=prefix,
        strict_schema=strict_schema,
    )


# ---------------------------------------------------------------------------
# 4. Unified Stream Analysis & Stereo Sync Computation
# ---------------------------------------------------------------------------


def analyze_stream(
    label: str,
    values: list[float],
    source: str,
    source_path: str,
    unit_hint: str | None,
    unit_confidence_override: str | None,
    jump_multiplier: float,
    video_frame_count: int | None,
) -> tuple[TimestampStreamReport, np.ndarray, list[Finding]]:
    """Compute unit inference, intervals, FPS, duration, regressions, and jumps."""
    findings = Findings()
    arr = np.asarray(values, dtype=np.float64)
    if unit_hint in UNIT_SCALE_TO_SECONDS:
        unit, conf = unit_hint, unit_confidence_override or "header"
    elif (hdr_unit := infer_unit_from_header(unit_hint)) is not None:
        unit, conf = hdr_unit, "header"
    else:
        unit, conf = infer_unit_from_values(arr)

    sec = arr * UNIT_SCALE_TO_SECONDS.get(unit, 1.0)
    if len(sec) < 2:
        findings.warn("timestamps", f"TS_{label.upper()}_TOO_FEW", f"{label} 时间戳条目过少（{len(sec)} 条），无法计算间隔统计。")
        return TimestampStreamReport(
            label=label, source=source, source_path=source_path, count=len(sec), unit=unit, unit_confidence=conf,
            start_raw=float(arr[0]) if len(arr) else None, end_raw=float(arr[-1]) if len(arr) else None,
        ), sec, findings

    dts_ms = np.diff(sec) * 1000.0
    reg_idx = np.flatnonzero(dts_ms <= 0.0).tolist()
    pos_dts = dts_ms[dts_ms > 0.0]
    med_ms = float(np.median(pos_dts)) if len(pos_dts) else None
    p95_ms = float(np.percentile(pos_dts, 95)) if len(pos_dts) else None
    min_ms, max_ms = float(np.min(dts_ms)), float(np.max(dts_ms))
    eff_fps = (1000.0 / med_ms) if (med_ms and med_ms > 0) else None
    jump_thr = (med_ms * jump_multiplier) if med_ms else None
    jump_idx = np.flatnonzero(dts_ms > jump_thr).tolist() if jump_thr is not None else []
    max_jump = float(np.max(dts_ms[jump_idx])) if jump_idx else None
    v_diff = (len(sec) - video_frame_count) if video_frame_count is not None else None

    if reg_idx:
        findings.fail(
            "timestamps", f"TS_{label.upper()}_REGRESSION",
            f"{label} 时间戳存在 {len(reg_idx)} 处倒退或重复（dt <= 0），最早出现在第 {reg_idx[0]}->{reg_idx[0] + 1} 帧（最小间隔 {min_ms:.3f} ms）。",
        )
    if jump_idx and jump_thr is not None and max_jump is not None:
        findings.warn(
            "timestamps", f"TS_{label.upper()}_JUMP",
            f"{label} 检测到 {len(jump_idx)} 处跳帧/大间隔（>{jump_thr:.2f} ms），最大间隔 {max_jump:.2f} ms（位置示例：{jump_idx[:5]}）。",
        )
    if v_diff is not None and abs(v_diff) > 0:
        findings.append(Finding(
            code=f"TS_{label.upper()}_COUNT_MISMATCH_VIDEO",
            severity=Severity.FAIL if abs(v_diff) > 5 else Severity.WARN,
            category="timestamps",
            message=f"{label} 时间戳行数 ({len(sec)}) 与视频帧数 ({video_frame_count}) 不一致（差值 {v_diff:+d}）。",
        ))
    return TimestampStreamReport(
        label=label, source=source, source_path=source_path, count=len(sec), unit=unit, unit_confidence=conf,
        start_raw=float(arr[0]), end_raw=float(arr[-1]), duration_s=round(float(sec[-1] - sec[0]), 4),
        min_dt_ms=round(min_ms, 4), median_dt_ms=round(med_ms, 4) if med_ms is not None else None,
        p95_dt_ms=round(p95_ms, 4) if p95_ms is not None else None, max_dt_ms=round(max_ms, 4),
        effective_fps=round(eff_fps, 3) if eff_fps is not None else None,
        regression_count=len(reg_idx), regression_indices=reg_idx[:20],
        jump_count=len(jump_idx), jump_indices=jump_idx[:20],
        jump_threshold_ms=round(jump_thr, 4) if jump_thr is not None else None,
        max_jump_ms=round(max_jump, 4) if max_jump is not None else None,
        video_frame_count_diff=v_diff,
    ), sec, findings


def compute_stereo_sync(
    left_sec: np.ndarray, right_sec: np.ndarray, sync_warn_ms: float
) -> tuple[StereoSyncReport | None, list[Finding]]:
    """Compute nearest-neighbor stereo timestamp offsets, drift, and unmatched frames."""
    findings = Findings()
    if len(left_sec) == 0 or len(right_sec) == 0:
        return None, findings
    r_sorted = np.sort(right_sec)
    idx = np.searchsorted(r_sorted, left_sec)
    d_lo = left_sec - r_sorted[np.clip(idx - 1, 0, len(r_sorted) - 1)]
    d_hi = left_sec - r_sorted[np.clip(idx, 0, len(r_sorted) - 1)]
    signed_ms = np.where(np.abs(d_hi) < np.abs(d_lo), d_hi, d_lo) * 1000.0
    abs_ms = np.abs(signed_ms)

    l_pos_dt = np.diff(left_sec)
    l_pos_dt = l_pos_dt[l_pos_dt > 0]
    match_tol_ms = max(float(np.median(l_pos_dt) * 500.0) if len(l_pos_dt) else 50.0, sync_warn_ms)
    unmatched_l = int(np.sum(abs_ms > match_tol_ms))

    l_sorted = np.sort(left_sec)
    r_idx = np.searchsorted(l_sorted, right_sec)
    r_lo, r_hi = np.clip(r_idx - 1, 0, len(l_sorted) - 1), np.clip(r_idx, 0, len(l_sorted) - 1)
    unmatched_r = int(np.sum(np.minimum(np.abs(right_sec - l_sorted[r_lo]), np.abs(right_sec - l_sorted[r_hi])) * 1000.0 > match_tol_ms))

    k = max(1, len(signed_ms) // 10)
    sync = StereoSyncReport(
        paired_count=int(np.sum(abs_ms <= match_tol_ms)),
        min_offset_ms=round(float(np.min(abs_ms)), 4),
        median_offset_ms=round(float(np.median(abs_ms)), 4),
        p95_offset_ms=round(float(np.percentile(abs_ms, 95)), 4),
        max_offset_ms=round(float(np.max(abs_ms)), 4),
        drift_ms=round(float(np.median(signed_ms[-k:]) - np.median(signed_ms[:k])), 4),
        unmatched_left=unmatched_l, unmatched_right=unmatched_r,
    )
    if sync.p95_offset_ms > sync_warn_ms:
        findings.warn(
            "timestamps", "TS_STEREO_SYNC_OFFSET",
            f"左右时间戳同步偏差偏大：median={sync.median_offset_ms:.3f} ms，p95={sync.p95_offset_ms:.3f} ms，"
            f"max={sync.max_offset_ms:.3f} ms（告警阈值 {sync_warn_ms:.1f} ms，首尾漂移 {sync.drift_ms:+.3f} ms）。",
        )
    if unmatched_l > 0 or unmatched_r > 0:
        findings.warn("timestamps", "TS_STEREO_UNMATCHED", f"存在未配对时间戳帧：左未匹配 {unmatched_l} 帧，右未匹配 {unmatched_r} 帧。")
    return sync, findings
