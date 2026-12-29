"""Fast header-only and bounded-sampling probes for each raw data modality."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import av
import numpy as np
import openpyxl
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from numpy.lib import format as np_format
from openpyxl.utils.exceptions import InvalidFileException
from PIL import ExifTags, Image

from dataset_tools.checks.calibration import inspect_calibration
from dataset_tools.checks.timestamps import _analyze_stream
from dataset_tools.config import AuditConfig
from dataset_tools.inspect.models import (
    AudioStreamInfo,
    CalibrationSummaryInfo,
    CameraCalibrationSummary,
    ColumnInfo,
    ImageFileInfo,
    KeyTypeNode,
    NumpyArrayInfo,
    NumpyFileInfo,
    SheetInfo,
    StructuredFileInfo,
    TabularFileInfo,
    TextFileInfo,
    TimestampStreamBrief,
    TimestampSummaryInfo,
    VideoFileInfo,
)

VIDEO_PROBE_ERRORS = (av.FFmpegError, OSError, ValueError, RuntimeError)
IMAGE_PROBE_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)
TABULAR_PROBE_ERRORS = (
    OSError, ValueError, KeyError, TypeError, pa.ArrowException,
    csv.Error, zipfile.BadZipFile, InvalidFileException,
)
STRUCTURED_PROBE_ERRORS = (
    OSError, ValueError, TypeError, KeyError, UnicodeDecodeError,
    orjson.JSONDecodeError, json.JSONDecodeError, yaml.YAMLError, ET.ParseError,
)
NUMPY_PROBE_ERRORS = (
    OSError, ValueError, TypeError, KeyError, EOFError,
    RuntimeError, OverflowError, zipfile.BadZipFile, zlib.error,
)
TEXT_PROBE_ERRORS = (OSError, UnicodeError, ValueError)

STRUCTURED_FULL_PARSE_MAX_BYTES = 2 * 1024 * 1024
_CSV_EXACT_COUNT_MAX_BYTES = 2 * 1024 * 1024
_CSV_SAMPLE_READ_BYTES = 128 * 1024
_MAX_SINGLE_LINE_BYTES = 64 * 1024
MAX_FILE_PROBE_BYTES = 512 * 1024
_NUMPY_STATS_MAX_BYTES = 10 * 1024 * 1024
_NPZ_MEMBER_STATS_MAX_BYTES = 5 * 1024 * 1024
_TS_MAX_BYTES = 10 * 1024 * 1024
_SAMPLE_ROWS = 3
_MAX_CONSISTENCY_ISSUES = 10

_PIL_MODE_BIT_DEPTH: dict[str, int] = {
    "1": 1,
    **dict.fromkeys(("L", "P", "RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV", "LA", "PA", "RGBX", "RGBa"), 8),
    **dict.fromkeys(("I;16", "I;16L", "I;16B", "I;16N"), 16),
    **dict.fromkeys(("I", "F"), 32),
}
_DEPTH_MODES = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})

_TS_COL_RE = re.compile(
    r"(^|[_\-.])(timestamp|timestamps|time|time_s|time_ms|time_us|time_ns|ts|pts|stamp|nsec|usec|msec|sec)($|[_\-.])",
    re.IGNORECASE,
)
_TS_EYE_COL_RE = re.compile(
    r"(^|[_\-.])(left|right|cam0|cam1)([_\-.]?(ts|time|timestamp|pts|s|ms|us|ns))?$",
    re.IGNORECASE,
)
_INDEX_COL_RE = re.compile(
    r"^(frame|img|image|sample|row|step)$|"
    r"^(frame|img|image|sample)?[_\-]?(id|idx|index|num|no|seq|sequence|filename|file)$",
    re.IGNORECASE,
)
_JSON_UNIT_RE = re.compile(r'"unit"\s*:\s*("([^"]*)"|\[|\{|null|true|false|-?\d)')
_JSON_TS_ARRAY_RE = re.compile(r'"(timestamps|left|right|left_timestamps|right_timestamps)"\s*:\s*\[')
_JSON_NUM_RE = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_JSONL_TS_KV_RE = re.compile(
    r'"(timestamp(?:_(?:s|ms|us|ns))?|ts(?:_(?:s|ms|us|ns))?|pts)"\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
)
_TS_JSON_KEYS = (
    "timestamp", "timestamp_s", "timestamp_ms", "timestamp_us", "timestamp_ns",
    "ts", "ts_s", "ts_ms", "ts_us", "ts_ns", "pts", "time", "time_s", "time_ms", "time_us", "time_ns",
    "left_timestamp", "right_timestamp", "left_ts", "right_ts", "left_ts_ms", "right_ts_ms",
)


def _truncate(text: str, limit: int = 120) -> str:
    clean = text.replace("\n", "\\n").replace("\r", "")
    return clean if len(clean) <= limit else f"{clean[: limit - 1]}…"


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _read_bounded_lines(
    path: Path,
    *,
    max_line_bytes: int = _MAX_SINGLE_LINE_BYTES,
    max_total_bytes: int = MAX_FILE_PROBE_BYTES,
    max_lines: int = 1000,
) -> tuple[list[tuple[bytes, bool]], int, bool, bool]:
    """Read lines from a binary file with strict per-line and total byte budgets."""
    if max_total_bytes <= 0:
        return [], 0, False, True

    lines: list[tuple[bytes, bool]] = []
    consumed = 0
    reached_eof = False
    had_truncation = False

    with path.open("rb") as f:
        while len(lines) < max_lines and consumed < max_total_bytes:
            read_limit = min(max_line_bytes + 1, max_total_bytes - consumed)
            chunk = f.readline(read_limit)
            if not chunk:
                reached_eof = True
                break
            consumed += len(chunk)

            if len(chunk) > max_line_bytes and not chunk.endswith(b"\n"):
                had_truncation = True
                lines.append((chunk[:max_line_bytes], True))
                while consumed < max_total_bytes:
                    rest = f.readline(min(max_line_bytes, max_total_bytes - consumed))
                    if not rest:
                        reached_eof = True
                        break
                    consumed += len(rest)
                    if rest.endswith(b"\n"):
                        break
            elif consumed >= max_total_bytes and not chunk.endswith(b"\n"):
                had_truncation = True
                lines.append((chunk, True))
                break
            else:
                lines.append((chunk, False))

        if not reached_eof and consumed < max_total_bytes and len(lines) < max_lines and not f.read(1):
            reached_eof = True

    return lines, consumed, reached_eof, had_truncation


def _estimate_line_count(
    observed: int, consumed: int, size_bytes: int, reached_eof: bool, had_truncation: bool
) -> tuple[int, bool]:
    if reached_eof and not had_truncation:
        return observed, False
    if consumed > 0 and observed > 0:
        return max(observed, round(size_bytes / (consumed / observed))), True
    return max(1, observed), True


# ---------------------------------------------------------------------------
# 1. Video Probe (header-only, zero packet demuxing / frame decoding)
# ---------------------------------------------------------------------------


def _enum_or_str(val: Any) -> str | None:
    if val is None:
        return None
    name = getattr(val, "name", None)
    if name:
        return None if str(name).upper() in {"UNSPECIFIED", "UNKNOWN"} else str(name)
    text = str(val)
    return None if (not text or text in {"0", "2"}) else text


def probe_video_fast(path: Path, rel_path: str, size_bytes: int) -> VideoFileInfo:
    """Read video container and stream header metadata without demuxing packets."""
    with av.open(str(path), mode="r") as container:
        video_streams = list(container.streams.video)
        if not video_streams:
            raise ValueError("容器中未包含视频流")
        vs = video_streams[0]
        cc = vs.codec_context
        rate = vs.average_rate or vs.guessed_rate or vs.base_rate
        avg_fps = round(float(rate), 3) if rate and float(rate) > 0 else None

        duration_s: float | None = None
        if vs.duration is not None and vs.time_base is not None:
            dur = float(vs.duration * vs.time_base)
            if dur > 0:
                duration_s = round(dur, 3)
        elif container.duration is not None and container.duration > 0:
            duration_s = round(float(container.duration) / 1_000_000.0, 3)

        header_frames = int(vs.frames or 0)
        if header_frames > 0:
            frame_count, frame_source = header_frames, "header"
        elif duration_s is not None and avg_fps is not None:
            frame_count, frame_source = max(1, round(duration_s * avg_fps)), "duration_estimate"
        else:
            frame_count, frame_source = None, "unknown"

        audio_infos = [
            AudioStreamInfo(
                codec=ac.name or "unknown",
                sample_rate=int(ac.sample_rate) if getattr(ac, "sample_rate", None) else None,
                channels=int(ac.channels) if getattr(ac, "channels", None) else None,
                layout=str(getattr(getattr(ac, "layout", None), "name", "")) or None,
                bit_rate=int(ac.bit_rate) if getattr(ac, "bit_rate", None) else None,
            )
            for a_stream in container.streams.audio
            for ac in [a_stream.codec_context]
        ]

        return VideoFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            container_format=str(container.format.name) if container.format else "unknown",
            codec=cc.name or "unknown",
            pixel_format=cc.pix_fmt or "unknown",
            width=int(cc.width or 0),
            height=int(cc.height or 0),
            avg_fps=avg_fps,
            duration_s=duration_s,
            frame_count=frame_count,
            frame_count_source=frame_source,
            bit_rate=int(cc.bit_rate or container.bit_rate or 0) or None,
            color_space=_enum_or_str(getattr(cc, "colorspace", None)),
            color_range=_enum_or_str(getattr(cc, "color_range", None)),
            video_stream_count=len(video_streams),
            audio_streams=audio_infos,
            subtitle_stream_count=len(container.streams.subtitles),
        )


# ---------------------------------------------------------------------------
# 2. Image / Depth Probe (lazy Pillow header + depth value-range sample)
# ---------------------------------------------------------------------------


def probe_image_fast(path: Path, rel_path: str, size_bytes: int) -> ImageFileInfo:
    """Read image header metadata via Pillow; sample depth stats for depth-like images."""
    with Image.open(path) as img:
        fmt = str(img.format or path.suffix.lstrip(".").upper() or "unknown")
        width, height = img.size
        mode = str(img.mode)
        channels = len(img.getbands())

        exif_keys: list[str] = []
        with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
            exif = img.getexif()
            if exif:
                exif_keys = [str(ExifTags.TAGS.get(tid, tid)) for tid in list(exif.keys())[:20]]

        info_keys = sorted(
            str(k) for k, v in (img.info or {}).items() if k != "exif" and not isinstance(v, (bytes, bytearray))
        )[:15]

        is_depth = mode in _DEPTH_MODES or (channels == 1 and "depth" in rel_path.lower())
        depth_dtype: str | None = None
        depth_min = depth_max = depth_nz = None
        if is_depth and width * height <= 16_000_000:
            arr = np.asarray(img)
            depth_dtype = str(arr.dtype)
            finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr.ravel()
            if finite.size > 0:
                depth_min = round(float(np.min(finite)), 4)
                depth_max = round(float(np.max(finite)), 4)
                depth_nz = round(float(np.mean(finite != 0)), 4)

        return ImageFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format=fmt,
            width=int(width),
            height=int(height),
            mode=mode,
            channels=channels,
            bit_depth=_PIL_MODE_BIT_DEPTH.get(mode),
            is_depth_suspected=is_depth,
            depth_dtype=depth_dtype,
            depth_min=depth_min,
            depth_max=depth_max,
            depth_nonzero_ratio=depth_nz,
            exif_keys=exif_keys,
            info_keys=info_keys,
        )


# ---------------------------------------------------------------------------
# 3. Tabular Probe (Parquet footer / CSV-TSV logical records / Excel read_only)
# ---------------------------------------------------------------------------


def _infer_scalar_type(values: list[str]) -> str:
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "null"
    if {v.lower() for v in non_empty} <= {"true", "false"}:
        return "bool"
    all_int = True
    for v in non_empty:
        if all_int:
            try:
                int(v)
            except ValueError:
                all_int = False
        try:
            if not math.isfinite(float(v)):
                return "string"
        except ValueError:
            return "string"
    return "int" if all_int else "float"


def _is_blank_csv_row(row: list[str]) -> bool:
    """Distinguish physical blank/whitespace lines from valid empty-field rows like `,` or `\"\"`."""
    if not row:
        return True
    return len(row) == 1 and row[0] != "" and not row[0].strip()


def _trim_to_last_complete_csv_record(text: str) -> tuple[str, bool]:
    """Trim text to the last newline outside double quotes so multiline fields aren't split."""
    in_quotes = False
    last_nl = -1
    i = 0
    n = len(text)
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


def _probe_parquet_fast(path: Path, rel_path: str, size_bytes: int) -> TabularFileInfo:
    pf = pq.ParquetFile(path)
    meta, schema = pf.metadata, pf.schema_arrow
    columns = [ColumnInfo(name=f.name, dtype=str(f.type)) for f in schema]
    compression = (
        str(meta.row_group(0).column(0).compression) if (meta.num_row_groups > 0 and meta.num_columns > 0) else None
    )
    meta_keys = sorted(k.decode("utf-8", errors="replace") for k in schema.metadata) if schema.metadata else []
    sample_rows: list[dict[str, str]] = []
    if meta.num_row_groups > 0 and meta.num_rows > 0:
        batch = next(pf.iter_batches(batch_size=_SAMPLE_ROWS), None)
        if batch is not None:
            sample_rows = [
                {k: _truncate(str(v), 60) for k, v in row.items()} for row in batch.to_pylist()[:_SAMPLE_ROWS]
            ]

    return TabularFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="parquet",
        row_count=int(meta.num_rows),
        row_groups=int(meta.num_row_groups),
        compression=compression,
        column_count=len(columns),
        columns=columns,
        schema_metadata_keys=meta_keys,
        sample_rows=sample_rows,
    )


def _sniff_csv_delimiter(sample_text: str, is_tsv: bool) -> str:
    if is_tsv:
        return "\t"
    try:
        return csv.Sniffer().sniff(sample_text[:16384], delimiters=",\t;|").delimiter
    except csv.Error:
        first_line = sample_text.splitlines()[0] if sample_text else ""
        return "," if "," in first_line else ("\t" if "\t" in first_line else ",")


def _headers_are_pure_timestamps(col_names: list[str]) -> bool:
    if not col_names or len(col_names) > 4:
        return False
    ts_cols = 0
    for col in col_names:
        c = col.strip()
        if not c:
            return False
        if _TS_COL_RE.search(c) or _TS_EYE_COL_RE.search(c):
            ts_cols += 1
        elif not _INDEX_COL_RE.match(c):
            return False
    return ts_cols >= 1


def _build_ts_summary(
    rel_path: str,
    size_bytes: int,
    stream_values: dict[str, list[float]],
    stream_hints: dict[str, str | None],
    *,
    truncated: bool,
) -> tuple[TimestampSummaryInfo | None, str | None]:
    streams: list[TimestampStreamBrief] = []
    for label, values in stream_values.items():
        if not values:
            continue
        raw_hint = stream_hints.get(label)
        if raw_hint is not None and not isinstance(raw_hint, str):
            return None, f"时间戳单位字段类型非法 ({type(raw_hint).__name__})，已回退通用探测"
        try:
            rep, _, _ = _analyze_stream(
                label=label,
                values=values,
                source="external_file",
                source_path=rel_path,
                unit_hint=raw_hint,
                unit_confidence_override=None,
                jump_multiplier=1.5,
                video_frame_count=None,
            )
        except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
            return None, f"时间戳流 '{label}' 分析失败（已回退通用探测）: {exc}"
        streams.append(
            TimestampStreamBrief(
                label=label,
                count=rep.count,
                count_estimated=truncated,
                unit=rep.unit,
                unit_confidence=rep.unit_confidence,
                header=raw_hint,
                start_raw=rep.start_raw if _is_finite_number(rep.start_raw) else None,
                end_raw=rep.end_raw if _is_finite_number(rep.end_raw) else None,
                duration_s=rep.duration_s if _is_finite_number(rep.duration_s) else None,
                effective_fps=rep.effective_fps if _is_finite_number(rep.effective_fps) else None,
            )
        )
    if not streams:
        return None, None
    return TimestampSummaryInfo(
        relative_path=rel_path, size_bytes=size_bytes, truncated=truncated, streams=streams
    ), None


def _extract_ts_from_csv_rows(
    header: list[str],
    rows: list[list[str]],
    rel_path: str,
    size_bytes: int,
    *,
    truncated: bool,
) -> TimestampSummaryInfo | None:
    if not header or not rows or not _headers_are_pure_timestamps(header):
        return None
    ts_cols: list[tuple[int, str]] = [
        (i, c.strip())
        for i, c in enumerate(header)
        if _TS_COL_RE.search(c.strip()) or _TS_EYE_COL_RE.search(c.strip())
    ]
    if not ts_cols:
        return None
    mapped_cols: list[tuple[int, str, str]] = (
        [(ts_cols[0][0], "shared", ts_cols[0][1])]
        if len(ts_cols) == 1
        else [
            (
                i,
                "left" if ("left" in name.lower() or "cam0" in name.lower()) else ("right" if ("right" in name.lower() or "cam1" in name.lower()) else name),
                name,
            )
            for i, name in ts_cols
        ]
    )
    stream_values: dict[str, list[float]] = {lb: [] for _, lb, _ in mapped_cols}
    stream_hints: dict[str, str | None] = {lb: cname for _, lb, cname in mapped_cols}
    for row in rows:
        for idx, lb, _ in mapped_cols:
            if idx < len(row):
                raw = row[idx].strip()
                if not raw:
                    continue
                try:
                    val = float(raw)
                except ValueError:
                    return None
                if not math.isfinite(val):
                    return None
                stream_values[lb].append(val)
    if not any(stream_values.values()):
        return None
    info, _ = _build_ts_summary(rel_path, size_bytes, stream_values, stream_hints, truncated=truncated)
    return info


def _probe_csv_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    ts_csv_cache: dict[str, TimestampSummaryInfo] | None = None,
) -> TabularFileInfo:
    fmt = "tsv" if path.suffix.lower() == ".tsv" else "csv"
    parsed_rows: list[list[str]] = []
    ts_capture_rows: list[list[str]] | None = None
    ts_capture_truncated = False
    total_non_empty = 0
    estimated = False

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        head = f.read(min(size_bytes, _CSV_SAMPLE_READ_BYTES) if size_bytes > 0 else 0)
        if not head.strip():
            return TabularFileInfo(relative_path=rel_path, size_bytes=size_bytes, format=fmt, row_count=0)
        delimiter = _sniff_csv_delimiter(head, fmt == "tsv")

        if size_bytes <= _CSV_EXACT_COUNT_MAX_BYTES:
            f.seek(0)
            for row in csv.reader(f, delimiter=delimiter):
                if _is_blank_csv_row(row):
                    continue
                total_non_empty += 1
                if len(parsed_rows) < 50:
                    parsed_rows.append(row)
                    if (
                        len(parsed_rows) == 1
                        and ts_csv_cache is not None
                        and _headers_are_pure_timestamps(row)
                    ):
                        ts_capture_rows = []
                elif ts_capture_rows is not None:
                    if len(ts_capture_rows) < 10_000:
                        ts_capture_rows.append(row)
                    else:
                        ts_capture_truncated = True
        else:
            estimated = True
            bounded, ts_capture_truncated = _trim_to_last_complete_csv_record(head)
            sample_bytes = max(1, len(bounded.encode("utf-8", errors="ignore")))
            sample_records = 0
            for row in csv.reader(io.StringIO(bounded, newline=""), delimiter=delimiter):
                if _is_blank_csv_row(row):
                    continue
                sample_records += 1
                if len(parsed_rows) < 50:
                    parsed_rows.append(row)
                    if (
                        len(parsed_rows) == 1
                        and ts_csv_cache is not None
                        and _headers_are_pure_timestamps(row)
                    ):
                        ts_capture_rows = []
                elif ts_capture_rows is not None and len(ts_capture_rows) < 10_000:
                    ts_capture_rows.append(row)
            if sample_records > 0:
                total_non_empty = max(sample_records, round(size_bytes / (sample_bytes / sample_records)))

    if not parsed_rows:
        return TabularFileInfo(relative_path=rel_path, size_bytes=size_bytes, format=fmt, row_count=0, delimiter=delimiter)

    first_row = parsed_rows[0]
    first_all_str = all(_infer_scalar_type([tok]) == "string" for tok in first_row)
    has_header = bool(
        first_all_str
        and (
            len(parsed_rows) == 1
            or any(_infer_scalar_type([tok]) in {"int", "float", "bool"} for tok in parsed_rows[1])
            or len(set(first_row)) == len(first_row)
        )
    )
    data_rows = parsed_rows[1:] if has_header else parsed_rows
    col_names = (
        [c.strip() or f"col_{i}" for i, c in enumerate(first_row)]
        if has_header
        else [f"col_{i}" for i in range(len(first_row))]
    )
    columns = [
        ColumnInfo(name=n, dtype=_infer_scalar_type([r[i] for r in data_rows if i < len(r)]))
        for i, n in enumerate(col_names)
    ]
    sample_rows = [
        {col_names[i]: _truncate(row[i], 60) for i in range(min(len(col_names), len(row)))}
        for row in data_rows[:_SAMPLE_ROWS]
    ]

    if ts_csv_cache is not None and has_header and ts_capture_rows is not None:
        all_ts_rows = [*data_rows, *ts_capture_rows]
        ts_info = _extract_ts_from_csv_rows(
            col_names,
            all_ts_rows,
            rel_path,
            size_bytes,
            truncated=estimated or ts_capture_truncated,
        )
        if ts_info is not None:
            ts_csv_cache[rel_path] = ts_info

    return TabularFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format=fmt,
        row_count=max(0, total_non_empty - int(has_header)),
        row_count_estimated=estimated,
        delimiter=delimiter,
        has_header=has_header,
        column_count=len(columns),
        columns=columns,
        sample_rows=sample_rows,
    )


def _probe_excel_fast(path: Path, rel_path: str, size_bytes: int) -> TabularFileInfo:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheets: list[SheetInfo] = []
        primary_cols: list[ColumnInfo] = []
        primary_samples: list[dict[str, str]] = []
        total_rows = 0

        for s_idx, name in enumerate(wb.sheetnames):
            ws = wb[name]
            rows_iter = list(ws.iter_rows(max_row=_SAMPLE_ROWS + 1, values_only=True))
            max_row = int(ws.max_row) if ws.max_row is not None else len(rows_iter)
            max_col = int(ws.max_column) if ws.max_column is not None else (len(rows_iter[0]) if rows_iter else 0)
            header = [str(c) if c is not None else f"col_{i}" for i, c in enumerate(rows_iter[0])] if rows_iter else []
            sample_vals = [[_truncate("" if cell is None else str(cell), 60) for cell in r] for r in rows_iter[1 : _SAMPLE_ROWS + 1]]
            sheets.append(SheetInfo(name=name, rows=max_row, cols=max_col, columns=header, sample_rows=sample_vals))
            total_rows += max(0, max_row - int(bool(header)))
            if s_idx == 0:
                primary_cols = [
                    ColumnInfo(name=cname, dtype=_infer_scalar_type([r[ci] for r in sample_vals if ci < len(r)]))
                    for ci, cname in enumerate(header)
                ]
                primary_samples = [{header[i]: r[i] for i in range(min(len(header), len(r)))} for r in sample_vals]

        return TabularFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format="excel",
            row_count=total_rows,
            column_count=len(primary_cols),
            columns=primary_cols,
            sample_rows=primary_samples,
            sheets=sheets,
        )
    finally:
        wb.close()


def probe_tabular_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    ts_csv_cache: dict[str, TimestampSummaryInfo] | None = None,
) -> TabularFileInfo:
    ext = path.suffix.lower()
    if ext in {".parquet", ".pq"}:
        return _probe_parquet_fast(path, rel_path, size_bytes)
    if ext in {".xlsx", ".xlsm"}:
        return _probe_excel_fast(path, rel_path, size_bytes)
    return _probe_csv_fast(path, rel_path, size_bytes, ts_csv_cache=ts_csv_cache)


# ---------------------------------------------------------------------------
# 4. Structured Probe (JSON / JSONL / YAML / XML)
# ---------------------------------------------------------------------------


def _type_label(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        if not val:
            return "list[empty]"
        elem_types = sorted({_type_label(v) for v in val[:10]})
        return f"list[{'|'.join(elem_types[:3])}](len={len(val)})"
    if isinstance(val, dict):
        return f"object(keys={len(val)})"
    return type(val).__name__


def _collect_schema_nodes(
    obj: Any, prefix: str = "", depth: int = 0, max_depth: int = 4, max_nodes: int = 60, out: list[KeyTypeNode] | None = None
) -> list[KeyTypeNode]:
    if out is None:
        out = []
    if len(out) >= max_nodes or depth > max_depth:
        return out
    if isinstance(obj, dict):
        for key, val in obj.items():
            if len(out) >= max_nodes:
                break
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(val, dict):
                out.append(KeyTypeNode(path=path, value_type=f"object({len(val)} keys)"))
                if depth < max_depth:
                    _collect_schema_nodes(val, path, depth + 1, max_depth, max_nodes, out)
            elif isinstance(val, list):
                out.append(KeyTypeNode(path=path, value_type=_type_label(val)))
                if val and isinstance(val[0], dict) and depth < max_depth:
                    _collect_schema_nodes(val[0], f"{path}[]", depth + 1, max_depth, max_nodes, out)
            else:
                summary = _truncate(repr(val), 60) if isinstance(val, (str, int, float, bool)) else None
                out.append(KeyTypeNode(path=path, value_type=_type_label(val), summary=summary))
    elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
        _collect_schema_nodes(obj[0], f"{prefix}[]" if prefix else "[]", depth + 1, max_depth, max_nodes, out)
    return out


def _summarize_structured_obj(
    obj: Any, rel_path: str, size_bytes: int, fmt: str, *, collect_details: bool, json_preview: bool
) -> StructuredFileInfo:
    root_type = "object" if isinstance(obj, dict) else ("array" if isinstance(obj, list) else _type_label(obj))
    top_keys = [str(k) for k in obj][:40] if isinstance(obj, dict) else []
    record_count = len(obj) if isinstance(obj, list) else None
    nodes = _collect_schema_nodes(obj) if collect_details else []
    previews: list[str] = []
    if collect_details and obj is not None:
        if json_preview:
            items = obj[:2] if isinstance(obj, list) else [obj]
            previews = [_truncate(json.dumps(it, ensure_ascii=False, default=str), 140) for it in items]
        else:
            previews = [_truncate(str(obj), 140)]
    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format=fmt,  # type: ignore[arg-type]
        root_type=root_type,
        record_count=record_count,
        top_keys=top_keys,
        schema_nodes=nodes,
        sample_previews=previews,
    )


def _probe_json_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    collect_details: bool = True,
    parsed_cache: dict[str, Any] | None = None,
    max_total_bytes: int | None = None,
) -> StructuredFileInfo:
    if max_total_bytes is not None and max_total_bytes <= 0:
        return StructuredFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="json", root_type="unknown", truncated_large_file=True,
        )
    if size_bytes > STRUCTURED_FULL_PARSE_MAX_BYTES or (
        max_total_bytes is not None and size_bytes > max_total_bytes
    ):
        limit = min(4096, max_total_bytes) if max_total_bytes is not None else 4096
        with path.open("rb") as f:
            head = f.read(limit).lstrip()
        root_type = "object" if head.startswith(b"{") else ("array" if head.startswith(b"[") else "unknown")
        preview = _truncate(head.decode("utf-8", errors="replace"), 140)
        return StructuredFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="json", root_type=root_type,
            sample_previews=[preview] if (collect_details and preview) else [], truncated_large_file=True,
        )
    raw = path.read_bytes()
    try:
        obj = orjson.loads(raw)
    except orjson.JSONDecodeError:
        obj = json.loads(raw.decode("utf-8"))
    if parsed_cache is not None and (rel_path == "meta/info.json" or rel_path.endswith("/meta/info.json")):
        parsed_cache[rel_path] = obj
    return _summarize_structured_obj(obj, rel_path, size_bytes, "json", collect_details=collect_details, json_preview=True)


def _probe_jsonl_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    collect_details: bool = True,
    max_total_bytes: int | None = None,
) -> StructuredFileInfo:
    budget = MAX_FILE_PROBE_BYTES if max_total_bytes is None else max(0, max_total_bytes)
    if budget <= 0:
        return StructuredFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="jsonl", root_type="unknown", truncated_large_file=True,
        )
    lines, consumed, reached_eof, had_truncation = _read_bounded_lines(
        path, max_total_bytes=budget, max_lines=2000
    )
    key_types: dict[str, set[str]] = {}
    previews: list[str] = []
    root_types: Counter[str] = Counter()
    non_empty = parsed_samples = 0

    for raw_line, is_trunc in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        non_empty += 1
        if parsed_samples >= 50:
            continue
        parsed_samples += 1
        if is_trunc:
            root_types["object" if stripped.startswith(b"{") else ("array" if stripped.startswith(b"[") else "truncated_line")] += 1
        else:
            obj = orjson.loads(stripped)
            if isinstance(obj, dict):
                root_types["object"] += 1
                for k, v in obj.items():
                    key_types.setdefault(str(k), set()).add(_type_label(v))
            else:
                root_types[_type_label(obj)] += 1
        if collect_details and len(previews) < 2:
            previews.append(_truncate(stripped.decode("utf-8", errors="replace"), 140))

    total_lines, estimated = _estimate_line_count(non_empty, consumed, size_bytes, reached_eof, had_truncation)
    nodes = [KeyTypeNode(path=k, value_type="|".join(sorted(ts)[:3])) for k, ts in list(key_types.items())[:60]] if collect_details else []
    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="jsonl",
        root_type=root_types.most_common(1)[0][0] if root_types else "empty",
        record_count=total_lines,
        record_count_estimated=estimated,
        top_keys=list(key_types)[:40],
        schema_nodes=nodes,
        sample_previews=previews,
        truncated_large_file=had_truncation,
    )


def _probe_yaml_fast(path: Path, rel_path: str, size_bytes: int, *, collect_details: bool = True) -> StructuredFileInfo:
    if size_bytes > STRUCTURED_FULL_PARSE_MAX_BYTES:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            preview = _truncate(f.read(2048), 140)
        return StructuredFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="yaml", root_type="large_yaml",
            sample_previews=[preview] if (collect_details and preview) else [], truncated_large_file=True,
        )
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("%YAML:"):
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("%")]
        return StructuredFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="yaml", root_type="opencv_yaml",
            record_count=len(lines), sample_previews=[_truncate(" | ".join(lines[:3]), 140)] if (collect_details and lines) else [],
        )
    return _summarize_structured_obj(yaml.safe_load(text), rel_path, size_bytes, "yaml", collect_details=collect_details, json_preview=False)


def _probe_xml_fast(path: Path, rel_path: str, size_bytes: int) -> StructuredFileInfo:
    root_tag: str | None = None
    root_attrs: dict[str, str] = {}
    child_tags: Counter[str] = Counter()
    depth = seen = 0
    truncated = False

    with path.open("rb") as f:
        for event, elem in ET.iterparse(f, events=("start", "end")):
            if event == "start":
                if depth == 0:
                    root_tag = elem.tag
                    root_attrs = {str(k): _truncate(str(v), 60) for k, v in elem.attrib.items()}
                elif depth == 1:
                    child_tags[elem.tag] += 1
                depth += 1
                seen += 1
            else:
                depth -= 1
                if depth >= 1:
                    elem.clear()
                if seen >= 5000:
                    truncated = True
                    break

    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="xml",
        root_type=f"xml<{root_tag or 'unknown'}>",
        top_keys=list(child_tags)[:40],
        xml_root_tag=root_tag,
        xml_root_attrs=root_attrs,
        xml_child_tags=dict(child_tags.most_common(20)),
        truncated_large_file=truncated,
    )


def probe_structured_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    collect_details: bool = True,
    parsed_cache: dict[str, Any] | None = None,
    max_total_bytes: int | None = None,
) -> StructuredFileInfo:
    ext = path.suffix.lower()
    if ext == ".json":
        return _probe_json_fast(
            path, rel_path, size_bytes, collect_details=collect_details,
            parsed_cache=parsed_cache, max_total_bytes=max_total_bytes,
        )
    if ext in {".jsonl", ".ndjson"}:
        return _probe_jsonl_fast(
            path, rel_path, size_bytes, collect_details=collect_details, max_total_bytes=max_total_bytes
        )
    if ext in {".yaml", ".yml"}:
        return _probe_yaml_fast(path, rel_path, size_bytes, collect_details=collect_details)
    return _probe_xml_fast(path, rel_path, size_bytes)


# ---------------------------------------------------------------------------
# 5. NumPy Probe (header + payload-length integrity check; allow_pickle=False)
# ---------------------------------------------------------------------------


def _read_npy_header_and_validate(
    stream: Any, available_bytes: int | None
) -> tuple[list[int], np.dtype[Any], bool]:
    ver = np_format.read_magic(stream)
    reader = np_format.read_array_header_1_0 if ver == (1, 0) else (
        np_format.read_array_header_2_0 if ver == (2, 0) else lambda s: np_format._read_array_header(s, ver)
    )
    shape, fortran_order, dtype = reader(stream)
    dims: list[int] = []
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) < 0:
            raise ValueError(f"NumPy shape 包含非法维度: {shape!r}")
        dims.append(int(d))

    np_dtype = np.dtype(dtype)
    if available_bytes is not None and not np_dtype.hasobject and np_dtype.itemsize > 0:
        data_offset = int(stream.tell())
        # Arbitrary-precision Python ints prevent overflow on malformed shapes.
        expected_payload = math.prod(dims) * int(np_dtype.itemsize)
        actual_payload = available_bytes - data_offset
        if actual_payload < expected_payload:
            raise ValueError(
                f"NumPy 数据区截断: 实际 {actual_payload} 字节 < 预期 {expected_payload} 字节"
            )
    return dims, np_dtype, bool(fortran_order)


def _numeric_array_stats(arr: np.ndarray) -> tuple[float | None, float | None, float | None, int | None]:
    if arr.size == 0 or not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        return None, None, None, None
    if np.issubdtype(arr.dtype, np.floating):
        nan_c = int(np.isnan(arr).sum())
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return None, None, None, nan_c
        return round(float(np.min(finite)), 6), round(float(np.max(finite)), 6), round(float(np.mean(finite)), 6), nan_c
    return round(float(np.min(arr)), 6), round(float(np.max(arr)), 6), round(float(np.mean(arr)), 6), 0


def _build_numpy_array_info(
    name: str, shape: list[int], dtype: str, fortran: bool, nbytes: int, arr: np.ndarray | None
) -> NumpyArrayInfo:
    min_v, max_v, mean_v, nan_c = _numeric_array_stats(arr) if arr is not None else (None, None, None, None)
    return NumpyArrayInfo(
        name=name, shape=shape, dtype=dtype, fortran_order=fortran, uncompressed_bytes=nbytes,
        min_val=min_v, max_val=max_v, mean_val=mean_v, nan_count=nan_c,
    )


def probe_numpy_fast(
    path: Path, rel_path: str, size_bytes: int, *, collect_details: bool = True
) -> NumpyFileInfo:
    if path.suffix.lower() == ".npy":
        with path.open("rb") as f:
            shape, np_dtype, fortran = _read_npy_header_and_validate(f, size_bytes)
            arr = None
            if collect_details and not np_dtype.hasobject and size_bytes <= _NUMPY_STATS_MAX_BYTES:
                f.seek(0)
                arr = np_format.read_array(f, allow_pickle=False)
        return NumpyFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="npy",
            arrays=[_build_numpy_array_info(path.stem, shape, str(np_dtype), fortran, size_bytes, arr)],
        )

    arrays: list[NumpyArrayInfo] = []
    with zipfile.ZipFile(path, "r") as zf:
        infos = [zi for zi in zf.infolist() if zi.filename.endswith(".npy")]
        compute_stats = collect_details and len(infos) <= 20
        for zi in infos:
            member_size = int(zi.file_size)
            with zf.open(zi, "r") as member:
                shape, np_dtype, fortran = _read_npy_header_and_validate(member, member_size)
                arr = None
                if compute_stats and not np_dtype.hasobject and member_size <= _NPZ_MEMBER_STATS_MAX_BYTES:
                    member.seek(0)
                    arr = np_format.read_array(member, allow_pickle=False)
            arrays.append(_build_numpy_array_info(zi.filename[:-4], shape, str(np_dtype), fortran, member_size, arr))
    return NumpyFileInfo(relative_path=rel_path, size_bytes=size_bytes, format="npz", arrays=arrays)


# ---------------------------------------------------------------------------
# 6. Calibration & Bounded Timestamps Specialization
# ---------------------------------------------------------------------------


def probe_calibration_fast(path: Path, rel_path: str, size_bytes: int) -> CalibrationSummaryInfo | None:
    cal, _ = inspect_calibration(path, AuditConfig())
    if cal is None:
        return None

    def _to_cam(cam: Any) -> CameraCalibrationSummary | None:
        if cam is None:
            return None
        return CameraCalibrationSummary(
            name=cam.name, width=cam.width, height=cam.height,
            camera_model=cam.camera_model, distortion_model=cam.distortion_model,
            fx=round(float(cam.K[0][0]), 4), fy=round(float(cam.K[1][1]), 4),
            cx=round(float(cam.K[0][2]), 4), cy=round(float(cam.K[1][2]), 4),
            D=[round(float(x), 6) for x in cam.D],
            intrinsics_param_count=cam.intrinsics_param_count,
            distortion_param_count=cam.distortion_param_count,
            extra_params=cam.extra_params,
        )

    return CalibrationSummaryInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format_detected=cal.format_detected,
        camera_model=cal.camera_model,
        distortion_model=cal.distortion_model,
        left=_to_cam(cal.left),
        right=_to_cam(cal.right),
        baseline_m=round(cal.baseline_m, 5) if cal.baseline_m is not None else None,
        raw_translation_norm=round(cal.raw_translation_norm, 5) if cal.raw_translation_norm is not None else None,
        translation_unit=cal.translation_unit_assumed,
        extrinsics_convention=cal.extrinsics_convention,
        R=[[round(float(x), 6) for x in row] for row in cal.R] if cal.R else None,
        t=[round(float(x), 6) for x in cal.t] if cal.t else None,
        rectifiable=cal.rectifiable,
        rectify_backend=cal.rectify_backend,
    )


def tabular_is_pure_timestamps(info: TabularFileInfo) -> bool:
    return (
        info.format in {"csv", "tsv"}
        and bool(info.has_header)
        and _headers_are_pure_timestamps([c.name for c in info.columns])
        and any(c.dtype in {"int", "float"} for c in info.columns)
    )


def _probe_ts_csv_bounded(
    path: Path, rel_path: str, size_bytes: int, max_total_bytes: int
) -> tuple[TimestampSummaryInfo | None, str | None, int]:
    lines, consumed, reached_eof, had_truncation = _read_bounded_lines(
        path, max_total_bytes=max_total_bytes, max_lines=10_000
    )
    truncated = not (reached_eof and not had_truncation)
    decoded: list[str] = []
    for idx, (raw_ln, is_trunc) in enumerate(lines):
        if is_trunc:
            truncated = True
            continue
        text = raw_ln.decode("utf-8-sig" if idx == 0 else "utf-8", errors="replace").strip()
        if text and not text.startswith("#"):
            decoded.append(text)
    if not decoded:
        return None, None, consumed

    delim = _sniff_csv_delimiter("\n".join(decoded[:10]), path.suffix.lower() == ".tsv")
    rows = [r for r in csv.reader(io.StringIO("\n".join(decoded), newline=""), delimiter=delim) if r]
    if not rows or not rows[0] or len(rows[0]) > 4:
        return None, None, consumed

    first = [c.strip() for c in rows[0]]
    all_num_first = all(_infer_scalar_type([tok]) in {"int", "float"} for tok in first)
    if all_num_first:
        if len(first) > 2:
            return None, None, consumed
        labels = ["shared"] if len(first) == 1 else ["left", "right"]
        stream_values: dict[str, list[float]] = {lb: [] for lb in labels}
        stream_hints: dict[str, str | None] = dict.fromkeys(labels)
        for row in rows:
            if len(row) != len(labels):
                return None, None, consumed
            for i, lb in enumerate(labels):
                try:
                    val = float(row[i].strip())
                except ValueError:
                    return None, "时间戳 CSV 包含非数值元素，已回退通用探测", consumed
                if not math.isfinite(val):
                    return None, "时间戳 CSV 包含 NaN/Inf 元素，已回退通用探测", consumed
                stream_values[lb].append(val)
        info, err = _build_ts_summary(rel_path, size_bytes, stream_values, stream_hints, truncated=truncated)
        return info, err, consumed

    if not _headers_are_pure_timestamps(first):
        return None, None, consumed
    info = _extract_ts_from_csv_rows(first, rows[1:], rel_path, size_bytes, truncated=truncated)
    return info, None, consumed


def _probe_ts_txt_bounded(
    path: Path, rel_path: str, size_bytes: int, max_total_bytes: int
) -> tuple[TimestampSummaryInfo | None, str | None, int]:
    lines, consumed, reached_eof, had_truncation = _read_bounded_lines(
        path, max_total_bytes=max_total_bytes, max_lines=10_000
    )
    truncated = not (reached_eof and not had_truncation)
    vals_single: list[float] = []
    vals_pair: tuple[list[float], list[float]] = ([], [])
    mode: int | None = None

    for raw_ln, is_trunc in lines:
        if is_trunc:
            truncated = True
            continue
        text = raw_ln.decode("utf-8-sig", errors="replace").strip()
        if not text or text.startswith("#"):
            continue
        parts = [p for p in re.split(r"[\s,;]+", text) if p]
        if len(parts) not in {1, 2}:
            return None, None, consumed
        if mode is None:
            mode = len(parts)
        elif mode != len(parts):
            return None, None, consumed
        nums: list[float] = []
        for p in parts:
            try:
                v = float(p)
            except ValueError:
                return None, None, consumed
            if not math.isfinite(v):
                return None, "时间戳文本包含 NaN/Inf 元素，已回退通用探测", consumed
            nums.append(v)
        if mode == 1:
            vals_single.append(nums[0])
        else:
            vals_pair[0].append(nums[0])
            vals_pair[1].append(nums[1])

    if mode == 1 and vals_single:
        info, err = _build_ts_summary(rel_path, size_bytes, {"shared": vals_single}, {"shared": None}, truncated=truncated)
        return info, err, consumed
    if mode == 2 and vals_pair[0]:
        info, err = _build_ts_summary(
            rel_path, size_bytes,
            {"left": vals_pair[0], "right": vals_pair[1]},
            {"left": None, "right": None},
            truncated=truncated,
        )
        return info, err, consumed
    return None, None, consumed


def _probe_ts_json_bounded(
    path: Path, rel_path: str, size_bytes: int, max_total_bytes: int
) -> tuple[TimestampSummaryInfo | None, str | None, int]:
    if max_total_bytes <= 0:
        return None, None, 0
    with path.open("rb") as f:
        raw = f.read(min(size_bytes, max_total_bytes))
    consumed = len(raw)

    if size_bytes > max_total_bytes:
        # Bounded prefix extraction for large JSON timestamp arrays (never misreport truncation as corrupt)
        text = raw.decode("utf-8", errors="ignore")
        unit_hint: str | None = None
        um = _JSON_UNIT_RE.search(text)
        if um:
            if um.group(2) is None:
                return None, "时间戳单位字段类型非法，已回退通用探测", consumed
            unit_hint = um.group(2)

        stripped = text.lstrip()
        m_arr = _JSON_TS_ARRAY_RE.search(text)
        if m_arr:
            raw_lbl = m_arr.group(1)
            label = "shared" if raw_lbl == "timestamps" else raw_lbl
            arr_slice = text[m_arr.end() :]
        elif stripped.startswith("["):
            label = "shared"
            arr_slice = stripped[1:]
        else:
            return None, None, consumed

        bracket_end = arr_slice.find("]")
        if bracket_end >= 0:
            arr_slice = arr_slice[:bracket_end]
        elif "," in arr_slice:
            arr_slice = arr_slice[: arr_slice.rfind(",")]
        values = [float(x) for x in _JSON_NUM_RE.findall(arr_slice)[:10_000]]
        values = [v for v in values if math.isfinite(v)]
        if not values:
            return None, None, consumed
        info, err = _build_ts_summary(rel_path, size_bytes, {label: values}, {label: unit_hint}, truncated=True)
        return info, err, consumed

    try:
        try:
            obj = orjson.loads(raw)
        except orjson.JSONDecodeError:
            obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, orjson.JSONDecodeError, json.JSONDecodeError) as exc:
        return None, f"时间戳文件解析失败（已回退通用探测）: {exc}", consumed

    parsed: dict[str, Any] = {}
    hints: dict[str, Any] = {}
    if isinstance(obj, list):
        parsed["shared"] = obj
        hints["shared"] = None
    elif isinstance(obj, dict):
        unit = obj.get("unit")
        if unit is not None and not isinstance(unit, str):
            return None, f"时间戳单位字段类型非法 ({type(unit).__name__})，已回退通用探测", consumed
        if "timestamps" in obj:
            parsed["shared"] = obj["timestamps"]
            hints["shared"] = unit
        else:
            for k, v in obj.items():
                if k == "unit":
                    continue
                if isinstance(v, list):
                    parsed[str(k)] = v
                    hints[str(k)] = unit
    else:
        return None, "时间戳 JSON 顶层结构非法，已回退通用探测", consumed

    if not parsed:
        return None, None, consumed

    stream_values: dict[str, list[float]] = {}
    for label, values in parsed.items():
        if not isinstance(values, list) or not values:
            return None, f"时间戳流 '{label}' 为空或结构非法，已回退通用探测", consumed
        if not all(_is_finite_number(v) for v in values):
            return None, f"时间戳流 '{label}' 包含非数值或 NaN/Inf 元素，已回退通用探测", consumed
        stream_values[label] = [float(v) for v in values]

    info, err = _build_ts_summary(rel_path, size_bytes, stream_values, hints, truncated=False)
    return info, err, consumed


def _probe_ts_jsonl_bounded(
    path: Path, rel_path: str, size_bytes: int, max_total_bytes: int
) -> tuple[TimestampSummaryInfo | None, str | None, int]:
    lines, consumed, reached_eof, had_truncation = _read_bounded_lines(
        path, max_total_bytes=max_total_bytes, max_lines=5000
    )
    truncated = not (reached_eof and not had_truncation)
    streams: dict[str, list[float]] = defaultdict(list)

    for raw_ln, is_trunc in lines:
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if is_trunc:
            truncated = True
            text = stripped.decode("utf-8", errors="ignore")
            m = _JSONL_TS_KV_RE.search(text)
            if m:
                val = float(m.group(2))
                if math.isfinite(val):
                    streams[m.group(1)].append(val)
            continue
        try:
            obj = orjson.loads(stripped)
        except orjson.JSONDecodeError:
            return None, None, consumed
        if _is_finite_number(obj):
            streams["timestamps"].append(float(obj))
        elif isinstance(obj, dict):
            ts_found = [k for k in _TS_JSON_KEYS if k in obj]
            if not ts_found:
                return None, None, consumed
            non_meta = [k for k in obj if k not in ts_found and not _INDEX_COL_RE.match(str(k))]
            if len(non_meta) > 2:
                return None, None, consumed
            for k in ts_found:
                v = obj[k]
                if not _is_finite_number(v):
                    return None, f"时间戳字段 '{k}' 包含非数值或 NaN/Inf 元素，已回退通用探测", consumed
                streams[k].append(float(v))
        else:
            return None, None, consumed

    if not streams:
        return None, None, consumed
    hints = {k: k for k in streams}
    info, err = _build_ts_summary(rel_path, size_bytes, dict(streams), hints, truncated=truncated)
    return info, err, consumed


def probe_timestamp_bounded(
    path: Path, rel_path: str, size_bytes: int, *, max_total_bytes: int = MAX_FILE_PROBE_BYTES
) -> tuple[TimestampSummaryInfo | None, str | None, int]:
    """Bounded timestamp probe obeying strict per-line and total byte budgets."""
    if size_bytes == 0 or size_bytes > _TS_MAX_BYTES:
        return None, None, 0
    ext = path.suffix.lower()
    budget = max(0, max_total_bytes)
    if ext in {".csv", ".tsv"}:
        return _probe_ts_csv_bounded(path, rel_path, size_bytes, budget)
    if ext in {".txt", ".log"}:
        return _probe_ts_txt_bounded(path, rel_path, size_bytes, budget)
    if ext == ".json":
        return _probe_ts_json_bounded(path, rel_path, size_bytes, budget)
    if ext in {".jsonl", ".ndjson"}:
        return _probe_ts_jsonl_bounded(path, rel_path, size_bytes, budget)
    return None, None, 0


def probe_timestamp_fast(path: Path, rel_path: str, size_bytes: int) -> tuple[TimestampSummaryInfo | None, str | None]:
    """Public wrapper around bounded timestamp probing (preserves 2-tuple signature)."""
    info, err, _ = probe_timestamp_bounded(path, rel_path, size_bytes)
    return info, err


# ---------------------------------------------------------------------------
# 7. Plain Text Probe (bounded per-line & per-file budget, single open)
# ---------------------------------------------------------------------------


def probe_text_fast(
    path: Path, rel_path: str, size_bytes: int, *, max_total_bytes: int | None = None
) -> TextFileInfo:
    budget = MAX_FILE_PROBE_BYTES if max_total_bytes is None else max(0, max_total_bytes)
    if budget <= 0:
        return TextFileInfo(
            relative_path=rel_path, size_bytes=size_bytes,
            format=path.suffix.lstrip(".").lower() or "txt",
            line_count=None, line_count_estimated=True, non_empty_lines=None, preview_lines=[],
        )
    lines, consumed, reached_eof, had_truncation = _read_bounded_lines(
        path, max_total_bytes=budget, max_lines=10_000
    )
    preview_lines: list[str] = []
    non_empty = 0
    for raw_ln, _ in lines:
        stripped = raw_ln.decode("utf-8", errors="replace").strip()
        if stripped:
            non_empty += 1
            if len(preview_lines) < 3:
                preview_lines.append(_truncate(stripped, 120))
    total_lines, estimated = _estimate_line_count(len(lines), consumed, size_bytes, reached_eof, had_truncation)
    return TextFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format=path.suffix.lstrip(".").lower() or "txt",
        line_count=total_lines,
        line_count_estimated=estimated,
        non_empty_lines=None if estimated else non_empty,
        preview_lines=preview_lines,
    )


# ---------------------------------------------------------------------------
# 8. Intra-Group Consistency Checks
# ---------------------------------------------------------------------------


def _diff_attr[T](items: list[T], key_fn: Callable[[T], str], label: str, limit: int = 4) -> str | None:
    vals = sorted({key_fn(x) for x in items})
    return f"{label}不一致: {', '.join(vals[:limit])}" if len(vals) > 1 else None


def check_video_group_consistency(sampled: list[VideoFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    checks = (
        _diff_attr(sampled, lambda v: f"{v.width}x{v.height}", "分辨率"),
        _diff_attr(sampled, lambda v: v.codec, "视频编码"),
        _diff_attr(sampled, lambda v: v.pixel_format, "像素格式"),
    )
    return [m for m in checks if m]


def check_image_group_consistency(sampled: list[ImageFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    checks = (
        _diff_attr(sampled, lambda i: f"{i.width}x{i.height}", "图像尺寸"),
        _diff_attr(sampled, lambda i: i.mode, "色彩模式/位深"),
    )
    return [m for m in checks if m]


def check_tabular_group_consistency(sampled: list[TabularFileInfo]) -> list[str]:
    if len(sampled) < 2 or len({tuple((c.name, c.dtype) for c in t.columns) for t in sampled}) <= 1:
        return []
    col_counts = sorted({t.column_count for t in sampled})
    return [f"列数不一致: {col_counts}"] if len(col_counts) > 1 else ["列名或列类型 Schema 不一致"]


def check_structured_group_consistency(sampled: list[StructuredFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues = [m for m in (_diff_attr(sampled, lambda s: s.root_type, "根结构类型"),) if m]
    if len({tuple(sorted(s.top_keys)) for s in sampled if s.top_keys}) > 1:
        issues.append("顶层键集合不一致")
    return issues


def check_numpy_group_consistency(sampled: list[NumpyFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    if all(n.format == "npy" and n.arrays for n in sampled):
        checks = (
            _diff_attr(sampled, lambda n: str(n.arrays[0].shape), "数组 shape"),
            _diff_attr(sampled, lambda n: n.arrays[0].dtype, "数组 dtype"),
        )
        return [m for m in checks if m]
    if all(n.format == "npz" for n in sampled):
        key_sets = {tuple(sorted(a.name for a in n.arrays)) for n in sampled}
        issues = ["npz 内部数组键集合不一致"] if len(key_sets) > 1 else []
        by_name: dict[str, list[NumpyArrayInfo]] = defaultdict(list)
        for n in sampled:
            for a in n.arrays:
                by_name[a.name].append(a)
        truncated = False
        for key in sorted(by_name):
            arrs = by_name[key]
            if len(arrs) < 2:
                continue
            for msg in (
                _diff_attr(arrs, lambda a: str(a.shape), f"npz 数组 '{key}' shape"),
                _diff_attr(arrs, lambda a: a.dtype, f"npz 数组 '{key}' dtype"),
            ):
                if msg:
                    if len(issues) >= _MAX_CONSISTENCY_ISSUES:
                        truncated = True
                        break
                    issues.append(msg)
            if truncated:
                break
        if truncated:
            issues.append(f"... 其余差异已截断（仅展示前 {_MAX_CONSISTENCY_ISSUES} 条）")
        return issues
    return []
