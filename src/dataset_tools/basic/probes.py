"""Fast header-only and bounded-sampling probes for each raw data modality."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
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

from dataset_tools.analysis.stereo.calibration import inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.basic.models import (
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
from dataset_tools.common.timestamps import (
    DEFAULT_MAX_LINE_BYTES,
    DEFAULT_MAX_SAMPLE_ROWS,
    DEFAULT_PROBE_BUDGET_BYTES,
    MAX_TIMESTAMP_FILE_BYTES,
    FilePrefix,
    analyze_stream,
    decode_utf8_prefix,
    extract_headered_ts_rows,
    headers_are_pure_timestamps,
    is_finite_number,
    parse_finite_float,
    parse_timestamp_file,
    read_file_prefix,
    sniff_delimiter,
    split_bounded_lines,
    trim_to_last_complete_csv_record,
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
MAX_FILE_PROBE_BYTES = DEFAULT_PROBE_BUDGET_BYTES
_NUMPY_STATS_MAX_BYTES = 10 * 1024 * 1024
_NPZ_MEMBER_STATS_MAX_BYTES = 5 * 1024 * 1024
_SAMPLE_ROWS = 3
_MAX_CONSISTENCY_ISSUES = 10

_PIL_MODE_BIT_DEPTH: dict[str, int] = {
    "1": 1,
    **dict.fromkeys(("L", "P", "RGB", "RGBA", "CMYK", "YCbCr", "LAB", "HSV", "LA", "PA", "RGBX", "RGBa"), 8),
    **dict.fromkeys(("I;16", "I;16L", "I;16B", "I;16N"), 16),
    **dict.fromkeys(("I", "F"), 32),
}
_DEPTH_MODES = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})


def _truncate(text: str, limit: int = 120) -> str:
    clean = text.replace("\n", "\\n").replace("\r", "")
    return clean if len(clean) <= limit else f"{clean[: limit - 1]}…"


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
            relative_path=rel_path, size_bytes=size_bytes, format=fmt,
            width=int(width), height=int(height), mode=mode, channels=channels,
            bit_depth=_PIL_MODE_BIT_DEPTH.get(mode),
            is_depth_suspected=is_depth, depth_dtype=depth_dtype,
            depth_min=depth_min, depth_max=depth_max, depth_nonzero_ratio=depth_nz,
            exif_keys=exif_keys, info_keys=info_keys,
        )


# ---------------------------------------------------------------------------
# 3. Tabular Probe (Parquet footer / CSV-TSV prefix reuse / Excel read_only)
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
        if parse_finite_float(v) is None:
            return "string"
    return "int" if all_int else "float"


def _is_blank_csv_row(row: list[str]) -> bool:
    """Distinguish physical blank/whitespace lines from valid empty-field rows like `,` or `\"\"`."""
    if not row:
        return True
    return len(row) == 1 and row[0] != "" and not row[0].strip()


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
        relative_path=rel_path, size_bytes=size_bytes, format="parquet",
        row_count=int(meta.num_rows), row_groups=int(meta.num_row_groups),
        compression=compression, column_count=len(columns), columns=columns,
        schema_metadata_keys=meta_keys, sample_rows=sample_rows,
    )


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
        try:
            rep, _, _ = analyze_stream(
                label=label, values=values, source="external_file", source_path=rel_path,
                unit_hint=raw_hint, unit_confidence_override=None,
                jump_multiplier=1.5, video_frame_count=None,
            )
        except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
            return None, f"时间戳流 '{label}' 分析失败: {exc}"
        dur_val = rep.duration_s if is_finite_number(rep.duration_s) else None
        fps_val = rep.effective_fps if is_finite_number(rep.effective_fps) else None
        streams.append(
            TimestampStreamBrief(
                label=label,
                count=rep.count,
                count_estimated=truncated,
                sampled_count=rep.count,
                total_count=None if truncated else rep.count,
                estimated_total_count=None,
                unit=rep.unit,
                unit_confidence=rep.unit_confidence,
                header=raw_hint,
                start_raw=rep.start_raw if is_finite_number(rep.start_raw) else None,
                end_raw=rep.end_raw if is_finite_number(rep.end_raw) else None,
                duration_s=None if truncated else dur_val,
                sample_duration_s=dur_val,
                effective_fps=fps_val,
                truncated=truncated,
            )
        )
    if not streams:
        return None, None
    return TimestampSummaryInfo(
        relative_path=rel_path, size_bytes=size_bytes, truncated=truncated, streams=streams
    ), None


def _probe_csv_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    ts_csv_cache: dict[str, TimestampSummaryInfo] | None = None,
    prefetched: FilePrefix | None = None,
) -> TabularFileInfo:
    fmt = "tsv" if path.suffix.lower() == ".tsv" else "csv"
    parsed_rows: list[list[str]] = []
    ts_capture_rows: list[list[str]] | None = None
    ts_capture_truncated = False
    total_non_empty = 0
    estimated = False

    if prefetched is not None:
        if not prefetched.data.strip():
            return TabularFileInfo(relative_path=rel_path, size_bytes=size_bytes, format=fmt, row_count=0)
        text = decode_utf8_prefix(prefetched.data, strip_incomplete_tail=(not prefetched.reached_eof))
        exact = prefetched.reached_eof
    else:
        # Single sequential read — no seek(0) re-reading of the first 128 KiB.
        with path.open("rb") as f:
            head_raw = f.read(min(size_bytes, _CSV_SAMPLE_READ_BYTES) if size_bytes > 0 else 0)
            if not head_raw.strip():
                return TabularFileInfo(relative_path=rel_path, size_bytes=size_bytes, format=fmt, row_count=0)
            exact = size_bytes <= _CSV_EXACT_COUNT_MAX_BYTES
            raw = (head_raw if size_bytes <= _CSV_SAMPLE_READ_BYTES else head_raw + f.read()) if exact else head_raw
        text = raw.decode("utf-8-sig", errors="replace")

    delim = sniff_delimiter(text, is_tsv=(fmt == "tsv")) or ","
    if exact:
        parse_text = text
    else:
        estimated = True
        parse_text, ts_capture_truncated = trim_to_last_complete_csv_record(text)

    for row in csv.reader(io.StringIO(parse_text, newline=""), delimiter=delim):
        if _is_blank_csv_row(row):
            continue
        total_non_empty += 1
        if len(parsed_rows) < 50:
            parsed_rows.append(row)
            if len(parsed_rows) == 1 and ts_csv_cache is not None and headers_are_pure_timestamps(row):
                ts_capture_rows = []
        elif ts_capture_rows is not None:
            if len(ts_capture_rows) < DEFAULT_MAX_SAMPLE_ROWS:
                ts_capture_rows.append(row)
            else:
                ts_capture_truncated = True

    if estimated and total_non_empty > 0:
        sample_bytes = max(1, len(parse_text.encode("utf-8", errors="ignore")))
        total_non_empty = max(total_non_empty, round(size_bytes / (sample_bytes / total_non_empty)))
    if not parsed_rows:
        return TabularFileInfo(relative_path=rel_path, size_bytes=size_bytes, format=fmt, row_count=0, delimiter=delim)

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
        st, streams, hints, _ = extract_headered_ts_rows(col_names, [*data_rows, *ts_capture_rows])
        if st == "ok":
            ts_info, _ = _build_ts_summary(rel_path, size_bytes, streams, hints, truncated=estimated or ts_capture_truncated)
            if ts_info is not None:
                ts_csv_cache[rel_path] = ts_info

    return TabularFileInfo(
        relative_path=rel_path, size_bytes=size_bytes, format=fmt,
        row_count=max(0, total_non_empty - int(has_header)),
        row_count_estimated=estimated, delimiter=delim, has_header=has_header,
        column_count=len(columns), columns=columns, sample_rows=sample_rows,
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
            relative_path=rel_path, size_bytes=size_bytes, format="excel",
            row_count=total_rows, column_count=len(primary_cols),
            columns=primary_cols, sample_rows=primary_samples, sheets=sheets,
        )
    finally:
        wb.close()


def probe_tabular_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    ts_csv_cache: dict[str, TimestampSummaryInfo] | None = None,
    prefetched: FilePrefix | None = None,
) -> TabularFileInfo:
    ext = path.suffix.lower()
    if ext in {".parquet", ".pq"}:
        return _probe_parquet_fast(path, rel_path, size_bytes)
    if ext in {".xlsx", ".xlsm"}:
        return _probe_excel_fast(path, rel_path, size_bytes)
    return _probe_csv_fast(path, rel_path, size_bytes, ts_csv_cache=ts_csv_cache, prefetched=prefetched)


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
        relative_path=rel_path, size_bytes=size_bytes, format=fmt,  # type: ignore[arg-type]
        root_type=root_type, record_count=record_count,
        top_keys=top_keys, schema_nodes=nodes, sample_previews=previews,
    )


def _probe_json_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    collect_details: bool = True,
    parsed_cache: dict[str, Any] | None = None,
    prefetched: FilePrefix | None = None,
) -> StructuredFileInfo:
    if (prefetched is not None and not prefetched.reached_eof) or (
        prefetched is None and size_bytes > STRUCTURED_FULL_PARSE_MAX_BYTES
    ):
        if prefetched is not None:
            head = prefetched.data[:4096].lstrip()
        else:
            with path.open("rb") as f:
                head = f.read(4096).lstrip()
        root_type = "object" if head.startswith(b"{") else ("array" if head.startswith(b"[") else "unknown")
        preview = _truncate(head.decode("utf-8", errors="replace"), 140)
        return StructuredFileInfo(
            relative_path=rel_path, size_bytes=size_bytes, format="json", root_type=root_type,
            sample_previews=[preview] if (collect_details and preview) else [], truncated_large_file=True,
        )
    raw = prefetched.data if prefetched is not None else path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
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
    prefetched: FilePrefix | None = None,
) -> StructuredFileInfo:
    prefix = prefetched if prefetched is not None else read_file_prefix(path, size_bytes=size_bytes, max_total_bytes=MAX_FILE_PROBE_BYTES)
    lines, had_truncation, bytes_consumed = split_bounded_lines(prefix, max_line_bytes=DEFAULT_MAX_LINE_BYTES, max_lines=2000)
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

    total_lines, estimated = _estimate_line_count(non_empty, bytes_consumed, size_bytes, prefix.reached_eof, had_truncation)
    nodes = [KeyTypeNode(path=k, value_type="|".join(sorted(ts)[:3])) for k, ts in list(key_types.items())[:60]] if collect_details else []
    return StructuredFileInfo(
        relative_path=rel_path, size_bytes=size_bytes, format="jsonl",
        root_type=root_types.most_common(1)[0][0] if root_types else "empty",
        record_count=total_lines, record_count_estimated=estimated,
        top_keys=list(key_types)[:40], schema_nodes=nodes,
        sample_previews=previews, truncated_large_file=had_truncation,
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
        relative_path=rel_path, size_bytes=size_bytes, format="xml",
        root_type=f"xml<{root_tag or 'unknown'}>", top_keys=list(child_tags)[:40],
        xml_root_tag=root_tag, xml_root_attrs=root_attrs,
        xml_child_tags=dict(child_tags.most_common(20)), truncated_large_file=truncated,
    )


def probe_structured_fast(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    collect_details: bool = True,
    parsed_cache: dict[str, Any] | None = None,
    prefetched: FilePrefix | None = None,
) -> StructuredFileInfo:
    ext = path.suffix.lower()
    if ext == ".json":
        return _probe_json_fast(path, rel_path, size_bytes, collect_details=collect_details, parsed_cache=parsed_cache, prefetched=prefetched)
    if ext in {".jsonl", ".ndjson"}:
        return _probe_jsonl_fast(path, rel_path, size_bytes, collect_details=collect_details, prefetched=prefetched)
    if ext in {".yaml", ".yml"}:
        return _probe_yaml_fast(path, rel_path, size_bytes, collect_details=collect_details)
    return _probe_xml_fast(path, rel_path, size_bytes)


# ---------------------------------------------------------------------------
# 5. NumPy Probe (header + payload-length integrity check; allow_pickle=False)
# ---------------------------------------------------------------------------


def _read_npy_header_and_validate(stream: Any, available_bytes: int | None) -> tuple[list[int], np.dtype[Any], bool]:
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
        expected_payload = math.prod(dims) * int(np_dtype.itemsize)
        actual_payload = available_bytes - data_offset
        if actual_payload < expected_payload:
            raise ValueError(f"NumPy 数据区截断: 实际 {actual_payload} 字节 < 预期 {expected_payload} 字节")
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


def _build_numpy_array_info(name: str, shape: list[int], dtype: str, fortran: bool, nbytes: int, arr: np.ndarray | None) -> NumpyArrayInfo:
    min_v, max_v, mean_v, nan_c = _numeric_array_stats(arr) if arr is not None else (None, None, None, None)
    return NumpyArrayInfo(
        name=name, shape=shape, dtype=dtype, fortran_order=fortran, uncompressed_bytes=nbytes,
        min_val=min_v, max_val=max_v, mean_val=mean_v, nan_count=nan_c,
    )


def probe_numpy_fast(path: Path, rel_path: str, size_bytes: int, *, collect_details: bool = True) -> NumpyFileInfo:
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
# 6. Calibration & Unified Timestamp Specialization
# ---------------------------------------------------------------------------


def inspect_calibration_parsed(path: Path) -> tuple[Any, Any]:
    """Parse a calibration file once and keep findings for later projection gates."""
    return inspect_calibration(path, AuditConfig())


def calibration_summary_from_report(
    cal: Any, rel_path: str, size_bytes: int
) -> CalibrationSummaryInfo | None:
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
        relative_path=rel_path, size_bytes=size_bytes,
        format_detected=cal.format_detected, camera_model=cal.camera_model,
        distortion_model=cal.distortion_model, left=_to_cam(cal.left), right=_to_cam(cal.right),
        baseline_m=round(cal.baseline_m, 5) if cal.baseline_m is not None else None,
        raw_translation_norm=round(cal.raw_translation_norm, 5) if cal.raw_translation_norm is not None else None,
        translation_unit=cal.translation_unit_assumed, extrinsics_convention=cal.extrinsics_convention,
        R=[[round(float(x), 6) for x in row] for row in cal.R] if cal.R else None,
        t=[round(float(x), 6) for x in cal.t] if cal.t else None,
        rectifiable=cal.rectifiable, rectify_backend=cal.rectify_backend,
    )


def probe_calibration_fast(path: Path, rel_path: str, size_bytes: int) -> CalibrationSummaryInfo | None:
    cal, _ = inspect_calibration_parsed(path)
    return calibration_summary_from_report(cal, rel_path, size_bytes)


def tabular_is_pure_timestamps(info: TabularFileInfo) -> bool:
    return (
        info.format in {"csv", "tsv"}
        and bool(info.has_header)
        and headers_are_pure_timestamps([c.name for c in info.columns])
        and any(c.dtype in {"int", "float"} for c in info.columns)
    )


def probe_timestamp_with_prefix(
    path: Path,
    rel_path: str,
    size_bytes: int,
    *,
    max_total_bytes: int = MAX_FILE_PROBE_BYTES,
) -> tuple[TimestampSummaryInfo | None, str | None, bool, FilePrefix | None]:
    """Bounded timestamp probe returning `(info, error_msg, io_failed, prefix)`."""
    if size_bytes == 0 or size_bytes > MAX_TIMESTAMP_FILE_BYTES:
        return None, None, False, None
    try:
        res = parse_timestamp_file(
            path, size_bytes=size_bytes, max_total_bytes=max(0, max_total_bytes), max_rows=DEFAULT_MAX_SAMPLE_ROWS
        )
    except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, orjson.JSONDecodeError, ValueError, TypeError, OverflowError) as exc:
        return None, f"时间戳文件解析失败: {exc}", isinstance(exc, OSError), None

    if res.status == "error":
        return None, res.error or "时间戳文件解析失败", (res.prefix is None), res.prefix
    if res.status != "ok":
        return None, None, False, res.prefix

    info, err = _build_ts_summary(rel_path, size_bytes, res.streams, res.unit_hints, truncated=res.truncated)
    if err:
        return None, err, False, res.prefix
    return info, None, False, res.prefix


def probe_timestamp_bounded(
    path: Path, rel_path: str, size_bytes: int, *, max_total_bytes: int = MAX_FILE_PROBE_BYTES
) -> tuple[TimestampSummaryInfo | None, str | None, int]:
    """Compatibility wrapper returning `(info, error_msg, bytes_consumed)`."""
    info, err, _, prefix = probe_timestamp_with_prefix(path, rel_path, size_bytes, max_total_bytes=max_total_bytes)
    return info, err, (prefix.budget_used if prefix is not None else 0)


# ---------------------------------------------------------------------------
# 7. Plain Text Probe (bounded per-line & per-file budget, prefix reuse)
# ---------------------------------------------------------------------------


def probe_text_fast(
    path: Path, rel_path: str, size_bytes: int, *, prefetched: FilePrefix | None = None
) -> TextFileInfo:
    prefix = prefetched if prefetched is not None else read_file_prefix(path, size_bytes=size_bytes, max_total_bytes=MAX_FILE_PROBE_BYTES)
    lines, had_truncation, bytes_consumed = split_bounded_lines(prefix, max_line_bytes=DEFAULT_MAX_LINE_BYTES, max_lines=10_000)
    preview_lines: list[str] = []
    non_empty = 0
    for raw_ln, _ in lines:
        stripped = raw_ln.decode("utf-8", errors="replace").strip()
        if stripped:
            non_empty += 1
            if len(preview_lines) < 3:
                preview_lines.append(_truncate(stripped, 120))
    total_lines, estimated = _estimate_line_count(len(lines), bytes_consumed, size_bytes, prefix.reached_eof, had_truncation)
    return TextFileInfo(
        relative_path=rel_path, size_bytes=size_bytes,
        format=path.suffix.lstrip(".").lower() or "txt",
        line_count=total_lines, line_count_estimated=estimated,
        non_empty_lines=None if estimated else non_empty, preview_lines=preview_lines,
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
    return [m for m in (
        _diff_attr(sampled, lambda v: f"{v.width}x{v.height}", "分辨率"),
        _diff_attr(sampled, lambda v: v.codec, "视频编码"),
        _diff_attr(sampled, lambda v: v.pixel_format, "像素格式"),
    ) if m]


def check_image_group_consistency(sampled: list[ImageFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    return [m for m in (
        _diff_attr(sampled, lambda i: f"{i.width}x{i.height}", "图像尺寸"),
        _diff_attr(sampled, lambda i: i.mode, "色彩模式/位深"),
    ) if m]


def check_tabular_group_consistency(sampled: list[TabularFileInfo]) -> list[str]:
    if len(sampled) < 2 or len({tuple((c.name, c.dtype) for c in t.columns) for t in sampled}) <= 1:
        return []
    col_counts = sorted({t.column_count for t in sampled})
    return [f"列数不一致: {col_counts}"] if len(col_counts) > 1 else ["列名或列类型 Schema 不一致"]


def _structured_series_stem(relative_path: str) -> str:
    stem = Path(relative_path).stem
    stripped = stem.rstrip("0123456789_-")
    return stripped or "<numeric>"


def check_structured_group_consistency(sampled: list[StructuredFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues = [m for m in (_diff_attr(sampled, lambda s: s.root_type, "根结构类型"),) if m]
    # info.json and stats.json share a directory but are different documents.
    stems = {_structured_series_stem(item.relative_path) for item in sampled}
    if len(stems) == 1 and len({tuple(sorted(s.top_keys)) for s in sampled if s.top_keys}) > 1:
        issues.append("顶层键集合不一致")
    return issues


def check_numpy_group_consistency(sampled: list[NumpyFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    if all(n.format == "npy" and n.arrays for n in sampled):
        return [m for m in (
            _diff_attr(sampled, lambda n: str(n.arrays[0].shape), "数组 shape"),
            _diff_attr(sampled, lambda n: n.arrays[0].dtype, "数组 dtype"),
        ) if m]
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
