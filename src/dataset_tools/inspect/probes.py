"""Fast header-only and bounded-sampling probes for each raw data modality."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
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
from dataset_tools.checks.timestamps import _analyze_stream, _read_timestamp_file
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
    OSError,
    ValueError,
    KeyError,
    TypeError,
    pa.ArrowException,
    csv.Error,
    zipfile.BadZipFile,
    InvalidFileException,
)
STRUCTURED_PROBE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    UnicodeDecodeError,
    orjson.JSONDecodeError,
    json.JSONDecodeError,
    yaml.YAMLError,
    ET.ParseError,
)
NUMPY_PROBE_ERRORS = (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile)
TEXT_PROBE_ERRORS = (OSError, UnicodeError, ValueError)

_EXACT_LINE_COUNT_MAX_BYTES = 5 * 1024 * 1024
_STRUCTURED_FULL_PARSE_MAX_BYTES = 2 * 1024 * 1024
_NUMPY_STATS_MAX_BYTES = 10 * 1024 * 1024
_TS_MAX_BYTES = 10 * 1024 * 1024
_SAMPLE_ROWS = 3

_PIL_MODE_BIT_DEPTH: dict[str, int] = {
    "1": 1,
    "L": 8,
    "P": 8,
    "RGB": 8,
    "RGBA": 8,
    "CMYK": 8,
    "YCbCr": 8,
    "LAB": 8,
    "HSV": 8,
    "LA": 8,
    "PA": 8,
    "RGBX": 8,
    "RGBa": 8,
    "I;16": 16,
    "I;16L": 16,
    "I;16B": 16,
    "I;16N": 16,
    "I": 32,
    "F": 32,
}
_DEPTH_MODES = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})


def _truncate(text: str, limit: int = 120) -> str:
    clean = text.replace("\n", "\\n").replace("\r", "")
    return clean if len(clean) <= limit else f"{clean[: limit - 1]}…"


def _count_lines_fast(path: Path, size_bytes: int) -> tuple[int, bool]:
    """Count lines exactly for files <= 5MB, else estimate from a 128KB prefix."""
    if size_bytes == 0:
        return 0, False
    if size_bytes <= _EXACT_LINE_COUNT_MAX_BYTES:
        count = 0
        last_byte = b""
        with path.open("rb") as f:
            while chunk := f.read(65536):
                count += chunk.count(b"\n")
                last_byte = chunk[-1:]
        if last_byte and last_byte != b"\n":
            count += 1
        return count, False
    with path.open("rb") as f:
        sample = f.read(131072)
    nl = sample.count(b"\n")
    if nl == 0:
        return 1, True
    avg_len = len(sample) / nl
    return max(1, round(size_bytes / avg_len)), True


# ---------------------------------------------------------------------------
# 1. Video Probe (header-only, zero packet demuxing / frame decoding)
# ---------------------------------------------------------------------------


def probe_video_fast(path: Path, rel_path: str, size_bytes: int) -> VideoFileInfo:
    """Read video container and stream header metadata without demuxing packets."""
    with av.open(str(path), mode="r") as container:
        video_streams = list(container.streams.video)
        if not video_streams:
            raise ValueError("容器中未包含视频流")
        vs = video_streams[0]
        cc = vs.codec_context
        codec = cc.name or "unknown"
        pix_fmt = cc.pix_fmt or "unknown"
        width = int(cc.width or 0)
        height = int(cc.height or 0)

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
            frame_count: int | None = header_frames
            frame_source = "header"
        elif duration_s is not None and avg_fps is not None:
            frame_count = max(1, round(duration_s * avg_fps))
            frame_source = "duration_estimate"
        else:
            frame_count = None
            frame_source = "unknown"

        bit_rate = int(cc.bit_rate or container.bit_rate or 0) or None
        color_space = _enum_or_str(getattr(cc, "colorspace", None))
        color_range = _enum_or_str(getattr(cc, "color_range", None))

        audio_infos: list[AudioStreamInfo] = []
        for a_stream in container.streams.audio:
            ac = a_stream.codec_context
            layout_obj = getattr(ac, "layout", None)
            layout_name = getattr(layout_obj, "name", None) if layout_obj is not None else None
            audio_infos.append(
                AudioStreamInfo(
                    codec=ac.name or "unknown",
                    sample_rate=int(ac.sample_rate) if getattr(ac, "sample_rate", None) else None,
                    channels=int(ac.channels) if getattr(ac, "channels", None) else None,
                    layout=str(layout_name) if layout_name else None,
                    bit_rate=int(ac.bit_rate) if getattr(ac, "bit_rate", None) else None,
                )
            )

        return VideoFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            container_format=str(container.format.name) if container.format else "unknown",
            codec=codec,
            pixel_format=pix_fmt,
            width=width,
            height=height,
            avg_fps=avg_fps,
            duration_s=duration_s,
            frame_count=frame_count,
            frame_count_source=frame_source,
            bit_rate=bit_rate,
            color_space=color_space,
            color_range=color_range,
            video_stream_count=len(video_streams),
            audio_streams=audio_infos,
            subtitle_stream_count=len(container.streams.subtitles),
        )


def _enum_or_str(val: Any) -> str | None:
    if val is None:
        return None
    name = getattr(val, "name", None)
    if name:
        return None if str(name).upper() in {"UNSPECIFIED", "UNKNOWN"} else str(name)
    text = str(val)
    if not text or text in {"0", "2"}:
        return None
    return text


# ---------------------------------------------------------------------------
# 2. Image / Depth Probe (lazy Pillow header + depth value-range sample)
# ---------------------------------------------------------------------------


def probe_image_fast(path: Path, rel_path: str, size_bytes: int) -> ImageFileInfo:
    """Read image header metadata via Pillow; sample depth stats for depth-like images."""
    with Image.open(path) as img:
        fmt = str(img.format or path.suffix.lstrip(".").upper() or "unknown")
        width, height = img.size
        mode = str(img.mode)
        bands = img.getbands()
        channels = len(bands)
        bit_depth = _PIL_MODE_BIT_DEPTH.get(mode)

        exif_keys: list[str] = []
        with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
            exif = img.getexif()
            if exif:
                for tag_id in list(exif.keys())[:20]:
                    exif_keys.append(str(ExifTags.TAGS.get(tag_id, tag_id)))

        info_keys = sorted(
            str(k)
            for k, v in (img.info or {}).items()
            if k not in {"exif"} and not isinstance(v, (bytes, bytearray))
        )[:15]

        is_depth = mode in _DEPTH_MODES or (
            channels == 1 and "depth" in rel_path.lower()
        )
        depth_dtype: str | None = None
        depth_min: float | None = None
        depth_max: float | None = None
        depth_nz: float | None = None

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
            bit_depth=bit_depth,
            is_depth_suspected=is_depth,
            depth_dtype=depth_dtype,
            depth_min=depth_min,
            depth_max=depth_max,
            depth_nonzero_ratio=depth_nz,
            exif_keys=exif_keys,
            info_keys=info_keys,
        )


# ---------------------------------------------------------------------------
# 3. Tabular Probe (Parquet footer / CSV-TSV head / Excel read_only)
# ---------------------------------------------------------------------------


def _infer_scalar_type(values: list[str]) -> str:
    non_empty = [v.strip() for v in values if v is not None and v.strip() != ""]
    if not non_empty:
        return "null"
    lowered = {v.lower() for v in non_empty}
    if lowered <= {"true", "false"}:
        return "bool"
    all_int = True
    all_float = True
    for v in non_empty:
        try:
            int(v)
        except ValueError:
            all_int = False
        try:
            float(v)
        except ValueError:
            all_float = False
            break
    if all_int:
        return "int"
    if all_float:
        return "float"
    return "string"


def _probe_parquet_fast(path: Path, rel_path: str, size_bytes: int) -> TabularFileInfo:
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    schema = pf.schema_arrow
    columns = [ColumnInfo(name=field.name, dtype=str(field.type)) for field in schema]

    compression: str | None = None
    if meta.num_row_groups > 0 and meta.num_columns > 0:
        compression = str(meta.row_group(0).column(0).compression)

    meta_keys: list[str] = []
    if schema.metadata:
        meta_keys = sorted(k.decode("utf-8", errors="replace") for k in schema.metadata)

    sample_rows: list[dict[str, str]] = []
    if meta.num_row_groups > 0 and meta.num_rows > 0:
        batch = next(pf.iter_batches(batch_size=_SAMPLE_ROWS), None)
        if batch is not None:
            for row in batch.to_pylist()[:_SAMPLE_ROWS]:
                sample_rows.append({k: _truncate(str(v), 60) for k, v in row.items()})

    return TabularFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="parquet",
        row_count=int(meta.num_rows),
        row_count_estimated=False,
        row_groups=int(meta.num_row_groups),
        compression=compression,
        column_count=len(columns),
        columns=columns,
        schema_metadata_keys=meta_keys,
        sample_rows=sample_rows,
    )


def _probe_csv_fast(path: Path, rel_path: str, size_bytes: int) -> TabularFileInfo:
    fmt = "tsv" if path.suffix.lower() == ".tsv" else "csv"
    with path.open("r", encoding="utf-8", errors="replace") as f:
        head_text = f.read(65536)

    lines = [ln for ln in head_text.splitlines() if ln.strip()]
    if not lines:
        return TabularFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format=fmt,
            row_count=0,
            column_count=0,
        )

    if fmt == "tsv":
        delimiter = "\t"
    else:
        try:
            dialect = csv.Sniffer().sniff("\n".join(lines[:20]), delimiters=",\t;|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = "," if "," in lines[0] else ("\t" if "\t" in lines[0] else ",")

    parsed_rows = list(csv.reader(io.StringIO("\n".join(lines[:50])), delimiter=delimiter))
    parsed_rows = [r for r in parsed_rows if r]
    if not parsed_rows:
        return TabularFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format=fmt,
            row_count=0,
            delimiter=delimiter,
            column_count=0,
        )

    first_row = parsed_rows[0]
    if len(parsed_rows) >= 2:
        first_all_str = all(_infer_scalar_type([tok]) == "string" for tok in first_row)
        second_has_num = any(_infer_scalar_type([tok]) in {"int", "float", "bool"} for tok in parsed_rows[1])
        has_header = bool(first_all_str and (second_has_num or len(set(first_row)) == len(first_row)))
    else:
        has_header = all(_infer_scalar_type([tok]) == "string" for tok in first_row)

    data_rows = parsed_rows[1:] if has_header else parsed_rows
    col_names = [c.strip() or f"col_{i}" for i, c in enumerate(first_row)] if has_header else [
        f"col_{i}" for i in range(len(first_row))
    ]

    columns: list[ColumnInfo] = []
    for idx, name in enumerate(col_names):
        col_vals = [r[idx] for r in data_rows if idx < len(r)]
        columns.append(ColumnInfo(name=name, dtype=_infer_scalar_type(col_vals)))

    sample_rows = [
        {col_names[i]: _truncate(row[i], 60) for i in range(min(len(col_names), len(row)))}
        for row in data_rows[:_SAMPLE_ROWS]
    ]

    total_lines, estimated = _count_lines_fast(path, size_bytes)
    row_count = max(0, total_lines - (1 if has_header else 0))

    return TabularFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format=fmt,
        row_count=row_count,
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
            max_col = int(ws.max_column) if ws.max_column is not None else (
                len(rows_iter[0]) if rows_iter else 0
            )
            header = (
                [str(c) if c is not None else f"col_{i}" for i, c in enumerate(rows_iter[0])]
                if rows_iter
                else []
            )
            sample_vals = [
                [_truncate("" if cell is None else str(cell), 60) for cell in r]
                for r in rows_iter[1 : _SAMPLE_ROWS + 1]
            ]
            sheets.append(
                SheetInfo(
                    name=name,
                    rows=max_row,
                    cols=max_col,
                    columns=header,
                    sample_rows=sample_vals,
                )
            )
            total_rows += max(0, max_row - (1 if header else 0))
            if s_idx == 0:
                for ci, cname in enumerate(header):
                    cvals = [r[ci] for r in sample_vals if ci < len(r)]
                    primary_cols.append(ColumnInfo(name=cname, dtype=_infer_scalar_type(cvals)))
                primary_samples = [
                    {header[i]: r[i] for i in range(min(len(header), len(r)))}
                    for r in sample_vals
                ]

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


def probe_tabular_fast(path: Path, rel_path: str, size_bytes: int) -> TabularFileInfo:
    ext = path.suffix.lower()
    if ext in {".parquet", ".pq"}:
        return _probe_parquet_fast(path, rel_path, size_bytes)
    if ext in {".xlsx", ".xlsm"}:
        return _probe_excel_fast(path, rel_path, size_bytes)
    return _probe_csv_fast(path, rel_path, size_bytes)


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
        inner = "|".join(elem_types[:3])
        return f"list[{inner}](len={len(val)})"
    if isinstance(val, dict):
        return f"object(keys={len(val)})"
    return type(val).__name__


def _collect_schema_nodes(
    obj: Any,
    prefix: str = "",
    depth: int = 0,
    max_depth: int = 4,
    max_nodes: int = 60,
    out: list[KeyTypeNode] | None = None,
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


def _probe_json_fast(path: Path, rel_path: str, size_bytes: int) -> StructuredFileInfo:
    if size_bytes > _STRUCTURED_FULL_PARSE_MAX_BYTES:
        with path.open("rb") as f:
            head = f.read(4096).lstrip()
        root_type = "object" if head.startswith(b"{") else ("array" if head.startswith(b"[") else "unknown")
        preview = _truncate(head.decode("utf-8", errors="replace"), 140)
        return StructuredFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format="json",
            root_type=root_type,
            sample_previews=[preview] if preview else [],
            truncated_large_file=True,
        )

    raw = path.read_bytes()
    try:
        obj = orjson.loads(raw)
    except orjson.JSONDecodeError:
        obj = json.loads(raw.decode("utf-8"))

    root_type = "object" if isinstance(obj, dict) else ("array" if isinstance(obj, list) else _type_label(obj))
    top_keys = [str(k) for k in obj] if isinstance(obj, dict) else []
    record_count = len(obj) if isinstance(obj, list) else None
    nodes = _collect_schema_nodes(obj)
    previews: list[str] = []
    if isinstance(obj, list):
        for item in obj[:2]:
            previews.append(_truncate(json.dumps(item, ensure_ascii=False, default=str), 140))
    else:
        previews.append(_truncate(json.dumps(obj, ensure_ascii=False, default=str), 140))

    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="json",
        root_type=root_type,
        record_count=record_count,
        top_keys=top_keys[:40],
        schema_nodes=nodes,
        sample_previews=previews,
    )


def _probe_jsonl_fast(path: Path, rel_path: str, size_bytes: int) -> StructuredFileInfo:
    key_types: dict[str, set[str]] = {}
    previews: list[str] = []
    root_types: Counter[str] = Counter()
    sampled = 0

    with path.open("rb") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = orjson.loads(stripped)
            sampled += 1
            if isinstance(obj, dict):
                root_types["object"] += 1
                for k, v in obj.items():
                    key_types.setdefault(str(k), set()).add(_type_label(v))
            else:
                root_types[_type_label(obj)] += 1
            if len(previews) < 2:
                previews.append(_truncate(stripped.decode("utf-8", errors="replace"), 140))
            if sampled >= 50:
                break

    total_lines, estimated = _count_lines_fast(path, size_bytes)
    nodes = [
        KeyTypeNode(path=k, value_type="|".join(sorted(ts)[:3]))
        for k, ts in list(key_types.items())[:60]
    ]
    root_type = root_types.most_common(1)[0][0] if root_types else "empty"

    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="jsonl",
        root_type=root_type,
        record_count=total_lines,
        record_count_estimated=estimated,
        top_keys=list(key_types.keys())[:40],
        schema_nodes=nodes,
        sample_previews=previews,
    )


def _probe_yaml_fast(path: Path, rel_path: str, size_bytes: int) -> StructuredFileInfo:
    if size_bytes > _STRUCTURED_FULL_PARSE_MAX_BYTES:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            preview = _truncate(f.read(2048), 140)
        return StructuredFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format="yaml",
            root_type="large_yaml",
            sample_previews=[preview] if preview else [],
            truncated_large_file=True,
        )

    text = path.read_text(encoding="utf-8")
    # OpenCV FileStorage YAML starts with %YAML:1.0 which PyYAML rejects
    if text.lstrip().startswith("%YAML:"):
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("%")]
        return StructuredFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format="yaml",
            root_type="opencv_yaml",
            record_count=len(lines),
            sample_previews=[_truncate(" | ".join(lines[:3]), 140)] if lines else [],
        )

    obj = yaml.safe_load(text)
    root_type = "object" if isinstance(obj, dict) else ("array" if isinstance(obj, list) else _type_label(obj))
    top_keys = [str(k) for k in obj] if isinstance(obj, dict) else []
    record_count = len(obj) if isinstance(obj, list) else None
    nodes = _collect_schema_nodes(obj)
    previews = [_truncate(str(obj), 140)] if obj is not None else []

    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="yaml",
        root_type=root_type,
        record_count=record_count,
        top_keys=top_keys[:40],
        schema_nodes=nodes,
        sample_previews=previews,
    )


def _probe_xml_fast(path: Path, rel_path: str, size_bytes: int) -> StructuredFileInfo:
    root_tag: str | None = None
    root_attrs: dict[str, str] = {}
    child_tags: Counter[str] = Counter()
    depth = 0
    seen_elements = 0
    truncated = False

    for event, elem in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            if depth == 0:
                root_tag = elem.tag
                root_attrs = {str(k): _truncate(str(v), 60) for k, v in elem.attrib.items()}
            elif depth == 1:
                child_tags[elem.tag] += 1
            depth += 1
            seen_elements += 1
        else:
            depth -= 1
            if depth >= 1:
                elem.clear()
            if seen_elements >= 5000:
                truncated = True
                break

    return StructuredFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="xml",
        root_type=f"xml<{root_tag or 'unknown'}>",
        top_keys=list(child_tags.keys())[:40],
        xml_root_tag=root_tag,
        xml_root_attrs=root_attrs,
        xml_child_tags=dict(child_tags.most_common(20)),
        truncated_large_file=truncated,
    )


def probe_structured_fast(path: Path, rel_path: str, size_bytes: int) -> StructuredFileInfo:
    ext = path.suffix.lower()
    if ext == ".json":
        return _probe_json_fast(path, rel_path, size_bytes)
    if ext in {".jsonl", ".ndjson"}:
        return _probe_jsonl_fast(path, rel_path, size_bytes)
    if ext in {".yaml", ".yml"}:
        return _probe_yaml_fast(path, rel_path, size_bytes)
    return _probe_xml_fast(path, rel_path, size_bytes)


# ---------------------------------------------------------------------------
# 5. NumPy Probe (pure .npy header / .npz zip-stream header)
# ---------------------------------------------------------------------------


def _read_npy_header_from_stream(stream: Any) -> tuple[list[int], str, bool]:
    version = np_format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np_format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np_format.read_array_header_2_0(stream)
    else:
        shape, fortran_order, dtype = np_format._read_array_header(stream, version)
    return [int(d) for d in shape], str(dtype), bool(fortran_order)


def _numeric_array_stats(arr: np.ndarray) -> tuple[float | None, float | None, float | None, int | None]:
    if arr.size == 0 or not (
        np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)
    ):
        return None, None, None, None
    if np.issubdtype(arr.dtype, np.floating):
        nan_count = int(np.isnan(arr).sum())
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return None, None, None, nan_count
        return (
            round(float(np.min(finite)), 6),
            round(float(np.max(finite)), 6),
            round(float(np.mean(finite)), 6),
            nan_count,
        )
    return (
        round(float(np.min(arr)), 6),
        round(float(np.max(arr)), 6),
        round(float(np.mean(arr)), 6),
        0,
    )


def probe_numpy_fast(path: Path, rel_path: str, size_bytes: int) -> NumpyFileInfo:
    ext = path.suffix.lower()
    if ext == ".npy":
        with path.open("rb") as f:
            shape, dtype, fortran = _read_npy_header_from_stream(f)
        min_v = max_v = mean_v = None
        nan_c = None
        if size_bytes <= _NUMPY_STATS_MAX_BYTES:
            arr = np.load(path, allow_pickle=False)
            min_v, max_v, mean_v, nan_c = _numeric_array_stats(arr)
        return NumpyFileInfo(
            relative_path=rel_path,
            size_bytes=size_bytes,
            format="npy",
            arrays=[
                NumpyArrayInfo(
                    name=path.stem,
                    shape=shape,
                    dtype=dtype,
                    fortran_order=fortran,
                    uncompressed_bytes=size_bytes,
                    min_val=min_v,
                    max_val=max_v,
                    mean_val=mean_v,
                    nan_count=nan_c,
                )
            ],
        )

    arrays: list[NumpyArrayInfo] = []
    with zipfile.ZipFile(path, "r") as zf:
        infos = [zi for zi in zf.infolist() if zi.filename.endswith(".npy")]
        compute_stats = len(infos) <= 20
        for zi in infos:
            arr_name = zi.filename[:-4]
            with zf.open(zi, "r") as member:
                shape, dtype, fortran = _read_npy_header_from_stream(member)
            min_v = max_v = mean_v = None
            nan_c = None
            if compute_stats and zi.file_size <= 5 * 1024 * 1024:
                with zf.open(zi, "r") as member:
                    arr = np_format.read_array(member, allow_pickle=False)
                min_v, max_v, mean_v, nan_c = _numeric_array_stats(arr)
            arrays.append(
                NumpyArrayInfo(
                    name=arr_name,
                    shape=shape,
                    dtype=dtype,
                    fortran_order=fortran,
                    uncompressed_bytes=int(zi.file_size),
                    min_val=min_v,
                    max_val=max_v,
                    mean_val=mean_v,
                    nan_count=nan_c,
                )
            )

    return NumpyFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format="npz",
        arrays=arrays,
    )


# ---------------------------------------------------------------------------
# 6. Calibration & Timestamps Specialization (reuse existing checks safely)
# ---------------------------------------------------------------------------


def probe_calibration_fast(path: Path, rel_path: str, size_bytes: int) -> CalibrationSummaryInfo | None:
    """Attempt calibration parsing; return None to fall back to generic probe if not a calib file."""
    cal, _ = inspect_calibration(path, AuditConfig())
    if cal is None:
        return None

    def _to_cam(cam: Any) -> CameraCalibrationSummary | None:
        if cam is None:
            return None
        return CameraCalibrationSummary(
            name=cam.name,
            width=cam.width,
            height=cam.height,
            camera_model=cam.camera_model,
            distortion_model=cam.distortion_model,
            fx=round(float(cam.K[0][0]), 4),
            fy=round(float(cam.K[1][1]), 4),
            cx=round(float(cam.K[0][2]), 4),
            cy=round(float(cam.K[1][2]), 4),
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


def probe_timestamp_fast(path: Path, rel_path: str, size_bytes: int) -> TimestampSummaryInfo | None:
    """Attempt timestamp parsing on candidate files; return None to fall back if not valid."""
    if size_bytes == 0 or size_bytes > _TS_MAX_BYTES:
        return None
    try:
        parsed, hints = _read_timestamp_file(path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, csv.Error):
        return None

    streams: list[TimestampStreamBrief] = []
    for label, values in parsed.items():
        if not values:
            continue
        rep, _, _ = _analyze_stream(
            label=label,
            values=values,
            source="external_file",
            source_path=str(path),
            unit_hint=hints.get(label),
            unit_confidence_override=None,
            jump_multiplier=1.5,
            video_frame_count=None,
        )
        streams.append(
            TimestampStreamBrief(
                label=label,
                count=rep.count,
                unit=rep.unit,
                unit_confidence=rep.unit_confidence,
                header=hints.get(label),
                start_raw=rep.start_raw,
                end_raw=rep.end_raw,
                duration_s=rep.duration_s,
                effective_fps=rep.effective_fps,
            )
        )

    if not streams:
        return None
    return TimestampSummaryInfo(relative_path=rel_path, size_bytes=size_bytes, streams=streams)


# ---------------------------------------------------------------------------
# 7. Plain Text Probe
# ---------------------------------------------------------------------------


def probe_text_fast(path: Path, rel_path: str, size_bytes: int) -> TextFileInfo:
    fmt = path.suffix.lstrip(".").lower() or "txt"
    total_lines, estimated = _count_lines_fast(path, size_bytes)
    preview_lines: list[str] = []
    non_empty = 0

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for idx, ln in enumerate(f):
            stripped = ln.strip()
            if stripped:
                non_empty += 1
                if len(preview_lines) < 3:
                    preview_lines.append(_truncate(stripped, 120))
            if estimated and idx >= 500:
                break

    return TextFileInfo(
        relative_path=rel_path,
        size_bytes=size_bytes,
        format=fmt,
        line_count=total_lines,
        line_count_estimated=estimated,
        non_empty_lines=None if estimated else non_empty,
        preview_lines=preview_lines,
    )


# ---------------------------------------------------------------------------
# 8. Intra-Group Consistency Checks (Hard Structural Differences Only)
# ---------------------------------------------------------------------------


def check_video_group_consistency(sampled: list[VideoFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues: list[str] = []
    resolutions = sorted({f"{v.width}x{v.height}" for v in sampled})
    if len(resolutions) > 1:
        issues.append(f"分辨率不一致: {', '.join(resolutions)}")
    codecs = sorted({v.codec for v in sampled})
    if len(codecs) > 1:
        issues.append(f"视频编码不一致: {', '.join(codecs)}")
    pix_fmts = sorted({v.pixel_format for v in sampled})
    if len(pix_fmts) > 1:
        issues.append(f"像素格式不一致: {', '.join(pix_fmts)}")
    return issues


def check_image_group_consistency(sampled: list[ImageFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues: list[str] = []
    resolutions = sorted({f"{im.width}x{im.height}" for im in sampled})
    if len(resolutions) > 1:
        issues.append(f"图像尺寸不一致: {', '.join(resolutions)}")
    modes = sorted({im.mode for im in sampled})
    if len(modes) > 1:
        issues.append(f"色彩模式/位深不一致: {', '.join(modes)}")
    return issues


def check_tabular_group_consistency(sampled: list[TabularFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues: list[str] = []
    schemas = {tuple((c.name, c.dtype) for c in t.columns) for t in sampled}
    if len(schemas) > 1:
        col_counts = sorted({t.column_count for t in sampled})
        if len(col_counts) > 1:
            issues.append(f"列数不一致: {col_counts}")
        else:
            issues.append("列名或列类型 Schema 不一致")
    return issues


def check_structured_group_consistency(sampled: list[StructuredFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues: list[str] = []
    root_types = sorted({s.root_type for s in sampled})
    if len(root_types) > 1:
        issues.append(f"根结构类型不一致: {', '.join(root_types)}")
    key_sets = {tuple(sorted(s.top_keys)) for s in sampled if s.top_keys}
    if len(key_sets) > 1:
        issues.append("顶层键集合不一致")
    return issues


def check_numpy_group_consistency(sampled: list[NumpyFileInfo]) -> list[str]:
    if len(sampled) < 2:
        return []
    issues: list[str] = []
    if all(n.format == "npy" and n.arrays for n in sampled):
        shapes = sorted({tuple(n.arrays[0].shape) for n in sampled})
        dtypes = sorted({n.arrays[0].dtype for n in sampled})
        if len(shapes) > 1:
            issues.append(f"数组 shape 不一致: {', '.join(str(list(s)) for s in shapes[:4])}")
        if len(dtypes) > 1:
            issues.append(f"数组 dtype 不一致: {', '.join(dtypes)}")
    elif all(n.format == "npz" for n in sampled):
        key_sets = {tuple(sorted(a.name for a in n.arrays)) for n in sampled}
        if len(key_sets) > 1:
            issues.append("npz 内部数组键集合不一致")
    return issues
