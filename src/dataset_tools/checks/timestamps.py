"""Module 4: Timestamp parsing, unit inference, anomaly detection, and stereo sync analysis."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from dataset_tools.config import AuditConfig
from dataset_tools.discovery import DiscoveredAssets
from dataset_tools.models import (
    Finding,
    Severity,
    StereoSyncReport,
    TimestampReport,
    TimestampStreamReport,
    VideoReport,
)

_UNIT_SCALE_TO_SECONDS = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}

_HEADER_UNIT_PATTERNS = [
    (re.compile(r"(^|[_\s(\[])(ns|nsec|nanosec|nanosecond)([_\s)\]]|$)", re.IGNORECASE), "ns"),
    (re.compile(r"(^|[_\s(\[])(us|usec|microsec|microsecond)([_\s)\]]|$)", re.IGNORECASE), "us"),
    (re.compile(r"(^|[_\s(\[])(ms|msec|millisec|millisecond)([_\s)\]]|$)", re.IGNORECASE), "ms"),
    (re.compile(r"(^|[_\s(\[])(s|sec|second|seconds)([_\s)\]]|$)", re.IGNORECASE), "s"),
]


def _infer_unit_from_header(header: str | None) -> str | None:
    if not header:
        return None
    for pat, unit in _HEADER_UNIT_PATTERNS:
        if pat.search(header):
            return unit
    return None


def _infer_unit_from_values(values: np.ndarray) -> tuple[str, str]:
    if len(values) == 0:
        return "unknown", "unknown"
    med_val = float(np.median(np.abs(values)))
    # Check Unix epoch magnitudes first (2001 .. 2100)
    if 1e17 <= med_val <= 1e20:
        return "ns", "magnitude_heuristic"
    if 1e14 <= med_val < 1e17:
        return "us", "magnitude_heuristic"
    if 1e11 <= med_val < 1e14:
        return "ms", "magnitude_heuristic"
    if 9e8 <= med_val < 1e11:
        return "s", "magnitude_heuristic"

    # Relative / monotonic sequence starting near 0 -> infer from median positive step
    if len(values) >= 2:
        diffs = np.diff(values)
        pos = diffs[diffs > 0]
        if len(pos) > 0:
            med_dt = float(np.median(pos))
            if med_dt >= 5e5:
                return "ns", "magnitude_heuristic"
            if med_dt >= 5e2:
                return "us", "magnitude_heuristic"
            if med_dt >= 2.0:
                return "ms", "magnitude_heuristic"
            return "s", "magnitude_heuristic"

    return "s", "magnitude_heuristic"


def _try_float(token: str) -> float | None:
    try:
        return float(token.strip())
    except ValueError:
        return None


def _read_timestamp_file(
    path: Path,
) -> tuple[dict[str, list[float]], dict[str, str | None]]:
    """Parse TXT/CSV/TSV/JSON/JSONL timestamp file into {'left': [...], 'right': [...]} or {'shared': [...]}."""
    ext = path.suffix.lower()
    if ext == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            if obj and isinstance(obj[0], dict):
                l_vals, r_vals, s_vals = [], [], []
                for row in obj:
                    if "left" in row and "right" in row:
                        l_vals.append(float(row["left"]))
                        r_vals.append(float(row["right"]))
                    else:
                        for k in ("timestamp", "ts", "time", "pts", "t", "timestamp_ns", "timestamp_ms"):
                            if k in row:
                                s_vals.append(float(row[k]))
                                break
                if l_vals and r_vals:
                    return {"left": l_vals, "right": r_vals}, {"left": None, "right": None}
                return {"shared": s_vals}, {"shared": None}
            return {"shared": [float(x) for x in obj]}, {"shared": None}
        if isinstance(obj, dict):
            if "left" in obj and "right" in obj:
                return (
                    {"left": [float(x) for x in obj["left"]], "right": [float(x) for x in obj["right"]]},
                    {"left": obj.get("unit"), "right": obj.get("unit")},
                )
            for k in ("timestamps", "times", "ts", "pts"):
                if k in obj and isinstance(obj[k], list):
                    return {"shared": [float(x) for x in obj[k]]}, {"shared": obj.get("unit")}
        raise ValueError(f"Unsupported JSON timestamp structure in {path.name}")

    if ext == ".jsonl":
        vals: list[float] = []
        l_vals, r_vals = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, (int, float)):
                vals.append(float(row))
            elif isinstance(row, dict):
                if "left" in row and "right" in row:
                    l_vals.append(float(row["left"]))
                    r_vals.append(float(row["right"]))
                else:
                    for k in ("timestamp", "ts", "time", "pts", "t"):
                        if k in row:
                            vals.append(float(row[k]))
                            break
        if l_vals and r_vals:
            return {"left": l_vals, "right": r_vals}, {"left": None, "right": None}
        return {"shared": vals}, {"shared": None}

    # CSV / TSV / TXT
    raw_lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip()
    ]
    if not raw_lines:
        return {"shared": []}, {"shared": None}

    header_line: str | None = None
    data_lines: list[str] = []
    for ln in raw_lines:
        if ln.startswith("#"):
            if header_line is None:
                header_line = ln.lstrip("#").strip()
            continue
        data_lines.append(ln)

    if not data_lines:
        return {"shared": []}, {"shared": None}

    delimiter = "," if "," in data_lines[0] else ("\t" if "\t" in data_lines[0] else None)

    def _split_row(s: str) -> list[str]:
        if delimiter is not None:
            return next(csv.reader([s], delimiter=delimiter))
        return s.split()

    first_tokens = _split_row(data_lines[0])
    # Detect non-numeric header row
    has_header = all(_try_float(tok) is None for tok in first_tokens)
    headers: list[str] = []
    if has_header:
        headers = [t.strip() for t in first_tokens]
        data_lines = data_lines[1:]
    elif header_line:
        headers = [t.strip() for t in _split_row(header_line)]

    rows = [_split_row(ln) for ln in data_lines if ln]
    if not rows:
        return {"shared": []}, {"shared": None}

    # Check if headers explicitly identify left & right timestamp columns
    left_col = None
    right_col = None
    ts_col = None
    for i, h in enumerate(headers):
        hl = h.lower()
        if any(k in hl for k in ("left", "cam0", "_l", "ts_l")):
            left_col = i
        elif any(k in hl for k in ("right", "cam1", "_r", "ts_r")):
            right_col = i
        elif any(k in hl for k in ("timestamp", "time", "ts", "pts")) and ts_col is None:
            ts_col = i

    if left_col is not None and right_col is not None:
        l_out, r_out = [], []
        for r in rows:
            if len(r) > max(left_col, right_col):
                lv, rv = _try_float(r[left_col]), _try_float(r[right_col])
                if lv is not None and rv is not None:
                    l_out.append(lv)
                    r_out.append(rv)
        return (
            {"left": l_out, "right": r_out},
            {"left": headers[left_col], "right": headers[right_col]},
        )

    # Pick numeric timestamp column (avoid picking a sequential frame index 0, 1, 2 if another column exists)
    if ts_col is None:
        n_cols = min(len(r) for r in rows[: min(20, len(rows))])
        numeric_cols = []
        for c in range(n_cols):
            sample_vals = [_try_float(r[c]) for r in rows[: min(20, len(rows))]]
            if all(v is not None for v in sample_vals):
                numeric_cols.append((c, [v for v in sample_vals if v is not None]))
        if not numeric_cols:
            raise ValueError(f"No numeric timestamp column found in {path.name}")
        if len(numeric_cols) >= 2:
            # Prefer the column that is NOT a pure 0,1,2... integer index
            def _is_frame_idx(vals: list[float]) -> bool:
                return len(vals) >= 3 and all(
                    abs(vals[i + 1] - vals[i] - 1.0) < 1e-9 for i in range(len(vals) - 1)
                ) and vals[0] in (0.0, 1.0)

            non_idx = [c for c, vals in numeric_cols if not _is_frame_idx(vals)]
            ts_col = non_idx[0] if non_idx else numeric_cols[-1][0]
        else:
            ts_col = numeric_cols[0][0]

    out_vals = []
    for r in rows:
        if len(r) > ts_col:
            v = _try_float(r[ts_col])
            if v is not None:
                out_vals.append(v)

    col_header = headers[ts_col] if ts_col < len(headers) else header_line
    return {"shared": out_vals}, {"shared": col_header}


def _analyze_stream(
    label: str,
    values: list[float],
    source: str,
    source_path: str,
    unit_hint: str | None,
    unit_confidence_override: str | None,
    jump_multiplier: float,
    video_frame_count: int | None,
) -> tuple[TimestampStreamReport, np.ndarray, list[Finding]]:
    findings: list[Finding] = []
    arr = np.asarray(values, dtype=np.float64)

    if unit_hint in _UNIT_SCALE_TO_SECONDS:
        unit = unit_hint
        conf = unit_confidence_override or "header"
    else:
        hdr_unit = _infer_unit_from_header(unit_hint)
        if hdr_unit:
            unit, conf = hdr_unit, "header"
        else:
            unit, conf = _infer_unit_from_values(arr)

    scale = _UNIT_SCALE_TO_SECONDS.get(unit, 1.0)
    sec = arr * scale

    if len(sec) < 2:
        findings.append(
            Finding(
                code=f"TS_{label.upper()}_TOO_FEW",
                severity=Severity.WARN,
                category="timestamps",
                message=f"{label} 时间戳条目过少（{len(sec)} 条），无法计算间隔统计。",
            )
        )
        rep = TimestampStreamReport(
            label=label,
            source=source,
            source_path=source_path,
            count=len(sec),
            unit=unit,
            unit_confidence=conf,
            start_raw=float(arr[0]) if len(arr) else None,
            end_raw=float(arr[-1]) if len(arr) else None,
        )
        return rep, sec, findings

    dts_ms = np.diff(sec) * 1000.0
    reg_idx = np.flatnonzero(dts_ms <= 0.0).tolist()
    pos_dts = dts_ms[dts_ms > 0.0]

    med_ms = float(np.median(pos_dts)) if len(pos_dts) else None
    p95_ms = float(np.percentile(pos_dts, 95)) if len(pos_dts) else None
    min_ms = float(np.min(dts_ms))
    max_ms = float(np.max(dts_ms))
    eff_fps = (1000.0 / med_ms) if (med_ms and med_ms > 0) else None
    duration_s = float(sec[-1] - sec[0])

    jump_threshold_ms = (med_ms * jump_multiplier) if med_ms else None
    jump_idx = (
        np.flatnonzero(dts_ms > jump_threshold_ms).tolist()
        if jump_threshold_ms is not None
        else []
    )
    max_jump_ms = float(np.max(dts_ms[jump_idx])) if jump_idx else None

    v_diff = (len(sec) - video_frame_count) if video_frame_count is not None else None

    if reg_idx:
        findings.append(
            Finding(
                code=f"TS_{label.upper()}_REGRESSION",
                severity=Severity.FAIL,
                category="timestamps",
                message=(
                    f"{label} 时间戳存在 {len(reg_idx)} 处倒退或重复（dt <= 0），"
                    f"最早出现在第 {reg_idx[0]}->{reg_idx[0] + 1} 帧（最小间隔 {min_ms:.3f} ms）。"
                ),
            )
        )

    if jump_idx and jump_threshold_ms is not None and max_jump_ms is not None:
        findings.append(
            Finding(
                code=f"TS_{label.upper()}_JUMP",
                severity=Severity.WARN,
                category="timestamps",
                message=(
                    f"{label} 检测到 {len(jump_idx)} 处跳帧/大间隔（>{jump_threshold_ms:.2f} ms），"
                    f"最大间隔 {max_jump_ms:.2f} ms（位置示例：{jump_idx[:5]}）。"
                ),
            )
        )

    if v_diff is not None and abs(v_diff) > 0:
        sev = Severity.FAIL if abs(v_diff) > 5 else Severity.WARN
        findings.append(
            Finding(
                code=f"TS_{label.upper()}_COUNT_MISMATCH_VIDEO",
                severity=sev,
                category="timestamps",
                message=(
                    f"{label} 时间戳行数 ({len(sec)}) 与视频帧数 ({video_frame_count}) 不一致"
                    f"（差值 {v_diff:+d}）。"
                ),
            )
        )

    rep = TimestampStreamReport(
        label=label,
        source=source,
        source_path=source_path,
        count=len(sec),
        unit=unit,
        unit_confidence=conf,
        start_raw=float(arr[0]),
        end_raw=float(arr[-1]),
        duration_s=round(duration_s, 4),
        min_dt_ms=round(min_ms, 4),
        median_dt_ms=round(med_ms, 4) if med_ms is not None else None,
        p95_dt_ms=round(p95_ms, 4) if p95_ms is not None else None,
        max_dt_ms=round(max_ms, 4),
        effective_fps=round(eff_fps, 3) if eff_fps is not None else None,
        regression_count=len(reg_idx),
        regression_indices=reg_idx[:20],
        jump_count=len(jump_idx),
        jump_indices=jump_idx[:20],
        jump_threshold_ms=round(jump_threshold_ms, 4) if jump_threshold_ms is not None else None,
        max_jump_ms=round(max_jump_ms, 4) if max_jump_ms is not None else None,
        video_frame_count_diff=v_diff,
    )
    return rep, sec, findings


def _compute_stereo_sync(
    left_sec: np.ndarray, right_sec: np.ndarray, sync_warn_ms: float
) -> tuple[StereoSyncReport | None, list[Finding]]:
    findings: list[Finding] = []
    if len(left_sec) == 0 or len(right_sec) == 0:
        return None, findings

    # Nearest-neighbor matching via searchsorted (handles both equal and unequal lengths cleanly)
    r_sorted = np.sort(right_sec)
    idx = np.searchsorted(r_sorted, left_sec)
    idx_lo = np.clip(idx - 1, 0, len(r_sorted) - 1)
    idx_hi = np.clip(idx, 0, len(r_sorted) - 1)
    diff_lo = left_sec - r_sorted[idx_lo]
    diff_hi = left_sec - r_sorted[idx_hi]
    choose_hi = np.abs(diff_hi) < np.abs(diff_lo)
    signed_ms = np.where(choose_hi, diff_hi, diff_lo) * 1000.0
    abs_ms = np.abs(signed_ms)

    l_pos_dt = np.diff(left_sec)
    l_pos_dt = l_pos_dt[l_pos_dt > 0]
    half_period_ms = float(np.median(l_pos_dt) * 500.0) if len(l_pos_dt) else 50.0
    match_tol_ms = max(half_period_ms, sync_warn_ms)

    unmatched_l = int(np.sum(abs_ms > match_tol_ms))

    l_sorted = np.sort(left_sec)
    r_idx = np.searchsorted(l_sorted, right_sec)
    r_lo = np.clip(r_idx - 1, 0, len(l_sorted) - 1)
    r_hi = np.clip(r_idx, 0, len(l_sorted) - 1)
    r_abs_ms = np.minimum(np.abs(right_sec - l_sorted[r_lo]), np.abs(right_sec - l_sorted[r_hi])) * 1000.0
    unmatched_r = int(np.sum(r_abs_ms > match_tol_ms))

    # Drift: compare median signed offset of last 10% vs first 10%
    k = max(1, len(signed_ms) // 10)
    drift_ms = float(np.median(signed_ms[-k:]) - np.median(signed_ms[:k]))

    sync = StereoSyncReport(
        paired_count=int(np.sum(abs_ms <= match_tol_ms)),
        min_offset_ms=round(float(np.min(abs_ms)), 4),
        median_offset_ms=round(float(np.median(abs_ms)), 4),
        p95_offset_ms=round(float(np.percentile(abs_ms, 95)), 4),
        max_offset_ms=round(float(np.max(abs_ms)), 4),
        drift_ms=round(drift_ms, 4),
        unmatched_left=unmatched_l,
        unmatched_right=unmatched_r,
    )

    if sync.p95_offset_ms > sync_warn_ms:
        findings.append(
            Finding(
                code="TS_STEREO_SYNC_OFFSET",
                severity=Severity.WARN,
                category="timestamps",
                message=(
                    f"左右时间戳同步偏差偏大：median={sync.median_offset_ms:.3f} ms，"
                    f"p95={sync.p95_offset_ms:.3f} ms，max={sync.max_offset_ms:.3f} ms"
                    f"（告警阈值 {sync_warn_ms:.1f} ms，首尾漂移 {sync.drift_ms:+.3f} ms）。"
                ),
            )
        )
    if unmatched_l > 0 or unmatched_r > 0:
        findings.append(
            Finding(
                code="TS_STEREO_UNMATCHED",
                severity=Severity.WARN,
                category="timestamps",
                message=f"存在未配对时间戳帧：左未匹配 {unmatched_l} 帧，右未匹配 {unmatched_r} 帧。",
            )
        )
    return sync, findings


def inspect_timestamps(
    assets: DiscoveredAssets,
    video_report: VideoReport | None,
    left_pts_s: list[float],
    right_pts_s: list[float],
    config: AuditConfig,
) -> tuple[TimestampReport, list[Finding]]:
    """Inspect external or container PTS timestamps for left/right cameras and sync drift."""
    findings: list[Finding] = []
    th = config.thresholds

    l_vcount = video_report.left.frame_count if (video_report and video_report.left) else None
    r_vcount = video_report.right.frame_count if (video_report and video_report.right) else None

    left_rep: TimestampStreamReport | None = None
    right_rep: TimestampStreamReport | None = None
    left_sec = np.array([], dtype=np.float64)
    right_sec = np.array([], dtype=np.float64)

    # Case 1: Separate external left/right timestamp files
    if assets.left_timestamps or assets.right_timestamps:
        if assets.left_timestamps:
            try:
                parsed, hints = _read_timestamp_file(assets.left_timestamps)
                vals = parsed.get("left") or parsed.get("shared") or []
                hint = hints.get("left") or hints.get("shared")
                left_rep, left_sec, f_l = _analyze_stream(
                    "left",
                    vals,
                    "external_file",
                    str(assets.left_timestamps),
                    hint,
                    None,
                    th.jump_multiplier,
                    l_vcount,
                )
                findings.extend(f_l)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                findings.append(
                    Finding(
                        code="TS_LEFT_PARSE_ERROR",
                        severity=Severity.FAIL,
                        category="timestamps",
                        message=f"解析左目时间戳文件失败 ({assets.left_timestamps.name}): {exc}",
                    )
                )
        if assets.right_timestamps:
            try:
                parsed, hints = _read_timestamp_file(assets.right_timestamps)
                vals = parsed.get("right") or parsed.get("shared") or []
                hint = hints.get("right") or hints.get("shared")
                right_rep, right_sec, f_r = _analyze_stream(
                    "right",
                    vals,
                    "external_file",
                    str(assets.right_timestamps),
                    hint,
                    None,
                    th.jump_multiplier,
                    r_vcount,
                )
                findings.extend(f_r)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                findings.append(
                    Finding(
                        code="TS_RIGHT_PARSE_ERROR",
                        severity=Severity.FAIL,
                        category="timestamps",
                        message=f"解析右目时间戳文件失败 ({assets.right_timestamps.name}): {exc}",
                    )
                )
    # Case 2: Shared external timestamp file (may have 1 shared column or 2 L/R columns)
    elif assets.shared_timestamps:
        try:
            parsed, hints = _read_timestamp_file(assets.shared_timestamps)
            if "left" in parsed and "right" in parsed:
                left_rep, left_sec, f_l = _analyze_stream(
                    "left",
                    parsed["left"],
                    "external_file",
                    str(assets.shared_timestamps),
                    hints.get("left"),
                    None,
                    th.jump_multiplier,
                    l_vcount,
                )
                right_rep, right_sec, f_r = _analyze_stream(
                    "right",
                    parsed["right"],
                    "external_file",
                    str(assets.shared_timestamps),
                    hints.get("right"),
                    None,
                    th.jump_multiplier,
                    r_vcount,
                )
                findings.extend(f_l)
                findings.extend(f_r)
            else:
                left_rep, left_sec, f_s = _analyze_stream(
                    "shared",
                    parsed.get("shared", []),
                    "external_file",
                    str(assets.shared_timestamps),
                    hints.get("shared"),
                    None,
                    th.jump_multiplier,
                    l_vcount,
                )
                findings.extend(f_s)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            findings.append(
                Finding(
                    code="TS_PARSE_ERROR",
                    severity=Severity.FAIL,
                    category="timestamps",
                    message=f"解析时间戳文件失败 ({assets.shared_timestamps.name}): {exc}",
                )
            )
    # Case 3: Fallback to video container PTS
    else:
        if left_pts_s:
            l_path = video_report.left.path if (video_report and video_report.left) else "video_left"
            left_rep, left_sec, f_l = _analyze_stream(
                "left",
                left_pts_s,
                "video_pts",
                l_path,
                "s",
                "container_timebase",
                th.jump_multiplier,
                l_vcount,
            )
            findings.extend(f_l)
        if right_pts_s and (
            video_report is None or video_report.layout == "separate"
        ):
            r_path = (
                video_report.right.path if (video_report and video_report.right) else "video_right"
            )
            right_rep, right_sec, f_r = _analyze_stream(
                "right",
                right_pts_s,
                "video_pts",
                r_path,
                "s",
                "container_timebase",
                th.jump_multiplier,
                r_vcount,
            )
            findings.extend(f_r)

    if left_rep is None and right_rep is None:
        findings.append(
            Finding(
                code="TS_MISSING",
                severity=Severity.WARN,
                category="timestamps",
                message="未找到外置时间戳文件且视频流未提供有效 PTS。",
            )
        )

    sync_rep: StereoSyncReport | None = None
    if len(left_sec) > 0 and len(right_sec) > 0:
        sync_rep, f_sync = _compute_stereo_sync(left_sec, right_sec, th.sync_warn_ms)
        findings.extend(f_sync)

    return TimestampReport(left=left_rep, right=right_rep, sync=sync_rep), findings
