"""Module 4: Stage 2 timestamp auditing adapter over the unified `dataset_tools.common.timestamps` core."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.models import (
    Finding,
    Findings,
    StereoSyncReport,
    TimestampReport,
    TimestampStreamReport,
    VideoReport,
)
from dataset_tools.common.discovery import DiscoveredAssets
from dataset_tools.common.timestamps import (
    UNIT_SCALE_TO_SECONDS,
    analyze_stream,
    compute_stereo_sync,
    infer_unit_from_header,
    infer_unit_from_values,
    parse_timestamp_file,
)

# Thin compatibility aliases for internal/external callers importing legacy names.
_UNIT_SCALE_TO_SECONDS = UNIT_SCALE_TO_SECONDS
_infer_unit_from_header = infer_unit_from_header
_infer_unit_from_values = infer_unit_from_values
_analyze_stream = analyze_stream
_compute_stereo_sync = compute_stereo_sync


def _read_timestamp_file(
    path: Path,
) -> tuple[dict[str, list[float]], dict[str, str | None]]:
    """Full-file timestamp reader delegating to `dataset_tools.common.timestamps.parse_timestamp_file`."""
    res = parse_timestamp_file(path, max_total_bytes=None, max_rows=None, strict_schema=False)
    if res.status != "ok":
        raise ValueError(res.error or f"Unsupported or invalid timestamp file: {path.name}")
    return res.streams, res.unit_hints


def inspect_timestamps(
    assets: DiscoveredAssets,
    video_report: VideoReport | None,
    left_pts_s: list[float],
    right_pts_s: list[float],
    config: AuditConfig,
) -> tuple[TimestampReport, list[Finding]]:
    """Inspect external or container PTS timestamps for left/right cameras and sync drift."""
    findings = Findings()
    th = config.thresholds

    l_vcount = video_report.left.frame_count if (video_report and video_report.left) else None
    r_vcount = video_report.right.frame_count if (video_report and video_report.right) else None

    left_rep: TimestampStreamReport | None = None
    right_rep: TimestampStreamReport | None = None
    left_sec = np.array([], dtype=np.float64)
    right_sec = np.array([], dtype=np.float64)

    def _run_external(
        path: Path, label: str, vcount: int | None, err_code: str, err_label: str, *, prefer_side: str | None = None
    ) -> tuple[TimestampStreamReport | None, np.ndarray]:
        try:
            parsed, hints = _read_timestamp_file(path)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            findings.fail("timestamps", err_code, f"解析{err_label}时间戳文件失败 ({path.name}): {exc}")
            return None, np.array([], dtype=np.float64)
        key = prefer_side if (prefer_side and prefer_side in parsed) else ("shared" if "shared" in parsed else next(iter(parsed)))
        rep, sec, f_list = analyze_stream(
            label, parsed.get(key, []), "external_file", str(path),
            hints.get(key), None, th.jump_multiplier, vcount,
        )
        findings.extend(f_list)
        return rep, sec

    # Case 1: Separate external left/right timestamp files
    if assets.left_timestamps or assets.right_timestamps:
        if assets.left_timestamps:
            left_rep, left_sec = _run_external(
                assets.left_timestamps, "left", l_vcount, "TS_LEFT_PARSE_ERROR", "左目", prefer_side="left"
            )
        if assets.right_timestamps:
            right_rep, right_sec = _run_external(
                assets.right_timestamps, "right", r_vcount, "TS_RIGHT_PARSE_ERROR", "右目", prefer_side="right"
            )
    # Case 2: Shared external timestamp file (may contain 1 shared stream or 2 L/R streams)
    elif assets.shared_timestamps:
        try:
            parsed, hints = _read_timestamp_file(assets.shared_timestamps)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            findings.fail(
                "timestamps", "TS_PARSE_ERROR",
                f"解析时间戳文件失败 ({assets.shared_timestamps.name}): {exc}",
            )
        else:
            src_str = str(assets.shared_timestamps)
            if "left" in parsed and "right" in parsed:
                left_rep, left_sec, f_l = analyze_stream(
                    "left", parsed["left"], "external_file", src_str,
                    hints.get("left"), None, th.jump_multiplier, l_vcount,
                )
                right_rep, right_sec, f_r = analyze_stream(
                    "right", parsed["right"], "external_file", src_str,
                    hints.get("right"), None, th.jump_multiplier, r_vcount,
                )
                findings.extend(f_l)
                findings.extend(f_r)
            else:
                key = "shared" if "shared" in parsed else next(iter(parsed))
                left_rep, left_sec, f_s = analyze_stream(
                    "shared", parsed.get(key, []), "external_file", src_str,
                    hints.get(key), None, th.jump_multiplier, l_vcount,
                )
                findings.extend(f_s)
    # Case 3: Fallback to video container PTS
    else:
        if left_pts_s:
            l_path = video_report.left.path if (video_report and video_report.left) else "video_left"
            left_rep, left_sec, f_l = analyze_stream(
                "left", left_pts_s, "video_pts", l_path,
                "s", "container_timebase", th.jump_multiplier, l_vcount,
            )
            findings.extend(f_l)
        if right_pts_s and (video_report is None or video_report.layout == "separate"):
            r_path = video_report.right.path if (video_report and video_report.right) else "video_right"
            right_rep, right_sec, f_r = analyze_stream(
                "right", right_pts_s, "video_pts", r_path,
                "s", "container_timebase", th.jump_multiplier, r_vcount,
            )
            findings.extend(f_r)

    if left_rep is None and right_rep is None:
        findings.warn("timestamps", "TS_MISSING", "未找到外置时间戳文件且视频流未提供有效 PTS。")

    sync_rep: StereoSyncReport | None = None
    if len(left_sec) > 0 and len(right_sec) > 0:
        sync_rep, f_sync = compute_stereo_sync(left_sec, right_sec, th.sync_warn_ms)
        findings.extend(f_sync)

    return TimestampReport(left=left_rep, right=right_rep, sync=sync_rep), findings
