"""Module 3: PyAV-based video metadata inspection, SBS/TB splitting, and black-border detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np

from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.models import (
    BlackBorderMetrics,
    CalibrationReport,
    Finding,
    Findings,
    VideoReport,
    VideoStreamReport,
)
from dataset_tools.analysis.stereo.rectify_core import center_crop_box
from dataset_tools.common.discovery import DiscoveredAssets


@dataclass
class VideoInspectionOutput:
    report: VideoReport
    findings: list[Finding]
    left_pts_s: list[float]
    right_pts_s: list[float]
    resolved_layout: Literal["separate", "sbs", "tb", "missing"]


def split_stereo_frame(
    bgr: np.ndarray, layout: str
) -> tuple[np.ndarray, np.ndarray]:
    """Split a side-by-side or top-bottom stereo image into (left, right)."""
    h, w = bgr.shape[:2]
    if layout == "sbs":
        mid = w // 2
        return bgr[:, :mid].copy(), bgr[:, mid : mid * 2].copy()
    if layout == "tb":
        mid = h // 2
        return bgr[:mid, :].copy(), bgr[mid : mid * 2, :].copy()
    raise ValueError(f"split_stereo_frame only applies to sbs/tb, got {layout}")


def _measure_single_frame_borders(
    gray: np.ndarray, threshold: int, row_ratio: float
) -> tuple[int, int, int, int, float, float]:
    h, w = gray.shape
    dark = gray <= threshold
    row_dark = dark.mean(axis=1) >= row_ratio
    col_dark = dark.mean(axis=0) >= row_ratio

    def _leading_true(mask: np.ndarray) -> int:
        idx = np.flatnonzero(~mask)
        return int(idx[0]) if len(idx) > 0 else len(mask)

    top = _leading_true(row_dark)
    bottom = _leading_true(row_dark[::-1])
    left = _leading_true(col_dark)
    right = _leading_true(col_dark[::-1])

    # Corner vs center brightness for fisheye circular vignette detection
    ch, cw = max(8, h // 10), max(8, w // 10)
    corners = np.concatenate(
        [
            gray[:ch, :cw].ravel(),
            gray[:ch, -cw:].ravel(),
            gray[-ch:, :cw].ravel(),
            gray[-ch:, -cw:].ravel(),
        ]
    )
    center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    return top, bottom, left, right, float(corners.mean()), float(center.mean())


def _aggregate_black_borders(
    frames_gray: list[np.ndarray],
    threshold: int,
    row_ratio: float,
    warn_px: int,
) -> BlackBorderMetrics:
    if not frames_gray:
        return BlackBorderMetrics(pixel_threshold=threshold)

    h, w = frames_gray[0].shape
    non_blank = [g for g in frames_gray if float(g.mean()) > threshold + 2.0]
    target_frames = non_blank if non_blank else frames_gray

    tops, bottoms, lefts, rights = [], [], [], []
    corner_means, center_means = [], []
    for g in target_frames:
        t, b, l, r, c_mean, mid_mean = _measure_single_frame_borders(g, threshold, row_ratio)
        tops.append(t)
        bottoms.append(b)
        lefts.append(l)
        rights.append(r)
        corner_means.append(c_mean)
        center_means.append(mid_mean)

    # Static border must persist across all non-blank sampled frames (min across frames)
    top_px = int(min(tops))
    bottom_px = int(min(bottoms))
    left_px = int(min(lefts))
    right_px = int(min(rights))

    # Avoid misreporting an entirely black video as full-height border
    if top_px >= h // 2 and bottom_px >= h // 2:
        top_px = bottom_px = 0
    if left_px >= w // 2 and right_px >= w // 2:
        left_px = right_px = 0

    has_border = max(top_px, bottom_px, left_px, right_px) > warn_px

    avg_corner = float(np.mean(corner_means))
    avg_center = float(np.mean(center_means))
    ratio = (avg_corner / avg_center) if avg_center > 1.0 else None
    vignette = bool(
        not has_border
        and avg_center > 30.0
        and avg_corner < threshold
        and ratio is not None
        and ratio < 0.15
    )

    return BlackBorderMetrics(
        sample_count=len(frames_gray),
        pixel_threshold=threshold,
        top_px=top_px,
        bottom_px=bottom_px,
        left_px=left_px,
        right_px=right_px,
        top_pct=round(top_px / h * 100.0, 2) if h else 0.0,
        bottom_pct=round(bottom_px / h * 100.0, 2) if h else 0.0,
        left_pct=round(left_px / w * 100.0, 2) if w else 0.0,
        right_pct=round(right_px / w * 100.0, 2) if w else 0.0,
        has_black_border=has_border,
        corner_vignette_suspected=vignette,
        corner_to_center_ratio=round(ratio, 3) if ratio is not None else None,
    )


FrameCache = dict[Path, dict[int, np.ndarray]]


def candidate_indices(total: int, config: AuditConfig) -> set[int]:
    if total <= 0:
        return set()
    if config.frame_index is not None:
        return {max(0, min(config.frame_index, total - 1))}
    count = min(max(12, config.sample_count * 6), total)
    lo, hi = (int(total * 0.05), int(total * 0.95)) if total >= 20 else (0, total - 1)
    return set(np.linspace(lo, hi, num=count, dtype=int).tolist())


def _scan_video_file(
    video_path: Path,
    sample_count: int,
    config: AuditConfig,
    cache: FrameCache | None,
) -> tuple[dict[str, object], list[float], list[np.ndarray]]:
    """Scan packet count + PTS and decode N evenly-spaced frames via PyAV."""
    pts_list: list[float] = []
    meta: dict[str, object] = {}

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {video_path}")
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base is not None else None
        codec = stream.codec_context.name or "unknown"
        pix_fmt = stream.codec_context.pix_fmt or "unknown"
        width = int(stream.codec_context.width)
        height = int(stream.codec_context.height)
        avg_fps = float(stream.average_rate) if stream.average_rate else None
        duration_s = (
            float(stream.duration * stream.time_base)
            if (stream.duration is not None and stream.time_base is not None)
            else (float(container.duration) / 1_000_000.0 if container.duration else None)
        )

        packet_count = 0
        for packet in container.demux(stream):
            if packet.dts is None and packet.pts is None:
                continue
            packet_count += 1
            if packet.pts is not None and tb is not None:
                pts_list.append(float(packet.pts) * tb)
            elif packet.dts is not None and tb is not None:
                pts_list.append(float(packet.dts) * tb)

        pts_list.sort()
        frame_count = packet_count if packet_count > 0 else int(stream.frames or 0)
        count_source = "packet_scan" if packet_count > 0 else "metadata"

        is_vfr = False
        if len(pts_list) >= 4:
            dts = np.diff(np.asarray(pts_list, dtype=float))
            pos_dts = dts[dts > 0]
            if len(pos_dts) >= 3:
                med = float(np.median(pos_dts))
                if med > 0 and (float(np.std(pos_dts)) / med > 0.05):
                    is_vfr = True
                if duration_s is None:
                    duration_s = float(pts_list[-1] - pts_list[0])
                if avg_fps is None and med > 0:
                    avg_fps = 1.0 / med

        meta = {
            "codec": codec,
            "pixel_format": pix_fmt,
            "width": width,
            "height": height,
            "frame_count": frame_count,
            "frame_count_source": count_source,
            "avg_fps": round(avg_fps, 3) if avg_fps is not None else None,
            "duration_s": round(duration_s, 3) if duration_s is not None else None,
            "is_vfr": is_vfr,
        }

    count = max(0, min(sample_count, frame_count))
    borders = set(np.linspace(0, frame_count - 1, num=count, dtype=int).tolist())
    candidates = candidate_indices(frame_count, config) if cache is not None else set()
    frames = decode_frames_by_indices(video_path, borders | candidates)
    if cache is not None:
        cache[video_path] = {i: frames[i] for i in candidates if i in frames}
    return meta, pts_list, [frames[i] for i in sorted(borders) if i in frames]


def decode_frames_by_indices(
    video_path: Path, indices: set[int]
) -> dict[int, np.ndarray]:
    """Decode specific 0-based frame indices from a video via PyAV."""
    if not indices:
        return {}
    max_idx = max(indices)
    out: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for idx, frame in enumerate(container.decode(stream)):
            if idx in indices:
                out[idx] = frame.to_ndarray(format="bgr24")
            if idx >= max_idx or len(out) == len(indices):
                break
    return out


def inspect_videos(
    assets: DiscoveredAssets,
    calib: CalibrationReport | None,
    config: AuditConfig,
    cache: FrameCache | None = None,
) -> VideoInspectionOutput:
    """Inspect left/right (or SBS/TB stereo) video streams, codec, pixel format, and black borders."""
    findings = Findings()
    th = config.thresholds
    layout = assets.layout

    if layout == "missing" or (assets.left_video is None and assets.right_video is None):
        findings.fail("video", "VIDEO_MISSING", "未发现视频文件（可用 --left/--right 或 --stereo 手动指定）。")
        return VideoInspectionOutput(
            report=VideoReport(layout="missing"),
            findings=findings,
            left_pts_s=[],
            right_pts_s=[],
            resolved_layout="missing",
        )

    reports = {}
    timestamps = {}
    combined = layout in ("sbs", "tb") and assets.stereo_video is not None
    if combined:
        sources = [("stereo", assets.stereo_video)]
    else:
        layout = "separate"
        sources = [("left", assets.left_video), ("right", assets.right_video)]

    for name, path in sources:
        if path is None:
            findings.fail("video", f"VIDEO_{name.upper()}_MISSING", f"缺少{name}目视频文件。")
            continue
        try:
            meta, pts, frames = _scan_video_file(path, th.black_border_samples, config, cache)
        except (av.error.FFmpegError, OSError, ValueError, RuntimeError) as exc:
            prefix = "VIDEO" if combined else f"VIDEO_{name.upper()}"
            label = "双目" if combined else f"{name}目"
            findings.fail("video", f"{prefix}_READ_ERROR", f"读取{label}视频失败 ({path.name}): {exc}")
            continue

        cw, ch = int(meta.pop("width")), int(meta.pop("height"))
        if combined and config.effective_layout() == "auto":
            if calib and calib.left:
                if (cw, ch) == (calib.left.width * 2, calib.left.height):
                    layout = "sbs"
                elif (cw, ch) == (calib.left.width, calib.left.height * 2):
                    layout = "tb"
            elif ch / max(cw, 1) >= 1.35 and ch % 2 == 0:
                layout = "tb"

        eyes = ("left", "right") if combined else (name,)
        grays = {eye: [] for eye in eyes}
        for frame in frames:
            views = split_stereo_frame(frame, layout) if combined else (frame,)
            for eye, view in zip(eyes, views, strict=True):
                grays[eye].append(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY))
        for eye in eyes:
            timestamps[eye] = pts
            reports[eye] = VideoStreamReport(
                path=str(path), eye=eye, layout=layout, **meta,
                container_width=cw, container_height=ch,
                eye_width=cw // 2 if layout == "sbs" else cw,
                eye_height=ch // 2 if layout == "tb" else ch,
                black_borders=_aggregate_black_borders(
                    grays[eye], th.black_pixel_threshold, th.black_border_row_ratio,
                    th.black_border_warn_px,
                ),
            )

        del frames, grays

    left_rep, right_rep = reports.get("left"), reports.get("right")
    left_pts, right_pts = timestamps.get("left", []), timestamps.get("right", [])
    if combined:
        right_pts = list(right_pts)

    # Cross-stream checks
    frame_diff: int | None = None
    if left_rep and right_rep:
        frame_diff = abs(left_rep.frame_count - right_rep.frame_count)
        if frame_diff > th.frame_diff_fail:
            findings.fail(
                "video", "VIDEO_FRAME_COUNT_MISMATCH",
                f"左右视频帧数严重不一致：左={left_rep.frame_count}，右={right_rep.frame_count}"
                f"（差 {frame_diff} 帧，阈值 {th.frame_diff_fail}）。",
            )
        elif frame_diff > 0:
            findings.warn(
                "video", "VIDEO_FRAME_COUNT_DIFF",
                f"左右视频帧数轻微不一致：左={left_rep.frame_count}，右={right_rep.frame_count}"
                f"（差 {frame_diff} 帧）。",
            )
        if (left_rep.eye_width, left_rep.eye_height) != (right_rep.eye_width, right_rep.eye_height):
            findings.fail(
                "video", "VIDEO_EYE_RESOLUTION_MISMATCH",
                f"左右视频分辨率不一致：左={left_rep.eye_width}x{left_rep.eye_height}，"
                f"右={right_rep.eye_width}x{right_rep.eye_height}。",
            )

    # Check calibration resolution consistency
    res_matches_calib: bool | None = None
    crop_box: list[int] | None = None
    if calib and calib.left and left_rep:
        calib_w, calib_h = int(calib.left.width), int(calib.left.height)
        res_matches_calib = (left_rep.eye_width, left_rep.eye_height) == (calib_w, calib_h)
        if not res_matches_calib:
            eyes_same_size = bool(
                right_rep is not None
                and (left_rep.eye_width, left_rep.eye_height)
                == (right_rep.eye_width, right_rep.eye_height)
            )
            can_crop = (
                eyes_same_size
                and calib_w > 0
                and calib_h > 0
                and left_rep.eye_width >= calib_w
                and left_rep.eye_height >= calib_h
            )
            if can_crop:
                x0, y0, cw, ch = center_crop_box(
                    left_rep.eye_width, left_rep.eye_height, calib_w, calib_h
                )
                crop_box = [x0, y0, cw, ch]
            else:
                findings.fail(
                    "video", "VIDEO_CALIB_RES_MISMATCH",
                    f"视频单目分辨率 ({left_rep.eye_width}x{left_rep.eye_height}) "
                    f"与标定分辨率 ({calib.left.width}x{calib.left.height}) 不一致。",
                )

    # Black border & vignette findings
    for rep in (left_rep, right_rep):
        if rep is None:
            continue
        bb = rep.black_borders
        if bb.has_black_border:
            findings.warn(
                "video", f"VIDEO_{rep.eye.upper()}_BLACK_BORDER",
                f"{rep.eye}目存在静态黑边：上={bb.top_px}px ({bb.top_pct}%)，"
                f"下={bb.bottom_px}px ({bb.bottom_pct}%)，"
                f"左={bb.left_px}px ({bb.left_pct}%)，"
                f"右={bb.right_px}px ({bb.right_pct}%)。",
            )
        elif bb.corner_vignette_suspected:
            findings.warn(
                "video", f"VIDEO_{rep.eye.upper()}_CORNER_VIGNETTE",
                f"{rep.eye}目四角明显偏暗（疑似鱼眼圆角暗角/镜头遮挡）。",
            )

    return VideoInspectionOutput(
        report=VideoReport(
            layout=layout,
            left=left_rep,
            right=right_rep,
            frame_count_diff=frame_diff,
            resolution_matches_calib=res_matches_calib,
            center_crop_box=crop_box,
        ),
        findings=findings,
        left_pts_s=left_pts,
        right_pts_s=right_pts,
        resolved_layout=layout,
    )
