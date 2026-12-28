"""Module 3: PyAV-based video metadata inspection, SBS/TB splitting, and black-border detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np

from dataset_tools.config import AuditConfig
from dataset_tools.discovery import DiscoveredAssets
from dataset_tools.models import (
    BlackBorderMetrics,
    CalibrationReport,
    Finding,
    Severity,
    VideoReport,
    VideoStreamReport,
)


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


def _scan_video_file(
    video_path: Path,
    sample_count: int,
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

    # Decode N uniformly sampled frames in a single sequential pass (accurate for all codecs)
    sampled_bgr: list[np.ndarray] = []
    total = int(meta["frame_count"])
    if total > 0 and sample_count > 0:
        n_pick = min(sample_count, total)
        target_indices = set(np.linspace(0, total - 1, num=n_pick, dtype=int).tolist())
        max_idx = max(target_indices)
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                if idx in target_indices:
                    sampled_bgr.append(frame.to_ndarray(format="bgr24"))
                if idx >= max_idx:
                    break

    return meta, pts_list, sampled_bgr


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
) -> VideoInspectionOutput:
    """Inspect left/right (or SBS/TB stereo) video streams, codec, pixel format, and black borders."""
    findings: list[Finding] = []
    th = config.thresholds
    layout = assets.layout

    if layout == "missing" or (assets.left_video is None and assets.right_video is None):
        findings.append(
            Finding(
                code="VIDEO_MISSING",
                severity=Severity.FAIL,
                category="video",
                message="未发现视频文件（可用 --left/--right 或 --stereo 手动指定）。",
            )
        )
        return VideoInspectionOutput(
            report=VideoReport(layout="missing"),
            findings=findings,
            left_pts_s=[],
            right_pts_s=[],
            resolved_layout="missing",
        )

    left_rep: VideoStreamReport | None = None
    right_rep: VideoStreamReport | None = None
    left_pts: list[float] = []
    right_pts: list[float] = []

    if layout in ("sbs", "tb") and assets.stereo_video is not None:
        try:
            meta, pts, frames_bgr = _scan_video_file(assets.stereo_video, th.black_border_samples)
        except (av.AVError, OSError, ValueError, RuntimeError) as exc:
            findings.append(
                Finding(
                    code="VIDEO_READ_ERROR",
                    severity=Severity.FAIL,
                    category="video",
                    message=f"读取双目视频失败 ({assets.stereo_video.name}): {exc}",
                )
            )
            return VideoInspectionOutput(
                report=VideoReport(layout=layout),
                findings=findings,
                left_pts_s=[],
                right_pts_s=[],
                resolved_layout=layout,
            )

        cw, ch = int(meta["width"]), int(meta["height"])
        # Refine auto-detected SBS vs TB using aspect ratio or calibration resolution
        if config.effective_layout() == "auto":
            if calib and calib.left:
                if cw == calib.left.width * 2 and ch == calib.left.height:
                    layout = "sbs"
                elif cw == calib.left.width and ch == calib.left.height * 2:
                    layout = "tb"
            elif ch / max(cw, 1) >= 1.35 and ch % 2 == 0:
                layout = "tb"

        ew = cw // 2 if layout == "sbs" else cw
        eh = ch // 2 if layout == "tb" else ch

        left_grays, right_grays = [], []
        for bgr in frames_bgr:
            l_bgr, r_bgr = split_stereo_frame(bgr, layout)
            left_grays.append(cv2.cvtColor(l_bgr, cv2.COLOR_BGR2GRAY))
            right_grays.append(cv2.cvtColor(r_bgr, cv2.COLOR_BGR2GRAY))

        l_bb = _aggregate_black_borders(
            left_grays, th.black_pixel_threshold, th.black_border_row_ratio, th.black_border_warn_px
        )
        r_bb = _aggregate_black_borders(
            right_grays, th.black_pixel_threshold, th.black_border_row_ratio, th.black_border_warn_px
        )
        left_rep = VideoStreamReport(
            path=str(assets.stereo_video),
            eye="left",
            layout=layout,
            frame_count=int(meta["frame_count"]),
            frame_count_source=str(meta["frame_count_source"]),
            codec=str(meta["codec"]),
            pixel_format=str(meta["pixel_format"]),
            container_width=cw,
            container_height=ch,
            eye_width=ew,
            eye_height=eh,
            avg_fps=meta["avg_fps"],  # type: ignore[arg-type]
            duration_s=meta["duration_s"],  # type: ignore[arg-type]
            is_vfr=bool(meta["is_vfr"]),
            black_borders=l_bb,
        )
        right_rep = VideoStreamReport(
            path=str(assets.stereo_video),
            eye="right",
            layout=layout,
            frame_count=int(meta["frame_count"]),
            frame_count_source=str(meta["frame_count_source"]),
            codec=str(meta["codec"]),
            pixel_format=str(meta["pixel_format"]),
            container_width=cw,
            container_height=ch,
            eye_width=ew,
            eye_height=eh,
            avg_fps=meta["avg_fps"],  # type: ignore[arg-type]
            duration_s=meta["duration_s"],  # type: ignore[arg-type]
            is_vfr=bool(meta["is_vfr"]),
            black_borders=r_bb,
        )
        left_pts = pts
        right_pts = list(pts)
    else:
        layout = "separate"
        for eye_name, vpath in (("left", assets.left_video), ("right", assets.right_video)):
            if vpath is None:
                findings.append(
                    Finding(
                        code=f"VIDEO_{eye_name.upper()}_MISSING",
                        severity=Severity.FAIL,
                        category="video",
                        message=f"缺少{eye_name}目视频文件。",
                    )
                )
                continue
            try:
                meta, pts, frames_bgr = _scan_video_file(vpath, th.black_border_samples)
            except (av.AVError, OSError, ValueError, RuntimeError) as exc:
                findings.append(
                    Finding(
                        code=f"VIDEO_{eye_name.upper()}_READ_ERROR",
                        severity=Severity.FAIL,
                        category="video",
                        message=f"读取{eye_name}目视频失败 ({vpath.name}): {exc}",
                    )
                )
                continue

            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
            bb = _aggregate_black_borders(
                grays, th.black_pixel_threshold, th.black_border_row_ratio, th.black_border_warn_px
            )
            rep = VideoStreamReport(
                path=str(vpath),
                eye=eye_name,
                layout="separate",
                frame_count=int(meta["frame_count"]),
                frame_count_source=str(meta["frame_count_source"]),
                codec=str(meta["codec"]),
                pixel_format=str(meta["pixel_format"]),
                container_width=int(meta["width"]),
                container_height=int(meta["height"]),
                eye_width=int(meta["width"]),
                eye_height=int(meta["height"]),
                avg_fps=meta["avg_fps"],  # type: ignore[arg-type]
                duration_s=meta["duration_s"],  # type: ignore[arg-type]
                is_vfr=bool(meta["is_vfr"]),
                black_borders=bb,
            )
            if eye_name == "left":
                left_rep = rep
                left_pts = pts
            else:
                right_rep = rep
                right_pts = pts

    # Cross-stream checks
    frame_diff: int | None = None
    if left_rep and right_rep:
        frame_diff = abs(left_rep.frame_count - right_rep.frame_count)
        if frame_diff > th.frame_diff_fail:
            findings.append(
                Finding(
                    code="VIDEO_FRAME_COUNT_MISMATCH",
                    severity=Severity.FAIL,
                    category="video",
                    message=(
                        f"左右视频帧数严重不一致：左={left_rep.frame_count}，右={right_rep.frame_count}"
                        f"（差 {frame_diff} 帧，阈值 {th.frame_diff_fail}）。"
                    ),
                )
            )
        elif frame_diff > 0:
            findings.append(
                Finding(
                    code="VIDEO_FRAME_COUNT_DIFF",
                    severity=Severity.WARN,
                    category="video",
                    message=(
                        f"左右视频帧数轻微不一致：左={left_rep.frame_count}，右={right_rep.frame_count}"
                        f"（差 {frame_diff} 帧）。"
                    ),
                )
            )
        if (left_rep.eye_width, left_rep.eye_height) != (right_rep.eye_width, right_rep.eye_height):
            findings.append(
                Finding(
                    code="VIDEO_EYE_RESOLUTION_MISMATCH",
                    severity=Severity.FAIL,
                    category="video",
                    message=(
                        f"左右视频分辨率不一致：左={left_rep.eye_width}x{left_rep.eye_height}，"
                        f"右={right_rep.eye_width}x{right_rep.eye_height}。"
                    ),
                )
            )

    # Check calibration resolution consistency
    res_matches_calib: bool | None = None
    if calib and calib.left and left_rep:
        res_matches_calib = (left_rep.eye_width, left_rep.eye_height) == (
            calib.left.width,
            calib.left.height,
        )
        if not res_matches_calib:
            findings.append(
                Finding(
                    code="VIDEO_CALIB_RES_MISMATCH",
                    severity=Severity.FAIL,
                    category="video",
                    message=(
                        f"视频单目分辨率 ({left_rep.eye_width}x{left_rep.eye_height}) "
                        f"与标定分辨率 ({calib.left.width}x{calib.left.height}) 不一致。"
                    ),
                )
            )

    # Black border & vignette findings
    for rep in (left_rep, right_rep):
        if rep is None:
            continue
        bb = rep.black_borders
        if bb.has_black_border:
            findings.append(
                Finding(
                    code=f"VIDEO_{rep.eye.upper()}_BLACK_BORDER",
                    severity=Severity.WARN,
                    category="video",
                    message=(
                        f"{rep.eye}目存在静态黑边：上={bb.top_px}px ({bb.top_pct}%)，"
                        f"下={bb.bottom_px}px ({bb.bottom_pct}%)，"
                        f"左={bb.left_px}px ({bb.left_pct}%)，"
                        f"右={bb.right_px}px ({bb.right_pct}%)。"
                    ),
                )
            )
        elif bb.corner_vignette_suspected:
            findings.append(
                Finding(
                    code=f"VIDEO_{rep.eye.upper()}_CORNER_VIGNETTE",
                    severity=Severity.WARN,
                    category="video",
                    message=f"{rep.eye}目四角明显偏暗（疑似鱼眼圆角暗角/镜头遮挡）。",
                )
            )

    return VideoInspectionOutput(
        report=VideoReport(
            layout=layout,
            left=left_rep,
            right=right_rep,
            frame_count_diff=frame_diff,
            resolution_matches_calib=res_matches_calib,
        ),
        findings=findings,
        left_pts_s=left_pts,
        right_pts_s=right_pts,
        resolved_layout=layout,
    )
