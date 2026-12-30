"""Stereo video rectification export for a future ``dtools stereo rectify`` command."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import av
import cv2
import numpy as np
import yaml
from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from dataset_tools.analysis.stereo.calibration import inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.models import CalibrationReport
from dataset_tools.analysis.stereo.rectify_core import (
    apply_crop,
    build_rectification,
    center_crop_box,
    common_valid_roi,
)
from dataset_tools.analysis.stereo.video import split_stereo_frame
from dataset_tools.common.discovery import VIDEO_EXTENSIONS, discover_assets
from dataset_tools.common.findings import Finding, Severity
from dataset_tools.convert.lerobot.convert_io import (
    cleanup_dir,
    make_staging_dir,
    publish_converted_dataset,
    update_video_feature_meta,
    write_json_atomic,
)
from dataset_tools.convert.lerobot.schema import video_feature_meta
from dataset_tools.convert.lerobot.video import canonical_codec_name, probe_video
from dataset_tools.report._common import make_table

PLAIN_OUTPUT_FILES = ("left_rectified.mp4", "right_rectified.mp4", "rectify_metadata.json")
_LAYOUTS = {"auto", "separate", "sbs", "tb"}
_EXTRINSICS = {"auto", "T_rl", "T_lr"}
_UNITS = {"auto", "m", "mm"}
_420_FORMATS = {
    "yuv420p",
    "yuvj420p",
    "yuv420p10le",
    "yuv420p10be",
    "nv12",
    "nv21",
    "p010le",
}
_VIDEO_EXTS = {ext.lower() for ext in VIDEO_EXTENSIONS} | {".mp4", ".mkv", ".avi", ".mov"}
_CALIB_NAME_RE = re.compile(r"(calib|camchain|stereo_calib)", re.IGNORECASE)
_CALIB_DIR_EXTS = {".yaml", ".yml", ".json", ".xml", ".txt"}
_YAML_JSON_EXTS = {".yaml", ".yml", ".json"}
_CRF_CODECS = {"libx264", "libx265", "h264", "hevc", "x264", "x265"}


class StereoRectifyReport(BaseModel):
    """Structured result of ``rectify_stereo``."""

    mode: Literal["plain", "lerobot"]
    source_path: str
    output_dir: str
    layout: str
    crop_box: list[int]
    valid_roi: list[int]
    roi_crop_applied: bool
    output_size: list[int]
    R1: list[list[float]] | None = None
    R2: list[list[float]] | None = None
    P1: list[list[float]] | None = None
    P2: list[list[float]] | None = None
    baseline_m: float | None = None
    frame_count: int
    fps: float | None = None
    encoding: dict[str, Any] = Field(default_factory=dict)
    source_paths: dict[str, str | None] = Field(default_factory=dict)
    calibration: dict[str, Any] = Field(default_factory=dict)
    alpha: float = 0.0
    even_trim: list[int] = Field(default_factory=lambda: [0, 0])
    left_output: str | None = None
    right_output: str | None = None
    metadata_path: str | None = None
    pair: dict[str, str] | None = None
    videos: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    rectified_calibration: str | None = None
    original_calibration_kept_as: str | None = None


def rectify_stereo(
    path,
    output_dir=None,
    *,
    calib_path=None,
    left_video=None,
    right_video=None,
    stereo_video=None,
    layout="auto",
    extrinsics_convention="auto",
    translation_unit="auto",
    alpha=0.0,
    crop_valid_roi=False,
    vcodec="libx264",
    pix_fmt="yuv420p",
    crf=18,
    overwrite=False,
) -> StereoRectifyReport:
    """Rectify a stereo source and write a standardized copy.

    ``path`` may be a plain stereo directory, a combined stereo video file, or a
    LeRobot dataset root containing ``meta/info.json``. Sources are never modified.
    """
    src = Path(path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"输入路径不存在: {src}")
    _validate_options(layout, extrinsics_convention, translation_unit, alpha, crf, vcodec, pix_fmt)

    dst = _default_output_dir(src) if output_dir is None else Path(output_dir).expanduser().resolve()
    _assert_safe_output(src, dst)
    if dst.exists() and not overwrite:
        raise FileExistsError(f"输出目录已存在: {dst}（如需覆盖请使用 --overwrite）")

    encode = {
        "vcodec": str(vcodec),
        "pix_fmt": str(pix_fmt),
        "crf": int(crf),
        "codec": canonical_codec_name(str(vcodec)),
    }
    if src.is_dir() and (src / "meta" / "info.json").is_file():
        return _rectify_lerobot(
            src,
            dst,
            calib_path=calib_path,
            left_video=left_video,
            right_video=right_video,
            stereo_video=stereo_video,
            extrinsics_convention=extrinsics_convention,
            translation_unit=translation_unit,
            alpha=float(alpha),
            crop_valid_roi=bool(crop_valid_roi),
            encode=encode,
            overwrite=bool(overwrite),
        )
    return _rectify_plain(
        src,
        dst,
        calib_path=calib_path,
        left_video=left_video,
        right_video=right_video,
        stereo_video=stereo_video,
        layout=str(layout),
        extrinsics_convention=str(extrinsics_convention),
        translation_unit=str(translation_unit),
        alpha=float(alpha),
        crop_valid_roi=bool(crop_valid_roi),
        encode=encode,
        overwrite=bool(overwrite),
    )


def render_rectify_report(report: StereoRectifyReport, console: Console | None = None) -> None:
    """Print a Chinese terminal summary of a stereo rectification export."""
    con = console or Console()
    mode_label = "LeRobot 数据集" if report.mode == "lerobot" else "普通双目视频"
    con.print(
        Panel(
            f"[bold]{escape(Path(report.source_path).name)}[/bold]  |  模式: {mode_label}\n"
            f"源路径: {escape(report.source_path)}\n"
            f"输出目录: {escape(report.output_dir)}\n"
            f"布局: {report.layout}  |  帧数: {report.frame_count}  |  "
            f"fps: {report.fps if report.fps is not None else '-'}\n"
            f"输出尺寸: {report.output_size[0]}x{report.output_size[1]}  |  "
            f"ROI 裁剪: {'是' if report.roi_crop_applied else '否'}",
            title="双目校正导出",
            border_style="cyan",
        )
    )
    table = make_table("校正结果", ["项目", "值"])
    table.add_row("中心裁剪框 (x,y,w,h)", ",".join(str(v) for v in report.crop_box))
    table.add_row("有效 ROI (x,y,w,h)", ",".join(str(v) for v in report.valid_roi))
    table.add_row(
        "基线",
        f"{report.baseline_m:.5f} m" if report.baseline_m is not None else "-",
    )
    enc = report.encoding
    table.add_row(
        "编码",
        f"{enc.get('vcodec', '-')} / {enc.get('pix_fmt', '-')} / crf={enc.get('crf', '-')}",
    )
    cal = report.calibration
    table.add_row(
        "标定",
        f"{cal.get('camera_model', '-')} / {cal.get('distortion_model', '-')} "
        f"({cal.get('rectify_backend') or '-'})",
    )
    if report.pair:
        table.add_row(
            "左右特征",
            f"{escape(str(report.pair.get('left')))} / {escape(str(report.pair.get('right')))}",
        )
    if report.left_output:
        table.add_row("左目输出", escape(report.left_output))
    if report.right_output:
        table.add_row("右目输出", escape(report.right_output))
    if report.metadata_path:
        table.add_row("元数据", escape(report.metadata_path))
    con.print(table)
    if report.notes:
        for note in report.notes:
            con.print(f"[yellow]{escape(note)}[/yellow]")
    con.print("[bold green]双目校正导出完成。[/bold green]")


def _validate_options(
    layout: str,
    extrinsics_convention: str,
    translation_unit: str,
    alpha: float,
    crf: int,
    vcodec: str,
    pix_fmt: str,
) -> None:
    if layout not in _LAYOUTS:
        raise ValueError(f"layout 必须是 auto/separate/sbs/tb，收到 {layout!r}")
    if extrinsics_convention not in _EXTRINSICS:
        raise ValueError(
            f"extrinsics_convention 必须是 auto/T_rl/T_lr，收到 {extrinsics_convention!r}"
        )
    if translation_unit not in _UNITS:
        raise ValueError(f"translation_unit 必须是 auto/m/mm，收到 {translation_unit!r}")
    if not np.isfinite(alpha) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"校正 alpha 必须在 [0, 1]，收到 {alpha!r}")
    if isinstance(crf, bool) or not isinstance(crf, (int, np.integer)):
        raise ValueError(f"crf 必须是整数，收到 {crf!r}")  # noqa: TRY004
    _validate_encoder(str(vcodec), str(pix_fmt), int(crf))


def _validate_encoder(vcodec: str, pix_fmt: str, crf: int) -> None:
    name = vcodec.strip()
    fmt = pix_fmt.strip()
    if not name:
        raise ValueError("编码器不能为空")
    if not fmt:
        raise ValueError("像素格式不能为空")
    try:
        codec = av.codec.Codec(name, "w")
    except Exception as exc:
        raise ValueError(f"未知编码器: {name}") from exc
    if codec.type != "video":
        raise ValueError(f"编码器 {name} 不是视频编码器")
    try:
        av.video.format.VideoFormat(fmt)
    except ValueError as exc:
        raise ValueError(f"未知像素格式: {fmt}") from exc
    supported = codec.video_formats
    if supported is not None and fmt not in {item.name for item in supported}:
        raise ValueError(f"编码器 {name} 不支持像素格式 {fmt}")
    codec_key = name.lower()
    if codec_key in _CRF_CODECS or codec.name.lower() in {"libx264", "libx265"}:
        if not 0 <= crf <= 51:
            raise ValueError(f"crf 必须在 [0, 51]，收到 {crf}")
    elif crf < 0:
        raise ValueError(f"crf 必须是非负整数，收到 {crf}")


def _default_output_dir(src: Path) -> Path:
    name = src.stem if src.is_file() else src.name
    return (src.parent / f"{name}_rectified").resolve()


def _assert_safe_output(src: Path, dst: Path) -> None:
    src_r = src.resolve()
    dst_r = dst.resolve()
    if dst_r == src_r:
        raise ValueError(f"输出目录不能等于源路径: {dst_r}")
    if src_r.is_dir() and (src_r in dst_r.parents or dst_r in src_r.parents):
        raise ValueError(f"输出目录不能位于或包含源目录: 输出={dst_r}，源={src_r}")
    if src_r.is_file() and (dst_r in src_r.parents or src_r.is_relative_to(dst_r)):
        raise ValueError(f"输出目录不能位于或包含源文件: 输出={dst_r}，源={src_r}")


def _audit_config(
    *,
    calib_path: Path | None,
    left_video: Path | None,
    right_video: Path | None,
    stereo_video: Path | None,
    layout: str,
    extrinsics_convention: str,
    translation_unit: str,
) -> AuditConfig:
    return AuditConfig(
        calib_path=calib_path,
        left_video=left_video,
        right_video=right_video,
        stereo_video=stereo_video,
        stereo_layout=layout,  # type: ignore[arg-type]
        extrinsics_convention=extrinsics_convention,  # type: ignore[arg-type]
        translation_unit=translation_unit,  # type: ignore[arg-type]
    )


def _resolve_optional(root: Path | None, value: Any) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path.resolve()
    if root is not None:
        return (root / path).resolve()
    return path.resolve()


def _assert_sources_outside_dst(dst: Path, paths: list[Path | None]) -> None:
    dst_r = dst.resolve()
    for path in paths:
        if path is None:
            continue
        resolved = path.resolve()
        if resolved == dst_r or resolved.is_relative_to(dst_r):
            raise ValueError(f"源文件位于输出目录内，拒绝覆盖源数据: {resolved}")


def _chmod_published_dir(dst: Path) -> None:
    if dst.is_dir():
        dst.chmod(0o755)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _cfr_time_base(fps: float) -> Fraction:
    fps_frac = Fraction(fps).limit_denominator(10000)
    if fps_frac <= 0:
        fps_frac = Fraction(30, 1)
    return Fraction(1, 1) / fps_frac


def _require_calibration(
    calib_file: Path | None, config: AuditConfig
) -> tuple[CalibrationReport, list[Finding]]:
    report, findings = inspect_calibration(calib_file, config)
    fail_msgs = [f.message for f in findings if f.severity == Severity.FAIL]
    if fail_msgs:
        raise ValueError("；".join(fail_msgs))
    if report is None or not report.rectifiable or report.left is None or report.right is None:
        extra = [
            f.message
            for f in findings
            if f.code in {"CALIB_MISSING_EXTRINSICS", "CALIB_MODEL_NOT_OPENCV_RECTIFIABLE"}
        ]
        if extra:
            raise ValueError("；".join(extra))
        raise ValueError("标定无法用于双目校正")
    if (report.left.width, report.left.height) != (report.right.width, report.right.height):
        raise ValueError(
            f"左右目标定分辨率不一致: 左={report.left.width}x{report.left.height}，"
            f"右={report.right.width}x{report.right.height}"
        )
    return report, findings


def _probe_stream(path: Path) -> dict[str, Any]:
    try:
        probe = probe_video(path)
    except (OSError, ValueError, av.FFmpegError) as exc:
        raise RuntimeError(f"无法读取视频 {path}: {exc}") from exc
    if probe.width <= 0 or probe.height <= 0:
        raise ValueError(f"视频分辨率无效: {path}")
    fps = float(probe.avg_fps) if probe.avg_fps else None
    return {
        "path": path,
        "width": int(probe.width),
        "height": int(probe.height),
        "fps": fps,
        "frame_count": int(probe.frame_count),
        "codec": probe.codec,
        "pix_fmt": probe.pix_fmt,
    }


def _refine_combined_layout(
    layout: str,
    width: int,
    height: int,
    calib: CalibrationReport | None,
    requested: str,
) -> str:
    if requested in {"sbs", "tb"}:
        return requested
    if calib is not None and calib.left is not None:
        if (width, height) == (calib.left.width * 2, calib.left.height):
            return "sbs"
        if (width, height) == (calib.left.width, calib.left.height * 2):
            return "tb"
        # Center-crop case: combined frame larger than 2x calibration.
        if width >= calib.left.width * 2 and height >= calib.left.height and width >= height:
            return "sbs"
        if height >= calib.left.height * 2 and width >= calib.left.width:
            return "tb"
    if layout in {"sbs", "tb"}:
        if layout == "sbs" and height / max(width, 1) >= 1.35 and height % 2 == 0:
            return "tb"
        return layout
    if height / max(width, 1) >= 1.35 and height % 2 == 0:
        return "tb"
    return "sbs"


def _eye_size(width: int, height: int, layout: str) -> tuple[int, int]:
    if layout == "sbs":
        return width // 2, height
    if layout == "tb":
        return width, height // 2
    return width, height


def _is_420(pix_fmt: str) -> bool:
    fmt = pix_fmt.lower()
    return fmt in _420_FORMATS or "420" in fmt


def _prepare_geometry(
    calib: CalibrationReport,
    eye_w: int,
    eye_h: int,
    *,
    alpha: float,
    crop_valid_roi: bool,
    pix_fmt: str,
) -> dict[str, Any]:
    assert calib.left is not None
    try:
        crop = center_crop_box(eye_w, eye_h, calib.left.width, calib.left.height)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    img_size = (calib.left.width, calib.left.height)
    try:
        rect = build_rectification(calib, img_size, alpha=alpha, compute_maps=True)
    except (ValueError, RuntimeError, cv2.error) as exc:
        raise RuntimeError(f"构建校正映射失败: {exc}") from exc
    if rect.maps is None:
        raise RuntimeError("校正后端未返回重映射表，无法导出校正视频")

    valid_roi = common_valid_roi(rect.maps, img_size)
    vx, vy, vw, vh = valid_roi
    if vw <= 0 or vh <= 0:
        raise ValueError("左右目校正后没有可用的共同有效区域")

    out_w, out_h = img_size
    roi_applied = False
    trim_w = trim_h = 0
    P1 = None if rect.P1 is None else np.asarray(rect.P1, dtype=np.float64).copy()
    P2 = None if rect.P2 is None else np.asarray(rect.P2, dtype=np.float64).copy()
    crop_x = crop_y = 0
    if crop_valid_roi:
        crop_x, crop_y, out_w, out_h = vx, vy, vw, vh
        roi_applied = True
        if _is_420(pix_fmt):
            if out_w % 2:
                out_w -= 1
                trim_w = 1
            if out_h % 2:
                out_h -= 1
                trim_h = 1
        if out_w <= 0 or out_h <= 0:
            raise ValueError("有效 ROI 在对齐到偶数尺寸后为空，无法编码")
        if P1 is not None:
            P1[0, 2] -= crop_x
            P1[1, 2] -= crop_y
        if P2 is not None:
            P2[0, 2] -= crop_x
            P2[1, 2] -= crop_y
    elif _is_420(pix_fmt) and (out_w % 2 or out_h % 2):
        raise ValueError(
            f"输出尺寸 {out_w}x{out_h} 为奇数，{pix_fmt} 需要偶数宽高；"
            "请使用 --crop-valid-roi，或改用非 4:2:0 像素格式"
        )

    baseline = calib.baseline_m
    if P2 is not None and P2[0, 0] != 0:
        baseline = abs(float(P2[0, 3]) / float(P2[0, 0]))
    elif baseline is None:
        baseline = None

    return {
        "center_crop": crop,
        "valid_roi": valid_roi,
        "roi_crop_applied": roi_applied,
        "roi_box": (crop_x, crop_y, out_w, out_h),
        "output_size": (out_w, out_h),
        "even_trim": (trim_w, trim_h),
        "maps": rect.maps,
        "R1": None if rect.R1 is None else np.asarray(rect.R1, dtype=np.float64),
        "R2": None if rect.R2 is None else np.asarray(rect.R2, dtype=np.float64),
        "P1": P1,
        "P2": P2,
        "backend": rect.backend,
        "baseline_m": baseline,
        "img_size": img_size,
    }


def _rectify_eye(frame: np.ndarray, geom: dict[str, Any], maps_xy: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    cropped = apply_crop(frame, geom["center_crop"])
    rectified = cv2.remap(
        cropped, maps_xy[0], maps_xy[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    if geom["roi_crop_applied"]:
        x, y, w, h = geom["roi_box"]
        rectified = rectified[y : y + h, x : x + w]
    return rectified


def _mat_list(mat: np.ndarray | None) -> list[list[float]] | None:
    if mat is None:
        return None
    return np.asarray(mat, dtype=np.float64).tolist()


def _open_encoder(
    dest: Path,
    *,
    width: int,
    height: int,
    fps: float,
    vcodec: str,
    pix_fmt: str,
    crf: int,
    time_base: Fraction | None,
) -> tuple[Any, Any, Fraction]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fps_frac = Fraction(fps).limit_denominator(10000) if fps and fps > 0 else Fraction(30, 1)
    try:
        container = av.open(str(dest), mode="w")
        stream = container.add_stream(vcodec, rate=fps_frac)
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = pix_fmt
        tb = time_base if time_base is not None else _cfr_time_base(float(fps_frac))
        stream.time_base = tb
        stream.codec_context.time_base = tb
        options: dict[str, str] = {}
        codec_lower = stream.codec_context.codec.name.lower()
        if codec_lower in {"libx264", "libx265", "libsvtav1"}:
            options["crf"] = str(crf)
            if codec_lower != "libsvtav1":
                options["preset"] = "fast"
        if options:
            stream.codec_context.options = options
    except (OSError, ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"无法创建输出视频 {dest}: {exc}") from exc
    return container, stream, tb


def _encode_frame(container: Any, stream: Any, bgr: np.ndarray, pix_fmt: str, pts: int | None, tb: Fraction) -> None:
    try:
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        if pix_fmt:
            frame = frame.reformat(format=pix_fmt)
        if pts is not None:
            frame.pts = int(pts)
            frame.time_base = tb
        for packet in stream.encode(frame):
            container.mux(packet)
    except (OSError, ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"编码或封装视频失败: {exc}") from exc


def _close_encoder(container: Any, stream: Any) -> None:
    try:
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    except (OSError, ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"编码或封装视频失败: {exc}") from exc


def _iter_decoded(path: Path) -> Iterator[tuple[int, Any, np.ndarray, Fraction | None]]:
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"文件中没有视频流: {path}")
            stream = container.streams.video[0]
            tb = stream.time_base
            for idx, frame in enumerate(container.decode(stream)):
                yield idx, frame, frame.to_ndarray(format="bgr24"), tb
    except (OSError, ValueError, av.FFmpegError) as exc:
        raise RuntimeError(f"解码视频失败 ({path}): {exc}") from exc


def _fps_or_default(left_fps: float | None, right_fps: float | None) -> float:
    if left_fps and right_fps and abs(left_fps - right_fps) > max(0.05, 0.02 * max(left_fps, right_fps)):
        raise ValueError(f"左右视频帧率不一致: 左={left_fps}，右={right_fps}")
    fps = left_fps or right_fps
    if fps is None or fps <= 0:
        raise ValueError("无法确定视频帧率")
    return float(fps)


def _write_pair_videos(
    *,
    left_src: Path | None,
    right_src: Path | None,
    stereo_src: Path | None,
    layout: str,
    left_dst: Path,
    right_dst: Path,
    geom: dict[str, Any],
    encode: dict[str, Any],
) -> tuple[int, float]:
    maps = geom["maps"]
    left_maps = (maps[0], maps[1])
    right_maps = (maps[2], maps[3])
    out_w, out_h = geom["output_size"]
    pix_fmt = encode["pix_fmt"]

    left_tmp = left_dst.with_name(f".{left_dst.stem}.tmp.mp4")
    right_tmp = right_dst.with_name(f".{right_dst.stem}.tmp.mp4")
    left_container = right_container = None
    left_stream = right_stream = None
    written = 0
    fps = 30.0
    try:
        if layout in {"sbs", "tb"}:
            if stereo_src is None:
                raise ValueError("缺少合并双目视频")
            meta = _probe_stream(stereo_src)
            fps = _fps_or_default(meta["fps"], meta["fps"])
            cfr_tb = _cfr_time_base(fps)
            for idx, _frame, bgr, _tb in _iter_decoded(stereo_src):
                if left_container is None:
                    left_container, left_stream, left_tb = _open_encoder(
                        left_tmp,
                        width=out_w,
                        height=out_h,
                        fps=fps,
                        vcodec=encode["vcodec"],
                        pix_fmt=pix_fmt,
                        crf=encode["crf"],
                        time_base=cfr_tb,
                    )
                    right_container, right_stream, right_tb = _open_encoder(
                        right_tmp,
                        width=out_w,
                        height=out_h,
                        fps=fps,
                        vcodec=encode["vcodec"],
                        pix_fmt=pix_fmt,
                        crf=encode["crf"],
                        time_base=cfr_tb,
                    )
                left_img, right_img = split_stereo_frame(bgr, layout)
                left_out = _rectify_eye(left_img, geom, left_maps)
                right_out = _rectify_eye(right_img, geom, right_maps)
                _encode_frame(left_container, left_stream, left_out, pix_fmt, idx, left_tb)
                _encode_frame(right_container, right_stream, right_out, pix_fmt, idx, right_tb)
                written += 1
        else:
            if left_src is None or right_src is None:
                raise ValueError("缺少左目或右目视频")
            left_meta = _probe_stream(left_src)
            right_meta = _probe_stream(right_src)
            fps = _fps_or_default(left_meta["fps"], right_meta["fps"])
            left_iter = _iter_decoded(left_src)
            right_iter = _iter_decoded(right_src)
            cfr_tb = _cfr_time_base(fps)
            left_tb = right_tb = cfr_tb
            while True:
                left_item = next(left_iter, None)
                right_item = next(right_iter, None)
                if left_item is None and right_item is None:
                    break
                if left_item is None or right_item is None:
                    left_n = written if left_item is None else written + 1
                    right_n = written if right_item is None else written + 1
                    # Count remaining frames for a clear mismatch error.
                    if left_item is not None:
                        left_n += sum(1 for _ in left_iter)
                    if right_item is not None:
                        right_n += sum(1 for _ in right_iter)
                    raise ValueError(
                        f"左右视频帧数不一致: 左={left_n}，右={right_n}，已中止导出且不会丢帧"
                    )
                _, _left_frame, left_bgr, _ltb = left_item
                _, _right_frame, right_bgr, _rtb = right_item
                if left_container is None:
                    left_container, left_stream, left_tb = _open_encoder(
                        left_tmp,
                        width=out_w,
                        height=out_h,
                        fps=fps,
                        vcodec=encode["vcodec"],
                        pix_fmt=pix_fmt,
                        crf=encode["crf"],
                        time_base=cfr_tb,
                    )
                    right_container, right_stream, right_tb = _open_encoder(
                        right_tmp,
                        width=out_w,
                        height=out_h,
                        fps=fps,
                        vcodec=encode["vcodec"],
                        pix_fmt=pix_fmt,
                        crf=encode["crf"],
                        time_base=cfr_tb,
                    )
                left_out = _rectify_eye(left_bgr, geom, left_maps)
                right_out = _rectify_eye(right_bgr, geom, right_maps)
                _encode_frame(left_container, left_stream, left_out, pix_fmt, written, left_tb)
                _encode_frame(right_container, right_stream, right_out, pix_fmt, written, right_tb)
                written += 1

        if written == 0 or left_container is None or right_container is None:
            raise ValueError("视频中没有可解码的帧")
        _close_encoder(left_container, left_stream)
        _close_encoder(right_container, right_stream)
        left_container = right_container = None
        os.replace(left_tmp, left_dst)
        os.replace(right_tmp, right_dst)
    except BaseException:
        if left_container is not None:
            with contextlib.suppress(Exception):
                left_container.close()
        if right_container is not None:
            with contextlib.suppress(Exception):
                right_container.close()
        left_tmp.unlink(missing_ok=True)
        right_tmp.unlink(missing_ok=True)
        raise
    return written, fps


def _rectify_video_inplace(
    src_video: Path,
    geom: dict[str, Any],
    encode: dict[str, Any],
    *,
    eye: str,
) -> tuple[int, float]:
    """Rectify one eye onto the same relative path, preserving source timestamps."""
    meta = _probe_stream(src_video)
    fps = _fps_or_default(meta["fps"], meta["fps"])
    maps = geom["maps"]
    maps_xy = (maps[0], maps[1]) if eye == "left" else (maps[2], maps[3])
    out_w, out_h = geom["output_size"]
    tmp = src_video.with_name(f".{src_video.stem}.rectify.tmp.mp4")
    container = stream = None
    written = 0
    tb_out = _cfr_time_base(fps)
    try:
        for _idx, frame, bgr, tb in _iter_decoded(src_video):
            if container is None:
                src_tb = tb if tb is not None else tb_out
                container, stream, tb_out = _open_encoder(
                    tmp,
                    width=out_w,
                    height=out_h,
                    fps=fps,
                    vcodec=encode["vcodec"],
                    pix_fmt=encode["pix_fmt"],
                    crf=encode["crf"],
                    time_base=src_tb,
                )
            out = _rectify_eye(bgr, geom, maps_xy)
            pts = frame.pts if frame.pts is not None else written
            _encode_frame(container, stream, out, encode["pix_fmt"], pts, tb_out)
            written += 1
        if written == 0 or container is None or stream is None:
            raise ValueError(f"视频中没有可解码的帧: {src_video}")
        _close_encoder(container, stream)
        container = None
        os.replace(tmp, src_video)
    except BaseException:
        if container is not None:
            with contextlib.suppress(Exception):
                container.close()
        tmp.unlink(missing_ok=True)
        raise
    return written, fps


def _calib_info(calib: CalibrationReport, geom: dict[str, Any]) -> dict[str, Any]:
    left = calib.left
    return {
        "path": calib.path,
        "format_detected": calib.format_detected,
        "camera_model": calib.camera_model,
        "distortion_model": calib.distortion_model,
        "rectify_backend": geom.get("backend") or calib.rectify_backend,
        "width": None if left is None else left.width,
        "height": None if left is None else left.height,
        "baseline_m": calib.baseline_m,
        "extrinsics_convention": calib.extrinsics_convention,
        "translation_unit": calib.translation_unit_assumed,
    }


def _plain_sources(
    src: Path,
    *,
    calib_path: Any,
    left_video: Any,
    right_video: Any,
    stereo_video: Any,
    layout: str,
    extrinsics_convention: str,
    translation_unit: str,
) -> tuple[str, Path | None, Path | None, Path | None, Path | None, CalibrationReport]:
    if src.is_file():
        if src.suffix.lower() not in _VIDEO_EXTS:
            raise ValueError(f"输入文件不是支持的视频: {src}")
        left = _resolve_optional(src.parent, left_video)
        right = _resolve_optional(src.parent, right_video)
        stereo = _resolve_optional(src.parent, stereo_video)
        calib_file = _resolve_optional(src.parent, calib_path)
        if left is not None or right is not None:
            left_path = left or src
            right_path = right or src
            if not left_path.is_file():
                raise FileNotFoundError(f"左目视频不存在: {left_path}")
            if not right_path.is_file():
                raise FileNotFoundError(f"右目视频不存在: {right_path}")
            if left_path.resolve() == right_path.resolve():
                raise ValueError("左右目视频解析为同一文件，请检查 --left/--right")
            if calib_file is None:
                assets = discover_assets(
                    src.parent,
                    _audit_config(
                        calib_path=None,
                        left_video=left_path,
                        right_video=right_path,
                        stereo_video=None,
                        layout="separate",
                        extrinsics_convention=extrinsics_convention,
                        translation_unit=translation_unit,
                    ),
                )
                calib_file = assets.calib_path
            config = _audit_config(
                calib_path=calib_file,
                left_video=left_path,
                right_video=right_path,
                stereo_video=None,
                layout="separate",
                extrinsics_convention=extrinsics_convention,
                translation_unit=translation_unit,
            )
            calib, _ = _require_calibration(calib_file, config)
            return "separate", left_path, right_path, None, calib_file, calib
        if layout == "separate":
            raise ValueError("单个视频文件使用 --layout separate 时需要同时提供 --left 或 --right")
        stereo = stereo or src
        if calib_file is None:
            assets = discover_assets(
                src.parent,
                _audit_config(
                    calib_path=None,
                    left_video=None,
                    right_video=None,
                    stereo_video=stereo,
                    layout=layout,
                    extrinsics_convention=extrinsics_convention,
                    translation_unit=translation_unit,
                ),
            )
            calib_file = assets.calib_path
        config = _audit_config(
            calib_path=calib_file,
            left_video=None,
            right_video=None,
            stereo_video=stereo,
            layout=layout,
            extrinsics_convention=extrinsics_convention,
            translation_unit=translation_unit,
        )
        calib, _ = _require_calibration(calib_file, config)
        meta = _probe_stream(stereo)
        resolved = _refine_combined_layout(
            layout if layout != "auto" else "sbs", meta["width"], meta["height"], calib, layout
        )
        return resolved, stereo, stereo, stereo, calib_file, calib

    if not src.is_dir():
        raise ValueError(f"输入路径既不是目录也不是视频文件: {src}")

    left = _resolve_optional(src, left_video)
    right = _resolve_optional(src, right_video)
    stereo = _resolve_optional(src, stereo_video)
    calib_file = _resolve_optional(src, calib_path)
    config = _audit_config(
        calib_path=calib_file,
        left_video=left,
        right_video=right,
        stereo_video=stereo,
        layout=layout,
        extrinsics_convention=extrinsics_convention,
        translation_unit=translation_unit,
    )
    assets = discover_assets(src, config)
    calib_file = calib_file or assets.calib_path
    config.calib_path = calib_file
    calib, _ = _require_calibration(calib_file, config)

    if stereo is not None or assets.layout in {"sbs", "tb"} or (
        layout in {"sbs", "tb"} and (stereo or assets.stereo_video)
    ):
        stereo_path = stereo or assets.stereo_video
        if stereo_path is None or not stereo_path.is_file():
            raise ValueError("未找到合并双目视频（可用 --stereo 指定）")
        meta = _probe_stream(stereo_path)
        resolved = _refine_combined_layout(assets.layout, meta["width"], meta["height"], calib, layout)
        return resolved, stereo_path, stereo_path, stereo_path, calib_file, calib

    left_path = left or assets.left_video
    right_path = right or assets.right_video
    if left_path is None or right_path is None:
        raise ValueError("未找到左右目视频（可用 --left/--right 或 --stereo 指定）")
    if not left_path.is_file():
        raise FileNotFoundError(f"左目视频不存在: {left_path}")
    if not right_path.is_file():
        raise FileNotFoundError(f"右目视频不存在: {right_path}")
    if layout in {"sbs", "tb"}:
        raise ValueError(f"--layout {layout} 需要合并双目视频，但当前发现的是分离的左右目文件")
    return "separate", left_path, right_path, None, calib_file, calib


def _publish_plain_dir(tmp_dir: Path, dst: Path, *, overwrite: bool) -> None:
    if not dst.exists():
        tmp_dir.rename(dst)
        _chmod_published_dir(dst)
        return
    if not overwrite:
        raise FileExistsError(f"输出目录已存在: {dst}（如需覆盖请使用 --overwrite）")
    if not dst.is_dir():
        raise ValueError(f"输出路径已存在且不是目录: {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    for name in PLAIN_OUTPUT_FILES:
        src_file = tmp_dir / name
        if src_file.is_file():
            os.replace(src_file, dst / name)
    cleanup_dir(tmp_dir)


def _rectify_plain(
    src: Path,
    dst: Path,
    *,
    calib_path: Any,
    left_video: Any,
    right_video: Any,
    stereo_video: Any,
    layout: str,
    extrinsics_convention: str,
    translation_unit: str,
    alpha: float,
    crop_valid_roi: bool,
    encode: dict[str, Any],
    overwrite: bool,
) -> StereoRectifyReport:
    resolved, left_src, right_src, stereo_src, calib_file, calib = _plain_sources(
        src,
        calib_path=calib_path,
        left_video=left_video,
        right_video=right_video,
        stereo_video=stereo_video,
        layout=layout,
        extrinsics_convention=extrinsics_convention,
        translation_unit=translation_unit,
    )
    _assert_sources_outside_dst(dst, [left_src, right_src, stereo_src, calib_file, src])
    probe_path = stereo_src if resolved in {"sbs", "tb"} else left_src
    assert probe_path is not None and left_src is not None and right_src is not None
    meta = _probe_stream(probe_path)
    eye_w, eye_h = _eye_size(meta["width"], meta["height"], resolved)
    if resolved == "separate":
        right_meta = _probe_stream(right_src)
        if (right_meta["width"], right_meta["height"]) != (meta["width"], meta["height"]):
            raise ValueError(
                f"左右视频分辨率不一致: 左={meta['width']}x{meta['height']}，"
                f"右={right_meta['width']}x{right_meta['height']}"
            )
        if left_src == right_src:
            raise ValueError("左右目视频解析为同一文件，请检查输入布局")

    geom = _prepare_geometry(
        calib,
        eye_w,
        eye_h,
        alpha=alpha,
        crop_valid_roi=crop_valid_roi,
        pix_fmt=encode["pix_fmt"],
    )

    tmp_dir = make_staging_dir(dst)
    try:
        left_out = tmp_dir / "left_rectified.mp4"
        right_out = tmp_dir / "right_rectified.mp4"
        frame_count, fps = _write_pair_videos(
            left_src=left_src,
            right_src=right_src,
            stereo_src=stereo_src,
            layout=resolved,
            left_dst=left_out,
            right_dst=right_out,
            geom=geom,
            encode=encode,
        )
        report = StereoRectifyReport(
            mode="plain",
            source_path=str(src),
            output_dir=str(dst),
            layout=resolved,
            crop_box=list(geom["center_crop"]),
            valid_roi=list(geom["valid_roi"]),
            roi_crop_applied=bool(geom["roi_crop_applied"]),
            output_size=list(geom["output_size"]),
            R1=_mat_list(geom["R1"]),
            R2=_mat_list(geom["R2"]),
            P1=_mat_list(geom["P1"]),
            P2=_mat_list(geom["P2"]),
            baseline_m=geom["baseline_m"],
            frame_count=frame_count,
            fps=fps,
            encoding=encode,
            source_paths={
                "left": str(left_src),
                "right": str(right_src),
                "stereo": None if stereo_src is None else str(stereo_src),
                "calib": None if calib_file is None else str(calib_file),
            },
            calibration=_calib_info(calib, geom),
            alpha=alpha,
            even_trim=list(geom["even_trim"]),
            left_output=str(dst / "left_rectified.mp4"),
            right_output=str(dst / "right_rectified.mp4"),
            metadata_path=str(dst / "rectify_metadata.json"),
        )
        write_json_atomic(tmp_dir / "rectify_metadata.json", report.model_dump())
        _publish_plain_dir(tmp_dir, dst, overwrite=overwrite)
        tmp_dir = None  # type: ignore[assignment]
        return report
    except BaseException:
        if tmp_dir is not None:
            cleanup_dir(tmp_dir)
        raise


def _resolve_lerobot_pair(
    info: dict[str, Any], left_video: Any, right_video: Any
) -> tuple[str, str]:
    from dataset_tools.analysis.lerobot.stereo_check import find_stereo_pairs

    features = info.get("features") or {}
    if left_video is not None or right_video is not None:
        if left_video is None or right_video is None:
            raise ValueError("LeRobot 模式下 --left 与 --right 必须同时指定为特征名")
        left_key, right_key = str(left_video), str(right_video)
        if left_key == right_key:
            raise ValueError("--left 与 --right 不能是同一个特征")
        if left_key not in features or features[left_key].get("dtype") != "video":
            raise ValueError(f"未找到左目视频特征: {left_key}")
        if right_key not in features or features[right_key].get("dtype") != "video":
            raise ValueError(f"未找到右目视频特征: {right_key}")
        return left_key, right_key
    pairs = find_stereo_pairs(info)
    if not pairs:
        raise ValueError("未在 LeRobot 数据集中找到左右目视频特征对")
    left_key, right_key = pairs[0]
    if left_key == right_key:
        raise ValueError("左右目特征不能相同")
    return left_key, right_key


def _ignored_calib_file(path: Path) -> bool:
    name = path.name.lower()
    if name == "rectify_metadata.json":
        return True
    if name.startswith(("source_params", "rectify_params")):
        return True
    if "manifest" in name:
        return True
    if path.suffix.lower() in {".yaml", ".yml", ".json"}:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        except (OSError, ValueError, yaml.YAMLError):
            return False
        if isinstance(data, dict) and "imu0" in data and "cam0" not in data and "left" not in data:
            return True
    return False


def _is_stereo_calibration_file(path: Path) -> bool:
    if not path.is_file() or _ignored_calib_file(path):
        return False
    try:
        report, _findings = inspect_calibration(path, AuditConfig())
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        yaml.YAMLError,
        json.JSONDecodeError,
        cv2.error,
    ):
        return False
    return report is not None and report.left is not None and report.right is not None


def _extract_stereo_mapping(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if "cam0" in obj and "cam1" in obj:
        return obj
    if isinstance(obj.get("left"), dict) and isinstance(obj.get("right"), dict):
        return obj
    for key in ("calibration", "camchain", "camera-camchain"):
        found = _extract_stereo_mapping(obj.get(key))
        if found is not None:
            return found
    calibrations = obj.get("calibrations")
    if isinstance(calibrations, dict):
        for value in calibrations.values():
            found = _extract_stereo_mapping(value)
            if found is not None:
                return found
    for value in obj.values():
        if isinstance(value, dict):
            found = _extract_stereo_mapping(value)
            if found is not None:
                return found
    return None


def _declared_calib_path(root: Path, features: dict[str, Any], keys: tuple[str, str]) -> Path | None:
    for key in keys:
        ft = features.get(key) or {}
        raw = ft.get("calibration_path") or video_feature_meta(ft).get("calibration_path")
        if not raw:
            continue
        path = (root / str(raw)).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"特征 {key} 的 calibration_path 必须位于数据集内: {raw}") from exc
        if not path.is_file():
            raise FileNotFoundError(f"特征 {key} 声明的标定文件不存在: {path}")
        return path
    return None


def _discover_lerobot_calibration(
    root: Path, info: dict[str, Any], pair: tuple[str, str], calib_path: Any
) -> tuple[Path, Path | None]:
    """Return ``(inspect_path, original_path)``. ``inspect_path`` may be a temp extract."""
    if calib_path is not None:
        path = _resolve_optional(root, calib_path)
        assert path is not None
        if not path.is_file():
            raise FileNotFoundError(f"标定文件不存在: {path}")
        return path, path

    features = info.get("features") or {}
    declared = _declared_calib_path(root, features, pair)
    if declared is not None:
        return declared, declared

    candidates: list[Path] = []
    for dirname in ("calibrations", "calibration"):
        folder = root / dirname
        if not folder.is_dir():
            continue
        files = [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in _CALIB_DIR_EXTS
            and _is_stereo_calibration_file(p)
        ]
        files.sort(key=lambda p: (0 if "camchain" in p.name.lower() else 1, p.as_posix()))
        candidates.extend(files)
    if candidates:
        return candidates[0], candidates[0]

    jsonl = root / "meta" / "calibrations.jsonl"
    if jsonl.is_file():
        extracted = None
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                extracted = _extract_stereo_mapping(obj)
                if extracted is not None:
                    break
        if extracted is None:
            raise ValueError("meta/calibrations.jsonl 中未找到可用的双目标定")
        fd, tmp_name = tempfile.mkstemp(prefix="dtools_calib_", suffix=".json")
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text(json.dumps(extracted, ensure_ascii=False, indent=2), encoding="utf-8")
        return tmp_path, jsonl

    for folder in (root, root / "meta"):
        if not folder.is_dir():
            continue
        hits = []
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in _YAML_JSON_EXTS:
                continue
            if _ignored_calib_file(path):
                continue
            if _CALIB_NAME_RE.search(path.name) and _is_stereo_calibration_file(path):
                hits.append(path)
        if hits:
            hits.sort(key=lambda p: (0 if "camchain" in p.name.lower() else 1, p.name))
            return hits[0], hits[0]

    raise ValueError("未在 LeRobot 数据集中找到双目标定文件（可用 --calib 指定）")


def _collect_feature_videos(root: Path, key: str) -> list[Path]:
    videos_root = root / "videos"
    if not videos_root.is_dir():
        return []
    found = []
    for path in videos_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in _VIDEO_EXTS and key in path.parts:
            found.append(path)
    return sorted(found)


def _pair_video_files(root: Path, left_key: str, right_key: str) -> list[tuple[Path, Path]]:
    left_files = _collect_feature_videos(root, left_key)
    right_files = _collect_feature_videos(root, right_key)
    if not left_files or not right_files:
        raise ValueError(f"未找到特征视频文件: {left_key} / {right_key}")
    right_by_rel = {}
    for path in right_files:
        rel = path.relative_to(root).as_posix().replace(right_key, left_key)
        right_by_rel[rel] = path
    pairs = []
    for left in left_files:
        rel = left.relative_to(root).as_posix()
        right = right_by_rel.get(rel)
        if right is None:
            # Try replacing left key with right key in the left path.
            alt = root / rel.replace(left_key, right_key)
            right = alt if alt.is_file() else None
        if right is None:
            raise ValueError(f"右目缺少与 {left.relative_to(root)} 对应的视频文件")
        pairs.append((left, right))
    if len(pairs) != len(right_files):
        raise ValueError(
            f"左右目视频文件数量不一致: 左={len(left_files)}，右={len(right_files)}"
        )
    return pairs


def _shape_for_names(
    names: Any,
    height: int,
    width: int,
    channels: int = 3,
    original_shape: Any = None,
) -> list[int]:
    if isinstance(names, list) and len(names) == 3:
        values: dict[int, int] = {}
        for idx, name in enumerate(names):
            token = str(name).lower()
            if token in {"h", "height"}:
                values[idx] = height
            elif token in {"w", "width"}:
                values[idx] = width
            elif token in {"c", "channel", "channels"}:
                values[idx] = channels
        if len(values) == 3:
            return [values[0], values[1], values[2]]
    if (
        names is None
        and isinstance(original_shape, list)
        and len(original_shape) == 3
        and original_shape[0] in {1, 3, 4}
    ):
        return [int(original_shape[0]), height, width]
    return [height, width, channels]


def _update_inline_camera(feature: dict[str, Any], K: np.ndarray, width: int, height: int) -> None:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    targets = [feature]
    for key in ("info", "video_info"):
        nested = feature.get(key)
        if isinstance(nested, dict):
            targets.append(nested)
    for target in targets:
        if "camera_model" in target:
            target["camera_model"] = "pinhole"
        if "distortion_model" in target:
            target["distortion_model"] = "none"
        if "intrinsics" in target:
            raw = target["intrinsics"]
            if isinstance(raw, dict):
                raw.update({"fx": fx, "fy": fy, "cx": cx, "cy": cy})
            else:
                target["intrinsics"] = [fx, fy, cx, cy]
        if "K" in target:
            target["K"] = K.tolist()
        if all(k in target for k in ("fx", "fy", "cx", "cy")):
            target.update({"fx": fx, "fy": fy, "cx": cx, "cy": cy})
        if "D" in target:
            target["D"] = []
        if "distortion" in target:
            target["distortion"] = []
        if "distortion_coeffs" in target:
            target["distortion_coeffs"] = []
        if "resolution" in target:
            target["resolution"] = [width, height]


def _rectified_calibration_dict(
    geom: dict[str, Any], baseline_m: float
) -> dict[str, Any]:
    width, height = geom["output_size"]
    P1 = geom["P1"]
    P2 = geom["P2"]
    if P1 is None or P2 is None:
        raise RuntimeError("校正结果缺少 P1/P2，无法写出整流后的针孔标定")
    K1 = np.asarray(P1, dtype=np.float64)[:3, :3]
    K2 = np.asarray(P2, dtype=np.float64)[:3, :3]
    t = [-abs(float(baseline_m)), 0.0, 0.0]
    T = [
        [1.0, 0.0, 0.0, t[0]],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    def cam(K: np.ndarray) -> dict[str, Any]:
        return {
            "camera_model": "pinhole",
            "distortion_model": "none",
            "resolution": [width, height],
            "K": K.tolist(),
            "D": [],
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "intrinsics": [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
            "distortion_coeffs": [],
        }

    return {
        "rectified": True,
        "camera_model": "pinhole",
        "distortion_model": "none",
        "resolution": [width, height],
        "left": cam(K1),
        "right": cam(K2),
        "R": np.eye(3).tolist(),
        "t": t,
        "T_rl": T,
        "T_right_from_left": T,
        "baseline_m": abs(float(baseline_m)),
        "translation_unit": "m",
        "extrinsics_convention": "T_rl",
    }


def _write_rectified_calibration(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".yaml", ".yml"}:
        _write_text_atomic(path, yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    else:
        write_json_atomic(path, payload)


def _keep_original_calibration(original: Path, dataset_root: Path) -> str | None:
    if not original.is_file():
        return None
    try:
        original.resolve().relative_to(dataset_root.resolve())
    except ValueError:
        # Original lived outside the dataset; record only.
        return None
    kept = original.with_name(f"source_params{original.suffix}")
    if kept.resolve() == original.resolve():
        kept = original.with_name(f"source_params_orig{original.suffix}")
    if kept.exists():
        return str(kept.relative_to(dataset_root))
    shutil.copy2(original, kept)
    return str(kept.relative_to(dataset_root))


def _looks_like_lerobot_rectify_output(dst: Path) -> bool:
    if not dst.exists():
        return True
    if not dst.is_dir():
        return False
    if not any(dst.iterdir()):
        return True
    return (dst / "rectify_metadata.json").is_file()


def _copy_dataset(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=False)


def _auto_discovered_original(
    root: Path, info: dict[str, Any], pair: tuple[str, str]
) -> Path | None:
    try:
        inspect_path, original = _discover_lerobot_calibration(root, info, pair, None)
    except (FileNotFoundError, ValueError):
        return None
    if original is not None and inspect_path != original:
        inspect_path.unlink(missing_ok=True)
    return original


def _can_replace_discovered_calib(
    src: Path, original: Path | None, auto_original: Path | None
) -> bool:
    if original is None or auto_original is None:
        return False
    if original.suffix.lower() not in _YAML_JSON_EXTS:
        return False
    try:
        original.resolve().relative_to(src.resolve())
    except ValueError:
        return False
    return original.resolve() == auto_original.resolve()


def _check_lerobot_fps(
    src: Path, info: dict[str, Any], pair: tuple[str, str], file_pairs: list[tuple[Path, Path]]
) -> None:
    """Reject inconsistent real frame rates, measured from packet timestamps, before export."""
    from dataset_tools.analysis.lerobot import integrity

    def declared(holder: Any, field: str, label: str) -> list[tuple[str, float]]:
        if not isinstance(holder, dict) or field not in holder:
            return []
        raw = holder[field]
        shown = json.dumps(raw, ensure_ascii=False)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(  # noqa: TRY004
                f"{label} 非法: 类型错误，必须是 JSON 数字，收到 {shown}"
            )
        try:
            valid = math.isfinite(raw) and raw > 0
        except OverflowError:  # integer too large for a float
            valid = False
        if not valid:
            raise ValueError(f"{label} 非法: 必须是有限正数，收到 {shown}")
        return [(label, float(raw))]

    features = info.get("features") or {}
    dataset_fps = declared(info, "fps", "meta/info.json 声明的 fps")
    expected = []
    for key in pair:
        ft = features.get(key) or {}
        expected.append(
            dataset_fps
            + declared(ft.get("info"), "video.fps", f"{key} 声明的 video.fps")
            + declared(ft.get("video_info"), "video.fps", f"{key} 声明的 video.fps")
            + declared(ft, "fps", f"{key} 声明的 fps")
        )

    def check(rates: list[float | None], where: list[str]) -> None:
        left, right = (None if r is None else round(float(r), 4) for r in rates)
        try:
            _fps_or_default(left, right)
        except ValueError as exc:
            raise ValueError(f"{exc}（{where[0]}）") from exc
        for actual, wanted, loc in zip((left, right), expected, where, strict=True):
            for label, value in wanted:
                if actual is not None and not integrity._fps_close(actual, value):
                    raise ValueError(
                        f"视频实际帧率与数据集声明不一致: 实际={actual}，{label}={value:g}（{loc}）"
                    )

    probes = {}
    for files in file_pairs:
        rates = []
        for path in files:
            try:
                probe = probe_video(path, collect_timestamps=True, decode_missing_pts=False)
            except (OSError, ValueError, av.FFmpegError) as exc:
                raise RuntimeError(f"无法读取视频 {path}: {exc}") from exc
            probes[path] = probe
            count, actual, _ = integrity._actual_fps_and_count(probe, None, None)
            if not count or count < 2 or actual is None:
                actual = probe.avg_fps
            rates.append(actual)
        check(rates, [str(path.relative_to(src)) for path in files])

    # A v3.0 file can hold several episodes; check each one as `lerobot inspect` does.
    for rec in integrity._load_episodes(src, info) if integrity._is_v30(info) else []:
        rates = []
        for key in pair:
            rel = integrity._video_rel(info, rec, key, integrity._chunks_size(info))
            span = integrity._span_of(rec, key)
            probe = probes.get(src / rel) if rel else None
            if probe is None or span is None or not probe.display_timestamps:
                rates.append(None)
                continue
            count, actual, _ = integrity._actual_fps_and_count(
                probe, span, integrity._declared_video_fps(info, key)
            )
            rates.append(actual if count and count >= 2 else None)
        if any(rates):
            check(rates, [f"Episode {rec.get('episode_index')}"] * 2)


def _rectify_lerobot(
    src: Path,
    dst: Path,
    *,
    calib_path: Any,
    left_video: Any,
    right_video: Any,
    stereo_video: Any,
    extrinsics_convention: str,
    translation_unit: str,
    alpha: float,
    crop_valid_roi: bool,
    encode: dict[str, Any],
    overwrite: bool,
) -> StereoRectifyReport:
    if stereo_video is not None:
        raise ValueError("LeRobot 模式不支持 --stereo，请使用左右目特征名")
    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        raise ValueError("meta/info.json 顶层必须是 JSON 对象")  # noqa: TRY004
    pair = _resolve_lerobot_pair(info, left_video, right_video)
    inspect_calib, original_calib = _discover_lerobot_calibration(src, info, pair, calib_path)
    temp_extract = inspect_calib if original_calib is not None and inspect_calib != original_calib else None
    config = _audit_config(
        calib_path=inspect_calib,
        left_video=None,
        right_video=None,
        stereo_video=None,
        layout="separate",
        extrinsics_convention=extrinsics_convention,
        translation_unit=translation_unit,
    )
    try:
        calib, _ = _require_calibration(inspect_calib, config)
    finally:
        if temp_extract is not None:
            temp_extract.unlink(missing_ok=True)
    if original_calib is not None and original_calib.suffix.lower() == ".jsonl":
        calib.path = str(original_calib)

    source_videos: list[Path | None] = [src, original_calib]
    source_pairs = _pair_video_files(src, pair[0], pair[1])
    for left_path, right_path in source_pairs:
        source_videos.extend([left_path, right_path])
    _assert_sources_outside_dst(dst, source_videos)

    auto_original = _auto_discovered_original(src, info, pair)
    replace_in_place = _can_replace_discovered_calib(src, original_calib, auto_original)

    if dst.exists() and overwrite and not _looks_like_lerobot_rectify_output(dst):
        raise ValueError(f"拒绝覆盖无关目录: {dst}")
    _check_lerobot_fps(src, info, pair, source_pairs)

    tmp_dir = make_staging_dir(dst)
    notes: list[str] = []
    try:
        _copy_dataset(src, tmp_dir)
        file_pairs = _pair_video_files(tmp_dir, pair[0], pair[1])
        first_left = _probe_stream(file_pairs[0][0])
        geom = _prepare_geometry(
            calib,
            first_left["width"],
            first_left["height"],
            alpha=alpha,
            crop_valid_roi=crop_valid_roi,
            pix_fmt=encode["pix_fmt"],
        )

        video_rows: list[dict[str, Any]] = []
        total_frames = 0
        fps_value: float | None = None
        for left_path, right_path in file_pairs:
            left_meta = _probe_stream(left_path)
            right_meta = _probe_stream(right_path)
            if (left_meta["width"], left_meta["height"]) != (first_left["width"], first_left["height"]):
                geom_left = _prepare_geometry(
                    calib,
                    left_meta["width"],
                    left_meta["height"],
                    alpha=alpha,
                    crop_valid_roi=crop_valid_roi,
                    pix_fmt=encode["pix_fmt"],
                )
            else:
                geom_left = geom
            if (right_meta["width"], right_meta["height"]) != (left_meta["width"], left_meta["height"]):
                raise ValueError(
                    f"左右视频分辨率不一致: {left_path.name}={left_meta['width']}x{left_meta['height']}，"
                    f"{right_path.name}={right_meta['width']}x{right_meta['height']}"
                )
            n_left, fps_left = _rectify_video_inplace(left_path, geom_left, encode, eye="left")
            n_right, _ = _rectify_video_inplace(right_path, geom_left, encode, eye="right")
            if n_left != n_right:
                raise ValueError(
                    f"左右视频帧数不一致: {left_path.name}={n_left}，{right_path.name}={n_right}，"
                    "已中止导出且不会丢帧"
                )
            fps_value = fps_left if fps_value is None else fps_value
            total_frames += n_left
            video_rows.append(
                {
                    "left": str(left_path.relative_to(tmp_dir)),
                    "right": str(right_path.relative_to(tmp_dir)),
                    "frame_count": n_left,
                    "fps": fps_left,
                }
            )

        baseline = geom["baseline_m"] if geom["baseline_m"] is not None else (calib.baseline_m or 0.0)
        rect_payload = _rectified_calibration_dict(geom, float(baseline))

        # Keep original calibration under a discovery-ignored name, then replace.
        kept_rel = None
        copied_original = None
        if original_calib is not None:
            try:
                rel = original_calib.resolve().relative_to(src.resolve())
                copied_original = tmp_dir / rel
            except ValueError:
                copied_original = None
        if copied_original is not None and copied_original.is_file():
            kept_rel = _keep_original_calibration(copied_original, tmp_dir)
        if replace_in_place and copied_original is not None:
            target_calib = copied_original
        else:
            target_calib = tmp_dir / "calibrations" / "stereo_calib.json"
        _write_rectified_calibration(target_calib, rect_payload)

        out_info = json.loads((tmp_dir / "meta" / "info.json").read_text(encoding="utf-8"))
        width, height = geom["output_size"]
        P1 = np.asarray(geom["P1"], dtype=np.float64)
        P2 = np.asarray(geom["P2"], dtype=np.float64)
        rel_calib = target_calib.relative_to(tmp_dir).as_posix()
        for key, K in ((pair[0], P1[:3, :3]), (pair[1], P2[:3, :3])):
            ft = out_info.setdefault("features", {}).setdefault(key, {})
            ft["shape"] = _shape_for_names(ft.get("names"), height, width, 3, ft.get("shape"))
            update_video_feature_meta(
                ft,
                codec=encode["codec"],
                pix_fmt=encode["pix_fmt"],
                width=width,
                height=height,
            )
            _update_inline_camera(ft, K, width, height)
            if (not replace_in_place) or "calibration_path" in ft:
                ft["calibration_path"] = rel_calib
            meta = ft.get("info") if isinstance(ft.get("info"), dict) else ft.get("video_info")
            if isinstance(meta, dict) and ((not replace_in_place) or "calibration_path" in meta):
                meta["calibration_path"] = rel_calib
        write_json_atomic(tmp_dir / "meta" / "info.json", out_info)

        report = StereoRectifyReport(
            mode="lerobot",
            source_path=str(src),
            output_dir=str(dst),
            layout="separate",
            crop_box=list(geom["center_crop"]),
            valid_roi=list(geom["valid_roi"]),
            roi_crop_applied=bool(geom["roi_crop_applied"]),
            output_size=list(geom["output_size"]),
            R1=_mat_list(geom["R1"]),
            R2=_mat_list(geom["R2"]),
            P1=_mat_list(geom["P1"]),
            P2=_mat_list(geom["P2"]),
            baseline_m=float(baseline),
            frame_count=total_frames,
            fps=fps_value,
            encoding=encode,
            source_paths={
                "left": pair[0],
                "right": pair[1],
                "stereo": None,
                "calib": None if original_calib is None else str(original_calib),
            },
            calibration=_calib_info(calib, geom),
            alpha=alpha,
            even_trim=list(geom["even_trim"]),
            left_output=pair[0],
            right_output=pair[1],
            metadata_path=str(dst / "rectify_metadata.json"),
            pair={"left": pair[0], "right": pair[1]},
            videos=video_rows,
            notes=notes
            + ([f"原始标定已保留为 {kept_rel}"] if kept_rel else []),
            rectified_calibration=rel_calib,
            original_calibration_kept_as=kept_rel,
        )
        payload = report.model_dump()
        payload["codebase_version"] = out_info.get("codebase_version")
        write_json_atomic(tmp_dir / "rectify_metadata.json", payload)
        publish_converted_dataset(tmp_dir, dst, overwrite=overwrite)
        _chmod_published_dir(dst)
        tmp_dir = None  # type: ignore[assignment]
        return report
    except BaseException:
        if tmp_dir is not None:
            cleanup_dir(tmp_dir)
        raise
