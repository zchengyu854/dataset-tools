"""PyAV-based video probing, lossless packet remuxing, and frame-accurate episode splitting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import av

from dataset_tools.convert.lerobot.schema import VideoSplitMode

_ENCODER_TO_CODEC_NAME = {
    "libx264": "h264",
    "libopenh264": "h264",
    "h264": "h264",
    "libx265": "hevc",
    "hevc": "hevc",
    "libsvtav1": "av1",
    "libaom-av1": "av1",
    "libdav1d": "av1",
    "dav1d": "av1",
    "av1": "av1",
    "libvpx-vp9": "vp9",
    "vp9": "vp9",
    "libvpx": "vp8",
    "vp8": "vp8",
    "mpeg4": "mpeg4",
}


@dataclass(frozen=True)
class VideoProbeInfo:
    path: str
    frame_count: int
    codec: str
    pix_fmt: str
    width: int
    height: int
    avg_fps: float | None
    duration_s: float | None
    keyframe_count: int
    time_base: Fraction | None = None
    starts_on_keyframe: bool = False
    start_pts: int | None = None
    start_dts: int | None = None
    min_pts: int | None = None
    min_dts: int | None = None
    display_timestamps: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class PacketMeta:
    index: int
    pts: int
    dts: int
    pts_s: float
    duration: int | None
    is_keyframe: bool


@dataclass(frozen=True)
class EpisodeVideoSpec:
    episode_index: int
    dest_path: Path
    from_timestamp: float
    to_timestamp: float
    expected_length: int | None = None


@dataclass(frozen=True)
class SegmentSplitResult:
    episode_index: int
    dest_path: Path
    method: str  # "copy" | "reencode"
    output_codec: str
    output_pix_fmt: str
    frame_count: int
    warning: str | None = None


def canonical_codec_name(encoder_or_codec: str) -> str:
    return _ENCODER_TO_CODEC_NAME.get(encoder_or_codec.lower(), encoder_or_codec.lower())


def probe_video(
    path: Path, *, collect_timestamps: bool = False, decode_missing_pts: bool = True
) -> VideoProbeInfo:
    """Inspect a video file using PyAV packet demuxing (fast, exact frame count)."""
    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]
        codec = stream.codec_context.name or "unknown"
        pix_fmt = stream.codec_context.pix_fmt or "unknown"
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        rate = stream.average_rate or stream.guessed_rate
        avg_fps = float(rate) if rate else None
        time_base = stream.time_base

        frame_count = 0
        keyframe_count = 0
        min_pts: int | None = None
        max_pts: int | None = None
        last_dur: int = 0
        start_pts: int | None = None
        start_dts: int | None = None
        min_dts: int | None = None
        starts_on_keyframe = False
        packet_pts: list[int] = []
        missing_pts = False
        for packet in container.demux(stream):
            if packet.dts is None:
                continue
            pts = packet.pts if packet.pts is not None else packet.dts
            if frame_count == 0:
                starts_on_keyframe = bool(packet.is_keyframe)
                start_pts = pts
                start_dts = packet.dts
            frame_count += 1
            if packet.is_keyframe:
                keyframe_count += 1
            if min_pts is None or pts < min_pts:
                min_pts = pts
            if max_pts is None or pts > max_pts:
                max_pts = pts
                last_dur = packet.duration or 0
            if min_dts is None or packet.dts < min_dts:
                min_dts = packet.dts
            if collect_timestamps:
                if packet.pts is None:
                    missing_pts = True
                else:
                    packet_pts.append(int(packet.pts))

        duration_s: float | None = None
        if min_pts is not None and max_pts is not None and time_base is not None:
            span = (max_pts - min_pts) + last_dur
            if span > 0:
                duration_s = round(float(span * time_base), 6)
        if duration_s is None and avg_fps and frame_count > 0:
            duration_s = round(frame_count / avg_fps, 6)

        probe = VideoProbeInfo(
            path=str(path),
            frame_count=frame_count,
            codec=codec,
            pix_fmt=pix_fmt,
            width=width,
            height=height,
            avg_fps=round(avg_fps, 4) if avg_fps is not None else None,
            duration_s=duration_s,
            keyframe_count=keyframe_count,
            time_base=time_base,
            starts_on_keyframe=starts_on_keyframe,
            start_pts=start_pts,
            start_dts=start_dts,
            min_pts=min_pts,
            min_dts=min_dts,
        )
    if not collect_timestamps:
        return probe
    if missing_pts or probe.time_base is None:
        if not decode_missing_pts:
            return probe
        return replace(probe, display_timestamps=decode_display_timestamps(path))
    time_base = probe.time_base
    display = tuple(float(pts * time_base) for pts in sorted(packet_pts))
    return replace(probe, display_timestamps=display)


def decode_display_timestamps(path: Path) -> tuple[float, ...]:
    """Return decoded frame timestamps in display order."""
    timestamps: list[float] = []
    with av.open(str(path), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]
        time_base = stream.time_base
        for frame in container.decode(stream):
            if frame.pts is None or time_base is None:
                timestamps.append(float("nan"))
            else:
                timestamps.append(float(frame.pts * time_base))
    return tuple(timestamps)


def _index_packets(src: Path) -> tuple[list[PacketMeta], float, Fraction, str, str, int, int]:
    """Scan packet headers of a video file without decoding pixel data."""
    with av.open(str(src), mode="r") as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {src}")
        stream = container.streams.video[0]
        time_base = stream.time_base or Fraction(1, 30000)
        rate = stream.average_rate or stream.guessed_rate
        fps = float(rate) if rate else 30.0
        codec = stream.codec_context.name or "unknown"
        pix_fmt = stream.codec_context.pix_fmt or "yuv420p"
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)

        metas: list[PacketMeta] = []
        idx = 0
        for pkt in container.demux(stream):
            if pkt.dts is None:
                continue
            pts = pkt.pts if pkt.pts is not None else pkt.dts
            dts = pkt.dts
            pts_s = float(pts * time_base)
            metas.append(
                PacketMeta(
                    index=idx,
                    pts=pts,
                    dts=dts,
                    pts_s=pts_s,
                    duration=pkt.duration,
                    is_keyframe=bool(pkt.is_keyframe),
                )
            )
            idx += 1

    return metas, fps, time_base, codec, pix_fmt, width, height


def _find_packet_span(
    packets: list[PacketMeta],
    spec: EpisodeVideoSpec,
    fps: float,
    start_idx: int = 0,
) -> tuple[int, int]:
    """Locate half-open packet index range [start_idx, end_idx) for an episode."""
    if not packets:
        raise ValueError(f"Video has 0 packets for episode {spec.episode_index}")

    half_frame = 0.5 / max(fps, 1.0)
    start_tol = spec.from_timestamp - half_frame
    end_tol = spec.to_timestamp - 0.1 * (1.0 / max(fps, 1.0))

    # Sorted requests have nondecreasing thresholds. Even with B-frames, every
    # earlier packet failed a weaker threshold, so it cannot match this one.
    while start_idx < len(packets) and packets[start_idx].pts_s < start_tol:
        start_idx += 1
    if start_idx == len(packets):
        raise ValueError(
            f"Episode {spec.episode_index} start timestamp {spec.from_timestamp:.6f}s "
            f"exceeds video duration ({packets[-1].pts_s:.6f}s)"
        )

    if spec.expected_length is not None and spec.expected_length > 0:
        return start_idx, min(start_idx + spec.expected_length, len(packets))

    end_idx = start_idx + 1
    while end_idx < len(packets) and packets[end_idx].pts_s < end_tol:
        end_idx += 1
    return start_idx, end_idx


def _is_remux_safe(
    packets: list[PacketMeta],
    start_idx: int,
    end_idx: int,
    spec: EpisodeVideoSpec,
    fps: float,
) -> tuple[bool, str | None]:
    """Check whether [start_idx, end_idx) can be losslessly remuxed with frame accuracy."""
    if start_idx >= len(packets) or end_idx <= start_idx:
        return False, "empty packet range"

    seg = packets[start_idx:end_idx]
    if not seg[0].is_keyframe:
        return False, f"start packet #{start_idx} is not a keyframe"

    # If the source has B-frames (PTS != DTS), require the next packet after the slice to also
    # be a keyframe (or EOF) so no reference frame crosses the boundary.
    has_reordering = any(p.pts != p.dts for p in seg)
    if has_reordering and end_idx < len(packets) and not packets[end_idx].is_keyframe:
        return False, f"B-frame GOP crosses end boundary at packet #{end_idx}"

    # Verify timestamp accuracy of the starting packet
    tol_s = 0.6 / max(fps, 1.0)
    min_pts_s = min(p.pts_s for p in seg)
    if abs(min_pts_s - spec.from_timestamp) > tol_s:
        return (
            False,
            f"first packet PTS ({min_pts_s:.4f}s) deviates from from_timestamp ({spec.from_timestamp:.4f}s)",
        )

    if spec.expected_length is not None and len(seg) != spec.expected_length:
        return False, f"packet count {len(seg)} != expected length {spec.expected_length}"

    return True, None


def _remux_segments_linear(
    src: Path,
    copy_plans: list[tuple[EpisodeVideoSpec, int, int, str | None]],
    source_codec: str,
    source_pix_fmt: str,
) -> list[SegmentSplitResult]:
    """Remux one or more episode packet ranges from `src` in a single linear demux pass."""
    if not copy_plans:
        return []

    # Check if plans are non-overlapping and sorted by start_idx
    plans_sorted = sorted(copy_plans, key=lambda x: x[1])
    overlapping = any(
        plans_sorted[i][2] > plans_sorted[i + 1][1] for i in range(len(plans_sorted) - 1)
    )

    if overlapping:
        results: list[SegmentSplitResult] = []
        for plan in plans_sorted:
            results.extend(_remux_segments_linear(src, [plan], source_codec, source_pix_fmt))
        return results

    results = []
    with av.open(str(src), mode="r") as in_container:
        if not in_container.streams.video:
            raise ValueError(f"No video stream found in {src}")
        in_stream = in_container.streams.video[0]
        in_tb = in_stream.time_base

        plan_pos = 0
        current_out: av.container.OutputContainer | None = None
        current_stream: Any = None
        pts_offset: int | None = None
        dts_offset: int | None = None
        written_frames = 0
        last_dts = -1

        def _close_current(spec: EpisodeVideoSpec, warn: str | None) -> None:
            nonlocal current_out, current_stream, pts_offset, dts_offset, written_frames, last_dts
            if current_out is not None:
                cctx = getattr(current_stream, "codec_context", None) if current_stream is not None else None
                out_codec = (getattr(cctx, "name", None) if cctx is not None else None) or source_codec
                out_pix = (getattr(cctx, "pix_fmt", None) if cctx is not None else None) or source_pix_fmt
                current_out.close()
                results.append(
                    SegmentSplitResult(
                        episode_index=spec.episode_index,
                        dest_path=spec.dest_path,
                        method="copy",
                        output_codec=canonical_codec_name(out_codec),
                        output_pix_fmt=out_pix,
                        frame_count=written_frames,
                        warning=warn,
                    )
                )
            current_out = None
            current_stream = None
            pts_offset = None
            dts_offset = None
            written_frames = 0
            last_dts = -1

        pkt_idx = 0
        try:
            for pkt in in_container.demux(in_stream):
                if pkt.dts is None:
                    continue

                while plan_pos < len(plans_sorted) and pkt_idx >= plans_sorted[plan_pos][2]:
                    _close_current(plans_sorted[plan_pos][0], plans_sorted[plan_pos][3])
                    plan_pos += 1

                if plan_pos >= len(plans_sorted):
                    break

                spec, start_idx, end_idx, _warn = plans_sorted[plan_pos]
                if start_idx <= pkt_idx < end_idx:
                    if current_out is None:
                        spec.dest_path.parent.mkdir(parents=True, exist_ok=True)
                        current_out = av.open(str(spec.dest_path), mode="w")
                        current_stream = current_out.add_stream_from_template(
                            in_stream, opaque=True
                        )
                        dts_offset = pkt.dts
                        pts_offset = pkt.pts if pkt.pts is not None else pkt.dts
                        # Keep min(pts_offset, dts_offset) as common shift when B-frames exist
                        # so pts >= dts is strictly preserved.
                        common_offset = min(pts_offset, dts_offset)
                        pts_offset = common_offset
                        dts_offset = common_offset

                    # Rebase timestamps cleanly to start near 0
                    raw_dts = pkt.dts - (dts_offset or 0)
                    if raw_dts <= last_dts:
                        raw_dts = last_dts + 1
                    raw_pts = (
                        (pkt.pts - (pts_offset or 0))
                        if pkt.pts is not None
                        else raw_dts
                    )
                    raw_pts = max(raw_pts, raw_dts)

                    pkt.stream = current_stream
                    pkt.time_base = in_tb
                    pkt.dts = raw_dts
                    pkt.pts = raw_pts
                    last_dts = raw_dts
                    current_out.mux(pkt)
                    written_frames += 1

                pkt_idx += 1

            if current_out is not None and plan_pos < len(plans_sorted):
                _close_current(plans_sorted[plan_pos][0], plans_sorted[plan_pos][3])
        finally:
            if current_out is not None:
                current_out.close()

    if len(results) != len(plans_sorted):
        produced = {r.episode_index for r in results}
        missing = [p[0].episode_index for p in plans_sorted if p[0].episode_index not in produced]
        raise RuntimeError(
            f"Failed to remux video packets for episode(s) {missing} from '{src}'"
        )

    return results


def _open_encoder(
    dest_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    vcodec: str,
    pix_fmt: str,
    crf: int,
    preset: str,
) -> tuple[av.container.OutputContainer, Any, Fraction]:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fps_frac = Fraction(fps).limit_denominator(10000)
    container = av.open(str(dest_path), mode="w")
    stream = container.add_stream(vcodec, rate=fps_frac)
    stream.codec_context.width = width
    stream.codec_context.height = height
    stream.codec_context.pix_fmt = pix_fmt
    # Use clean millisecond-resolution time_base derived from fps_frac
    time_base = Fraction(1, round(float(fps_frac) * 1000))
    stream.time_base = time_base

    options: dict[str, str] = {}
    codec_lower = vcodec.lower()
    if codec_lower in {"libx264", "libx265"}:
        options["crf"] = str(crf)
        options["preset"] = preset
    elif codec_lower == "libsvtav1":
        options["crf"] = str(crf)
        options["preset"] = "8"
    if options:
        stream.codec_context.options = options

    return container, stream, time_base


def _reencode_segments_linear(
    src: Path,
    specs: list[EpisodeVideoSpec],
    *,
    fps: float,
    vcodec: str,
    pix_fmt: str,
    crf: int,
    preset: str,
) -> list[SegmentSplitResult]:
    """Decode `src` linearly once and write frame-accurate re-encoded per-episode videos."""
    if not specs:
        return []

    specs_sorted = sorted(specs, key=lambda s: (s.from_timestamp, s.episode_index))
    # Check for overlapping time intervals; if overlapping, decode individually
    half_frame = 0.5 / max(fps, 1.0)
    overlapping = any(
        specs_sorted[i].to_timestamp - half_frame > specs_sorted[i + 1].from_timestamp
        for i in range(len(specs_sorted) - 1)
    )
    if overlapping:
        results: list[SegmentSplitResult] = []
        for s in specs_sorted:
            results.extend(
                _reencode_segments_linear(
                    src, [s], fps=fps, vcodec=vcodec, pix_fmt=pix_fmt, crf=crf, preset=preset
                )
            )
        return results

    results = []
    frame_period = 1.0 / max(fps, 1.0)
    ticks_per_frame = 1000  # matches time_base = 1 / (fps * 1000)

    with av.open(str(src), mode="r") as in_container:
        if not in_container.streams.video:
            raise ValueError(f"No video stream found in {src}")
        in_stream = in_container.streams.video[0]
        in_tb = in_stream.time_base or Fraction(1, 30000)
        width = int(in_stream.codec_context.width)
        height = int(in_stream.codec_context.height)
        out_codec_name = canonical_codec_name(vcodec)

        spec_pos = 0
        out_container: av.container.OutputContainer | None = None
        out_stream: Any = None
        out_tb: Fraction | None = None
        written = 0

        def _finish_episode(spec: EpisodeVideoSpec) -> None:
            nonlocal out_container, out_stream, out_tb, written
            if out_container is not None and out_stream is not None:
                for pkt in out_stream.encode():
                    out_container.mux(pkt)
                out_container.close()
                warn = None
                if spec.expected_length is not None and written != spec.expected_length:
                    warn = (
                        f"Episode {spec.episode_index}: encoded {written} frames "
                        f"but expected {spec.expected_length}"
                    )
                results.append(
                    SegmentSplitResult(
                        episode_index=spec.episode_index,
                        dest_path=spec.dest_path,
                        method="reencode",
                        output_codec=out_codec_name,
                        output_pix_fmt=pix_fmt,
                        frame_count=written,
                        warning=warn,
                    )
                )
            out_container = None
            out_stream = None
            out_tb = None
            written = 0

        decoded_idx = 0
        try:
            for frame in in_container.decode(in_stream):
                if spec_pos >= len(specs_sorted):
                    break

                pts_s = (
                    float(frame.pts * in_tb)
                    if frame.pts is not None
                    else decoded_idx * frame_period
                )
                decoded_idx += 1

                # Advance if current frame already passed current episode
                while spec_pos < len(specs_sorted):
                    cur = specs_sorted[spec_pos]
                    if cur.expected_length is not None and out_container is not None:
                        if written >= cur.expected_length:
                            _finish_episode(cur)
                            spec_pos += 1
                            continue
                        break
                    if pts_s >= cur.to_timestamp - 0.1 * frame_period and out_container is not None:
                        _finish_episode(cur)
                        spec_pos += 1
                        continue
                    if pts_s < cur.from_timestamp - half_frame:
                        break
                    break

                if spec_pos >= len(specs_sorted):
                    break

                cur = specs_sorted[spec_pos]
                if pts_s < cur.from_timestamp - half_frame:
                    continue

                if out_container is None:
                    out_container, out_stream, out_tb = _open_encoder(
                        cur.dest_path,
                        width=width,
                        height=height,
                        fps=fps,
                        vcodec=vcodec,
                        pix_fmt=pix_fmt,
                        crf=crf,
                        preset=preset,
                    )

                out_frame = frame.reformat(width=width, height=height, format=pix_fmt)
                out_frame.pts = written * ticks_per_frame
                out_frame.time_base = out_tb
                for pkt in out_stream.encode(out_frame):
                    out_container.mux(pkt)
                written += 1

                if cur.expected_length is not None and written >= cur.expected_length:
                    _finish_episode(cur)
                    spec_pos += 1

            if out_container is not None and spec_pos < len(specs_sorted):
                _finish_episode(specs_sorted[spec_pos])
        finally:
            if out_container is not None:
                out_container.close()

    if len(results) != len(specs_sorted):
        produced = {r.episode_index for r in results}
        missing = [s.episode_index for s in specs_sorted if s.episode_index not in produced]
        raise RuntimeError(
            f"Failed to extract video frames for episode(s) {missing} from '{src}'"
        )

    return results


def split_video_file(
    src: Path,
    specs: list[EpisodeVideoSpec],
    *,
    mode: VideoSplitMode = VideoSplitMode.AUTO,
    vcodec: str = "libx264",
    pix_fmt: str = "yuv420p",
    crf: int = 23,
    preset: str = "fast",
    fps_override: float | None = None,
) -> list[SegmentSplitResult]:
    """Split a concatenated LeRobot v3.0 MP4 file into per-episode v2.1 MP4 files."""
    if not specs:
        return []

    if mode == VideoSplitMode.REENCODE:
        fps = fps_override
        if not fps or fps <= 0:
            with av.open(str(src)) as container:
                if not container.streams.video:
                    raise ValueError(f"No video stream found in {src}")
                stream = container.streams.video[0]
                fps = float(stream.average_rate or stream.guessed_rate or 30)
        results = _reencode_segments_linear(
            src, specs, fps=fps, vcodec=vcodec, pix_fmt=pix_fmt, crf=crf, preset=preset
        )
        return sorted(results, key=lambda r: r.episode_index)

    packets, probed_fps, _tb, src_codec, src_pix_fmt, _w, _h = _index_packets(src)
    fps = float(fps_override) if fps_override and fps_override > 0 else probed_fps

    copy_plans: list[tuple[EpisodeVideoSpec, int, int, str | None]] = []
    reencode_specs: list[EpisodeVideoSpec] = []

    start_idx = 0
    for spec in sorted(specs, key=lambda s: (s.from_timestamp, s.episode_index)):
        start_idx, end_idx = _find_packet_span(packets, spec, fps, start_idx)
        safe, reason = _is_remux_safe(packets, start_idx, end_idx, spec, fps)

        if mode == VideoSplitMode.AUTO:
            if safe:
                copy_plans.append((spec, start_idx, end_idx, None))
            else:
                reencode_specs.append(spec)
        else:
            # Explicit COPY mode: mimic ffmpeg -ss ... -c copy by snapping back to preceding keyframe
            kf_idx = start_idx
            while kf_idx > 0 and not packets[kf_idx].is_keyframe:
                kf_idx -= 1
            warn = None
            if kf_idx != start_idx:
                warn = (
                    f"Episode {spec.episode_index}: copy mode snapped back {start_idx - kf_idx} "
                    f"frame(s) to keyframe #{kf_idx} ({reason})"
                )
            elif not safe and reason:
                warn = f"Episode {spec.episode_index}: copy mode boundary warning ({reason})"
            copy_plans.append((spec, kf_idx, end_idx, warn))

    results: list[SegmentSplitResult] = []
    if copy_plans:
        results.extend(_remux_segments_linear(src, copy_plans, src_codec, src_pix_fmt))
    if reencode_specs:
        results.extend(
            _reencode_segments_linear(
                src,
                reencode_specs,
                fps=fps,
                vcodec=vcodec,
                pix_fmt=pix_fmt,
                crf=crf,
                preset=preset,
            )
        )

    results.sort(key=lambda r: r.episode_index)
    return results


@dataclass(frozen=True)
class ConcatVideoResult:
    dest_path: Path
    method: str  # "copy" | "reencode"
    output_codec: str
    output_pix_fmt: str
    frame_count: int
    episode_frame_counts: list[int]
    warning: str | None = None
    output_probe: VideoProbeInfo | None = None


def _fps_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return True
    return abs(a - b) <= 0.05


def _concat_incompatibility(probes: list[VideoProbeInfo]) -> str | None:
    if not probes:
        return "no input videos"
    first = probes[0]
    first_codec = canonical_codec_name(first.codec)
    for probe in probes[1:]:
        if canonical_codec_name(probe.codec) != first_codec:
            return f"codec mismatch ({first.codec} vs {probe.codec})"
        if probe.pix_fmt != first.pix_fmt:
            return f"pix_fmt mismatch ({first.pix_fmt} vs {probe.pix_fmt})"
        if (probe.width, probe.height) != (first.width, first.height):
            return (
                f"resolution mismatch ({first.width}x{first.height} vs "
                f"{probe.width}x{probe.height})"
            )
        if not _fps_close(probe.avg_fps, first.avg_fps):
            return f"fps mismatch ({first.avg_fps} vs {probe.avg_fps})"
    return None


def _rescale_ticks(value: int, src_tb: Fraction, dst_tb: Fraction) -> int:
    if src_tb == dst_tb:
        return value
    return round(Fraction(value) * src_tb / dst_tb)


def _frame_duration_ticks(probe: VideoProbeInfo, src_tb: Fraction, dst_tb: Fraction) -> int:
    if probe.avg_fps and probe.avg_fps > 0:
        ticks = _rescale_ticks(max(1, round(1.0 / (probe.avg_fps * float(src_tb)))), src_tb, dst_tb)
        return max(ticks, 1)
    return 1


def _concat_remux_videos(
    sources: list[Path],
    dest: Path,
    probes: list[VideoProbeInfo],
) -> ConcatVideoResult:
    """Losslessly concatenate videos by rewriting PTS/DTS onto one continuous timeline."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    episode_frames = [p.frame_count for p in probes]
    if any(count <= 0 for count in episode_frames):
        raise ValueError(f"Cannot concat videos with empty frame counts: {episode_frames}")

    out_tb = probes[0].time_base or Fraction(1, 1000)
    pts_offset = 0
    last_dts: int | None = None
    written = 0
    try:
        with av.open(str(sources[0]), mode="r") as first_in:
            if not first_in.streams.video:
                raise ValueError(f"No video stream found in {sources[0]}")
            template = first_in.streams.video[0]
            with av.open(str(dest), mode="w") as out:
                out_stream = out.add_stream_from_template(template, opaque=True)
                out_stream.time_base = out_tb
                for src, probe in zip(sources, probes, strict=True):
                    src_tb = probe.time_base or out_tb
                    frame_dur = _frame_duration_ticks(probe, src_tb, out_tb)
                    pts0 = probe.min_pts
                    dts0 = probe.min_dts
                    if pts0 is None or dts0 is None:
                        with av.open(str(src), mode="r") as inp:
                            if not inp.streams.video:
                                raise ValueError(f"No video stream found in {src}")
                            stream = inp.streams.video[0]
                            for pkt in inp.demux(stream):
                                if pkt.dts is None:
                                    continue
                                pts = pkt.pts if pkt.pts is not None else pkt.dts
                                pts0 = pts if pts0 is None else min(pts0, pts)
                                dts0 = pkt.dts if dts0 is None else min(dts0, pkt.dts)
                    if pts0 is None or dts0 is None:
                        raise ValueError(f"No video packets found in {src}")
                    # Shift PTS and DTS by the same origin so B-frame reorder
                    # stays valid and the first displayed frame lands at pts_offset.
                    delay = _rescale_ticks(pts0 - dts0, src_tb, out_tb)
                    if last_dts is not None:
                        pts_offset = max(pts_offset, last_dts + 1 + delay)
                    max_pts_end = pts_offset
                    with av.open(str(src), mode="r") as inp:
                        if not inp.streams.video:
                            raise ValueError(f"No video stream found in {src}")
                        stream = inp.streams.video[0]
                        for pkt in inp.demux(stream):
                            if pkt.dts is None:
                                continue
                            pts = pkt.pts if pkt.pts is not None else pkt.dts
                            dts = pkt.dts
                            new_pts = _rescale_ticks(pts - pts0, src_tb, out_tb) + pts_offset
                            new_dts = _rescale_ticks(dts - pts0, src_tb, out_tb) + pts_offset
                            duration = (
                                _rescale_ticks(pkt.duration, src_tb, out_tb)
                                if pkt.duration
                                else frame_dur
                            )
                            if new_dts > new_pts:
                                raise RuntimeError(
                                    f"Remux produced DTS {new_dts} > PTS {new_pts} for '{src}'"
                                )
                            if last_dts is not None and new_dts <= last_dts:
                                raise RuntimeError(
                                    f"Remux produced non-increasing DTS for '{src}': "
                                    f"{new_dts} <= {last_dts}"
                                )
                            pkt.pts = new_pts
                            pkt.dts = new_dts
                            pkt.duration = duration
                            pkt.stream = out_stream
                            pkt.time_base = out_tb
                            out.mux(pkt)
                            last_dts = new_dts
                            max_pts_end = max(max_pts_end, new_pts + duration)
                            written += 1
                    planned_span = probe.frame_count * frame_dur
                    pts_offset = max(max_pts_end, pts_offset + planned_span)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    expected = sum(episode_frames)
    if written != expected:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Concatenated video '{dest}' wrote {written} packets, expected {expected}"
        )
    out_probe = probe_video(dest, collect_timestamps=True)
    if out_probe.frame_count != expected:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Concatenated video '{dest}' has {out_probe.frame_count} frames, expected {expected}"
        )
    return ConcatVideoResult(
        dest_path=dest,
        method="copy",
        output_codec=canonical_codec_name(out_probe.codec or probes[0].codec),
        output_pix_fmt=out_probe.pix_fmt or probes[0].pix_fmt,
        frame_count=out_probe.frame_count,
        episode_frame_counts=episode_frames,
        output_probe=out_probe,
    )


def _concat_reencode_videos(
    sources: list[Path],
    dest: Path,
    probes: list[VideoProbeInfo],
    *,
    fps: float,
    vcodec: str,
    pix_fmt: str,
    crf: int,
    preset: str,
) -> ConcatVideoResult:
    """Decode every source video and write one continuous re-encoded output."""
    episode_frames = [p.frame_count for p in probes]
    if any(count <= 0 for count in episode_frames):
        raise ValueError(f"Cannot concat videos with empty frame counts: {episode_frames}")

    width = probes[0].width
    height = probes[0].height
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video resolution in {sources[0]}: {width}x{height}")

    container, stream, time_base = _open_encoder(
        dest,
        width=width,
        height=height,
        fps=fps,
        vcodec=vcodec,
        pix_fmt=pix_fmt,
        crf=crf,
        preset=preset,
    )
    ticks_per_frame = 1000
    written = 0
    try:
        for src in sources:
            with av.open(str(src), mode="r") as in_container:
                if not in_container.streams.video:
                    raise ValueError(f"No video stream found in {src}")
                in_stream = in_container.streams.video[0]
                for frame in in_container.decode(in_stream):
                    out_frame = frame.reformat(width=width, height=height, format=pix_fmt)
                    out_frame.pts = written * ticks_per_frame
                    out_frame.time_base = time_base
                    for pkt in stream.encode(out_frame):
                        container.mux(pkt)
                    written += 1
        for pkt in stream.encode():
            container.mux(pkt)
    except Exception:
        container.close()
        dest.unlink(missing_ok=True)
        raise
    else:
        container.close()

    expected = sum(episode_frames)
    if written != expected:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Re-encoded concat '{dest}' wrote {written} frames, expected {expected}"
        )
    out_probe = probe_video(dest, collect_timestamps=True)
    if out_probe.frame_count != expected:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Concatenated video '{dest}' has {out_probe.frame_count} frames, expected {expected}"
        )
    return ConcatVideoResult(
        dest_path=dest,
        method="reencode",
        output_codec=canonical_codec_name(vcodec),
        output_pix_fmt=pix_fmt,
        frame_count=written,
        episode_frame_counts=episode_frames,
        output_probe=out_probe,
    )


def _with_warning(result: ConcatVideoResult, warning: str | None) -> ConcatVideoResult:
    if not warning:
        return result
    return ConcatVideoResult(
        dest_path=result.dest_path,
        method=result.method,
        output_codec=result.output_codec,
        output_pix_fmt=result.output_pix_fmt,
        frame_count=result.frame_count,
        episode_frame_counts=result.episode_frame_counts,
        warning=warning,
        output_probe=result.output_probe,
    )


def concat_video_files(
    sources: list[Path],
    dest: Path,
    *,
    mode: VideoSplitMode = VideoSplitMode.AUTO,
    vcodec: str = "libx264",
    pix_fmt: str = "yuv420p",
    crf: int = 23,
    preset: str = "fast",
    fps_override: float | None = None,
    probes: list[VideoProbeInfo] | None = None,
) -> ConcatVideoResult:
    """Concatenate per-episode v2.1 MP4 files into one v3.0 shard with PyAV."""
    if not sources:
        raise ValueError(f"No source videos provided for concat output '{dest}'")

    probes = probes or [probe_video(src) for src in sources]
    fps = float(fps_override) if fps_override and fps_override > 0 else (probes[0].avg_fps or 30.0)
    incompat = _concat_incompatibility(probes)
    missing_keyframe = next(
        (src for src, probe in zip(sources, probes, strict=True) if not probe.starts_on_keyframe),
        None,
    )
    remux_ok = incompat is None and missing_keyframe is None

    if mode == VideoSplitMode.COPY:
        if incompat is not None:
            raise ValueError(
                f"Cannot losslessly concat videos into '{dest}': {incompat}"
            )
        if missing_keyframe is not None:
            raise ValueError(
                f"Cannot losslessly concat videos into '{dest}': "
                f"'{missing_keyframe}' does not start on a keyframe"
            )
        return _concat_remux_videos(sources, dest, probes)

    if mode == VideoSplitMode.AUTO and remux_ok:
        try:
            return _concat_remux_videos(sources, dest, probes)
        except OSError:
            dest.unlink(missing_ok=True)
            raise
        except Exception as exc:  # noqa: BLE001
            dest.unlink(missing_ok=True)
            warning = f"auto concat fell back to reencode (remux failed: {exc})"
            result = _concat_reencode_videos(
                sources,
                dest,
                probes,
                fps=fps,
                vcodec=vcodec,
                pix_fmt=pix_fmt,
                crf=crf,
                preset=preset,
            )
            return _with_warning(result, warning)

    warning = None
    if incompat is not None:
        warning = (
            f"auto concat fell back to reencode ({incompat})"
            if mode == VideoSplitMode.AUTO
            else f"reencode concat with mixed inputs ({incompat})"
        )
    elif missing_keyframe is not None and mode == VideoSplitMode.AUTO:
        warning = (
            f"auto concat fell back to reencode "
            f"('{missing_keyframe}' does not start on a keyframe)"
        )
    result = _concat_reencode_videos(
        sources,
        dest,
        probes,
        fps=fps,
        vcodec=vcodec,
        pix_fmt=pix_fmt,
        crf=crf,
        preset=preset,
    )
    return _with_warning(result, warning)
