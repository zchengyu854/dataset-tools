"""Video timing and optional pixel-level checks for LeRobot inspection."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from dataset_tools.common.findings import Findings
from dataset_tools.convert.lerobot.schema import validate_path_within_root

SAMPLES = 6
_MIN_GROUP = 8


def check_video_timing(
    findings: Findings,
    ep: int,
    camera: str,
    times: np.ndarray,
    fps: float,
    expected_len: int,
    span: tuple[float, float] | None,
    estimated: int,
) -> None:
    """Compare stored frame times with the episode range and look for gaps."""
    if times.size == 0 or fps <= 0:
        return
    frame = 1.0 / fps
    tol = 0.51 * frame
    if span is not None:
        start, end = span
        lo = int(np.searchsorted(times, start - tol))
        hi = int(np.searchsorted(times, end - tol))
        seg = times[lo:hi]
    else:
        seg = times
        start, end = 0.0, len(seg) * frame
    problems: dict[str, Any] = {}
    if span is not None and abs(estimated - expected_len) <= 1 and len(seg) != expected_len:
        problems["frames"] = len(seg)
    if len(seg):
        if abs(seg[0] - start) > tol:
            problems["start_offset"] = round(float(seg[0] - start), 6)
        if abs(seg[-1] + frame - end) > tol:
            problems["end_offset"] = round(float(seg[-1] + frame - end), 6)
    if len(seg) > 1:
        gaps = np.diff(seg)
        dropped = int(np.count_nonzero(gaps > 1.5 * frame))
        stalled = int(np.count_nonzero(gaps <= 1e-6))
        if dropped:
            problems["gaps"] = dropped
        if stalled:
            problems["duplicate_pts"] = stalled
    if problems:
        findings.warn(
            "video",
            "VIDEO_TIMING_MISMATCH",
            f"Episode {ep} [{camera}]: 视频帧时间异常 {problems}",
            detail={"episode_index": ep, "camera": camera, "expected": expected_len, **problems},
        )


def sample_indices(length: int) -> list[int]:
    if length <= 0:
        return []
    return np.unique(np.linspace(0, length - 1, min(SAMPLES, length)).round().astype(int)).tolist()


def _prepare(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    scale = min(1.0, 160 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(
            gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
    return gray


def decode_video_samples(path: Path, times: np.ndarray, indices: list[int]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        tb = stream.time_base
        if tb is None:
            raise ValueError("视频缺少 time_base")
        for i in indices:
            target = float(times[i])
            container.seek(max(0, int(target / tb)), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.pts is None or float(frame.pts * tb) >= target - 1e-4:
                    frames.append(_prepare(frame.to_ndarray(format="gray")))
                    break
            else:
                raise ValueError(f"无法解码第 {i} 帧")
    return frames


def decode_shard_samples(
    path: Path, spans: dict[int, tuple[float, float] | None], fps: float, lengths: dict[int, int]
) -> dict[int, tuple[list[int], list[np.ndarray]]] | None:
    """Sample several episodes using decoded frame timestamps.

    Only candidate sample frames are kept. A second pass runs only when an
    episode's actual frame count differs from the expected length.
    Returns None when a shared shard's decoded frames carry no timestamps.
    """
    half = 0.5 / max(fps, 1.0)
    timed = any(span is not None for span in spans.values())
    order = iter(sorted(spans, key=lambda k: -np.inf if spans[k] is None else spans[k][0]))
    upcoming = next(order, None)
    planned = {k: set(sample_indices(lengths[k])) for k in spans}
    active: dict[int, int] = {}
    found: dict[int, tuple[int, int]] = {}
    kept: dict[int, np.ndarray] = {}
    total = 0

    with av.open(str(path), mode="r") as container:
        stream = container.streams.video[0]
        tb = stream.time_base
        for i, frame in enumerate(container.decode(stream)):
            total = i + 1
            t = 0.0
            if timed:
                if frame.pts is None or tb is None:
                    return None
                t = float(frame.pts * tb)
            while upcoming is not None and (
                spans[upcoming] is None or t >= spans[upcoming][0] - half
            ):
                active[upcoming] = i
                upcoming = next(order, None)
            for key, base in list(active.items()):
                span = spans[key]
                if span is not None and t >= span[1] - half:
                    found[key] = (base, i - base)
                    del active[key]
                elif i - base in planned[key] and i not in kept:
                    kept[i] = _prepare(frame.to_ndarray(format="gray"))
            if upcoming is None and not active:
                break
    for key, base in active.items():
        found[key] = (base, total - base)

    chosen = {k: (base, sample_indices(count)) for k, (base, count) in found.items()}
    missing = {base + i for base, idx in chosen.values() for i in idx} - kept.keys()
    if missing:
        last = max(missing)
        with av.open(str(path), mode="r") as container:
            for i, frame in enumerate(container.decode(container.streams.video[0])):
                if i in missing:
                    kept[i] = _prepare(frame.to_ndarray(format="gray"))
                if i >= last:
                    break
        if missing - kept.keys():
            raise ValueError(f"无法解码第 {min(missing - kept.keys())} 帧")
    out: dict[int, tuple[list[int], list[np.ndarray]]] = {k: ([], []) for k in spans}
    for key, (base, idx) in chosen.items():
        out[key] = (idx, [kept[base + i] for i in idx])
    return out


class ImageColumns:
    """Read image row groups on demand and reuse them across episodes of one shard."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.handle: pq.ParquetFile | None = None
        self.bounds = np.zeros(1, dtype=np.int64)
        self.cache: dict[str, dict[int, pa.ChunkedArray]] = {}

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
        self.path = self.handle = None
        self.cache.clear()

    def read(self, path: Path, name: str, start: int, length: int) -> pa.ChunkedArray:
        if self.handle is None or path != self.path:
            self.close()
            self.handle = pq.ParquetFile(path)
            self.path = path
            meta = self.handle.metadata
            rows = [meta.row_group(g).num_rows for g in range(meta.num_row_groups)]
            self.bounds = np.cumsum([0, *rows], dtype=np.int64)
        first = max(0, int(np.searchsorted(self.bounds, start, side="right")) - 1)
        last = int(np.searchsorted(self.bounds, start + length, side="left"))
        groups = range(first, min(last, len(self.bounds) - 1))
        old = self.cache.get(name, {})
        current = {
            g: old[g] if g in old else self.handle.read_row_group(g, columns=[name]).column(name)
            for g in groups
        }
        self.cache[name] = current
        column = pa.chunked_array(
            [c for part in current.values() for c in part.chunks],
            type=self.handle.schema_arrow.field(name).type,
        )
        return column.slice(max(0, start - int(self.bounds[first])), length)


def decode_image_samples(root: Path, column: Any, indices: list[int]) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    frames, sizes = [], []
    for i in indices:
        value = column[i].as_py()
        if isinstance(value, dict):
            data, rel = value.get("bytes"), value.get("path")
        else:
            data, rel = value, None
        if data:
            source: Any = io.BytesIO(data)
        elif rel:
            source = validate_path_within_root(root / rel, root, "Image")
        else:
            raise ValueError(f"第 {i} 帧图片为空")
        with Image.open(source) as img:
            sizes.append((img.height, img.width))
            frames.append(_prepare(np.asarray(img.convert("L"))))
    return frames, sizes


@dataclass(slots=True)
class _View:
    ep: int
    sharpness: float
    thumb: np.ndarray


@dataclass(slots=True)
class VisualAudit:
    not_checked: dict[str, str]
    views: dict[str, list[_View]] = field(default_factory=dict)
    motion_seen: bool = False

    def error(self, findings: Findings, ep: int, camera: str, exc: Exception) -> None:
        findings.warn(
            "video", "VIDEO_DECODE_ERROR", f"Episode {ep} [{camera}]: 画面解码失败: {exc}",
            detail={"episode_index": ep, "camera": camera, "reason": str(exc)},
        )

    def observe(
        self,
        findings: Findings,
        ep: int,
        camera: str,
        indices: list[int],
        frames: list[np.ndarray],
        motion: np.ndarray | None,
    ) -> None:
        where = {"episode_index": ep, "camera": camera}
        means = np.array([f.mean() for f in frames])
        stds = np.array([f.std() for f in frames])
        black = (means < 8) & (stds < 5)
        if black.sum() * 2 >= len(frames):
            findings.warn(
                "video", "VIDEO_BLACK",
                f"Episode {ep} [{camera}]: {int(black.sum())}/{len(frames)} 个抽样帧为黑屏",
                detail={**where, "black_frames": int(black.sum()), "samples": len(frames)},
            )
            return
        sharp = float(np.median([cv2.Laplacian(f, cv2.CV_64F).var() for f in frames]))
        thumb = np.mean(
            [cv2.resize(f, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames],
            axis=0,
        )
        self.views.setdefault(camera, []).append(_View(ep, sharp, thumb))

        if motion is None or len(motion) <= indices[-1]:
            return
        self.motion_seen = True
        span = np.ptp(motion, axis=0)
        active = span > 1e-8
        if not active.any():
            return
        frozen = []
        for k in range(len(frames) - 1):
            a, b = frames[k], frames[k + 1]
            if a.shape != b.shape:
                continue
            if float(np.abs(a.astype(np.int16) - b).mean()) > 0.15:
                continue
            seg = motion[indices[k]:indices[k + 1] + 1, active]
            if np.any(np.ptp(seg, axis=0) > 0.05 * span[active]):
                frozen.append(indices[k])
        if len(frozen) >= min(2, len(frames) - 1) and frozen:
            findings.warn(
                "video", "VIDEO_FROZEN",
                f"Episode {ep} [{camera}]: 机器人运动时画面保持不变（{len(frozen)} 段）",
                detail={**where, "frames": frozen},
            )

    def finish(self, findings: Findings) -> None:
        if not self.motion_seen:
            self.not_checked["video_frozen"] = "缺少可用于判断运动的 action/observation.state"
        for camera, views in self.views.items():
            values = np.array([v.sharpness for v in views])
            ref = float(np.median(values)) if len(views) >= 3 else 0.0
            for v in views:
                if v.sharpness < 1.0 or (ref > 0 and v.sharpness < 0.1 * ref):
                    findings.warn(
                        "video", "VIDEO_BLUR",
                        f"Episode {v.ep} [{camera}]: 画面模糊或缺少纹理（清晰度 {v.sharpness:.1f}）",
                        detail={
                            "episode_index": v.ep, "camera": camera,
                            "sharpness": round(v.sharpness, 2), "reference": round(ref, 2),
                        },
                    )
        self._identity(findings)

    def _identity(self, findings: Findings) -> None:
        cams = {c: v for c, v in self.views.items() if len(v) >= _MIN_GROUP}
        if not cams:
            self.not_checked["camera_identity"] = f"可用画面的 episode 少于 {_MIN_GROUP} 条"
            return
        thumbs = {c: np.array([v.thumb for v in views]) for c, views in cams.items()}
        refs = {c: np.median(t, axis=0) for c, t in thumbs.items()}
        spread = {c: float(np.median(np.abs(t - refs[c]).mean(axis=(1, 2)))) for c, t in thumbs.items()}

        names = list(cams)
        swapped: set[tuple[str, int]] = set()
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                gap = float(np.abs(refs[a] - refs[b]).mean())
                if gap < max(20.0, 3 * max(spread[a], spread[b])):
                    continue
                other = {v.ep: v.thumb for v in cams[b]}
                hits = []
                for v in cams[a]:
                    tb = other.get(v.ep)
                    if tb is None:
                        continue
                    own = np.abs(v.thumb - refs[a]).mean() + np.abs(tb - refs[b]).mean()
                    cross = np.abs(v.thumb - refs[b]).mean() + np.abs(tb - refs[a]).mean()
                    if cross < 0.5 * own and own > gap:
                        hits.append(v.ep)
                if hits:
                    swapped.update((c, e) for e in hits for c in (a, b))
                    findings.warn(
                        "video", "CAMERA_SWAPPED",
                        f"{len(hits)} 条 episode 的相机 [{a}] 与 [{b}] 疑似接反（如 {hits[:5]}）",
                        detail={"cameras": [a, b], "count": len(hits), "episodes": hits[:20]},
                    )

        for camera, views in cams.items():
            keep = [k for k, v in enumerate(views) if (camera, v.ep) not in swapped]
            if len(keep) < _MIN_GROUP:
                continue
            arr = thumbs[camera][keep]
            change = _change_point(arr)
            if change is not None:
                ep = views[keep[change]].ep
                findings.warn(
                    "video", "CAMERA_VIEW_CHANGED",
                    f"相机 [{camera}] 从 episode {ep} 起视角或画面布局发生持续变化",
                    detail={"camera": camera, "episode_index": ep},
                )


def _change_point(arr: np.ndarray) -> int | None:
    n = len(arr)
    margin = max(4, n // 10)
    if n < 2 * margin:
        return None
    flat = arr.reshape(n, -1).astype(np.float64)
    csum = np.vstack([np.zeros(flat.shape[1]), np.cumsum(flat, axis=0)])
    ks = np.arange(margin, n - margin + 1)
    left = csum[ks] / ks[:, None]
    right = (csum[n] - csum[ks]) / (n - ks)[:, None]
    k = int(ks[np.argmax(np.abs(left - right).mean(axis=1))])
    a, b = np.median(flat[:k], axis=0), np.median(flat[k:], axis=0)
    gap = float(np.abs(a - b).mean())
    within = max(float(np.median(np.abs(flat[:k] - a).mean(axis=1))),
                 float(np.median(np.abs(flat[k:] - b).mean(axis=1))))
    return k if gap >= max(15.0, 3 * within) else None
