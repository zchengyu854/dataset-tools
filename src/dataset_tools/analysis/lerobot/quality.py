"""Dataset-level metadata and signal quality checks for LeRobot inspection."""

from __future__ import annotations

import heapq
import math
import os
import re
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_tools.common.findings import Findings
from dataset_tools.convert.lerobot.schema import (
    VALID_VIDEO_EXTENSIONS,
    FeatureLimit,
    InspectConfig,
    stats_array,
)

MIN_GROUP = 8
MAX_SIGNAL_CHANNELS = 256
_TRAJ_POINTS = 32

# Per-channel near-frozen: at most one isolated moving diff on short episodes,
# otherwise at most 0.1% of diffs, with a 32-frame floor against tiny clips.
NEAR_FROZEN_FRAC = 0.999
NEAR_FROZEN_MIN_FRAMES = 32
NEAR_FROZEN_ATOL = 3e-4
ALL_ZERO_ATOL = 1e-12
DEAD_CHANNEL_ATOL = 1e-8  # same range limit as FEATURE_DEAD_CHANNEL

# Dual-threshold ACTION_SPIKE helper. Absolute floor matches the previous
# ACTION_SPIKE minimum; the ratio uses the median *nonzero* adjacent change so
# repeated frames do not collapse the baseline to zero.
SPIKE_ABS = 1.0
SPIKE_RATIO = 50.0
SPIKE_MIN_DELTA = 1e-12

_FLAG_CHANNEL = re.compile(
    r"(?:^|[._\-/])(?:mask|masks|valid|validity|flag|flags|is_valid)(?:$|[._\-/0-9])",
    re.IGNORECASE,
)
_GRIPPER_CHANNEL = re.compile(r"gripper", re.IGNORECASE)

_PLACEHOLDER = re.compile(
    r"(?:(?:test|testing|task|default|placeholder|sample|demo|todo|tbd|untitled|unknown|"
    r"none|null|nan|n/?a|na|dummy|foo|bar|asdf|x{2,}|测试|任务|默认|占位|未知|无)"
    r"(?:[\s_\-.]*(?:task|任务))?[\s_\-.]*\d*|\d+)",
    re.IGNORECASE,
)
_ROLE_PREFIX = re.compile(r"^(?:leader|follower|master|slave)[_\-.]")


def check_placeholder_tasks(findings: Findings, tasks_map: dict[int, Any]) -> None:
    hits = {
        idx: text
        for idx, text in sorted(tasks_map.items())
        if isinstance(text, str) and _PLACEHOLDER.fullmatch(text.strip())
    }
    if hits:
        indices = list(hits)
        findings.warn(
            "meta",
            "PLACEHOLDER_TASK_TEXT",
            f"存在疑似占位的任务文本（如 {list(hits.values())[:3]}）",
            detail={"task_indices": indices[:20], "tasks": list(hits.values())[:20]},
        )


def channel_names(feature: Any) -> list[str] | None:
    """Return a flat list of channel names when the declaration provides one."""
    names = feature.get("names") if isinstance(feature, dict) else None
    if isinstance(names, dict) and len(names) == 1:
        names = next(iter(names.values()))
    if isinstance(names, list) and names and all(isinstance(n, str) for n in names):
        return names
    return None


def _feature_names(feature: Any, width: int) -> list[str] | None:
    names = channel_names(feature)
    if names is not None and len(names) == width:
        return names
    return None


def _flag_channel(name: str | None) -> bool:
    return bool(name) and _FLAG_CHANNEL.search(name) is not None


def _gripper_channel(name: str | None) -> bool:
    return bool(name) and _GRIPPER_CHANNEL.search(name) is not None


def _binary_toggle(col: np.ndarray) -> bool:
    """True for 0/1 or -1/1 style toggles; other two-level steps stay in scope."""
    if col.size < 4:
        return False
    finite = col[np.isfinite(col)]
    if finite.size < 4:
        return False
    low, high = float(finite.min()), float(finite.max())
    span = high - low
    if span < 1e-3 or any(abs(v - round(v)) > 1e-3 or abs(v) > 1.001 for v in (low, high)):
        return False
    band = max(1e-6, 0.02 * span)
    at_low = int(np.count_nonzero(finite - low <= band))
    at_high = int(np.count_nonzero(high - finite <= band))
    if at_low + at_high < finite.size:
        return False
    return min(at_low, at_high) > 1


def _skip_stuck_channel(col: np.ndarray, name: str | None) -> bool:
    return _flag_channel(name) or _gripper_channel(name) or _binary_toggle(col)


def _as_matrix(mat: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    return arr


def detect_action_spike(
    mat: np.ndarray,
    names: list[str] | None = None,
    *,
    abs_threshold: float = SPIKE_ABS,
    ratio: float = SPIKE_RATIO,
) -> dict[str, Any] | None:
    """Return ACTION_SPIKE detail fields, or None when no channel exceeds both thresholds.

    A channel is flagged only when its largest adjacent jump is above
    ``abs_threshold`` *and* above ``ratio`` times the median nonzero adjacent
    change. A flat channel with at most two nonzero diffs has a zero baseline,
    so the relative condition holds. Binary toggles and gripper-named channels
    are ignored. ``max_step`` is the largest
    adjacent jump over every channel, matching the previous ACTION_SPIKE key.
    """
    view = _as_matrix(mat)
    if view is None or len(view) < 3:
        return None
    mag = np.abs(np.diff(view, axis=0))
    max_step = float(np.max(mag)) if mag.size else 0.0
    width = view.shape[1]
    labels = list(names) if names is not None and len(names) == width else None
    hits: list[dict[str, Any]] = []
    for c in range(width):
        label = labels[c] if labels is not None else None
        if _gripper_channel(label) or _binary_toggle(view[:, c]):
            continue
        jump = float(mag[:, c].max())
        positive = mag[:, c][mag[:, c] > SPIKE_MIN_DELTA]
        # A flat channel with one outlier has no baseline motion besides the spike.
        if positive.size <= 2:
            typical = 0.0
        else:
            typical = float(np.median(positive))
        ratio_threshold = float(ratio) * typical
        if jump > abs_threshold and jump > ratio_threshold:
            hits.append({
                "channel": c,
                "name": labels[c] if labels is not None else str(c),
                "jump": jump,
                "typical": typical,
                "abs_threshold": float(abs_threshold),
                "ratio_threshold": ratio_threshold,
            })
    if not hits:
        return None
    hits.sort(key=lambda item: item["jump"], reverse=True)
    shown = hits[:8]
    worst = shown[0]
    return {
        "max_step": max_step,
        "channels": [item["channel"] for item in shown],
        "channel_names": [item["name"] for item in shown],
        "jump": worst["jump"],
        "jumps": [item["jump"] for item in shown],
        "typical_step": worst["typical"],
        "abs_threshold": worst["abs_threshold"],
        "ratio_threshold": worst["ratio_threshold"],
        "ratio": float(ratio),
    }


def _names_fit(feature: dict[str, Any], shape: list[int]) -> bool:
    names = feature.get("names")
    if names is None:
        return True
    groups = list(names.values()) if isinstance(names, dict) else [names]
    if feature.get("dtype") in {"video", "image"}:
        allowed = {len(shape)}
    elif len(shape) == 1:
        allowed = {shape[0]}
    else:
        allowed = {len(shape), shape[-1], math.prod(shape)}
    return all(len(g) in allowed for g in groups if isinstance(g, list) and g)


def check_info_consistency(
    findings: Findings,
    info: dict[str, Any],
    features: dict[str, Any],
    total_episodes: int,
    *,
    video_count: int | None = None,
) -> None:
    splits = info.get("splits")
    if splits is not None:
        problems: list[str] = []
        spans: list[tuple[int, int, str]] = []
        if not isinstance(splits, dict):
            problems.append("splits 必须是对象")
        else:
            for name, value in splits.items():
                match = re.fullmatch(r"(\d+):(\d+)", value) if isinstance(value, str) else None
                if match is None:
                    problems.append(f"{name}={value!r} 不是 start:end 格式")
                    continue
                start, end = int(match[1]), int(match[2])
                if start > end or end > total_episodes:
                    problems.append(f"{name}={value} 超出 episode 范围 0:{total_episodes}")
                    continue
                spans.append((start, end, str(name)))
            spans.sort()
            for (_, prev_end, prev), (start, _, cur) in pairwise(spans):
                if start < prev_end:
                    problems.append(f"{prev} 与 {cur} 区间重叠")
        if problems:
            findings.warn(
                "meta", "SPLITS_INVALID", f"meta/info.json splits 异常: {'; '.join(problems[:3])}",
                detail={"problems": problems[:10]},
            )

    declared = info.get("total_videos")
    if video_count is not None and declared is not None and declared != video_count:
        findings.warn(
            "meta",
            "TOTAL_VIDEOS_MISMATCH",
            f"视频文件数 ({video_count}) != info.json total_videos ({declared})",
            detail={"actual": video_count, "declared": declared},
        )

    bad_names: list[str] = []
    for name, feature in features.items():
        shape = feature.get("shape") if isinstance(feature, dict) else None
        if (
            isinstance(shape, list)
            and shape
            and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)
            and not _names_fit(feature, shape)
        ):
            bad_names.append(name)
    if bad_names:
        findings.warn(
            "meta",
            "FEATURE_NAMES_MISMATCH",
            f"特征 names 数量与 shape 不一致（如 {bad_names[:5]}）",
            detail={"features": bad_names[:20]},
        )


def _template_root(template: str) -> str | None:
    parts = PurePosixPath(template).parts
    if len(parts) < 2 or "{" in parts[0] or parts[0] in {"/", "..", "."}:
        return None
    return parts[0]


def check_unreferenced_files(
    findings: Findings,
    root: Path,
    data_tpl: str,
    video_tpl: str | None,
    referenced: set[str],
) -> None:
    scans: dict[str, set[str]] = {}
    for tpl, exts in ((data_tpl, {".parquet"}), (video_tpl, VALID_VIDEO_EXTENSIONS)):
        top = _template_root(str(tpl)) if tpl else None
        if top is not None:
            scans.setdefault(top, set()).update(exts)
    known = {PurePosixPath(p).as_posix() for p in referenced}
    extra: list[str] = []
    for top, exts in scans.items():
        base = root / top
        if base.is_symlink() or not base.is_dir():
            continue
        for folder, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for fname in files:
                if fname.startswith(".") or os.path.splitext(fname)[1].lower() not in exts:
                    continue
                rel = Path(folder, fname).relative_to(root).as_posix()
                if rel not in known:
                    extra.append(rel)
    if extra:
        extra.sort()
        findings.warn(
            "data",
            "UNREFERENCED_FILES",
            f"存在 {len(extra)} 个未被 episode 元数据引用的数据/视频文件（如 {extra[:3]}）",
            detail={"count": len(extra), "files": extra[:20]},
        )


def check_shard_rows(
    findings: Findings,
    root: Path,
    data_tpl: str,
    episodes: list[dict[str, Any]],
    offsets: dict[tuple[int, int], int],
) -> None:
    ends: dict[tuple[int, int], int] = {}
    for rec in episodes:
        try:
            key = int(rec["data/chunk_index"]), int(rec["data/file_index"])
            end = int(rec["dataset_to_index"])
        except (KeyError, TypeError, ValueError):
            continue
        ends[key] = max(end, ends.get(key, end))
    problems: list[dict[str, Any]] = []
    unreadable: list[dict[str, str]] = []
    for key, start in sorted(offsets.items()):
        if key not in ends:
            continue
        rel = data_tpl.format(chunk_index=key[0], file_index=key[1])
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        try:
            rows = pq.read_metadata(path).num_rows
        except (OSError, ValueError, pa.ArrowException) as exc:
            unreadable.append({"path": rel, "reason": str(exc)})
            continue
        expected = ends[key] - start
        if rows != expected:
            problems.append({"path": rel, "rows": rows, "expected": expected})
    if unreadable:
        first = unreadable[0]
        findings.fail(
            "data",
            "DATA_SHARD_UNREADABLE",
            f"{len(unreadable)} 个数据分片无法读取（如 {first['path']}: {first['reason']}）",
            detail={"count": len(unreadable), "files": unreadable[:20]},
        )
    if problems:
        first = problems[0]
        findings.warn(
            "data",
            "DATA_SHARD_ROWS_MISMATCH",
            f"{len(problems)} 个数据分片的行数与 episode 区间不一致"
            f"（如 {first['path']}: {first['rows']} 行，区间覆盖 {first['expected']} 行）",
            detail={"count": len(problems), "files": problems[:20]},
        )


def _quantile_like(key: Any) -> bool:
    return isinstance(key, str) and key[:1] == "q" and key[1:].isdigit()


def _valid_quantile_key(key: str) -> bool:
    return key.isascii() and len(key) <= 8


def _quantile_keys(stats: dict[str, Any]) -> list[str]:
    keys = [k for k in stats if _quantile_like(k) and _valid_quantile_key(k)]
    return sorted(keys, key=lambda k: int(k[1:]))


def quantile_problem(stats: Any) -> str | None:
    """Check that stored quantiles are finite, ordered, and inside [min, max]."""
    if not isinstance(stats, dict):
        return None
    bad = next((k for k in stats if _quantile_like(k) and not _valid_quantile_key(k)), None)
    if bad is not None:
        return f"分位数键名非法: {bad[:16]}"
    keys = _quantile_keys(stats)
    if not keys:
        return None
    if any(int(k[1:]) > 100 for k in keys):
        return "分位数超出 0-100"
    try:
        arrays = [stats_array(stats[k]) for k in keys]
    except ValueError as exc:
        return f"分位数{exc}"
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        return "分位数 shape 不一致"
    arrays = [a.reshape(-1) for a in arrays]
    bounds = []
    for key in ("min", "max"):
        try:
            bounds.append(stats_array(stats.get(key)))
        except ValueError:
            bounds.append(None)
    low, high = bounds
    if low is not None and high is not None and low.shape == high.shape:
        if low.shape != shape:
            return "分位数 shape 与 min/max 不一致"
        low, high = low.reshape(-1), high.reshape(-1)
        arrays = [low, *arrays, high]
        scale = np.abs(high - low)
    else:
        scale = np.abs(arrays[-1] - arrays[0])
    tol = 1e-3 + 1e-2 * scale
    for a, b in pairwise(arrays):
        if np.any(a - b > tol):
            return "分位数顺序颠倒或超出 [min, max]"
    return None


def check_quantiles(
    findings: Findings, entries: list[tuple[str, Any]], source: str
) -> None:
    problems = []
    for label, stats in entries:
        problem = quantile_problem(stats)
        if problem:
            problems.append({"entry": label, "reason": problem})
    if problems:
        first = problems[0]
        findings.warn(
            "stats",
            "STATS_QUANTILE_INVALID",
            f"{source} 中 {len(problems)} 项分位数异常（如 {first['entry']}: {first['reason']}）",
            detail={"source": source, "count": len(problems), "entries": problems[:20]},
        )


def episode_quantile_mismatch(view: np.ndarray, stats: Any) -> list[str]:
    if not isinstance(stats, dict) or quantile_problem(stats) is not None:
        return []
    keys = _quantile_keys(stats)
    if not keys:
        return []
    stored = [stats_array(stats[k]).reshape(-1) for k in keys]
    if any(s.size != view.shape[1] for s in stored):
        return []
    actual = np.percentile(view, [int(k[1:]) for k in keys], axis=0)
    span = np.ptp(view, axis=0)
    tol = 1e-3 + 0.1 * span
    return [k for k, s, a in zip(keys, stored, actual, strict=True) if np.any(np.abs(s - a) > tol)]


def _bound(value: Any, width: int) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(width, arr[0])
    if arr.size != width:
        raise ValueError(f"配置长度 {arr.size} 与通道数 {width} 不一致")
    return arr


def _limit_conflict(limit: FeatureLimit) -> str | None:
    low, high, delta = (
        None if v is None else np.asarray(v, dtype=np.float64).reshape(-1)
        for v in (limit.min, limit.max, limit.max_delta)
    )
    if delta is not None and np.any(delta < 0):
        return "max_delta 不能为负数"
    if (
        low is not None and high is not None
        and (low.size == high.size or 1 in (low.size, high.size))
        and np.any(low > high)
    ):
        return "min 不能大于 max"
    return None


def _pair_channels(features: dict[str, Any], a_w: int, s_w: int) -> tuple[list[int], list[int]]:
    a_names = channel_names(features.get("action"))
    s_names = channel_names(features.get("observation.state"))
    if a_names and s_names and len(a_names) == a_w and len(s_names) == s_w:
        lookup = {_ROLE_PREFIX.sub("", n.lower()): i for i, n in enumerate(s_names)}
        pairs = [
            (i, lookup[key])
            for i, n in enumerate(a_names)
            if (key := _ROLE_PREFIX.sub("", n.lower())) in lookup
        ]
        if pairs and (a_w == s_w or len(pairs) >= 3):
            return [p[0] for p in pairs], [p[1] for p in pairs]
    if a_w == s_w:
        return list(range(a_w)), list(range(s_w))
    return [], []


def estimate_lag(action: np.ndarray, state: np.ndarray, max_lag: int) -> tuple[int, float] | None:
    """Return how many frames `state` trails `action`, using velocity correlation."""
    # ponytail: lag is estimated on the leading window of very long episodes.
    window = max(4000, 20 * max_lag)
    action, state = action[:window], state[:window]
    va, vs = action[1:] - action[:-1], state[1:] - state[:-1]
    n = len(va)
    if n < 4 * max_lag or max_lag < 1:
        return None
    sa, ss = va.std(axis=0), vs.std(axis=0)
    keep = (sa > 1e-4 * (np.abs(va).mean(axis=0) + 1e-12)) & (
        ss > 1e-4 * (np.abs(vs).mean(axis=0) + 1e-12)
    )
    keep &= (sa > 1e-9) & (ss > 1e-9)
    if not keep.any():
        return None
    va = (va[:, keep] - va[:, keep].mean(axis=0)) / sa[keep]
    vs = (vs[:, keep] - vs[:, keep].mean(axis=0)) / ss[keep]
    width = va.shape[1]
    best_lag, best = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        x = va[max(0, -lag):n - max(0, lag)]
        y = vs[max(0, lag):n - max(0, -lag)]
        corr = float(np.einsum("ij,ij->", x, y)) / (len(x) * width)
        if corr > best:
            best_lag, best = lag, corr
    return best_lag, best


@dataclass(slots=True)
class _Signal:
    ep: int
    task: str
    length: int
    low: np.ndarray
    high: np.ndarray
    motion: Any = None
    step: Any = None
    glitch: Any = None
    at_low: Any = None
    at_high: Any = None
    discrete: Any = None
    traj: np.ndarray | None = None
    lag: tuple[int, float] | None = None


@dataclass(slots=True)
class SignalAudit:
    cfg: InspectConfig
    features: dict[str, Any]
    fps: float | None
    not_checked: dict[str, str]
    signals: list[_Signal] = field(default_factory=list)
    pairs: tuple[list[int], list[int]] | None = None
    pair_shape: tuple[int, int] | None = None
    profile_errors: dict[str, str] = field(default_factory=dict)
    profile_ran: set[str] = field(default_factory=set)
    pending: list[tuple[str, int, int, float, dict[str, Any]]] = field(default_factory=list)
    summarize: bool = True

    def _profile_error(self, key: str, reason: str) -> None:
        self.profile_errors.setdefault(key, reason)

    def _scan_signal_health(
        self, findings: Findings, ep: int, feature: str, mat: np.ndarray | None
    ) -> None:
        """Per-episode all-zero / near-frozen checks; independent of MIN_GROUP."""
        view = None if mat is None else _as_matrix(mat)
        if view is None or view.shape[1] > MAX_SIGNAL_CHANNELS:
            return
        if np.all(np.abs(view) <= ALL_ZERO_ATOL):
            findings.warn(
                "data",
                "SIGNAL_ALL_ZERO",
                f"Episode {ep}: {feature} 信号全为零",
                detail={"episode_index": ep, "feature": feature},
            )
            return
        n_diff = len(view) - 1
        if len(view) < NEAR_FROZEN_MIN_FRAMES or n_diff <= 0:
            return
        names = _feature_names(self.features.get(feature), view.shape[1])
        mag = np.abs(np.diff(view, axis=0))
        allow = max(1, int(0.001 * n_diff))
        span = np.ptp(view, axis=0)
        frozen: list[int] = []
        fracs: list[float] = []
        for c in range(view.shape[1]):
            # Constant channels are already reported as FEATURE_DEAD_CHANNEL.
            if span[c] <= DEAD_CHANNEL_ATOL:
                continue
            label = names[c] if names is not None else None
            if _skip_stuck_channel(view[:, c], label):
                continue
            scale = float(np.max(np.abs(view[:, c])))
            tol = NEAR_FROZEN_ATOL + 1e-5 * scale
            moving = np.flatnonzero(mag[:, c] > tol)
            # One interior glitch is two adjacent diffs; treat that as one isolated change.
            isolated = moving.size <= allow or (
                moving.size == 2 and int(moving[1]) == int(moving[0]) + 1
            )
            if isolated:
                frozen.append(c)
                fracs.append(1.0 - moving.size / n_diff)
        if not frozen:
            return
        shown = frozen[:8]
        findings.warn(
            "data",
            "SIGNAL_NEAR_FROZEN",
            f"Episode {ep}: {feature} 通道接近冻结 {shown[:5]}",
            detail={
                "episode_index": ep,
                "feature": feature,
                "channels": shown,
                "channel_names": [
                    names[c] if names is not None else str(c) for c in shown
                ],
                "near_zero_fraction": [round(fracs[i], 6) for i in range(len(shown))],
            },
        )

    def observe(
        self,
        findings: Findings,
        ep: int,
        task: str,
        mats: dict[str, np.ndarray],
        stats: dict[str, dict[str, Any]],
    ) -> None:
        profile = self.cfg.profile
        for name, limit in profile.limits.items():
            mat = mats.get(name)
            if mat is None:
                continue
            width = mat.shape[1]
            try:
                if conflict := _limit_conflict(limit):
                    raise ValueError(conflict)
                low, high, delta = (_bound(v, width) for v in (limit.min, limit.max, limit.max_delta))
            except ValueError as exc:
                self._profile_error(f"limits.{name}", str(exc))
                continue
            if low is not None or high is not None or (delta is not None and len(mat) > 1):
                self.profile_ran.add(f"limits.{name}")
            bad = np.zeros(width, dtype=bool)
            if low is not None:
                bad |= stats[name]["min"] < low
            if high is not None:
                bad |= stats[name]["max"] > high
            if bad.any():
                chans = np.flatnonzero(bad).tolist()
                findings.warn(
                    "data", "FEATURE_OUT_OF_RANGE",
                    f"Episode {ep}: {name} 通道超出配置范围 {chans[:5]}",
                    detail={"episode_index": ep, "feature": name, "channels": chans[:8]},
                )
            if delta is not None and len(mat) > 1:
                jumps = np.flatnonzero(np.abs(np.diff(mat, axis=0)).max(axis=0) > delta).tolist()
                if jumps:
                    findings.warn(
                        "data", "FEATURE_DISCONTINUITY",
                        f"Episode {ep}: {name} 通道跳变超过配置上限 {jumps[:5]}",
                        detail={"episode_index": ep, "feature": name, "channels": jumps[:8]},
                    )

        action = mats.get("action")
        state = mats.get("observation.state")
        self._scan_signal_health(findings, ep, "action", action)
        self._scan_signal_health(findings, ep, "observation.state", state)
        primary = "action" if action is not None else "observation.state"
        mat = mats.get(primary)
        if mat is None or len(mat) < 3:
            return
        if mat.shape[1] > MAX_SIGNAL_CHANNELS:
            self.not_checked["signal_quality"] = f"{primary} 通道数超过 {MAX_SIGNAL_CHANNELS}"
            return
        st = stats[primary]
        low, high = st["min"], st["max"]
        signal = _Signal(ep=ep, task=task, length=len(mat), low=low, high=high)
        if self.summarize:
            diff = mat[1:] - mat[:-1]
            mag = np.abs(diff)
            reverse = (diff[:-1] * diff[1:]) < 0
            glitch = np.minimum(mag[:-1], mag[1:])
            glitch[~reverse] = 0.0
            tol = 1e-8 + 1e-5 * np.maximum(np.abs(low), np.abs(high))
            k95 = min(len(mag) - 1, int(0.95 * len(mag)))
            signal.motion = mag.sum(axis=0)
            signal.step = np.partition(mag, k95, axis=0)[k95]
            signal.glitch = glitch.max(axis=0)
            signal.at_low = np.count_nonzero(mat - low <= tol, axis=0) / len(mat)
            signal.at_high = np.count_nonzero(high - mat <= tol, axis=0) / len(mat)
            signal.discrete = (signal.at_low + signal.at_high) >= 0.999
            if self.cfg.check_all_episodes:
                idx = np.linspace(0, len(mat) - 1, _TRAJ_POINTS).round().astype(np.int64)
                signal.traj = mat[idx].astype(np.float32)
        if action is not None and state is not None and len(action) == len(state):
            signal.lag = self._lag(action, state)
            self._tracking(ep, action, state)
        if action is not None:
            self._gripper(ep, action)
        self.signals.append(signal)

    def _lag(self, action: np.ndarray, state: np.ndarray) -> tuple[int, float] | None:
        shape = (action.shape[1], state.shape[1])
        if self.pair_shape != shape:
            self.pair_shape = shape
            self.pairs = _pair_channels(self.features, *shape)
        a_idx, s_idx = self.pairs or ([], [])
        if not a_idx:
            return None
        max_lag = max(3, round(self.fps or 10))
        if len(action) <= 4 * max_lag:
            max_lag = max(0, (len(action) - 2) // 4)
        if max_lag < 3:
            return None
        return estimate_lag(action[:, a_idx], state[:, s_idx], max_lag)

    def _gripper(self, ep: int, action: np.ndarray) -> None:
        dims = self.cfg.profile.gripper_dims
        if not dims:
            return
        if any(d < 0 or d >= action.shape[1] for d in dims):
            self._profile_error("gripper_dims", f"通道索引超出 action 范围 0-{action.shape[1] - 1}")
            return
        self.profile_ran.add("gripper_chatter")
        seconds = len(action) / (self.fps or 10)
        for d in dims:
            col = action[:, d]
            span = float(np.ptp(col))
            if span <= 1e-8:
                continue
            # Count reversals between swings larger than 20% of the channel range.
            reversals, direction, anchor = 0, 0, col[0]
            for value in col[1:]:
                move = value - anchor
                if abs(move) >= 0.2 * span:
                    new_dir = 1 if move > 0 else -1
                    if direction and new_dir != direction:
                        reversals += 1
                    direction, anchor = new_dir, value
                elif direction and move * direction > 0:
                    anchor = value
            rate = reversals / seconds
            if reversals >= 6 and rate > 2.0:
                self.pending.append(("gripper", ep, d, span, {"reversals": reversals, "rate": rate}))

    def _tracking(self, ep: int, action: np.ndarray, state: np.ndarray) -> None:
        pairs = self.cfg.profile.tracking_pairs
        if not pairs:
            return
        if any(not (0 <= a < action.shape[1] and 0 <= s < state.shape[1]) for a, s in pairs):
            self._profile_error("tracking_pairs", "通道索引超出 action/observation.state 范围")
            return
        win = max(5, round(self.fps or 10))
        if len(action) <= win:
            return
        self.profile_ran.add("tracking_stall")
        for a, s in pairs:
            ac, sc = action[:, a], state[:, s]
            span = float(np.ptp(ac))
            if span <= 1e-8:
                continue
            best = (0.0, 0)
            for start in range(0, len(ac) - win + 1, max(1, win // 2)):
                a_move = float(np.ptp(ac[start:start + win]))
                if a_move > best[0] and a_move > 0.2 * span:
                    s_move = float(np.ptp(sc[start:start + win]))
                    if s_move < 0.05 * a_move:
                        best = (a_move, start)
            if best[0] > 0:
                self.pending.append(("stall", ep, a, best[0], {"state": s, "frame": best[1]}))

    def _finish_pending(self, findings: Findings) -> None:
        if not self.pending or not self.signals:
            return
        width = self.signals[0].low.size
        same = [s for s in self.signals if s.low.size == width]
        spans = np.sort(np.array([s.high - s.low for s in same]), axis=0)
        scale = spans[int(0.9 * (len(spans) - 1))]
        stalls: dict[int, list[dict[str, int]]] = {}
        for kind, ep, d, amount, info in self.pending:
            if d >= width or amount < 0.2 * scale[d]:
                continue
            if kind == "gripper":
                findings.warn(
                    "data", "GRIPPER_CHATTER",
                    f"Episode {ep}: 夹爪通道 {d} 抖动"
                    f"（{info['reversals']} 次反向，{info['rate']:.1f} 次/秒）",
                    detail={"episode_index": ep, "channel": d, "reversals": info["reversals"]},
                )
            else:
                stalls.setdefault(ep, []).append({"action": d, **info})
        for ep, items in stalls.items():
            findings.warn(
                "data", "TRACKING_STALL",
                f"Episode {ep}: action 变化但对应状态未跟随（如通道 {items[0]['action']}）",
                detail={"episode_index": ep, "pairs": items[:8]},
            )

    def finish(self, findings: Findings, exact_dups: list[list[int]]) -> None:
        profile = self.cfg.profile
        for name, limit in profile.limits.items():
            key = f"limits.{name}"
            feature = self.features.get(name)
            dtype = feature.get("dtype") if isinstance(feature, dict) else None
            if name not in self.features or not (
                name == "action" or name.startswith("observation.")
            ):
                self._profile_error(key, "只能配置已声明的 action/observation.* 特征")
            elif dtype in {"video", "image", "string"}:
                self._profile_error(key, f"{dtype} 特征不支持数值范围检查")
            elif conflict := _limit_conflict(limit):
                self._profile_error(key, conflict)
            if key in self.profile_errors:
                self.not_checked[key] = f"配置无效: {self.profile_errors[key]}"
            elif key not in self.profile_ran:
                self.not_checked[key] = "没有可用的数值数据或未设置有效范围"
        for key, reason in self.profile_errors.items():
            findings.warn(
                "config", "INSPECT_PROFILE_INVALID", f"检查配置 {key} 无效: {reason}",
                detail={"key": key, "reason": reason},
            )
        for key, option, enabled, needed in (
            ("limits", "limits", profile.limits, ()),
            ("gripper_chatter", "gripper_dims", profile.gripper_dims, ("action",)),
            ("tracking_stall", "tracking_pairs", profile.tracking_pairs, ("action", "observation.state")),
        ):
            if not enabled:
                self.not_checked[key] = "未通过 --profile 配置"
            elif missing := [n for n in needed if n not in self.features]:
                self.not_checked[key] = f"缺少特征 {', '.join(missing)}"
            elif option in self.profile_errors:
                self.not_checked[key] = f"配置无效: {self.profile_errors[option]}"
            elif key != "limits" and key not in self.profile_ran:
                self.not_checked[key] = self.not_checked.get(
                    "signal_quality", f"没有足够长且可用的 {'/'.join(needed)} 数据"
                )

        self._finish_pending(findings)
        signals = self.signals
        if signals:
            width = signals[0].low.size
            signals = [s for s in signals if s.low.size == width]
        self._finish_lag(findings, signals)
        if len(signals) < MIN_GROUP:
            reason = f"可用 episode 少于 {MIN_GROUP} 条（当前 {len(signals)} 条）"
            for key in ("dataset_calibration", "relative_idle", "near_duplicate"):
                self.not_checked[key] = reason
            return
        low = np.min([s.low for s in signals], axis=0)
        high = np.max([s.high for s in signals], axis=0)
        span = high - low
        self._finish_glitches(findings, signals, span)
        self._finish_clipping(findings, signals, low, high)
        self._finish_idle(findings, signals)
        if self.cfg.check_all_episodes:
            self._finish_near_duplicates(findings, signals, low, span, exact_dups)
        else:
            self.not_checked["near_duplicate"] = "仅在 --all 全量检查时执行"

    def _finish_lag(self, findings: Findings, signals: list[_Signal]) -> None:
        trusted = [(s.ep, s.lag[0], s.lag[1]) for s in signals if s.lag and s.lag[1] >= 0.6]
        if not trusted:
            if self.pairs is not None and not self.pairs[0]:
                reason = "action 与 observation.state 维度不同且缺少可配对的通道名"
            else:
                reason = "缺少足够长且相关的 action/observation.state 速度信号"
            self.not_checked["action_state_lag"] = reason
            return
        fps = self.fps or 10
        lags = np.array([t[1] for t in trusted])
        median = float(np.median(lags))
        absolute = max(3, math.ceil(0.5 * fps))
        relative = max(3, math.ceil(0.3 * fps))
        flagged = []
        for ep, lag, corr in trusted:
            off = abs(lag - median) >= relative if len(trusted) >= MIN_GROUP else False
            if abs(lag) >= absolute or off:
                flagged.append({"episode_index": ep, "lag_frames": lag, "correlation": round(corr, 3)})
        if flagged:
            first = flagged[0]
            findings.warn(
                "data",
                "ACTION_STATE_LAG",
                f"{len(flagged)} 条 episode 的 action 与 observation.state 存在时间错位"
                f"（如 episode {first['episode_index']}: {first['lag_frames']} 帧，"
                f"数据集中位数 {median:g} 帧）",
                detail={
                    "count": len(flagged),
                    "median_lag_frames": median,
                    "episodes": flagged[:20],
                },
            )

    def _finish_glitches(self, findings: Findings, signals: list[_Signal], span: np.ndarray) -> None:
        steps = np.array([s.step for s in signals])
        active = steps > 1e-9
        ref = np.zeros(span.size)
        for c in range(span.size):
            vals = steps[active[:, c], c]
            if len(vals) >= MIN_GROUP // 2:
                ref[c] = np.median(vals)
        limit = np.maximum(8.0 * ref, 0.05 * span)
        limit[ref <= 0] = np.inf
        reported = {f.detail.get("episode_index") for f in findings if f.code == "ACTION_SPIKE"}
        primary = "action" if "action" in self.features else "observation.state"
        width = int(span.size)
        names = _feature_names(self.features.get(primary), width)
        step_limit = 8.0 * ref
        span_limit = 0.05 * span
        for s in signals:
            if s.ep in reported:
                continue
            chans = np.flatnonzero((s.glitch > limit) & ~s.discrete).tolist()
            if chans:
                shown = chans[:8]
                jumps = [float(s.glitch[c]) for c in shown]
                worst = int(np.argmax(s.glitch[shown]))
                findings.warn(
                    "data", "SIGNAL_GLITCH",
                    f"Episode {s.ep}: 通道出现相对数据集异常的瞬时跳变 {shown[:5]}",
                    detail={
                        "episode_index": s.ep,
                        "channels": shown,
                        "channel_names": [
                            names[c] if names is not None else str(c) for c in shown
                        ],
                        "jump": jumps[worst],
                        "jumps": jumps,
                        "abs_threshold": float(span_limit[shown[worst]]),
                        "ratio_threshold": float(step_limit[shown[worst]]),
                    },
                )

    def _finish_clipping(
        self, findings: Findings, signals: list[_Signal], low: np.ndarray, high: np.ndarray
    ) -> None:
        span = high - low
        tol = 1e-8 + 1e-5 * np.maximum(np.abs(low), np.abs(high))
        reported = {
            f.detail.get("episode_index"): set(f.detail.get("channels", []))
            for f in findings
            if f.code == "ACTION_SATURATED"
        }
        hits: dict[int, list[int]] = {}
        for edge, side in ((low, "low"), (high, "high")):
            touch = np.array([np.abs(getattr(s, side) - edge) <= tol for s in signals])
            dwell = np.array([getattr(s, f"at_{side}") for s in signals])
            shared = (touch.sum(axis=0) >= 3) & (span > 1e-8)
            dwell = np.where(touch, dwell, 0.0)
            # A shared resting pose is normal; flag only unusual dwell at the extreme.
            limit = np.maximum(0.5, np.median(dwell, axis=0) + 0.4)
            for i, s in enumerate(signals):
                mask = shared & (dwell[i] >= limit) & ~s.discrete
                for c in np.flatnonzero(mask).tolist():
                    if c not in reported.get(s.ep, ()):
                        hits.setdefault(s.ep, []).append(c)
        for ep, chans in hits.items():
            chans = sorted(set(chans))
            findings.warn(
                "data", "SIGNAL_CLIPPED",
                f"Episode {ep}: 通道长时间停留在数据集极值 {chans[:5]}",
                detail={"episode_index": ep, "channels": chans[:8]},
            )

    def _finish_idle(self, findings: Findings, signals: list[_Signal]) -> None:
        groups: dict[str, list[_Signal]] = {}
        for s in signals:
            groups.setdefault(s.task, []).append(s)
        checked = False
        for members in groups.values():
            if len(members) < MIN_GROUP:
                continue
            checked = True
            motion = np.array([s.motion for s in members])
            ref = np.median(motion, axis=0)
            active = ref > 1e-8
            if not active.any():
                continue
            ratio = (motion[:, active] / ref[active]).mean(axis=1)
            for s, r in zip(members, ratio, strict=True):
                if 0 < r < 0.1:
                    findings.warn(
                        "data", "EPISODE_LOW_MOTION",
                        f"Episode {s.ep}: 运动量仅为同任务中位数的 {r:.1%}",
                        detail={"episode_index": s.ep, "ratio": round(float(r), 4)},
                    )
        if not checked:
            self.not_checked["relative_idle"] = f"没有包含至少 {MIN_GROUP} 条 episode 的任务"

    def _finish_near_duplicates(
        self,
        findings: Findings,
        signals: list[_Signal],
        low: np.ndarray,
        span: np.ndarray,
        exact_dups: list[list[int]],
    ) -> None:
        active = span > 1e-8
        if not active.any():
            return
        dup_of = {ep: i for i, group in enumerate(exact_dups) for ep in group}
        seen: set[int] = set()
        items: list[_Signal] = []
        for s in signals:
            if s.traj is None or s.motion.max() <= 1e-8:
                continue
            group = dup_of.get(s.ep)
            if group is not None:
                if group in seen:
                    continue
                seen.add(group)
            items.append(s)
        if len(items) < 2:
            return
        items.sort(key=lambda s: s.length)
        trajs = np.array(
            [((s.traj[:, active] - low[active]) / span[active]).reshape(-1) for s in items],
            dtype=np.float32,
        )
        lengths = np.array([s.length for s in items])
        stops = np.searchsorted(lengths, lengths * 1.05, side="right")
        chunk = max(1, (1 << 20) // trajs.shape[1])
        buf = np.empty((min(chunk, len(items)), trajs.shape[1]), dtype=np.float32)

        # ponytail: pairwise within a 5% length window; hash-bucket if datasets grow huge.
        def distances(rows):
            for i in rows:
                for j in range(i + 1, int(stops[i]), chunk):
                    part = trajs[j:min(j + chunk, int(stops[i]))]
                    diff = buf[:len(part)]
                    np.subtract(part, trajs[i], out=diff)
                    np.abs(diff, out=diff)
                    yield i, j, diff.mean(axis=1)

        nearest = np.full(len(items), np.inf)
        for i, j, dist in distances(range(len(items) - 1)):
            nearest[i] = min(nearest[i], float(dist.min()))
            np.minimum(nearest[j:j + len(dist)], dist, out=nearest[j:j + len(dist)])
        finite = nearest[np.isfinite(nearest)]
        if not finite.size:
            return
        limit = min(0.005, 0.25 * float(np.median(finite)))
        rows = np.flatnonzero(nearest[:-1] < limit).tolist()
        if not rows:
            return
        # Second pass keeps memory bounded; only the first 20 pairs are reported.
        eps = np.array([s.ep for s in items])
        count = 0
        pairs: list[tuple[int, int]] = []
        for i, j, dist in distances(rows):
            hits = eps[j + np.flatnonzero(dist < limit)]
            if not hits.size:
                continue
            count += hits.size
            a = int(eps[i])
            hits = np.sort(hits)[:20]
            pairs = heapq.nsmallest(20, [*pairs, *((min(a, b), max(a, b)) for b in hits.tolist())])
        if count:
            shown = [list(p) for p in pairs]
            findings.warn(
                "data",
                "NEAR_DUPLICATE_EPISODE",
                f"发现 {count} 对近似重复的数值轨迹（如 {shown[0]}）",
                detail={"count": count, "pairs": shown, "scope": "numeric_trajectory"},
            )
