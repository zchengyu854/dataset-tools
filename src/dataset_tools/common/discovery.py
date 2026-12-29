"""Heuristic auto-discovery of stereo videos, calibration, and timestamp files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dataset_tools.analysis.stereo.config import AuditConfig

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".ts"}
CALIB_EXTENSIONS = {".yaml", ".yml", ".json", ".xml", ".txt", ".ini"}
TIMESTAMP_EXTENSIONS = {".txt", ".csv", ".tsv", ".json", ".jsonl"}

_LEFT_PATTERNS = [
    (re.compile(r"(^|[_\-/\s.])left([_\-/\s.]|$)", re.IGNORECASE), 10),
    (re.compile(r"(^|[_\-/\s.])cam[_\-]?0([_\-/\s.]|$)", re.IGNORECASE), 9),
    (re.compile(r"(^|[_\-/\s.])stereo[_\-]?l([_\-/\s.]|$)", re.IGNORECASE), 8),
    (re.compile(r"(^|[_\-/\s.])(img|rgb|vid|video|camera)[_\-]?l([_\-/\s.]|$)", re.IGNORECASE), 7),
    (re.compile(r"[_\-]l(\.[^.]+)?$", re.IGNORECASE), 5),
    (re.compile(r"[_\-]0(\.[^.]+)?$", re.IGNORECASE), 3),
]

_RIGHT_PATTERNS = [
    (re.compile(r"(^|[_\-/\s.])right([_\-/\s.]|$)", re.IGNORECASE), 10),
    (re.compile(r"(^|[_\-/\s.])cam[_\-]?1([_\-/\s.]|$)", re.IGNORECASE), 9),
    (re.compile(r"(^|[_\-/\s.])stereo[_\-]?r([_\-/\s.]|$)", re.IGNORECASE), 8),
    (re.compile(r"(^|[_\-/\s.])(img|rgb|vid|video|camera)[_\-]?r([_\-/\s.]|$)", re.IGNORECASE), 7),
    (re.compile(r"[_\-]r(\.[^.]+)?$", re.IGNORECASE), 5),
    (re.compile(r"[_\-]1(\.[^.]+)?$", re.IGNORECASE), 3),
]

_CALIB_KEYWORDS = [
    ("camchain", 12),
    ("stereo_calib", 12),
    ("calib", 10),
    ("calibration", 10),
    ("camera_info", 8),
    ("intrinsic", 8),
    ("extrinsic", 7),
    ("camera", 4),
    ("stereo", 3),
]

_TS_KEYWORDS = [
    ("timestamp", 12),
    ("timestamps", 12),
    ("frame_time", 10),
    ("times", 8),
    ("pts", 7),
    ("sync", 5),
    ("time", 4),
]

_SBS_HINTS = re.compile(r"(sbs|side[_\-]?by[_\-]?side|stereo)", re.IGNORECASE)
_TB_HINTS = re.compile(r"(^|[_\-.])(tb|top[_\-]?bottom|over[_\-]?under)([_\-.]|$)", re.IGNORECASE)


@dataclass
class DiscoveredAssets:
    root: Path
    layout: Literal["separate", "sbs", "tb", "missing"] = "missing"
    left_video: Path | None = None
    right_video: Path | None = None
    stereo_video: Path | None = None
    calib_path: Path | None = None
    left_timestamps: Path | None = None
    right_timestamps: Path | None = None
    shared_timestamps: Path | None = None
    all_videos: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _match_eye_score(rel_str: str, patterns: list[tuple[re.Pattern[str], int]]) -> int:
    best = 0
    for pat, score in patterns:
        if pat.search(rel_str):
            best = max(best, score)
    return best


def _resolve_pattern(root: Path, pattern: str | None) -> Path | None:
    if not pattern:
        return None
    direct = Path(pattern)
    if direct.is_absolute() and direct.exists():
        return direct
    candidate = root / pattern
    if candidate.exists():
        return candidate
    matches = sorted(root.glob(pattern))
    for m in matches:
        if m.is_file():
            return m
    return None


def _collect_candidate_files(root: Path, max_depth: int = 4) -> list[Path]:
    files: list[Path] = []
    root_parts = len(root.parts)
    for path in root.rglob("*"):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if len(path.parts) - root_parts > max_depth:
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


def _pick_calibration(root: Path, files: list[Path], exclude: set[Path]) -> Path | None:
    scored: list[tuple[int, int, Path]] = []
    for p in files:
        if p in exclude:
            continue
        ext = p.suffix.lower()
        if ext not in CALIB_EXTENSIONS:
            continue
        rel = p.relative_to(root).as_posix().lower()
        # Avoid mistaking timestamp files or READMEs for calibration files.
        if any(tok in rel for tok in ("timestamp", "readme", "license", "summary", "report")):
            continue
        score = 0
        for kw, weight in _CALIB_KEYWORDS:
            if kw in rel:
                score = max(score, weight)
        if score == 0:
            continue
        if ext in {".yaml", ".yml", ".json"}:
            score += 3
        elif ext == ".xml":
            score += 2
        depth = len(p.relative_to(root).parts)
        scored.append((score, -depth, p))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1], item[2].name), reverse=True)
    return scored[0][2]


def _csv_header_has_time(path: Path) -> bool:
    if path.suffix.lower() not in {".csv", ".tsv"}:
        return False
    try:
        first_line = path.read_text(encoding="utf-8", errors="ignore").splitlines()[0].lower()
    except (OSError, IndexError):
        return False
    return any(tok in first_line for tok in ("time_s", "timestamp", "time_ns", "time_ms", "time_us", "pts"))


def _pick_timestamps(
    root: Path, files: list[Path], exclude: set[Path]
) -> tuple[Path | None, Path | None, Path | None]:
    candidates: list[tuple[int, Path, int, int]] = []
    for p in files:
        if p in exclude:
            continue
        ext = p.suffix.lower()
        if ext not in TIMESTAMP_EXTENSIONS:
            continue
        rel = p.relative_to(root).as_posix().lower()
        if any(tok in rel for tok in ("calib", "camchain", "readme", "profile", "report", "imu", "label")):
            continue
        ts_score = 0
        for kw, weight in _TS_KEYWORDS:
            if kw in rel:
                ts_score = max(ts_score, weight)
        if ts_score == 0 and _csv_header_has_time(p):
            ts_score = 6
        if ts_score == 0:
            continue
        l_score = _match_eye_score(rel, _LEFT_PATTERNS)
        r_score = _match_eye_score(rel, _RIGHT_PATTERNS)
        candidates.append((ts_score, p, l_score, r_score))

    if not candidates:
        return None, None, None

    left_cands = [c for c in candidates if c[2] > c[3] and c[2] > 0]
    right_cands = [c for c in candidates if c[3] > c[2] and c[3] > 0]
    shared_cands = [c for c in candidates if c[2] == c[3]]

    left_path = (
        max(left_cands, key=lambda c: (c[0] + c[2], -len(c[1].parts)))[1]
        if left_cands
        else None
    )
    right_path = (
        max(right_cands, key=lambda c: (c[0] + c[3], -len(c[1].parts)))[1]
        if right_cands
        else None
    )
    shared_path = (
        max(shared_cands, key=lambda c: (c[0], -len(c[1].parts)))[1]
        if shared_cands
        else None
    )
    if left_path or right_path:
        return left_path, right_path, None
    return None, None, shared_path


def discover_assets(dataset_dir: Path, config: AuditConfig) -> DiscoveredAssets:
    """Discover stereo videos, calibration, and timestamps using overrides + heuristics."""
    root = dataset_dir.resolve()
    assets = DiscoveredAssets(root=root)
    files = _collect_candidate_files(root)
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTENSIONS]
    assets.all_videos = videos

    # 1. Explicit CLI or profile overrides for videos
    left_v = config.left_video or _resolve_pattern(root, config.profile.left_video)
    right_v = config.right_video or _resolve_pattern(root, config.profile.right_video)
    stereo_v = config.stereo_video or _resolve_pattern(root, config.profile.stereo_video)
    req_layout = config.effective_layout()

    if stereo_v is not None:
        assets.stereo_video = stereo_v.resolve()
        assets.left_video = assets.stereo_video
        assets.right_video = assets.stereo_video
        if req_layout in ("sbs", "tb"):
            assets.layout = req_layout
        elif _TB_HINTS.search(stereo_v.name):
            assets.layout = "tb"
        else:
            assets.layout = "sbs"
    elif left_v is not None or right_v is not None:
        assets.left_video = left_v.resolve() if left_v else None
        assets.right_video = right_v.resolve() if right_v else None
        assets.layout = "separate"
    elif len(videos) >= 2 and req_layout in ("auto", "separate"):
        scored_l = sorted(
            videos,
            key=lambda p: (
                _match_eye_score(p.relative_to(root).as_posix(), _LEFT_PATTERNS),
                -_match_eye_score(p.relative_to(root).as_posix(), _RIGHT_PATTERNS),
                p.stat().st_size,
            ),
            reverse=True,
        )
        best_l = scored_l[0]
        remaining = [v for v in videos if v != best_l]
        scored_r = sorted(
            remaining,
            key=lambda p: (
                _match_eye_score(p.relative_to(root).as_posix(), _RIGHT_PATTERNS),
                -_match_eye_score(p.relative_to(root).as_posix(), _LEFT_PATTERNS),
                p.stat().st_size,
            ),
            reverse=True,
        )
        best_r = scored_r[0]
        l_sig = _match_eye_score(best_l.relative_to(root).as_posix(), _LEFT_PATTERNS)
        r_sig = _match_eye_score(best_r.relative_to(root).as_posix(), _RIGHT_PATTERNS)
        if l_sig == 0 and r_sig == 0:
            # Deterministic alphabetical fallback when names lack left/right tokens
            pair = sorted(videos[:2])
            best_l, best_r = pair[0], pair[1]
            assets.notes.append(
                f"Video filenames lack left/right tokens; assumed left={best_l.name}, right={best_r.name}."
            )
        assets.left_video = best_l
        assets.right_video = best_r
        assets.layout = "separate"
    elif len(videos) == 1:
        single = videos[0]
        assets.stereo_video = single
        assets.left_video = single
        assets.right_video = single
        if req_layout in ("sbs", "tb"):
            assets.layout = req_layout
        elif _TB_HINTS.search(single.name):
            assets.layout = "tb"
        elif _SBS_HINTS.search(single.name):
            assets.layout = "sbs"
        else:
            # Video module will confirm aspect ratio; default single-video stereo layout to SBS
            assets.layout = "sbs"
            assets.notes.append(
                f"Single video detected ({single.name}); treating as stereo (default SBS, refined by aspect ratio)."
            )
    else:
        assets.layout = "missing"
        assets.notes.append("No video files discovered in dataset directory.")

    # 2. Calibration file
    calib = config.calib_path or _resolve_pattern(root, config.profile.calib)
    if calib is None:
        calib = _pick_calibration(root, files, exclude=set(videos))
    assets.calib_path = calib.resolve() if calib else None

    # 3. Timestamp files
    exclude_ts = set(videos)
    if assets.calib_path:
        exclude_ts.add(assets.calib_path)
    l_ts = config.left_timestamps_path or _resolve_pattern(root, config.profile.left_timestamps)
    r_ts = config.right_timestamps_path or _resolve_pattern(root, config.profile.right_timestamps)
    s_ts = config.timestamps_path or _resolve_pattern(root, config.profile.timestamps)
    if l_ts is None and r_ts is None and s_ts is None:
        l_ts, r_ts, s_ts = _pick_timestamps(root, files, exclude=exclude_ts)
    assets.left_timestamps = l_ts.resolve() if l_ts else None
    assets.right_timestamps = r_ts.resolve() if r_ts else None
    assets.shared_timestamps = s_ts.resolve() if s_ts else None

    return assets


def discover_sequence_dirs(root_dir: Path) -> list[Path]:
    """Discover sequence subdirectories containing video files under a batch root."""
    root = root_dir.resolve()
    sequences: list[Path] = []

    def _walk(curr: Path, depth: int) -> None:
        if depth > 4:
            return
        try:
            entries = sorted(curr.iterdir())
        except PermissionError:
            return
        subdirs = [e for e in entries if e.is_dir() and not e.name.startswith(".")]
        direct_videos = [
            e for e in entries if e.is_file() and e.suffix.lower() in VIDEO_EXTENSIONS
        ]
        if curr != root and direct_videos:
            sequences.append(curr)
            return
        # Check whether subdirectories themselves look like camera subfolders (e.g. cam0/, cam1/)
        if curr != root and subdirs:
            cam_like = [
                d
                for d in subdirs
                if (
                    _match_eye_score(d.name, _LEFT_PATTERNS) > 0
                    or _match_eye_score(d.name, _RIGHT_PATTERNS) > 0
                )
                and any(
                    f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS for f in d.iterdir()
                )
            ]
            if len(cam_like) >= 2:
                sequences.append(curr)
                return
        for d in subdirs:
            _walk(d, depth + 1)

    _walk(root, 0)
    return sorted(set(sequences))
