"""Single-pass streaming os.scandir scanner with deterministic sampling and bounded video summaries."""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from dataset_tools.basic.models import (
    DirectoryNode,
    InspectAnomaly,
    ModalityCategory,
    RawInspectConfig,
)
from dataset_tools.common.discovery import (
    _LEFT_PATTERNS,
    _RIGHT_PATTERNS,
    _SBS_HINTS,
    _TB_HINTS,
    CALIB_EXTENSIONS,
    TIMESTAMP_EXTENSIONS,
    VIDEO_EXTENSIONS,
    _match_eye_score,
)
from dataset_tools.common.sampling import select_sample_indices

IMAGE_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".pgm", ".ppm", ".gif",
})
TABULAR_EXTENSIONS = frozenset({".parquet", ".pq", ".csv", ".tsv", ".xlsx", ".xlsm"})
STRUCTURED_EXTENSIONS = frozenset({".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".xml"})
NUMPY_EXTENSIONS = frozenset({".npy", ".npz"})
TEXT_EXTENSIONS = frozenset({".txt", ".md", ".rst", ".ini", ".cfg", ".conf", ".toml", ".log"})

OTHER_EXTENSION_HINTS: dict[str, str] = {
    **dict.fromkeys((".h5", ".hdf5"), "HDF5 容器（暂未深度解析）"),
    ".zarr": "Zarr 数组（暂未深度解析）",
    ".bag": "ROS1 Bag 数据包（暂未深度解析）",
    ".mcap": "ROS2 MCAP 数据包（暂未深度解析）",
    ".db3": "ROS2 SQLite3 数据包（暂未深度解析）",
    ".tfrecord": "TFRecord / RLDS 数据（暂未深度解析）",
    ".pcd": "3D 点云 PCD（暂未深度解析）",
    ".ply": "3D 点云/网格 PLY（暂未深度解析）",
    **dict.fromkeys((".las", ".laz"), "LiDAR 点云 LAS/LAZ（暂未深度解析）"),
    **dict.fromkeys((".obj", ".stl"), "3D 网格（暂未深度解析）"),
    **dict.fromkeys((".wav", ".flac", ".mp3", ".ogg"), "音频文件（暂未深度解析）"),
    **dict.fromkeys((".zip", ".tar", ".gz", ".tgz", ".7z"), "压缩/归档文件（暂未展开）"),
    **dict.fromkeys((".pt", ".pth", ".ckpt"), "PyTorch 张量/Checkpoint（暂未深度解析）"),
    ".onnx": "ONNX 模型（暂未深度解析）",
    ".safetensors": "Safetensors 权重（暂未深度解析）",
    **dict.fromkeys((".pkl", ".pickle"), "Pickle 序列化文件（安全跳过）"),
    ".exr": "OpenEXR 高动态/深度图（暂未深度解析）",
    ".bin": "二进制数据（暂未深度解析）",
    **dict.fromkeys((".arrow", ".feather"), "Arrow/Feather 列式文件（暂未深度解析）"),
    **dict.fromkeys((".db", ".sqlite"), "SQLite 数据库（暂未深度解析）"),
}

_EXT_TO_CATEGORY: dict[str, ModalityCategory] = {
    **dict.fromkeys(VIDEO_EXTENSIONS, ModalityCategory.VIDEO),
    **dict.fromkeys(IMAGE_EXTENSIONS, ModalityCategory.IMAGE),
    **dict.fromkeys(TABULAR_EXTENSIONS, ModalityCategory.TABULAR),
    **dict.fromkeys(STRUCTURED_EXTENSIONS, ModalityCategory.STRUCTURED),
    **dict.fromkeys(NUMPY_EXTENSIONS, ModalityCategory.NUMPY),
    **dict.fromkeys(TEXT_EXTENSIONS, ModalityCategory.TEXT),
}

_CALIB_TOKENS = ("camchain", "stereo_calib", "calib", "calibration", "camera_info", "intrinsic", "extrinsic")
_CALIB_EXCLUDE = ("timestamp", "readme", "license", "summary", "report")
_TS_NAME_RE = re.compile(
    r"(timestamp|timestamps|frame_time|times|pts|(^|[_\-/.])ts([_\-/.]|$)|(^|/)frames\.(csv|tsv)$)",
    re.IGNORECASE,
)
_TS_EXCLUDE = ("calib", "camchain", "readme", "profile", "report", "info")

MAX_CALIB_CANDIDATES = 20
MAX_TS_CANDIDATES = 20
_MAX_OTHER_SAMPLE_PATHS = 15
_MAX_VIDEO_SAMPLE_NAMES = 4


@dataclass(frozen=True, slots=True)
class ScannedFile:
    abs_path: Path
    relative_path: str
    parent_rel: str
    extension: str
    size_bytes: int
    base_category: ModalityCategory


@dataclass(slots=True)
class ScannedGroup:
    directory: str
    extension: str
    category: ModalityCategory
    file_count: int
    total_bytes: int
    sampled: list[ScannedFile] = field(default_factory=list)
    collapsed: bool = False


@dataclass(slots=True)
class VideoDirSummary:
    """Order-independent incremental stereo hints for one directory (no video count cap)."""

    video_count: int = 0
    has_left: bool = False
    has_right: bool = False
    has_sbs: bool = False
    has_tb: bool = False
    sample_names: list[str] = field(default_factory=list)

    def record(self, name: str) -> None:
        self.video_count += 1
        side = eye_side(name)
        if side == "left":
            self.has_left = True
        elif side == "right":
            self.has_right = True
        if _SBS_HINTS.search(name):
            self.has_sbs = True
        if _TB_HINTS.search(name):
            self.has_tb = True
        _insert_bounded_smallest(self.sample_names, name, _MAX_VIDEO_SAMPLE_NAMES)

    @property
    def has_stereo_pair(self) -> bool:
        return self.has_sbs or self.has_tb or (self.video_count >= 2 and self.has_left and self.has_right)


@dataclass(slots=True)
class ScanResult:
    root: Path
    input_kind: str  # "file" | "directory"
    total_files: int = 0
    total_dirs: int = 0
    total_bytes: int = 0
    skipped_hidden_files: int = 0
    skipped_hidden_dirs: int = 0
    directory_tree: DirectoryNode | None = None
    groups_by_cat: dict[ModalityCategory, list[ScannedGroup]] = field(
        default_factory=lambda: defaultdict(list)
    )
    deferred_buckets: dict[tuple[ModalityCategory, str, str], list[tuple[str, int]]] = field(
        default_factory=dict
    )
    calib_candidates: list[ScannedFile] = field(default_factory=list)
    ts_candidates: list[ScannedFile] = field(default_factory=list)
    overflow_files: list[ScannedFile] = field(default_factory=list)
    lerobot_info_files: list[ScannedFile] = field(default_factory=list)
    video_dirs: dict[str, VideoDirSummary] = field(default_factory=dict)
    ext_counts: Counter[str] = field(default_factory=Counter)
    ext_bytes: Counter[str] = field(default_factory=Counter)
    other_ext_counts: Counter[str] = field(default_factory=Counter)
    other_ext_bytes: Counter[str] = field(default_factory=Counter)
    other_ext_samples: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    anomalies: list[InspectAnomaly] = field(default_factory=list)


def eye_side(name: str) -> str | None:
    """Return 'left', 'right', or None based on filename/dirname eye patterns."""
    left_s, right_s = _match_eye_score(name, _LEFT_PATTERNS), _match_eye_score(name, _RIGHT_PATTERNS)
    if left_s > right_s and left_s > 0:
        return "left"
    return "right" if (right_s > left_s and right_s > 0) else None


def extension_label(name: str) -> str:
    _, dot, ext = name.rpartition(".")
    return f".{ext.lower()}" if (dot and ext and (not name.startswith(".") or name.count(".") > 1)) else "<no_ext>"


def extension_hint(ext: str) -> str | None:
    return OTHER_EXTENSION_HINTS.get(ext.lower())


def _insert_bounded_smallest(items: list[str], value: str, limit: int) -> None:
    if len(items) < limit:
        items.append(value)
        items.sort()
    elif value < items[-1]:
        items[-1] = value
        items.sort()


def _is_calib_candidate(rel_lower: str, ext: str, size_bytes: int) -> bool:
    return (
        ext in CALIB_EXTENSIONS
        and 0 < size_bytes <= 5 * 1024 * 1024
        and not any(tok in rel_lower for tok in _CALIB_EXCLUDE)
        and any(tok in rel_lower for tok in _CALIB_TOKENS)
    )


def _is_timestamp_name_candidate(rel_lower: str, ext: str, size_bytes: int) -> bool:
    """Pure filename/ext/size heuristic — zero file opens during directory scan."""
    return (
        ext in TIMESTAMP_EXTENSIONS
        and 0 < size_bytes <= 20 * 1024 * 1024
        and not any(tok in rel_lower for tok in _TS_EXCLUDE)
        and bool(_TS_NAME_RE.search(rel_lower))
    )


def _record_other(res: ScanResult, ext: str, size: int, rel_f: str) -> None:
    res.other_ext_counts[ext] += 1
    res.other_ext_bytes[ext] += size
    _insert_bounded_smallest(res.other_ext_samples[ext], rel_f, _MAX_OTHER_SAMPLE_PATHS)


def _try_insert_candidate(
    pool: list[ScannedFile],
    limit: int,
    *,
    full_path: str,
    rel_f: str,
    rel_dir: str,
    ext: str,
    size: int,
    base_cat: ModalityCategory,
) -> tuple[bool, ScannedFile | None]:
    """Keep the lexicographically smallest `limit` candidates regardless of scandir order."""
    if len(pool) < limit:
        pool.append(ScannedFile(Path(full_path), rel_f, rel_dir, ext, size, base_cat))
        pool.sort(key=lambda f: f.relative_path)
        return True, None
    if rel_f < pool[-1].relative_path:
        evicted = pool.pop()
        pool.append(ScannedFile(Path(full_path), rel_f, rel_dir, ext, size, base_cat))
        pool.sort(key=lambda f: f.relative_path)
        return True, evicted
    return False, None


def _route_special_or_other(
    res: ScanResult,
    *,
    full_path: str,
    rel_f: str,
    rel_dir: str,
    ext: str,
    size: int,
    base_cat: ModalityCategory,
    local_buckets: dict[tuple[ModalityCategory, str], list[tuple[str, int]]] | None = None,
) -> bool:
    """Route calib/ts candidates (deterministically smallest K) and OTHER files.

    Evicted candidates from the current directory go straight into `local_buckets`
    as lightweight `(name, size)` tuples; evicted candidates from earlier directories
    go into `res.overflow_files` so zero files are lost or double-counted.
    """
    rel_lower = rel_f.lower()
    evicted: ScannedFile | None = None
    accepted = False

    if _is_calib_candidate(rel_lower, ext, size):
        if base_cat != ModalityCategory.OTHER:
            res.deferred_buckets.setdefault((base_cat, rel_dir, ext), [])
        accepted, evicted = _try_insert_candidate(
            res.calib_candidates,
            MAX_CALIB_CANDIDATES,
            full_path=full_path, rel_f=rel_f, rel_dir=rel_dir, ext=ext, size=size, base_cat=base_cat,
        )
    elif _is_timestamp_name_candidate(rel_lower, ext, size):
        if base_cat != ModalityCategory.OTHER:
            res.deferred_buckets.setdefault((base_cat, rel_dir, ext), [])
        accepted, evicted = _try_insert_candidate(
            res.ts_candidates,
            MAX_TS_CANDIDATES,
            full_path=full_path, rel_f=rel_f, rel_dir=rel_dir, ext=ext, size=size, base_cat=base_cat,
        )

    if evicted is not None:
        if evicted.base_category == ModalityCategory.OTHER:
            _record_other(res, evicted.extension, evicted.size_bytes, evicted.relative_path)
        else:
            ev_name = evicted.relative_path.rsplit("/", 1)[-1]
            ev_key = (evicted.base_category, evicted.parent_rel, evicted.extension)
            if local_buckets is not None and evicted.parent_rel == rel_dir:
                local_buckets[(evicted.base_category, evicted.extension)].append((ev_name, evicted.size_bytes))
            elif ev_key in res.deferred_buckets:
                res.deferred_buckets[ev_key].append((ev_name, evicted.size_bytes))
            else:
                res.overflow_files.append(evicted)

    if accepted:
        return True
    if base_cat == ModalityCategory.OTHER:
        _record_other(res, ext, size, rel_f)
        return True
    return False


def scan_target(target: Path, config: RawInspectConfig) -> ScanResult:
    """Scan a single file or directory tree in one streaming os.scandir pass.

    Memory complexity is O(max_dir_entries + total_dirs + total_groups): os.scandir
    entries are streamed instead of buffered, video stereo hints are aggregated
    incrementally per directory, and each directory retains only lightweight
    `(name, size)` tuples for its own local buckets to guarantee deterministic
    first/middle/last sampling.
    """
    resolved = target.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved}")

    if resolved.is_file():
        size = resolved.stat().st_size
        name = resolved.name
        ext = extension_label(name)
        base_cat = _EXT_TO_CATEGORY.get(ext, ModalityCategory.OTHER)
        res = ScanResult(root=resolved.parent, input_kind="file", total_files=1, total_bytes=size)
        res.ext_counts[ext], res.ext_bytes[ext] = 1, size
        if size == 0:
            res.anomalies.append(InspectAnomaly(code="EMPTY_FILE", path=name, message="文件大小为 0 字节（空文件）"))
        if not _route_special_or_other(
            res, full_path=str(resolved), rel_f=name, rel_dir=".", ext=ext, size=size, base_cat=base_cat
        ):
            sf = ScannedFile(resolved, name, ".", ext, size, base_cat)
            res.groups_by_cat[base_cat].append(ScannedGroup(".", ext, base_cat, 1, size, [sf], collapsed=False))
        return res

    res = ScanResult(root=resolved, input_kind="directory")
    samples_per_group = config.samples_per_group

    def _walk(dir_path: Path, rel_dir: str, depth: int) -> tuple[DirectoryNode, Counter[str]]:
        direct_files = subtree_files = subtree_bytes = truncated_children = 0
        ext_counter: Counter[str] = Counter()
        child_nodes: list[DirectoryNode] = []
        sub_dirs: list[tuple[str, str]] = []
        local_buckets: dict[tuple[ModalityCategory, str], list[tuple[str, int]]] = defaultdict(list)
        vid_summary: VideoDirSummary | None = None

        try:
            with os.scandir(dir_path) as it:
                for entry in it:
                    name = entry.name
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                        is_file = False if is_dir else entry.is_file(follow_symlinks=False)
                    except OSError:
                        continue

                    if name.startswith(".") and not config.include_hidden:
                        res.skipped_hidden_dirs += int(is_dir)
                        res.skipped_hidden_files += int(is_file)
                        continue
                    if is_dir:
                        res.total_dirs += 1
                        sub_dirs.append((name, entry.path))
                        continue
                    if not is_file:
                        continue

                    rel_f = name if rel_dir == "." else f"{rel_dir}/{name}"
                    try:
                        size = int(entry.stat(follow_symlinks=False).st_size)
                    except OSError as exc:
                        res.anomalies.append(
                            InspectAnomaly(code="UNREADABLE_FILE", path=rel_f, message=f"无法获取文件元信息: {exc}")
                        )
                        continue

                    ext = extension_label(name)
                    base_cat = _EXT_TO_CATEGORY.get(ext, ModalityCategory.OTHER)
                    direct_files += 1
                    subtree_files += 1
                    subtree_bytes += size
                    res.total_files += 1
                    res.total_bytes += size
                    ext_counter[ext] += 1
                    res.ext_counts[ext] += 1
                    res.ext_bytes[ext] += size

                    if size == 0:
                        res.anomalies.append(
                            InspectAnomaly(code="EMPTY_FILE", path=rel_f, message="文件大小为 0 字节（空文件）")
                        )
                    if base_cat == ModalityCategory.VIDEO:
                        if vid_summary is None:
                            vid_summary = VideoDirSummary()
                        vid_summary.record(name)
                    if rel_f == "meta/info.json" or rel_f.endswith("/meta/info.json"):
                        res.lerobot_info_files.append(ScannedFile(Path(entry.path), rel_f, rel_dir, ext, size, base_cat))

                    if not _route_special_or_other(
                        res,
                        full_path=entry.path,
                        rel_f=rel_f,
                        rel_dir=rel_dir,
                        ext=ext,
                        size=size,
                        base_cat=base_cat,
                        local_buckets=local_buckets,
                    ):
                        local_buckets[(base_cat, ext)].append((name, size))
        except OSError as exc:
            res.anomalies.append(InspectAnomaly(code="UNREADABLE_FILE", path=rel_dir, message=f"无法读取目录: {exc}"))

        if vid_summary is not None:
            res.video_dirs[rel_dir] = vid_summary

        for (cat, ext), items in sorted(local_buckets.items(), key=lambda kv: (kv[0][0].value, kv[0][1])):
            bkey = (cat, rel_dir, ext)
            if bkey in res.deferred_buckets:
                res.deferred_buckets[bkey].extend(items)
                continue
            items.sort(key=lambda pair: pair[0])
            count = len(items)
            sampled = [
                ScannedFile(
                    dir_path / items[i][0],
                    items[i][0] if rel_dir == "." else f"{rel_dir}/{items[i][0]}",
                    rel_dir, ext, items[i][1], cat,
                )
                for i in select_sample_indices(count, samples_per_group, False)
            ]
            res.groups_by_cat[cat].append(
                ScannedGroup(
                    rel_dir, ext, cat, count, sum(s for _, s in items), sampled,
                    collapsed=count > samples_per_group,
                )
            )
        local_buckets.clear()

        sub_dirs.sort(key=lambda pair: pair[0])
        for sub_name, sub_full in sub_dirs:
            sub_rel = sub_name if rel_dir == "." else f"{rel_dir}/{sub_name}"
            child_node, child_exts = _walk(Path(sub_full), sub_rel, depth + 1)
            subtree_files += child_node.total_file_count
            subtree_bytes += child_node.total_bytes
            ext_counter.update(child_exts)
            if depth < config.max_depth:
                child_nodes.append(child_node)
            else:
                truncated_children += 1

        return DirectoryNode(
            name=resolved.name if rel_dir == "." else dir_path.name,
            relative_path=rel_dir,
            depth=depth,
            direct_file_count=direct_files,
            total_file_count=subtree_files,
            total_bytes=subtree_bytes,
            top_extensions=[f"{e}×{c}" for e, c in ext_counter.most_common(4)],
            children=child_nodes,
            truncated_children=truncated_children,
        ), ext_counter

    res.directory_tree, _ = _walk(resolved, ".", 0)
    res.lerobot_info_files.sort(key=lambda f: f.relative_path)
    for groups in res.groups_by_cat.values():
        groups.sort(key=lambda g: (g.directory, g.extension))
    return res
