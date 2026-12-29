"""Fast os.scandir-based directory scanner, extension classifier, and homogeneous file grouper."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from dataset_tools.discovery import CALIB_EXTENSIONS, TIMESTAMP_EXTENSIONS, VIDEO_EXTENSIONS
from dataset_tools.inspect.models import (
    DirectoryNode,
    InspectAnomaly,
    ModalityCategory,
    RawInspectConfig,
)

IMAGE_EXTENSIONS = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".pgm",
    ".ppm",
    ".gif",
})
TABULAR_EXTENSIONS = frozenset({".parquet", ".pq", ".csv", ".tsv", ".xlsx", ".xlsm"})
STRUCTURED_EXTENSIONS = frozenset({".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".xml"})
NUMPY_EXTENSIONS = frozenset({".npy", ".npz"})
TEXT_EXTENSIONS = frozenset({".txt", ".md", ".rst", ".ini", ".cfg", ".conf", ".toml", ".log"})

OTHER_EXTENSION_HINTS: dict[str, str] = {
    ".h5": "HDF5 容器（暂未深度解析）",
    ".hdf5": "HDF5 容器（暂未深度解析）",
    ".zarr": "Zarr 数组（暂未深度解析）",
    ".bag": "ROS1 Bag 数据包（暂未深度解析）",
    ".mcap": "ROS2 MCAP 数据包（暂未深度解析）",
    ".db3": "ROS2 SQLite3 数据包（暂未深度解析）",
    ".tfrecord": "TFRecord / RLDS 数据（暂未深度解析）",
    ".pcd": "3D 点云 PCD（暂未深度解析）",
    ".ply": "3D 点云/网格 PLY（暂未深度解析）",
    ".las": "LiDAR 点云 LAS（暂未深度解析）",
    ".laz": "LiDAR 点云 LAZ（暂未深度解析）",
    ".obj": "3D 网格 OBJ（暂未深度解析）",
    ".stl": "3D 网格 STL（暂未深度解析）",
    ".wav": "音频 WAV（暂未深度解析）",
    ".flac": "音频 FLAC（暂未深度解析）",
    ".mp3": "音频 MP3（暂未深度解析）",
    ".ogg": "音频 OGG（暂未深度解析）",
    ".zip": "ZIP 压缩包（暂未展开）",
    ".tar": "TAR 归档（暂未展开）",
    ".gz": "GZIP 压缩文件（暂未展开）",
    ".tgz": "TAR.GZ 归档（暂未展开）",
    ".7z": "7z 压缩包（暂未展开）",
    ".pt": "PyTorch 张量/权重（暂未深度解析）",
    ".pth": "PyTorch 张量/权重（暂未深度解析）",
    ".ckpt": "模型 Checkpoint（暂未深度解析）",
    ".onnx": "ONNX 模型（暂未深度解析）",
    ".safetensors": "Safetensors 权重（暂未深度解析）",
    ".pkl": "Pickle 序列化文件（安全跳过）",
    ".pickle": "Pickle 序列化文件（安全跳过）",
    ".exr": "OpenEXR 高动态/深度图（暂未深度解析）",
    ".bin": "二进制数据（暂未深度解析）",
    ".arrow": "Arrow IPC 文件（暂未深度解析）",
    ".feather": "Feather 列式文件（暂未深度解析）",
    ".db": "SQLite 数据库（暂未深度解析）",
    ".sqlite": "SQLite 数据库（暂未深度解析）",
}

_CALIB_NAME_TOKENS = (
    "camchain",
    "stereo_calib",
    "calib",
    "calibration",
    "camera_info",
    "intrinsic",
    "extrinsic",
)
_CALIB_EXCLUDE_TOKENS = ("timestamp", "readme", "license", "summary", "report")

_TS_NAME_TOKENS = ("timestamp", "timestamps", "frame_time", "times", "pts")
_TS_EXCLUDE_TOKENS = ("calib", "camchain", "readme", "profile", "report", "info")
_TS_HEADER_TOKENS = ("timestamp", "time_s", "time_ns", "time_ms", "time_us", "pts")


@dataclass(frozen=True)
class ScannedFile:
    abs_path: Path
    relative_path: str
    parent_rel: str
    extension: str
    size_bytes: int
    base_category: ModalityCategory
    calib_candidate: bool = False
    timestamp_candidate: bool = False


@dataclass
class ScanResult:
    root: Path
    input_kind: str  # "file" | "directory"
    files: list[ScannedFile] = field(default_factory=list)
    total_dirs: int = 0
    total_bytes: int = 0
    skipped_hidden_files: int = 0
    skipped_hidden_dirs: int = 0
    directory_tree: DirectoryNode | None = None
    anomalies: list[InspectAnomaly] = field(default_factory=list)


def extension_label(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return suffix if suffix else "<no_ext>"


def extension_hint(ext: str) -> str | None:
    return OTHER_EXTENSION_HINTS.get(ext.lower())


def _base_category_for_ext(ext: str) -> ModalityCategory:
    if ext in VIDEO_EXTENSIONS:
        return ModalityCategory.VIDEO
    if ext in IMAGE_EXTENSIONS:
        return ModalityCategory.IMAGE
    if ext in TABULAR_EXTENSIONS:
        return ModalityCategory.TABULAR
    if ext in STRUCTURED_EXTENSIONS:
        return ModalityCategory.STRUCTURED
    if ext in NUMPY_EXTENSIONS:
        return ModalityCategory.NUMPY
    if ext in TEXT_EXTENSIONS:
        return ModalityCategory.TEXT
    return ModalityCategory.OTHER


def _is_calib_candidate(rel_lower: str, ext: str, size_bytes: int) -> bool:
    if ext not in CALIB_EXTENSIONS or size_bytes == 0 or size_bytes > 5 * 1024 * 1024:
        return False
    if any(tok in rel_lower for tok in _CALIB_EXCLUDE_TOKENS):
        return False
    return any(tok in rel_lower for tok in _CALIB_NAME_TOKENS)


def _csv_first_line_looks_like_timestamp(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline(4096).lower()
    except OSError:
        return False
    if not first_line:
        return False
    cols = [c.strip() for c in first_line.replace("\t", ",").split(",") if c.strip()]
    # Only treat small-column files (<= 6 cols) with explicit timestamp headers as timestamp files
    if not cols or len(cols) > 6:
        return False
    return any(any(tok in col for tok in _TS_HEADER_TOKENS) for col in cols)


def _is_timestamp_candidate(path: Path, rel_lower: str, ext: str, size_bytes: int) -> bool:
    if ext not in TIMESTAMP_EXTENSIONS or size_bytes == 0 or size_bytes > 20 * 1024 * 1024:
        return False
    if any(tok in rel_lower for tok in _TS_EXCLUDE_TOKENS):
        return False
    if any(tok in rel_lower for tok in _TS_NAME_TOKENS):
        return True
    return ext in {".csv", ".tsv"} and _csv_first_line_looks_like_timestamp(path)


def _make_scanned_file(abs_path: Path, rel_path: str, parent_rel: str, size_bytes: int) -> ScannedFile:
    ext = extension_label(abs_path.name)
    rel_lower = rel_path.lower()
    base_cat = _base_category_for_ext(ext)
    calib_cand = _is_calib_candidate(rel_lower, ext, size_bytes)
    ts_cand = False if calib_cand else _is_timestamp_candidate(abs_path, rel_lower, ext, size_bytes)
    return ScannedFile(
        abs_path=abs_path,
        relative_path=rel_path,
        parent_rel=parent_rel,
        extension=ext,
        size_bytes=size_bytes,
        base_category=base_cat,
        calib_candidate=calib_cand,
        timestamp_candidate=ts_cand,
    )


def scan_target(target: Path, config: RawInspectConfig) -> ScanResult:
    """Scan a single file or directory tree quickly with os.scandir."""
    resolved = target.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {resolved}")

    if resolved.is_file():
        size = resolved.stat().st_size
        sf = _make_scanned_file(resolved, resolved.name, ".", size)
        anomalies: list[InspectAnomaly] = []
        if size == 0:
            anomalies.append(
                InspectAnomaly(
                    code="EMPTY_FILE",
                    path=resolved.name,
                    message="文件大小为 0 字节（空文件）",
                )
            )
        return ScanResult(
            root=resolved.parent,
            input_kind="file",
            files=[sf],
            total_dirs=0,
            total_bytes=size,
            directory_tree=None,
            anomalies=anomalies,
        )

    files: list[ScannedFile] = []
    anomalies = []
    total_dirs = 0
    total_bytes = 0
    skipped_hidden_files = 0
    skipped_hidden_dirs = 0

    def _walk(dir_path: Path, rel_dir: str, depth: int) -> tuple[DirectoryNode, Counter[str]]:
        nonlocal total_dirs, total_bytes, skipped_hidden_files, skipped_hidden_dirs

        direct_files = 0
        subtree_files = 0
        subtree_bytes = 0
        ext_counter: Counter[str] = Counter()
        child_nodes: list[DirectoryNode] = []
        truncated_children = 0

        try:
            entries = sorted(os.scandir(dir_path), key=lambda e: e.name)
        except OSError as exc:
            anomalies.append(
                InspectAnomaly(
                    code="UNREADABLE_FILE",
                    path=rel_dir,
                    message=f"无法读取目录: {exc}",
                )
            )
            node = DirectoryNode(
                name=dir_path.name if rel_dir != "." else resolved.name,
                relative_path=rel_dir,
                depth=depth,
                direct_file_count=0,
                total_file_count=0,
                total_bytes=0,
            )
            return node, ext_counter

        sub_entries: list[os.DirEntry[str]] = []
        for entry in entries:
            is_hidden = entry.name.startswith(".")
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except OSError:
                continue

            if is_hidden and not config.include_hidden:
                if is_dir:
                    skipped_hidden_dirs += 1
                elif is_file:
                    skipped_hidden_files += 1
                continue

            if is_dir:
                total_dirs += 1
                sub_entries.append(entry)
            elif is_file:
                try:
                    st = entry.stat(follow_symlinks=False)
                    size = int(st.st_size)
                except OSError as exc:
                    rel_f = entry.name if rel_dir == "." else f"{rel_dir}/{entry.name}"
                    anomalies.append(
                        InspectAnomaly(
                            code="UNREADABLE_FILE",
                            path=rel_f,
                            message=f"无法获取文件元信息: {exc}",
                        )
                    )
                    continue
                rel_f = entry.name if rel_dir == "." else f"{rel_dir}/{entry.name}"
                sf = _make_scanned_file(Path(entry.path), rel_f, rel_dir, size)
                files.append(sf)
                if size == 0:
                    anomalies.append(
                        InspectAnomaly(
                            code="EMPTY_FILE",
                            path=rel_f,
                            message="文件大小为 0 字节（空文件）",
                        )
                    )
                direct_files += 1
                subtree_files += 1
                subtree_bytes += size
                total_bytes += size
                ext_counter[sf.extension] += 1

        for sub in sub_entries:
            sub_rel = sub.name if rel_dir == "." else f"{rel_dir}/{sub.name}"
            child_node, child_exts = _walk(Path(sub.path), sub_rel, depth + 1)
            subtree_files += child_node.total_file_count
            subtree_bytes += child_node.total_bytes
            ext_counter.update(child_exts)
            if depth < config.max_depth:
                child_nodes.append(child_node)
            else:
                truncated_children += 1

        top_exts = [f"{ext}×{cnt}" for ext, cnt in ext_counter.most_common(4)]
        node = DirectoryNode(
            name=resolved.name if rel_dir == "." else dir_path.name,
            relative_path=rel_dir,
            depth=depth,
            direct_file_count=direct_files,
            total_file_count=subtree_files,
            total_bytes=subtree_bytes,
            top_extensions=top_exts,
            children=child_nodes,
            truncated_children=truncated_children,
        )
        return node, ext_counter

    tree_root, _ = _walk(resolved, ".", 0)
    return ScanResult(
        root=resolved,
        input_kind="directory",
        files=files,
        total_dirs=total_dirs,
        total_bytes=total_bytes,
        skipped_hidden_files=skipped_hidden_files,
        skipped_hidden_dirs=skipped_hidden_dirs,
        directory_tree=tree_root,
        anomalies=anomalies,
    )


def group_files_by_dir_and_ext(
    files: list[ScannedFile],
) -> dict[tuple[str, str], list[ScannedFile]]:
    """Group homogeneous files by (parent_rel_dir, extension), sorted deterministically."""
    groups: dict[tuple[str, str], list[ScannedFile]] = defaultdict(list)
    for f in files:
        groups[(f.parent_rel, f.extension)].append(f)
    for items in groups.values():
        items.sort(key=lambda x: x.relative_path)
    return dict(sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])))
