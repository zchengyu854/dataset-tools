"""Module 1: Directory file inventory with aggregation for large folders."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from dataset_tools.analysis.stereo.models import (
    DirectorySummary,
    ExtensionBucket,
    FileEntry,
    InventoryReport,
)
from dataset_tools.common.discovery import DiscoveredAssets


def _ext_label(path: Path) -> str:
    return path.suffix.lower() if path.suffix else "<no_ext>"


def _build_buckets(entries: list[FileEntry]) -> list[ExtensionBucket]:
    grouped: dict[str, list[FileEntry]] = defaultdict(list)
    for entry in entries:
        grouped[entry.extension].append(entry)
    buckets: list[ExtensionBucket] = []
    for ext, items in grouped.items():
        sizes = [i.size_bytes for i in items]
        largest = max(items, key=lambda i: i.size_bytes)
        buckets.append(
            ExtensionBucket(
                extension=ext,
                file_count=len(items),
                total_bytes=sum(sizes),
                min_bytes=min(sizes),
                max_bytes=max(sizes),
                largest_file=largest.relative_path,
            )
        )
    buckets.sort(key=lambda b: (-b.total_bytes, -b.file_count, b.extension))
    return buckets


def _role_map(assets: DiscoveredAssets) -> dict[Path, str]:
    roles: dict[Path, str] = {}
    if assets.stereo_video:
        roles[assets.stereo_video.resolve()] = f"stereo_video ({assets.layout})"
    else:
        if assets.left_video:
            roles[assets.left_video.resolve()] = "left_video"
        if assets.right_video:
            roles[assets.right_video.resolve()] = "right_video"
    if assets.calib_path:
        roles[assets.calib_path.resolve()] = "calibration"
    if assets.left_timestamps:
        roles[assets.left_timestamps.resolve()] = "left_timestamps"
    if assets.right_timestamps:
        roles[assets.right_timestamps.resolve()] = "right_timestamps"
    if assets.shared_timestamps:
        roles[assets.shared_timestamps.resolve()] = "timestamps"
    return roles


def inspect_inventory(
    dataset_dir: Path,
    assets: DiscoveredAssets,
    group_threshold: int = 50,
) -> InventoryReport:
    """Walk dataset directory and build hierarchical file & size inventory."""
    root = dataset_dir.resolve()
    roles = _role_map(assets)

    dir_files: dict[Path, list[FileEntry]] = defaultdict(list)
    all_entries: list[FileEntry] = []
    dir_count = 0

    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if path.is_dir():
            dir_count += 1
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        entry = FileEntry(
            relative_path=rel.as_posix(),
            size_bytes=size,
            extension=_ext_label(path),
            role=roles.get(path.resolve()),
        )
        dir_files[path.parent].append(entry)
        all_entries.append(entry)

    directories: list[DirectorySummary] = []
    for dpath in sorted(dir_files.keys()):
        entries = sorted(dir_files[dpath], key=lambda e: (-e.size_bytes, e.relative_path))
        rel_dir = "." if dpath == root else dpath.relative_to(root).as_posix()
        total_bytes = sum(e.size_bytes for e in entries)
        if len(entries) > group_threshold:
            directories.append(
                DirectorySummary(
                    relative_path=rel_dir,
                    file_count=len(entries),
                    total_bytes=total_bytes,
                    aggregated=True,
                    files=[],
                    extension_buckets=_build_buckets(entries),
                )
            )
        else:
            directories.append(
                DirectorySummary(
                    relative_path=rel_dir,
                    file_count=len(entries),
                    total_bytes=total_bytes,
                    aggregated=False,
                    files=entries,
                    extension_buckets=_build_buckets(entries),
                )
            )

    key_files = [e for e in all_entries if e.role is not None]
    key_files.sort(key=lambda e: (e.role or "", e.relative_path))

    return InventoryReport(
        root_path=str(root),
        total_files=len(all_entries),
        total_dirs=dir_count,
        total_bytes=sum(e.size_bytes for e in all_entries),
        key_files=key_files,
        directories=directories,
        extension_totals=_build_buckets(all_entries),
    )
