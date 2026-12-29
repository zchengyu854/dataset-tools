"""Shared path safety, transactional publish, and convert-report helpers."""

from __future__ import annotations

import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from dataset_tools.common.findings import Finding, Findings, Severity
from dataset_tools.convert.lerobot.schema import (
    ConvertConfig,
    ConvertReport,
    InspectConfig,
    LeRobotInspectReport,
    VideoConversionStats,
    VideoSplitMode,
    compute_overall_status,
)


def resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def assert_non_destructive_paths(src: Path, dst: Path) -> None:
    _assert_disjoint(src.resolve(), dst.resolve())


def _assert_disjoint(src_r: Path, dst_r: Path) -> None:
    if dst_r == src_r or src_r in dst_r.parents or dst_r in src_r.parents:
        raise ValueError(
            f"Output directory ({dst_r}) cannot equal, contain, or be inside "
            f"source directory ({src_r}) in non-destructive mode"
        )


def default_output_dir(src: Path, to_version: str) -> Path:
    return (src.parent / f"{src.name}_{to_version}").resolve()


def _path_index(paths: list[Path]) -> tuple[dict[Path, int], dict[Path, list[Path]]]:
    """Index paths by themselves and by each ancestor for prefix lookups."""
    order: dict[Path, int] = {}
    below: dict[Path, list[Path]] = {}
    for i, path in enumerate(paths):
        if path in order:
            continue
        order[path] = i
        for parent in path.parents:
            below.setdefault(parent, []).append(path)
    return order, below


def _related(path: Path, order: dict[Path, int], below: dict[Path, list[Path]]) -> list[Path]:
    """Return indexed paths equal to, above, or below `path` in their original order."""
    found = [parent for parent in path.parents if parent in order]
    if path in order:
        found.append(path)
    found.extend(below.get(path, ()))
    if len(found) > 1:
        found.sort(key=order.__getitem__)
    return found


def assert_batch_path_plan(pairs: list[tuple[Path, Path]]) -> None:
    """Reject overlapping batch inputs/outputs before any dataset is modified."""
    sources = [src.resolve() for src, _ in pairs]
    outputs = [dst.resolve() for _, dst in pairs]
    errors: list[str] = []

    seen_out: dict[Path, Path] = {}
    for src, dst in zip(sources, outputs, strict=True):
        try:
            _assert_disjoint(src, dst)
        except ValueError as exc:
            errors.append(str(exc))
        if dst in seen_out:
            errors.append(
                f"Duplicate batch output path '{dst}' for sources "
                f"'{seen_out[dst]}' and '{src}'"
            )
        else:
            seen_out[dst] = src

    src_order, src_below = _path_index(sources)
    out_order, out_below = _path_index(outputs)
    for src, dst in zip(sources, outputs, strict=True):
        for other in _related(dst, src_order, src_below):
            if other == src:
                continue
            if dst == other:
                relation = "equals"
            elif other in dst.parents:
                relation = "is inside"
            else:
                relation = "contains"
            errors.append(
                f"Batch output '{dst}' from '{src}' {relation} another source dataset '{other}'"
            )
        for other_dst in _related(dst, out_order, out_below):
            if other_dst != dst:
                errors.append(f"Batch output paths overlap: '{dst}' and '{other_dst}'")

    # Deduplicate while preserving order
    uniq = list(dict.fromkeys(errors))
    if uniq:
        raise ValueError(
            "Batch conversion path conflict; no dataset was modified:\n- "
            + "\n- ".join(uniq)
        )


def make_staging_dir(dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{dst.name}_tmp_", dir=dst.parent))


def cleanup_dir(path: Path | None) -> None:
    if path is not None and path.exists():
        shutil.rmtree(path, ignore_errors=True)


def copy_dataset_ancillary(src: Path, dst: Path, *, copy_stats: bool = False) -> None:
    """Copy dataset-root files, images/, and optionally meta/stats.json."""
    images = src / "images"
    if images.is_dir():
        shutil.copytree(images, dst / "images", dirs_exist_ok=True)
    if copy_stats:
        source_stats = src / "meta" / "stats.json"
        if source_stats.is_file():
            target_stats = dst / "meta" / "stats.json"
            target_stats.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_stats, target_stats)
    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, dst / item.name)


def publish_converted_dataset(tmp_dir: Path, dst: Path, *, overwrite: bool) -> None:
    """Replace `dst` with `tmp_dir` using same-filesystem renames and rollback."""
    if dst.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {dst} (pass --overwrite to replace)"
        )

    backup: Path | None = None
    try:
        if dst.exists():
            backup = Path(
                tempfile.mkdtemp(prefix=f".{dst.name}_bak_", dir=dst.parent)
            )
            backup.rmdir()
            dst.rename(backup)
        tmp_dir.rename(dst)
    except Exception:
        if backup is not None and backup.exists() and not dst.exists():
            backup.rename(dst)
        raise
    else:
        cleanup_dir(backup)


def merge_verification_findings(
    findings: Findings,
    verification: LeRobotInspectReport | None,
) -> None:
    if verification is None:
        return
    for vf in verification.findings:
        if vf.severity != Severity.PASS:
            findings.append(
                Finding(
                    code=f"VERIFY_{vf.code}",
                    severity=vf.severity,
                    category=f"verify/{vf.category}",
                    message=vf.message,
                    detail=vf.detail,
                )
            )


def mark_unpublished_output(findings: Findings, dst: Path) -> None:
    findings.fail(
        "convert",
        "CONVERT_OUTPUT_UNPUBLISHED",
        f"校验失败，转换结果未发布到 '{dst}'",
        detail={"intended_output_path": str(dst), "published": False},
    )


def reported_output_path(dst: Path, *, published: bool) -> str:
    if published or dst.exists():
        return str(dst)
    return ""


def build_convert_report(
    *,
    src: Path,
    dst: Path,
    source_version: str,
    target_version: str,
    elapsed_s: float,
    findings: Findings,
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    cfg: ConvertConfig,
    video_stats: list[VideoConversionStats],
    verification: LeRobotInspectReport | None,
    published: bool = True,
) -> ConvertReport:
    video_mode = (
        cfg.video_mode.value if isinstance(cfg.video_mode, VideoSplitMode) else str(cfg.video_mode)
    )
    return ConvertReport(
        dataset_name=src.name,
        source_path=str(src),
        output_path=reported_output_path(dst, published=published),
        source_version=source_version,
        target_version=target_version,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        elapsed_s=elapsed_s,
        overall_status=compute_overall_status(findings),
        total_episodes=total_episodes,
        total_frames=total_frames,
        total_tasks=total_tasks,
        video_mode=video_mode,
        video_stats=video_stats,
        findings=findings,
        verification=verification,
        published=published,
    )


def verification_blocks_publish(
    verification: LeRobotInspectReport | None,
) -> bool:
    return verification is not None and verification.overall_status == Severity.FAIL


def verify_and_publish(
    tmp_dir: Path,
    dst: Path,
    cfg: ConvertConfig,
    findings: Findings,
) -> tuple[LeRobotInspectReport | None, bool]:
    """Verify the staging directory, then publish or discard it."""
    from dataset_tools.analysis.lerobot.inspect import inspect_lerobot_dataset

    verification = None
    if cfg.verify:
        verification = inspect_lerobot_dataset(
            tmp_dir,
            config=InspectConfig(
                sample_episodes=cfg.verify_sample_episodes,
                check_all_episodes=cfg.verify_all,
            ),
        )
        merge_verification_findings(findings, verification)
        verification = verification.model_copy(update={"dataset_path": str(dst)})
    if verification_blocks_publish(verification):
        cleanup_dir(tmp_dir)
        mark_unpublished_output(findings, dst)
        return verification, False
    publish_converted_dataset(tmp_dir, dst, overwrite=cfg.overwrite)
    return verification, True
