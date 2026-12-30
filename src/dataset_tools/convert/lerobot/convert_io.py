"""Shared path safety, transactional publish, and convert-report helpers."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

import orjson

from dataset_tools.common.findings import Finding, Findings, Severity
from dataset_tools.convert.lerobot.schema import (
    V21_INFO_PATH,
    V30_INFO_PATH,
    ConvertConfig,
    ConvertReport,
    InspectConfig,
    LeRobotInspectReport,
    VideoConversionStats,
    VideoSplitMode,
    compute_overall_status,
)

_JSONL_ENCODER = json.JSONEncoder(ensure_ascii=False)
_SKIPPABLE_LINE_PREFIXES = ("\x1e", "\ufeff")


def iter_jsonl(path: Path) -> Iterator[tuple[int, Any]]:
    """Stream `(1-based lineno, parsed_value)` from a UTF-8 JSONL file using orjson."""
    loads = orjson.loads
    with path.open("r", encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            if line.startswith(_SKIPPABLE_LINE_PREFIXES):
                line = line[1:]
            try:
                value = loads(line)
            except ValueError as exc:
                raise ValueError(f"line contains invalid json: {exc} (line {lineno})") from exc
            if value is None:
                raise ValueError(f"line contains null value (line {lineno})")
            yield lineno, value


def read_jsonl(path: Path) -> list[Any]:
    """Read a UTF-8 JSONL file using orjson, matching jsonlines reader semantics."""
    return [value for _, value in iter_jsonl(path)]


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    """Write rows as UTF-8 JSONL lines matching stdlib JSON / jsonlines semantics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encode = _JSONL_ENCODER.encode
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(encode(row))
            fh.write("\n")


def load_info(root: Path) -> dict[str, Any]:
    info_path = root / V30_INFO_PATH
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot metadata file not found: {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))


def write_info(info: dict[str, Any], root: Path) -> None:
    info_path = root / V21_INFO_PATH
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_conversion_paths(
    source_dir: str | Path,
    output_dir: str | Path | None,
    *,
    expected_source_version: str,
    target_version: str,
    overwrite: bool,
) -> tuple[Path, Path, dict[str, Any], str]:
    """Validate source dataset directory, codebase_version, and non-destructive destination."""
    src = resolve_path(source_dir)
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {src}")
    info = load_info(src)
    src_version = str(info.get("codebase_version", "unknown"))
    if src_version != expected_source_version:
        raise ValueError(
            f"Source dataset codebase_version is '{src_version}', expected '{expected_source_version}'"
        )
    dst = resolve_path(output_dir) if output_dir is not None else default_output_dir(src, target_version)
    assert_non_destructive_paths(src, dst)
    if dst.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {dst} (pass --overwrite to replace)"
        )
    return src, dst, info, src_version


def resolve_workers(workers: int | None) -> int:
    default_workers = min(4, os.cpu_count() or 1)
    return max(1, workers if workers is not None else default_workers)


def run_parallel[T, R](fn: Callable[[T], R], items: list[T], max_workers: int) -> list[R]:
    if max_workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as executor:
        return list(executor.map(fn, items))


@contextlib.contextmanager
def staging_workspace(dst: Path) -> Iterator[Path]:
    """Create a sibling staging directory and clean it up on failure or leftover exit."""
    tmp_dir = make_staging_dir(dst)
    try:
        yield tmp_dir
    finally:
        cleanup_dir(tmp_dir)


def strip_v3_episode_fields(rec: dict[str, Any]) -> dict[str, Any]:
    """Keep base episode metadata keys by excluding v3 shard/stats/index columns."""
    return {
        key: value
        for key, value in rec.items()
        if not str(key).startswith(("data/", "videos/", "stats/", "meta/"))
        and key not in {"dataset_from_index", "dataset_to_index"}
    }


def update_video_feature_meta(
    ft: dict[str, Any],
    *,
    codec: str,
    pix_fmt: str,
    width: int | None = None,
    height: int | None = None,
) -> None:
    """Update `video.*` fields in either `info` or official `video_info`."""
    meta_key = (
        "info"
        if isinstance(ft.get("info"), dict)
        else ("video_info" if isinstance(ft.get("video_info"), dict) else "info")
    )
    ft_info = ft.setdefault(meta_key, {})
    if isinstance(ft_info, dict):
        ft_info["video.codec"] = codec
        ft_info["video.pix_fmt"] = pix_fmt
        if width is not None:
            ft_info["video.width"] = width
        if height is not None:
            ft_info["video.height"] = height


def resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _ancestor_paths(path: Path) -> set[Path]:
    return {path, *path.parents}


def _matching_candidate(
    root: Path,
    candidate_ancestors: tuple[tuple[Path, set[Path]], ...],
) -> Path | None:
    for candidate, ancestors in candidate_ancestors:
        if root in ancestors:
            return candidate
    return None


def _refuse_protected_output(output_json: str | Path, candidate: Path, dataset_root: Path) -> NoReturn:
    raise ValueError(
        f"Refusing to write inspection report inside protected dataset directory: "
        f"{output_json} (resolved: {candidate}, dataset: {dataset_root})"
    )


def validate_inspect_output_path(
    output_json: str | Path | None,
    protected_roots: Iterable[Path],
) -> Path | None:
    """Validate an inspect JSON output path against protected dataset roots."""
    if output_json is None:
        return None
    raw_str = os.fspath(output_json)
    if not raw_str or raw_str.endswith(os.sep) or (os.altsep and raw_str.endswith(os.altsep)):
        raise ValueError(f"Output report path must be a file path, not a directory: {output_json}")
    raw = Path(raw_str).expanduser()
    if raw.name in ("", ".", ".."):
        raise ValueError(f"Output report path must be a file path, not a directory: {output_json}")

    raw_abs = Path(os.path.abspath(raw))
    parent_resolved = raw.parent.resolve() / raw.name
    full_resolved = raw.resolve()

    if raw.is_dir() or full_resolved.is_dir():
        raise ValueError(f"Output report path is a directory, not a file: {output_json}")

    raw_ancestors = _ancestor_paths(raw_abs)
    parent_ancestors = _ancestor_paths(parent_resolved)
    full_ancestors = _ancestor_paths(full_resolved)
    all_ancestors = raw_ancestors | parent_ancestors | full_ancestors
    candidate_ancestors = (
        (raw_abs, raw_ancestors),
        (parent_resolved, parent_ancestors),
        (full_resolved, full_ancestors),
    )

    parent_cache: dict[str, tuple[Path, bool]] = {}
    is_posix = os.name == "posix"
    islink = os.path.islink
    abspath = os.path.abspath
    split = os.path.split
    fspath = os.fspath
    for root_item in protected_roots:
        root_path = root_item if isinstance(root_item, Path) else Path(root_item)
        raw_root = fspath(root_path)
        is_simple = root_path.is_absolute() and (
            ".." not in raw_root or ".." not in root_path.parts
        )
        if is_simple and is_posix:
            parent_str, name = split(raw_root)
            if name:
                cached = parent_cache.get(parent_str)
                if cached is None:
                    parent_path = root_path.parent
                    parent_real = parent_path.resolve()
                    cached = (parent_real, parent_real == parent_path)
                    parent_cache[parent_str] = cached
                parent_real, parent_unchanged = cached
                joined = root_path if parent_unchanged else (parent_real / name)
                r_resolved = joined.resolve() if islink(joined) else joined
                if r_resolved is root_path:
                    if root_path in all_ancestors:
                        matched = _matching_candidate(root_path, candidate_ancestors) or full_resolved
                        _refuse_protected_output(output_json, matched, root_path)
                    continue
                if root_path in raw_ancestors:
                    _refuse_protected_output(output_json, raw_abs, root_path)
                if r_resolved in all_ancestors:
                    matched = _matching_candidate(r_resolved, candidate_ancestors) or full_resolved
                    _refuse_protected_output(output_json, matched, r_resolved)
                continue

        r_lexical = root_path if is_simple else Path(abspath(root_path))
        if r_lexical in raw_ancestors:
            _refuse_protected_output(output_json, raw_abs, r_lexical)
        r_resolved = root_path.resolve()
        if r_resolved in all_ancestors:
            matched = _matching_candidate(r_resolved, candidate_ancestors) or full_resolved
            _refuse_protected_output(output_json, matched, r_resolved)

    return full_resolved


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON atomically via a same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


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
