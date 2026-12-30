"""Stage 1 orchestration pipeline: fast raw dataset discovery and multi-modal metadata inspection."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from dataset_tools.basic.classifier import classify_dataset_shape
from dataset_tools.basic.models import (
    CATEGORY_LABELS,
    BaseGroupReport,
    CalibrationSummaryInfo,
    CategorySummary,
    ExtensionStat,
    ImageGroupReport,
    InspectAnomaly,
    ModalityCategory,
    NumpyGroupReport,
    OtherFileGroupInfo,
    RawDatasetInspectReport,
    RawInspectConfig,
    StructuredGroupReport,
    TabularFileInfo,
    TabularGroupReport,
    TextGroupReport,
    TimestampSummaryInfo,
    VideoGroupReport,
)
from dataset_tools.basic.probes import (
    IMAGE_PROBE_ERRORS,
    MAX_FILE_PROBE_BYTES,
    NUMPY_PROBE_ERRORS,
    STRUCTURED_PROBE_ERRORS,
    TABULAR_PROBE_ERRORS,
    TEXT_PROBE_ERRORS,
    VIDEO_PROBE_ERRORS,
    calibration_summary_from_report,
    check_image_group_consistency,
    check_numpy_group_consistency,
    check_structured_group_consistency,
    check_tabular_group_consistency,
    check_video_group_consistency,
    inspect_calibration_parsed,
    probe_image_fast,
    probe_numpy_fast,
    probe_structured_fast,
    probe_tabular_fast,
    probe_text_fast,
    probe_timestamp_with_prefix,
    probe_video_fast,
    tabular_is_pure_timestamps,
)
from dataset_tools.basic.projection_readiness import (
    assess_projection_readiness,
    projection_tabular_role,
)
from dataset_tools.basic.scanner import ScannedFile, ScannedGroup, extension_hint, scan_target
from dataset_tools.common.sampling import select_sample_indices
from dataset_tools.common.timestamps import FilePrefix


@dataclass(frozen=True, slots=True)
class _ModalitySpec:
    category: ModalityCategory
    probe_fn: Callable[[Path, str, int], Any]
    error_types: tuple[type[BaseException], ...]
    error_prefix: str
    group_cls: type[BaseGroupReport]
    consistency_fn: Callable[[list[Any]], list[str]] | None = None
    inconsistent_prefix: str = ""
    defer_consistency: bool = False


def _record_other_fallback(
    sf: ScannedFile, other_counts: Counter[str], other_bytes: Counter[str], other_samples: dict[str, list[str]]
) -> None:
    other_counts[sf.extension] += 1
    other_bytes[sf.extension] += sf.size_bytes
    samples = other_samples.setdefault(sf.extension, [])
    if len(samples) < 15:
        samples.append(sf.relative_path)
        samples.sort()
    elif sf.relative_path < samples[-1]:
        samples[-1] = sf.relative_path
        samples.sort()


def _finalize_deferred_buckets(
    root: Path,
    groups_by_cat: dict[ModalityCategory, list[ScannedGroup]],
    deferred_buckets: dict[tuple[ModalityCategory, str, str], list[tuple[str, int]]],
    samples_per_group: int,
) -> None:
    """Collapse candidate-bearing buckets once all fallbacks are known for exact sampling."""
    for (cat, rel_dir, ext), items in sorted(deferred_buckets.items(), key=lambda kv: (kv[0][0].value, kv[0][1], kv[0][2])):
        if not items:
            continue
        deduped = sorted(dict(items).items(), key=lambda pair: pair[0])
        dir_path = root if rel_dir == "." else root / rel_dir
        count = len(deduped)
        sampled = [
            ScannedFile(
                dir_path / deduped[i][0],
                deduped[i][0] if rel_dir == "." else f"{rel_dir}/{deduped[i][0]}",
                rel_dir, ext, deduped[i][1], cat,
            )
            for i in select_sample_indices(count, samples_per_group, False)
        ]
        groups_by_cat[cat].append(
            ScannedGroup(rel_dir, ext, cat, count, sum(s for _, s in deduped), sampled, collapsed=count > samples_per_group)
        )


def _merge_fallback_files(
    groups_by_cat: dict[ModalityCategory, list[ScannedGroup]],
    fallback_files: list[ScannedFile],
    samples_per_group: int,
    other_counts: Counter[str],
    other_bytes: Counter[str],
    other_samples: dict[str, list[str]],
    *,
    root: Path | None = None,
    deferred_buckets: dict[tuple[ModalityCategory, str, str], list[tuple[str, int]]] | None = None,
) -> None:
    """Merge rejected/evicted candidates into their base groups with exact sampling."""
    by_bucket: dict[tuple[ModalityCategory, str, str], list[ScannedFile]] = defaultdict(list)
    for sf in fallback_files:
        if sf.base_category == ModalityCategory.OTHER:
            _record_other_fallback(sf, other_counts, other_bytes, other_samples)
        elif deferred_buckets is not None and (sf.base_category, sf.parent_rel, sf.extension) in deferred_buckets:
            fname = sf.relative_path.rsplit("/", 1)[-1]
            deferred_buckets[(sf.base_category, sf.parent_rel, sf.extension)].append((fname, sf.size_bytes))
        else:
            by_bucket[(sf.base_category, sf.parent_rel, sf.extension)].append(sf)

    if deferred_buckets is not None and root is not None:
        _finalize_deferred_buckets(root, groups_by_cat, deferred_buckets, samples_per_group)

    for (cat, rel_dir, ext), items in by_bucket.items():
        items.sort(key=lambda f: f.relative_path)
        existing = next((g for g in groups_by_cat[cat] if g.directory == rel_dir and g.extension == ext), None)
        if existing is not None:
            existing.file_count += len(items)
            existing.total_bytes += sum(f.size_bytes for f in items)
            merged = sorted(
                {f.relative_path: f for f in [*existing.sampled, *items]}.values(),
                key=lambda f: f.relative_path,
            )
            idxs = select_sample_indices(len(merged), samples_per_group, False)
            existing.sampled = [merged[i] for i in idxs]
            existing.collapsed = existing.file_count > samples_per_group
        else:
            idxs = select_sample_indices(len(items), samples_per_group, False)
            groups_by_cat[cat].append(
                ScannedGroup(
                    rel_dir, ext, cat, len(items), sum(f.size_bytes for f in items),
                    [items[i] for i in idxs], collapsed=len(items) > samples_per_group,
                )
            )
    for groups in groups_by_cat.values():
        groups.sort(key=lambda g: (g.directory, g.extension))


def _record_inconsistencies(
    anomalies: list[InspectAnomaly], directory: str, extension: str, prefix: str, inconsistencies: list[str]
) -> None:
    for msg in inconsistencies:
        anomalies.append(InspectAnomaly(code="GROUP_INCONSISTENT", path=f"{directory}/*{extension}", message=f"{prefix}: {msg}"))


def _tabular_consistency_by_projection_role(sampled: list[TabularFileInfo]) -> list[str]:
    """Keep ordinary CSV groups intact, and compare projection roles separately."""
    ordinary: list[TabularFileInfo] = []
    by_role: dict[str, list[TabularFileInfo]] = defaultdict(list)
    for info in sampled:
        role = projection_tabular_role(info.relative_path, [col.name for col in info.columns])
        if role is None:
            ordinary.append(info)
        else:
            by_role[role].append(info)
    issues = check_tabular_group_consistency(ordinary)
    for items in by_role.values():
        issues.extend(check_tabular_group_consistency(items))
    return issues


def _probe_groups[TFile, TGroup: BaseGroupReport](
    groups: list[ScannedGroup],
    *,
    probe_fn: Callable[[Path, str, int], TFile],
    error_types: tuple[type[BaseException], ...],
    error_prefix: str,
    group_cls: type[TGroup],
    anomalies: list[InspectAnomaly],
    skip_io_paths: set[str],
    reported_unreadable: set[str],
    consistency_fn: Callable[[list[TFile]], list[str]] | None = None,
    inconsistent_prefix: str = "",
    defer_consistency: bool = False,
) -> list[TGroup]:
    """Generic group prober shared across all 6 file modalities with per-file error isolation."""
    reports: list[TGroup] = []
    for grp in groups:
        sampled: list[TFile] = []
        for sf in grp.sampled:
            if sf.size_bytes == 0 or sf.relative_path in skip_io_paths:
                continue
            try:
                sampled.append(probe_fn(sf.abs_path, sf.relative_path, sf.size_bytes))
            except error_types as exc:
                if sf.relative_path not in reported_unreadable:
                    reported_unreadable.add(sf.relative_path)
                    anomalies.append(
                        InspectAnomaly(code="UNREADABLE_FILE", path=sf.relative_path, message=f"{error_prefix}: {exc}")
                    )
        kwargs: dict[str, Any] = {
            "directory": grp.directory, "extension": grp.extension,
            "file_count": grp.file_count, "total_bytes": grp.total_bytes, "sampled": sampled,
        }
        if consistency_fn is not None and not defer_consistency:
            inconsistencies = consistency_fn(sampled)
            _record_inconsistencies(anomalies, grp.directory, grp.extension, inconsistent_prefix, inconsistencies)
            kwargs["inconsistencies"] = inconsistencies
        reports.append(group_cls(**kwargs))
    return reports


def inspect_raw_dataset(path: str | Path, config: RawInspectConfig | None = None) -> RawDatasetInspectReport:
    """Run Stage 1 basic detection: classify and enumerate all raw metadata quickly."""
    t0 = perf_counter()
    cfg = config or RawInspectConfig()
    target = Path(path).resolve()

    scan = scan_target(target, cfg)
    anomalies: list[InspectAnomaly] = list(scan.anomalies)
    reported_unreadable: set[str] = {a.path for a in anomalies if a.code == "UNREADABLE_FILE"}
    failed_io_paths: set[str] = set()
    errored_ts_paths: set[str] = set()
    prefetched_by_path: dict[str, FilePrefix] = {}

    calibrations: list[CalibrationSummaryInfo] = []
    parsed_calibrations: dict[str, tuple[Any, Any]] = {}
    timestamps: list[TimestampSummaryInfo] = []
    fallback_files: list[ScannedFile] = list(scan.overflow_files)

    cat_counts: Counter[ModalityCategory] = Counter()
    cat_bytes: Counter[ModalityCategory] = Counter()
    cat_exts: dict[ModalityCategory, set[str]] = defaultdict(set)

    def _add_cat_stat(cat: ModalityCategory, ext: str, count: int, total_b: int) -> None:
        cat_counts[cat] += count
        cat_bytes[cat] += total_b
        cat_exts[cat].add(ext)

    # 1. Specialize calibration and filename-matched timestamp candidates
    for sf in scan.calib_candidates:
        cal, findings = inspect_calibration_parsed(sf.abs_path)
        parsed_calibrations[str(sf.abs_path.resolve())] = (cal, findings)
        cal_info = calibration_summary_from_report(cal, sf.relative_path, sf.size_bytes)
        if cal_info is not None:
            calibrations.append(cal_info)
            _add_cat_stat(ModalityCategory.CALIBRATION, sf.extension, 1, sf.size_bytes)
        else:
            fallback_files.append(sf)

    for sf in scan.ts_candidates:
        ts_info, ts_err, io_failed, prefix = probe_timestamp_with_prefix(
            sf.abs_path, sf.relative_path, sf.size_bytes, max_total_bytes=MAX_FILE_PROBE_BYTES
        )
        if ts_info is not None:
            timestamps.append(ts_info)
            _add_cat_stat(ModalityCategory.TIMESTAMPS, sf.extension, 1, sf.size_bytes)
            continue
        if ts_err:
            errored_ts_paths.add(sf.relative_path)
            if sf.relative_path not in reported_unreadable:
                reported_unreadable.add(sf.relative_path)
                anomalies.append(InspectAnomaly(code="UNREADABLE_FILE", path=sf.relative_path, message=ts_err))
        if io_failed:
            failed_io_paths.add(sf.relative_path)
        elif prefix is not None:
            prefetched_by_path[sf.relative_path] = prefix
        fallback_files.append(sf)

    _merge_fallback_files(
        scan.groups_by_cat,
        fallback_files,
        cfg.samples_per_group,
        scan.other_ext_counts,
        scan.other_ext_bytes,
        scan.other_ext_samples,
        root=scan.root,
        deferred_buckets=scan.deferred_buckets,
    )

    # 2. Data-driven probing across all 6 file modalities (reusing prefetched prefixes)
    parsed_json_cache: dict[str, Any] = {}
    ts_csv_cache: dict[str, TimestampSummaryInfo] = {}
    details = cfg.collect_details

    specs = (
        _ModalitySpec(ModalityCategory.VIDEO, probe_video_fast, VIDEO_PROBE_ERRORS, "视频头读取失败", VideoGroupReport, check_video_group_consistency, "同组视频不一致"),
        _ModalitySpec(ModalityCategory.IMAGE, probe_image_fast, IMAGE_PROBE_ERRORS, "图像头读取失败", ImageGroupReport, check_image_group_consistency, "同组图像不一致"),
        _ModalitySpec(
            ModalityCategory.TABULAR,
            lambda p, r, s: probe_tabular_fast(p, r, s, ts_csv_cache=ts_csv_cache, prefetched=prefetched_by_path.get(r)),
            TABULAR_PROBE_ERRORS, "表格元数据读取失败", TabularGroupReport,
            check_tabular_group_consistency, "同组表格不一致", defer_consistency=True,
        ),
        _ModalitySpec(
            ModalityCategory.STRUCTURED,
            lambda p, r, s: probe_structured_fast(
                p, r, s, collect_details=details, parsed_cache=parsed_json_cache, prefetched=prefetched_by_path.get(r)
            ),
            STRUCTURED_PROBE_ERRORS, "结构化文件解析失败", StructuredGroupReport,
            check_structured_group_consistency, "同组结构化文件不一致",
        ),
        _ModalitySpec(
            ModalityCategory.NUMPY,
            lambda p, r, s: probe_numpy_fast(p, r, s, collect_details=details),
            NUMPY_PROBE_ERRORS, "NumPy 文件头读取失败", NumpyGroupReport,
            check_numpy_group_consistency, "同组 NumPy 文件不一致",
        ),
        _ModalitySpec(
            ModalityCategory.TEXT,
            lambda p, r, s: probe_text_fast(p, r, s, prefetched=prefetched_by_path.get(r)),
            TEXT_PROBE_ERRORS, "文本文件读取失败", TextGroupReport,
        ),
    )
    probed: dict[ModalityCategory, list[Any]] = {
        sp.category: _probe_groups(
            scan.groups_by_cat[sp.category],
            probe_fn=sp.probe_fn,
            error_types=sp.error_types,
            error_prefix=sp.error_prefix,
            group_cls=sp.group_cls,
            anomalies=anomalies,
            skip_io_paths=failed_io_paths,
            reported_unreadable=reported_unreadable,
            consistency_fn=sp.consistency_fn,
            inconsistent_prefix=sp.inconsistent_prefix,
            defer_consistency=sp.defer_consistency,
        )
        for sp in specs
    }
    prefetched_by_path.clear()

    # Promote ONLY individually probed & verified pure-timestamp CSV/TSV files (zero extra opens).
    kept_tabular: list[TabularGroupReport] = []
    for tgrp in probed[ModalityCategory.TABULAR]:
        if tgrp.extension in {".csv", ".tsv"} and tgrp.sampled:
            remaining_sampled: list[TabularFileInfo] = []
            promoted_count = promoted_bytes = 0
            for tinfo in tgrp.sampled:
                ts_info = (
                    ts_csv_cache.get(tinfo.relative_path)
                    if (tinfo.relative_path not in errored_ts_paths and tabular_is_pure_timestamps(tinfo))
                    else None
                )
                if ts_info is not None:
                    timestamps.append(ts_info)
                    promoted_count += 1
                    promoted_bytes += tinfo.size_bytes
                else:
                    remaining_sampled.append(tinfo)
            if promoted_count:
                _add_cat_stat(ModalityCategory.TIMESTAMPS, tgrp.extension, promoted_count, promoted_bytes)
                tgrp.file_count -= promoted_count
                tgrp.total_bytes -= promoted_bytes
                tgrp.sampled = remaining_sampled
                if tgrp.file_count <= 0:
                    continue
        inconsistencies = _tabular_consistency_by_projection_role(tgrp.sampled)
        _record_inconsistencies(anomalies, tgrp.directory, tgrp.extension, "同组表格不一致", inconsistencies)
        tgrp.inconsistencies = inconsistencies
        kept_tabular.append(tgrp)
    probed[ModalityCategory.TABULAR] = kept_tabular
    timestamps.sort(key=lambda t: t.relative_path)

    # 3. Other / unparsed files & category/extension summaries
    other_groups = [
        OtherFileGroupInfo(
            extension=ext, hint=extension_hint(ext),
            file_count=scan.other_ext_counts[ext], total_bytes=scan.other_ext_bytes[ext],
            sample_paths=sorted(scan.other_ext_samples[ext])[:15],
        )
        for ext in sorted(scan.other_ext_counts, key=lambda e: (-scan.other_ext_bytes[e], -scan.other_ext_counts[e], e))
    ]
    for cat, grps in probed.items():
        for g in grps:
            _add_cat_stat(cat, g.extension, g.file_count, g.total_bytes)
    for og in other_groups:
        _add_cat_stat(ModalityCategory.OTHER, og.extension, og.file_count, og.total_bytes)

    categories = sorted(
        (
            CategorySummary(
                category=cat, label=CATEGORY_LABELS[cat],
                file_count=cat_counts[cat], total_bytes=cat_bytes[cat], extensions=sorted(cat_exts[cat]),
            )
            for cat in ModalityCategory if cat_counts[cat] > 0
        ),
        key=lambda c: (-c.total_bytes, -c.file_count, c.category.value),
    )
    extensions = [
        ExtensionStat(extension=e, file_count=scan.ext_counts[e], total_bytes=scan.ext_bytes[e], hint=extension_hint(e))
        for e in sorted(scan.ext_counts, key=lambda e: (-scan.ext_bytes[e], -scan.ext_counts[e], e))
    ]

    # 4. In-memory dataset shape classification
    shape_hint = classify_dataset_shape(
        target_path=target, scan=scan, categories=categories,
        video_groups=probed[ModalityCategory.VIDEO], image_groups=probed[ModalityCategory.IMAGE],
        calibrations=calibrations, parsed_json_cache=parsed_json_cache, anomalies=anomalies,
    )
    projection_readiness, _ = assess_projection_readiness(
        root=scan.root if scan.input_kind == "directory" else target.parent,
        input_kind=scan.input_kind,
        calibrations=calibrations,
        parsed_calibrations=parsed_calibrations,
        calib_candidate_paths=[sf.abs_path for sf in scan.calib_candidates],
        tabular_groups=probed[ModalityCategory.TABULAR],
        image_groups=probed[ModalityCategory.IMAGE],
    )
    if (
        projection_readiness is not None
        and projection_readiness.ready
        and projection_readiness.suggested_command
        and projection_readiness.suggested_command not in shape_hint.suggested_commands
    ):
        shape_hint.suggested_commands.append(projection_readiness.suggested_command)

    return RawDatasetInspectReport(
        target_name=target.name, target_path=str(target),
        input_kind=scan.input_kind,  # type: ignore[arg-type]
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        elapsed_s=round(perf_counter() - t0, 4),
        total_files=scan.total_files, total_dirs=scan.total_dirs, total_bytes=scan.total_bytes,
        skipped_hidden_files=scan.skipped_hidden_files, skipped_hidden_dirs=scan.skipped_hidden_dirs,
        dataset_shape=shape_hint, directory_tree=scan.directory_tree,
        categories=categories, extensions=extensions,
        video_groups=probed[ModalityCategory.VIDEO], image_groups=probed[ModalityCategory.IMAGE],
        tabular_groups=probed[ModalityCategory.TABULAR], structured_groups=probed[ModalityCategory.STRUCTURED],
        numpy_groups=probed[ModalityCategory.NUMPY], calibrations=calibrations,
        timestamps=timestamps, text_groups=probed[ModalityCategory.TEXT],
        other_groups=other_groups, anomalies=anomalies,
        projection_readiness=projection_readiness,
    )
