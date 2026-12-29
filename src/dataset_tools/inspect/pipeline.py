"""Stage 1 orchestration pipeline: fast raw dataset discovery and multi-modal metadata inspection."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from dataset_tools.inspect.classifier import classify_dataset_shape
from dataset_tools.inspect.models import (
    CATEGORY_LABELS,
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
    TabularGroupReport,
    TextGroupReport,
    TimestampSummaryInfo,
    VideoGroupReport,
)
from dataset_tools.inspect.probes import (
    IMAGE_PROBE_ERRORS,
    NUMPY_PROBE_ERRORS,
    STRUCTURED_PROBE_ERRORS,
    TABULAR_PROBE_ERRORS,
    TEXT_PROBE_ERRORS,
    VIDEO_PROBE_ERRORS,
    check_image_group_consistency,
    check_numpy_group_consistency,
    check_structured_group_consistency,
    check_tabular_group_consistency,
    check_video_group_consistency,
    probe_calibration_fast,
    probe_image_fast,
    probe_numpy_fast,
    probe_structured_fast,
    probe_tabular_fast,
    probe_text_fast,
    probe_timestamp_fast,
    probe_video_fast,
    tabular_is_pure_timestamps,
)
from dataset_tools.inspect.scanner import ScannedFile, ScannedGroup, extension_hint, scan_target
from dataset_tools.lerobot.schema import select_sample_indices


def _merge_fallback_files(
    groups_by_cat: dict[ModalityCategory, list[ScannedGroup]],
    fallback_files: list[ScannedFile],
    samples_per_group: int,
    other_counts: Counter[str],
    other_bytes: Counter[str],
    other_samples: dict[str, list[str]],
) -> None:
    """Merge rejected calibration/timestamp candidates back into their base modality groups."""
    if not fallback_files:
        return
    by_bucket: dict[tuple[ModalityCategory, str, str], list[ScannedFile]] = defaultdict(list)
    for sf in fallback_files:
        if sf.base_category == ModalityCategory.OTHER:
            other_counts[sf.extension] += 1
            other_bytes[sf.extension] += sf.size_bytes
            if len(other_samples[sf.extension]) < 15:
                other_samples[sf.extension].append(sf.relative_path)
        else:
            by_bucket[(sf.base_category, sf.parent_rel, sf.extension)].append(sf)

    for (cat, rel_dir, ext), items in by_bucket.items():
        items.sort(key=lambda f: f.relative_path)
        existing = next(
            (g for g in groups_by_cat[cat] if g.directory == rel_dir and g.extension == ext),
            None,
        )
        if existing is not None:
            existing.file_count += len(items)
            existing.total_bytes += sum(f.size_bytes for f in items)
            merged = sorted(
                {f.relative_path: f for f in [*existing.sampled, *items]}.values(),
                key=lambda f: f.relative_path,
            )
            existing.sampled = [merged[i] for i in select_sample_indices(len(merged), samples_per_group, False)]
        else:
            idxs = select_sample_indices(len(items), samples_per_group, False)
            groups_by_cat[cat].append(
                ScannedGroup(rel_dir, ext, cat, len(items), sum(f.size_bytes for f in items), [items[i] for i in idxs])
            )
    for groups in groups_by_cat.values():
        groups.sort(key=lambda g: (g.directory, g.extension))


def _probe_groups[TFile, TGroup](
    groups: list[ScannedGroup],
    *,
    probe_fn: Callable[[Path, str, int], TFile],
    error_types: tuple[type[BaseException], ...],
    error_prefix: str,
    group_cls: type[TGroup],
    anomalies: list[InspectAnomaly],
    consistency_fn: Callable[[list[TFile]], list[str]] | None = None,
    inconsistent_prefix: str = "",
) -> list[TGroup]:
    """Generic group prober shared across all 6 file modalities."""
    reports: list[TGroup] = []
    for grp in groups:
        sampled: list[TFile] = []
        for sf in grp.sampled:
            if sf.size_bytes == 0:
                continue
            try:
                sampled.append(probe_fn(sf.abs_path, sf.relative_path, sf.size_bytes))
            except error_types as exc:
                anomalies.append(
                    InspectAnomaly(code="UNREADABLE_FILE", path=sf.relative_path, message=f"{error_prefix}: {exc}")
                )
        kwargs: dict[str, Any] = {
            "directory": grp.directory,
            "extension": grp.extension,
            "file_count": grp.file_count,
            "total_bytes": grp.total_bytes,
            "sampled": sampled,
        }
        if consistency_fn is not None:
            inconsistencies = consistency_fn(sampled)
            for msg in inconsistencies:
                anomalies.append(
                    InspectAnomaly(
                        code="GROUP_INCONSISTENT",
                        path=f"{grp.directory}/*{grp.extension}",
                        message=f"{inconsistent_prefix}: {msg}",
                    )
                )
            kwargs["inconsistencies"] = inconsistencies
        reports.append(group_cls(**kwargs))
    return reports


def inspect_raw_dataset(
    path: str | Path,
    config: RawInspectConfig | None = None,
) -> RawDatasetInspectReport:
    """Run Stage 1 basic detection: classify and enumerate all raw metadata quickly."""
    t0 = perf_counter()
    cfg = config or RawInspectConfig()
    target = Path(path).resolve()

    scan = scan_target(target, cfg)
    anomalies: list[InspectAnomaly] = list(scan.anomalies)
    calibrations: list[CalibrationSummaryInfo] = []
    timestamps: list[TimestampSummaryInfo] = []
    fallback_files: list[ScannedFile] = []

    cat_counts: Counter[ModalityCategory] = Counter()
    cat_bytes: Counter[ModalityCategory] = Counter()
    cat_exts: dict[ModalityCategory, set[str]] = defaultdict(set)

    def _add_cat_stat(cat: ModalityCategory, ext: str, count: int, total_b: int) -> None:
        cat_counts[cat] += count
        cat_bytes[cat] += total_b
        cat_exts[cat].add(ext)

    # 1. Specialize calibration and filename-matched timestamp candidates
    for sf in scan.calib_candidates:
        cal_info = probe_calibration_fast(sf.abs_path, sf.relative_path, sf.size_bytes)
        if cal_info is not None:
            calibrations.append(cal_info)
            _add_cat_stat(ModalityCategory.CALIBRATION, sf.extension, 1, sf.size_bytes)
        else:
            fallback_files.append(sf)

    for sf in scan.ts_candidates:
        ts_info, ts_err = probe_timestamp_fast(sf.abs_path, sf.relative_path, sf.size_bytes)
        if ts_info is not None:
            timestamps.append(ts_info)
            _add_cat_stat(ModalityCategory.TIMESTAMPS, sf.extension, 1, sf.size_bytes)
        else:
            if ts_err:
                anomalies.append(InspectAnomaly(code="UNREADABLE_FILE", path=sf.relative_path, message=ts_err))
            fallback_files.append(sf)

    _merge_fallback_files(
        scan.groups_by_cat,
        fallback_files,
        cfg.samples_per_group,
        scan.other_ext_counts,
        scan.other_ext_bytes,
        scan.other_ext_samples,
    )

    # 2. Data-driven probing across all 6 file modalities
    parsed_json_cache: dict[str, Any] = {}
    v = cfg.verbose
    modality_specs: list[tuple[ModalityCategory, Callable[..., Any], tuple[type[BaseException], ...], str, type[Any], Callable[..., list[str]] | None, str]] = [
        (ModalityCategory.VIDEO, lambda p, r, s: probe_video_fast(p, r, s, verbose=v), VIDEO_PROBE_ERRORS, "视频头读取失败", VideoGroupReport, check_video_group_consistency, "同组视频不一致"),
        (ModalityCategory.IMAGE, lambda p, r, s: probe_image_fast(p, r, s, verbose=v), IMAGE_PROBE_ERRORS, "图像头读取失败", ImageGroupReport, check_image_group_consistency, "同组图像不一致"),
        (ModalityCategory.TABULAR, lambda p, r, s: probe_tabular_fast(p, r, s, verbose=v), TABULAR_PROBE_ERRORS, "表格元数据读取失败", TabularGroupReport, check_tabular_group_consistency, "同组表格不一致"),
        (ModalityCategory.STRUCTURED, lambda p, r, s: probe_structured_fast(p, r, s, verbose=v, parsed_cache=parsed_json_cache), STRUCTURED_PROBE_ERRORS, "结构化文件解析失败", StructuredGroupReport, check_structured_group_consistency, "同组结构化文件不一致"),
        (ModalityCategory.NUMPY, lambda p, r, s: probe_numpy_fast(p, r, s, verbose=v), NUMPY_PROBE_ERRORS, "NumPy 文件头读取失败", NumpyGroupReport, check_numpy_group_consistency, "同组 NumPy 文件不一致"),
        (ModalityCategory.TEXT, lambda p, r, s: probe_text_fast(p, r, s, verbose=v), TEXT_PROBE_ERRORS, "文本文件读取失败", TextGroupReport, None, ""),
    ]
    probed: dict[ModalityCategory, list[Any]] = {
        cat: _probe_groups(
            scan.groups_by_cat[cat],
            probe_fn=pfn,
            error_types=errs,
            error_prefix=epref,
            group_cls=gcls,
            anomalies=anomalies,
            consistency_fn=cfn,
            inconsistent_prefix=ipref,
        )
        for cat, pfn, errs, epref, gcls, cfn, ipref in modality_specs
    }

    # Promote pure-timestamp CSV/TSV discovered inside small tabular groups
    kept_tabular: list[TabularGroupReport] = []
    for tgrp in probed[ModalityCategory.TABULAR]:
        if (
            tgrp.extension in {".csv", ".tsv"}
            and tgrp.file_count <= 2
            and len(tgrp.sampled) == tgrp.file_count
            and tgrp.sampled
            and all(tabular_is_pure_timestamps(t) for t in tgrp.sampled)
        ):
            promoted = [
                ts_info
                for tinfo in tgrp.sampled
                for ts_info, _ in [
                    probe_timestamp_fast(
                        target if scan.input_kind == "file" else (target / tinfo.relative_path),
                        tinfo.relative_path,
                        tinfo.size_bytes,
                    )
                ]
                if ts_info is not None
            ]
            if len(promoted) == len(tgrp.sampled):
                timestamps.extend(promoted)
                _add_cat_stat(ModalityCategory.TIMESTAMPS, tgrp.extension, tgrp.file_count, tgrp.total_bytes)
                continue
        kept_tabular.append(tgrp)
    probed[ModalityCategory.TABULAR] = kept_tabular

    # 3. Other / unparsed files & O(groups) category/extension summary
    other_groups = [
        OtherFileGroupInfo(
            extension=ext,
            hint=extension_hint(ext),
            file_count=scan.other_ext_counts[ext],
            total_bytes=scan.other_ext_bytes[ext],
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
                category=cat,
                label=CATEGORY_LABELS[cat],
                file_count=cat_counts[cat],
                total_bytes=cat_bytes[cat],
                extensions=sorted(cat_exts[cat]),
            )
            for cat in ModalityCategory
            if cat_counts[cat] > 0
        ),
        key=lambda c: (-c.total_bytes, -c.file_count, c.category.value),
    )
    extensions = [
        ExtensionStat(extension=e, file_count=scan.ext_counts[e], total_bytes=scan.ext_bytes[e], hint=extension_hint(e))
        for e in sorted(scan.ext_counts, key=lambda e: (-scan.ext_bytes[e], -scan.ext_counts[e], e))
    ]

    # 4. In-memory dataset shape classification
    shape_hint = classify_dataset_shape(
        target_path=target,
        scan=scan,
        categories=categories,
        video_groups=probed[ModalityCategory.VIDEO],
        image_groups=probed[ModalityCategory.IMAGE],
        calibrations=calibrations,
        parsed_json_cache=parsed_json_cache,
        anomalies=anomalies,
    )

    return RawDatasetInspectReport(
        target_name=target.name,
        target_path=str(target),
        input_kind=scan.input_kind,  # type: ignore[arg-type]
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        elapsed_s=round(perf_counter() - t0, 4),
        total_files=scan.total_files,
        total_dirs=scan.total_dirs,
        total_bytes=scan.total_bytes,
        skipped_hidden_files=scan.skipped_hidden_files,
        skipped_hidden_dirs=scan.skipped_hidden_dirs,
        dataset_shape=shape_hint,
        directory_tree=scan.directory_tree,
        categories=categories,
        extensions=extensions,
        video_groups=probed[ModalityCategory.VIDEO],
        image_groups=probed[ModalityCategory.IMAGE],
        tabular_groups=probed[ModalityCategory.TABULAR],
        structured_groups=probed[ModalityCategory.STRUCTURED],
        numpy_groups=probed[ModalityCategory.NUMPY],
        calibrations=calibrations,
        timestamps=timestamps,
        text_groups=probed[ModalityCategory.TEXT],
        other_groups=other_groups,
        anomalies=anomalies,
    )
