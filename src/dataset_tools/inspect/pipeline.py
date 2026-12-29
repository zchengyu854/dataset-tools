"""Stage 1 orchestration pipeline: fast raw dataset discovery and multi-modal metadata inspection."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from dataset_tools.inspect.classifier import classify_dataset_shape
from dataset_tools.inspect.models import (
    CATEGORY_LABELS,
    CalibrationSummaryInfo,
    CategorySummary,
    ExtensionStat,
    ImageFileInfo,
    ImageGroupReport,
    InspectAnomaly,
    ModalityCategory,
    NumpyFileInfo,
    NumpyGroupReport,
    OtherFileGroupInfo,
    RawDatasetInspectReport,
    RawInspectConfig,
    StructuredFileInfo,
    StructuredGroupReport,
    TabularFileInfo,
    TabularGroupReport,
    TextFileInfo,
    TextGroupReport,
    TimestampSummaryInfo,
    VideoFileInfo,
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
)
from dataset_tools.inspect.scanner import (
    ScannedFile,
    extension_hint,
    group_files_by_dir_and_ext,
    scan_target,
)
from dataset_tools.lerobot.schema import select_sample_indices

_MAX_CALIB_PROBES = 20
_MAX_TS_PROBES = 20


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

    # 1. Specialize calibration and timestamp candidates first; fall back cleanly if non-matching
    calibrations: list[CalibrationSummaryInfo] = []
    timestamps: list[TimestampSummaryInfo] = []
    resolved_categories: dict[str, ModalityCategory] = {}
    remaining_by_cat: dict[ModalityCategory, list[ScannedFile]] = defaultdict(list)

    calib_probed = 0
    ts_probed = 0

    for sf in scan.files:
        if sf.calib_candidate and calib_probed < _MAX_CALIB_PROBES:
            calib_probed += 1
            cal_info = probe_calibration_fast(sf.abs_path, sf.relative_path, sf.size_bytes)
            if cal_info is not None:
                calibrations.append(cal_info)
                resolved_categories[sf.relative_path] = ModalityCategory.CALIBRATION
                continue

        if sf.timestamp_candidate and ts_probed < _MAX_TS_PROBES:
            ts_probed += 1
            ts_info = probe_timestamp_fast(sf.abs_path, sf.relative_path, sf.size_bytes)
            if ts_info is not None:
                timestamps.append(ts_info)
                resolved_categories[sf.relative_path] = ModalityCategory.TIMESTAMPS
                continue

        resolved_categories[sf.relative_path] = sf.base_category
        remaining_by_cat[sf.base_category].append(sf)

    # 2. Probe homogeneous groups with first/middle/last sampling
    video_groups: list[VideoGroupReport] = []
    for (rel_dir, ext), items in group_files_by_dir_and_ext(
        remaining_by_cat[ModalityCategory.VIDEO]
    ).items():
        sampled_v: list[VideoFileInfo] = []
        for idx in select_sample_indices(len(items), cfg.samples_per_group, False):
            sf = items[idx]
            if sf.size_bytes == 0:
                continue
            try:
                sampled_v.append(probe_video_fast(sf.abs_path, sf.relative_path, sf.size_bytes))
            except VIDEO_PROBE_ERRORS as exc:
                anomalies.append(
                    InspectAnomaly(
                        code="UNREADABLE_FILE",
                        path=sf.relative_path,
                        message=f"视频头读取失败: {exc}",
                    )
                )
        inconsistencies = check_video_group_consistency(sampled_v)
        for msg in inconsistencies:
            anomalies.append(
                InspectAnomaly(
                    code="GROUP_INCONSISTENT",
                    path=f"{rel_dir}/*{ext}",
                    message=f"同组视频不一致: {msg}",
                )
            )
        video_groups.append(
            VideoGroupReport(
                directory=rel_dir,
                extension=ext,
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                sampled=sampled_v,
                inconsistencies=inconsistencies,
            )
        )

    image_groups: list[ImageGroupReport] = []
    for (rel_dir, ext), items in group_files_by_dir_and_ext(
        remaining_by_cat[ModalityCategory.IMAGE]
    ).items():
        sampled_i: list[ImageFileInfo] = []
        for idx in select_sample_indices(len(items), cfg.samples_per_group, False):
            sf = items[idx]
            if sf.size_bytes == 0:
                continue
            try:
                sampled_i.append(probe_image_fast(sf.abs_path, sf.relative_path, sf.size_bytes))
            except IMAGE_PROBE_ERRORS as exc:
                anomalies.append(
                    InspectAnomaly(
                        code="UNREADABLE_FILE",
                        path=sf.relative_path,
                        message=f"图像头读取失败: {exc}",
                    )
                )
        inconsistencies = check_image_group_consistency(sampled_i)
        for msg in inconsistencies:
            anomalies.append(
                InspectAnomaly(
                    code="GROUP_INCONSISTENT",
                    path=f"{rel_dir}/*{ext}",
                    message=f"同组图像不一致: {msg}",
                )
            )
        image_groups.append(
            ImageGroupReport(
                directory=rel_dir,
                extension=ext,
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                sampled=sampled_i,
                inconsistencies=inconsistencies,
            )
        )

    tabular_groups: list[TabularGroupReport] = []
    for (rel_dir, ext), items in group_files_by_dir_and_ext(
        remaining_by_cat[ModalityCategory.TABULAR]
    ).items():
        sampled_t: list[TabularFileInfo] = []
        for idx in select_sample_indices(len(items), cfg.samples_per_group, False):
            sf = items[idx]
            if sf.size_bytes == 0:
                continue
            try:
                sampled_t.append(probe_tabular_fast(sf.abs_path, sf.relative_path, sf.size_bytes))
            except TABULAR_PROBE_ERRORS as exc:
                anomalies.append(
                    InspectAnomaly(
                        code="UNREADABLE_FILE",
                        path=sf.relative_path,
                        message=f"表格元数据读取失败: {exc}",
                    )
                )
        inconsistencies = check_tabular_group_consistency(sampled_t)
        for msg in inconsistencies:
            anomalies.append(
                InspectAnomaly(
                    code="GROUP_INCONSISTENT",
                    path=f"{rel_dir}/*{ext}",
                    message=f"同组表格不一致: {msg}",
                )
            )
        tabular_groups.append(
            TabularGroupReport(
                directory=rel_dir,
                extension=ext,
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                sampled=sampled_t,
                inconsistencies=inconsistencies,
            )
        )

    structured_groups: list[StructuredGroupReport] = []
    for (rel_dir, ext), items in group_files_by_dir_and_ext(
        remaining_by_cat[ModalityCategory.STRUCTURED]
    ).items():
        sampled_s: list[StructuredFileInfo] = []
        for idx in select_sample_indices(len(items), cfg.samples_per_group, False):
            sf = items[idx]
            if sf.size_bytes == 0:
                continue
            try:
                sampled_s.append(
                    probe_structured_fast(sf.abs_path, sf.relative_path, sf.size_bytes)
                )
            except STRUCTURED_PROBE_ERRORS as exc:
                anomalies.append(
                    InspectAnomaly(
                        code="UNREADABLE_FILE",
                        path=sf.relative_path,
                        message=f"结构化文件解析失败: {exc}",
                    )
                )
        inconsistencies = check_structured_group_consistency(sampled_s)
        for msg in inconsistencies:
            anomalies.append(
                InspectAnomaly(
                    code="GROUP_INCONSISTENT",
                    path=f"{rel_dir}/*{ext}",
                    message=f"同组结构化文件不一致: {msg}",
                )
            )
        structured_groups.append(
            StructuredGroupReport(
                directory=rel_dir,
                extension=ext,
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                sampled=sampled_s,
                inconsistencies=inconsistencies,
            )
        )

    numpy_groups: list[NumpyGroupReport] = []
    for (rel_dir, ext), items in group_files_by_dir_and_ext(
        remaining_by_cat[ModalityCategory.NUMPY]
    ).items():
        sampled_n: list[NumpyFileInfo] = []
        for idx in select_sample_indices(len(items), cfg.samples_per_group, False):
            sf = items[idx]
            if sf.size_bytes == 0:
                continue
            try:
                sampled_n.append(probe_numpy_fast(sf.abs_path, sf.relative_path, sf.size_bytes))
            except NUMPY_PROBE_ERRORS as exc:
                anomalies.append(
                    InspectAnomaly(
                        code="UNREADABLE_FILE",
                        path=sf.relative_path,
                        message=f"NumPy 文件头读取失败: {exc}",
                    )
                )
        inconsistencies = check_numpy_group_consistency(sampled_n)
        for msg in inconsistencies:
            anomalies.append(
                InspectAnomaly(
                    code="GROUP_INCONSISTENT",
                    path=f"{rel_dir}/*{ext}",
                    message=f"同组 NumPy 文件不一致: {msg}",
                )
            )
        numpy_groups.append(
            NumpyGroupReport(
                directory=rel_dir,
                extension=ext,
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                sampled=sampled_n,
                inconsistencies=inconsistencies,
            )
        )

    text_groups: list[TextGroupReport] = []
    for (rel_dir, ext), items in group_files_by_dir_and_ext(
        remaining_by_cat[ModalityCategory.TEXT]
    ).items():
        sampled_txt: list[TextFileInfo] = []
        for idx in select_sample_indices(len(items), cfg.samples_per_group, False):
            sf = items[idx]
            if sf.size_bytes == 0:
                continue
            try:
                sampled_txt.append(probe_text_fast(sf.abs_path, sf.relative_path, sf.size_bytes))
            except TEXT_PROBE_ERRORS as exc:
                anomalies.append(
                    InspectAnomaly(
                        code="UNREADABLE_FILE",
                        path=sf.relative_path,
                        message=f"文本文件读取失败: {exc}",
                    )
                )
        text_groups.append(
            TextGroupReport(
                directory=rel_dir,
                extension=ext,
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                sampled=sampled_txt,
            )
        )

    # 3. Other / unparsed files (never silently dropped)
    other_by_ext: dict[str, list[ScannedFile]] = defaultdict(list)
    for sf in remaining_by_cat[ModalityCategory.OTHER]:
        other_by_ext[sf.extension].append(sf)

    other_groups: list[OtherFileGroupInfo] = []
    for ext, items in sorted(
        other_by_ext.items(),
        key=lambda kv: (-sum(i.size_bytes for i in kv[1]), -len(kv[1]), kv[0]),
    ):
        items_sorted = sorted(items, key=lambda x: x.relative_path)
        other_groups.append(
            OtherFileGroupInfo(
                extension=ext,
                hint=extension_hint(ext),
                file_count=len(items_sorted),
                total_bytes=sum(i.size_bytes for i in items_sorted),
                sample_paths=[i.relative_path for i in items_sorted[:15]],
            )
        )

    # 4. Aggregate category and extension totals across 100% of scanned files
    cat_files: dict[ModalityCategory, list[ScannedFile]] = defaultdict(list)
    ext_files: dict[str, list[ScannedFile]] = defaultdict(list)
    for sf in scan.files:
        cat = resolved_categories[sf.relative_path]
        cat_files[cat].append(sf)
        ext_files[sf.extension].append(sf)

    categories: list[CategorySummary] = []
    for cat in ModalityCategory:
        items = cat_files.get(cat)
        if not items:
            continue
        categories.append(
            CategorySummary(
                category=cat,
                label=CATEGORY_LABELS[cat],
                file_count=len(items),
                total_bytes=sum(i.size_bytes for i in items),
                extensions=sorted({i.extension for i in items}),
            )
        )
    categories.sort(key=lambda c: (-c.total_bytes, -c.file_count, c.category.value))

    extensions = [
        ExtensionStat(
            extension=ext,
            file_count=len(items),
            total_bytes=sum(i.size_bytes for i in items),
            hint=extension_hint(ext),
        )
        for ext, items in sorted(
            ext_files.items(),
            key=lambda kv: (-sum(i.size_bytes for i in kv[1]), -len(kv[1]), kv[0]),
        )
    ]

    # 5. Classify dataset shape & build Stage 2 recommendations
    shape_hint = classify_dataset_shape(
        target_path=target,
        input_kind=scan.input_kind,
        files=scan.files,
        categories=categories,
        video_groups=video_groups,
        image_groups=image_groups,
        calibrations=calibrations,
    )

    elapsed = round(perf_counter() - t0, 4)
    return RawDatasetInspectReport(
        target_name=target.name,
        target_path=str(target),
        input_kind=scan.input_kind,  # type: ignore[arg-type]
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        elapsed_s=elapsed,
        total_files=len(scan.files),
        total_dirs=scan.total_dirs,
        total_bytes=scan.total_bytes,
        skipped_hidden_files=scan.skipped_hidden_files,
        skipped_hidden_dirs=scan.skipped_hidden_dirs,
        dataset_shape=shape_hint,
        directory_tree=scan.directory_tree,
        categories=categories,
        extensions=extensions,
        video_groups=video_groups,
        image_groups=image_groups,
        tabular_groups=tabular_groups,
        structured_groups=structured_groups,
        numpy_groups=numpy_groups,
        calibrations=calibrations,
        timestamps=timestamps,
        text_groups=text_groups,
        other_groups=other_groups,
        anomalies=anomalies,
    )
