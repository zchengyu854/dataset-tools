"""High-level orchestration pipeline for single-dataset and batch stereo audits."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from dataset_tools.analysis.stereo.calibration import inspect_calibration
from dataset_tools.analysis.stereo.config import AuditConfig
from dataset_tools.analysis.stereo.inventory import inspect_inventory
from dataset_tools.analysis.stereo.models import (
    AuditReport,
    BatchAuditReport,
    BatchSummaryRow,
    Finding,
    Severity,
)
from dataset_tools.analysis.stereo.stereo_qa import inspect_stereo_qa
from dataset_tools.analysis.stereo.timestamps import inspect_timestamps
from dataset_tools.analysis.stereo.video import inspect_videos
from dataset_tools.common.discovery import discover_assets, discover_sequence_dirs


def _compute_overall_status(findings: list[Finding]) -> Severity:
    if any(f.severity == Severity.FAIL for f in findings):
        return Severity.FAIL
    if any(f.severity == Severity.WARN for f in findings):
        return Severity.WARN
    return Severity.PASS


def audit_dataset(
    dataset_dir: str | Path,
    config: AuditConfig | None = None,
    write_reports: bool = True,
) -> AuditReport:
    """Run all 5 stereo dataset inspection modules on a single dataset directory."""
    from dataset_tools.report.stereo.html_report import render_html_report

    cfg = config or AuditConfig()
    root = Path(dataset_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    out_dir = (
        cfg.output_dir.resolve()
        if cfg.output_dir is not None
        else (Path.cwd() / "audit_reports" / root.name).resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = discover_assets(root, cfg)
    findings: list[Finding] = []

    # 1. Directory inventory
    inventory = inspect_inventory(root, assets, group_threshold=cfg.thresholds.inventory_group_threshold)

    # 2. Calibration
    calib, f_calib = inspect_calibration(assets.calib_path, cfg)
    findings.extend(f_calib)

    # 3. Videos & black borders
    frame_cache = {}
    vid_out = inspect_videos(assets, calib, cfg, frame_cache)
    assets.layout = vid_out.resolved_layout
    findings.extend(vid_out.findings)

    # 4. Timestamps & sync
    ts_report, f_ts = inspect_timestamps(
        assets, vid_out.report, vid_out.left_pts_s, vid_out.right_pts_s, cfg
    )
    findings.extend(f_ts)

    # 5. Stereo rectification & visual QA
    qa_report, f_qa = inspect_stereo_qa(assets, calib, vid_out.report, out_dir, cfg, frame_cache)
    findings.extend(f_qa)

    report = AuditReport(
        dataset_name=root.name,
        dataset_path=str(root),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        overall_status=_compute_overall_status(findings),
        findings=findings,
        inventory=inventory,
        calibration=calib,
        video=vid_out.report,
        timestamps=ts_report,
        stereo_qa=qa_report,
        output_dir=str(out_dir),
    )

    if write_reports:
        (out_dir / "report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        render_html_report(report, out_dir / "report.html")

    return report


def _to_batch_row(report: AuditReport, batch_out_dir: Path) -> BatchSummaryRow:
    calib_model = (
        f"{report.calibration.camera_model}/{report.calibration.distortion_model}"
        if report.calibration
        else "missing"
    )
    baseline_m = report.calibration.baseline_m if report.calibration else None
    v = report.video
    res = (
        f"{v.left.eye_width}x{v.left.eye_height}"
        if (v and v.left)
        else "unknown"
    )
    frames_l = v.left.frame_count if (v and v.left) else None
    frames_r = v.right.frame_count if (v and v.right) else None
    codec = v.left.codec if (v and v.left) else "unknown"
    pix_fmt = v.left.pixel_format if (v and v.left) else "unknown"
    has_bb = (
        bool(
            (v.left and v.left.black_borders.has_black_border)
            or (v.right and v.right.black_borders.has_black_border)
        )
        if v
        else None
    )

    ts = report.timestamps
    ts_unit = "unknown"
    ts_reg = 0
    ts_jumps = 0
    sync_p95 = None
    if ts:
        if ts.left:
            ts_unit = ts.left.unit
            ts_reg += ts.left.regression_count
            ts_jumps += ts.left.jump_count
        if ts.right:
            if ts_unit == "unknown":
                ts_unit = ts.right.unit
            ts_reg += ts.right.regression_count
            ts_jumps += ts.right.jump_count
        if ts.sync:
            sync_p95 = ts.sync.p95_offset_ms

    qa = report.stereo_qa
    m0 = qa.metrics_alpha0 if qa else None
    epi_med = m0.epipolar_err_median_px if m0 else None
    pos_disp = m0.positive_disparity_ratio if m0 else None

    rel_html = ""
    if report.output_dir:
        try:
            rel_html = (Path(report.output_dir) / "report.html").relative_to(batch_out_dir).as_posix()
        except ValueError:
            rel_html = str(Path(report.output_dir) / "report.html")

    preview_path = None
    if qa:
        preview_path = qa.rect_matches_path or qa.rect_alpha0_path or qa.raw_image_path

    warn_fail = [f.code for f in report.findings if f.severity != Severity.PASS]
    return BatchSummaryRow(
        dataset_name=report.dataset_name,
        dataset_path=report.dataset_path,
        status=report.overall_status,
        total_size_mb=round(report.inventory.total_bytes / (1024 * 1024), 2),
        calib_model=calib_model,
        baseline_m=round(baseline_m, 4) if baseline_m is not None else None,
        resolution=res,
        frames_left=frames_l,
        frames_right=frames_r,
        codec=codec,
        pixel_format=pix_fmt,
        has_black_border=has_bb,
        ts_unit=ts_unit,
        ts_regressions=ts_reg,
        ts_jumps=ts_jumps,
        sync_p95_ms=sync_p95,
        epipolar_median_px=epi_med,
        positive_disparity_ratio=pos_disp,
        report_html_rel=rel_html,
        preview_image_path=preview_path,
        findings_summary=", ".join(warn_fail[:4]) if warn_fail else "OK",
    )


def audit_batch(
    parent_dir: str | Path,
    config: AuditConfig | None = None,
    write_reports: bool = True,
) -> BatchAuditReport:
    """Scan a parent directory for stereo sequences and generate per-sequence + summary reports."""
    from dataset_tools.report.stereo.batch_report import render_batch_reports

    cfg = config or AuditConfig()
    root = Path(parent_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Batch directory does not exist: {root}")

    batch_out = (
        cfg.output_dir.resolve()
        if cfg.output_dir is not None
        else (Path.cwd() / "audit_reports" / f"batch_{root.name}").resolve()
    )
    batch_out.mkdir(parents=True, exist_ok=True)

    seq_dirs = discover_sequence_dirs(root)
    seq_root = batch_out / "sequences"
    seq_root_exists = seq_root.exists()
    planned_outs: set[Path] = set()
    plan: list[tuple[Path, Path]] = []
    for seq_dir in seq_dirs:
        rel_path = seq_dir.relative_to(root)
        target_out = (seq_root / rel_path).resolve() if seq_root_exists else (seq_root / rel_path)
        if target_out in planned_outs:
            raise ValueError(f"Duplicate stereo batch report output directory: {target_out}")
        planned_outs.add(target_out)
        plan.append((seq_dir, target_out))

    rows: list[BatchSummaryRow] = []
    pass_c = warn_c = fail_c = 0

    for seq_dir, target_out in plan:
        seq_cfg = cfg.model_copy(deep=True)
        seq_cfg.output_dir = target_out
        seq_report = audit_dataset(seq_dir, config=seq_cfg, write_reports=write_reports)
        if seq_report.overall_status == Severity.PASS:
            pass_c += 1
        elif seq_report.overall_status == Severity.WARN:
            warn_c += 1
        else:
            fail_c += 1
        rows.append(_to_batch_row(seq_report, batch_out))

    batch_report = BatchAuditReport(
        root_path=str(root),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        total_sequences=len(rows),
        pass_count=pass_c,
        warn_count=warn_c,
        fail_count=fail_c,
        rows=rows,
        output_dir=str(batch_out),
    )

    if write_reports:
        render_batch_reports(batch_report, batch_out)

    return batch_report
