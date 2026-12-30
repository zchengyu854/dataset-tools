"""Rich terminal renderer for single-dataset and batch stereo audit reports."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from dataset_tools.analysis.stereo.models import AuditReport, BatchAuditReport
from dataset_tools.analysis.stereo.projection import ProjectionResult
from dataset_tools.report._common import format_bytes, make_table
from dataset_tools.report._common import severity_badge as _badge

_VERDICT_ZH = {
    "pass": "通过",
    "insufficient": "匹配不足待定",
    "warn": "错位告警",
    "fail": "错位告警",
}


def _fmt_box(box: list[int] | None) -> str:
    if not box or len(box) != 4:
        return "-"
    return f"({box[0]}, {box[1]}, {box[2]}, {box[3]})"


def _fmt_crop(box: list[int] | None, matches: bool | None) -> str:
    if box:
        return _fmt_box(box)
    if matches is None:
        return "无"
    return "无（分辨率一致）" if matches else "无（分辨率不一致）"


def _fmt_verdict(verdict: str | None) -> str:
    if not verdict:
        return "-"
    return _VERDICT_ZH.get(verdict, verdict)


def _fmt_grid(coverage: int | None) -> str:
    if coverage is None:
        return "-"
    return f"{coverage}/12"


def render_terminal_report(report: AuditReport, console: Console | None = None) -> None:
    con = console or Console()

    con.print(
        Panel(
            f"[bold]{report.dataset_name}[/bold]  |  状态: {_badge(report.overall_status)}\n"
            f"路径: {report.dataset_path}\n"
            f"报告目录: {report.output_dir or '-'}",
            title="Stereo Dataset Audit",
            border_style="cyan",
        )
    )

    # 1. Inventory
    inv = report.inventory
    right = {"justify": "right"}
    t_inv = make_table("1. 目录与文件清单", ["相对路径 / 目录", "角色 / 说明", ("数量", right), ("大小", right)])

    for kf in inv.key_files:
        t_inv.add_row(kf.relative_path, f"[green]{kf.role}[/green]", "1", format_bytes(kf.size_bytes))
    for d in inv.directories:
        if d.aggregated:
            ext_desc = ", ".join(
                f"{b.extension}×{b.file_count} ({format_bytes(b.total_bytes)})"
                for b in d.extension_buckets[:4]
            )
            t_inv.add_row(f"{d.relative_path}/", f"[dim]聚合: {ext_desc}[/dim]", str(d.file_count), format_bytes(d.total_bytes))
        else:
            for f in d.files:
                if f.role is None:
                    t_inv.add_row(f.relative_path, f.extension, "1", format_bytes(f.size_bytes))
    t_inv.add_section()
    t_inv.add_row(
        "[bold]总计[/bold]",
        f"{inv.total_dirs} 个子目录",
        f"[bold]{inv.total_files}[/bold]",
        f"[bold]{format_bytes(inv.total_bytes)}[/bold]",
    )
    con.print(t_inv)

    # 2. Calibration
    t_cal = make_table("2. 标定参数与基线", ["项目", "值"])
    cal = report.calibration
    if cal is None:
        t_cal.add_row("状态", "[red]未找到或解析失败[/red]")
    else:
        t_cal.add_row("文件 / 格式", f"{cal.path} ({cal.format_detected})")
        t_cal.add_row("相机 / 畸变模型", f"{cal.camera_model} / {cal.distortion_model}")
        if cal.left:
            t_cal.add_row(
                "左目参数个数",
                f"内参 {cal.left.intrinsics_param_count} + 畸变 {cal.left.distortion_param_count} = {cal.left.total_param_count} ({cal.left.width}x{cal.left.height})",
            )
        if cal.right:
            t_cal.add_row(
                "右目参数个数",
                f"内参 {cal.right.intrinsics_param_count} + 畸变 {cal.right.distortion_param_count} = {cal.right.total_param_count} ({cal.right.width}x{cal.right.height})",
            )
        b_str = (
            f"{cal.baseline_m:.5f} m（原始模长 {cal.raw_translation_norm:.4f} {cal.translation_unit_assumed}，外参约定 {cal.extrinsics_convention}）"
            if cal.baseline_m is not None
            else "-"
        )
        t_cal.add_row("基线（米）", b_str)
        t_cal.add_row("可校正", f"{'是 (' + str(cal.rectify_backend) + ')' if cal.rectifiable else '否'}")
    con.print(t_cal)

    # 3. Video
    t_vid = make_table(
        "3. 左右视频与黑边检测",
        ["视角", "布局", ("帧数", right), "单目分辨率", "编码 / 像素格式", "FPS / 时长", "黑边 (上/下/左/右 px)"],
    )
    if report.video:
        for stream in (report.video.left, report.video.right):
            if stream is None:
                continue
            bb = stream.black_borders
            bb_str = (
                f"[yellow]{bb.top_px}/{bb.bottom_px}/{bb.left_px}/{bb.right_px}[/yellow]"
                if bb.has_black_border
                else ("无（疑暗角）" if bb.corner_vignette_suspected else "无")
            )
            fps_str = f"{stream.avg_fps or '-'} fps ({'VFR' if stream.is_vfr else 'CFR'}) / {stream.duration_s or '-'}s"
            t_vid.add_row(
                stream.eye,
                stream.layout,
                str(stream.frame_count),
                f"{stream.eye_width}x{stream.eye_height}",
                f"{stream.codec} / {stream.pixel_format}",
                fps_str,
                bb_str,
            )
        if report.video.center_crop_box:
            t_vid.add_section()
            t_vid.add_row(
                "中心裁剪",
                "-",
                "-",
                _fmt_box(report.video.center_crop_box),
                "视频大于标定，按标定尺寸中心裁剪后校正",
                "-",
                "-",
            )
    con.print(t_vid)

    # 4. Timestamps
    t_ts = make_table(
        "4. 时间戳与同步检查",
        ["流 / 来源", "单位", ("数量", right), "最小 / 中位 / 最大间隔 (ms)", ("倒退次数", right), ("跳帧次数", right)],
    )
    if report.timestamps:
        for s in (report.timestamps.left, report.timestamps.right):
            if s is None:
                continue
            dt_str = f"{s.min_dt_ms} / {s.median_dt_ms} / {s.max_dt_ms}"
            reg_str = f"[red]{s.regression_count}[/red]" if s.regression_count > 0 else "0"
            jmp_str = f"[yellow]{s.jump_count}[/yellow]" if s.jump_count > 0 else "0"
            t_ts.add_row(
                f"{s.label} ({s.source})",
                f"{s.unit} ({s.unit_confidence})",
                str(s.count),
                dt_str,
                reg_str,
                jmp_str,
            )
        if report.timestamps.sync:
            sy = report.timestamps.sync
            t_ts.add_section()
            t_ts.add_row(
                "左右同步偏差",
                "ms",
                f"配对 {sy.paired_count}",
                f"min {sy.min_offset_ms} / med {sy.median_offset_ms} / p95 {sy.p95_offset_ms} / max {sy.max_offset_ms}",
                f"漂移 {sy.drift_ms:+.3f}ms",
                f"未配对 L:{sy.unmatched_left} R:{sy.unmatched_right}",
            )
    con.print(t_ts)

    # 5. Stereo QA
    qa = report.stereo_qa
    if qa is not None:
        t_qa = make_table("5. 双目校正与肉眼抽检指标", ["项目", "值"])
        t_qa.add_row("抽检帧号", f"#{qa.selected_frame_index} ({qa.selection_reason})")
        t_qa.add_row("清晰度 / 亮度", f"Laplacian={qa.blur_score} / mean_gray={qa.mean_brightness}")
        crop_box = qa.center_crop_box or (report.video.center_crop_box if report.video else None)
        t_qa.add_row("中心裁剪框", _fmt_crop(crop_box, report.video.resolution_matches_calib if report.video else None))
        t_qa.add_row("共同有效 ROI", _fmt_box(qa.common_valid_roi))
        if qa.metrics_alpha0:
            m = qa.metrics_alpha0
            pos_str = (
                f"{m.positive_disparity_ratio * 100:.1f}%"
                if m.positive_disparity_ratio is not None
                else "-"
            )
            t_qa.add_row(
                "校正指标 (alpha=0)",
                f"内点={m.inlier_count} | median |Δy|={m.epipolar_err_median_px} px (p95={m.epipolar_err_p95_px} px) | 正视差={pos_str} | 中位视差={m.disparity_median_px} px",
            )
            p95 = m.epipolar_err_p95_px
            t_qa.add_row("P95 垂直误差", "-" if p95 is None else f"{p95} px")
            t_qa.add_row("4x3 网格覆盖", _fmt_grid(m.grid_coverage if m.grid_coverage is not None else qa.grid_coverage))
            t_qa.add_row(
                "对齐判定",
                _fmt_verdict(m.alignment_verdict or qa.alignment_verdict),
            )
        elif qa.alignment_verdict or qa.grid_coverage is not None:
            t_qa.add_row("4x3 网格覆盖", _fmt_grid(qa.grid_coverage))
            t_qa.add_row("对齐判定", _fmt_verdict(qa.alignment_verdict))
        if qa.raw_image_path:
            t_qa.add_row("原图 / 校正图", f"{qa.raw_image_path}\n{qa.rect_alpha0_path or '(未校正)'}")
        con.print(t_qa)

    # Findings
    if report.findings:
        t_f = make_table("告警与诊断汇总", ["级别", "模块", "说明"], header_style="bold magenta")
        for f in report.findings:
            t_f.add_row(_badge(f.severity), f.category, f.message)
        con.print(t_f)
    else:
        con.print("[bold green]所有检查项均通过，未发现异常。[/bold green]")


def render_batch_terminal(batch: BatchAuditReport, console: Console | None = None) -> None:
    con = console or Console()
    con.print(
        Panel(
            f"批量扫描目录: [bold]{batch.root_path}[/bold]\n"
            f"序列总数: {batch.total_sequences}  |  "
            f"[green]PASS: {batch.pass_count}[/green]  "
            f"[yellow]WARN: {batch.warn_count}[/yellow]  "
            f"[red]FAIL: {batch.fail_count}[/red]\n"
            f"汇总目录: {batch.output_dir}",
            title="Batch Stereo Dataset Audit",
            border_style="cyan",
        )
    )

    if batch.total_sequences == 0:
        con.print("[yellow]未发现可处理的双目序列。[/yellow]")
        return

    t = make_table(
        None,
        ["序列", "状态", "标定 / 基线(m)", "分辨率 / 帧数(L/R)", "黑边", "时间戳 (倒退/跳帧)", "|Δy| / 正视差", "主要告警"],
    )

    for r in batch.rows:
        b = f"{r.baseline_m:.4f}" if r.baseline_m is not None else "-"
        bb = "是" if r.has_black_border else ("否" if r.has_black_border is False else "-")
        qa = (
            f"{r.epipolar_median_px:.2f}px / {r.positive_disparity_ratio * 100:.0f}%"
            if (r.epipolar_median_px is not None and r.positive_disparity_ratio is not None)
            else "-"
        )
        t.add_row(
            r.dataset_name,
            _badge(r.status),
            f"{r.calib_model} / {b}",
            f"{r.resolution} / {r.frames_left}/{r.frames_right}",
            bb,
            f"{r.ts_unit} ({r.ts_regressions}/{r.ts_jumps})",
            qa,
            r.findings_summary,
        )
    con.print(t)


def render_projection_result(result: ProjectionResult, console: Console | None = None) -> None:
    con = console or Console()
    if result.mode == "dataset":
        table = make_table(f"投影检查（{len(result.rows)} 条记录）", ["阶段", "状态统计"])
        table.add_row(
            "输入", ", ".join(f"{k}: {v}" for k, v in sorted(result.counts("input_status").items())) or "-"
        )
    else:
        table = make_table(f"投影检查（{len(result.rows)} 个点）", ["阶段", "状态统计"])
    for label, column in (
        ("原图", "raw_status"),
        ("校正后裁剪前", "rect_status"),
        ("裁剪后", "crop_status"),
        ("原图偏移", "raw_offset_status"),
        ("最终校正图偏移", "crop_offset_status"),
    ):
        counts = result.counts(column)
        table.add_row(label, ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "-")
    con.print(table)
    for note in result.notes:
        con.print(note, markup=False)
    con.print(f"输出目录: {result.output_dir}", markup=False)
