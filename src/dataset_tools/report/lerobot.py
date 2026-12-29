"""Rich terminal renderers for LeRobot inspect and convert reports."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dataset_tools.common.findings import Finding, Severity
from dataset_tools.convert.lerobot.schema import (
    BatchConvertReport,
    BatchLeRobotInspectReport,
    ConvertReport,
    LeRobotInspectReport,
)


def _badge(sev: Severity) -> str:
    if sev == Severity.PASS:
        return "[bold green]PASS[/bold green]"
    if sev == Severity.WARN:
        return "[bold yellow]WARN[/bold yellow]"
    return "[bold red]FAIL[/bold red]"


_RECURRING = {
    "FEATURE_DEAD_CHANNEL", "ACTION_FROZEN", "ACTION_IDLE", "ACTION_SATURATED", "ACTION_SPIKE",
    "SIGNAL_GLITCH", "SIGNAL_CLIPPED", "EPISODE_LOW_MOTION", "FEATURE_OUT_OF_RANGE",
    "FEATURE_DISCONTINUITY", "GRIPPER_CHATTER", "TRACKING_STALL",
    "VIDEO_BLACK", "VIDEO_FROZEN", "VIDEO_BLUR", "VIDEO_DECODE_ERROR", "VIDEO_TIMING_MISMATCH",
}


def _display_findings(findings: list[Finding], inspected: int) -> list[tuple[Finding, str]]:
    """Collapse recurring per-episode warnings for display only."""
    groups: dict[tuple, list[Finding]] = {}
    keys: list[tuple | None] = []
    for f in findings:
        d = f.detail
        key = None
        if (
            inspected >= 8 and f.severity == Severity.WARN and "episode_index" in d
            and f.code.removeprefix("VERIFY_") in _RECURRING
        ):
            key = (f.code, d.get("feature"), d.get("kind"), d.get("camera"))
            groups.setdefault(key, []).append(f)
        keys.append(key)
    counts = {k: len({m.detail["episode_index"] for m in ms}) for k, ms in groups.items()}
    rows: list[tuple[Finding, str]] = []
    for f, key in zip(findings, keys, strict=True):
        if key is None or counts[key] < max(8, inspected / 4):
            rows.append((f, f.message))
        elif f is groups[key][0]:
            rows.append((f, f"{counts[key]}/{inspected} 条 episode 出现同类问题，示例 {f.message}"))
    return rows


def render_inspect_report(report: LeRobotInspectReport, console: Console | None = None) -> None:
    con = console or Console()
    sample_desc = (
        f"全量 ({len(report.sampled_episode_indices)}/{report.total_episodes})"
        if report.checked_all_episodes
        else f"抽检 {len(report.sampled_episode_indices)}/{report.total_episodes} 条 "
        f"(episodes {report.sampled_episode_indices}，传 --all 执行全量检查)"
    )
    con.print(
        Panel(
            f"[bold]{report.dataset_name}[/bold]  |  版本: [cyan]{report.codebase_version}[/cyan]  |  "
            f"状态: {_badge(report.overall_status)}\n"
            f"路径: {report.dataset_path}\n"
            f"深度检查范围: {sample_desc}",
            title="LeRobot Dataset Inspect",
            border_style="cyan",
        )
    )

    t_meta = Table(title="1. 元数据概览", show_header=True, header_style="bold cyan")
    t_meta.add_column("项目")
    t_meta.add_column("值")
    t_meta.add_row("Codebase Version", report.codebase_version)
    t_meta.add_row("Robot Type / FPS", f"{report.robot_type or '-'} / {report.fps or '-'}")
    t_meta.add_row(
        "Episodes / Frames / Tasks",
        f"{report.total_episodes} / {report.total_frames} / {report.total_tasks}",
    )
    t_meta.add_row(
        "Chunks (chunks_size)",
        f"{report.total_chunks if report.total_chunks is not None else '-'} ({report.chunks_size})",
    )
    t_meta.add_row("Stats 覆盖", f"{report.stats_coverage_episodes} / {report.total_episodes} episodes")
    t_meta.add_row("视频特征", ", ".join(report.video_keys) if report.video_keys else "(无视频特征)")
    con.print(t_meta)

    if report.episode_details:
        t_ep = Table(title="2. Episode 抽检明细", show_header=True, header_style="bold cyan")
        t_ep.add_column("Episode", justify="right")
        t_ep.add_column("Length", justify="right")
        t_ep.add_column("Parquet 行数", justify="right")
        t_ep.add_column("时间戳单调")
        t_ep.add_column("视频帧数 / 编码 / 分辨率")
        t_ep.add_column("结果")
        for ep in report.episode_details:
            vid_parts = [
                f"{vk}: {ep.video_frames.get(vk, '-')}f "
                f"({ep.video_codecs.get(vk, '-')}, {ep.video_resolutions.get(vk, '-')})"
                for vk in report.video_keys
            ]
            mono = "是" if ep.timestamp_monotonic is True else ("否" if ep.timestamp_monotonic is False else "-")
            res = "[green]OK[/green]" if ep.ok else f"[red]{'; '.join(ep.issues[:2])}[/red]"
            t_ep.add_row(
                str(ep.episode_index),
                str(ep.expected_length),
                str(ep.parquet_rows) if ep.parquet_rows is not None else "-",
                mono,
                "\n".join(vid_parts) if vid_parts else "-",
                res,
            )
        con.print(t_ep)

    if report.findings:
        t_f = Table(title="3. 告警与诊断汇总", show_header=True, header_style="bold magenta")
        t_f.add_column("级别")
        t_f.add_column("类别")
        t_f.add_column("说明")
        for f, message in _display_findings(report.findings, len(report.sampled_episode_indices)):
            t_f.add_row(_badge(f.severity), f.category, message)
        con.print(t_f)
    else:
        con.print("[bold green]所有检查项均通过，未发现异常。[/bold green]")

    if report.not_checked:
        t_n = Table(title="4. 未执行的检查", show_header=True, header_style="bold")
        t_n.add_column("检查项")
        t_n.add_column("原因")
        for name, reason in report.not_checked.items():
            t_n.add_row(name, reason)
        con.print(t_n)


def render_batch_inspect_report(
    batch: BatchLeRobotInspectReport, console: Console | None = None
) -> None:
    con = console or Console()
    ds_scope = (
        f"全量 ({batch.inspected_datasets}/{batch.discovered_datasets})"
        if batch.checked_all_datasets
        else f"抽检 {batch.inspected_datasets}/{batch.discovered_datasets} 个数据集（传 --all 检查全部）"
    )
    con.print(
        Panel(
            f"批量扫描目录: [bold]{batch.root_path}[/bold]\n"
            f"检查范围: {ds_scope}\n"
            f"[green]PASS: {batch.pass_count}[/green]  "
            f"[yellow]WARN: {batch.warn_count}[/yellow]  "
            f"[red]FAIL: {batch.fail_count}[/red]",
            title="Batch LeRobot Inspect",
            border_style="cyan",
        )
    )

    t = Table(show_header=True, header_style="bold cyan")
    t.add_column("数据集")
    t.add_column("版本")
    t.add_column("状态")
    t.add_column("Episodes", justify="right")
    t.add_column("Frames", justify="right")
    t.add_column("视频数", justify="right")
    t.add_column("抽检 Ep", justify="right")
    t.add_column("主要告警")
    for r in batch.rows:
        t.add_row(
            r.dataset_name,
            r.codebase_version,
            _badge(r.status),
            str(r.total_episodes),
            str(r.total_frames),
            str(r.video_keys_count),
            str(r.sampled_episodes),
            r.findings_summary,
        )
    con.print(t)


def render_convert_report(report: ConvertReport, console: Console | None = None) -> None:
    con = console or Console()
    con.print(
        Panel(
            f"[bold]{report.dataset_name}[/bold]  |  "
            f"[cyan]{report.source_version} -> {report.target_version}[/cyan]  |  "
            f"状态: {_badge(report.overall_status)}  |  耗时: {report.elapsed_s:.2f}s\n"
            f"源目录: {report.source_path}\n"
            f"输出目录: {report.output_path or '(未发布)'}\n"
            f"发布状态: {'已发布' if report.published else '未发布'}\n"
            f"Episodes: {report.total_episodes}  |  Frames: {report.total_frames}  |  "
            f"Tasks: {report.total_tasks}  |  视频模式: {report.video_mode}",
            title="LeRobot Format Conversion",
            border_style="green" if report.overall_status == Severity.PASS else "yellow",
        )
    )

    if report.video_stats:
        t_v = Table(title="视频切分统计", show_header=True, header_style="bold cyan")
        t_v.add_column("Video Key")
        t_v.add_column("Episodes", justify="right")
        t_v.add_column("无损拷贝 (copy)", justify="right")
        t_v.add_column("帧精确重编码 (reencode)", justify="right")
        t_v.add_column("输出编码")
        for vs in report.video_stats:
            t_v.add_row(
                vs.video_key,
                str(vs.episodes_total),
                str(vs.episodes_copied),
                str(vs.episodes_reencoded),
                ", ".join(vs.output_codecs) or "-",
            )
        con.print(t_v)

    if report.verification is not None:
        v = report.verification
        scope = (
            f"全量 {v.total_episodes} 条"
            if v.checked_all_episodes
            else f"抽检 {len(v.sampled_episode_indices)}/{v.total_episodes} 条"
        )
        con.print(
            f"转换后自动校验 ({scope}): {_badge(v.overall_status)} "
            f"(stats 覆盖 {v.stats_coverage_episodes}/{v.total_episodes})"
        )

    if report.findings:
        t_f = Table(title="告警与诊断汇总", show_header=True, header_style="bold magenta")
        t_f.add_column("级别")
        t_f.add_column("类别")
        t_f.add_column("说明")
        inspected = len(report.verification.sampled_episode_indices) if report.verification else 0
        for f, message in _display_findings(report.findings, inspected):
            t_f.add_row(_badge(f.severity), f.category, message)
        con.print(t_f)
    else:
        con.print("[bold green]转换及校验全部通过。[/bold green]")


def render_batch_convert_report(
    batch: BatchConvertReport, console: Console | None = None
) -> None:
    con = console or Console()
    con.print(
        Panel(
            f"批量转换源目录: [bold]{batch.root_path}[/bold]\n"
            f"输出根目录: {batch.output_root or '(各数据集同级 <name>_<to_version>)'}\n"
            f"数据集总数: {batch.total_datasets}  |  "
            f"[green]PASS: {batch.pass_count}[/green]  "
            f"[yellow]WARN: {batch.warn_count}[/yellow]  "
            f"[red]FAIL: {batch.fail_count}[/red]",
            title="Batch LeRobot Conversion",
            border_style="cyan",
        )
    )

    t = Table(show_header=True, header_style="bold cyan")
    t.add_column("数据集")
    t.add_column("状态")
    t.add_column("Episodes", justify="right")
    t.add_column("Frames", justify="right")
    t.add_column("耗时 (s)", justify="right")
    t.add_column("输出路径")
    t.add_column("说明")
    for r in batch.rows:
        t.add_row(
            r.dataset_name,
            _badge(r.status),
            str(r.total_episodes),
            str(r.total_frames),
            f"{r.elapsed_s:.2f}",
            r.output_path,
            r.error or r.findings_summary,
        )
    con.print(t)
