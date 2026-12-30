"""Rich terminal renderers for LeRobot inspect and convert reports."""

from __future__ import annotations

import math
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from dataset_tools.common.findings import Finding, Severity
from dataset_tools.convert.lerobot.schema import (
    BatchConvertReport,
    BatchLeRobotInspectReport,
    ConvertReport,
    LeRobotInspectReport,
)
from dataset_tools.report._common import make_table
from dataset_tools.report._common import severity_badge as _badge

_RECURRING = {
    "FEATURE_DEAD_CHANNEL", "ACTION_FROZEN", "ACTION_IDLE", "ACTION_SATURATED", "ACTION_SPIKE",
    "SIGNAL_GLITCH", "SIGNAL_CLIPPED", "SIGNAL_NEAR_FROZEN", "SIGNAL_ALL_ZERO",
    "EPISODE_LOW_MOTION", "FEATURE_OUT_OF_RANGE",
    "FEATURE_DISCONTINUITY", "GRIPPER_CHATTER", "TRACKING_STALL",
    "VIDEO_BLACK", "VIDEO_FROZEN", "VIDEO_BLUR", "VIDEO_DECODE_ERROR", "VIDEO_TIMING_MISMATCH",
    "VIDEO_REAL_FPS_MISMATCH", "VIDEO_REAL_FRAME_COUNT_MISMATCH", "VIDEO_REAL_FPS_UNREADABLE",
    "TRAJECTORY_FRAME_MISSING", "TRAJECTORY_TIMESTAMP_GAP", "TRAJECTORY_COORD_OUT_OF_BOUNDS",
    "TRAJECTORY_UNREADABLE",
    "AUDIO_WAV_TRUNCATED", "AUDIO_WAV_CORRUPT", "AUDIO_UNREADABLE", "AUDIO_VIDEO_DURATION_MISMATCH",
    "LEROBOT_STEREO_BOUNDARY_MISMATCH", "LEROBOT_STEREO_ALIGNMENT", "LEROBOT_STEREO_FRAME_TOO_SMALL",
}
_ROW_CAP = 8
_ALIGN_VERDICT = {
    "pass": "通过",
    "insufficient": "匹配不足待定",
    "warn": "错位告警",
    "fail": "错位告警",
}


def _esc(value: Any) -> str:
    return escape("" if value is None else str(value))


def _fmt_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _esc(value)
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}g}"


def _capped(rows: list[Any], cap: int = _ROW_CAP) -> tuple[list[Any], int]:
    if len(rows) <= cap:
        return rows, 0
    return rows[:cap], len(rows) - cap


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


def _render_integrity(report: LeRobotInspectReport, con: Console) -> None:
    summary = report.integrity
    if not isinstance(summary, dict):
        return
    videos = summary.get("videos") if isinstance(summary.get("videos"), list) else []
    traj_checked = summary.get("trajectories_checked") or []
    traj_features = summary.get("trajectory_features") or []
    audio_files = summary.get("audio_files") if isinstance(summary.get("audio_files"), list) else []
    has_traj = bool(traj_checked) or bool(traj_features)
    has_audio = bool(summary.get("audio_files_checked")) or bool(audio_files)
    if not videos and not has_traj and not has_audio:
        return

    if videos:
        right = {"justify": "right"}
        table = make_table(
            "视频真实帧率",
            [("Episode", right), "相机", ("实际 FPS", right), ("声明 FPS", right), ("帧数", right)],
        )
        shown, extra = _capped(videos)
        for item in shown:
            if not isinstance(item, dict):
                continue
            table.add_row(
                _esc(item.get("episode_index", "-")),
                _esc(item.get("camera", "-")),
                _fmt_num(item.get("actual_fps"), 5),
                _fmt_num(item.get("declared_fps"), 5),
                _esc(item.get("frame_count", "-")),
            )
        con.print(table)
        if extra:
            con.print(f"[dim]另有 {extra} 条视频真实帧率记录未展开[/dim]")

    if has_traj:
        features = ", ".join(_esc(name) for name in traj_features[:8]) or "-"
        checked_n = len(traj_checked) if isinstance(traj_checked, list) else traj_checked
        con.print(f"辅助轨迹: {features}（已检查 {checked_n}）")

    if has_audio:
        table = make_table("音频", ["路径", "时长 (s)", "状态"])
        shown, extra = _capped(audio_files)
        for item in shown:
            if not isinstance(item, dict):
                continue
            if item.get("corrupt") or item.get("ok") is False:
                status = "损坏"
            elif item.get("truncated"):
                status = "截断"
            else:
                status = "可读"
            table.add_row(
                _esc(item.get("path", "-")),
                _fmt_num(item.get("duration_s"), 4),
                status,
            )
        con.print(table)
        if extra:
            con.print(f"[dim]另有 {extra} 个音频文件未展开[/dim]")


def _render_stereo(report: LeRobotInspectReport, con: Console) -> None:
    summary = report.stereo
    if not isinstance(summary, dict):
        return
    pairs = summary.get("pairs") if isinstance(summary.get("pairs"), list) else []
    pair_txt = ", ".join(
        f"{_esc(p.get('left'))} / {_esc(p.get('right'))}"
        for p in pairs if isinstance(p, dict)
    ) or "-"
    calib = summary.get("calibration") if isinstance(summary.get("calibration"), dict) else None
    if calib is None:
        calib_txt = "未找到"
    else:
        valid = "有效" if calib.get("valid") else "无效"
        path = _esc(calib.get("path") or "-")
        model = _esc(calib.get("camera_model") or "-")
        calib_txt = f"{valid}  {path}  ({model})"

    table = make_table("双目一致性", ["项目", "值"])
    table.add_row("配对", pair_txt)
    table.add_row("标定", calib_txt)

    boundary = summary.get("boundary") if isinstance(summary.get("boundary"), list) else []
    shown, extra = _capped(boundary)
    if shown:
        bits = []
        for item in shown:
            if not isinstance(item, dict):
                continue
            bits.append(
                f"ep{_esc(item.get('episode_index', '-'))} "
                f"首帧 {_fmt_num(item.get('first_diff_frames'), 4)} / "
                f"末帧 {_fmt_num(item.get('last_diff_frames'), 4)} 帧"
            )
        more = f"；另有 {extra} 条" if extra else ""
        table.add_row("边界差", "；".join(bits) + more)
    else:
        table.add_row("边界差", "-")

    decode_on = bool(summary.get("decode_media"))
    alignment = summary.get("alignment") if isinstance(summary.get("alignment"), list) else []
    if not decode_on:
        table.add_row("首帧对齐", "未解码画面；传入 --decode 可检查首帧对齐")
    elif not alignment:
        table.add_row("首帧对齐", "无对齐结果")
    else:
        shown_al, extra_al = _capped(alignment)
        bits = []
        for item in shown_al:
            if not isinstance(item, dict):
                continue
            verdict = _ALIGN_VERDICT.get(str(item.get("verdict") or ""), _esc(item.get("verdict") or "-"))
            coverage = item.get("grid_coverage")
            cover_txt = f"{coverage}/12" if coverage is not None else "-/12"
            bits.append(
                f"ep{_esc(item.get('episode_index', '-'))} "
                f"覆盖 {cover_txt}  P95 {_fmt_num(item.get('p95_dy'), 4)} px  {verdict}"
            )
        more = f"；另有 {extra_al} 条" if extra_al else ""
        table.add_row("首帧对齐", "；".join(bits) + more)
    con.print(table)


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
            f"[bold]{_esc(report.dataset_name)}[/bold]  |  版本: [cyan]{_esc(report.codebase_version)}[/cyan]  |  "
            f"状态: {_badge(report.overall_status)}\n"
            f"路径: {_esc(report.dataset_path)}\n"
            f"深度检查范围: {sample_desc}",
            title="LeRobot Dataset Inspect",
            border_style="cyan",
        )
    )

    t_meta = make_table("1. 元数据概览", ["项目", "值"])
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
    t_meta.add_row(
        "视频特征",
        ", ".join(_esc(k) for k in report.video_keys) if report.video_keys else "(无视频特征)",
    )
    con.print(t_meta)

    if report.episode_details:
        right = {"justify": "right"}
        t_ep = make_table(
            "2. Episode 抽检明细",
            [("Episode", right), ("Length", right), ("Parquet 行数", right), "时间戳单调", "视频帧数 / 编码 / 分辨率", "结果"],
        )
        for ep in report.episode_details:
            vid_parts = [
                f"{_esc(vk)}: {ep.video_frames.get(vk, '-')}f "
                f"({_esc(ep.video_codecs.get(vk, '-'))}, {_esc(ep.video_resolutions.get(vk, '-'))})"
                for vk in report.video_keys
            ]
            mono = "是" if ep.timestamp_monotonic is True else ("否" if ep.timestamp_monotonic is False else "-")
            res = "[green]OK[/green]" if ep.ok else f"[red]{_esc('; '.join(ep.issues[:2]))}[/red]"
            t_ep.add_row(
                str(ep.episode_index),
                str(ep.expected_length),
                str(ep.parquet_rows) if ep.parquet_rows is not None else "-",
                mono,
                "\n".join(vid_parts) if vid_parts else "-",
                res,
            )
        con.print(t_ep)

    _render_integrity(report, con)
    _render_stereo(report, con)

    if report.findings:
        t_f = make_table("3. 告警与诊断汇总", ["级别", "类别", "说明"], header_style="bold magenta")
        for f, message in _display_findings(report.findings, len(report.sampled_episode_indices)):
            t_f.add_row(_badge(f.severity), _esc(f.category), _esc(message))
        con.print(t_f)
    else:
        con.print("[bold green]所有检查项均通过，未发现异常。[/bold green]")

    if report.not_checked:
        t_n = make_table("4. 未执行的检查", ["检查项", "原因"], header_style="bold")
        for name, reason in report.not_checked.items():
            t_n.add_row(_esc(name), _esc(reason))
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

    if batch.discovered_datasets == 0:
        con.print("[yellow]未发现可处理的 LeRobot 数据集。[/yellow]")
        return

    right = {"justify": "right"}
    t = make_table(
        None,
        ["数据集", "版本", "状态", ("Episodes", right), ("Frames", right), ("视频数", right), ("抽检 Ep", right), "主要告警"],
    )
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
        right = {"justify": "right"}
        t_v = make_table(
            "视频切分统计",
            ["Video Key", ("Episodes", right), ("无损拷贝 (copy)", right), ("帧精确重编码 (reencode)", right), "输出编码"],
        )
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
        t_f = make_table("告警与诊断汇总", ["级别", "类别", "说明"], header_style="bold magenta")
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

    if batch.total_datasets == 0:
        con.print("[yellow]未发现可处理的 LeRobot 数据集。[/yellow]")
        return

    right = {"justify": "right"}
    t = make_table(
        None,
        ["数据集", "状态", ("Episodes", right), ("Frames", right), ("耗时 (s)", right), "输出路径", "说明"],
    )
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
