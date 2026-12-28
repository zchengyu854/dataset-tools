"""Typer CLI entrypoint (`dtools`) for stereo dataset auditing."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console

from dataset_tools.config import AuditConfig, DatasetProfile
from dataset_tools.models import Severity
from dataset_tools.pipeline import audit_batch, audit_dataset
from dataset_tools.reporting.terminal import render_batch_terminal, render_terminal_report

app = typer.Typer(
    name="dtools",
    help="Dataset_Tools CLI — 双目视频与多模态数据集体检和清洗工具集。",
    no_args_is_help=True,
)
console = Console()


@app.command("audit")
def audit_cmd(
    path: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="数据集目录（或 --batch 时的父目录）"),
    ],
    batch: Annotated[
        bool,
        typer.Option("--batch", "-b", help="批量扫描父目录下的所有双目序列子目录"),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="报告输出目录（默认 ./audit_reports/<name>）"),
    ] = None,
    profile: Annotated[
        Path | None,
        typer.Option("--profile", "-p", exists=True, dir_okay=False, help="可选的 profile.yaml/json 预设文件"),
    ] = None,
    left: Annotated[Path | None, typer.Option("--left", help="手动指定左目视频路径")] = None,
    right: Annotated[Path | None, typer.Option("--right", help="手动指定右目视频路径")] = None,
    stereo: Annotated[Path | None, typer.Option("--stereo", help="手动指定拼接单视频路径（SBS/TB）")] = None,
    layout: Annotated[
        Literal["auto", "separate", "sbs", "tb"],
        typer.Option("--layout", help="双目视频封装布局"),
    ] = "auto",
    calib: Annotated[Path | None, typer.Option("--calib", help="手动指定标定文件路径")] = None,
    timestamps: Annotated[Path | None, typer.Option("--timestamps", help="手动指定共享时间戳文件路径")] = None,
    left_timestamps: Annotated[Path | None, typer.Option("--left-timestamps", help="手动指定左目时间戳文件路径")] = None,
    right_timestamps: Annotated[Path | None, typer.Option("--right-timestamps", help="手动指定右目时间戳文件路径")] = None,
    extrinsics: Annotated[
        Literal["auto", "T_rl", "T_lr"],
        typer.Option("--extrinsics", help="外参变换方向约定"),
    ] = "auto",
    translation_unit: Annotated[
        Literal["auto", "m", "mm"],
        typer.Option("--translation-unit", help="外参平移向量单位"),
    ] = "auto",
    frame: Annotated[int | None, typer.Option("--frame", help="手动指定可视化抽检帧号（0-based）")] = None,
    samples: Annotated[int, typer.Option("--samples", min=1, max=10, help="自动抽检可视化帧数量")] = 1,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="若出现 FAIL 则返回非零退出码 1（适合 CI / 批量筛查）"),
    ] = False,
) -> None:
    """运行双目数据集体检（目录清单、标定、视频/黑边、时间戳、校正与肉眼辅助线）。"""
    prof = DatasetProfile.from_file(profile) if profile else DatasetProfile()
    cfg = AuditConfig(
        profile=prof,
        left_video=left,
        right_video=right,
        stereo_video=stereo,
        stereo_layout=layout,
        calib_path=calib,
        timestamps_path=timestamps,
        left_timestamps_path=left_timestamps,
        right_timestamps_path=right_timestamps,
        extrinsics_convention=extrinsics,
        translation_unit=translation_unit,
        frame_index=frame,
        sample_count=samples,
        output_dir=output,
        thresholds=prof.thresholds,
    )

    if batch:
        batch_report = audit_batch(path, config=cfg, write_reports=True)
        render_batch_terminal(batch_report, console=console)
        if strict and batch_report.fail_count > 0:
            raise typer.Exit(code=1)
        return

    report = audit_dataset(path, config=cfg, write_reports=True)
    render_terminal_report(report, console=console)
    if strict and report.overall_status == Severity.FAIL:
        raise typer.Exit(code=1)


@app.command("version")
def version_cmd() -> None:
    """打印版本信息。"""
    from dataset_tools import __version__

    console.print(f"dataset-tools {__version__}")


if __name__ == "__main__":
    app()
