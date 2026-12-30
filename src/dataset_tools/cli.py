"""Typer CLI entrypoint (`dtools`) with lazy command imports."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape

app = typer.Typer(
    name="dtools",
    help="Dataset_Tools CLI — 原始数据集基础内容检测、双目视觉体检、双目校正导出与 LeRobot 格式转换/校验工具集。",
    no_args_is_help=True,
)
lerobot_app = typer.Typer(
    name="lerobot",
    help="LeRobot 数据集格式转换（v2.1 <-> v3.0）与体检校验工具。",
    no_args_is_help=True,
)
stereo_app = typer.Typer(
    name="stereo",
    help="双目视频校正导出工具。",
    no_args_is_help=True,
)
app.add_typer(lerobot_app, name="lerobot")
app.add_typer(stereo_app, name="stereo")
console = Console()

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "inspect_raw_dataset": ("dataset_tools.basic", "inspect_raw_dataset"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(target[0]), target[1])
    globals()[name] = value
    return value


def _exit_if_fail(strict: bool, failed: bool) -> None:
    if strict and failed:
        raise typer.Exit(code=1)


@app.command("inspect")
def inspect_cmd(
    path: Annotated[Path, typer.Argument(exists=True, help="原始数据集目录或单个文件路径")],
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="展开完整列 Schema、嵌套键、标定矩阵数值与样本预览")] = False,
    depth: Annotated[int, typer.Option("--depth", "-d", min=1, max=10, help="目录树展开最大层级（默认 3）")] = 3,
    samples: Annotated[int, typer.Option("--samples", min=1, max=20, help="同构文件组抽样探测数量（默认 3：首/中/尾）")] = 3,
    include_hidden: Annotated[bool, typer.Option("--include-hidden", help="包含隐藏文件与目录（如 .git）")] = False,
) -> None:
    """第一阶段基础检测：快速扫描任意文件或目录，分类列举全部原始数据信息与参数。"""
    from dataset_tools.basic import RawInspectConfig, render_raw_inspect_report

    inspect_fn = globals().get("inspect_raw_dataset") or __getattr__("inspect_raw_dataset")
    cfg = RawInspectConfig(
        max_depth=depth, samples_per_group=samples, verbose=verbose,
        collect_details=verbose, include_hidden=include_hidden,
    )
    render_raw_inspect_report(inspect_fn(path, config=cfg), console=console, verbose=verbose)


@app.command("audit")
def audit_cmd(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="数据集目录（或 --batch 时的父目录）")],
    batch: Annotated[bool, typer.Option("--batch", "-b", help="批量扫描父目录下的所有双目序列子目录")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="报告输出目录（默认 ./audit_reports/<name>）")] = None,
    profile: Annotated[Path | None, typer.Option("--profile", "-p", exists=True, dir_okay=False, help="可选的 profile.yaml/json 预设文件")] = None,
    left: Annotated[Path | None, typer.Option("--left", help="手动指定左目视频路径")] = None,
    right: Annotated[Path | None, typer.Option("--right", help="手动指定右目视频路径")] = None,
    stereo: Annotated[Path | None, typer.Option("--stereo", help="手动指定拼接单视频路径（SBS/TB）")] = None,
    layout: Annotated[Literal["auto", "separate", "sbs", "tb"], typer.Option("--layout", help="双目视频封装布局：auto/separate/sbs/tb")] = "auto",
    calib: Annotated[Path | None, typer.Option("--calib", help="手动指定标定文件路径")] = None,
    timestamps: Annotated[Path | None, typer.Option("--timestamps", help="手动指定共享时间戳文件路径")] = None,
    left_timestamps: Annotated[Path | None, typer.Option("--left-timestamps", help="手动指定左目时间戳文件路径")] = None,
    right_timestamps: Annotated[Path | None, typer.Option("--right-timestamps", help="手动指定右目时间戳文件路径")] = None,
    extrinsics: Annotated[Literal["auto", "T_rl", "T_lr"], typer.Option("--extrinsics", help="外参变换方向约定：auto/T_rl/T_lr")] = "auto",
    translation_unit: Annotated[Literal["auto", "m", "mm"], typer.Option("--translation-unit", help="外参平移向量单位：auto/m/mm")] = "auto",
    frame: Annotated[int | None, typer.Option("--frame", help="手动指定可视化抽检帧号（0-based）")] = None,
    samples: Annotated[int, typer.Option("--samples", min=1, max=10, help="自动抽检可视化帧数量")] = 1,
    strict: Annotated[bool, typer.Option("--strict", help="若出现 FAIL 则返回非零退出码 1（适合 CI / 批量筛查）")] = False,
) -> None:
    """运行双目数据集体检（目录清单、标定、视频/黑边、时间戳、校正与肉眼辅助线）。"""
    from dataset_tools.analysis.stereo.config import AuditConfig, DatasetProfile
    from dataset_tools.analysis.stereo.pipeline import audit_batch, audit_dataset
    from dataset_tools.common.findings import Severity
    from dataset_tools.report.stereo.terminal import render_batch_terminal, render_terminal_report

    prof = DatasetProfile.from_file(profile) if profile else DatasetProfile()
    cfg = AuditConfig(
        profile=prof, left_video=left, right_video=right, stereo_video=stereo, stereo_layout=layout,
        calib_path=calib, timestamps_path=timestamps, left_timestamps_path=left_timestamps,
        right_timestamps_path=right_timestamps, extrinsics_convention=extrinsics,
        translation_unit=translation_unit, frame_index=frame, sample_count=samples,
        output_dir=output, thresholds=prof.thresholds,
    )
    if batch:
        batch_report = audit_batch(path, config=cfg, write_reports=True)
        render_batch_terminal(batch_report, console=console)
        _exit_if_fail(strict, batch_report.fail_count > 0 or batch_report.total_sequences == 0)
        return
    report = audit_dataset(path, config=cfg, write_reports=True)
    render_terminal_report(report, console=console)
    _exit_if_fail(strict, report.overall_status == Severity.FAIL)


@app.command("check-projection")
def check_projection_cmd(
    path: Annotated[Path, typer.Argument(exists=True, help="单帧原始左图或数据集目录")],
    calib: Annotated[Path | None, typer.Option("--calib", exists=True, dir_okay=False, help="双目标定文件（目录模式可自动发现）")] = None,
    points: Annotated[Path | None, typer.Option("--points", exists=True, dir_okay=False, help="3D 点表（图片模式 id,x,y,z；目录模式默认 projection_points.csv，含 frame_index）")] = None,
    raw_labels: Annotated[Path | None, typer.Option("--raw-labels", exists=True, dir_okay=False, help="原图标注表（目录模式可选默认 projection_raw_labels.csv）")] = None,
    rect_labels: Annotated[Path | None, typer.Option("--rect-labels", exists=True, dir_okay=False, help="最终校正图标注表（目录模式可选默认 projection_rect_labels.csv）")] = None,
    crop: Annotated[str | None, typer.Option("--crop", help="校正后裁剪 x0,y0,width,height（默认完整画布）")] = None,
    threshold: Annotated[float | None, typer.Option("--threshold", help="像素误差阈值，误差大于该值记为超差")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="输出目录（默认 ./audit_reports/<名称>_projection）")] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="覆盖本命令已有的输出文件")] = False,
    extrinsics: Annotated[Literal["auto", "T_rl", "T_lr"], typer.Option("--extrinsics", help="外参变换方向约定：auto/T_rl/T_lr")] = "auto",
) -> None:
    """将左相机坐标系下的 3D 点投影到原图和校正图，并与标注比较（支持单图或数据集目录）。"""
    import cv2

    from dataset_tools.analysis.stereo.config import AuditConfig
    from dataset_tools.analysis.stereo.projection import (
        check_dataset_projection,
        check_projection,
        parse_crop,
    )
    from dataset_tools.report.stereo.terminal import render_projection_result

    cfg = AuditConfig(extrinsics_convention=extrinsics)
    try:
        parsed_crop = parse_crop(crop) if crop is not None else None
        if path.is_dir():
            out = output or Path("audit_reports") / f"{path.resolve().name}_projection"
            result = check_dataset_projection(
                path, out,
                calib_path=calib, points_path=points,
                raw_labels=raw_labels, rect_labels=rect_labels,
                crop=parsed_crop, threshold=threshold,
                overwrite=overwrite, config=cfg,
            )
        else:
            if calib is None:
                raise typer.BadParameter("图片模式必须指定 --calib", param_hint="--calib")
            if points is None:
                raise typer.BadParameter("图片模式必须指定 --points", param_hint="--points")
            out = output or Path("audit_reports") / f"{path.stem}_projection"
            result = check_projection(
                path, calib, points, out,
                raw_labels=raw_labels, rect_labels=rect_labels,
                crop=parsed_crop, threshold=threshold,
                overwrite=overwrite, config=cfg,
            )
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        console.print(f"[bold red]投影检查失败:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    render_projection_result(result, console=console)


@lerobot_app.command("convert")
def lerobot_convert_cmd(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="LeRobot 数据集目录（或 --batch 时的父目录）")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="输出目录（单数据集默认同级 <name>_<to_version>，如 <name>_v3.0；批量模式为输出根目录）")] = None,
    from_version: Annotated[Literal["auto", "v2.1", "v3.0"], typer.Option("--from-version", help="源数据集版本（默认自动识别）")] = "auto",
    to_version: Annotated[Literal["auto", "v2.1", "v3.0"], typer.Option("--to-version", help="目标数据集版本（默认 auto：v3.0→v2.1，v2.1→v3.0）")] = "auto",
    video_mode: Annotated[Literal["auto", "copy", "reencode"], typer.Option("--video-mode", help="视频模式：auto（可无损则拷贝/拼接，否则帧精确重编码）/ copy / reencode")] = "auto",
    vcodec: Annotated[str, typer.Option("--vcodec", help="触发重编码时的视频编码器（默认 libx264，可选如 libsvtav1）")] = "libx264",
    workers: Annotated[int | None, typer.Option("--workers", "-w", min=1, help="视频处理并行线程数（默认 min(4, CPU核数)）")] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="若目标输出目录已存在则覆盖替换")] = False,
    batch: Annotated[bool, typer.Option("--batch", "-b", help="批量扫描并转换父目录下的所有 LeRobot 数据集")] = False,
    strict: Annotated[bool, typer.Option("--strict", help="stats 缺失、非法或无法聚合，以及 episode tasks 类型非法时直接失败；校验 FAIL 默认返回退出码 1")] = False,
    verify: Annotated[bool, typer.Option("--verify/--no-verify", help="转换完成后是否自动执行校验（默认开启）")] = True,
    sample_episodes: Annotated[int, typer.Option("--sample-episodes", min=1, help="转换后校验默认抽检的 episode 条数（默认 3）")] = 3,
    check_all: Annotated[bool, typer.Option("--all", help="转换后校验检查全部 episode（覆盖 --sample-episodes）")] = False,
) -> None:
    """将 LeRobot 数据集转换为目标版本（支持 v2.1 <-> v3.0）。"""
    from dataset_tools.common.findings import Severity
    from dataset_tools.convert.lerobot.pipeline import (
        convert_lerobot_batch,
        convert_lerobot_dataset,
    )
    from dataset_tools.convert.lerobot.schema import ConvertConfig, VideoSplitMode
    from dataset_tools.report.lerobot import render_batch_convert_report, render_convert_report

    cfg = ConvertConfig(
        from_version=from_version, to_version=to_version, video_mode=VideoSplitMode(video_mode),
        vcodec=vcodec, workers=workers, overwrite=overwrite, strict=strict,
        verify=verify, verify_sample_episodes=sample_episodes, verify_all=check_all,
    )
    try:
        if batch:
            batch_report = convert_lerobot_batch(path, output_root=output, config=cfg)
            render_batch_convert_report(batch_report, console=console)
            _exit_if_fail(True, any(r.error is not None for r in batch_report.rows) or batch_report.fail_count > 0)
            _exit_if_fail(strict, batch_report.total_datasets == 0)
            return
        report = convert_lerobot_dataset(path, output_dir=output, config=cfg)
    except Exception as exc:
        if isinstance(exc, typer.Exit):
            raise
        console.print(f"[bold red]转换失败:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    render_convert_report(report, console=console)
    _exit_if_fail(True, report.overall_status == Severity.FAIL)


@lerobot_app.command("inspect")
def lerobot_inspect_cmd(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="LeRobot 数据集目录（或 --batch 时的父目录）")],
    batch: Annotated[bool, typer.Option("--batch", "-b", help="批量扫描并检查父目录下的 LeRobot 数据集")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="可选：导出结构化 JSON 报告的路径")] = None,
    sample_episodes: Annotated[int, typer.Option("--sample-episodes", min=1, help="单个数据集深度校验抽检的 episode 条数（默认 3）")] = 3,
    sample_datasets: Annotated[int, typer.Option("--sample-datasets", min=1, help="批量模式下默认抽检的数据集数量（默认 3）")] = 3,
    check_all: Annotated[bool, typer.Option("--all", help="执行全量检查（检查全部 episode；批量模式下同时检查全部数据集）")] = False,
    strict: Annotated[bool, typer.Option("--strict", help="若出现 FAIL 则返回非零退出码 1")] = False,
    decode: Annotated[bool, typer.Option("--decode", help="抽样解码视频/图片，检查黑屏、冻帧、模糊、相机一致性与双目首帧对齐")] = False,
    profile: Annotated[Path | None, typer.Option("--profile", "-p", exists=True, dir_okay=False, help="可选的 YAML/JSON 检查配置（limits、gripper_dims、tracking_pairs）")] = None,
) -> None:
    """体检校验 LeRobot v2.1 / v3.0 数据集（默认抽检 3 条，传 --all 全量检查）。"""
    import yaml

    from dataset_tools.analysis.lerobot.inspect import inspect_lerobot_dataset
    from dataset_tools.analysis.lerobot.pipeline import inspect_lerobot_batch
    from dataset_tools.common.findings import Severity
    from dataset_tools.convert.lerobot.schema import InspectConfig, InspectProfile
    from dataset_tools.report.lerobot import render_batch_inspect_report, render_inspect_report

    try:
        checks = InspectProfile.from_file(profile) if profile else InspectProfile()
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--profile") from exc
    cfg = InspectConfig(
        sample_episodes=sample_episodes, check_all_episodes=check_all,
        sample_datasets=sample_datasets, check_all_datasets=check_all,
        decode_media=decode, profile=checks,
    )
    try:
        if batch:
            batch_report = inspect_lerobot_batch(path, config=cfg, output_json=output)
            render_batch_inspect_report(batch_report, console=console)
            _exit_if_fail(strict, batch_report.fail_count > 0 or batch_report.discovered_datasets == 0)
            return
        report = inspect_lerobot_dataset(path, config=cfg, output_json=output)
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]质检失败:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    render_inspect_report(report, console=console)
    _exit_if_fail(strict, report.overall_status == Severity.FAIL)


@stereo_app.command("rectify")
def stereo_rectify_cmd(
    path: Annotated[Path, typer.Argument(help="普通双目目录、拼接视频文件或 LeRobot 数据集目录")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="输出目录（默认源路径同级 <name>_rectified）")] = None,
    calib: Annotated[str | None, typer.Option("--calib", help="手动指定标定文件路径")] = None,
    left: Annotated[str | None, typer.Option("--left", help="手动指定左目视频路径（LeRobot 模式为视频特征名）")] = None,
    right: Annotated[str | None, typer.Option("--right", help="手动指定右目视频路径（LeRobot 模式为视频特征名）")] = None,
    stereo: Annotated[str | None, typer.Option("--stereo", help="手动指定拼接单视频路径（SBS/TB）")] = None,
    layout: Annotated[str, typer.Option("--layout", help="双目视频封装布局：auto/separate/sbs/tb")] = "auto",
    extrinsics: Annotated[str, typer.Option("--extrinsics", help="外参变换方向约定：auto/T_rl/T_lr")] = "auto",
    translation_unit: Annotated[str, typer.Option("--translation-unit", help="外参平移向量单位：auto/m/mm")] = "auto",
    alpha: Annotated[float, typer.Option("--alpha", help="立体校正视野参数，范围 [0, 1]（默认 0）")] = 0.0,
    crop_valid_roi: Annotated[bool, typer.Option("--crop-valid-roi/--no-crop-valid-roi", help="是否裁剪到左右目共同有效 ROI（默认关闭）")] = False,
    vcodec: Annotated[str, typer.Option("--vcodec", help="输出视频编码器（默认 libx264）")] = "libx264",
    pix_fmt: Annotated[str, typer.Option("--pix-fmt", help="输出像素格式（默认 yuv420p）")] = "yuv420p",
    crf: Annotated[int, typer.Option("--crf", help="x264/x265 质量参数，范围 [0, 51]（默认 18）")] = 18,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="若输出目录已存在则覆盖")] = False,
) -> None:
    """将双目视频校正为标准输出，不修改源数据。支持普通目录、SBS/TB 拼接视频与 LeRobot 数据集。"""
    import cv2

    from dataset_tools.analysis.stereo.rectify_export import rectify_stereo, render_rectify_report

    try:
        report = rectify_stereo(
            path,
            output,
            calib_path=calib,
            left_video=left,
            right_video=right,
            stereo_video=stereo,
            layout=layout,
            extrinsics_convention=extrinsics,
            translation_unit=translation_unit,
            alpha=alpha,
            crop_valid_roi=crop_valid_roi,
            vcodec=vcodec,
            pix_fmt=pix_fmt,
            crf=crf,
            overwrite=overwrite,
        )
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        console.print(f"[bold red]双目校正失败:[/bold red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    render_rectify_report(report, console=console)


@app.command("version")
def version_cmd() -> None:
    """打印版本信息。"""
    from dataset_tools import __version__

    console.print(f"dataset-tools {__version__}")


if __name__ == "__main__":
    app()
