"""Rich terminal renderer for Stage 1 raw dataset content inspection."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from dataset_tools.inspect.models import (
    DirectoryNode,
    RawDatasetInspectReport,
)
from dataset_tools.reporting.terminal import format_bytes


def _format_bitrate(bps: int | None) -> str:
    if not bps:
        return "-"
    if bps >= 1_000_000:
        return f"{bps / 1_000_000:.2f} Mbps"
    if bps >= 1_000:
        return f"{bps / 1_000:.0f} kbps"
    return f"{bps} bps"


def _add_dir_branch(tree_node: Tree, dir_node: DirectoryNode) -> None:
    ext_str = (
        f"  [dim]({escape(', '.join(dir_node.top_extensions))})[/dim]"
        if dir_node.top_extensions
        else ""
    )
    label = (
        f"[bold]{escape(dir_node.name)}/[/bold]  "
        f"[cyan]{dir_node.total_file_count} 文件[/cyan] · {format_bytes(dir_node.total_bytes)}"
        f"{ext_str}"
    )
    branch = tree_node.add(label)
    for child in dir_node.children:
        _add_dir_branch(branch, child)
    if dir_node.truncated_children > 0:
        branch.add(
            f"[dim]... 另有 {dir_node.truncated_children} 个更深子目录（可用 --depth 展开）[/dim]"
        )


def _group_label(directory: str, extension: str, file_count: int, sampled_first: str | None) -> str:
    if file_count == 1 and sampled_first:
        return sampled_first
    prefix = "" if directory == "." else f"{directory}/"
    return f"{prefix}*{extension}"


def render_raw_inspect_report(
    report: RawDatasetInspectReport,
    console: Console | None = None,
    *,
    verbose: bool = False,
) -> None:
    """Render structured Stage 1 raw dataset content report to the terminal with Rich."""
    con = console or Console()
    shape = report.dataset_shape

    # 1. Header Overview Panel
    hidden_note = ""
    if report.skipped_hidden_files or report.skipped_hidden_dirs:
        hidden_note = (
            f"\n隐藏项已跳过: {report.skipped_hidden_dirs} 目录 / "
            f"{report.skipped_hidden_files} 文件（传 --include-hidden 包含）"
        )
    evidence_str = (
        f"\n识别依据: {escape('；'.join(shape.evidence))}" if shape.evidence else ""
    )
    kind_label = "单文件" if report.input_kind == "file" else "目录"

    con.print(
        Panel(
            f"[bold]{escape(report.target_name)}[/bold]  |  形态: [bold cyan]{escape(shape.dataset_type)}[/bold cyan]\n"
            f"路径 ({kind_label}): {escape(report.target_path)}\n"
            f"规模: [bold]{report.total_files}[/bold] 文件 · {report.total_dirs} 子目录 · "
            f"[bold]{format_bytes(report.total_bytes)}[/bold]  |  耗时: {report.elapsed_s:.3f}s"
            f"{evidence_str}{hidden_note}",
            title="Raw Dataset Basic Inspection (Stage 1)",
            border_style="cyan",
        )
    )

    # 2. Directory Tree (for directory inputs with subdirectories or files)
    if report.directory_tree is not None and (
        report.directory_tree.children or report.directory_tree.truncated_children > 0
    ):
        root_node = report.directory_tree
        ext_str = (
            f"  [dim]({escape(', '.join(root_node.top_extensions))})[/dim]"
            if root_node.top_extensions
            else ""
        )
        tree = Tree(
            f"[bold cyan]{escape(root_node.name)}/[/bold cyan]  "
            f"直属 {root_node.direct_file_count} / 总计 {root_node.total_file_count} 文件 · "
            f"{format_bytes(root_node.total_bytes)}{ext_str}"
        )
        for child in root_node.children:
            _add_dir_branch(tree, child)
        if root_node.truncated_children > 0:
            tree.add(
                f"[dim]... 另有 {root_node.truncated_children} 个更深子目录（可用 --depth 展开）[/dim]"
            )
        con.print(tree)

    # 3. Content Category Summary Table
    if report.categories:
        t_cat = Table(title="内容分类汇总", show_header=True, header_style="bold cyan")
        t_cat.add_column("内容类别")
        t_cat.add_column("文件数", justify="right")
        t_cat.add_column("体积占比", justify="right")
        t_cat.add_column("总大小", justify="right")
        t_cat.add_column("包含扩展名", overflow="fold")
        for c in report.categories:
            pct = (c.total_bytes / report.total_bytes * 100.0) if report.total_bytes > 0 else 0.0
            t_cat.add_row(
                escape(c.label),
                str(c.file_count),
                f"{pct:.1f}%",
                format_bytes(c.total_bytes),
                escape(", ".join(c.extensions)),
            )
        con.print(t_cat)

    # 4. LeRobot Dedicated Metadata & Full Features Schema (when detected)
    if shape.lerobot_summary is not None:
        lr = shape.lerobot_summary
        t_lr = Table(
            title=f"LeRobot 元数据与全部特征 Schema ({escape(lr.info_path)})",
            show_header=True,
            header_style="bold green",
        )
        t_lr.add_column("特征名 / 属性", overflow="fold")
        t_lr.add_column("dtype")
        t_lr.add_column("shape")
        t_lr.add_column("维度语义 (names) / 视频元信息", overflow="fold")
        t_lr.add_row(
            "[bold]全局信息[/bold]",
            escape(lr.codebase_version),
            f"fps={lr.fps or '-'}",
            escape(
                f"robot={lr.robot_type or '-'} | episodes={lr.total_episodes} | "
                f"frames={lr.total_frames} | tasks={lr.total_tasks} | "
                f"chunks={lr.total_chunks} (size={lr.chunks_size})"
            ),
        )
        if lr.features:
            t_lr.add_section()
        for ft in lr.features:
            extra_parts: list[str] = []
            if ft.names:
                shown = ft.names if verbose else ft.names[:8]
                suffix = f" ... (+{len(ft.names) - 8})" if (not verbose and len(ft.names) > 8) else ""
                extra_parts.append(f"names=[{', '.join(shown)}{suffix}]")
            if ft.video_info:
                v_items = [f"{k}={v}" for k, v in ft.video_info.items()]
                extra_parts.append(", ".join(v_items[:6] if not verbose else v_items))
            t_lr.add_row(
                escape(ft.name),
                escape(ft.dtype),
                escape(str(ft.shape)) if ft.shape else "-",
                escape(" | ".join(extra_parts)) if extra_parts else "-",
            )
        con.print(t_lr)

    # 5. Calibration Files
    if report.calibrations:
        t_cal = Table(title="相机标定参数 (Calibration)", show_header=True, header_style="bold cyan")
        t_cal.add_column("文件", overflow="fold")
        t_cal.add_column("格式 / 模型")
        t_cal.add_column("分辨率 / 参数数")
        t_cal.add_column("基线 / 外参约定")
        t_cal.add_column("OpenCV 可校正")
        for cal in report.calibrations:
            res_parts: list[str] = []
            if cal.left:
                res_parts.append(
                    f"L:{cal.left.width}x{cal.left.height}({cal.left.intrinsics_param_count}+{cal.left.distortion_param_count})"
                )
            if cal.right:
                res_parts.append(
                    f"R:{cal.right.width}x{cal.right.height}({cal.right.intrinsics_param_count}+{cal.right.distortion_param_count})"
                )
            base_str = (
                f"{cal.baseline_m:.5f} m ({cal.translation_unit}, {cal.extrinsics_convention})"
                if cal.baseline_m is not None
                else f"- ({cal.extrinsics_convention})"
            )
            rect_str = f"是 ({cal.rectify_backend})" if cal.rectifiable else "否"
            t_cal.add_row(
                escape(cal.relative_path),
                escape(f"{cal.format_detected}\n{cal.camera_model}/{cal.distortion_model}"),
                escape("\n".join(res_parts) or "-"),
                escape(base_str),
                escape(rect_str),
            )
        con.print(t_cal)
        if verbose:
            for cal in report.calibrations:
                con.print(f"  [bold]{escape(cal.relative_path)}[/bold]")
                for side_name, cam in (("left", cal.left), ("right", cal.right)):
                    if cam is None:
                        continue
                    extra = f" extra={cam.extra_params}" if cam.extra_params else ""
                    con.print(
                        f"    {side_name} ({cam.name}): fx={cam.fx}, fy={cam.fy}, cx={cam.cx}, cy={cam.cy} | "
                        f"D={cam.D}{extra}",
                        markup=False,
                    )
                if cal.t is not None:
                    con.print(
                        f"    t ({cal.extrinsics_convention}, {cal.translation_unit}): {cal.t}",
                        markup=False,
                    )
                if cal.R is not None:
                    con.print(f"    R: {cal.R}", markup=False)

    # 6. Videos
    if report.video_groups:
        t_vid = Table(title="视频流信息 (Video)", show_header=True, header_style="bold cyan")
        t_vid.add_column("目录 / 文件", overflow="fold")
        t_vid.add_column("数量 / 体积", justify="right")
        t_vid.add_column("分辨率")
        t_vid.add_column("编码 / 像素")
        t_vid.add_column("FPS / 帧数 / 时长")
        t_vid.add_column("码率 / 音轨")
        t_vid.add_column("一致性")
        for g in report.video_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = escape(
                _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            )
            if first is None:
                t_vid.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "-", "-", "[red]读取失败[/red]")
                continue
            fc_str = (
                f"{first.frame_count}f"
                if first.frame_count is not None and first.frame_count_source == "header"
                else (f"~{first.frame_count}f" if first.frame_count is not None else "-")
            )
            fps_str = f"{first.avg_fps}fps" if first.avg_fps is not None else "-"
            dur_str = f"{first.duration_s}s" if first.duration_s is not None else "-"
            audio_str = (
                ", ".join(f"{a.codec}({a.sample_rate or '-'}Hz/{a.channels or '-'}ch)" for a in first.audio_streams)
                if first.audio_streams
                else "无音轨"
            )
            cons = f"[yellow]{escape('; '.join(g.inconsistencies))}[/yellow]" if g.inconsistencies else "一致"
            t_vid.add_row(
                lbl,
                f"{g.file_count} / {format_bytes(g.total_bytes)}",
                f"{first.width}x{first.height}",
                escape(f"{first.codec} / {first.pixel_format}"),
                escape(f"{fps_str} / {fc_str} / {dur_str}"),
                escape(f"{_format_bitrate(first.bit_rate)} · {audio_str}"),
                cons,
            )
        con.print(t_vid)
        if verbose:
            for g in report.video_groups:
                for v in g.sampled:
                    cs = f" color={v.color_space}/{v.color_range}" if (v.color_space or v.color_range) else ""
                    con.print(
                        f"  [dim]video[/dim] {escape(v.relative_path)}: "
                        + escape(
                            f"container={v.container_format}, {v.width}x{v.height}, "
                            f"{v.codec}/{v.pixel_format}, fps={v.avg_fps}, "
                            f"frames={v.frame_count} ({v.frame_count_source}), dur={v.duration_s}s, "
                            f"streams(v={v.video_stream_count},a={len(v.audio_streams)},s={v.subtitle_stream_count}){cs}"
                        )
                    )

    # 7. Images & Depth Maps
    if report.image_groups:
        t_img = Table(title="图像 / 深度图信息 (Image/Depth)", show_header=True, header_style="bold cyan")
        t_img.add_column("目录 / 文件", overflow="fold")
        t_img.add_column("数量 / 体积", justify="right")
        t_img.add_column("格式 / 尺寸")
        t_img.add_column("模式 / 通道 / 位深")
        t_img.add_column("深度图 / 附加信息", overflow="fold")
        t_img.add_column("一致性")
        for g in report.image_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = escape(
                _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            )
            if first is None:
                t_img.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "-", "[red]读取失败[/red]")
                continue
            extra_parts: list[str] = []
            if first.is_depth_suspected:
                nz = f"非零 {first.depth_nonzero_ratio * 100:.1f}%" if first.depth_nonzero_ratio is not None else ""
                range_txt = escape(
                    f"({first.depth_dtype or first.mode}) [{first.depth_min}..{first.depth_max}] {nz}".strip()
                )
                extra_parts.append(f"[magenta]深度图[/magenta] {range_txt}")
            if first.exif_keys:
                extra_parts.append(f"EXIF({len(first.exif_keys)})")
            if first.info_keys:
                extra_parts.append(escape(f"info:{','.join(first.info_keys[:3])}"))
            cons = f"[yellow]{escape('; '.join(g.inconsistencies))}[/yellow]" if g.inconsistencies else "一致"
            t_img.add_row(
                lbl,
                f"{g.file_count} / {format_bytes(g.total_bytes)}",
                escape(f"{first.format} · {first.width}x{first.height}"),
                escape(f"{first.mode} / {first.channels}ch / {first.bit_depth or '-'}bit"),
                " | ".join(extra_parts) if extra_parts else "-",
                cons,
            )
        con.print(t_img)
        if verbose:
            for g in report.image_groups:
                for im in g.sampled:
                    meta_bits = []
                    if im.exif_keys:
                        meta_bits.append(f"exif={im.exif_keys}")
                    if im.info_keys:
                        meta_bits.append(f"info={im.info_keys}")
                    meta_str = f" | {'; '.join(meta_bits)}" if meta_bits else ""
                    con.print(
                        f"  [dim]image[/dim] {escape(im.relative_path)}: "
                        + escape(
                            f"{im.format} {im.width}x{im.height} mode={im.mode} "
                            f"ch={im.channels} bit={im.bit_depth}{meta_str}"
                        )
                    )

    # 8. Tabular Files
    if report.tabular_groups:
        t_tab = Table(title="表格 / 列式数据信息 (Tabular)", show_header=True, header_style="bold cyan")
        t_tab.add_column("目录 / 文件", overflow="fold")
        t_tab.add_column("格式 / 数量 / 体积")
        t_tab.add_column("行数 / 列数")
        t_tab.add_column("列 Schema 摘要", overflow="fold")
        t_tab.add_column("一致性")
        for g in report.tabular_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = escape(
                _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            )
            if first is None:
                t_tab.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "[red]读取失败[/red]")
                continue
            rc_str = (
                f"~{first.row_count}" if first.row_count_estimated else str(first.row_count)
            ) if first.row_count is not None else "-"
            extra_fmt = f" ({first.compression})" if first.compression else (
                f" ({len(first.sheets)} sheets)" if first.sheets else ""
            )
            cols_preview = ", ".join(f"{c.name}:{c.dtype}" for c in first.columns[:6])
            if len(first.columns) > 6:
                cols_preview += f" ... (+{len(first.columns) - 6} 列)"
            cons = f"[yellow]{escape('; '.join(g.inconsistencies))}[/yellow]" if g.inconsistencies else "一致"
            t_tab.add_row(
                lbl,
                escape(f"{first.format}{extra_fmt}\n{g.file_count} 文件 · {format_bytes(g.total_bytes)}"),
                f"{rc_str} 行 × {first.column_count} 列",
                escape(cols_preview) if cols_preview else "-",
                cons,
            )
        con.print(t_tab)
        if verbose:
            for g in report.tabular_groups:
                for tb in g.sampled:
                    con.print(
                        f"  [bold]{escape(tb.relative_path)}[/bold] ({escape(tb.format)}, {tb.column_count} 列):"
                    )
                    if tb.columns:
                        col_lines = ", ".join(f"{c.name} ({c.dtype})" for c in tb.columns)
                        con.print(f"    列定义: {col_lines}", markup=False)
                    if tb.schema_metadata_keys:
                        con.print(
                            f"    Schema Metadata Keys: {', '.join(tb.schema_metadata_keys)}",
                            markup=False,
                        )
                    if tb.sheets:
                        for sh in tb.sheets:
                            con.print(
                                f"    Sheet '{sh.name}': {sh.rows}x{sh.cols}, 表头={sh.columns}",
                                markup=False,
                            )
                    if tb.sample_rows:
                        con.print("    前几行样本:", markup=False)
                        for i, r in enumerate(tb.sample_rows, 1):
                            con.print(f"      [{i}] {r}", markup=False)

    # 9. Structured Data / Config
    if report.structured_groups:
        t_str = Table(
            title="结构化配置 / 数据 (JSON / JSONL / YAML / XML)",
            show_header=True,
            header_style="bold cyan",
        )
        t_str.add_column("目录 / 文件", overflow="fold")
        t_str.add_column("格式 / 数量 / 体积")
        t_str.add_column("根结构 / 条目数")
        t_str.add_column("顶层键 / 子标签", overflow="fold")
        t_str.add_column("一致性")
        for g in report.structured_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = escape(
                _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            )
            if first is None:
                t_str.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "[red]读取失败[/red]")
                continue
            rc = ""
            if first.record_count is not None:
                prefix = "~" if first.record_count_estimated else ""
                rc = f" · {prefix}{first.record_count} 条"
            if first.truncated_large_file:
                rc += " (大文件截断预览)"
            if first.format == "xml" and first.xml_child_tags:
                keys_desc = ", ".join(f"<{k}>×{v}" for k, v in list(first.xml_child_tags.items())[:8])
            elif first.top_keys:
                keys_desc = ", ".join(first.top_keys[:10])
                if len(first.top_keys) > 10:
                    keys_desc += f" ... (+{len(first.top_keys) - 10})"
            else:
                keys_desc = "-"
            cons = f"[yellow]{escape('; '.join(g.inconsistencies))}[/yellow]" if g.inconsistencies else "一致"
            t_str.add_row(
                lbl,
                escape(f"{first.format} · {g.file_count} / {format_bytes(g.total_bytes)}"),
                escape(f"{first.root_type}{rc}"),
                escape(keys_desc),
                cons,
            )
        con.print(t_str)
        if verbose:
            for g in report.structured_groups:
                for st in g.sampled:
                    con.print(
                        f"  [bold]{escape(st.relative_path)}[/bold] ({escape(st.format)}, root={escape(st.root_type)}):"
                    )
                    if st.xml_root_attrs:
                        con.print(f"    XML 属性: {st.xml_root_attrs}", markup=False)
                    for node in st.schema_nodes[:40]:
                        val_hint = f" = {escape(node.summary)}" if node.summary else ""
                        con.print(
                            f"    {escape(node.path)}: [cyan]{escape(node.value_type)}[/cyan]{val_hint}"
                        )
                    if st.sample_previews:
                        for i, pv in enumerate(st.sample_previews, 1):
                            con.print(f"    样例[{i}]: {pv}", markup=False)

    # 10. NumPy Arrays
    if report.numpy_groups:
        t_np = Table(title="NumPy 数值数组 (.npy / .npz)", show_header=True, header_style="bold cyan")
        t_np.add_column("目录 / 文件", overflow="fold")
        t_np.add_column("格式 / 数量 / 体积")
        t_np.add_column("数组结构 (name: shape dtype)", overflow="fold")
        t_np.add_column("一致性")
        for g in report.numpy_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = escape(
                _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            )
            if first is None:
                t_np.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "[red]读取失败[/red]")
                continue
            arr_desc = ", ".join(f"{a.name}: {a.shape} {a.dtype}" for a in first.arrays[:6])
            if len(first.arrays) > 6:
                arr_desc += f" ... (+{len(first.arrays) - 6} 数组)"
            cons = f"[yellow]{escape('; '.join(g.inconsistencies))}[/yellow]" if g.inconsistencies else "一致"
            t_np.add_row(
                lbl,
                escape(f"{first.format} · {g.file_count} / {format_bytes(g.total_bytes)}"),
                escape(arr_desc) if arr_desc else "(空)",
                cons,
            )
        con.print(t_np)
        if verbose:
            for g in report.numpy_groups:
                for nf in g.sampled:
                    con.print(f"  [bold]{escape(nf.relative_path)}[/bold]:")
                    for a in nf.arrays:
                        stats_str = ""
                        if a.min_val is not None:
                            stats_str = f" | min={a.min_val}, max={a.max_val}, mean={a.mean_val}, nan={a.nan_count}"
                        order = " [F-order]" if a.fortran_order else ""
                        con.print(
                            f"    {a.name}: shape={a.shape} dtype={a.dtype}{order}{stats_str}",
                            markup=False,
                        )

    # 11. Timestamps
    if report.timestamps:
        t_ts = Table(title="时间戳文件 (Timestamps)", show_header=True, header_style="bold cyan")
        t_ts.add_column("文件", overflow="fold")
        t_ts.add_column("流")
        t_ts.add_column("条数", justify="right")
        t_ts.add_column("单位 (置信度)")
        t_ts.add_column("时长 / 等效帧率")
        for ts in report.timestamps:
            for s in ts.streams:
                dur = f"{s.duration_s}s" if s.duration_s is not None else "-"
                fps = f"{s.effective_fps} fps" if s.effective_fps is not None else "-"
                t_ts.add_row(
                    escape(ts.relative_path),
                    escape(s.label),
                    str(s.count),
                    escape(f"{s.unit} ({s.unit_confidence})"),
                    f"{dur} / {fps}",
                )
        con.print(t_ts)
        if verbose:
            for ts in report.timestamps:
                for s in ts.streams:
                    hdr = f" header={s.header!r}" if s.header else ""
                    con.print(
                        f"  [dim]ts[/dim] {escape(ts.relative_path)} {escape(f'[{s.label}]')}: "
                        + escape(f"start={s.start_raw} -> end={s.end_raw}{hdr}")
                    )

    # 12. Plain Text
    if report.text_groups:
        t_txt = Table(title="纯文本 / 文档 (Text)", show_header=True, header_style="bold cyan")
        t_txt.add_column("目录 / 文件", overflow="fold")
        t_txt.add_column("数量 / 体积", justify="right")
        t_txt.add_column("行数")
        t_txt.add_column("首行预览", overflow="fold")
        for g in report.text_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = escape(
                _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            )
            if first is None:
                t_txt.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-")
                continue
            lc = (
                f"~{first.line_count}" if first.line_count_estimated else str(first.line_count)
            ) if first.line_count is not None else "-"
            pv = escape(first.preview_lines[0]) if first.preview_lines else "(空)"
            t_txt.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", lc, pv)
        con.print(t_txt)
        if verbose:
            for g in report.text_groups:
                for tf in g.sampled:
                    if tf.preview_lines:
                        con.print(f"  [bold]{escape(tf.relative_path)}[/bold]:")
                        for ln in tf.preview_lines:
                            con.print(f"    {ln}", markup=False)

    # 13. Other / Unparsed Files (complete transparency)
    if report.other_groups:
        t_oth = Table(title="其他 / 未解析文件清单 (Other)", show_header=True, header_style="bold cyan")
        t_oth.add_column("扩展名")
        t_oth.add_column("格式说明")
        t_oth.add_column("数量", justify="right")
        t_oth.add_column("总大小", justify="right")
        t_oth.add_column("路径示例", overflow="fold")
        for og in report.other_groups:
            show_n = 10 if verbose else 3
            samples = ", ".join(og.sample_paths[:show_n])
            if og.file_count > show_n:
                samples += f" ... (+{og.file_count - show_n})"
            t_oth.add_row(
                escape(og.extension),
                escape(og.hint or "未识别/通用二进制文件"),
                str(og.file_count),
                format_bytes(og.total_bytes),
                escape(samples),
            )
        con.print(t_oth)

    # 14. Hard Structural Anomalies (objective only, no PASS/WARN/FAIL score)
    if report.anomalies:
        t_an = Table(title="硬性结构/读取异常提示", show_header=True, header_style="bold yellow")
        t_an.add_column("类型")
        t_an.add_column("位置", overflow="fold")
        t_an.add_column("说明", overflow="fold")
        for an in report.anomalies:
            t_an.add_row(f"[yellow]{escape(an.code)}[/yellow]", escape(an.path), escape(an.message))
        con.print(t_an)

    # 15. Next-step Stage 2 Hints
    hint_lines: list[str] = []
    if not verbose:
        hint_lines.append("展开完整列 Schema / 嵌套键 / 标定矩阵数值 / 样例行: 追加 [bold]-v[/bold] 参数")
    if shape.suggested_commands:
        hint_lines.append("可继续执行第二阶段专项分析:")
        for cmd in shape.suggested_commands:
            hint_lines.append(f"  [bold green]{escape(cmd)}[/bold green]")
    if hint_lines:
        con.print(Panel("\n".join(hint_lines), title="下一步建议", border_style="dim"))
