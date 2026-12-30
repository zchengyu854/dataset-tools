"""Rich terminal renderer for Stage 1 raw dataset content inspection."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.tree import Tree

from dataset_tools.basic.models import DirectoryNode, RawDatasetInspectReport
from dataset_tools.report._common import format_bytes
from dataset_tools.report._common import make_table as _make_table


def _format_bitrate(bps: int | None) -> str:
    if not bps:
        return "-"
    if bps >= 1_000_000:
        return f"{bps / 1_000_000:.2f} Mbps"
    if bps >= 1_000:
        return f"{bps / 1_000:.0f} kbps"
    return f"{bps} bps"


def _cons_cell(inconsistencies: list[str]) -> str:
    return f"[yellow]{escape('; '.join(inconsistencies))}[/yellow]" if inconsistencies else "一致"


def _group_label(directory: str, extension: str, file_count: int, sampled_first: str | None) -> str:
    if file_count == 1 and sampled_first:
        return escape(sampled_first)
    prefix = "" if directory == "." else f"{directory}/"
    return escape(f"{prefix}*{extension}")


def _add_dir_branch(tree_node: Tree, dir_node: DirectoryNode) -> None:
    ext_str = f"  [dim]({escape(', '.join(dir_node.top_extensions))})[/dim]" if dir_node.top_extensions else ""
    branch = tree_node.add(
        f"[bold]{escape(dir_node.name)}/[/bold]  "
        f"[cyan]{dir_node.total_file_count} 文件[/cyan] · {format_bytes(dir_node.total_bytes)}{ext_str}"
    )
    for child in dir_node.children:
        _add_dir_branch(branch, child)
    if dir_node.truncated_children > 0:
        branch.add(f"[dim]... 另有 {dir_node.truncated_children} 个更深子目录（可用 --depth 展开）[/dim]")


def render_raw_inspect_report(
    report: RawDatasetInspectReport,
    console: Console | None = None,
    *,
    verbose: bool = False,
) -> None:
    """Render structured Stage 1 raw dataset content report to the terminal with Rich."""
    con = console or Console()
    shape = report.dataset_shape
    fold: dict[str, object] = {"overflow": "fold"}
    right: dict[str, object] = {"justify": "right"}

    # 1. Header Overview Panel
    hidden_note = (
        f"\n隐藏项已跳过: {report.skipped_hidden_dirs} 目录 / "
        f"{report.skipped_hidden_files} 文件（传 --include-hidden 包含）"
        if (report.skipped_hidden_files or report.skipped_hidden_dirs)
        else ""
    )
    evidence_str = f"\n识别依据: {escape('；'.join(shape.evidence))}" if shape.evidence else ""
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

    # 2. Directory Tree
    if report.directory_tree is not None and (
        report.directory_tree.children or report.directory_tree.truncated_children > 0
    ):
        rn = report.directory_tree
        ext_str = f"  [dim]({escape(', '.join(rn.top_extensions))})[/dim]" if rn.top_extensions else ""
        tree = Tree(
            f"[bold cyan]{escape(rn.name)}/[/bold cyan]  "
            f"直属 {rn.direct_file_count} / 总计 {rn.total_file_count} 文件 · {format_bytes(rn.total_bytes)}{ext_str}"
        )
        for child in rn.children:
            _add_dir_branch(tree, child)
        if rn.truncated_children > 0:
            tree.add(f"[dim]... 另有 {rn.truncated_children} 个更深子目录（可用 --depth 展开）[/dim]")
        con.print(tree)

    # 3. Content Category Summary
    if report.categories:
        t_cat = _make_table(
            "内容分类汇总",
            ["内容类别", ("文件数", right), ("体积占比", right), ("总大小", right), ("包含扩展名", fold)],
        )
        for c in report.categories:
            pct = (c.total_bytes / report.total_bytes * 100.0) if report.total_bytes > 0 else 0.0
            t_cat.add_row(escape(c.label), str(c.file_count), f"{pct:.1f}%", format_bytes(c.total_bytes), escape(", ".join(c.extensions)))
        con.print(t_cat)

    # 4. LeRobot Dedicated Metadata & Features Schema
    if shape.lerobot_summary is not None:
        lr = shape.lerobot_summary
        t_lr = _make_table(
            f"LeRobot 元数据与全部特征 Schema ({escape(lr.info_path)})",
            [("特征名 / 属性", fold), "dtype", "shape", ("维度语义 (names) / 视频元信息", fold)],
            header_style="bold green",
        )
        t_lr.add_row(
            "[bold]全局信息[/bold]",
            escape(lr.codebase_version),
            f"fps={lr.fps or '-'}",
            escape(
                f"robot={lr.robot_type or '-'} | episodes={lr.total_episodes} | "
                f"frames={lr.total_frames} | tasks={lr.total_tasks} | chunks={lr.total_chunks} (size={lr.chunks_size})"
            ),
        )
        if lr.features:
            t_lr.add_section()
        for ft in lr.features:
            parts: list[str] = []
            if ft.names:
                shown = ft.names if verbose else ft.names[:8]
                suffix = f" ... (+{len(ft.names) - 8})" if (not verbose and len(ft.names) > 8) else ""
                parts.append(f"names=[{', '.join(shown)}{suffix}]")
            if ft.video_info:
                items = [f"{k}={v}" for k, v in ft.video_info.items()]
                parts.append(", ".join(items if verbose else items[:6]))
            t_lr.add_row(
                escape(ft.name), escape(ft.dtype), escape(str(ft.shape)) if ft.shape else "-",
                escape(" | ".join(parts)) if parts else "-",
            )
        con.print(t_lr)

    # 5. Calibration
    if report.calibrations:
        t_cal = _make_table(
            "相机标定参数 (Calibration)",
            [("文件", fold), "格式 / 模型", "分辨率 / 参数数", "基线 / 外参约定", "OpenCV 可校正"],
        )
        for cal in report.calibrations:
            res_parts = [
                f"{tag}:{c.width}x{c.height}({c.intrinsics_param_count}+{c.distortion_param_count})"
                for tag, c in (("L", cal.left), ("R", cal.right)) if c is not None
            ]
            base = (
                f"{cal.baseline_m:.5f} m ({cal.translation_unit}, {cal.extrinsics_convention})"
                if cal.baseline_m is not None
                else f"- ({cal.extrinsics_convention})"
            )
            t_cal.add_row(
                escape(cal.relative_path),
                escape(f"{cal.format_detected}\n{cal.camera_model}/{cal.distortion_model}"),
                escape("\n".join(res_parts) or "-"),
                escape(base),
                escape(f"是 ({cal.rectify_backend})" if cal.rectifiable else "否"),
            )
        con.print(t_cal)
        if verbose:
            for cal in report.calibrations:
                con.print(f"  [bold]{escape(cal.relative_path)}[/bold]")
                for side, cam in (("left", cal.left), ("right", cal.right)):
                    if cam is not None:
                        extra = f" extra={cam.extra_params}" if cam.extra_params else ""
                        con.print(
                            f"    {side} ({cam.name}): fx={cam.fx}, fy={cam.fy}, cx={cam.cx}, cy={cam.cy} | D={cam.D}{extra}",
                            markup=False,
                        )
                if cal.t is not None:
                    con.print(f"    t ({cal.extrinsics_convention}, {cal.translation_unit}): {cal.t}", markup=False)
                if cal.R is not None:
                    con.print(f"    R: {cal.R}", markup=False)

    # 6. Videos
    if report.video_groups:
        t_vid = _make_table(
            "视频流信息 (Video)",
            [("目录 / 文件", fold), ("数量 / 体积", right), "分辨率", "编码 / 像素", "FPS / 帧数 / 时长", "码率 / 音轨", "一致性"],
        )
        for g in report.video_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            if first is None:
                t_vid.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "-", "-", "[red]读取失败[/red]")
                continue
            fc = (
                f"{first.frame_count}f" if first.frame_count_source == "header" else f"~{first.frame_count}f"
            ) if first.frame_count is not None else "-"
            audio = (
                ", ".join(f"{a.codec}({a.sample_rate or '-'}Hz/{a.channels or '-'}ch)" for a in first.audio_streams)
                if first.audio_streams else "无音轨"
            )
            t_vid.add_row(
                lbl,
                f"{g.file_count} / {format_bytes(g.total_bytes)}",
                f"{first.width}x{first.height}",
                escape(f"{first.codec} / {first.pixel_format}"),
                escape(f"{first.avg_fps or '-'}fps / {fc} / {first.duration_s or '-'}s"),
                escape(f"{_format_bitrate(first.bit_rate)} · {audio}"),
                _cons_cell(g.inconsistencies),
            )
        con.print(t_vid)
        if verbose:
            for g in report.video_groups:
                for v in g.sampled:
                    cs = f" color={v.color_space}/{v.color_range}" if (v.color_space or v.color_range) else ""
                    con.print(
                        f"  [dim]video[/dim] {escape(v.relative_path)}: "
                        + escape(
                            f"container={v.container_format}, {v.width}x{v.height}, {v.codec}/{v.pixel_format}, "
                            f"fps={v.avg_fps}, frames={v.frame_count} ({v.frame_count_source}), dur={v.duration_s}s, "
                            f"streams(v={v.video_stream_count},a={len(v.audio_streams)},s={v.subtitle_stream_count}){cs}"
                        )
                    )

    # 7. Images & Depth Maps
    if report.image_groups:
        t_img = _make_table(
            "图像 / 深度图信息 (Image/Depth)",
            [("目录 / 文件", fold), ("数量 / 体积", right), "格式 / 尺寸", "模式 / 通道 / 位深", ("深度图 / 附加信息", fold), "一致性"],
        )
        for g in report.image_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            if first is None:
                t_img.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "-", "[red]读取失败[/red]")
                continue
            extra: list[str] = []
            if first.is_depth_suspected:
                nz = f"非零 {first.depth_nonzero_ratio * 100:.1f}%" if first.depth_nonzero_ratio is not None else ""
                extra.append(
                    f"[magenta]深度图[/magenta] {escape(f'({first.depth_dtype or first.mode}) [{first.depth_min}..{first.depth_max}] {nz}'.strip())}"
                )
            if first.exif_keys:
                extra.append(f"EXIF({len(first.exif_keys)})")
            if first.info_keys:
                extra.append(escape(f"info:{','.join(first.info_keys[:3])}"))
            t_img.add_row(
                lbl,
                f"{g.file_count} / {format_bytes(g.total_bytes)}",
                escape(f"{first.format} · {first.width}x{first.height}"),
                escape(f"{first.mode} / {first.channels}ch / {first.bit_depth or '-'}bit"),
                " | ".join(extra) if extra else "-",
                _cons_cell(g.inconsistencies),
            )
        con.print(t_img)
        if verbose:
            for g in report.image_groups:
                for im in g.sampled:
                    bits = [*(["exif=" + str(im.exif_keys)] if im.exif_keys else []), *(["info=" + str(im.info_keys)] if im.info_keys else [])]
                    meta_str = f" | {'; '.join(bits)}" if bits else ""
                    con.print(
                        f"  [dim]image[/dim] {escape(im.relative_path)}: "
                        + escape(f"{im.format} {im.width}x{im.height} mode={im.mode} ch={im.channels} bit={im.bit_depth}{meta_str}")
                    )

    # 8. Tabular Files
    if report.tabular_groups:
        t_tab = _make_table(
            "表格 / 列式数据信息 (Tabular)",
            [("目录 / 文件", fold), "格式 / 数量 / 体积", "行数 / 列数", ("列 Schema 摘要", fold), "一致性"],
        )
        for g in report.tabular_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            if first is None:
                prefix = "" if g.directory == "." else f"{g.directory}/"
                has_err = any(
                    a.code == "UNREADABLE_FILE"
                    and a.path.endswith(g.extension)
                    and (
                        (a.path.startswith(prefix) and "/" not in a.path[len(prefix) :])
                        if prefix
                        else "/" not in a.path
                    )
                    for a in report.anomalies
                )
                status = "[red]读取失败[/red]" if has_err else "[dim]未抽样[/dim]"
                t_tab.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", status)
                continue
            rc = (f"~{first.row_count}" if first.row_count_estimated else str(first.row_count)) if first.row_count is not None else "-"
            extra_fmt = f" ({first.compression})" if first.compression else (f" ({len(first.sheets)} sheets)" if first.sheets else "")
            cols = ", ".join(f"{c.name}:{c.dtype}" for c in first.columns[:6])
            if len(first.columns) > 6:
                cols += f" ... (+{len(first.columns) - 6} 列)"
            t_tab.add_row(
                lbl,
                escape(f"{first.format}{extra_fmt}\n{g.file_count} 文件 · {format_bytes(g.total_bytes)}"),
                f"{rc} 行 × {first.column_count} 列",
                escape(cols) if cols else "-",
                _cons_cell(g.inconsistencies),
            )
        con.print(t_tab)
        if verbose:
            for g in report.tabular_groups:
                for tb in g.sampled:
                    con.print(f"  [bold]{escape(tb.relative_path)}[/bold] ({escape(tb.format)}, {tb.column_count} 列):")
                    if tb.columns:
                        con.print(f"    列定义: {', '.join(f'{c.name} ({c.dtype})' for c in tb.columns)}", markup=False)
                    if tb.schema_metadata_keys:
                        con.print(f"    Schema Metadata Keys: {', '.join(tb.schema_metadata_keys)}", markup=False)
                    for sh in tb.sheets:
                        con.print(f"    Sheet '{sh.name}': {sh.rows}x{sh.cols}, 表头={sh.columns}", markup=False)
                    if tb.sample_rows:
                        con.print("    前几行样本:", markup=False)
                        for i, r in enumerate(tb.sample_rows, 1):
                            con.print(f"      [{i}] {r}", markup=False)

    # 9. Structured Data / Config
    if report.structured_groups:
        t_str = _make_table(
            "结构化配置 / 数据 (JSON / JSONL / YAML / XML)",
            [("目录 / 文件", fold), "格式 / 数量 / 体积", "根结构 / 条目数", ("顶层键 / 子标签", fold), "一致性"],
        )
        for g in report.structured_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            if first is None:
                t_str.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-", "[red]读取失败[/red]")
                continue
            rc = (f" · {'~' if first.record_count_estimated else ''}{first.record_count} 条" if first.record_count is not None else "")
            if first.truncated_large_file:
                rc += " (大文件截断预览)"
            if first.format == "xml" and first.xml_child_tags:
                keys_desc = ", ".join(f"<{k}>×{v}" for k, v in list(first.xml_child_tags.items())[:8])
            elif first.top_keys:
                keys_desc = ", ".join(first.top_keys[:10]) + (f" ... (+{len(first.top_keys) - 10})" if len(first.top_keys) > 10 else "")
            else:
                keys_desc = "-"
            t_str.add_row(
                lbl,
                escape(f"{first.format} · {g.file_count} / {format_bytes(g.total_bytes)}"),
                escape(f"{first.root_type}{rc}"),
                escape(keys_desc),
                _cons_cell(g.inconsistencies),
            )
        con.print(t_str)
        if verbose:
            for g in report.structured_groups:
                for st in g.sampled:
                    con.print(f"  [bold]{escape(st.relative_path)}[/bold] ({escape(st.format)}, root={escape(st.root_type)}):")
                    if st.xml_root_attrs:
                        con.print(f"    XML 属性: {st.xml_root_attrs}", markup=False)
                    for node in st.schema_nodes[:40]:
                        val_hint = f" = {escape(node.summary)}" if node.summary else ""
                        con.print(f"    {escape(node.path)}: [cyan]{escape(node.value_type)}[/cyan]{val_hint}")
                    for i, pv in enumerate(st.sample_previews, 1):
                        con.print(f"    样例[{i}]: {pv}", markup=False)

    # 10. NumPy Arrays
    if report.numpy_groups:
        t_np = _make_table(
            "NumPy 数值数组 (.npy / .npz)",
            [("目录 / 文件", fold), "格式 / 数量 / 体积", ("数组结构 (name: shape dtype)", fold), "一致性"],
        )
        for g in report.numpy_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            if first is None:
                t_np.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "[red]读取失败[/red]")
                continue
            arr_desc = ", ".join(f"{a.name}: {a.shape} {a.dtype}" for a in first.arrays[:6])
            if len(first.arrays) > 6:
                arr_desc += f" ... (+{len(first.arrays) - 6} 数组)"
            t_np.add_row(
                lbl,
                escape(f"{first.format} · {g.file_count} / {format_bytes(g.total_bytes)}"),
                escape(arr_desc) if arr_desc else "(空)",
                _cons_cell(g.inconsistencies),
            )
        con.print(t_np)
        if verbose:
            for g in report.numpy_groups:
                for nf in g.sampled:
                    con.print(f"  [bold]{escape(nf.relative_path)}[/bold]:")
                    for a in nf.arrays:
                        stats = f" | min={a.min_val}, max={a.max_val}, mean={a.mean_val}, nan={a.nan_count}" if a.min_val is not None else ""
                        order = " [F-order]" if a.fortran_order else ""
                        con.print(f"    {a.name}: shape={a.shape} dtype={a.dtype}{order}{stats}", markup=False)

    # 11. Timestamps
    if report.timestamps:
        t_ts = _make_table(
            "时间戳文件 (Timestamps)",
            [("文件", fold), "流", ("条数", right), "单位 (置信度)", "时长 / 等效帧率"],
        )
        for ts in report.timestamps:
            for s in ts.streams:
                if s.truncated or ts.truncated:
                    sc = s.sampled_count if s.sampled_count is not None else s.count
                    total_txt = f"~{s.estimated_total_count}" if s.estimated_total_count is not None else "总量未知"
                    count_cell = f"已抽样 {sc} 条 | {total_txt}"
                    span = s.sample_duration_s if s.sample_duration_s is not None else s.duration_s
                    dur_txt = f"样本跨度 {span}s" if span is not None else "-"
                    fps_txt = f"约 {s.effective_fps} fps" if s.effective_fps is not None else "-"
                else:
                    count_cell = str(s.total_count if s.total_count is not None else s.count)
                    dur_txt = f"{s.duration_s}s" if s.duration_s is not None else "-"
                    fps_txt = f"{s.effective_fps} fps" if s.effective_fps is not None else "-"
                t_ts.add_row(
                    escape(ts.relative_path),
                    escape(s.label),
                    count_cell,
                    escape(f"{s.unit} ({s.unit_confidence})"),
                    f"{dur_txt} / {fps_txt}",
                )
        con.print(t_ts)
        if verbose:
            for ts in report.timestamps:
                for s in ts.streams:
                    hdr = f" header={s.header!r}" if s.header else ""
                    prefix_lbl = "sampled " if (s.truncated or ts.truncated) else ""
                    con.print(
                        f"  [dim]ts[/dim] {escape(ts.relative_path)} {escape(f'[{s.label}]')}: "
                        + escape(f"{prefix_lbl}start={s.start_raw} -> end={s.end_raw}{hdr}")
                    )

    # 12. Plain Text
    if report.text_groups:
        t_txt = _make_table(
            "纯文本 / 文档 (Text)",
            [("目录 / 文件", fold), ("数量 / 体积", right), "行数", ("首行预览", fold)],
        )
        for g in report.text_groups:
            first = g.sampled[0] if g.sampled else None
            lbl = _group_label(g.directory, g.extension, g.file_count, first.relative_path if first else None)
            if first is None:
                t_txt.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", "-", "-")
                continue
            lc = (f"~{first.line_count}" if first.line_count_estimated else str(first.line_count)) if first.line_count is not None else "-"
            t_txt.add_row(lbl, f"{g.file_count} / {format_bytes(g.total_bytes)}", lc, escape(first.preview_lines[0]) if first.preview_lines else "(空)")
        con.print(t_txt)
        if verbose:
            for g in report.text_groups:
                for tf in g.sampled:
                    if tf.preview_lines:
                        con.print(f"  [bold]{escape(tf.relative_path)}[/bold]:")
                        for ln in tf.preview_lines:
                            con.print(f"    {ln}", markup=False)

    # 13. Other / Unparsed Files
    if report.other_groups:
        t_oth = _make_table(
            "其他 / 未解析文件清单 (Other)",
            ["扩展名", "格式说明", ("数量", right), ("总大小", right), ("路径示例", fold)],
        )
        show_n = 10 if verbose else 3
        for og in report.other_groups:
            samples = ", ".join(og.sample_paths[:show_n]) + (f" ... (+{og.file_count - show_n})" if og.file_count > show_n else "")
            t_oth.add_row(escape(og.extension), escape(og.hint or "未识别/通用二进制文件"), str(og.file_count), format_bytes(og.total_bytes), escape(samples))
        con.print(t_oth)

    # 14. Hard Structural Anomalies
    if report.anomalies:
        t_an = _make_table("硬性结构/读取异常提示", ["类型", ("位置", fold), ("说明", fold)], header_style="bold yellow")
        for an in report.anomalies:
            t_an.add_row(f"[yellow]{escape(an.code)}[/yellow]", escape(an.path), escape(an.message))
        con.print(t_an)

    # 15. 3D projection readiness (only when inspect found projection clues)
    ready = report.projection_readiness
    if ready is not None:
        if ready.ready and ready.mode == "dataset":
            status = "[bold green]可运行（数据集目录模式）[/bold green]"
        elif ready.ready and ready.mode == "image":
            status = "[bold green]可运行（单帧图片模式）[/bold green]"
        else:
            status = "[bold yellow]暂不可运行[/bold yellow]"
        t_pr = _make_table("3D 投影就绪检查", ["项目", ("内容", fold)])
        t_pr.add_row("状态", status)
        for label, path in (
            ("双目标定", ready.calib_path),
            ("原始左图", ready.image_path),
            ("3D 点表", ready.points_path),
            ("原图标注", ready.raw_labels_path),
            ("校正图标注", ready.rect_labels_path),
            ("帧清单", ready.frames_path),
        ):
            if path:
                t_pr.add_row(label, escape(path))
        con.print(t_pr)
        if not ready.ready:
            reason_lines: list[str] = []
            if ready.missing_items:
                reason_lines.append("[bold]缺少:[/bold]")
                reason_lines.extend(f"  · {escape(item)}" for item in ready.missing_items)
            if ready.issues:
                reason_lines.append("[bold]不达标:[/bold]")
                reason_lines.extend(f"  · {escape(item)}" for item in ready.issues)
            if reason_lines:
                con.print(Panel("\n".join(reason_lines), title="3D 投影未就绪原因", border_style="yellow"))

    # 16. Next-step Stage 2 Hints
    hint_lines: list[str] = []
    if not verbose:
        hint_lines.append("展开完整列 Schema / 嵌套键 / 标定矩阵数值 / 样例行: 追加 [bold]-v[/bold] 参数")
    if shape.suggested_commands:
        hint_lines.append("可继续执行第二阶段专项分析:")
    if hint_lines:
        con.print(Panel("\n".join(hint_lines), title="下一步建议", border_style="dim"))
    for cmd in shape.suggested_commands:
        # Keep each recommended command as one logical line for copy-paste.
        con.print(cmd, soft_wrap=True, markup=False, highlight=False)
