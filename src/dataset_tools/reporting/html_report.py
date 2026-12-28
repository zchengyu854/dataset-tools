"""Self-contained interactive HTML report renderer with embedded stereo QA images."""

from __future__ import annotations

import base64
import html
from pathlib import Path

from dataset_tools.models import AuditReport, Severity
from dataset_tools.reporting.terminal import format_bytes


def _b64_image(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _esc(val: object) -> str:
    return html.escape(str(val) if val is not None else "-")


def _pill(sev: Severity) -> str:
    cls = {Severity.PASS: "pass", Severity.WARN: "warn", Severity.FAIL: "fail"}[sev]
    return f'<span class="pill {cls}">{sev.value}</span>'


def render_html_report(report: AuditReport, out_path: Path) -> Path:
    """Render a self-contained HTML report with interactive Raw vs Rectified visual toggles."""
    inv = report.inventory
    cal = report.calibration
    vid = report.video
    ts = report.timestamps
    qa = report.stereo_qa

    # Findings HTML
    if report.findings:
        findings_rows = "".join(
            f"<tr><td>{_pill(f.severity)}</td><td><code>{_esc(f.category)}</code></td>"
            f"<td><code>{_esc(f.code)}</code></td><td>{_esc(f.message)}</td></tr>"
            for f in report.findings
        )
        findings_html = f"""
        <table>
          <thead><tr><th>级别</th><th>模块</th><th>代码</th><th>说明</th></tr></thead>
          <tbody>{findings_rows}</tbody>
        </table>"""
    else:
        findings_html = '<div class="ok-banner">全部检查项均通过，未发现异常告警。</div>'

    # Diagnostic hints callout
    diag_html = ""
    if qa and qa.diagnostic_hints:
        items = "".join(
            f"<li><strong>{_esc(h.hypothesis)}</strong>: {_esc(h.description)}</li>"
            for h in qa.diagnostic_hints
        )
        diag_html = f"""
        <div class="callout warn">
          <div class="callout-title">自动外参 / 视差异常反推诊断提示</div>
          <ul>{items}</ul>
        </div>"""

    # 1. Inventory HTML
    inv_rows = []
    for kf in inv.key_files:
        inv_rows.append(
            f"<tr><td><code>{_esc(kf.relative_path)}</code></td>"
            f"<td><span class='tag'>{_esc(kf.role)}</span></td>"
            f"<td class='num'>1</td><td class='num'>{format_bytes(kf.size_bytes)}</td></tr>"
        )
    for d in inv.directories:
        if d.aggregated:
            summary = ", ".join(
                f"{b.extension} × {b.file_count} ({format_bytes(b.total_bytes)})"
                for b in d.extension_buckets
            )
            inv_rows.append(
                f"<tr><td><code>{_esc(d.relative_path)}/</code></td>"
                f"<td>聚合目录：{_esc(summary)}</td>"
                f"<td class='num'>{d.file_count}</td><td class='num'>{format_bytes(d.total_bytes)}</td></tr>"
            )
        else:
            for f in d.files:
                if f.role is None:
                    inv_rows.append(
                        f"<tr><td><code>{_esc(f.relative_path)}</code></td>"
                        f"<td>{_esc(f.extension)}</td>"
                        f"<td class='num'>1</td><td class='num'>{format_bytes(f.size_bytes)}</td></tr>"
                    )
    inv_table = "".join(inv_rows)

    # 2. Calibration HTML
    if cal:
        left_p = (
            f"内参 {cal.left.intrinsics_param_count} + 畸变 {cal.left.distortion_param_count} = "
            f"<strong>{cal.left.total_param_count}</strong> ({cal.left.width}×{cal.left.height})"
            if cal.left
            else "-"
        )
        right_p = (
            f"内参 {cal.right.intrinsics_param_count} + 畸变 {cal.right.distortion_param_count} = "
            f"<strong>{cal.right.total_param_count}</strong> ({cal.right.width}×{cal.right.height})"
            if cal.right
            else "-"
        )
        baseline_str = (
            f"<strong>{cal.baseline_m:.5f} m</strong> "
            f"(raw ‖t‖={cal.raw_translation_norm:.4f} {cal.translation_unit_assumed}, {cal.extrinsics_convention})"
            if cal.baseline_m is not None
            else "-"
        )
        cal_notes = (
            "<ul>" + "".join(f"<li>{_esc(n)}</li>" for n in cal.notes) + "</ul>"
            if cal.notes
            else ""
        )
        cal_html = f"""
        <div class="kv-grid">
          <div class="kv"><span>格式 / 文件</span><strong>{_esc(cal.format_detected)}</strong><small>{_esc(cal.path)}</small></div>
          <div class="kv"><span>标定模型</span><strong>{_esc(cal.camera_model)} / {_esc(cal.distortion_model)}</strong><small>后端: {_esc(cal.rectify_backend or '不可直接OpenCV校正')}</small></div>
          <div class="kv"><span>基线（米）</span><div>{baseline_str}</div></div>
          <div class="kv"><span>左 / 右参数与分辨率</span><div>左: {left_p}<br/>右: {right_p}</div></div>
        </div>
        {cal_notes}"""
    else:
        cal_html = '<div class="callout fail">未发现或未能解析标定文件。</div>'

    # 3. Video HTML
    vid_rows = []
    if vid:
        for s in (vid.left, vid.right):
            if s is None:
                continue
            bb = s.black_borders
            bb_txt = (
                f"<span class='pill warn'>有黑边</span> 上{bb.top_px}px({bb.top_pct}%) / 下{bb.bottom_px}px({bb.bottom_pct}%) / 左{bb.left_px}px({bb.left_pct}%) / 右{bb.right_px}px({bb.right_pct}%)"
                if bb.has_black_border
                else (
                    f"<span class='pill warn'>疑似圆角暗角</span> (角/中亮度比 {bb.corner_to_center_ratio})"
                    if bb.corner_vignette_suspected
                    else "<span class='pill pass'>无静态黑边</span>"
                )
            )
            vid_rows.append(
                f"<tr><td><strong>{_esc(s.eye)}</strong></td><td>{_esc(s.layout)}</td>"
                f"<td class='num'>{s.frame_count}</td>"
                f"<td>{s.eye_width}×{s.eye_height} <small>(容器 {s.container_width}×{s.container_height})</small></td>"
                f"<td><code>{_esc(s.codec)}</code> / <code>{_esc(s.pixel_format)}</code></td>"
                f"<td>{_esc(s.avg_fps)} fps ({'VFR' if s.is_vfr else 'CFR'}) / {_esc(s.duration_s)} s</td>"
                f"<td>{bb_txt}</td></tr>"
            )
    vid_html = (
        f"<table><thead><tr><th>视角</th><th>布局</th><th>帧数</th><th>单目分辨率</th><th>编码 / 像素格式</th><th>帧率 / 时长</th><th>黑边检测 (抽样 {vid.left.black_borders.sample_count if (vid and vid.left) else 0} 帧)</th></tr></thead>"
        f"<tbody>{''.join(vid_rows)}</tbody></table>"
        if vid_rows
        else '<div class="callout fail">未检测到有效视频流。</div>'
    )

    # 4. Timestamps HTML
    ts_rows = []
    if ts:
        for s in (ts.left, ts.right):
            if s is None:
                continue
            ts_rows.append(
                f"<tr><td><strong>{_esc(s.label)}</strong> ({_esc(s.source)})</td>"
                f"<td><code>{_esc(s.unit)}</code> <small>({_esc(s.unit_confidence)})</small></td>"
                f"<td class='num'>{s.count}</td>"
                f"<td class='num'>{_esc(s.min_dt_ms)} / {_esc(s.median_dt_ms)} / {_esc(s.max_dt_ms)}</td>"
                f"<td class='num'>{_esc(s.effective_fps)}</td>"
                f"<td class='num'>{s.regression_count}</td>"
                f"<td class='num'>{s.jump_count} (max {_esc(s.max_jump_ms)} ms)</td></tr>"
            )
    sync_html = ""
    if ts and ts.sync:
        sy = ts.sync
        sync_html = (
            f"<p class='sync-line'><strong>左右同步偏差：</strong>"
            f"配对 {sy.paired_count} 帧 | min={sy.min_offset_ms} ms | median={sy.median_offset_ms} ms | "
            f"p95={sy.p95_offset_ms} ms | max={sy.max_offset_ms} ms | 首尾漂移={sy.drift_ms:+.3f} ms | "
            f"未配对 L={sy.unmatched_left}, R={sy.unmatched_right}</p>"
        )
    ts_html = (
        f"<table><thead><tr><th>时间流</th><th>单位</th><th>条数</th><th>min / median / max 间隔 (ms)</th><th>有效 FPS</th><th>倒退</th><th>跳帧</th></tr></thead>"
        f"<tbody>{''.join(ts_rows)}</tbody></table>{sync_html}"
        if ts_rows
        else '<div class="callout warn">无可用时间戳数据。</div>'
    )

    # 5. Stereo QA Visual Section
    raw_b64 = _b64_image(qa.raw_image_path) if qa else None
    r0_b64 = _b64_image(qa.rect_alpha0_path) if qa else None
    r1_b64 = _b64_image(qa.rect_alpha1_path) if qa else None
    rm_b64 = _b64_image(qa.rect_matches_path) if qa else None

    qa_metrics_html = ""
    if qa and qa.metrics_alpha0:
        m = qa.metrics_alpha0
        pos_pct = (
            f"{m.positive_disparity_ratio * 100:.1f}%"
            if m.positive_disparity_ratio is not None
            else "-"
        )
        qa_metrics_html = f"""
        <div class="kv-grid">
          <div class="kv"><span>抽检帧号</span><strong>#{qa.selected_frame_index}</strong><small>{_esc(qa.selection_reason)}</small></div>
          <div class="kv"><span>极线垂直误差 |Δy| (alpha=0)</span><strong>median {_esc(m.epipolar_err_median_px)} px</strong><small>p95={_esc(m.epipolar_err_p95_px)} px, max={_esc(m.epipolar_err_max_px)} px (内点 {m.inlier_count})</small></div>
          <div class="kv"><span>正视差比例 (x_L &gt; x_R)</span><strong>{pos_pct}</strong><small>视差范围 [{_esc(m.disparity_min_px)}, {_esc(m.disparity_max_px)}] px，中位 {_esc(m.disparity_median_px)} px</small></div>
          <div class="kv"><span>帧质量</span><strong>Laplacian {_esc(qa.blur_score)}</strong><small>平均亮度 {_esc(qa.mean_brightness)}</small></div>
        </div>"""

    visual_blocks = []
    if raw_b64:
        visual_blocks.append(
            f'<div class="vis-pane active" data-view="compare">'
            f'<div class="vis-label">原图双目（带水平辅助线）</div>'
            f'<img src="{raw_b64}" alt="Raw stereo pair" />'
            + (
                f'<div class="vis-label" style="margin-top:14px;">校正图双目 alpha=0（带水平辅助线 — 检查直线变直、左右同行、视差方向正）</div>'
                f'<img src="{r0_b64}" alt="Rectified alpha=0" />'
                if r0_b64
                else ""
            )
            + "</div>"
        )
        visual_blocks.append(
            f'<div class="vis-pane" data-view="raw"><img src="{raw_b64}" alt="Raw stereo pair" /></div>'
        )
    if r0_b64:
        visual_blocks.append(
            f'<div class="vis-pane" data-view="rect0"><img src="{r0_b64}" alt="Rectified alpha=0" /></div>'
        )
    if r1_b64:
        visual_blocks.append(
            f'<div class="vis-pane" data-view="rect1"><img src="{r1_b64}" alt="Rectified alpha=1" /></div>'
        )
    if rm_b64:
        visual_blocks.append(
            f'<div class="vis-pane" data-view="matches">'
            f'<div class="vis-label">稀疏特征匹配叠加：绿=正视差且 |Δy|≤2px，橙=正视差但 |Δy|&gt;2px，红=负视差</div>'
            f'<img src="{rm_b64}" alt="Rectified matches" /></div>'
        )

    qa_notes_html = (
        "<ul>" + "".join(f"<li>{_esc(n)}</li>" for n in qa.notes) + "</ul>"
        if (qa and qa.notes)
        else ""
    )

    tabs = []
    if raw_b64:
        tabs.append('<button class="tab active" onclick="showView(\'compare\', this)">上下对照（原图 vs 校正图）</button>')
        tabs.append('<button class="tab" onclick="showView(\'raw\', this)">原图 Raw</button>')
    if r0_b64:
        tabs.append('<button class="tab" onclick="showView(\'rect0\', this)">校正图 alpha=0（裁黑边）</button>')
    if r1_b64:
        tabs.append('<button class="tab" onclick="showView(\'rect1\', this)">校正图 alpha=1（全视野）</button>')
    if rm_b64:
        tabs.append('<button class="tab" onclick="showView(\'matches\', this)">特征匹配叠加（|Δy| &amp; 正视差）</button>')

    visual_section = (
        f"""
        {qa_metrics_html}
        {diag_html}
        {qa_notes_html}
        <div class="tabs">{''.join(tabs)}</div>
        <div class="vis-container">{''.join(visual_blocks)}</div>
        """
        if visual_blocks
        else f"{qa_notes_html}<div class='callout warn'>未生成可视化样本图。</div>"
    )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stereo Audit Report — {_esc(report.dataset_name)}</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #e2e8f0;
    --muted: #94a3b8; --accent: #38bdf8;
    --pass: #22c55e; --warn: #f59e0b; --fail: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ background: linear-gradient(135deg, #0f172a, #1e293b); border-bottom: 1px solid var(--border); padding: 24px 32px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }}
  header h1 {{ margin: 0; font-size: 22px; }}
  header .meta {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  main {{ max-width: 1360px; margin: 0 auto; padding: 24px; display: grid; gap: 20px; }}
  section {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px; }}
  section h2 {{ margin: 0 0 14px 0; font-size: 17px; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: 0.4px; }}
  .pill.pass {{ background: rgba(34,197,94,0.18); color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }}
  .pill.warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }}
  .pill.fail {{ background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }}
  .tag {{ background: rgba(56,189,248,0.15); color: #7dd3fc; padding: 2px 8px; border-radius: 4px; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(15,23,42,0.45); }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #bae6fd; }}
  .kv-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 12px; }}
  .kv {{ background: rgba(15,23,42,0.55); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; display: flex; flex-direction: column; gap: 4px; }}
  .kv span {{ font-size: 12px; color: var(--muted); }}
  .kv small {{ color: var(--muted); font-size: 12px; word-break: break-all; }}
  .callout {{ border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13px; }}
  .callout.warn {{ background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.45); }}
  .callout.fail {{ background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.45); }}
  .callout-title {{ font-weight: 700; color: #fbbf24; margin-bottom: 6px; }}
  .ok-banner {{ background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.4); color: #86efac; padding: 10px 14px; border-radius: 8px; font-size: 14px; }}
  .sync-line {{ margin-top: 10px; font-size: 13px; color: #cbd5e1; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 12px 0; }}
  .tab {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); padding: 7px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  .tab:hover {{ border-color: var(--accent); }}
  .tab.active {{ background: rgba(56,189,248,0.18); border-color: var(--accent); color: #7dd3fc; font-weight: 600; }}
  .vis-pane {{ display: none; }}
  .vis-pane.active {{ display: block; }}
  .vis-pane img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); display: block; }}
  .vis-label {{ font-size: 13px; color: var(--muted); margin-bottom: 6px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>双目数据集体检报告：{_esc(report.dataset_name)}</h1>
    <div class="meta">路径：{_esc(report.dataset_path)} · 生成时间：{_esc(report.generated_at)} · 总大小：{format_bytes(inv.total_bytes)}（{inv.total_files} 个文件）</div>
  </div>
  <div>{_pill(report.overall_status)}</div>
</header>
<main>
  <section>
    <h2>体检结论与告警汇总</h2>
    {findings_html}
  </section>

  <section>
    <h2>5. 肉眼抽检：原图 vs 校正图（水平辅助线 &amp; 特征匹配）</h2>
    {visual_section}
  </section>

  <section>
    <h2>2. 标定模型、参数个数、分辨率与基线（米）</h2>
    {cal_html}
  </section>

  <section>
    <h2>3. 左右视频帧数、编码 / 像素格式与黑边检测</h2>
    {vid_html}
  </section>

  <section>
    <h2>4. 时间戳单位、帧间隔、倒退 / 跳帧与双目同步</h2>
    {ts_html}
  </section>

  <section>
    <h2>1. 目录文件清单与大小统计</h2>
    <table>
      <thead><tr><th>文件 / 目录</th><th>角色 / 聚合统计</th><th class="num">文件数</th><th class="num">大小</th></tr></thead>
      <tbody>{inv_table}</tbody>
    </table>
  </section>
</main>
<script>
function showView(viewName, btn) {{
  document.querySelectorAll('.vis-pane').forEach(el => {{
    el.classList.toggle('active', el.getAttribute('data-view') === viewName);
  }});
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
}}
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
