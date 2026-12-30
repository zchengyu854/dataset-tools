"""Batch audit summary renderers: summary.json, summary.csv, and filterable index.html with thumbnails."""

from __future__ import annotations

import csv
from pathlib import Path
from urllib.parse import quote

from dataset_tools.analysis.stereo.models import BatchAuditReport, Severity
from dataset_tools.report._common import html_esc as _esc
from dataset_tools.report.stereo.html_report import encode_image_data_uri


def render_batch_reports(batch: BatchAuditReport, out_dir: Path) -> None:
    """Write summary.json, summary.csv, and interactive index.html with inline preview thumbnails."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. summary.json
    (out_dir / "summary.json").write_text(batch.model_dump_json(indent=2), encoding="utf-8")

    # 2. summary.csv
    fieldnames = [
        "dataset_name",
        "status",
        "total_size_mb",
        "calib_model",
        "baseline_m",
        "resolution",
        "frames_left",
        "frames_right",
        "codec",
        "pixel_format",
        "has_black_border",
        "ts_unit",
        "ts_regressions",
        "ts_jumps",
        "sync_p95_ms",
        "epipolar_median_px",
        "positive_disparity_ratio",
        "findings_summary",
        "report_html_rel",
        "dataset_path",
    ]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in batch.rows:
            d = row.model_dump()
            d["status"] = row.status.value
            writer.writerow({k: d.get(k) for k in fieldnames})

    # 3. index.html with inline preview thumbnails
    rows_html = []
    for r in batch.rows:
        sev_cls = {Severity.PASS: "pass", Severity.WARN: "warn", Severity.FAIL: "fail"}[r.status]
        b_str = f"{r.baseline_m:.4f}" if r.baseline_m is not None else "-"
        bb_str = "有" if r.has_black_border else ("无" if r.has_black_border is False else "-")
        epi_str = f"{r.epipolar_median_px:.2f} px" if r.epipolar_median_px is not None else "-"
        pos_str = (
            f"{r.positive_disparity_ratio * 100:.1f}%"
            if r.positive_disparity_ratio is not None
            else "-"
        )
        href = _esc(quote(r.report_html_rel, safe="/"))
        thumb_uri = encode_image_data_uri(r.preview_image_path, max_width=420, jpeg_quality=82)
        if thumb_uri and r.report_html_rel:
            thumb_cell = f'<a href="{href}" title="点击查看原图/校正图完整报告"><img class="thumb" src="{thumb_uri}" alt="{_esc(r.dataset_name)}" /></a>'
        elif thumb_uri:
            thumb_cell = f'<img class="thumb" src="{thumb_uri}" alt="{_esc(r.dataset_name)}" />'
        else:
            thumb_cell = '<span style="color:#64748b;">无样本图</span>'

        name_cell = (
            f'<a href="{href}">{_esc(r.dataset_name)}</a><br/>'
            f'<a class="detail-btn" href="{href}">查看图文详情 →</a>'
            if r.report_html_rel
            else _esc(r.dataset_name)
        )
        rows_html.append(
            f'<tr data-status="{r.status.value}">'
            f"<td>{name_cell}</td>"
            f"<td>{thumb_cell}</td>"
            f'<td><span class="pill {sev_cls}">{r.status.value}</span></td>'
            f"<td class='num'>{r.total_size_mb:.2f} MB</td>"
            f"<td>{_esc(r.calib_model)}</td>"
            f"<td class='num'>{b_str}</td>"
            f"<td>{_esc(r.resolution)}</td>"
            f"<td class='num'>{_esc(r.frames_left)} / {_esc(r.frames_right)}</td>"
            f"<td><code>{_esc(r.codec)}/{_esc(r.pixel_format)}</code></td>"
            f"<td>{bb_str}</td>"
            f"<td>{_esc(r.ts_unit)} ({r.ts_regressions}/{r.ts_jumps})</td>"
            f"<td class='num'>{_esc(r.sync_p95_ms)}</td>"
            f"<td class='num'>{epi_str}</td>"
            f"<td class='num'>{pos_str}</td>"
            f"<td>{_esc(r.findings_summary)}</td>"
            f"</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Batch Stereo Audit Summary</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:24px 32px; border-bottom:1px solid var(--border); background:#111827; }}
  header h1 {{ margin:0; font-size:22px; }}
  .stats {{ margin-top:8px; color:var(--muted); font-size:14px; display:flex; gap:16px; flex-wrap:wrap; }}
  main {{ padding:24px 32px; overflow-x:auto; }}
  .controls {{ display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap; }}
  button {{ background:#1e293b; color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:6px; cursor:pointer; }}
  button.active {{ border-color:var(--accent); color:#7dd3fc; }}
  input {{ background:#1e293b; color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:6px; min-width:220px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; background:var(--card); border-radius:8px; overflow:hidden; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; vertical-align:middle; }}
  th {{ color:var(--muted); background:rgba(15,23,42,0.6); }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  a {{ color:#7dd3fc; text-decoration:none; font-weight:600; }}
  a:hover {{ text-decoration:underline; }}
  .detail-btn {{ display:inline-block; margin-top:4px; font-size:11px; color:#93c5fd; border:1px solid rgba(56,189,248,0.4); padding:2px 6px; border-radius:4px; }}
  .thumb {{ width:220px; height:auto; border-radius:4px; border:1px solid var(--border); display:block; transition:transform 0.15s ease; }}
  .thumb:hover {{ transform:scale(1.04); border-color:var(--accent); }}
  .pill {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pill.pass {{ background:rgba(34,197,94,0.18); color:#4ade80; }}
  .pill.warn {{ background:rgba(245,158,11,0.18); color:#fbbf24; }}
  .pill.fail {{ background:rgba(239,68,68,0.18); color:#f87171; }}
</style>
</head>
<body>
<header>
  <h1>双目数据集批量体检汇总</h1>
  <div class="stats">
    <span>扫描目录：{_esc(batch.root_path)}</span>
    <span>序列数：{batch.total_sequences}</span>
    <span style="color:#4ade80;">PASS: {batch.pass_count}</span>
    <span style="color:#fbbf24;">WARN: {batch.warn_count}</span>
    <span style="color:#f87171;">FAIL: {batch.fail_count}</span>
  </div>
</header>
<main>
  <div class="controls">
    <button class="active" onclick="filterStatus('ALL', this)">全部 ({batch.total_sequences})</button>
    <button onclick="filterStatus('FAIL', this)">FAIL ({batch.fail_count})</button>
    <button onclick="filterStatus('WARN', this)">WARN ({batch.warn_count})</button>
    <button onclick="filterStatus('PASS', this)">PASS ({batch.pass_count})</button>
    <input type="text" id="searchBox" placeholder="搜索序列名或告警代码..." oninput="applyFilters()" />
  </div>
  <table>
    <thead>
      <tr>
        <th>序列</th><th>校正 / 匹配预览（点击放大）</th><th>状态</th><th class="num">大小</th><th>标定模型</th>
        <th class="num">基线(m)</th><th>分辨率</th><th class="num">帧数(L/R)</th><th>编码/像素</th>
        <th>黑边</th><th>时间戳(倒退/跳帧)</th><th class="num">同步p95(ms)</th>
        <th class="num">|Δy|中位</th><th class="num">正视差</th><th>主要告警</th>
      </tr>
    </thead>
    <tbody id="rows">{''.join(rows_html)}</tbody>
  </table>
</main>
<script>
let currentStatus = 'ALL';
function filterStatus(st, btn) {{
  currentStatus = st;
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  applyFilters();
}}
function applyFilters() {{
  const q = document.getElementById('searchBox').value.toLowerCase();
  document.querySelectorAll('#rows tr').forEach(tr => {{
    const st = tr.getAttribute('data-status');
    const txt = tr.innerText.toLowerCase();
    const okSt = (currentStatus === 'ALL' || st === currentStatus);
    const okQ = (!q || txt.includes(q));
    tr.style.display = (okSt && okQ) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    (out_dir / "index.html").write_text(doc, encoding="utf-8")
