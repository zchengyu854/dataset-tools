"""Shared terminal and HTML formatting helpers for reports."""

from __future__ import annotations

import html
from collections.abc import Sequence

from rich.table import Table

from dataset_tools.common.findings import Severity

_BADGES = {
    Severity.PASS: "[bold green]PASS[/bold green]",
    Severity.WARN: "[bold yellow]WARN[/bold yellow]",
    Severity.FAIL: "[bold red]FAIL[/bold red]",
}


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def severity_badge(sev: Severity) -> str:
    return _BADGES.get(sev, "[bold red]FAIL[/bold red]")


def html_esc(val: object) -> str:
    return html.escape(str(val) if val is not None else "-")


def make_table(
    title: str | None,
    columns: Sequence[tuple[str, dict[str, object]] | str],
    header_style: str = "bold cyan",
) -> Table:
    table = Table(title=title, show_header=True, header_style=header_style)
    for col in columns:
        if isinstance(col, str):
            table.add_column(col)
        else:
            table.add_column(col[0], **col[1])  # type: ignore[arg-type]
    return table
