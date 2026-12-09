"""16a-7-T6 报告包：数据层（summary）+ 渲染层（render）+ CLI（cli）。只重导出。"""

from __future__ import annotations

from .cli import main
from .render import render_grounding, render_markdown
from .summary import build_summary, load_records

__all__ = [
    "build_summary",
    "load_records",
    "main",
    "render_grounding",
    "render_markdown",
]
