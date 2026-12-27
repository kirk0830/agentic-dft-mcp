"""甘特渲染与落盘：事件 payload → SVG + HTML（matplotlib Agg）+ events JSON（B19 渲染同算法）。

matplotlib 在函数内**延迟 import**（缺包时 :func:`write_artifacts` 如实报 ``render_unavailable``，
不伪造图）；SVG/HTML/events 一律落 scratch 路径回传，不内联（ADR-0056 §3.2 大输出走路径）。
"""

from __future__ import annotations

import json
from pathlib import Path

from .observe import KEY_ROWS

__all__ = ["KIND_STYLE", "render_html", "render_svg", "write_artifacts"]

#: 事件 kind → (颜色, 标记形状)（与 B19 渲染同表）。
KIND_STYLE = {
    "alloc": ("#2ca02c", "^"),
    "reuse-hit": ("#1f77b4", "o"),
    "invalidate": ("#d62728", "x"),
    "release": ("#7f7f7f", "v"),
    "refresh": ("#ff7f0e", "s"),
}


def render_svg(payload: dict, svg_path: Path) -> dict:
    """甘特事件 → SVG（与 B19 渲染同算法；缺 matplotlib 时抛 ``ImportError`` 由调用方兜）。"""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    events = payload["events"]
    rows = list(KEY_ROWS)
    y_of = {name: index for index, name in enumerate(rows)}
    markers = [ev for ev in events if ev.get("buffer") == "_scf_boundary" and ev["kind"] == "marker"]
    max_t = max((float(ev["t"]) for ev in events), default=1.0) or 1e-6
    fig, ax = plt.subplots(figsize=(16, 7.2))
    for step_ev in markers:
        ax.axvline(step_ev["t"], color="#cfcfcf", linewidth=0.6, zorder=0)
        ax.text(step_ev["t"], -0.62, str(step_ev["scf_step"]), fontsize=6,
                ha="center", va="bottom", color="#666666")
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        y = y_of[row]
        row_events = [ev for ev in events if ev.get("buffer") == row and ev["kind"] != "marker"]
        counts[row] = {}
        if not row_events:
            ax.axhspan(y - 0.32, y + 0.32, color="#e6e6e6", hatch="///", zorder=1)
            ax.text(max_t * 0.5, y, "unavailable: no public timestamp/write-event hook (not fabricated)",
                    fontsize=9, ha="center", va="center", color="#555555", zorder=3)
            continue
        first_t = min(float(ev["t"]) for ev in row_events)
        last_t = max(float(ev["t"]) for ev in row_events)
        ax.hlines(y, first_t, last_t, color="#b0b0b0", linewidth=2.0, zorder=1)
        for ev in row_events:
            color, marker = KIND_STYLE.get(ev["kind"], ("#000000", "."))
            ax.scatter([ev["t"]], [y], s=22, c=color, marker=marker, zorder=3, linewidths=0.8)
            counts[row][ev["kind"]] = counts[row].get(ev["kind"], 0) + 1
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_ylim(len(rows) - 0.55, -0.8)
    ax.set_xlim(-max_t * 0.01, max_t * 1.02)
    ax.set_xlabel("time since observer arm (s)")
    ax.set_title(
        "adm cross-step lifecycle Gantt (MCP read-only observer) - "
        f"session={payload.get('session_id')} steps={len(markers)} events={len(events)}"
    )
    handles = [Line2D([0], [0], marker=KIND_STYLE[kind][1], color="w",
                      markerfacecolor=KIND_STYLE[kind][0], markeredgecolor=KIND_STYLE[kind][0],
                      markersize=8, label=kind) for kind in KIND_STYLE]
    ax.legend(handles=handles, loc="upper right", ncol=5, fontsize=8, frameon=True)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.4)
    fig.tight_layout()
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    return {"row_event_counts": counts, "step_count": len(markers), "max_t": max_t}


def render_html(payload: dict, svg_path: Path, html_path: Path, row_counts: dict) -> None:
    """甘特事件 → 单文件 HTML（内嵌 SVG + 逐行计数表 + 事件表；与 B19 同模板）。"""
    import html as html_text  # noqa: PLC0415

    svg_text = svg_path.read_text() if svg_path.exists() else ""
    events = payload["events"]
    rows = [
        "<tr><th>buffer</th>"
        + "".join(f"<th>{html_text.escape(kind)}</th>" for kind in KIND_STYLE)
        + "</tr>"
    ]
    for row in KEY_ROWS:
        counts = row_counts.get(row, {})
        cells = "".join(f"<td>{counts.get(kind, 0)}</td>" for kind in KIND_STYLE)
        rows.append(f"<tr><td>{html_text.escape(row)}</td>{cells}</tr>")
    unavailable = payload.get("unavailable", {})
    event_rows = []
    for ev in events[:600]:
        extra = {key: value for key, value in ev.items()
                 if key not in ("seq", "t", "kind", "buffer", "primitive", "scf_step", "act")}
        event_rows.append(
            "<tr><td>%d</td><td>%.6f</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
            "<td>%s</td></tr>"
            % (
                int(ev["seq"]),
                float(ev["t"]),
                html_text.escape(str(ev["kind"])),
                html_text.escape(str(ev["buffer"])),
                html_text.escape(str(ev["primitive"])),
                html_text.escape(str(ev.get("scf_step"))),
                html_text.escape(str(ev.get("act"))),
                html_text.escape(str(extra)),
            )
        )
    notes = "".join(
        f'<p class="note">{html_text.escape(str(key))}: {html_text.escape(str(value))}</p>'
        for key, value in unavailable.items()
    )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>adm lifecycle Gantt - session {html_text.escape(str(payload.get('session_id')))}</title>
<style>body{{font-family:sans-serif;margin:20px}}table{{border-collapse:collapse;font-size:12px}}
td,th{{border:1px solid #ccc;padding:2px 5px}}th{{background:#f3f3f3}}
.note{{color:#555;font-size:13px}}</style></head><body>
<h1>adm cross-step lifecycle Gantt (MCP read-only observer)</h1>
<p>session=<b>{html_text.escape(str(payload.get('session_id')))}</b>
observer={html_text.escape(str(payload.get('observer')))} steps={len(payload.get('step_boundaries', []))}
events={len(events)} elapsed_s={html_text.escape(str(payload.get('elapsed_s')))}</p>
<div style="overflow-x:auto">{svg_text}</div>
<h2>Event counts per key buffer</h2><table>{''.join(rows)}</table>
{notes}
<h2>Events (first 600 of {len(events)})</h2>
<table><tr><th>seq</th><th>t (s)</th><th>kind</th><th>buffer</th><th>primitive</th><th>scf_step</th>
<th>act</th><th>extra</th></tr>
{''.join(event_rows)}</table>
</body></html>
"""
    html_path.write_text(doc)


def write_artifacts(payload: dict, scratch: Path) -> dict:
    """落盘 events JSON + SVG/HTML 到 scratch；缺 matplotlib 时如实报 unavailable。"""
    scratch.mkdir(parents=True, exist_ok=True)
    events_path = scratch / "gantt_events.json"
    events_path.write_text(json.dumps(payload, indent=1, default=str))
    svg_path = scratch / "gantt.svg"
    html_path = scratch / "gantt.html"
    try:
        info = render_svg(payload, svg_path)
    except ImportError as error:  # 缺 matplotlib：SVG/HTML 不可用（不伪造图）
        return {
            "events_path": str(events_path),
            "svg_path": None,
            "html_path": None,
            "row_event_counts": {},
            "step_count": len(payload.get("step_boundaries", [])),
            "render_unavailable": f"matplotlib 不可用（SVG/HTML 不产出）：{error}",
        }
    render_html(payload, svg_path, html_path, info["row_event_counts"])
    return {
        "events_path": str(events_path),
        "svg_path": str(svg_path),
        "html_path": str(html_path),
        "row_event_counts": info["row_event_counts"],
        "step_count": info["step_count"],
        "render_unavailable": "",
    }
