"""MCP 层性能时间维观测包（ADR-0075 D7）：跨步生命周期甘特 observer + 渲染（只读）。

- :mod:`.sources` —— 既有写点事件/版本/计数器/描述符的只读读取（不建槽、不算新量）。
- :mod:`.observe` —— 只读 :class:`.observe.SessionObserver`（per-instance 包装，可 ``restore``）
  + 会话→observer 表（首次 ``gantt_tool`` 调用即 arm）。
- :mod:`.render` —— 事件 payload → SVG/HTML（matplotlib Agg）+ events JSON 落 scratch。
- :mod:`.flamegraph` —— py-spy 有界子进程火焰图采样 + raw folded 栈热点汇总（复用 B19 算法）。
- :mod:`.scf_driver` —— 代表性 SCF 子进程入口（``py-spy`` 采样目标；与驻留会话解耦）。

本 ``__init__`` 只重导出（ADR-0028 §5：包入口不承载业务逻辑）。
"""

from __future__ import annotations

from .flamegraph import (
    CATEGORIES,
    DURATION_DEFAULT,
    DURATION_MAX,
    FLAMEGRAPH_OBSERVER_NAME,
    HOTSPOT_INLINE_TOP,
    HOTSPOT_TOP,
    RATE_DEFAULT,
    RATE_MAX,
    REPRESENTATIVE_SYSTEM,
    ROUTES,
    SCF_MAX_ITER_CAP,
    SCF_MAX_ITER_DEFAULT,
    SCF_MAX_SECONDS_DEFAULT,
    classify,
    parse_raw,
    py_spy_path,
    sample_flamegraph,
    short_function,
    summarize,
)
from .observe import (
    BUILD_COUNTER_TO_ROW,
    EVENT_INLINE_DEFAULT,
    KEY_ROWS,
    OBSERVER_NAME,
    STEP_BOUNDARY,
    UNAVAILABLE_NOTES,
    UNAVAILABLE_ROWS,
    SessionObserver,
    forget_observer,
    observer_for,
    observer_of,
)
from .render import KIND_STYLE, render_html, render_svg, write_artifacts

__all__ = [
    "BUILD_COUNTER_TO_ROW",
    "CATEGORIES",
    "DURATION_DEFAULT",
    "DURATION_MAX",
    "EVENT_INLINE_DEFAULT",
    "FLAMEGRAPH_OBSERVER_NAME",
    "HOTSPOT_INLINE_TOP",
    "HOTSPOT_TOP",
    "KEY_ROWS",
    "KIND_STYLE",
    "OBSERVER_NAME",
    "RATE_DEFAULT",
    "RATE_MAX",
    "REPRESENTATIVE_SYSTEM",
    "ROUTES",
    "SCF_MAX_ITER_CAP",
    "SCF_MAX_ITER_DEFAULT",
    "SCF_MAX_SECONDS_DEFAULT",
    "STEP_BOUNDARY",
    "UNAVAILABLE_NOTES",
    "UNAVAILABLE_ROWS",
    "SessionObserver",
    "classify",
    "forget_observer",
    "observer_for",
    "observer_of",
    "parse_raw",
    "py_spy_path",
    "render_html",
    "render_svg",
    "sample_flamegraph",
    "short_function",
    "summarize",
    "write_artifacts",
]
