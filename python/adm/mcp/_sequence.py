"""序列执行器：批量执行 tool 调用列表（录制-重放 PoC）。

只做**引用解析**这一件小事：把 call list 参数里的 ``$prev[i]`` / ``$prev[i].field`` 换成前序
步骤的实际返回值。不含物理、不含调度（调度在 :mod:`adm.mcp._tools_sequence`）。
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["resolve_references"]

#: 引用语法：``$prev[i]``（整份返回 dict）或 ``$prev[i].field`` / ``$prev[i].a.b``
#: （该返回 dict 的字段，支持点号嵌套路径）。
_REF_PATTERN = re.compile(r"\$prev\[(\d+)\]((?:\.\w+)*)")


def resolve_references(args: dict[str, Any], prev_results: list[dict]) -> dict[str, Any]:
    """解析 ``args`` 里的 ``$prev[i].field`` 引用，替换为前序步骤的实际值。

    规则：
    - 字符串里含 ``$prev[`` 即按引用解析；
    - 逗号分隔多个引用 → 拼成 list（如 ``"$prev[0].evals,$prev[1].evals"``）；
    - 单个引用 → 直接取该值（保持原类型，不转字符串）；
    - 非引用字符串/其它类型原样返回。
    """
    resolved: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str) and "$prev[" in value:
            if "," in value:
                refs = [item.strip() for item in value.split(",")]
                resolved[key] = [_resolve_single_ref(ref, prev_results) for ref in refs]
            else:
                resolved[key] = _resolve_single_ref(value.strip(), prev_results)
        else:
            resolved[key] = value
    return resolved


def _resolve_single_ref(ref: str, prev_results: list[dict]) -> Any:
    """解析单个 ``$prev[i]`` / ``$prev[i].field``（可点号嵌套）引用。"""
    match = _REF_PATTERN.fullmatch(ref)
    if not match:
        raise ValueError(f"Invalid reference: {ref}")
    idx = int(match.group(1))
    path = [segment for segment in match.group(2).split(".") if segment]
    if idx >= len(prev_results):
        raise ValueError(
            f"Reference index {idx} out of range (only {len(prev_results)} results)"
        )
    result = prev_results[idx]
    for field in path:
        if not isinstance(result, dict) or field not in result:
            raise ValueError(f"Field {field} not in result {idx}")
        result = result[field]
    return result
