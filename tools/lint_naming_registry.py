"""注册表与豁免表加载：markdown 表格解析（ADR-0028 §2 包化子模块，自 tools/lint_naming.py 搬移）。"""

from __future__ import annotations

import re
from pathlib import Path

from lint_naming_model import ExemptionRow


# ----------------------------------------------------------------------------------
# 注册表与豁免表
# ----------------------------------------------------------------------------------


#: 分列符 = 未转义的 ASCII `|`。负向后顾排除 markdown 单元格内的 `\|`
#: （如 bra-ket 记号 `\|β_i Y_lm⟩⟨β_j Y_lm\|`）；Unicode 竖线（∣ U+2223 等）本就不是分列符。
RE_TABLE_DELIM = re.compile(r"(?<!\\)\|")


def _table_cells(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    cells = RE_TABLE_DELIM.split(stripped)
    # 行首的 `|` 造出一个前导空元素；尾随的 `|` 同理。只丢弃这两个边界元素，不丢弃
    # 单元格内的空内容（如备注列留空），因此按"未转义分列符"的位置判断而非 strip("|")。
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return [cell.strip() for cell in cells]


def load_abbreviations(path: Path) -> tuple[frozenset, list[str]]:
    """从 abbreviations.md 读已登记缩写（首列 token + 状态列含"已登记"）。"""
    registered: set[str] = set()
    warnings: list[str] = []
    current_section = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            current_section = raw
            continue
        cells = _table_cells(raw)
        if len(cells) < 4:
            continue
        token = cells[0]
        if token in ("缩写",) or set(token) <= set("-: "):
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token):
            continue
        if "已登记" not in cells[3]:
            continue
        if "豁免" in current_section:
            continue
        registered.add(token.lower())
    if not registered:
        warnings.append(f"{path}: 未解析到任何已登记缩写（表头/状态列格式变了？）")
    return frozenset(registered), warnings


def load_exemptions(path: Path) -> tuple[list[ExemptionRow], list[str]]:
    if not path.exists():
        return [], [f"{path}: 不存在，按空豁免表处理"]
    rows: list[ExemptionRow] = []
    warnings: list[str] = []
    for index, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        cells = _table_cells(raw)
        if len(cells) < 5:
            continue
        identifier = cells[0]
        if identifier == "标识符" or set(identifier) <= set("-: "):
            continue
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
            continue
        checks = frozenset(part for part in re.split(r"[,;\s]+", cells[1]) if part)
        rows.append(
            ExemptionRow(
                identifier=identifier,
                checks=checks,
                reason=cells[2],
                approver=cells[3],
                date=cells[4],
                path=str(path),
                line=index,
            )
        )
    for row in rows:
        if not row.valid:
            warnings.append(f"{row.path}:{row.line}: 豁免行缺理由/批准人/日期，视为无效")
    return rows, warnings
