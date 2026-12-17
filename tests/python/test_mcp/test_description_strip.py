"""26s tool description 去噪：墓碑注 / ADR / wave / 工单 token 不进入 agent 可见描述。"""

from __future__ import annotations

import re

from adm.mcp import server
from adm.mcp._wiring import _strip_governance, describe_tool, first_paragraph

#: 治理 token 的统一探测式（与 _wiring 的剥离规则同口径）。
GOVERNANCE = re.compile(
    r"〔|〕|ADR-\d+|wave-\d+/[A-Za-z0-9_.\-]+|"
    r"(?<![A-Za-z0-9_.\-])\d{2}[a-z](?:-\d+[a-z]?)?(?![A-Za-z0-9_.\-])"
)


class _DocTarget:
    """第一段含 ADR-0042 与 25e-3b 的说明。

    〔superseded by ADR-0030 A2，2026-12-13：旧注〕
    第二段。
    """


def test_strip_removes_tombstone_refs_and_task_tokens() -> None:
    text = "前〔superseded by ADR-0030 A2，2026-12-13：旧注〕后（ADR-0042 D5，wave-9/20d，25e-3b，26n）"
    cleaned = _strip_governance(text)
    assert cleaned.startswith("前后（") and cleaned.endswith("）")
    assert not GOVERNANCE.search(cleaned)


def test_strip_keeps_physics_notation() -> None:
    text = "容差 1e-5 Bohr，ħ²/2m=1，3e-6 Å"
    assert _strip_governance(text) == text


def test_strip_collapses_excess_blank_lines() -> None:
    assert _strip_governance("a\n\n\n\nb") == "a\n\nb"


def test_first_paragraph_strips_governance() -> None:
    text = first_paragraph(_DocTarget)
    assert text.startswith("第一段")
    assert not GOVERNANCE.search(text)


def test_describe_tool_strips_governance_in_text_and_affordances() -> None:
    text = describe_tool(_DocTarget, ("init_kbproj_vloc_core_tables",))
    assert "可供性" in text
    assert not GOVERNANCE.search(text)


def test_all_registered_descriptions_have_no_governance_tokens() -> None:
    for name in server.TOOL_NAMES:
        text = server.tool_description(name)
        match = GOVERNANCE.search(text)
        assert match is None, f"{name}: {match.group() if match else ''}"
