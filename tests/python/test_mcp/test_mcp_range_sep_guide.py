"""W6-4（ADR-0085 A3.4）：``SERVER_INSTRUCTIONS`` 新段、公开配方文档单源与 resource 接线门。

不 import ``fastmcp``（abk-gpu 无该依赖也能收集）：resource 接线用最小 stub 记录
``@mcp.resource`` 的装饰参数并直接调用被装饰函数；真 fastmcp ``Client`` 读回在
``test_resources.py``（该文件顶层 ``importorskip("fastmcp")``）。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from adm.mcp._range_sep_guide import (
    BASE_SERVER_INSTRUCTIONS,
    RANGE_SEP_INSTRUCTIONS,
    RANGE_SEP_RECIPE_GUIDE,
)
from adm.mcp._resources import register_resources
from adm.mcp.server import SERVER_INSTRUCTIONS, TOOL_NAMES

REPO_ROOT = Path(__file__).resolve().parents[3]
GUIDE_PATH = REPO_ROOT / "docs" / "range-separated-operators.md"
NEW_RESOURCE_URI = "adm://range-separation-guide"
SCF_RESOURCE_URI = "adm://scf-physics-guide"

#: 文档与 instruction 里点名的工具（必须在 ``TOOL_NAMES`` 中真实存在，禁编造名字）。
MENTIONED_TOOLS = (
    "build_point_stencil",
    "point_stencil_tables",
    "stencil_gather_points",
    "stencil_scatter_points",
    "radial_basis_table",
    "quadratic_form_value",
    "quadratic_form_contract",
    "field_form_factor_force",
    "integrate_boxes",
    "upload_wave_to_boxes",
    "interpolate_grid",
    "inspect_field",
    "push_field",
    "edit_operator_expression",
    "hpsi",
    "eigensolve",
    "calc_energy",
    "forces",
    "calc_stress",
    "allocate_boxes",
    "init_box_cache",
    "init_vloc_lr_g",
    "calc_vh_vloc_vxc",
    "potential_grid",
    "save_mod",
    "load_mod",
    "read_upf",
    "make_mp_kmesh",
    "calc_vnn",
    "setup",
    "init_session",
    "allocate_eigensolve",
    "allocate_kb",
    "allocate_rho",
    "allocate_potential",
    "allocate_forces",
    "allocate_stress",
    "set_positions_charges",
    "init_pwproj_tables",
    "init_kbproj_vloc_core_tables",
    "init_gplusk_ekin_kb",
    "init_rho_from_atomic",
    "init_wfc",
)


class _StubMcp:
    """最小 ``@mcp.resource`` 记录器（零 fastmcp 依赖）。"""

    def __init__(self) -> None:
        self.entries: dict[str, dict] = {}

    def resource(self, uri: str, **kwargs: object):
        def decorate(func):
            self.entries[uri] = {"kwargs": dict(kwargs), "func": func}
            return func

        return decorate


def test_range_sep_instructions_line_budget_and_composition() -> None:
    """新段 ≤25 行；``SERVER_INSTRUCTIONS`` = 基础段 + 两换行 + 新段，且保留原有关键提示。"""
    assert len(RANGE_SEP_INSTRUCTIONS.splitlines()) <= 25
    assert SERVER_INSTRUCTIONS == BASE_SERVER_INSTRUCTIONS + "\n\n" + RANGE_SEP_INSTRUCTIONS
    # 基础段未丢（既有 schedule/affordance 门依赖的文案）
    for needle in ("get_davidson_conv_thr", "calc_density_residual_energy", "save_mod", "load_mod"):
        assert needle in BASE_SERVER_INSTRUCTIONS
    # 新段覆盖 A3.4.1 四点
    for needle in (
        'strategy="box"',
        "kb_strategy",
        "box_uniform",
        "box_spherical",
        "allocate_boxes",
        "init_box_cache",
        "init_vloc_lr_g",
        "calc_vh_vloc_vxc",
        "build_point_stencil",
        "stencil_gather_points",
        "stencil_scatter_points",
        "radial_basis_table",
        "quadratic_form_contract",
        "field_form_factor_force",
        "custom_contribution",
        "adm://range-separation-guide",
        "docs/range-separated-operators.md",
        "互斥",
        "nspin=2",
        "Γ-only",
    ):
        assert needle in RANGE_SEP_INSTRUCTIONS, needle


def test_docs_file_matches_constant_verbatim() -> None:
    """``docs/range-separated-operators.md`` 与 ``RANGE_SEP_RECIPE_GUIDE`` 逐字相等（单源）。"""
    assert GUIDE_PATH.exists(), GUIDE_PATH
    text = GUIDE_PATH.read_text(encoding="utf-8")
    assert text == RANGE_SEP_RECIPE_GUIDE
    assert text.startswith("# 原子中心算子的掩码范围分离实现指南")
    # 机制 H 偏差数字（原样字面量，禁改写/抹掉）
    for number in ("2.27e-2", "2.9%", "0.406", "52%", "1.07–1.08e-3", "2.36–2.39e-3", "91%"):
        assert number in text, number
    # 三轨实测账（通信字节/紧凑表字节/D2H 字节）
    for number in ("8.50×", "6.80×", "216 B", "48 B", "2.1e-16", "1.0e-8–1.22e-6", "6.0e-10–1.07e-9"):
        assert number in text, number
    # 四条不变量与三轨工程范式章节存在
    for heading in ("四条核心不变量", "三轨高性能工程范式", "机制 H", "性能实测参考", "通用积木"):
        assert heading in text, heading


def test_guide_mentions_only_existing_tools() -> None:
    """配方文档点名的每个工具都在真实 ``TOOL_NAMES`` 里（禁编造工具名）。"""
    assert len(TOOL_NAMES) == 85
    for name in MENTIONED_TOOLS:
        assert name in TOOL_NAMES, name
        assert name in RANGE_SEP_RECIPE_GUIDE, name
    # README 文档地图链接到公开文档（生产文档入口）
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/range-separated-operators.md" in readme


def test_resource_wiring_stub() -> None:
    """``register_resources`` 注册两个唯一 URI 的 resource；新 resource 返回配方文档。"""
    stub = _StubMcp()
    register_resources(stub)
    assert set(stub.entries) == {SCF_RESOURCE_URI, NEW_RESOURCE_URI}
    entry = stub.entries[NEW_RESOURCE_URI]
    assert entry["kwargs"]["name"] == "原子中心算子范围分离实现指南"
    assert entry["kwargs"]["mime_type"] == "text/markdown"
    assert "range-separation" in entry["kwargs"]["tags"]
    assert "box" in entry["kwargs"]["tags"]
    text = asyncio.run(entry["func"]())
    assert text == RANGE_SEP_RECIPE_GUIDE
    scf_text = asyncio.run(stub.entries[SCF_RESOURCE_URI]["func"]())
    assert "SCF 自洽场物理指南" in scf_text
