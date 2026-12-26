"""W6-3a G-C/G-D MCP 薄工具直调门（不经 fastmcp，abk-gpu/abk-py 均可跑）。"""

from __future__ import annotations

import numpy as np
import pytest

from adm.mcp._registry import default_registry
from adm.mcp._tools_generic_ops import (
    field_form_factor_force,
    quadratic_form_contract,
    quadratic_form_value,
)
from adm.mcp._wiring import materialise
from adm.mcp.server import TOOL_COUNT, TOOL_NAMES
from generic_contraction_cases import (
    G_D_ENERGY_NOTE,
    make_gc_case,
    make_gd_case,
    reference_gc_contract,
    reference_gc_value,
    reference_gd_force_energy,
)

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")


@pytest.fixture
def session_id():
    ident = default_registry().open("threads")
    try:
        yield ident
    finally:
        default_registry().close(ident)


def test_new_tools_registered_in_frozen_surface() -> None:
    assert TOOL_COUNT == 85
    for name in ("quadratic_form_contract", "quadratic_form_value", "field_form_factor_force"):
        assert name in TOOL_NAMES


def test_gc_tools_inline_and_handles(session_id: str) -> None:
    case = make_gc_case(3)
    handles = {
        key: materialise(session_id, key, case[key])
        for key in ("projection", "projection_gradient", "block_data", "block_offsets",
                    "atom_of_column", "band_weights")
    }
    energy = quadratic_form_value(
        session_id,
        projection=handles["projection"],
        block_data=handles["block_data"],
        block_offsets=handles["block_offsets"],
        band_weights=handles["band_weights"],
        normalization=case["normalization"],
    )
    force = quadratic_form_contract(
        session_id,
        projection=handles["projection"],
        projection_gradient=handles["projection_gradient"],
        block_data=handles["block_data"],
        block_offsets=handles["block_offsets"],
        atom_of_column=handles["atom_of_column"],
        band_weights=handles["band_weights"],
        normalization=case["normalization"],
        natom=case["natom"],
        ncomp=3,
    )
    assert "error" not in energy and "error" not in force
    assert abs(energy["data"]["energy"] - reference_gc_value(case)) <= 1e-12
    assert np.max(np.abs(np.asarray(force["data"]["force"]) - reference_gc_contract(case))) <= 1e-12
    # 内联数组形式同样成立
    inline = quadratic_form_value(
        session_id,
        projection=case["projection"],
        block_data=case["block_data"],
        block_offsets=case["block_offsets"].tolist(),
        band_weights=case["band_weights"],
        normalization=case["normalization"],
    )
    assert "error" not in inline
    assert abs(inline["data"]["energy"] - reference_gc_value(case)) <= 1e-12


def test_gd_tool_inline_and_handles(session_id: str) -> None:
    case = make_gd_case()
    field_handle = materialise(session_id, "field_g", case["field_g"])
    form_handles = [
        materialise(session_id, f"form_factor_{index}", term["form_factor"])
        for index, term in enumerate(case["terms"])
    ]
    terms = [
        {"atom_indices": term["atom_indices"].tolist(), "form_factor": form_handles[index]}
        for index, term in enumerate(case["terms"])
    ]
    result = field_form_factor_force(
        session_id, field_g=field_handle, terms=terms, natom=case["natom"],
        volume=case["volume"], g_cart=case["g_cart"], normalization=case["normalization"],
        positions=case["positions"],
    )
    assert "error" not in result
    expected_force, expected_energy = reference_gd_force_energy(
        case["positions"], case["g_cart"], case["field_g"], case["terms"],
        case["volume"], case["normalization"],
    )
    assert abs(result["data"]["energy"] - expected_energy) <= 1e-12 * max(1.0, abs(expected_energy))
    assert np.max(np.abs(np.asarray(result["data"]["force"]) - expected_force)) <= 1e-12
    assert G_D_ENERGY_NOTE.startswith("E =")


def test_bad_arguments_return_isomorphic_error(session_id: str) -> None:
    gc = make_gc_case(3)
    bad_offsets = quadratic_form_value(
        session_id, projection=gc["projection"], block_data=gc["block_data"],
        block_offsets=[0, 3, 6], band_weights=gc["band_weights"],
    )
    assert "error" in bad_offsets
    bad_columns = quadratic_form_contract(
        session_id, projection=gc["projection"], projection_gradient=gc["projection_gradient"],
        block_data=gc["block_data"], block_offsets=gc["block_offsets"],
        atom_of_column=[0, 9, 0, 1, 0], band_weights=gc["band_weights"],
        natom=gc["natom"], ncomp=3,
    )
    assert "error" in bad_columns
    gd = make_gd_case()
    bad_volume = field_form_factor_force(
        session_id, field_g=gd["field_g"], terms=gd["terms"], natom=gd["natom"], volume=-1.0,
        g_cart=gd["g_cart"], positions=gd["positions"],
    )
    assert "error" in bad_volume
    bad_terms = field_form_factor_force(
        session_id, field_g=gd["field_g"], terms=[], natom=gd["natom"], volume=gd["volume"],
        g_cart=gd["g_cart"], positions=gd["positions"],
    )
    assert "error" in bad_terms
