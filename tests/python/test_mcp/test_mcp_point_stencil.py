"""W6-3b G-A / G-B MCP 薄工具直调门（不经 fastmcp，abk-py / abk-gpu 均可跑）。

覆盖：tool 面登记（``TOOL_COUNT=85``）；内联与句柄入参；descriptor 的精确 ``resident_bytes``
与显式读回（ADR-0056 数据面）；与 ``adm.session`` 原语对拍；非法形状 / ``grid_shape`` 与网格失配 /
非有限坐标 / 未知 mode / 未知 token / 非法 space 一律回同构 ``error``。
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._tools_point_stencil import (  # noqa: E402
    build_point_stencil,
    point_stencil_tables,
    radial_basis_table,
    stencil_gather_points,
    stencil_scatter_points,
)
from adm.mcp._wiring import materialise  # noqa: E402
from adm.mcp.server import TOOL_COUNT, TOOL_NAMES  # noqa: E402
from adm.session import Session  # noqa: E402
from point_stencil_cases import (  # noqa: E402
    CELL,
    CUTOFF,
    K_CART,
    RADIAL_CUTOFF,
    mixed_points,
    radial_nodes,
    radial_value,
)

NEW_TOOLS = (
    "build_point_stencil",
    "point_stencil_tables",
    "stencil_gather_points",
    "stencil_scatter_points",
    "radial_basis_table",
)


@pytest.fixture
def session_id():
    ident = default_registry().open("threads")
    session = default_registry().get(ident)
    session.setup(CELL.ravel(), CUTOFF, K_CART)
    try:
        yield ident
    finally:
        default_registry().close(ident)


def _shape(session_id: str) -> tuple[int, int, int]:
    session = default_registry().get(session_id)
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def test_new_tools_registered_in_frozen_surface() -> None:
    assert TOOL_COUNT == 85
    for name in NEW_TOOLS:
        assert name in TOOL_NAMES


def test_stencil_build_tables_and_point_ops(session_id: str) -> None:
    shape = _shape(session_id)
    points, _ = mixed_points(shape, seed=505)
    descriptor = build_point_stencil(session_id, points=points.tolist())
    assert "error" not in descriptor
    stencil = descriptor["data"]["stencil"]
    assert stencil["npoints"] == points.shape[0]
    assert stencil["resident_bytes"] == points.shape[0] * 27 * 8
    token = stencil["token"]
    tables = point_stencil_tables(session_id, stencil=token)
    assert "error" not in tables
    weights = np.asarray(tables["data"]["weights"], dtype=np.float64)
    bases = np.asarray(tables["data"]["base_index"], dtype=np.int64)
    assert weights.shape == (points.shape[0], 24) and bases.shape == (points.shape[0], 3)

    generator = np.random.default_rng(17)
    grid = generator.normal(size=(1, int(np.prod(np.asarray(shape))))) + 1j * generator.normal(
        size=(1, int(np.prod(np.asarray(shape))))
    )
    handle_points = materialise(session_id, "grid_field", grid)
    gathered = stencil_gather_points(
        session_id, stencil=token, batch=handle_points, input_space="grid"
    )
    assert "error" not in gathered
    values = np.asarray(gathered["data"]["point_values"]["real"]) + 1j * np.asarray(
        gathered["data"]["point_values"]["imag"]
    )
    assert values.shape == (1, points.shape[0])
    scattered = stencil_scatter_points(
        session_id,
        stencil=token,
        point_values=gathered["data"]["point_values"],
        output_space="grid",
    )
    assert "error" not in scattered
    assert np.asarray(scattered["data"]["result"]["real"]).shape == (
        1,
        int(np.prod(np.asarray(shape))),
    )


def test_stencil_g_space_chain_matches_session(session_id: str) -> None:
    shape = _shape(session_id)
    points, _ = mixed_points(shape, seed=606)
    session = default_registry().get(session_id)
    from adm.session import wave_rows  # noqa: PLC0415

    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    descriptor = build_point_stencil(session_id, points=points)
    token = descriptor["data"]["stencil"]["token"]
    generator = np.random.default_rng(23)
    psi = generator.normal(size=(2, rows.size)) + 1j * generator.normal(size=(2, rows.size))
    gathered = stencil_gather_points(session_id, stencil=token, batch=psi, ik=0, input_space="g")
    assert "error" not in gathered
    phi = generator.normal(size=(2, points.shape[0])) + 1j * generator.normal(
        size=(2, points.shape[0])
    )
    adjoint = stencil_scatter_points(
        session_id, stencil=token, point_values=phi, ik=0, output_space="g"
    )
    assert "error" not in adjoint
    values = np.asarray(gathered["data"]["point_values"]["real"]) + 1j * np.asarray(
        gathered["data"]["point_values"]["imag"]
    )
    applied = np.asarray(adjoint["data"]["result"]["real"]) + 1j * np.asarray(
        adjoint["data"]["result"]["imag"]
    )
    left = np.vdot(values, phi)
    right = np.vdot(psi, applied)
    assert abs(left - right) <= 1e-12 * max(1.0, abs(left))


def test_radial_basis_tool_values_and_gradient(session_id: str) -> None:
    nodes = radial_nodes()
    values = radial_value(nodes)
    radii = np.linspace(0.4, 3.2, 11)
    direction = np.random.default_rng(31).normal(size=(radii.size, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    offsets = radii[:, None] * direction
    value_table = radial_basis_table(
        session_id,
        radial_nodes=nodes,
        radial_values=values,
        channel_angular=[0, 1],
        cutoff_radius=RADIAL_CUTOFF,
        quantity="values",
        offsets=offsets,
    )
    assert "error" not in value_table
    table = np.asarray(value_table["data"]["table"], dtype=np.float64)
    assert table.shape == (4, radii.size)
    assert value_table["diagnostics"]["nrows"] == 4
    assert np.max(np.abs(table[0] - radial_value(radii) / np.sqrt(4.0 * np.pi))) <= 1e-6
    radial_direction = direction
    gradient = radial_basis_table(
        session_id,
        radial_nodes=materialise(session_id, "radial_nodes", nodes),
        radial_values=materialise(session_id, "radial_values", values),
        channel_angular=[0],
        cutoff_radius=RADIAL_CUTOFF,
        quantity="gradient",
        radii=radii,
        unit=radial_direction,
    )
    assert "error" not in gradient
    assert np.asarray(gradient["data"]["table"], dtype=np.float64).shape == (3, radii.size)


def test_bad_arguments_return_isomorphic_error(session_id: str) -> None:
    shape = _shape(session_id)
    points = np.zeros((4, 3), dtype=np.float64)
    bad_shape = build_point_stencil(session_id, points=np.zeros((4, 2)))
    assert "error" in bad_shape
    bad_nonfinite = build_point_stencil(session_id, points=np.full((4, 3), np.inf))
    assert "error" in bad_nonfinite
    bad_mode = build_point_stencil(session_id, points=points, mode="select")
    assert "error" in bad_mode
    bad_grid = build_point_stencil(
        session_id, points=points, grid_shape=[shape[0] + 1, shape[1], shape[2]]
    )
    assert "error" in bad_grid
    descriptor = build_point_stencil(session_id, points=points)
    token = descriptor["data"]["stencil"]["token"]
    bad_space = stencil_gather_points(
        session_id, stencil=token, batch=np.zeros((1, 4)), input_space="k"
    )
    assert "error" in bad_space
    bad_token = stencil_gather_points(
        session_id, stencil="ps-missing", batch=np.zeros((1, 4), dtype=np.complex128)
    )
    assert "error" in bad_token
    bad_cutoff = radial_basis_table(
        session_id,
        radial_nodes=radial_nodes(),
        radial_values=radial_value(radial_nodes()),
        cutoff_radius=-1.0,
        radii=np.array([1.0]),
        unit=np.array([[0.0, 0.0, 1.0]]),
    )
    assert "error" in bad_cutoff
    tiny_id = default_registry().open("threads")
    try:
        default_registry().get(tiny_id).setup(np.diag([2.0, 2.0, 2.0]).ravel(), 0.2, K_CART)
        small_grid = build_point_stencil(tiny_id, points=points)
        assert "error" in small_grid, "每轴网格点数 < 8 须显式拒绝（8 节点位移 −3..+4 需互异）"
    finally:
        default_registry().close(tiny_id)
    both = radial_basis_table(
        session_id,
        radial_nodes=radial_nodes(),
        radial_values=radial_value(radial_nodes()),
        cutoff_radius=RADIAL_CUTOFF,
        radii=np.array([1.0]),
        unit=np.array([[0.0, 0.0, 1.0]]),
        offsets=np.array([[0.0, 0.0, 1.0]]),
    )
    assert "error" in both
