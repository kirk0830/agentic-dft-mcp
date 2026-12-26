"""W6-3b GPU 轨直调 ``@wired`` MCP 工具门（不经 fastmcp 传输层）。

``abk-gpu`` 环境无 ``fastmcp``（只有 ``build_server`` 依赖它），但 ``_SPEC`` 里的工具函数本身
不依赖 ⇒ 本模块直接调工具函数；``cupy`` 缺失才 skip。
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cupy", reason="GPU 轨直调测试需要 cupy")
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._tools_point_stencil import (  # noqa: E402
    build_point_stencil,
    point_stencil_tables,
    radial_basis_table,
    stencil_gather_points,
    stencil_scatter_points,
)
from adm.session import wave_rows  # noqa: E402
from point_stencil_cases import (  # noqa: E402
    CELL,
    CUTOFF,
    K_CART,
    RADIAL_CUTOFF,
    mixed_points,
    radial_nodes,
    radial_value,
)


def _gpu_ready() -> str | None:
    from adm.scf.planewave_gpu import gpu_available  # noqa: PLC0415

    if not gpu_available():
        return "cupy / CUDA 设备 / cuFFT 不可用"
    return None


@pytest.fixture
def tracks():
    reason = _gpu_ready()
    if reason is not None:
        pytest.skip(reason)
    cpu_id = default_registry().open("threads")
    gpu_id = default_registry().open("gpu")
    default_registry().get(cpu_id).setup(CELL.ravel(), CUTOFF, K_CART)
    default_registry().get(gpu_id).setup(CELL.ravel(), CUTOFF, K_CART)
    try:
        yield cpu_id, gpu_id
    finally:
        default_registry().close(cpu_id)
        default_registry().close(gpu_id)


def _complex_from_payload(payload: dict) -> np.ndarray:
    return np.asarray(payload["real"], dtype=np.float64) + 1j * np.asarray(
        payload["imag"], dtype=np.float64
    )


def test_gpu_point_stencil_matches_threads(tracks: tuple[str, str]) -> None:
    cpu_id, gpu_id = tracks
    session = default_registry().get(cpu_id)
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    points, _ = mixed_points(shape, seed=2027)
    cpu_build = build_point_stencil(cpu_id, points=points)
    gpu_build = build_point_stencil(gpu_id, points=points)
    assert "error" not in cpu_build and "error" not in gpu_build
    cpu_tables = point_stencil_tables(cpu_id, stencil=cpu_build["data"]["stencil"]["token"])
    gpu_tables = point_stencil_tables(gpu_id, stencil=gpu_build["data"]["stencil"]["token"])
    assert np.array_equal(
        np.asarray(cpu_tables["data"]["weights"]), np.asarray(gpu_tables["data"]["weights"])
    )
    assert np.array_equal(
        np.asarray(cpu_tables["data"]["base_index"]), np.asarray(gpu_tables["data"]["base_index"])
    )
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    generator = np.random.default_rng(77)
    psi = generator.normal(size=(2, rows.size)) + 1j * generator.normal(size=(2, rows.size))
    npt = int(np.prod(np.asarray(shape)))
    # grid 空间输出超内联阈值（>4096 元素）时会落会话槽句柄；本对照用单带保持内联可比。
    grid = generator.normal(size=(1, npt)) + 1j * generator.normal(size=(1, npt))
    phi = generator.normal(size=(2, points.shape[0])) + 1j * generator.normal(
        size=(2, points.shape[0])
    )
    for input_space, batch in (("g", psi), ("grid", grid)):
        cpu_gather = stencil_gather_points(
            cpu_id,
            stencil=cpu_build["data"]["stencil"]["token"],
            batch=batch,
            input_space=input_space,
        )
        gpu_gather = stencil_gather_points(
            gpu_id,
            stencil=gpu_build["data"]["stencil"]["token"],
            batch=batch,
            input_space=input_space,
        )
        assert "error" not in cpu_gather and "error" not in gpu_gather
        cpu_values = _complex_from_payload(cpu_gather["data"]["point_values"])
        gpu_values = _complex_from_payload(gpu_gather["data"]["point_values"])
        assert np.max(np.abs(cpu_values - gpu_values)) <= 1e-12
    for output_space, target in (("g", phi), ("grid", phi[0:1])):
        cpu_scatter = stencil_scatter_points(
            cpu_id,
            stencil=cpu_build["data"]["stencil"]["token"],
            point_values=target,
            output_space=output_space,
        )
        gpu_scatter = stencil_scatter_points(
            gpu_id,
            stencil=gpu_build["data"]["stencil"]["token"],
            point_values=target,
            output_space=output_space,
        )
        assert "error" not in cpu_scatter and "error" not in gpu_scatter
        cpu_result = _complex_from_payload(cpu_scatter["data"]["result"])
        gpu_result = _complex_from_payload(gpu_scatter["data"]["result"])
        scale = max(1.0, float(np.max(np.abs(cpu_result))))
        assert np.max(np.abs(cpu_result - gpu_result)) <= 1e-12 * scale
    # 互伴门（GPU 轨内部）：<Wψ, φ>_points == <ψ, W†φ>_G
    gpu_values = stencil_gather_points(
        gpu_id, stencil=gpu_build["data"]["stencil"]["token"], batch=psi, input_space="g"
    )
    gpu_adjoint = stencil_scatter_points(
        gpu_id,
        stencil=gpu_build["data"]["stencil"]["token"],
        point_values=phi,
        output_space="g",
    )
    values = _complex_from_payload(gpu_values["data"]["point_values"])
    applied = _complex_from_payload(gpu_adjoint["data"]["result"])
    left = np.vdot(values, phi)
    right = np.vdot(psi, applied)
    assert abs(left - right) <= 1e-12 * max(1.0, abs(left))


def test_gpu_radial_basis_matches_threads(tracks: tuple[str, str]) -> None:
    cpu_id, gpu_id = tracks
    nodes = radial_nodes()
    values = radial_value(nodes)
    radii = np.linspace(0.4, 3.4, 15)
    direction = np.random.default_rng(91).normal(size=(radii.size, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    offsets = radii[:, None] * direction
    for quantity in ("values", "gradient"):
        for channel in ([], [0, 1]):
            cpu_record = radial_basis_table(
                cpu_id,
                radial_nodes=nodes,
                radial_values=values,
                channel_angular=channel,
                cutoff_radius=RADIAL_CUTOFF,
                quantity=quantity,
                offsets=offsets,
            )
            gpu_record = radial_basis_table(
                gpu_id,
                radial_nodes=nodes,
                radial_values=values,
                channel_angular=channel,
                cutoff_radius=RADIAL_CUTOFF,
                quantity=quantity,
                offsets=offsets,
            )
            assert "error" not in cpu_record and "error" not in gpu_record
            cpu_table = np.asarray(cpu_record["data"]["table"], dtype=np.float64)
            gpu_table = np.asarray(gpu_record["data"]["table"], dtype=np.float64)
            assert cpu_table.shape == gpu_table.shape
            scale = max(1.0, float(np.max(np.abs(cpu_table))))
            assert np.max(np.abs(cpu_table - gpu_table)) <= 1e-12 * scale
    bad = radial_basis_table(
        gpu_id,
        radial_nodes=nodes,
        radial_values=values,
        cutoff_radius=RADIAL_CUTOFF,
        quantity="values",
        radii=radii,
        unit=direction,
        boundary="natural",
    )
    assert "error" in bad
