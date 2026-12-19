"""wave-21/W3+W6：MCP 网格/谱原语端到端（注册 / affordance / 两相句柄协议 / 调用 / 大输出）。

走 in-process fastmcp Client（与 ``test_mcp_server.py`` 同一套：``enable_all_groups`` fixture 让
server 看全量 tool 面）。数值只做小例（不跑 SCF）：复场手算内积、复场插值节点值、句柄复用、
大输出落会话槽。

导入顺序：``numpy`` 先于 ``adm``（与 ``test_mcp_server.py`` 同一理由）。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import _SPEC, TOOL_NAMES, build_server  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


@pytest.fixture(scope="module")
def grid_session():
    """只建会话（不 setup）：两个网格原语只吃入参数组，不依赖驻留场。"""

    async def open_session() -> str:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            return str(opened["context"]["session_id"])

    session_id = _run(open_session)
    yield session_id
    close_all_sessions()


def test_grid_tools_registered_in_kernel_group() -> None:
    assert {"integrate_boxes", "interpolate_grid"} <= set(TOOL_NAMES)
    assert _SPEC["integrate_boxes"][3] == "kernel"
    assert _SPEC["interpolate_grid"][3] == "kernel"
    assert _SPEC["integrate_boxes"][2]  # 非空可供性
    assert _SPEC["interpolate_grid"][2]


def test_grid_tools_descriptions_carry_affordance_and_physics() -> None:
    async def scenario() -> dict[str, str]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return {
                "integrate_boxes": bridge.describe("integrate_boxes"),
                "interpolate_grid": bridge.describe("interpolate_grid"),
            }

    descriptions = _run(scenario)
    for name, text in descriptions.items():
        assert text.strip(), f"{name} 没有 description"
        assert "可供性" in text, f"{name} 缺可供性摘要"
    assert "conj" in descriptions["integrate_boxes"]
    assert "1/Ω" in descriptions["integrate_boxes"]
    assert "周期" in descriptions["interpolate_grid"]
    assert "interpolator" in descriptions["interpolate_grid"]


def test_integrate_boxes_tool_call_real_and_complex(grid_session: str) -> None:
    session_id = grid_session

    async def scenario() -> tuple[dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            complex_record = await bridge.call(
                "integrate_boxes",
                session_id=session_id,
                points=[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
                weights=[[2.0, 3.0]],
                f_values=[{"real": [1.0, 3.0], "imag": [2.0, -1.0]}],
                g_values=[{"real": [2.0, 1.0], "imag": [-1.0, 2.0]}],
            )
            real_record = await bridge.call(
                "integrate_boxes",
                session_id=session_id,
                points=[[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]],
                weights=[[0.5, 1.5]],
                f_values=[[2.0, -1.0]],
                g_values=[[3.0, 4.0]],
            )
            missing = await bridge.call(
                "integrate_boxes", session_id=session_id, points=[[[0.0, 0.0, 0.0]]]
            )
            return complex_record, real_record, missing

    complex_record, real_record, missing = _run(scenario)
    assert complex_record["diagnostics"]["box_count"] == 1
    assert complex_record["diagnostics"]["scalar_kind"] == "complex128"
    assert complex_record["diagnostics"]["conjugation"] == "first_argument"
    assert complex_record["data"]["box_integrals"] == {
        "real": [3.0],
        "imag": [11.0],
    }  # 手算：conj(1+2i)(2−i)·2 + conj(3−i)(1+2i)·3 = 3+11i
    assert real_record["diagnostics"]["scalar_kind"] == "float64"
    assert real_record["data"]["box_integrals"] == [-3.0]
    assert "error" in missing and missing["error"]["code"] == "bad_argument"
    assert missing["affordances"]


def test_interpolate_grid_tool_builds_then_reuses_handle(grid_session: str) -> None:
    session_id = grid_session
    cell = np.diag([4.0, 4.0, 4.0])
    indices = np.arange(4, dtype=np.float64)
    real_values = np.broadcast_to(indices[:, None, None], (4, 4, 4)).copy()
    imag_values = np.broadcast_to(indices[None, None, :], (4, 4, 4)).copy()
    # 分数坐标 (i/4, 0, k/4) → 笛卡尔（cell 为 4·I）⇒ 节点值实部 i、虚部 k。
    node_queries = np.array([[i, 0.0, k] for i in (0, 1, 2, 3) for k in (0, 1, 2, 3)])
    expected_real = np.array([i for i in (0, 1, 2, 3) for _ in (0, 1, 2, 3)], dtype=np.float64)
    expected_imag = np.array([k for _ in (0, 1, 2, 3) for k in (0, 1, 2, 3)], dtype=np.float64)

    async def scenario() -> tuple[dict, dict, dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            built = await bridge.call(
                "interpolate_grid",
                session_id=session_id,
                points=node_queries.tolist(),
                values={"real": real_values.tolist(), "imag": imag_values.tolist()},
                cell=cell.tolist(),
            )
            handle = built["handles"]["interpolator"]
            reused = await bridge.call(
                "interpolate_grid",
                session_id=session_id,
                points=node_queries[:4].tolist(),
                interpolator=handle,
            )
            conflicting = await bridge.call(
                "interpolate_grid",
                session_id=session_id,
                points=node_queries[:1].tolist(),
                values={"real": real_values.tolist(), "imag": imag_values.tolist()},
                cell=cell.tolist(),
                interpolator=handle,
            )
            missing = await bridge.call(
                "interpolate_grid", session_id=session_id, points=node_queries[:1].tolist()
            )
            large_points = np.random.default_rng(7).random((5000, 3)) * 4.0
            large = await bridge.call(
                "interpolate_grid",
                session_id=session_id,
                points=large_points.tolist(),
                interpolator=handle,
            )
            return built, reused, conflicting, missing, large

    built, reused, conflicting, missing, large = _run(scenario)
    assert built["diagnostics"]["handle_source"] == "built"
    assert built["diagnostics"]["scalar_kind"] == "complex128"
    assert built["handles"]["interpolator"].startswith("buf://prep/")
    payload = built["data"]["interpolated_grid"]
    assert np.array_equal(np.asarray(payload["real"]), expected_real)
    assert np.array_equal(np.asarray(payload["imag"]), expected_imag)

    assert reused["diagnostics"]["handle_source"] == "reused"
    assert reused["handles"]["interpolator"] == built["handles"]["interpolator"]
    reused_payload = reused["data"]["interpolated_grid"]
    assert np.array_equal(np.asarray(reused_payload["real"]), expected_real[:4])
    assert np.array_equal(np.asarray(reused_payload["imag"]), expected_imag[:4])

    assert conflicting["error"]["code"] == "bad_argument"
    assert missing["error"]["code"] == "bad_argument"
    # 大输出（5000 点 > 4096 内联阈值）落既有会话槽并回句柄，data 置 None。
    assert large["data"]["interpolated_grid"] is None
    assert large["handles"]["interpolated_grid"] == f"buf://session/{session_id}/interpolated_grid"


# --------------------------------------------------------------------------------------
# wave-21/W6：谱求和 spectral_sum + 球格点构造 build_spherical_grid 独立暴露
# --------------------------------------------------------------------------------------


def test_spectral_and_spherical_grid_tools_registered_in_kernel_group() -> None:
    assert {"spectral_sum", "build_spherical_grid"} <= set(TOOL_NAMES)
    assert _SPEC["spectral_sum"][3] == "kernel"
    assert _SPEC["build_spherical_grid"][3] == "kernel"
    assert _SPEC["spectral_sum"][2] == ("integrate_boxes",)
    assert _SPEC["build_spherical_grid"][2] == ("spectral_sum", "integrate_boxes")


def test_spectral_and_spherical_grid_descriptions_are_honest() -> None:
    async def scenario() -> dict[str, str]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return {
                "spectral_sum": bridge.describe("spectral_sum"),
                "build_spherical_grid": bridge.describe("build_spherical_grid"),
            }

    descriptions = _run(scenario)
    for name, text in descriptions.items():
        assert text.strip(), f"{name} 没有 description"
        assert "可供性" in text, f"{name} 缺可供性摘要"
    spectral = descriptions["spectral_sum"]
    assert "1/√Ω" in spectral
    assert "integrate_boxes" in spectral
    spherical = descriptions["build_spherical_grid"]
    assert "Treutler" in spherical and "Fejér" in spherical
    assert "r²" in spherical and "5e-7" in spherical
    assert "spectral_sum" in spherical and "integrate_boxes" in spherical


def test_spectral_sum_tool_call_and_negative_cases(grid_session: str) -> None:
    session_id = grid_session
    coefficients = np.array(
        [[1.0 + 0.0j, 2.0 + 1.0j], [0.0 + 1.0j, -1.0 + 0.0j]], dtype=np.complex128
    )
    g_vectors = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    points = np.array([[0.0, 0.0, 0.0], [np.pi, 0.0, 0.0]], dtype=np.float64)
    phases = np.exp(1j * (points @ g_vectors.T))
    expected = np.einsum("bg,pg->bp", coefficients, phases)

    async def scenario() -> tuple[dict, dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            called = await bridge.call(
                "spectral_sum",
                session_id=session_id,
                coefficients={
                    "real": coefficients.real.tolist(),
                    "imag": coefficients.imag.tolist(),
                },
                g_vectors=g_vectors.tolist(),
                points=points.tolist(),
            )
            bad_shape = await bridge.call(
                "spectral_sum",
                session_id=session_id,
                coefficients={
                    "real": coefficients.real.tolist(),
                    "imag": coefficients.imag.tolist(),
                },
                g_vectors=np.zeros((3, 3)).tolist(),
                points=points.tolist(),
            )
            bad_dtype = await bridge.call(
                "spectral_sum",
                session_id=session_id,
                coefficients=[[1.0, 2.0]],
                g_vectors=[[0.0, 0.0, 0.0]],
                points=[[0.0, 0.0, 0.0]],
            )
            missing = await bridge.call(
                "spectral_sum", session_id=session_id, coefficients=[[1.0]]
            )
            return called, bad_shape, bad_dtype, missing

    called, bad_shape, bad_dtype, missing = _run(scenario)
    payload = called["data"]["spectral_values"]
    got = np.asarray(payload["real"]) + 1j * np.asarray(payload["imag"])
    assert got.shape == expected.shape == (2, 2)
    assert np.allclose(got, expected, atol=1e-14, rtol=0.0)
    assert called["diagnostics"]["nbands"] == 2
    assert called["diagnostics"]["ng"] == 2
    assert called["diagnostics"]["n_points"] == 2
    for record in (bad_shape, bad_dtype, missing):
        assert record["error"]["code"] in {"primitive_error", "bad_argument"}
        assert record["affordances"]


def test_build_spherical_grid_tool_call_and_large_output_handles(grid_session: str) -> None:
    session_id = grid_session

    async def scenario() -> tuple[dict, dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            small = await bridge.call(
                "build_spherical_grid",
                session_id=session_id,
                radial_order=2,
                angular_order=3,
                outer_radius=2.5,
            )
            large = await bridge.call(
                "build_spherical_grid",
                session_id=session_id,
                radial_order=50,
                angular_order=17,
                outer_radius=4.0,
            )
            chained = await bridge.call(
                "spectral_sum",
                session_id=session_id,
                coefficients={"real": [[2.0]], "imag": [[0.0]]},
                g_vectors=[[0.0, 0.0, 0.0]],
                points=large["handles"]["spherical_points"],
            )
            bad = await bridge.call(
                "build_spherical_grid",
                session_id=session_id,
                radial_order=0,
                angular_order=3,
                outer_radius=2.5,
            )
            return small, large, chained, bad

    small, large, chained, bad = _run(scenario)
    assert small["diagnostics"]["point_count"] == 12
    points = np.asarray(small["data"]["spherical_points"])
    weights = np.asarray(small["data"]["spherical_weights"])
    assert points.shape == (12, 3)
    assert weights.shape == (12,)
    # 小输出全部内联：不产生槽句柄
    assert "spherical_points" not in small["handles"]
    assert "spherical_weights" not in small["handles"]

    assert large["data"]["spherical_points"] is None
    assert large["data"]["spherical_weights"] is None
    assert large["handles"]["spherical_points"] == (
        f"buf://session/{session_id}/spherical_points"
    )
    assert large["handles"]["spherical_weights"] == (
        f"buf://session/{session_id}/spherical_weights"
    )
    # 大输出 points 句柄作为 spectral_sum 的数组入参复用：G=0 ⇒ ψ 恒等于系数 2。
    assert chained["data"]["spectral_values"] is None
    assert chained["handles"]["spectral_values"] == (
        f"buf://session/{session_id}/spectral_values"
    )
    assert chained["diagnostics"]["n_points"] == 5500
    assert bad["error"]["code"] in {"primitive_error", "bad_argument"}
    assert bad["affordances"]
