"""wave-22/B8：盒原语 MCP tool 表面注册 / 描述 / 六 tool 数值对照（逐位 vs session 直接调用）。

Prerequisites（``init_pwproj_tables`` / ``init_box_cache`` / ``init_box_fft`` /
``init_box_spectral``）尚无 MCP tool，沿 ``test_mcp_server_box_cache.py`` 先例经 session
原语备料；被测六条 workflow 步骤本身全部走 MCP ``tools/call``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（盒格点/FFT/NUFFT 核）")

from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

from adm.mcp.server import _SPEC, TOOL_NAMES, build_server  # noqa: E402
from box_mcp_cases import (  # noqa: E402
    BOX_TOOLS,
    complex_payload,
    open_box_session,
    random_batch,
    record_complex,
    run,
)


@pytest.fixture(scope="module")
def base_box_session():
    result = run(lambda: open_box_session(refine=1, fft=True, spectral_width=8, nband=6))
    yield result
    close_all_sessions()


@pytest.fixture(scope="module")
def refined_box_session():
    result = run(lambda: open_box_session(refine=2, nband=2))
    yield result
    close_all_sessions()


# --------------------------------------------------------------------------- 注册 / 描述


def test_box_tools_registered_in_kernel_group_with_affordances() -> None:
    names = set(TOOL_NAMES)
    assert set(BOX_TOOLS) <= names
    # C++ binding 名不是 tool 名（stub 勘误：session 方法名才是公开名）。
    assert "fft_boxes_to_g" not in names and "fft_g_to_boxes" not in names
    for name in BOX_TOOLS:
        assert _SPEC[name][3] == "kernel", name
        assert _SPEC[name][2], f"{name} 缺可供性"
    assert _SPEC["upload_wave_to_boxes"][2] == (
        "accumulate_boxes_to_grid",
        "box_fft_to_g",
        "gather_boxes_to_g",
    )


def test_box_tools_descriptions_are_single_source_and_honest() -> None:
    async def scenario() -> dict[str, str]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return {name: bridge.describe(name) for name in BOX_TOOLS}

    descriptions = run(scenario)
    for name, text in descriptions.items():
        assert text.strip(), f"{name} 没有 description"
        assert "可供性" in text, f"{name} 缺可供性摘要"
    upload = descriptions["upload_wave_to_boxes"]
    assert "spectral" in upload
    assert "oracle" in upload and "禁生产" in upload
    assert "box_nufft" in upload and "grid_refine" in upload
    assert "伴随" in descriptions["accumulate_boxes_to_grid"]
    assert "FFT" in descriptions["box_fft_to_g"]
    assert "FFT" in descriptions["box_fft_g_to_boxes"]
    assert "NUFFT" in descriptions["spread_g_to_boxes"]
    gather = descriptions["gather_boxes_to_g"]
    assert "kernel_width" in gather and "伴随" in gather


# --------------------------------------------------------------------------- 数值对照


def test_upload_wave_to_boxes_routes_match_session_and_oracle_only_flag(base_box_session: dict) -> None:
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    batch = random_batch(session, 2, 20261220)
    routes = ("grid_gather", "spline", "spectral", "box_nufft")

    async def scenario() -> dict[str, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return {
                route: await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=complex_payload(batch),
                    route=route,
                )
                for route in routes
            }

    records = run(scenario)
    for route in routes:
        record = records[route]
        values = record_complex(record, "box_values", session_id)
        direct = np.asarray(session.upload_wave_to_boxes(0, batch, route=route), dtype=np.complex128)
        assert values.shape == direct.shape
        assert np.ascontiguousarray(values).tobytes() == np.ascontiguousarray(direct).tobytes(), route
        assert record["diagnostics"]["route"] == route
        assert record["diagnostics"]["oracle_only"] is (route == "spectral")
        if route == "spectral":
            assert "oracle" in record["diagnostics"]["route_note"]
        else:
            assert "route_note" not in record["diagnostics"]


def test_upload_grid_refine_and_spline_match_session(refined_box_session: dict) -> None:
    session_id = refined_box_session["session_id"]
    session = refined_box_session["session"]
    batch = random_batch(session, 2, 20261221)

    async def scenario() -> dict[str, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return {
                route: await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=complex_payload(batch),
                    route=route,
                )
                for route in ("grid_refine", "spline")
            }

    records = run(scenario)
    for route, record in records.items():
        values = record_complex(record, "box_values", session_id)
        direct = np.asarray(session.upload_wave_to_boxes(0, batch, route=route), dtype=np.complex128)
        assert np.ascontiguousarray(values).tobytes() == np.ascontiguousarray(direct).tobytes(), route
        assert record["diagnostics"]["oracle_only"] is False


def test_accumulate_boxes_to_grid_matches_session_and_in_place(base_box_session: dict) -> None:
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    descriptor = session.box_cache_descriptor()
    total = int(descriptor["vloc_sr_point_count"])
    grid_points = int(np.prod(np.asarray(descriptor["stencil_grid_shape"], dtype=np.int64)))
    rng = np.random.default_rng(20261222)
    box_values = np.ascontiguousarray(
        rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)), dtype=np.complex128
    )
    zeros = np.zeros((2, grid_points), dtype=np.complex128)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            called = await bridge.call(
                "accumulate_boxes_to_grid",
                session_id=session_id,
                box_values=complex_payload(box_values),
                nbands=2,
                grid_values=complex_payload(zeros),
            )
            negative = await bridge.call(
                "accumulate_boxes_to_grid",
                session_id=session_id,
                box_values=complex_payload(box_values),
                nbands=2,
                grid_values=complex_payload(np.zeros((2, grid_points - 1), dtype=np.complex128)),
            )
            return {"called": called, "negative": negative}

    records = run(scenario)
    called = records["called"]
    result = record_complex(called, "box_grid_values", session_id)
    reference = np.zeros_like(zeros)
    direct = np.asarray(session.accumulate_boxes_to_grid(box_values, 2, reference))
    assert direct is reference
    assert np.ascontiguousarray(result).tobytes() == np.ascontiguousarray(direct).tobytes()
    assert called["diagnostics"]["accumulate"] == "in_place_add"
    assert called["diagnostics"]["returns_input_buffer"] is True
    negative = records["negative"]
    assert negative["error"]["code"] == "primitive_error"
    assert "grid_values" in negative["error"]["message"]
    assert negative["affordances"]


def test_box_fft_tools_match_session_bitwise(base_box_session: dict) -> None:
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    total = int(base_box_session["boxes"]["grid_npoint"])
    rng = np.random.default_rng(20261223)
    values = np.ascontiguousarray(
        rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)), dtype=np.complex128
    )
    real_values = np.ascontiguousarray(rng.normal(size=(2, total)), dtype=np.float64)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            forward = await bridge.call(
                "box_fft_to_g", session_id=session_id, values=complex_payload(values), nbands=2
            )
            forward_real = await bridge.call(
                "box_fft_to_g", session_id=session_id, values=real_values.tolist(), nbands=2
            )
            coeff = record_complex(forward, "box_fft_coeff", session_id)
            backward = await bridge.call(
                "box_fft_g_to_boxes",
                session_id=session_id,
                coeff=complex_payload(coeff),
                nbands=2,
            )
            return {"forward": forward, "forward_real": forward_real, "backward": backward}

    records = run(scenario)
    got = record_complex(records["forward"], "box_fft_coeff", session_id)
    direct = np.asarray(session.box_fft_to_g(values, 2))
    assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(direct).tobytes()
    got_real = record_complex(records["forward_real"], "box_fft_coeff", session_id)
    direct_real = np.asarray(session.box_fft_to_g(real_values, 2))
    assert np.ascontiguousarray(got_real).tobytes() == np.ascontiguousarray(direct_real).tobytes()
    restored = record_complex(records["backward"], "box_fft_values", session_id)
    direct_restored = np.asarray(session.box_fft_g_to_boxes(direct, 2))
    assert np.ascontiguousarray(restored).tobytes() == np.ascontiguousarray(direct_restored).tobytes()


def test_spread_and_gather_match_session_bitwise(base_box_session: dict) -> None:
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    total = int(base_box_session["boxes"]["grid_npoint"])
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(20261224)
    ng, nbands = 25, 2
    g_vectors = np.ascontiguousarray(
        rng.uniform(-1, 1, size=(ng, 3)) * (0.9 * np.pi / np.min(spacing, axis=0)), dtype=np.float64
    )
    coefficients = np.ascontiguousarray(
        rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng)), dtype=np.complex128
    )
    values = np.ascontiguousarray(
        rng.normal(size=(nbands, total)) + 1j * rng.normal(size=(nbands, total)),
        dtype=np.complex128,
    )

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            spread = await bridge.call(
                "spread_g_to_boxes",
                session_id=session_id,
                coefficients=complex_payload(coefficients),
                nbands=nbands,
                ng=ng,
                g_vectors=g_vectors.tolist(),
            )
            spread_values = record_complex(spread, "box_spread_values", session_id)
            gather = await bridge.call(
                "gather_boxes_to_g",
                session_id=session_id,
                values=complex_payload(values),
                nbands=nbands,
                ng=ng,
                g_vectors=g_vectors.tolist(),
            )
            return {"spread": spread, "gather": gather, "spread_values": spread_values}

    records = run(scenario)
    got_spread = records["spread_values"]
    direct_spread = np.asarray(session.spread_g_to_boxes(coefficients, nbands, ng, g_vectors))
    assert np.ascontiguousarray(got_spread).tobytes() == np.ascontiguousarray(direct_spread).tobytes()
    assert records["spread"]["diagnostics"]["kernel_width"] == 8
    got_gather = record_complex(records["gather"], "box_gather_coefficients", session_id)
    direct_gather = np.asarray(session.gather_boxes_to_g(values, nbands, ng, g_vectors))
    assert np.ascontiguousarray(got_gather).tobytes() == np.ascontiguousarray(direct_gather).tobytes()
    assert records["gather"]["diagnostics"]["kernel_width"] == 8


