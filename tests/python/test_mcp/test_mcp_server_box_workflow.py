"""wave-22/B8：盒原语 MCP tool 大输出句柄 / MCP-only 组合 workflow / setup 未就绪错误面。"""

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

from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from box_mcp_cases import (  # noqa: E402
    CUTOFF,
    ETA,
    LATTICE,
    POSITION,
    RC,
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


# --------------------------------------------------------------------------- 大输出句柄 + 组合


def test_large_outputs_use_session_slot_handles_and_chain(base_box_session: dict) -> None:
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    total = int(base_box_session["boxes"]["grid_npoint"])
    descriptor = session.box_cache_descriptor()
    grid_points = int(np.prod(np.asarray(descriptor["stencil_grid_shape"], dtype=np.int64)))
    batch = random_batch(session, 6, 20261225)  # 6·1728=10368 > 4096；grid 6·729=4374 > 4096
    ng = int(batch.shape[1])
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(20261226)
    g_vectors = np.ascontiguousarray(
        rng.uniform(-1, 1, size=(ng, 3)) * (0.9 * np.pi / np.min(spacing, axis=0)), dtype=np.float64
    )

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            upload = await bridge.call(
                "upload_wave_to_boxes",
                session_id=session_id,
                ik=0,
                batch=complex_payload(batch),
                route="box_nufft",
            )
            box_handle = upload["handles"]["box_values"]
            forward = await bridge.call(
                "box_fft_to_g", session_id=session_id, values=box_handle, nbands=6
            )
            coeff_handle = forward["handles"]["box_fft_coeff"]
            backward = await bridge.call(
                "box_fft_g_to_boxes", session_id=session_id, coeff=coeff_handle, nbands=6
            )
            zeros = np.zeros((6, grid_points), dtype=np.complex128)
            accumulated = await bridge.call(
                "accumulate_boxes_to_grid",
                session_id=session_id,
                box_values=box_handle,
                nbands=6,
                grid_values=complex_payload(zeros),
            )
            grid_handle = accumulated["handles"]["box_grid_values"]
            accumulated_again = await bridge.call(
                "accumulate_boxes_to_grid",
                session_id=session_id,
                box_values=box_handle,
                nbands=6,
                grid_values=grid_handle,
            )
            spread = await bridge.call(
                "spread_g_to_boxes",
                session_id=session_id,
                coefficients=complex_payload(batch),
                nbands=6,
                ng=ng,
                g_vectors=g_vectors.tolist(),
            )
            gather_ng = 700  # 6·700=4200 > 4096
            gather_g = np.ascontiguousarray(
                rng.uniform(-1, 1, size=(gather_ng, 3))
                * (0.9 * np.pi / np.min(spacing, axis=0)),
                dtype=np.float64,
            )
            gather = await bridge.call(
                "gather_boxes_to_g",
                session_id=session_id,
                values=box_handle,
                nbands=6,
                ng=gather_ng,
                g_vectors=gather_g.tolist(),
            )
            return {
                "upload": upload,
                "forward": forward,
                "backward": backward,
                "accumulated": accumulated,
                "accumulated_again": accumulated_again,
                "spread": spread,
                "gather": gather,
                "box_handle": box_handle,
                "coeff_handle": coeff_handle,
                "grid_handle": grid_handle,
                "gather_g": gather_g,
            }

    records = run(scenario)
    for key, slot in (
        ("upload", "box_values"),
        ("forward", "box_fft_coeff"),
        ("backward", "box_fft_values"),
        ("accumulated", "box_grid_values"),
        ("spread", "box_spread_values"),
        ("gather", "box_gather_coefficients"),
    ):
        record = records[key]
        assert record["data"][slot] is None, key
        assert record["handles"][slot] == f"buf://session/{session_id}/{slot}"
        assert f"buf://session/{session_id}/{slot}" == record["handles"][slot]
    assert records["accumulated_again"]["handles"]["box_grid_values"] == records["grid_handle"]
    assert records["accumulated_again"]["data"]["box_grid_values"] is None
    # 句柄跨 tool 复用：upload→box_fft→box_fft_g_to_boxes 往返与直接 session 调逐位一致。
    upload_values = np.asarray(resolve_array(records["box_handle"], session_id))
    direct_upload = np.asarray(
        session.upload_wave_to_boxes(0, batch, route="box_nufft"), dtype=np.complex128
    )
    assert upload_values.tobytes() == direct_upload.tobytes()
    direct_back = np.asarray(
        session.box_fft_g_to_boxes(session.box_fft_to_g(direct_upload, 6), 6)
    )
    restored = np.asarray(resolve_array(records["backward"]["handles"]["box_fft_values"], session_id))
    assert restored.tobytes() == direct_back.tobytes()
    # 就地 +=：第二次调用同一 grid 句柄后累计值为第一次的两倍（与直接 session 双累加逐位）。
    accumulated_twice = np.asarray(resolve_array(records["grid_handle"], session_id))
    reference = np.zeros((6, grid_points), dtype=np.complex128)
    session.accumulate_boxes_to_grid(direct_upload, 6, reference)
    session.accumulate_boxes_to_grid(direct_upload, 6, reference)
    assert accumulated_twice.tobytes() == reference.tobytes()
    # gather 大输出数值对照（直接 session 调逐位）。
    gather_g = records["gather_g"]
    got_gather = np.asarray(resolve_array(records["gather"]["handles"]["box_gather_coefficients"], session_id))
    direct_gather = np.asarray(session.gather_boxes_to_g(direct_upload, 6, 700, gather_g))
    assert got_gather.tobytes() == direct_gather.tobytes()


def test_mcp_only_box_workflow_chain(base_box_session: dict) -> None:
    """仅凭 MCP 面完成一条盒积分工作流（upload → box FFT 往返 → accumulate）。"""
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    descriptor = session.box_cache_descriptor()
    grid_points = int(np.prod(np.asarray(descriptor["stencil_grid_shape"], dtype=np.int64)))
    batch = random_batch(session, 2, 20261227)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            uploaded = await bridge.call(
                "upload_wave_to_boxes",
                session_id=session_id,
                ik=0,
                batch=complex_payload(batch),
                route="spline",
            )
            box_values = record_complex(uploaded, "box_values", session_id)
            forward = await bridge.call(
                "box_fft_to_g",
                session_id=session_id,
                values=complex_payload(box_values),
                nbands=2,
            )
            coeff = record_complex(forward, "box_fft_coeff", session_id)
            backward = await bridge.call(
                "box_fft_g_to_boxes", session_id=session_id, coeff=complex_payload(coeff), nbands=2
            )
            restored = record_complex(backward, "box_fft_values", session_id)
            accumulated = await bridge.call(
                "accumulate_boxes_to_grid",
                session_id=session_id,
                box_values=complex_payload(box_values),
                nbands=2,
                grid_values=complex_payload(np.zeros((2, grid_points), dtype=np.complex128)),
            )
            grid = record_complex(accumulated, "box_grid_values", session_id)
            return {"restored": restored, "grid": grid, "box_values": box_values}

    records = run(scenario)
    # 盒 FFT 正逆往返恢复（原语既有容差 1e-11）；accumulate 与直接 session 调逐位。
    assert float(np.max(np.abs(records["restored"] - records["box_values"]))) <= 1e-11
    reference = np.zeros((2, grid_points), dtype=np.complex128)
    direct_grid = np.asarray(session.accumulate_boxes_to_grid(records["box_values"], 2, reference))
    assert np.ascontiguousarray(records["grid"]).tobytes() == np.ascontiguousarray(direct_grid).tobytes()


# --------------------------------------------------------------------------- setup 未就绪 / 负例


def test_box_tools_setup_not_ready_errors_point_to_setup() -> None:
    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            try:
                # 只有 setup，未 allocate_boxes → upload 指路 allocate_boxes。
                await bridge.call(
                    "setup",
                    session_id=session_id,
                    lattice=(np.eye(3) * LATTICE).ravel().tolist(),
                    cutoff=CUTOFF,
                    k_cart=[[0.0, 0.0, 0.0]],
                )
                values = complex_payload(np.zeros((1, 1), dtype=np.complex128))
                before_boxes = await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=values,
                    route="grid_gather",
                )
                await bridge.call(
                    "allocate_eigensolve", session_id=session_id, nband=2, expansion_factor=2
                )
                await bridge.call("allocate_kb", session_id=session_id, angular_momenta=[0], natom=1)
                await bridge.call(
                    "allocate_forces",
                    session_id=session_id,
                    natom=1,
                    angular_by_species=[[0]],
                    radial_sizes=[4],
                    presence=[0],
                    species_index=[0],
                    cutoff_rho_hartree=4.0,
                )
                await bridge.call(
                    "set_positions_charges",
                    session_id=session_id,
                    positions=POSITION.tolist(),
                    charges=[4.0],
                )
                await bridge.call(
                    "allocate_boxes", session_id=session_id, rc_by_species=[RC], eta=ETA
                )
                # 未 init_box_cache → upload/accumulate 指路 init_box_cache。
                no_cache_upload = await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=values,
                    route="grid_gather",
                )
                grid = complex_payload(np.zeros((1, 729), dtype=np.complex128))
                box_values = complex_payload(np.zeros((1, 1728), dtype=np.complex128))
                no_cache_accumulate = await bridge.call(
                    "accumulate_boxes_to_grid",
                    session_id=session_id,
                    box_values=box_values,
                    nbands=1,
                    grid_values=grid,
                )
                # 未 init_box_fft → box_fft_* 指路 init_box_fft。
                no_fft_forward = await bridge.call(
                    "box_fft_to_g", session_id=session_id, values=values, nbands=1
                )
                no_fft_backward = await bridge.call(
                    "box_fft_g_to_boxes", session_id=session_id, coeff=values, nbands=1
                )
                # 未 init_box_spectral → spread/gather 指路 init_box_spectral。
                g_vectors = [[0.0, 0.0, 0.0]]
                no_spectral_spread = await bridge.call(
                    "spread_g_to_boxes",
                    session_id=session_id,
                    coefficients=values,
                    nbands=1,
                    ng=1,
                    g_vectors=g_vectors,
                )
                no_spectral_gather = await bridge.call(
                    "gather_boxes_to_g",
                    session_id=session_id,
                    values=values,
                    nbands=1,
                    ng=1,
                    g_vectors=g_vectors,
                )
                return {
                    "before_boxes": before_boxes,
                    "no_cache_upload": no_cache_upload,
                    "no_cache_accumulate": no_cache_accumulate,
                    "no_fft_forward": no_fft_forward,
                    "no_fft_backward": no_fft_backward,
                    "no_spectral_spread": no_spectral_spread,
                    "no_spectral_gather": no_spectral_gather,
                }
            finally:
                await bridge.call("close", session_id=session_id)

    records = run(scenario)
    expectations = {
        "before_boxes": "allocate_boxes",
        "no_cache_upload": "init_box_cache",
        "no_cache_accumulate": "init_box_cache",
        "no_fft_forward": "init_box_fft",
        "no_fft_backward": "init_box_fft",
        "no_spectral_spread": "init_box_spectral",
        "no_spectral_gather": "init_box_spectral",
    }
    for key, needle in expectations.items():
        record = records[key]
        assert record["error"]["code"] == "primitive_error", (key, record.get("error"))
        assert needle in record["error"]["message"], (key, record["error"]["message"])
        assert record["affordances"]


