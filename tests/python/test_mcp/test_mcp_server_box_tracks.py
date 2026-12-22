"""wave-22/B8：盒原语 MCP tool 尺寸/形状/缺参拒绝 + MPI 显式拒绝 + GPU declare-unsupported 桩。"""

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

from adm.mcp._registry import default_registry  # noqa: E402
from adm.session import (  # noqa: E402
    init_box_fft,
    init_box_spectral,
    set_positions_charges,
)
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
    run,
)
from mcp_server_cases import gpu_skip_reason, mpi_skip_reason  # noqa: E402


@pytest.fixture(scope="module")
def base_box_session():
    result = run(lambda: open_box_session(refine=1, fft=True, spectral_width=8, nband=6))
    yield result
    close_all_sessions()


def test_box_tools_size_dtype_and_missing_argument_rejections(base_box_session: dict) -> None:
    session_id = base_box_session["session_id"]
    session = base_box_session["session"]
    total = int(base_box_session["boxes"]["grid_npoint"])
    batch = random_batch(session, 1, 20261228)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            calls = {
                "unknown_route": await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=complex_payload(batch),
                    route="unknown",
                ),
                "bad_batch_dtype": await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=np.ones((1, batch.shape[1]), dtype=np.float64).tolist(),
                    route="grid_gather",
                ),
                "missing_batch": await bridge.call(
                    "upload_wave_to_boxes", session_id=session_id, ik=0, route="grid_gather"
                ),
                "grid_refine_on_s1": await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=complex_payload(batch),
                    route="grid_refine",
                ),
                "accumulate_bad_nbands": await bridge.call(
                    "accumulate_boxes_to_grid",
                    session_id=session_id,
                    box_values=complex_payload(np.zeros((1, total), dtype=np.complex128)),
                    nbands=2,
                    grid_values=complex_payload(np.zeros((1, 729), dtype=np.complex128)),
                ),
                "accumulate_negative_nbands": await bridge.call(
                    "accumulate_boxes_to_grid",
                    session_id=session_id,
                    box_values=complex_payload(np.zeros((1, total), dtype=np.complex128)),
                    nbands=-1,
                    grid_values=complex_payload(np.zeros((1, 729), dtype=np.complex128)),
                ),
                "fft_bad_shape": await bridge.call(
                    "box_fft_to_g",
                    session_id=session_id,
                    values=complex_payload(np.zeros((1, total - 1), dtype=np.complex128)),
                    nbands=1,
                ),
                "fft_missing_values": await bridge.call(
                    "box_fft_to_g", session_id=session_id, nbands=1
                ),
                "fft_inverse_bad_dtype": await bridge.call(
                    "box_fft_g_to_boxes",
                    session_id=session_id,
                    coeff=np.zeros((1, total), dtype=np.float64).tolist(),
                    nbands=1,
                ),
                "spread_bad_g_vectors": await bridge.call(
                    "spread_g_to_boxes",
                    session_id=session_id,
                    coefficients=complex_payload(np.zeros((1, 2), dtype=np.complex128)),
                    nbands=1,
                    ng=2,
                    g_vectors=[[0.0, 0.0, 0.0]],
                ),
                "gather_bad_g_vectors": await bridge.call(
                    "gather_boxes_to_g",
                    session_id=session_id,
                    values=complex_payload(np.zeros((1, total), dtype=np.complex128)),
                    nbands=1,
                    ng=2,
                    g_vectors=[[0.0, 0.0, 0.0]],
                ),
                "unknown_session": await bridge.call(
                    "box_fft_to_g",
                    session_id="no-such-session",
                    values=complex_payload(np.zeros((1, total), dtype=np.complex128)),
                    nbands=1,
                ),
            }
            return calls

    records = run(scenario)
    for key, record in records.items():
        assert "error" in record, key
        assert record["affordances"], key
    for key in ("unknown_route", "grid_refine_on_s1", "accumulate_bad_nbands", "fft_bad_shape", "spread_bad_g_vectors", "gather_bad_g_vectors", "fft_inverse_bad_dtype"):
        assert records[key]["error"]["code"] == "primitive_error", (key, records[key]["error"])
    assert "route" in records["unknown_route"]["error"]["message"]
    assert "complex128" in records["bad_batch_dtype"]["error"]["message"]
    assert "grid_refine" in records["grid_refine_on_s1"]["error"]["message"]
    assert "box_values" in records["accumulate_bad_nbands"]["error"]["message"]
    assert "nbands" in records["accumulate_negative_nbands"]["error"]["message"]
    assert "values" in records["fft_bad_shape"]["error"]["message"]
    assert "g_vectors" in records["spread_bad_g_vectors"]["error"]["message"]
    assert "g_vectors" in records["gather_bad_g_vectors"]["error"]["message"]
    assert records["fft_inverse_bad_dtype"]["error"]["code"] == "primitive_error"
    for key in ("missing_batch", "accumulate_negative_nbands", "fft_missing_values"):
        assert records[key]["error"]["code"] in {"bad_argument", "primitive_error"}, key
    assert records["unknown_session"]["error"]["code"] != ""


# --------------------------------------------------------------------------- 三轨错误面


def test_box_tools_mpi_track_explicit_refusal() -> None:
    reason = mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec")

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call(
                "init_session", backend="mpi", n_ranks=1, rpc_timeout=120.0
            )
            assert "error" not in opened, opened.get("error")
            session_id = str(opened["context"]["session_id"])
            values = complex_payload(np.zeros((1, 1), dtype=np.complex128))
            try:
                upload = await bridge.call(
                    "upload_wave_to_boxes",
                    session_id=session_id,
                    ik=0,
                    batch=values,
                    route="grid_gather",
                )
                accumulate = await bridge.call(
                    "accumulate_boxes_to_grid",
                    session_id=session_id,
                    box_values=values,
                    nbands=1,
                    grid_values=values,
                )
                # 建盒几何 + prepare FFT/NUFFT 驻留，触发 act 原语的「只 threads / B6」显式拒绝。
                session = default_registry().get(session_id)
                session.setup(
                    (np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3))
                )
                session.allocate_eigensolve(2, 2)
                session.allocate_kb(np.array([0], dtype=np.int32), 1)
                session.allocate_forces(
                    1,
                    [np.array([0], dtype=np.int32)],
                    [4],
                    np.zeros(1, dtype=np.uint8),
                    np.zeros(1, dtype=np.int32),
                    4.0,
                )
                set_positions_charges(session, POSITION.copy(), np.array([4.0]))
                session.allocate_boxes(np.array([RC]), eta=ETA)
                init_box_fft(session)
                init_box_spectral(session, 8)
                g_vectors = [[0.0, 0.0, 0.0]]
                forward = await bridge.call(
                    "box_fft_to_g", session_id=session_id, values=values, nbands=1
                )
                backward = await bridge.call(
                    "box_fft_g_to_boxes", session_id=session_id, coeff=values, nbands=1
                )
                spread = await bridge.call(
                    "spread_g_to_boxes",
                    session_id=session_id,
                    coefficients=values,
                    nbands=1,
                    ng=1,
                    g_vectors=g_vectors,
                )
                gather = await bridge.call(
                    "gather_boxes_to_g",
                    session_id=session_id,
                    values=values,
                    nbands=1,
                    ng=1,
                    g_vectors=g_vectors,
                )
                return {
                    "upload": upload,
                    "accumulate": accumulate,
                    "forward": forward,
                    "backward": backward,
                    "spread": spread,
                    "gather": gather,
                }
            finally:
                await bridge.call("close", session_id=session_id)

    records = run(scenario)
    for key in ("upload", "accumulate"):
        record = records[key]
        assert record["error"]["code"] == "primitive_error", (key, record.get("error"))
        assert "MPI 轨" in record["error"]["message"] and "B6" in record["error"]["message"]
    for key in ("forward", "backward", "spread", "gather"):
        record = records[key]
        assert record["error"]["code"] == "primitive_error", (key, record.get("error"))
        message = record["error"]["message"]
        assert "B6" in message or "threads" in message, (key, message)


def test_gpu_declare_unsupported_stub_covers_remaining_names() -> None:
    """验证 ``UnsupportedWave22Ops`` 仍余的 declare-unsupported 桩。

    6 个盒 act 原语（``upload_wave_to_boxes`` / ``accumulate_boxes_to_grid`` /
    ``box_fft_to_g`` / ``box_fft_g_to_boxes`` / ``spread_g_to_boxes`` /
    ``gather_boxes_to_g``）已于 wave-25 G4/G4b 实装离桩，本测试改验余桩
    （B2b psinkr/vloc_lr_g 家族 + B6a-1a box_rank 家族的代表性子集，含 property 与 method）。
    """
    from adm.session._gpu.unsupported import UnsupportedWave22Ops

    stub = UnsupportedWave22Ops()
    array = np.zeros((1, 1), dtype=np.complex128)
    calls = {
        "psinkr_ready": lambda: stub.psinkr_ready,
        "ensure_psinkr": lambda: stub.ensure_psinkr(0, 0),
        "psinkr_descriptor": lambda: stub.psinkr_descriptor(),
        "push_psinkr": lambda: stub.push_psinkr(array),
        "vloc_lr_g_ready": lambda: stub.vloc_lr_g_ready,
        "vloc_lr_g_build_count": lambda: stub.vloc_lr_g_build_count,
        "init_vloc_lr_g": lambda: stub.init_vloc_lr_g(),
        "box_rank_ready": lambda: stub.box_rank_ready,
        "init_box_rank_plan": lambda: stub.init_box_rank_plan(),
        "box_rank_route": lambda: stub.box_rank_route(),
    }
    for name, call in calls.items():
        # 在类上检查存在性：property 在实例上求值会抛 NotImplementedError（非 AttributeError）。
        assert hasattr(UnsupportedWave22Ops, name), name
        with pytest.raises(NotImplementedError, match="declare-unsupported"):
            call()


def test_box_tools_gpu_track_returns_declare_unsupported() -> None:
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="gpu", n_threads=1)
            assert "error" not in opened, opened.get("error")
            session_id = str(opened["context"]["session_id"])
            values = complex_payload(np.zeros((1, 1), dtype=np.complex128))
            g_vectors = [[0.0, 0.0, 0.0]]
            try:
                return {
                    "upload": await bridge.call(
                        "upload_wave_to_boxes",
                        session_id=session_id,
                        ik=0,
                        batch=values,
                        route="grid_gather",
                    ),
                    "accumulate": await bridge.call(
                        "accumulate_boxes_to_grid",
                        session_id=session_id,
                        box_values=values,
                        nbands=1,
                        grid_values=values,
                    ),
                    "forward": await bridge.call(
                        "box_fft_to_g", session_id=session_id, values=values, nbands=1
                    ),
                    "backward": await bridge.call(
                        "box_fft_g_to_boxes", session_id=session_id, coeff=values, nbands=1
                    ),
                    "spread": await bridge.call(
                        "spread_g_to_boxes",
                        session_id=session_id,
                        coefficients=values,
                        nbands=1,
                        ng=1,
                        g_vectors=g_vectors,
                    ),
                    "gather": await bridge.call(
                        "gather_boxes_to_g",
                        session_id=session_id,
                        values=values,
                        nbands=1,
                        ng=1,
                        g_vectors=g_vectors,
                    ),
                }
            finally:
                await bridge.call("close", session_id=session_id)

    records = run(scenario)
    for key, record in records.items():
        assert record["error"]["code"] == "primitive_error", (key, record.get("error"))
        assert "declare-unsupported" in record["error"]["message"], (key, record["error"])
