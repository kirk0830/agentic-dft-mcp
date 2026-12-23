"""wave-9/20a 发布门：bulk transport 经 MCP 的**三轨**逐位 round-trip + 退路链实测。

**被测路径（全部走 ``tools/call``，不在测试里绕过 tool 面）**

1. ``inspect_field(field=..., transport="shm")`` → 描述符（``data=None``）+ 零拷贝 view
   （``adm.bulk_transport.attach_export``）；``rho_grid``（实数 npt=9261）与 ``rho_g``
   （复数 npt）都 **> 4096 元素**，正是 4096 内联阈值挡住的样本。
2. agent 在 view 上改值 → ``push_field(data=import_payload(...))`` 走 shm 引用写回驻留；
   server 消费后 import 段**立即 unlink**。
3. 再 export 一次 → 与 agent 手上数组**逐位相等**（``np.array_equal``；不是容差比较）。
4. 缺省 ``inspect_field``（无 ``transport``）在同场仍只回句柄 + ``data=None``，且**没有**
   ``transport`` 键——缺省行为不变。
5. ``close`` 后 export 段从 ``/dev/shm`` 消失（会话释放 unlink）。

**退路链（threads 轨，服务端真跑）**

- shm 不可用（monkeypatch `_common.shm_available`）→ ``transport="shm"`` 自动走 socket：
  描述符带 endpoint+token，``recv_export`` 收到的字节与驻留逐位一致；
- 尺寸预算：shm 可用但单场 > 容量//2（monkeypatch `_common.capacity_bytes`）→ 同样走 socket；
- socket 写回：``push_field(data={"socket": True})`` 回 endpoint+token，agent ``send_import``
  后由后台接收器写入驻留（``wait_job`` 等到完成再复核）。

**三轨**：threads（零拷贝 numpy 视图）/ gpu（cupy device 槽，取数经 ``_snapshot`` D2H）/
mpi（RPC 归并快照；server 侧写回走既有 ``push_<field>``，**不动 RPC wire**）。缺依赖/缺
二进制的轨显式 skip，绝不假装通过。

运行（abk-gpu + MCP SDK + GPU/MPI 环境）：

    python -m pytest tests/python/test_mcp/test_mcp_transport_tracks.py -q
"""

from __future__ import annotations

import asyncio
import os
import stat
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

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

from adm import bulk_transport  # noqa: E402
from adm.bulk_transport import _common  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    prepared_input,
)
from si_fixtures import SI_CUTOFF_HARTREE  # noqa: E402

BACKENDS = ("threads", "gpu", "mpi")
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 自己拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}

#: MCP 错误/成功 metadata 的公共五要素键（成功/失败同构）。
METADATA_FIVE = ("physical_description", "format", "units", "context", "diagnostics")

pytestmark = [
    pytest.mark.skipif(
        not bulk_transport.shm_available(),
        reason="/dev/shm 不可用：shm 主路径无法真跑（不假通过）",
    ),
    pytest.mark.usefixtures("enable_all_groups"),
]


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表 + 释放本测试进程 attach 的段。"""
    yield
    bulk_transport.detach_all()
    close_all_sessions()


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _pattern(shape: tuple[int, ...], *, complex_values: bool) -> np.ndarray:
    """确定性非平凡载荷（非全零：全零往返掩盖搬运顺序/截断错误）。"""
    base = np.arange(int(np.prod(shape)), dtype=np.float64)
    real = np.sin(base * 0.37) * 0.01 + 1e-3
    if not complex_values:
        return real.reshape(shape)
    imag = np.cos(base * 0.11) * 0.02 - 2e-3
    return (real + 1j * imag).reshape(shape).astype(np.complex128)


def _attach(record: dict) -> np.ndarray:
    """按描述符 attach（``record`` 是 ``inspect_field(transport=...)`` 的返回）。"""
    descriptor = record["transport"]
    return bulk_transport.attach_export(
        descriptor["name"], descriptor["shape"], descriptor["dtype"]
    )


async def _open_session(bridge: Bridge, backend: str) -> str:
    """``init_session`` + ``setup`` + ``allocate_rho`` + ``allocate_eigensolve``。

    本门只碰 setup/rho 组的驻留场；eigensolve 组仅为"小数组仍内联"的对照（``evals``）。
    """
    config = prepared_input()
    opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
    assert "error" not in opened, opened.get("error")
    session_id = str(opened["context"]["session_id"])
    cell = np.asarray(config["cell"], dtype=np.float64)
    setup = await bridge.call(
        "setup",
        session_id=session_id,
        lattice=cell.ravel().tolist(),
        cutoff=float(SI_CUTOFF_HARTREE),
        k_cart=[[0.0, 0.0, 0.0]],
    )
    assert "error" not in setup, setup.get("error")
    allocated = await bridge.call("allocate_rho", session_id=session_id)
    assert "error" not in allocated, allocated.get("error")
    eigen = await bridge.call(
        "allocate_eigensolve", session_id=session_id, nband=2, expansion_factor=2
    )
    assert "error" not in eigen, eigen.get("error")
    return session_id


async def _round_trip(
    bridge: Bridge,
    session_id: str,
    field: str,
    *,
    complex_values: bool,
    kappa: int | None = None,
) -> dict:
    """一格：export → view 改值 → shm 引用写回 → 再 export 逐位对照（并验 import 段已删）。"""
    index = {} if kappa is None else {"kappa": kappa}
    exported = await bridge.call(
        "inspect_field", session_id=session_id, field=field, transport="shm", **index
    )
    assert "error" not in exported, exported.get("error")
    assert exported["units"] == "Bohr^-3", field
    for key in METADATA_FIVE:
        assert key in exported, f"成功 metadata 缺 {key}"
    descriptor = exported["transport"]
    assert exported["data"] is None, "bulk 模式 data 必须为 None"
    assert descriptor["kind"] == bulk_transport.KIND_SHM
    assert descriptor["direction"] == "export"
    assert descriptor["shape"] and int(np.prod(descriptor["shape"])) > 4096, (
        f"{field} 必须超过 4096 内联阈值，本门才有意义"
    )
    assert descriptor["name"].split("-")[1] == str(os.getpid()), "段名里的 pid = 建段进程"
    assert descriptor["name"].endswith(f"-{session_id}-{field}-0")
    mode = stat.S_IMODE(os.stat(os.path.join(bulk_transport.SHM_ROOT, descriptor["name"])).st_mode)
    assert mode & 0o077 == 0, f"段权限不是 owner-only：{oct(mode)}"

    view = _attach(exported)
    view[...] = _pattern(tuple(descriptor["shape"]), complex_values=complex_values)
    expected = np.array(view)
    bulk_transport.detach_all()

    payload = bulk_transport.import_payload(expected)
    written = await bridge.call(
        "push_field", session_id=session_id, field=field, data=payload, **index
    )
    assert "error" not in written, written.get("error")
    assert written["units"] == "Bohr^-3", field
    receipt = written["transport"]
    assert receipt["kind"] == bulk_transport.KIND_SHM
    assert receipt["direction"] == "import"
    assert receipt["consumed"] is True
    assert not os.path.exists(os.path.join(bulk_transport.SHM_ROOT, payload["shm"])), (
        "server 消费 import 段后必须立即 unlink"
    )

    check = await bridge.call(
        "inspect_field", session_id=session_id, field=field, transport="shm", **index
    )
    assert "error" not in check, check.get("error")
    assert check["units"] == "Bohr^-3", field
    assert check["transport"]["name"] == descriptor["name"], "同 (session, field) 应复用同一段"
    restored = np.array(_attach(check))
    assert np.array_equal(restored, expected), f"{field} 写回→再 export 必须逐位一致"

    plain = await bridge.call("inspect_field", session_id=session_id, field=field, **index)
    assert "error" not in plain, plain.get("error")
    assert plain["units"] == "Bohr^-3", field
    assert "transport" not in plain, "缺省 inspect_field 不该出现 transport 键"
    assert plain["data"] is None, "缺省路径超 4096 元素仍只回句柄"
    assert plain["handles"][field].startswith("buf://")
    return {
        "name": descriptor["name"],
        "shape": list(descriptor["shape"]),
        "dtype": descriptor["dtype"],
        "nbytes": descriptor["nbytes"],
        "max_abs_diff": float(np.max(np.abs(restored - expected))),
    }


async def _measure(backend: str) -> dict:
    """一格一轨：实数 ``rho_grid`` + 复数 ``rho_g`` 双向逐位 round-trip + close 后段消失。"""
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        await bridge.listing()
        session_id = await _open_session(bridge, backend)
        try:
            status = await bridge.call("session_status", session_id=session_id)
            scalars = status["scalars"]
            npt = int(scalars["ngrid_x"]) * int(scalars["ngrid_y"]) * int(scalars["ngrid_z"])
            real = await _round_trip(bridge, session_id, "rho_grid", complex_values=False)
            complex_result = await _round_trip(
                bridge, session_id, "rho_g", complex_values=True
            )
            assert real["shape"] == [npt]
            assert complex_result["shape"] == [npt]
            assert real["dtype"] == "float64"
            assert complex_result["dtype"] == "complex128"
        finally:
            closed = await bridge.call("close", session_id=session_id)
            assert "error" not in closed, closed.get("error")
    return {
        "backend": backend,
        "npt": npt,
        "real": real,
        "complex": complex_result,
        "names": (real["name"], complex_result["name"]),
    }


@pytest.mark.parametrize("backend", BACKENDS)
def test_bulk_round_trip_bitwise_on_all_tracks(backend: str) -> None:
    """三轨：shm 双向 round-trip 逐位一致（``max|Δ| == 0``）+ 元数据/权限/生命周期契约。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = asyncio.run(_measure(backend))
    assert measured["real"]["max_abs_diff"] == 0.0
    assert measured["complex"]["max_abs_diff"] == 0.0
    for name in measured["names"]:
        assert not os.path.exists(os.path.join(bulk_transport.SHM_ROOT, name)), (
            "close 之后 export 段必须已被 unlink"
        )


async def _density_units_measure(backend: str) -> dict:
    """一格一轨：真实两倒空间密度场公开单位 + bulk 往返 + 缺索引错误门 + close 释放。"""
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        await bridge.listing()
        session_id = await _open_session(bridge, backend)
        config = prepared_input()
        upf = await bridge.call("read_upf", path=str(config["pp_paths"][0]))
        assert "error" not in upf, upf.get("error")
        species = upf["diagnostics"]
        assert species["has_nlcc"] is True
        positions = np.asarray(config["atom_positions"], dtype=np.float64)
        species_index = np.asarray(config["species_index"], dtype=np.int32)
        cutoff = float(config["cutoff_hartree"])
        base = [int(value) for value in species["angular_momenta"]]
        names: list[str] = []
        try:
            kb = await bridge.call(
                "allocate_kb",
                session_id=session_id,
                angular_momenta=base * int(positions.shape[0]),
                natom=1,
            )
            assert "error" not in kb, kb.get("error")
            potential = await bridge.call("allocate_potential", session_id=session_id)
            assert "error" not in potential, potential.get("error")
            allocated = await bridge.call(
                "allocate_forces",
                session_id=session_id,
                natom=int(positions.shape[0]),
                angular_by_species=[base],
                radial_sizes=[int(species["mesh_size"])],
                presence=[1],
                species_index=species_index.tolist(),
                cutoff_rho_hartree=4.0 * cutoff,
            )
            assert "error" not in allocated, allocated.get("error")
            rho_g = await _round_trip(bridge, session_id, "rho_g", complex_values=True)
            core = await _round_trip(
                bridge, session_id, "core_form_factor", complex_values=True, kappa=0
            )
            names = [rho_g["name"], core["name"]]
            for field, kappa, normalization in (
                ("rho_g", None, "ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr，与 grid_to_g 的 1/npt 约定配对"),
                ("core_form_factor", 0, "同 rho_g 的系数口径（ρ_core 的 G 空间系数）"),
            ):
                extra = {} if kappa is None else {"kappa": kappa}
                record = await bridge.call(
                    "inspect_field", session_id=session_id, field=field, **extra
                )
                assert "error" not in record, record.get("error")
                assert record["units"] == "Bohr^-3", field
                assert record["format"]["space"] == "g", field
                assert record["format"]["dtype"] == "complex128", field
                assert record["format"]["normalization"] == normalization, field
                assert record["context"]["kappa"] == kappa, field
            missing = await bridge.call(
                "inspect_field", session_id=session_id, field="core_form_factor"
            )
            assert missing["error"]["code"] == "missing_index"
            assert missing["units"] == "Bohr^-3"
            assert missing["handles"] == {}
            assert missing["data"] is None
        finally:
            closed = await bridge.call("close", session_id=session_id)
            assert "error" not in closed, closed.get("error")
    return {"backend": backend, "rho_g": rho_g, "core": core, "names": names}


@pytest.mark.parametrize("backend", BACKENDS)
def test_density_field_units_and_bulk_round_trip_on_all_tracks(backend: str) -> None:
    """三轨真跑：rho_g 与 core_form_factor(kappa=0) 单位/归一化/逐位往返/缺索引/close 释放。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = asyncio.run(_density_units_measure(backend))
    assert measured["rho_g"]["dtype"] == "complex128"
    assert measured["core"]["dtype"] == "complex128"
    assert measured["core"]["shape"] == measured["rho_g"]["shape"]
    assert int(np.prod(measured["core"]["shape"])) > 4096
    assert measured["rho_g"]["max_abs_diff"] == 0.0
    assert measured["core"]["max_abs_diff"] == 0.0
    for name in measured["names"]:
        assert not os.path.exists(os.path.join(bulk_transport.SHM_ROOT, name)), (
            "close 之后 export 段必须已被 unlink"
        )


def _fallback_measure(monkeypatch: pytest.MonkeyPatch) -> dict:
    """threads 轨退路链：shm 不可用 → socket export；容量预算 → socket；socket 写回。"""
    from mcp_server_cases import Bridge as _Bridge

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = _Bridge(client)
            await bridge.listing()
            session_id = await _open_session(bridge, "threads")
            try:
                # 先填一份非平凡驻留值（经 shm 正路），作为退路对照的基准。
                baseline = await bridge.call(
                    "inspect_field", session_id=session_id, field="rho_grid", transport="shm"
                )
                view = _attach(baseline)
                values = _pattern(tuple(baseline["transport"]["shape"]), complex_values=False)
                view[...] = values
                bulk_transport.detach_all()
                seeded = await bridge.call(
                    "push_field",
                    session_id=session_id,
                    field="rho_grid",
                    data=bulk_transport.import_payload(values),
                )
                assert "error" not in seeded, seeded.get("error")

                # (1) shm 不可用 → 自动 socket：真端点 + 真收发
                with monkeypatch.context() as patch:
                    patch.setattr(_common, "shm_available", lambda: False)
                    fallback = await bridge.call(
                        "inspect_field", session_id=session_id, field="rho_grid", transport="shm"
                    )
                assert "error" not in fallback, fallback.get("error")
                descriptor = fallback["transport"]
                assert descriptor["kind"] == bulk_transport.KIND_SOCKET
                assert descriptor["endpoint"] and descriptor["token"]
                received = bulk_transport.recv_export(
                    descriptor["endpoint"], descriptor["token"], timeout=30.0
                )
                assert np.array_equal(received, values), "socket 退路字节必须逐位一致"
                assert bulk_transport.wait_job(descriptor["token"], timeout=30.0)

                # (2) 尺寸预算：容量被压到很小 ⇒ 同样的请求也走 socket
                with monkeypatch.context() as patch:
                    patch.setattr(_common, "capacity_bytes", lambda: 1024)
                    budget = await bridge.call(
                        "inspect_field", session_id=session_id, field="rho_grid", transport="shm"
                    )
                assert "error" not in budget, budget.get("error")
                assert budget["transport"]["kind"] == bulk_transport.KIND_SOCKET
                bulk_transport.recv_export(
                    budget["transport"]["endpoint"], budget["transport"]["token"], timeout=30.0
                )
                bulk_transport.wait_job(budget["transport"]["token"], timeout=30.0)

                # (3) socket 写回：tool 回端点 → agent 发送 → 后台写入驻留
                target = values + 1.0
                opened = await bridge.call(
                    "push_field", session_id=session_id, field="rho_grid",
                    data={"socket": True},
                )
                assert "error" not in opened, opened.get("error")
                assert opened["data"] is None
                assert opened["diagnostics"]["deferred"] is True
                send = opened["transport"]
                assert send["direction"] == "import"
                assert send["shape"] is None and send["nbytes"] is None
                bulk_transport.send_import(send["endpoint"], send["token"], target, timeout=30.0)
                assert bulk_transport.wait_job(send["token"], timeout=30.0)
                status = bulk_transport.job_status(send["token"])
                assert status["received_bytes"] == int(target.nbytes)

                verify = await bridge.call(
                    "inspect_field", session_id=session_id, field="rho_grid", transport="shm"
                )
                assert "error" not in verify, verify.get("error")
                restored = np.array(_attach(verify))
                bulk_transport.detach_all()
                assert np.array_equal(restored, target), "socket 写回必须逐位落进驻留"
                return {
                    "nbytes": int(values.nbytes),
                    "fallback_kind": descriptor["kind"],
                    "budget_kind": budget["transport"]["kind"],
                    "max_abs_diff": float(np.max(np.abs(restored - target))),
                }
            finally:
                await bridge.call("close", session_id=session_id)

    return asyncio.run(scenario())


def test_socket_fallback_chain_is_real(monkeypatch: pytest.MonkeyPatch) -> None:
    """退路链真跑：shm 不可用 / 容量不足 → socket；socket 写回逐位落进驻留。"""
    reason = _skip_reason("threads")
    assert reason is None, reason
    measured = _fallback_measure(monkeypatch)
    assert measured["fallback_kind"] == bulk_transport.KIND_SOCKET
    assert measured["budget_kind"] == bulk_transport.KIND_SOCKET
    assert measured["max_abs_diff"] == 0.0
    assert measured["nbytes"] == 9261 * 8


def test_tool_surface_and_inline_threshold_are_untouched() -> None:
    """tool 面 73（bulk 通道本身不新增 tool；admmod/pwproj/网格原语/谱求和/球格点/E3 allocate_boxes/盒原语/wave-23 C17 gantt_tool、C18 flamegraph_tool、SI-1 calc_ir_kpoints、SI-2 symmetrize_forces 已计）；缺省 4096 内联路径不变。"""

    async def scenario() -> tuple[int, dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            listing = [
                tool
                for tool in await bridge.listing()
                if tool.name != "select_tool_group"
            ]
            session_id = await _open_session(bridge, "threads")
            try:
                small_default = await bridge.call(
                    "inspect_field", session_id=session_id, field="evals", kpoint=0
                )
                small_transport = await bridge.call(
                    "inspect_field",
                    session_id=session_id,
                    field="evals",
                    kpoint=0,
                    transport="shm",
                )
                large_default = await bridge.call(
                    "inspect_field", session_id=session_id, field="rho_grid"
                )
                return len(listing), small_default, small_transport, large_default
            finally:
                await bridge.call("close", session_id=session_id)

    count, small_default, small_transport, large_default = asyncio.run(scenario())
    assert count == 73, "bulk transport 本身不新增 tool（pwproj 两枚 + feedback + 导航两枚 + execute_sequence + W3 网格原语两枚 + W6 谱求和/球格点两枚 + E3 allocate_boxes + wave-22 盒原语六枚 + wave-23 C17 gantt_tool、C18 flamegraph_tool + SI-1 calc_ir_kpoints、SI-2 symmetrize_forces 已计入）"
    assert small_default["data"] is not None, "缺省路径 ≤4096 元素仍内联（阈值不放宽）"
    assert small_transport["data"] is None, "显式 transport 时即使小数组也走通道"
    assert small_transport["transport"]["nbytes"] == 2 * 8
    assert large_default["data"] is None, "缺省路径超 4096 元素仍只回句柄"
    assert "transport" not in large_default
