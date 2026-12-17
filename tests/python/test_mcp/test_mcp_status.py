"""``session_status`` 诊断 + facade 三轨同形追加入口（16c-1 卡验收标准 1 的 status 部分）。

facade 追加的三个成员（``residency_bytes`` / ``n_ranks`` / ``close``）在**本 env**只能验证
threads 轨真值；gpu/mpi 分支的口径由各自 env 的套件覆盖（GPU 显存真值 / MPI server 停机）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.mcp import SCALAR_NAMES, resident_bytes, session_status
from adm.mcp._data import READY_BITS
from adm.mcp._fields import GROUPS
from adm.session import Session
from adm.session._bytes import measure_bytes

#: 需要 k 索引的场（``residency_bytes`` 独立复算用；与 registry 的索引槽语义同源）。
_PER_K = frozenset({"wfc", "wfc_back", "hpsi_apply", "evals", "kinetic", "g_shifted", "kb_p"})


def _wire_ready_bits() -> dict[str, int]:
    """wire 契约的 ready 位（``adm.rpc`` 包 ``__init__`` 拉 msgpack codec ⇒ 惰性 import，
    使本模块在只装 numpy 的 env 里仍可收集；缺 msgpack 时这两个用例 skip 而非整模块报错）。

    25e-1a 已分配 ``READY_PWPROJ``（bit 7）；25e-1b 撤掉旧的「末位特判」改走 ops 主路径。
    """
    pytest.importorskip("msgpack")
    from adm.rpc import ops  # noqa: PLC0415 - 见 docstring：延迟到用时才拉 codec

    return {group: getattr(ops, f"READY_{group.upper()}") for group in GROUPS}


def test_ready_bits_match_wire() -> None:
    """本层的就绪位与 wire 契约逐位相同（两处定义由这条把守，防止位序漂移）。"""
    assert READY_BITS == _wire_ready_bits()


def test_status_reports_21_scalars(session_id: str, registry, thread_session) -> None:
    """21 标量逐个等于 facade 属性（折叠入口不得自己发明口径）。"""
    metadata = session_status(session_id, registry=registry)
    scalars = metadata["scalars"]
    assert len(SCALAR_NAMES) == 21
    assert list(scalars) == list(SCALAR_NAMES)
    for name in SCALAR_NAMES:
        assert scalars[name] == getattr(thread_session, name), name


def test_status_ready_mask_follows_allocate_groups(session_id: str, registry) -> None:
    """就绪位掩码与 6 个就绪位一一对应（setup + 四组已分配；力组未分配）。"""
    mask = session_status(session_id, registry=registry)["ready_mask"]
    wire = _wire_ready_bits()
    expected = wire["setup"] | wire["eigensolve"] | wire["kb"] | wire["rho"] | wire["potential"]
    assert mask == expected
    assert not mask & READY_BITS["forces"]


def test_status_diagnostics_carry_budget_and_parallelism(session_id: str, registry) -> None:
    """诊断三项：backend / residency_bytes（byte 账）/ n_ranks（threads 恒 1）。"""
    metadata = session_status(session_id, registry=registry)
    diagnostics = metadata["diagnostics"]
    assert diagnostics["backend"] == "threads"
    assert diagnostics["n_ranks"] == 1
    assert diagnostics["residency_bytes"] > 0


def test_status_handles_cover_ready_exposed_fields_only(session_id: str, registry) -> None:
    """句柄表只列"本轨可达 + 已就绪 + 非内部"的场（agent 据此知道什么能立刻取）。"""
    handles = session_status(session_id, registry=registry)["handles"]
    assert "rho_g" in handles and "wfc" in handles and "vh_g" in handles
    assert handles["rho_g"] == f"buf://session/{session_id}/rho_g"
    assert "potential_g" not in handles
    assert "hpsi_rotated" not in handles
    assert "positions" not in handles
    for field, handle in handles.items():
        assert handle == f"buf://session/{session_id}/{field}"


def test_status_unknown_session_is_error_metadata(registry) -> None:
    metadata = session_status("s-nope", registry=registry)
    assert metadata["error"]["code"] == "unknown_session"
    assert metadata["handles"] == {}
    assert "scalars" not in metadata


def test_status_after_close_is_error_metadata(session_id: str, registry, thread_session) -> None:
    """close 之后问状态：回 ``session_closed`` 错误 metadata（标量已不可读，不能崩）。"""
    thread_session.close()
    metadata = session_status(session_id, registry=registry)
    assert metadata["error"]["code"] == "session_closed"
    assert metadata["context"]["backend"] == "threads"
    assert [entry["action"] for entry in metadata["affordances"]] == ["setup", "open_session"]
    assert "scalars" not in metadata


def test_resident_bytes_accounts_every_ready_exposed_field(registry, thread_session) -> None:
    """threads 口径 = registry 驱动逐场 ``nbytes`` 之和（独立复算对照，不是自证）。"""
    expected = 0
    for name in ("rho_grid", "rho_g", "potential_grid_field", "wfc", "wfc_back", "hpsi_apply",
                 "evals", "kinetic", "g_shifted", "kb_p", "rho_complex", "vh_g",
                 "vloc_g", "vxc_grid", "vxc_complex", "vxc_g"):
        if name in _PER_K:
            expected += int(np.asarray(getattr(thread_session, name)(0)).nbytes)
        else:
            expected += int(np.asarray(getattr(thread_session, name)()).nbytes)
    # 25e-3b：全矩阵观测 kb_c 已删（不再计入字节账）；逐物种耦合块 kb_c_block 属 SPECIES
    # 索引场——枚举槽取 forces_nspecies，本夹具未 allocate_forces（== 0）⇒ 无可枚举槽、不计入。
    assert thread_session.forces_nspecies == 0
    assert thread_session.residency_bytes == expected
    assert measure_bytes(thread_session) == expected
    assert resident_bytes(thread_session) == expected


def test_residency_bytes_grows_with_allocation(registry) -> None:
    """纯分配就涨字节（诊断要对"分配了没"敏感），clean 后归零。"""
    session = Session()
    session.setup((np.eye(3) * 10.0).ravel(), 5.0, np.zeros((1, 3)))
    after_setup = session.residency_bytes
    session.allocate_eigensolve(4, 2)
    after_eigensolve = session.residency_bytes
    assert 0 < after_setup < after_eigensolve
    session.close()
    assert session.residency_bytes == 0


def test_n_ranks_is_one_for_non_mpi_tracks() -> None:
    """threads/gpu 的并行维度不是 rank 并行（threads 用 ``n_threads``，gpu 是单设备）。"""
    session = Session()
    try:
        assert session.backend == "threads"
        assert session.n_ranks == 1
    finally:
        session.close()


def test_close_frees_and_is_idempotent() -> None:
    """``close`` 幂等；关闭后 ``closed`` 为真、字节账为 0（收尾路径不得抛错）。"""
    session = Session()
    session.close()
    assert session.closed is True
    session.close()
    assert session.closed is True
    assert session.residency_bytes == 0
    with pytest.raises(RuntimeError):
        session.rho_grid()


def test_close_then_setup_reopens_on_non_mpi_track() -> None:
    """threads 轨 ``close`` 只清计算上下文 ⇒ 可重 setup 重开（与 mpi 停机语义不同）。"""
    session = Session()
    session.setup((np.eye(3) * 10.0).ravel(), 5.0, np.zeros((1, 3)))
    session.close()
    session.setup((np.eye(3) * 10.0).ravel(), 5.0, np.zeros((1, 3)))
    assert session.closed is False and session.setup_done is True
    session.close()


class _HandleSession:
    """``resident_handles`` 的桩会话：只给就绪位/标量/映射槽，不触任何计算轨。"""

    def __init__(self, backend: str, mapping: object | None, kb_rank: int) -> None:
        self.backend = backend
        self.kb_rank = int(kb_rank)
        self._atomic_radial_mapping = mapping
        self.setup_done = True
        self.eigensolve_ready = False
        self.kb_ready = True
        self.rho_ready = False
        self.potential_ready = False
        self.forces_ready = False
        self.stress_ready = False
        self.pwproj_ready = True


def test_resident_handles_gpu_mpi_pwproj_p_requires_covering_mapping() -> None:
    """GPU/MPI 句柄发现：仅映射已建且置换表覆盖全 pwproj 列块时发布 ``pwproj_p``。

    未建映射/多物种非覆盖不宣传，``kb_p`` 与其余场保留；threads 轨不应用覆盖条件。
    """
    from adm.mcp._data import resident_handles  # noqa: PLC0415
    from adm.session import AtomicRadialFlattenedMapping  # noqa: PLC0415

    single = AtomicRadialFlattenedMapping((2,), ((0, 1),), ({0: 2, 1: 1},))
    multi = AtomicRadialFlattenedMapping(
        (2, 1), ((0, 1), (0, 1, 2)), ({0: 2, 1: 1}, {0: 1, 1: 2, 2: 1})
    )
    for backend in ("gpu", "mpi"):
        missing = resident_handles(_HandleSession(backend, None, single.rank), "s")
        assert "kb_p" in missing and "pwproj_p" not in missing
        covered = resident_handles(_HandleSession(backend, single, single.rank), "s")
        assert "pwproj_p" in covered and "kb_p" in covered
        non_covered = resident_handles(_HandleSession(backend, multi, multi.rank), "s")
        assert "pwproj_p" not in non_covered and "kb_p" in non_covered
    threads = resident_handles(_HandleSession("threads", None, 0), "s")
    assert "pwproj_p" in threads


def test_resident_handles_gpu_omits_unreadable_potential_g() -> None:
    """GPU ``potential_g`` 无公开 reader ⇒ 句柄发现静态跳过（不发布假可读句柄）。"""
    from adm.mcp._data import resident_handles  # noqa: PLC0415

    stub = _HandleSession("gpu", None, 0)
    stub.potential_ready = True
    handles = resident_handles(stub, "s")
    assert "potential_g" not in handles
    assert {"rho_grid", "rho_g", "potential_grid_field", "vh_g", "vloc_g"} <= set(handles)
