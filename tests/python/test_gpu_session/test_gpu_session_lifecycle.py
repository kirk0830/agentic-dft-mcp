"""07a 门 4：facade 第三分支、入口守卫语义与 device 驻留生命周期。

本模块把 07a 修掉的**根本 bug** 钉成回归：``_open_workspace()`` 曾是「守卫后 ``return cupy``」，
于是需要工作区的调用点（``prepare_*`` 的 ``allocate_*``、视图快照）拿到的是 cupy 模块而非
``GpuWorkspace``；同一入口一旦兼作两种语义，任何只在一侧测过的路径都会在另一侧炸。修复后语义
**唯一**：返回 :class:`GpuWorkspace`，需要 cupy 的调用点取 ``workspace.cupy``。

另外覆盖：facade ``backend="gpu"`` 惰性分支能构造、未 setup / 已 clean 的入口守卫、``clean()``
后驻留字节归零、``setup()`` 可重入。
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import (
    SI_EXPANSION,
    SI_NBAND,
    GpuSession,
    GpuWorkspace,
    Session,
    gpu_only,
    gpu_session,
    si_setup_args,
)

pytestmark = gpu_only


def _vram(session: Session) -> int:
    """device 驻留字节数（``residency_bytes`` 是 GPU 轨 affordance，facade 不代理，故走 ``_impl``）。"""
    return int(session._impl.residency_bytes())


def test_facade_builds_gpu_backend() -> None:
    """``Session(backend="gpu")`` 落到 GpuSession（facade 第三分支），初始未 setup、驻留为 0。"""
    with gpu_session() as session:
        assert isinstance(session._impl, GpuSession)
        assert session.backend == "gpu"
        assert session.closed is False
        assert _vram(session) == 0
        assert session.nplane_local == 0
        assert session.ngrid_x == 0


def test_open_workspace_returns_resident_workspace() -> None:
    """回归钉：``_open_workspace()`` 返回驻留工作区实例，cupy 模块只从 ``workspace.cupy`` 取。"""
    cupy = pytest.importorskip("cupy")
    with gpu_session() as session:
        session.setup(*si_setup_args())
        workspace = session._impl._open_workspace()
        assert isinstance(workspace, GpuWorkspace)
        assert workspace is session._impl._workspace
        assert workspace is not cupy
        assert workspace.cupy is cupy


def test_prepare_after_setup_allocates_device_groups() -> None:
    """setup 后 ``prepare_*`` 走 ``allocate_*``（首行 bug 的现行断言：拿到的是工作区不是模块）。"""
    with gpu_session() as session:
        session.setup(*si_setup_args())
        baseline = _vram(session)
        session.prepare_eigensolve(SI_NBAND, SI_EXPANSION)
        session.prepare_rho()
        session.prepare_potential()
        assert _vram(session) > baseline
        assert session.eigensolve_ready is True
        assert session.rho_ready is True
        assert session.potential_ready is True
        assert session.kb_ready is False
        assert session.forces_ready is False
        assert session.nk >= 1
        assert session.nband == SI_NBAND


def test_residency_stays_within_device_budget() -> None:
    """显存预算意识（8.52 GB sm_120）：Si 单次 SCF 驻留须远小于预算（禁 ``ng×ng`` 全物化）。

    实测 Si Γ 全备料约 1.3 MiB、2×2×2 约 1.8 MiB；上界给 256 MiB 留百倍余量，同时能抓住
    任何把网格平方级稠密矩阵物化的回归（``npt = 9261`` 的 ``ng×ng`` 复矩阵即 686 MB）。
    """
    limit_bytes = 256 * 2**20
    with gpu_session() as session:
        session.setup(*si_setup_args())
        session.prepare_eigensolve(SI_NBAND, SI_EXPANSION)
        session.prepare_rho()
        session.prepare_potential()
        residency = _vram(session)
        assert 0 < residency < limit_bytes, f"device 驻留 {residency} 字节超出预算上界 {limit_bytes}"


#: 未 setup / 已 clean 时必须 ``RuntimeError`` 的入口（每项都是 ``_open_workspace`` 的调用点）。
GUARDED_ENTRIES: dict[str, object] = {
    "prepare_eigensolve": lambda session: session.prepare_eigensolve(SI_NBAND, SI_EXPANSION),
    "prepare_kb": lambda session: session.prepare_kb(np.array([0], dtype=np.int32), 1),
    "prepare_rho": lambda session: session.prepare_rho(),
    "prepare_potential": lambda session: session.prepare_potential(),
    "prepare_forces": lambda session: session.prepare_forces(
        1, [np.array([0], dtype=np.int32)], [16], np.zeros(1, dtype=np.uint8), np.zeros(1, np.int32), 5.0
    ),
    "eigensolve": lambda session: session.eigensolve(0, SI_NBAND, 1e-8, 10, SI_EXPANSION, 20),
    "hpsi": lambda session: session.hpsi(0),
    "rayleigh_ritz": lambda session: session.rayleigh_ritz(0, SI_NBAND),
    "accept_wfc": lambda session: session.accept_wfc(0),
    "rho_from_wfc": lambda session: session.rho_from_wfc(0, occupation=np.ones(1)),
    "potential_grid": lambda session: session.potential_grid(),
    "grid_to_g": lambda session: session.grid_to_g(),
    "g_to_grid": lambda session: session.g_to_grid(),
    "forces": lambda session: session.forces(
        np.zeros(1, dtype=np.int32),
        [np.array([0], dtype=np.int32)],
        np.zeros(1, dtype=np.uint8),
        [np.ones(1)],
        np.ones(1),
        0.3,
    ),
    "positions_view": lambda session: session.positions(),
    "wfc_view": lambda session: session.wfc(0),
    "rho_grid_view": lambda session: session.rho_grid(),
    "map_wave": lambda session: session.map_wave(0),
}


@pytest.mark.parametrize("entry", sorted(GUARDED_ENTRIES))
def test_guarded_entries_raise_before_setup(entry: str) -> None:
    """未 setup：每个 ``_open_workspace`` 调用点都 ``RuntimeError``（不留半初始化路径）。"""
    with gpu_session() as session:
        with pytest.raises(RuntimeError, match="setup|clean"):
            GUARDED_ENTRIES[entry](session)


@pytest.mark.parametrize("entry", sorted(GUARDED_ENTRIES))
def test_guarded_entries_raise_after_clean(entry: str) -> None:
    """``clean()`` 后同样一律 ``RuntimeError``（已释放的 device 缓冲不得再被碰）。"""
    with gpu_session() as session:
        session.setup(*si_setup_args())
        session.prepare_eigensolve(SI_NBAND, SI_EXPANSION)
        session.prepare_rho()
        session.prepare_potential()
        session.clean()
        assert session.closed is True
        assert _vram(session) == 0
        with pytest.raises(RuntimeError, match="clean|setup"):
            GUARDED_ENTRIES[entry](session)


def test_setup_is_reentrant() -> None:
    """``clean()`` 后可重新 ``setup``（重开驻留）；重复 ``setup`` 不累加驻留泄漏。"""
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(cell, cutoff, k_cart)
        first = _vram(session)
        assert first > 0
        session.setup(cell, cutoff, k_cart)
        assert _vram(session) == first
        session.clean()
        assert _vram(session) == 0
        session.setup(cell, cutoff, k_cart)
        assert session.closed is False
        assert _vram(session) == first


def test_unimplemented_object_accessors_are_explicit() -> None:
    """GPU 轨没有 MPI 划分 ⇒ ``comm`` / ``partition_*`` 显式 ``NotImplementedError``（不返假对象）。"""
    with gpu_session() as session:
        for name in ("comm", "partition_wave", "partition_density"):
            with pytest.raises(NotImplementedError):
                getattr(session, name)
