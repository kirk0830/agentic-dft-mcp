"""07b-1 门：``GpuWorkspace`` 跨 SCF 运行的 device 缓冲复用（同形 zero-fill 复用 / 异形重分配）。

卡片 ``docs/tasks/wave-4/07b-gpu-workspace-reuse-kctx.md`` §07b-1 的五条测试门：

① 同形 re-setup 后 device 指针不变（``cupy`` ``mem.ptr`` 身份断言）——不重新分配；
② 脏缓冲复用后 SCF 结果与全新分配**逐位一致**（复用必须 zero-fill，残留值不得漏进下一次运行）；
③ 异形 re-setup 正确重分配（形状变只重分配受影响场）；
④ 同 session 连续两运行逐位一致（run-to-run 门扩展到跨运行）；
⑤ lifecycle 显存预算门不回归（vram 上界 + 重用不累加驻留）。
另附 caller-owned None 哨兵路径审计：驻留输出槽路径不触发额外 device 分配。

数值口径（ADR-0030 增补 A1 契约 7）：GPU vs CPU oracle 只做紧容差 1e-8 对照（既有 case 门），
本模块只钉 **GPU 轨内部逐位**——同一设备、同一实现对同一输入的重复运行必须逐位相等。
"""

from __future__ import annotations

import numpy as np
import pytest
from adm.scf.input import prepare_input
from adm.session import reference_scf
from adm.session._gpu.fields import FIELDS, NONE
from gpu_cases import SI_EXPANSION, SI_NBAND, CASES, gpu_only, gpu_session, si_setup_args

pytestmark = gpu_only

#: 复用语义词用的代表案例（Γ-only Si）：多 k/SiC 的同一代码路径已由 oracle 对照覆盖。
REUSE_CASE = "si-gamma"

#: 显存预算上界（与 ``test_gpu_session_lifecycle`` 的 lifecycle 门同一口径：256 MiB）。
VRAM_LIMIT_BYTES = 256 * 2**20


def _workspace(session):
    """当前驻留工作区（已 setup 且未 clean）。"""
    return session._impl._open_workspace()


def _vram(session) -> int:
    """device 驻留字节数（``residency_bytes`` 是 GPU 轨 affordance，facade 不代理）。"""
    return int(session._impl.residency_bytes())


def _ptrs(session) -> dict:
    """全部**已就绪**驻留场的 device 指针 ``{(场名, 索引): mem.ptr}``（未就绪组跳过）。"""
    return {key: entry[0] for key, entry in _entries(session).items()}


def _entries(session) -> dict:
    """全部**已就绪**驻留场 ``{(场名, 索引): (mem.ptr, shape)}``（未就绪组跳过）。"""
    workspace = _workspace(session)
    entries = {}
    for name, spec in FIELDS.items():
        if not workspace.ready(spec.group):
            continue
        items = [workspace.array(name)] if spec.kind == NONE else workspace.arrays(name)
        for index, item in enumerate(items):
            key = (name, -1 if spec.kind == NONE else index)
            entries[key] = (int(item.data.mem.ptr), tuple(item.shape))
    return entries


def _prepare_main(session) -> None:
    """备料 eigensolve/kb/rho/potential 四组（不跑物理，只建驻留槽）。"""
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(np.array([0], dtype=np.int32), 1)
    session.allocate_rho()
    session.allocate_potential()


def _poison(session) -> None:
    """把全部**已就绪**驻留槽写成脏值（浮点/复数 NaN，整型 -1）：复用路径若漏覆盖即暴露。"""
    workspace = _workspace(session)
    cupy = workspace.cupy
    for name, spec in FIELDS.items():
        if not workspace.ready(spec.group):
            continue
        items = [workspace.array(name)] if spec.kind == NONE else workspace.arrays(name)
        for item in items:
            if np.issubdtype(np.dtype(item.dtype), np.integer):
                item.fill(-1)
                continue
            dirty = cupy.nan + (cupy.nan * 1j if item.dtype == cupy.complex128 else 0)
            item.fill(dirty)


def _assert_bitwise_equal(left: dict, right: dict, what: str) -> None:
    """两份 ``reference_scf`` 结果逐位相等（能量标量 + 密度/力/谱/占据数组）。"""
    assert left["converged"] is True, f"{what}: 左侧未收敛"
    assert right["converged"] is True, f"{what}: 右侧未收敛"
    assert left["energy"] == right["energy"], f"{what}: energy 非逐位相同"
    assert left["free_energy"] == right["free_energy"], f"{what}: free_energy 非逐位相同"
    for key in ("forces", "rho_grid", "occupation"):
        assert np.array_equal(left[key], right[key]), f"{what}: {key} 非逐位相同"
    reference = right["evals"]
    assert len(left["evals"]) == len(reference), f"{what}: 逐 k 谱个数不同"
    for ik, (lhs, rhs) in enumerate(zip(left["evals"], reference)):
        assert np.array_equal(lhs, rhs), f"{what}: evals[{ik}] 非逐位相同"


def _run(name: str, session) -> dict:
    builder, kwargs, extra = CASES[name]
    return reference_scf(session, prepare_input(builder()), **kwargs, **extra)


def test_same_shape_resetup_keeps_device_buffers() -> None:
    """① 同形 re-setup：device 指针逐场不变（零重分配），且已 prepare 的组按旧契约失效。"""
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(cell, cutoff, k_cart)
        _prepare_main(session)
        before = _ptrs(session)
        vram_before = _vram(session)
        assert before and vram_before > 0

        session.setup(cell, cutoff, k_cart)
        assert session.eigensolve_ready is False, "重入 setup 后已 prepare 的组须失效"
        setup_ptrs = {key: ptr for key, ptr in before.items() if key[0] in ("rho_grid", "rho_g")}
        after_setup = _ptrs(session)
        for key, ptr in setup_ptrs.items():
            assert after_setup[key] == ptr, f"setup 组 {key} 重入后被重新分配"
        with pytest.raises(RuntimeError, match="allocate"):
            _workspace(session).array("wfc", 0)

        _prepare_main(session)
        assert _ptrs(session) == before, "同形重入后的 device 指针须与首轮逐一相同"
        assert _vram(session) == vram_before, "同形重入后驻留总量须不变"


def test_dirty_reuse_matches_fresh_allocation() -> None:
    """② 驻留槽全写 NaN 后复用跑 SCF：结果与全新 session 的首次运行逐位一致（zero-fill 兜住）。"""
    with gpu_session() as reused:
        first = _run(REUSE_CASE, reused)
        pointers = _ptrs(reused)
        _poison(reused)
        second = _run(REUSE_CASE, reused)
        assert _ptrs(reused) == pointers, "第二轮须复用首轮的同一批 device 缓冲（复用路径真被走到）"
    with gpu_session() as fresh:
        third = _run(REUSE_CASE, fresh)
    assert first["converged"] is True
    _assert_bitwise_equal(second, third, "脏缓冲复用 vs 全新分配")


def test_different_shape_resetup_reallocates() -> None:
    """③ 异形 re-setup：逐 k 形状随布局走（同形项复用、异形项重分配），npt 变则整网格场重分配。"""
    with gpu_session() as session:
        cell, cutoff, gamma_k = si_setup_args()
        session.setup(cell, cutoff, gamma_k)
        _prepare_main(session)
        gamma = _entries(session)

        # (a) 同 npt、k 点数/球长变：`wfc` 列表长度与逐 k 形状跟着变（只有形状变了的项换指针）。
        _, _, multik_k = si_setup_args((2, 2, 2))
        session.setup(cell, cutoff, multik_k)
        _prepare_main(session)
        workspace = _workspace(session)
        assert session.nk == 8
        shapes = [tuple(workspace.array("wfc", ik).shape) for ik in range(int(session.nk))]
        assert shapes == [(SI_NBAND, workspace.layout.ng(ik)) for ik in range(session.nk)]
        multik = _entries(session)
        reused = [
            key
            for key, (ptr, shape) in multik.items()
            if key in gamma and shape == gamma[key][1] and ptr == gamma[key][0]
        ]
        reallocated = [
            key
            for key, (ptr, shape) in multik.items()
            if key in gamma and shape == gamma[key][1] and ptr != gamma[key][0]
        ]
        assert reused, "同形槽应当复用（device 指针不变）"
        assert not reallocated, f"同形槽被重新分配：{reallocated}"
        assert len(multik) > len(gamma), "异形布局新增了逐 k 槽"

        # (b) cutoff 变 ⇒ npt 变：整网格标量场必须按新 npt 重分配（旧形状缓冲绝不沿用）。
        old_npt = int(workspace.npt)
        session.setup(cell, cutoff * 0.5, multik_k)
        _prepare_main(session)
        workspace = _workspace(session)
        assert int(workspace.npt) != old_npt
        for name in ("rho_grid", "rho_g", "potential_grid_field", "potential_g", "rho_complex"):
            assert workspace.array(name).shape == (int(workspace.npt),), f"{name} 未按 npt 重分配"
        assert _vram(session) < VRAM_LIMIT_BYTES


def test_consecutive_runs_bitwise_identical() -> None:
    """④ 同一 session 连续两运行（第二轮全程复用 device 缓冲）逐位一致。"""
    with gpu_session() as session:
        first = _run(REUSE_CASE, session)
        pointers = _ptrs(session)
        second = _run(REUSE_CASE, session)
        assert _ptrs(session) == pointers, "第二运行须复用首轮的 device 缓冲（零重分配）"
    _assert_bitwise_equal(second, first, "同 session 连续两运行")


def test_reuse_does_not_grow_residency() -> None:
    """⑤ 显存预算门不回归：复用后驻留字节与首轮相同且远小于上界（不累加、不泄漏）。"""
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(cell, cutoff, k_cart)
        _prepare_main(session)
        first = _vram(session)
        assert 0 < first < VRAM_LIMIT_BYTES
        session.setup(cell, cutoff, k_cart)
        assert _vram(session) == first, "同形 re-setup 的驻留总量须不变（复用而非重分配）"
        _prepare_main(session)
        assert _vram(session) == first
        session.clean()
        assert _vram(session) == 0


def test_none_sentinel_paths_allocate_nothing() -> None:
    """caller-owned None 哨兵审计：驻留输出槽路径（hpsi/grid_to_g/g_to_grid）零额外 device 分配。"""
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(cell, cutoff, k_cart)
        _prepare_main(session)
        before = _ptrs(session)
        residency = _vram(session)

        session.hpsi(0)  # psi=None（驻留 wfc）→ result=None（驻留 hpsi_apply）
        session.grid_to_g()  # rho_complex → rho_g
        session.g_to_grid()  # rho_g → rho_complex
        assert _ptrs(session) == before, "None 哨兵路径不得替换驻留缓冲"
        assert _vram(session) == residency, "None 哨兵路径不得增加 device 驻留"

        out_g = np.zeros(int(_workspace(session).npt), dtype=np.complex128)
        session.grid_to_g(None, out_g)  # 显式 caller-owned 输出：仍不新增驻留
        result = np.zeros_like(session.hpsi_apply(0))
        session.hpsi(0, result=result)  # 同上（threads 轨同一 None 哨兵语义）
        assert _ptrs(session) == before
        assert _vram(session) == residency
