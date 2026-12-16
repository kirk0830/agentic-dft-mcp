"""25e-2c：GPU forces/stress **device 链**验收（冻结 numpy 参考交叉验证 + 零 G 规模跨界）。

钉住三件事（ADR-0052 A3.5/A3.7、ADR-0053 D1）：

1. **forces 设备链 vs 冻结 numpy 参考**：同一批驻留快照扫出的入参喂
   :func:`adm.scf.forces.calc_forces`（冻结核）与 ``GpuSession.forces``（device 链：
   cuFFT 密度 + form-factor 力 + 消费驻留 P 的 KB 梯度收缩 + Ewald 小表项），逐原子分量
   容差级对照（门 1e-10·max(1, 量级)；实测 ~1e-15）。
2. **零 G 规模 host↔device 搬运**：把 ``cupy.asnumpy`` 挂 spy 跑 ``forces`` 与七个
   ``stress_*`` 原语，断言**每一次**回传的数组都 < npt（只有小归约量：能量标量、(3,3) 项、
   O(nband·rank) becp、小表坐标/径向网格）。
3. **消费驻留 P，不重算 β̂**：``stress_nonlocal`` 调用期间 ``calc_kb_factorization`` 零调用
   （25e-2b host 重算路径已随本卡退役，机制 G）。
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import Session, gpu_only
from si_fixtures import (
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_SPECIES_INDEX,
    PP_PATH,
    read_upf,
    si_input,
)

from adm.scf import forces as frozen_forces
from adm.scf import prepare_input
from adm.scf.ewald import _select_alpha
from adm.scf.stress_analytic import ewald_reference
from adm.session import reference_scf
from adm.session._stress import allocate_stress, init_stress_staging
from adm.session._stress_species import _species_columns

pytestmark = gpu_only

#: 参考 SCF 的收敛门（与 test_gpu_stress / test_gpu_stress_species 同一档）。
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 设备链 vs 冻结 numpy 参考（跨实现容差级；实测 ~1e-15）。
CHAIN_TOL = 1e-10


def _impl(session: Session):
    return session._impl


def _occupations(reference: dict) -> list[np.ndarray]:
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


@pytest.fixture(scope="module")
def stage():
    """Si Γ 紧收敛参考态 → stress staging（一篇夹具，forces/stress 两个验收共用）。"""
    upf = read_upf(PP_PATH)
    session = Session(backend="gpu")
    try:
        reference = reference_scf(session, prepare_input(si_input()), use_nlcc=False, **TIGHT_SCF)
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(cell, positions, charges, SI_CUTOFF_HARTREE, float(session.volume))
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(session, upf, positions, charges, ewald)
        occupations = _occupations(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        yield {
            "cutoff_rho": float(session.forces_cutoff_rho_hartree),
            "upf": upf,
            "session": session,
            "reference": reference,
            "positions": positions,
            "charges": charges,
            "ewald": ewald,
            "occupations": occupations,
            "kweights": kweights,
        }
    finally:
        session.clean()


def _forces_arguments(stage):
    """``session.forces`` 的实参（与 ``_reference._calc_forces`` 同一套元数据）。"""
    upf = stage["upf"]
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    return (
        SI_SPECIES_INDEX,
        [SI_ANGULAR],
        presence,
        stage["occupations"],
        stage["kweights"],
        0.0,  # 自动哨兵（与 MCP tool 缺省一致）
    )


def _frozen_forces_reference(stage, session) -> np.ndarray:
    """同批次输入喂冻结 numpy 参考 ``calc_forces``（独立装配，不引用被测装配的数值）。"""
    upf = stage["upf"]
    impl = _impl(session)
    layout = impl._layout
    occupations = stage["occupations"]
    charges = np.asarray(session.charges(), dtype=np.float64)
    mesh = upf["mesh"]
    presence = [1 if upf["nlcc"] is not None else 0]
    core = [
        np.asarray(session.core_form_factor(kappa), dtype=np.complex128)
        if presence[kappa]
        else None
        for kappa in range(len(presence))
    ]
    return frozen_forces.calc_forces(
        layout.lattice,
        np.asarray(session.positions(), dtype=np.float64),
        float(session.volume),
        np.asarray(layout.g_cart, dtype=np.float64),
        layout.grid_shape,
        np.asarray(session.rho_grid(), dtype=np.float64),
        np.asarray(session.vxc_grid(), dtype=np.float64),
        [np.asarray(session.vloc_form_factor(0), dtype=np.complex128)],
        core,
        upf["nonlocal"]["beta"],
        np.asarray(upf["nonlocal"]["dij"], dtype=np.float64),
        np.asarray(mesh["r"], dtype=np.float64),
        np.asarray(mesh["rab"], dtype=np.float64),
        [
            np.asarray(session.wfc(ik), dtype=np.complex128)[: int(occupation.size)]
            for ik, occupation in enumerate(occupations)
        ],
        [np.asarray(item, dtype=np.float64) for item in occupations],
        [np.asarray(session.g_shifted(ik), dtype=np.float64) for ik in range(len(occupations))],
        np.asarray(stage["kweights"], dtype=np.float64),
        charges,
        float(session.forces_cutoff_rho_hartree),
        species_index=SI_SPECIES_INDEX,
    )


def test_forces_chain_matches_frozen_numpy_reference(stage):
    """forces 设备链 vs 冻结 numpy 参考（同批驻留快照）：``1e-10`` 容差级。"""
    session = stage["session"]
    impl = _impl(session)
    status, force = impl.forces(*_forces_arguments(stage))
    assert int(status) == 0
    expected = _frozen_forces_reference(stage, session)
    scale = max(float(np.max(np.abs(expected))), 1.0)
    deviation = float(np.max(np.abs(np.asarray(force) - expected)))
    assert deviation <= CHAIN_TOL * scale, f"forces |device − frozen| = {deviation:.3e}"
    # 参考环里同一次原语调用的返回值（同 session 同态）应逐位一致（device 实现自身确定）。
    assert np.array_equal(np.asarray(force), np.asarray(stage["reference"]["forces"]))


def test_forces_and_stress_primitives_transfer_no_g_scale(stage):
    """零 G 规模跨界：``forces`` 与七个 ``stress_*`` 原语的 ``cupy.asnumpy`` 回传全 < npt。"""
    import cupy

    session = stage["session"]
    impl = _impl(session)
    npt = int(impl._layout.npt)
    occupations = stage["occupations"]
    kweights = stage["kweights"]
    ewald = stage["ewald"]
    g_count = int(np.asarray(ewald["g_cart"]).reshape(-1, 3).shape[0])
    pair_count = int(np.asarray(ewald["pair_distances"]).reshape(-1).size)
    columns = _species_columns(impl, 1)
    overlap = (
        np.asarray(session.wfc(0), dtype=np.complex128)[: occupations[0].size]
        @ np.conj(np.asarray(session.kb_p(0), dtype=np.complex128)[:, columns[0]])
    )
    with patch.object(cupy, "asnumpy", wraps=cupy.asnumpy) as spy:
        status, _force = impl.forces(*_forces_arguments(stage))
        assert int(status) == 0
        status, _ = impl.stress_kinetic(0, occupations[0])
        assert int(status) == 0
        status, _ = impl.stress_nonlocal(0, occupations[0], [SI_ANGULAR], overlap, 0)
        assert int(status) == 0
        for call in (
            lambda: impl.stress_hartree(0.0),
            lambda: impl.stress_xc(0.0),
            lambda: impl.stress_local(0.0),
            lambda: impl.stress_nlcc(0.0),
            lambda: impl.stress_ewald(0.0, float(ewald["total_charge"]), g_count, pair_count),
        ):
            status, _ = call()
            assert int(status) == 0
    sizes = [int(getattr(call.args[0], "size", 1)) for call in spy.call_args_list]
    assert sizes, "spy 未捕获任何 asnumpy 调用 ⇒ 本测试没有区分度"
    assert max(sizes) < npt, f"检测到 G 规模回传：max asnumpy 元素数 {max(sizes)} ≥ npt {npt}"


def test_nonlocal_does_not_recompute_projectors(stage):
    """消费驻留 P：``stress_nonlocal`` 期间 ``calc_kb_factorization`` 零调用（禁 host 重算 β̂）。"""
    session = stage["session"]
    impl = _impl(session)
    occupations = stage["occupations"]
    columns = _species_columns(impl, 1)
    overlap = (
        np.asarray(session.wfc(0), dtype=np.complex128)[: occupations[0].size]
        @ np.conj(np.asarray(session.kb_p(0), dtype=np.complex128)[:, columns[0]])
    )
    with patch("adm.scf.hamiltonian_gpu.calc_kb_factorization") as factorization:
        status, _ = impl.stress_nonlocal(0, occupations[0], [SI_ANGULAR], overlap, 0)
    assert int(status) == 0
    assert factorization.call_count == 0, "GPU 轨道消费驻留 kb_p，不得重算 KB 因子分解"


def test_kweight_auto_sentinel_still_matches_explicit_alpha(stage):
    """``alpha=0`` 自动哨兵仍解析为规则值（与显式 alpha 逐位同结果）。"""
    session = stage["session"]
    impl = _impl(session)
    arguments = list(_forces_arguments(stage))
    _, sentinel = impl.forces(*arguments)
    charges = np.asarray(stage["charges"], dtype=np.float64)
    arguments[-1] = float(
        _select_alpha(float(np.sum(charges)), float(np.sqrt(2.0 * stage["cutoff_rho"])))
    )
    _, explicit = impl.forces(*arguments)
    assert np.array_equal(sentinel, explicit)


def test_force_chain_requires_mapping_species_agreement(stage):
    """species_index 与 mapping 物种聚簇序不一致 ⇒ ``ValueError``（禁错位读 kb_p 列块）。"""
    session = stage["session"]
    arguments = list(_forces_arguments(stage))
    arguments[0] = np.array([1, 0], dtype=np.int32)  # 与 mapping 聚簇序 [0, 0] 不一致
    with pytest.raises(ValueError, match="species_index"):
        _impl(session).forces(*arguments)


def test_forces_stress_scratch_slots_are_accounted_and_filled(stage):
    """G7：forces/stress device 中间量槽在 ``allocate_forces`` 分配、记账入 ``residency_bytes``。"""
    from adm.session._gpu.fields import FIELDS

    session = stage["session"]
    impl = _impl(session)
    workspace = impl._open_workspace()
    npt = int(impl._layout.npt)
    assert workspace.ready("forces")
    for name in ("g_cart", "density_g", "vxc_g_forces", "stress_g_norm", "stress_weights"):
        assert FIELDS[name].group == "forces"
        assert workspace.array(name).shape[0] == npt
    expected = npt * (3 * 8 + 16 + 16 + 8 + 8)  # g_cart / density_g / vxc_g_forces / 两个 float 槽
    assert int(impl.residency_bytes()) >= expected
    assert np.array_equal(
        workspace.cupy.asnumpy(workspace.array("g_cart")),
        np.asarray(impl._layout.g_cart, dtype=np.float64),
    )


def test_forces_chain_consumes_kb_blocks_and_drops_d_e_slots(stage):
    """25e-2b/2c + 25e-3b 消费层：forces 与 stress_nonlocal 消费驻留 ``kb_c_block``；D/E 槽已删。

    钉消费：把驻留耦合块清零后 forces / stress_nonlocal 必须改变（禁旁路读别处），恢复后逐位回基线；
    并断言 D 径向四槽与 E 组耦合槽的访问器/写点在 facade 与 GPU 实现上均不存在。
    """
    session = stage["session"]
    impl = _impl(session)
    for name in (
        "beta_radial", "projector_coupling", "grid_radius", "grid_weights",
        "push_beta_radial", "push_projector_coupling", "push_grid_radius", "push_grid_weights",
        "stress_kb_coupling", "push_stress_kb_coupling",
    ):
        assert not hasattr(session, name), name
        assert not hasattr(impl, name), name
    arguments = _forces_arguments(stage)
    _, before = impl.forces(*arguments)
    assert np.any(np.asarray(before)), "基线与力须非零（否则消费对照没有区分度）"
    face = impl._kb_resident_face()
    block = np.asarray(impl.kb_c_block(0), dtype=np.float64).copy()
    rank = int(impl.stress_species_kb_rank(0))
    assert block.size == rank * rank
    face.push_kb_c_block(0, np.zeros(block.size, dtype=np.float64))
    try:
        _, zeroed = impl.forces(*arguments)
        assert not np.array_equal(np.asarray(zeroed), np.asarray(before)), (
            "驻留耦合块清零后 forces 不变 ⇒ 未消费 kb_c_block"
        )
        occupations = stage["occupations"]
        columns = _species_columns(impl, 1)
        overlap = (
            np.asarray(session.wfc(0), dtype=np.complex128)[: occupations[0].size]
            @ np.conj(np.asarray(session.kb_p(0), dtype=np.complex128)[:, columns[0]])
        )
        status_zero, zero_stress = impl.stress_nonlocal(0, occupations[0], [SI_ANGULAR], overlap, 0)
        assert int(status_zero) == 0
    finally:
        face.push_kb_c_block(0, block.reshape(-1))
    _, restored = impl.forces(*arguments)
    assert np.array_equal(np.asarray(restored), np.asarray(before))
    status_back, restored_stress = impl.stress_nonlocal(
        0, occupations[0], [SI_ANGULAR], overlap, 0
    )
    assert int(status_back) == 0
    assert not np.array_equal(np.asarray(zero_stress), np.asarray(restored_stress)), (
        "驻留耦合块清零后 stress_nonlocal 不变 ⇒ 未消费 kb_c_block"
    )
