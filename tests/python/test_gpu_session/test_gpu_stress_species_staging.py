"""wave-7/18c：多物种应力 **staging 槽位**的 GPU 轨自测（纯备料，不跑 SCF）。

与 ``test_gpu_stress_species.py`` 的分工：那边是**数值**（七项/总装 vs numpy 参考 + 两个陷阱钉）；
这里只测**槽位形状与锚点**——逐物种 ``kappa`` 序 == ``species_index`` 取值域、``kb_p`` 的物种列块
按 ``rank_κ`` 前缀和切、写点形状/越界守卫、``residency_bytes`` 的 device 记账与 ``clean()`` 归零。

不跑 SCF 的理由：槽位形状由 ``allocate_forces`` 的 ``natom_κ``/``nmesh_κ``/列宽决定，与自洽密度无关；
用 3 原子 2 物种（H 2 原子 + Si 1 原子）构型即可钉住"一个物种多原子 + 逐物种列宽不同"。
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import Session, gpu_only
from si_fixtures import PP_PATH, read_upf
from test_scf.conftest import H_PP_PATH

from adm.scf import calc_kb_factorization, calc_structure_factor
from adm.scf.stress_analytic import ewald_reference
from adm.session import init_gplusk_ekin_kb, init_pwproj_tables
from adm.session._reference import _angular_by_species, _flat_angular
from adm.session._staging import _fill_radial_tables, _species_mapping
from adm.session._stress import allocate_stress, init_stress_staging, stress_g_cart_rows
from adm.session._stress_species import _species_columns

pytestmark = gpu_only

SHAPE_CELL = np.array([[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.3, 0.7, 10.0]])
SHAPE_CUTOFF = 20.0


def _shape_case():
    """3 原子 2 物种（H 2 原子 + Si 1 原子）：逐物种宽度不同且一个物种多原子。"""
    fractional = np.array([[0.05, 0.07, 0.09], [0.55, 0.42, 0.31], [0.28, 0.66, 0.75]])
    bags = [read_upf(str(H_PP_PATH)), read_upf(str(PP_PATH))]
    return fractional @ SHAPE_CELL, bags, np.array([0, 0, 1], dtype=np.int32)


def _shape_session(positions, bags, index):
    """setup + 五组备料（含 forces 的逐物种槽位）但**不**跑 SCF 的 session（纯 staging 形状测）。"""
    session = Session(backend="gpu")
    session.setup(SHAPE_CELL.ravel(), SHAPE_CUTOFF, np.zeros((1, 3)))
    angular = _angular_by_species(bags)
    session.allocate_eigensolve(8, 4)
    session.allocate_kb(_flat_angular(_species_mapping(bags, index)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        angular,
        [bag["mesh"]["r"].size for bag in bags],
        np.array([bag["nlcc"] is not None for bag in bags], dtype=np.uint8),
        index,
        4.0 * SHAPE_CUTOFF,
    )
    # 25e-2b：GPU 获 pwproj F 组面；应力/力消费 F 组径向小表（D 径向装填退役）。
    init_pwproj_tables(session, bags)
    return session


def _shape_charges(bags, index) -> np.ndarray:
    return np.array([float(bags[int(kappa)]["header"]["z_valence"]) for kappa in index])


def _shape_ewald(positions, bags, index) -> dict:
    volume = float(abs(np.linalg.det(SHAPE_CELL)))
    return ewald_reference(
        SHAPE_CELL, positions, _shape_charges(bags, index), SHAPE_CUTOFF, volume
    )


def test_kb_column_blocks_are_species_major() -> None:
    """GPU 生产驻留算 P：kb_p 逐物种列块对 host 参考 ≤1e-12；块/适配器/观测逐位一致；
    F 与 D 同源小表逐位相等；E 组 coupling 零装填 + F 组/mapping 计数。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        init_gplusk_ekin_kb(session, bags, index, positions, np.zeros((1, 3)))
        q_cart = np.asarray(session.g_shifted(0), dtype=np.float64)
        factors = [
            calc_kb_factorization(
                bag["nonlocal"]["beta"],
                bag["nonlocal"]["dij"],
                positions[index == kappa],
                q_cart,
                np.asarray(bag["mesh"]["r"]),
                np.asarray(bag["mesh"]["rab"]),
            )
            for kappa, bag in enumerate(bags)
        ]
        resident = np.asarray(session.kb_p(0), dtype=np.complex128)
        columns = _species_columns(impl, len(bags))
        for kappa, (projectors, _coupling) in enumerate(factors):
            delta = float(np.max(np.abs(resident[:, columns[kappa]] - projectors)))
            assert delta <= 1e-12, f"物种 {kappa} device P vs host 参考 max|Δ| = {delta:.3e}"
        total_rank = sum(coupling.shape[0] for _, coupling in factors)
        couplings = np.zeros((total_rank, total_rank), dtype=np.float64)
        offset = 0
        for _, coupling in factors:
            rank = coupling.shape[0]
            couplings[offset: offset + rank, offset: offset + rank] = coupling
            offset += rank
        # kb_c() 观测从块重建 = 全矩阵块对角（逐位）；全矩阵适配器 roundtrip 逐位。
        np.testing.assert_array_equal(np.asarray(session.kb_c()), couplings)
        face = impl._kb_resident_face()
        for kappa, (_, coupling) in enumerate(factors):
            face.push_kb_c_block(kappa, np.zeros(coupling.size))
        assert not np.any(np.asarray(session.kb_c()))
        session.push_kb_c(couplings)
        np.testing.assert_array_equal(np.asarray(session.kb_c()), couplings)
        # F 与 D 同源小表逐位相等（显式 D 装填 vs F 组表；不等即停报，不重录）。
        for kappa, bag in enumerate(bags):
            _fill_radial_tables(session, kappa, bag)
            assert np.array_equal(session.beta_radial(kappa), session.pwproj_radial(kappa))
            assert np.array_equal(session.grid_radius(kappa), session.pwproj_grid_radius(kappa))
            assert np.array_equal(session.grid_weights(kappa), session.pwproj_grid_weights(kappa))
        ewald = _shape_ewald(positions, bags, index)
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session, bags, positions, _shape_charges(bags, index), ewald, species_index=index
        )
        for kappa, bag in enumerate(bags):
            assert not np.any(np.asarray(impl.stress_kb_coupling(kappa))), kappa
            assert int(impl.stress_species_projector_count(kappa)) == len(
                bag["nonlocal"]["beta"]
            )
            assert int(impl.stress_species_radial_size(kappa)) == bag["mesh"]["r"].size
    finally:
        session.clean()


def test_staging_write_shape_and_slot_guards() -> None:
    """写点形状守卫与逐物种槽越界守卫（错槽写入会静默错位，故显式拒）。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        with pytest.raises(RuntimeError, match="allocate_stress"):
            impl.stress_local(0.0, 0)
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        with pytest.raises(ValueError, match="形状"):
            impl.push_stress_local_radial(np.zeros(3), 0)
        with pytest.raises(ValueError, match="形状"):
            impl.push_stress_structure_factor(np.zeros(3), 0)
        with pytest.raises(IndexError, match="物种槽"):
            impl.push_stress_positions(2, np.zeros((1, 3)))
        with pytest.raises(IndexError, match="物种槽"):
            impl.push_stress_valence_charge(2, 4.0)
        with pytest.raises(IndexError, match="物种槽"):
            impl.stress_local_radial(2)
    finally:
        session.clean()


def test_residency_bytes_returns_to_zero_after_clean() -> None:
    """``clean()`` 后驻留归零（staging 是 device 驻留，不是泄漏的 host/device 数组）。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    impl = session._impl
    try:
        before = int(impl.residency_bytes())
        allocate_stress(session, float(_shape_ewald(positions, bags, index)["alpha"]))
        assert int(impl.residency_bytes()) > before
    finally:
        session.clean()
    assert int(impl.residency_bytes()) == 0


def test_structure_factor_slots_follow_species_subsets() -> None:
    """逐物种 ``S_κ`` 槽：只含本物种原子（``S_κ(0) = natom_κ``），禁混入他物种原子。"""
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        ewald = _shape_ewald(positions, bags, index)
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session, bags, positions, _shape_charges(bags, index), ewald, species_index=index
        )
        g_cart = stress_g_cart_rows(session)
        for kappa in range(len(bags)):
            subset = positions[index == kappa]
            assert np.array_equal(
                np.asarray(impl.stress_structure_factor(kappa)),
                calc_structure_factor(g_cart, subset),
            ), kappa
            assert np.asarray(impl.stress_structure_factor(kappa))[0].real == float(
                subset.shape[0]
            )
            assert np.array_equal(
                np.asarray(impl.stress_positions(kappa)).reshape(-1, 3), subset
            )
    finally:
        session.clean()


def test_staging_device_branch_avoids_host_g_cart_and_vxc() -> None:
    """25e-2d scope 6：GPU staging 的 ``g_cart`` 由 device 槽就地填、``vxc_g`` 走 device cuFFT。

    threads/MPI 分支的 host ``_vxc_in_g`` 与 host ``push_stress_g_cart`` 在 GPU 轨零调用
    （``g_squared`` 仍由共享驱动 host 算后 push —— 不在本卡 scope 6 列举面内）。
    """
    positions, bags, index = _shape_case()
    session = _shape_session(positions, bags, index)
    try:
        impl = session._impl
        ewald = _shape_ewald(positions, bags, index)
        allocate_stress(session, float(ewald["alpha"]))
        core = np.zeros(int(impl._layout.npt), dtype=np.float64)
        with (
            patch("adm.session._stress_species._vxc_in_g") as host_vxc,
            patch.object(impl, "push_stress_g_cart", wraps=impl.push_stress_g_cart) as g_cart,
            patch.object(impl, "push_stress_vxc_g", wraps=impl.push_stress_vxc_g) as vxc,
            patch.object(
                impl, "push_stress_g_squared", wraps=impl.push_stress_g_squared
            ) as g_squared,
        ):
            init_stress_staging(
                session,
                bags,
                positions,
                _shape_charges(bags, index),
                ewald,
                use_nlcc=True,
                rho_core_grid=core,
                species_index=index,
            )
        assert host_vxc.call_count == 0, "GPU 轨不得走 host _vxc_in_g"
        assert g_cart.call_count == 0, "GPU 轨 g_cart 由 device 槽 fill_g_cart 就地填"
        assert vxc.call_count == 0, "GPU 轨 vxc_g 由 device cuFFT 填（fill_vxc_g）"
        assert g_squared.call_count == 1
        triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
        old_g_cart = triples @ np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
        assert np.array_equal(np.asarray(impl.stress_g_cart()), old_g_cart)
    finally:
        session.clean()
