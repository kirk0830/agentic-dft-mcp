"""25e-1b：MPI 生产路径切驻留（staging 驻留算 P + Dij 块直推 + 应力切 F 组 + 零旧路残留）。

钉住五件事（机制 G 取代闭合 + 25e-1a 协议面消费）：

1. **MPI 生产分派走驻留路**（25e-3b：旧 Python 算 P 函数与 push 通道已删 ⇒ 断言不存在）；
   ``init_gplusk_ekin_kb`` 走 25e-1a 新 op 面（``PREPARE_PWPROJ`` + 三张 f64 场 +
   ``PREPARE_KB_PWPROJ`` + 逐 k ``KB_FROM_PWPROJ``），``pwproj_ready`` 置真；
2. **新客户端接口面**：``MpiSession`` 的 pwproj 元数据读视图（angular_momenta / radial_indices
   由 ``allocate_pwproj`` 入参缓存派生；grid_radius / grid_weights / radial / pwproj_p 经
   F 组场/逆列序读视图）；``pwproj_p`` 与 Python oracle ``calc_pwproj`` 逐元素 ≤1e-12，
   ``kb_p`` 与 ``calc_kb_factorization`` oracle ≤1e-12；
3. **D 径向四槽 / E 组耦合槽已删**（facade 与 MPI 实现上访问器/push 均不存在）；
4. **MPI 应力核读 F 组径向表 + 驻留 ``kb_c_block``**（耦合块清零 ⇒ stress_nonlocal 必变），
   驻留耦合块内容 = oracle 物种块；
5. ``allocate_stress`` 的 wire 时序门：未 ``init_pwproj_tables`` 时 server 拒绝（PREPARE_STRESS
   守卫增 ``pwproj_ready``）。
"""

from __future__ import annotations


import numpy as np
import pytest

from mpi_scf_cases import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    assert_bitwise,
    mpi_session,
    read_upf,
    si_setup_args,
)

from adm.scf.hamiltonian import calc_kb_factorization
from adm.scf.pwproj import calc_pwproj
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    fill_forces_staging,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_stress_staging,
)
from adm.session._mpi.transport import RpcStatusError
from adm.session._stress import allocate_stress


def _channels(upf: dict) -> list[dict]:
    """UPF β → ``calc_pwproj`` oracle 通道表（ζ = 同 l 内出现序）。"""
    zeta_by_l: dict[int, int] = {}
    channels: list[dict] = []
    for beta in upf["nonlocal"]["beta"]:
        angular = int(beta["angular_momentum"])
        zeta = int(zeta_by_l.get(angular, 0))
        zeta_by_l[angular] = zeta + 1
        channels.append(
            {
                "radial": np.asarray(beta["radial"], dtype=np.float64),
                "angular_momentum": angular,
                "zeta_index": zeta,
            }
        )
    return channels


def _allocate_all(session) -> tuple[dict, np.ndarray]:
    """setup + 四组备料（含 forces 的 species_index 聚落序记录）+ 返回 (upf, k_cart)。"""
    upf = read_upf(PP_PATH)
    cell, cutoff, k_cart = si_setup_args()
    natom = int(SI_POSITIONS_BOHR.shape[0])
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, [SI_ANGULAR], [mesh], presence, SI_SPECIES_INDEX, SI_CUTOFF_RHO)
    return upf, k_cart


def test_mpi_d_radial_slots_removed() -> None:
    """25e-3b：D 径向四槽访问器/写点已从 facade 与 MPI 实现删除；形状因子仍照常填。"""
    with mpi_session(1) as session:
        upf, _k_cart = _allocate_all(session)
        fill_forces_staging(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
        for name in (
            "beta_radial", "projector_coupling", "grid_radius", "grid_weights",
            "push_beta_radial", "push_projector_coupling", "push_grid_radius", "push_grid_weights",
        ):
            assert not hasattr(session, name), name
            assert not hasattr(session._impl, name), name
        assert int(np.asarray(session.vloc_form_factor(0)).size) > 0


def test_mpi_production_dispatch_uses_resident_and_skips_legacy_pushes() -> None:
    """MPI 生产 init_gplusk_ekin_kb 走驻留路：旧 push 通道/legacy 已删 + 数值 oracle。"""
    with mpi_session(1) as session:
        upf, k_cart = _allocate_all(session)
        init_kbproj_vloc_core_tables(session, [upf])
        for name in ("push_kb_p", "push_kb_c", "kb_c"):
            assert not hasattr(session, name), name
            assert not hasattr(session._impl, name), name
        import adm.session._staging as staging  # noqa: PLC0415 - 删除闭合的模块面断言

        assert not hasattr(staging, "_init_kb_legacy") and not hasattr(staging, "_kb_factorization")
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        assert session.pwproj_ready is True, "PREPARE_PWPROJ 完成须置 READY_PWPROJ"
        # 客户端接口面：元数据读视图（入参缓存派生）+ F 组场视图。
        assert session.pwproj_natom == int(SI_POSITIONS_BOHR.shape[0])
        assert session.pwproj_nspecies == 1
        assert session.pwproj_columns(0) == int(session.kb_rank) == 8
        assert session.pwproj_column_total == 8
        assert np.array_equal(np.asarray(session.pwproj_angular_momenta(0)), SI_ANGULAR)
        assert np.array_equal(
            np.asarray(session.pwproj_radial_indices(0)), np.zeros(SI_ANGULAR.size, dtype=np.int32)
        )
        mesh_r = np.asarray(upf["mesh"]["r"], dtype=np.float64)
        mesh_rab = np.asarray(upf["mesh"]["rab"], dtype=np.float64)
        assert_bitwise("pwproj_grid_radius", session.pwproj_grid_radius(0), mesh_r)
        assert_bitwise("pwproj_grid_weights", session.pwproj_grid_weights(0), mesh_rab)
        expected_radial = np.concatenate(
            [np.asarray(beta["radial"], dtype=np.float64).ravel() for beta in upf["nonlocal"]["beta"]]
        )
        assert_bitwise("pwproj_radial", session.pwproj_radial(0), expected_radial)
        # 数值：kb_p 对 Python oracle（同 threads 轨判据 ≤1e-12）；pwproj_p 读视图对 calc_pwproj。
        shifted = np.asarray(session.g_shifted(0), dtype=np.float64)
        expected_p, expected_c = calc_kb_factorization(
            upf["nonlocal"]["beta"],
            upf["nonlocal"]["dij"],
            SI_POSITIONS_BOHR,
            shifted,
            upf["mesh"]["r"],
            upf["mesh"]["rab"],
        )
        actual_p = np.asarray(session.kb_p(0), dtype=np.complex128)
        assert actual_p.shape == expected_p.shape
        assert float(np.max(np.abs(actual_p - expected_p))) <= 1e-12
        expected_pwproj = calc_pwproj(_channels(upf), SI_POSITIONS_BOHR, shifted, mesh_r, mesh_rab)
        resident_pwproj = np.asarray(session.pwproj_p(0), dtype=np.complex128)
        assert resident_pwproj.shape == expected_pwproj.shape
        assert float(np.max(np.abs(resident_pwproj - expected_pwproj))) <= 1e-12
        # 驻留耦合块 = oracle 物种块（Dij 块直推面）。
        block = np.asarray(session._impl.kb_c_block(0), dtype=np.float64).reshape(expected_c.shape)
        assert_bitwise("kb_c_block", block, expected_c)


def test_mpi_stress_skips_e_coupling_and_consumes_f_group() -> None:
    """MPI 应力核读 F 组径向表 + 驻留耦合块（D/E 槽已删；耦合块清零 ⇒ 结果必变）。"""
    with mpi_session(1) as session:
        upf, k_cart = _allocate_all(session)
        fill_forces_staging(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(
            cell, positions, charges, float(SI_CUTOFF_HARTREE), float(session.volume)
        )
        impl = session._impl
        for name in ("stress_kb_coupling", "push_stress_kb_coupling"):
            assert not hasattr(session, name), name
            assert not hasattr(impl, name), name
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(session, upf, positions, charges, ewald)
        ng = int(session.map_wave(0).ngmax)
        wfc = (np.arange(SI_NBAND * ng, dtype=np.float64) * 0.01).reshape(SI_NBAND, ng).astype(
            np.complex128
        )
        session.push_wfc(0, wfc)
        occupation = np.full(SI_NBAND, 0.5, dtype=np.float64)
        kb_p = np.asarray(session.kb_p(0), dtype=np.complex128)
        overlap = wfc @ np.conj(kb_p)
        status, before = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
        assert int(status) == 0
        assert np.any(np.asarray(before)), "基线非局域应力须非零（否则消费对照没有区分度）"
        rank = int(impl.stress_species_kb_rank(0))
        block = np.asarray(impl.kb_c_block(0), dtype=np.float64).copy()
        impl.push_kb_c_block(0, np.zeros(rank * rank, dtype=np.float64))
        try:
            status_zero, after = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
            assert int(status_zero) == 0
            assert not np.array_equal(np.asarray(after), np.asarray(before)), (
                "驻留耦合块清零后 stress_nonlocal 不变 ⇒ 未消费 kb_c_block"
            )
        finally:
            impl.push_kb_c_block(0, block.reshape(-1))
        status_back, restored = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
        assert int(status_back) == 0
        assert_bitwise("stress_nonlocal 恢复耦合块后逐位回基线", restored, before)


def test_mpi_allocate_stress_requires_pwproj_wire_gate() -> None:
    """25e-1b wire 时序门：未备 pwproj（PREPARE_PWPROJ）时 PREPARE_STRESS 被可恢复拒绝。"""
    with mpi_session(1) as session:
        _upf, _k_cart = _allocate_all(session)
        with pytest.raises(RpcStatusError, match="allocate_pwproj"):
            session.allocate_stress(0.5)
        # 备 A 路线 pwproj 表后可正常 allocate_stress。
        upf = read_upf(PP_PATH)
        init_pwproj_tables(session, [upf])
        session.allocate_stress(0.5)
        assert session.stress_ready is True


def test_mpi_pwproj_primitive_still_refused_and_handle_discovery_follows_mapping() -> None:
    """MPI 独立 ``pwproj`` 仍拒；句柄发现随覆盖映射建立/重备料更新（真实 MPI 回归）。"""
    from adm.mcp._data import resident_handles  # noqa: PLC0415

    with mpi_session(1) as session:
        upf, k_cart = _allocate_all(session)
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        with pytest.raises(NotImplementedError, match="MPI"):
            session.pwproj(0)
        handles = resident_handles(session, "mpi")
        assert "pwproj_p" in handles and "kb_p" in handles
        # 布局重备料：allocate_pwproj 清 mapping ⇒ 不宣传；init_pwproj_tables 重建 ⇒ 恢复。
        mesh = int(np.asarray(upf["mesh"]["r"]).size)
        indices = np.zeros(SI_ANGULAR.size, dtype=np.int32)
        session.allocate_pwproj(int(SI_POSITIONS_BOHR.shape[0]), [SI_ANGULAR], [indices], [mesh])
        handles = resident_handles(session, "mpi")
        assert "pwproj_p" not in handles and "kb_p" in handles
        init_pwproj_tables(session, [upf])
        handles = resident_handles(session, "mpi")
        assert "pwproj_p" in handles


def test_mpi_pwproj_handle_hidden_for_multispecies_noncovering_mapping() -> None:
    """真实 MPI 多物种（H₂Si）映射非覆盖 ⇒ 不宣传 ``pwproj_p``，显式读仍拒。"""
    from test_scf.conftest import H_PP_PATH  # noqa: PLC0415

    from adm.mcp._data import resident_handles  # noqa: PLC0415
    from adm.session._reference import _angular_by_species, _flat_angular  # noqa: PLC0415
    from adm.session._staging import _species_mapping  # noqa: PLC0415

    with mpi_session(1) as session:
        cell, cutoff, _k_cart = si_setup_args()
        k_cart = np.array([[0.11, -0.07, 0.05]], dtype=np.float64)
        bags = [read_upf(str(H_PP_PATH)), read_upf(PP_PATH)]
        positions = np.array([[0.5, 0.6, 0.7], [2.5, 2.6, 2.7], [4.5, 4.6, 4.7]])
        index = np.array([0, 0, 1], dtype=np.int32)
        angular = _angular_by_species(bags)
        session.setup(np.asarray(cell).ravel(), float(cutoff), k_cart)
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(_flat_angular(_species_mapping(bags, index)), 1)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            positions.shape[0],
            angular,
            [int(np.asarray(bag["mesh"]["r"]).size) for bag in bags],
            np.array([1 if bag["nlcc"] is not None else 0 for bag in bags], dtype=np.uint8),
            index,
            float(SI_CUTOFF_RHO),
        )
        init_pwproj_tables(session, bags)
        handles = resident_handles(session, "mpi")
        assert "pwproj_p" not in handles and "kb_p" in handles
        with pytest.raises(NotImplementedError, match="MPI"):
            session.pwproj_p(0)
