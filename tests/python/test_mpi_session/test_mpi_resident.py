"""25e-1b：MPI 生产路径切驻留（staging 驻留算 P + Dij 块直推 + 应力切 F 组 + 零旧路残留）。

钉住五件事（机制 G 取代闭合 + 25e-1a 协议面消费）：

1. **MPI 生产分派不再落 ``_init_kb_legacy``**（spy：``_init_kb_legacy`` / ``push_kb_p`` /
   ``push_kb_c`` 零调用）；``init_gplusk_ekin_kb`` 走 25e-1a 新 op 面（``PREPARE_PWPROJ`` +
   三张 f64 场 + ``PREPARE_KB_PWPROJ`` + 逐 k ``KB_FROM_PWPROJ``），``pwproj_ready`` 置真；
2. **新客户端接口面**：``MpiSession`` 的 pwproj 元数据读视图（angular_momenta / radial_indices
   由 ``allocate_pwproj`` 入参缓存派生；grid_radius / grid_weights / radial / pwproj_p 经
   F 组场/逆列序读视图）；``pwproj_p`` 与 Python oracle ``calc_pwproj`` 逐元素 ≤1e-12，
   ``kb_p`` 与 ``_kb_factorization`` oracle ≤1e-12；
3. **MPI D 径向零装填**（``_fill_radial_tables`` 与四 D push 零调用）；
4. **MPI 应力 staging 停推 E 组 coupling**（``push_stress_kb_coupling`` 零调用、E 槽全 0）；
   server 应力核读 F 组径向表 + 驻留 ``kb_c_block``：往 D 槽/E 槽写垃圾不改变 stress_nonlocal
   结果（逐位），驻留耦合块内容 = oracle 物种块；
5. ``allocate_stress`` 的 wire 时序门：未 ``init_pwproj_tables`` 时 server 拒绝（PREPARE_STRESS
   守卫增 ``pwproj_ready``）。
"""

from __future__ import annotations

from unittest.mock import patch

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
from adm.session._staging import _kb_factorization, _species_mapping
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


def test_mpi_d_radial_zero_fill() -> None:
    """25e-1b：MPI ``init_kbproj_vloc_core_tables`` 跳过 D 径向装填（四 push 零调用）。"""
    with mpi_session(1) as session:
        upf, _k_cart = _allocate_all(session)
        with (
            patch.object(session, "push_beta_radial", wraps=session.push_beta_radial) as beta,
            patch.object(
                session, "push_projector_coupling", wraps=session.push_projector_coupling
            ) as coupling,
            patch.object(session, "push_grid_radius", wraps=session.push_grid_radius) as radius,
            patch.object(session, "push_grid_weights", wraps=session.push_grid_weights) as weights,
        ):
            fill_forces_staging(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
        counts = [beta.call_count, coupling.call_count, radius.call_count, weights.call_count]
        assert counts == [0, 0, 0, 0], "MPI 轨 D 径向装填须退役"
        # 形状因子仍照常填（vloc/core form factor 不属 D 径向四槽）。
        assert int(np.asarray(session.vloc_form_factor(0)).size) > 0


def test_mpi_production_dispatch_uses_resident_and_skips_legacy_pushes() -> None:
    """MPI 生产 init_gplusk_ekin_kb 走驻留路：legacy/push_kb_p/push_kb_c 零调用 + 数值 oracle。"""
    with mpi_session(1) as session:
        upf, k_cart = _allocate_all(session)
        init_kbproj_vloc_core_tables(session, [upf])
        with (
            patch.object(session, "push_kb_p", wraps=session.push_kb_p) as push_p,
            patch.object(session, "push_kb_c", wraps=session.push_kb_c) as push_c,
            patch("adm.session._staging._init_kb_legacy") as legacy,
        ):
            init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        assert push_p.call_count == 0, "MPI 生产不再 push_kb_p（ADR-0053 D3）"
        assert push_c.call_count == 0, "MPI 生产不再 push 全矩阵 C（Dij 块直推）"
        assert legacy.call_count == 0, "MPI 生产分派不再落 _init_kb_legacy（机制 G 旧路退役）"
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
        mapping = _species_mapping([upf], SI_SPECIES_INDEX)
        shifted = np.asarray(session.g_shifted(0), dtype=np.float64)
        expected_p, expected_c = _kb_factorization(
            [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, shifted, mapping=mapping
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
    """MPI 应力 staging 零装填 E 组；server 应力核读 F 组 + 驻留耦合块（D/E 写垃圾无影响）。"""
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
        with patch.object(
            session, "push_stress_kb_coupling", wraps=session.push_stress_kb_coupling
        ) as spy:
            allocate_stress(session, float(ewald["alpha"]))
            init_stress_staging(session, upf, positions, charges, ewald)
        assert spy.call_count == 0, "MPI 应力 staging 须停推 E 组 stress_kb_coupling"
        impl = session._impl
        assert not np.any(np.asarray(impl.stress_kb_coupling(0))), "E 组 coupling 槽须零装填"
        # 非局域项：wfc/kb_p 探针下，D 径向槽与 E 耦合槽写垃圾不得改变结果（读 F 组 + 驻留块）。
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
        rank = int(impl.stress_species_kb_rank(0))
        session.push_beta_radial(0, np.full_like(session.beta_radial(0), 7.5))
        session.push_grid_radius(0, np.full_like(session.grid_radius(0), 3.25))
        session.push_grid_weights(0, np.full_like(session.grid_weights(0), 1.5))
        session.push_stress_kb_coupling(0, np.full(rank * rank, 13.0))
        status_after, after = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
        assert int(status_after) == 0
        assert_bitwise("stress_nonlocal D/E 槽写垃圾无影响", after, before)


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
