"""25e-2b：GPU 生产 KB 链切驻留（device 算 P + Dij 块消费 + D→F 装填源切换）。

钉住五件事（ADR-0052 A3 / ADR-0055 D2/D5，机制 G 取代闭合）：

1. **GPU 生产分派不再落 ``_init_kb_legacy``**（spy：``_init_kb_legacy`` / ``push_kb_p`` /
   全矩阵 ``push_kb_c`` 零调用）；``init_gplusk_ekin_kb`` 走驻留路（F 组小表 + device
   ``pwproj_gpu.calc_pwproj`` + ``push_kb_c_block``），``pwproj_ready`` 置真；
2. **device P vs host numpy 参考** ≤ 1e-12（``_kb_factorization`` 与 ``pwproj.calc_pwproj``）；
   ``kb_c()`` 观测重建 = host 块对角（逐位）；
3. **Dij 块消费 vs 全矩阵契约**：``hamiltonian_gpu.hpsi_kb`` 分块施加 == 全矩阵单块（容差级）
   + 块生命周期（``allocate_forces`` 同偏移保内容 / ``allocate_kb`` 清零）；
4. **GPU D 径向零装填**（``_fill_radial_tables`` 四 push 零调用）；
5. **E 组 coupling 槽 GPU 零装填零读取**（staging 不推；D 槽/E 槽写垃圾不改变 stress_nonlocal）。
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session, si_setup_args
from si_fixtures import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    read_upf,
)

from adm.scf import hamiltonian_gpu as hg
from adm.scf.pwproj import calc_pwproj
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    fill_forces_staging,
    init_gplusk_ekin_kb,
    init_stress_staging,
)
from adm.session._staging import _kb_factorization, _species_mapping
from adm.session._stress import allocate_stress

pytestmark = gpu_only

#: 同算法不同实现容差门（25e-2a 先例：cupy vs numpy 预期 ~1e-14；门 1e-12）。
TOL = 1e-12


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


def _allocate_all(session: Session) -> tuple[dict, np.ndarray]:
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


def _forces_args() -> tuple:
    """``allocate_forces`` 的同参重入参数（单物种 Si 2 原子）。"""
    upf = read_upf(PP_PATH)
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    return (
        int(SI_POSITIONS_BOHR.shape[0]),
        [SI_ANGULAR],
        [mesh],
        presence,
        SI_SPECIES_INDEX,
        SI_CUTOFF_RHO,
    )


def test_gpu_d_radial_zero_fill() -> None:
    """25e-2b：GPU ``init_kbproj_vloc_core_tables`` 跳过 D 径向装填（四 push 零调用）。"""
    with gpu_session() as session:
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
        assert counts == [0, 0, 0, 0], "GPU 生产 D 径向装填须退役"
        assert not np.any(np.asarray(session.beta_radial(0)))
        assert not np.any(np.asarray(session.grid_radius(0)))
        assert not np.any(np.asarray(session.grid_weights(0)))
        assert int(np.asarray(session.vloc_form_factor(0)).size) > 0


def test_gpu_production_dispatch_uses_resident_and_skips_legacy_pushes() -> None:
    """GPU 生产 init_gplusk_ekin_kb 走驻留路：legacy/push_kb_p/push_kb_c 零调用 + device P 对照。"""
    with gpu_session() as session:
        upf, k_cart = _allocate_all(session)
        with (
            patch.object(session, "push_kb_p", wraps=session.push_kb_p) as push_p,
            patch.object(session, "push_kb_c", wraps=session.push_kb_c) as push_c,
            patch("adm.session._staging._init_kb_legacy") as legacy,
        ):
            init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        assert push_p.call_count == 0, "GPU 生产不再 push_kb_p（ADR-0053 D3）"
        assert push_c.call_count == 0, "GPU 生产不再 push 全矩阵 C（Dij 块直推）"
        assert legacy.call_count == 0, "GPU 生产分派不再落 _init_kb_legacy（机制 G 旧路退役）"
        assert session.pwproj_ready is True, "allocate_pwproj 完成须置 pwproj_ready"
        assert session.pwproj_natom == int(SI_POSITIONS_BOHR.shape[0])
        assert session.pwproj_nspecies == 1
        assert session.pwproj_columns(0) == int(session.kb_rank) == 8
        assert session.pwproj_column_total == 8
        assert np.array_equal(np.asarray(session.pwproj_angular_momenta(0)), SI_ANGULAR)
        assert np.array_equal(
            np.asarray(session.pwproj_radial_indices(0)), np.zeros(SI_ANGULAR.size, np.int32)
        )
        mesh_r = np.asarray(upf["mesh"]["r"], dtype=np.float64)
        mesh_rab = np.asarray(upf["mesh"]["rab"], dtype=np.float64)
        assert np.array_equal(np.asarray(session.pwproj_grid_radius(0)), mesh_r)
        assert np.array_equal(np.asarray(session.pwproj_grid_weights(0)), mesh_rab)
        expected_radial = np.concatenate(
            [np.asarray(beta["radial"], dtype=np.float64).ravel()
             for beta in upf["nonlocal"]["beta"]]
        )
        assert np.array_equal(np.asarray(session.pwproj_radial(0)), expected_radial)
        mapping = _species_mapping([upf], SI_SPECIES_INDEX)
        shifted = np.asarray(session.g_shifted(0), dtype=np.float64)
        expected_p, expected_c = _kb_factorization(
            [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, shifted, mapping=mapping
        )
        actual_p = np.asarray(session.kb_p(0), dtype=np.complex128)
        assert actual_p.shape == expected_p.shape
        delta_p = float(np.max(np.abs(actual_p - expected_p)))
        assert delta_p <= TOL, f"device P vs host 参考 max|Δ| = {delta_p:.3e}"
        np.testing.assert_array_equal(np.asarray(session.kb_c()), expected_c)
        expected_pwproj = calc_pwproj(
            _channels(upf), SI_POSITIONS_BOHR, shifted, mesh_r, mesh_rab
        )
        resident_pwproj = np.asarray(session.pwproj_p(0), dtype=np.complex128)
        assert resident_pwproj.shape == expected_pwproj.shape
        delta_pw = float(np.max(np.abs(resident_pwproj - expected_pwproj)))
        assert delta_pw <= TOL, f"pwproj_p vs numpy 参考 max|Δ| = {delta_pw:.3e}"


def test_hpsi_kb_block_consumption_matches_full_matrix() -> None:
    """Dij 块分块施加 == 全矩阵单块（``hamiltonian_gpu.hpsi_kb``，容差级）。"""
    import cupy

    with gpu_session() as session:
        upf, k_cart = _allocate_all(session)
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        workspace = session._impl._open_workspace()
        ng = int(session.map_wave(0).ngmax)
        rng = np.random.default_rng(20261216)
        wfc = rng.normal(size=(SI_NBAND, ng)) + 1j * rng.normal(size=(SI_NBAND, ng))
        device_wfc = cupy.asarray(wfc)
        kb_p = workspace.array("kb_p", 0)
        blocks = workspace.arrays("kb_c_block")
        offsets = workspace.kb_c_block_offsets
        full = cupy.asarray(np.asarray(session.kb_c(), dtype=np.float64))
        volume = float(session.volume)
        by_blocks = cupy.asnumpy(
            hg.hpsi_kb(device_wfc, kb_p, blocks, offsets, volume)
        )
        by_full = cupy.asnumpy(
            hg.hpsi_kb(device_wfc, kb_p, [full], [0, int(session.kb_rank)], volume)
        )
        scale = max(float(np.max(np.abs(by_full))), 1.0)
        deviation = float(np.max(np.abs(by_blocks - by_full)))
        assert deviation <= TOL * scale, f"hpsi_kb 分块 vs 全矩阵 |Δ| = {deviation:.3e}"


def test_kb_block_lifecycle_follows_25f4a() -> None:
    """块生命周期：``allocate_forces`` 同偏移保留块内容；``allocate_kb`` 重入清零。"""
    with gpu_session() as session:
        upf, k_cart = _allocate_all(session)
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        before = np.array(session.kb_c(), copy=True)
        assert np.any(before)
        session.allocate_forces(*_forces_args())
        np.testing.assert_array_equal(np.asarray(session.kb_c()), before)
        session.allocate_kb(SI_ANGULAR, int(SI_POSITIONS_BOHR.shape[0]))
        assert not np.any(np.asarray(session.kb_c())), "allocate_kb 重入须清零重划"


def test_gpu_stress_skips_e_coupling_and_consumes_f_group() -> None:
    """GPU 应力 staging 零装填 E 组；应力核读 F 组小表（D/E 槽写垃圾无影响）。"""
    with gpu_session() as session:
        upf, k_cart = _allocate_all(session)
        fill_forces_staging(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(cell, positions, charges, SI_CUTOFF_HARTREE, session.volume)
        with patch.object(
            session, "push_stress_kb_coupling", wraps=session.push_stress_kb_coupling
        ) as spy:
            allocate_stress(session, float(ewald["alpha"]))
            init_stress_staging(session, upf, positions, charges, ewald)
        assert spy.call_count == 0, "GPU 应力 staging 须停推 E 组 stress_kb_coupling"
        impl = session._impl
        assert not np.any(np.asarray(impl.stress_kb_coupling(0))), "E 组 coupling 槽须零装填"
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
        session.push_projector_coupling(0, np.full_like(session.projector_coupling(0), 5.5))
        session.push_grid_radius(0, np.full_like(session.grid_radius(0), 3.25))
        session.push_grid_weights(0, np.full_like(session.grid_weights(0), 1.5))
        session.push_stress_kb_coupling(0, np.full(rank * rank, 13.0))
        status_after, after = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
        assert int(status_after) == 0
        assert np.array_equal(np.asarray(after), np.asarray(before))
