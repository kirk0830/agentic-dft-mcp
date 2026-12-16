"""25e-2b：GPU 生产 KB 链切驻留（device 算 P + Dij 块消费 + D→F 装填源切换）。

钉住五件事（ADR-0052 A3 / ADR-0055 D2/D5，机制 G 取代闭合）：

1. **GPU 生产分派走驻留路**（25e-3b：旧 Python 算 P 函数与 push 通道已删 ⇒ 断言不存在）；
   ``init_gplusk_ekin_kb`` 走驻留路（F 组小表 + device ``pwproj_gpu.calc_pwproj`` +
   ``push_kb_c_block``），``pwproj_ready`` 置真；
2. **device P vs host numpy 参考** ≤ 1e-12（``calc_kb_factorization`` 与 ``pwproj.calc_pwproj``）；
   驻留逐物种耦合块 ``kb_c_block`` = host 块对角（逐位）；
3. **Dij 块消费 vs 全矩阵契约**：``hamiltonian_gpu.hpsi_kb`` 分块施加 == 全矩阵单块（容差级）
   + 块生命周期（``allocate_forces`` 同偏移保内容 / ``allocate_kb`` 清零）；
4. **D 径向四槽已删**（访问器/写点在 facade 与 GPU 实现上均不存在）；
5. **应力核消费 F 组径向表 + 驻留 ``kb_c_block``**（耦合块清零 ⇒ stress_nonlocal 必变）。
"""

from __future__ import annotations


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
from adm.scf.hamiltonian import calc_kb_factorization
from adm.scf.pwproj import calc_pwproj
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    fill_forces_staging,
    init_gplusk_ekin_kb,
    init_stress_staging,
)
from adm.session._kb_blocks import kb_c_block_layout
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


def test_gpu_d_radial_slots_removed() -> None:
    """25e-3b：D 径向四槽访问器/写点已从 facade 与 GPU 实现删除；形状因子仍照常填。"""
    with gpu_session() as session:
        upf, _k_cart = _allocate_all(session)
        fill_forces_staging(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
        for name in (
            "beta_radial", "projector_coupling", "grid_radius", "grid_weights",
            "push_beta_radial", "push_projector_coupling", "push_grid_radius", "push_grid_weights",
        ):
            assert not hasattr(session, name), name
            assert not hasattr(session._impl, name), name
        assert int(np.asarray(session.vloc_form_factor(0)).size) > 0


def test_gpu_production_dispatch_uses_resident_and_skips_legacy_pushes() -> None:
    """GPU 生产 init_gplusk_ekin_kb 走驻留路：旧 push 通道/legacy 已删 + device P 对照。"""
    with gpu_session() as session:
        upf, k_cart = _allocate_all(session)
        for name in ("push_kb_p", "push_kb_c", "kb_c"):
            assert not hasattr(session, name), name
            assert not hasattr(session._impl, name), name
        import adm.session._staging as staging  # noqa: PLC0415 - 删除闭合的模块面断言

        assert not hasattr(staging, "_init_kb_legacy") and not hasattr(staging, "_kb_factorization")
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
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
        delta_p = float(np.max(np.abs(actual_p - expected_p)))
        assert delta_p <= TOL, f"device P vs host 参考 max|Δ| = {delta_p:.3e}"
        np.testing.assert_array_equal(np.asarray(session.kb_c_block(0)), expected_c)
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
        # 25e-3b：全矩阵观测已删 ⇒ 测试侧从公开块 + 偏移拼全矩阵作单块参照。
        block_arrays, layout_offsets = kb_c_block_layout(session)
        full_host = np.zeros((int(session.kb_rank), int(session.kb_rank)), dtype=np.float64)
        assert layout_offsets == [int(value) for value in offsets]
        for kappa, block in enumerate(block_arrays):
            span = slice(layout_offsets[kappa], layout_offsets[kappa + 1])
            full_host[span, span] = block
        full = cupy.asarray(full_host)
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
        before = np.array(session.kb_c_block(0), copy=True)
        assert np.any(before)
        session.allocate_forces(*_forces_args())
        np.testing.assert_array_equal(np.asarray(session.kb_c_block(0)), before)
        session.allocate_kb(SI_ANGULAR, int(SI_POSITIONS_BOHR.shape[0]))
        assert not np.any(np.asarray(session.kb_c_block(0))), "allocate_kb 重入须清零重划"


def test_gpu_stress_skips_e_coupling_and_consumes_f_group() -> None:
    """GPU 应力核读 F 组小表 + 驻留耦合块（D/E 槽已删；耦合块清零 ⇒ 结果必变）。"""
    with gpu_session() as session:
        upf, k_cart = _allocate_all(session)
        fill_forces_staging(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(cell, positions, charges, SI_CUTOFF_HARTREE, session.volume)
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
        face = impl._kb_resident_face()
        block = np.asarray(impl.kb_c_block(0), dtype=np.float64).copy()
        face.push_kb_c_block(0, np.zeros(block.size, dtype=np.float64))
        try:
            status_zero, after = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
            assert int(status_zero) == 0
            assert not np.array_equal(np.asarray(after), np.asarray(before)), (
                "驻留耦合块清零后 stress_nonlocal 不变 ⇒ 未消费 kb_c_block"
            )
        finally:
            face.push_kb_c_block(0, block.reshape(-1))
        status_back, restored = impl.stress_nonlocal(0, occupation, [SI_ANGULAR], overlap, 0)
        assert int(status_back) == 0
        np.testing.assert_array_equal(np.asarray(restored), np.asarray(before))


def test_gpu_mcp_pwproj_single_species_nonidentity_inverse_and_discovery() -> None:
    """真 GPU 单物种非恒等逆排（H.LDA 多 ζ）：MCP 回 ``pwproj_p``；重备料发现随映射更新。"""
    from test_scf.conftest import H_PP_PATH  # noqa: PLC0415

    from adm.mcp import default_registry  # noqa: PLC0415
    from adm.mcp._data import read_field, resident_handles  # noqa: PLC0415
    from adm.mcp._tools_kernel import pwproj as pwproj_tool  # noqa: PLC0415
    from adm.session import init_pwproj_tables  # noqa: PLC0415
    from adm.session._pwproj import session_mapping  # noqa: PLC0415

    upf = read_upf(str(H_PP_PATH))
    positions = np.array([[0.3, 0.4, 0.5], [5.1, 4.7, 3.9]], dtype=np.float64)
    k_cart = np.array([[0.07, -0.03, 0.11]], dtype=np.float64)
    cutoff = 10.0
    cell = np.ravel(16.0 * np.eye(3), order="C")
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    with gpu_session() as session:
        session.setup(cell, cutoff, k_cart)
        session.allocate_eigensolve(4, 2)
        session.allocate_kb(angular, positions.shape[0])
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            positions.shape[0],
            [angular],
            [mesh],
            presence,
            np.zeros(positions.shape[0], dtype=np.int32),
            4.0 * cutoff,
        )
        table = default_registry()
        session_id = table.adopt(session)
        try:
            # 未建映射（仅 allocate_pwproj）：pwproj_ready 真但不宣传 pwproj_p。
            session.allocate_pwproj(
                positions.shape[0],
                [angular],
                [np.array([0, 1, 0], dtype=np.int32)],
                [mesh],
            )
            assert session.pwproj_ready is True
            handles = resident_handles(session, session_id)
            assert "pwproj_p" not in handles and "kb_p" in handles
            init_pwproj_tables(session, [upf])
            handles = resident_handles(session, session_id)
            assert "pwproj_p" in handles
            mapping = session_mapping(session)
            columns = mapping.pwproj_column_indices()
            assert mapping.pwproj_column_total == mapping.rank == columns.size
            assert not np.array_equal(columns, np.arange(columns.size)), "该例须为非恒等逆排"
            reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
            triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.float64).reshape(-1, 3)
            gk = triples @ reciprocal + k_cart[0]
            session.push_g_shifted(0, gk)
            session.push_positions(positions)
            record = pwproj_tool(session_id, ik=0)
            assert "error" not in record, record
            assert record["handles"] == {"pwproj_p": f"buf://session/{session_id}/pwproj_p"}
            assert record["data"] is None
            resolved, spec = default_registry().resolve_handle(record["handles"]["pwproj_p"])
            resident = np.asarray(read_field(resolved, spec, 0), dtype=np.complex128)
            expected = calc_pwproj(
                _channels(upf),
                positions,
                gk,
                np.asarray(upf["mesh"]["r"], dtype=np.float64),
                np.asarray(upf["mesh"]["rab"], dtype=np.float64),
            )
            assert resident.shape == expected.shape
            assert float(np.max(np.abs(resident - expected))) <= TOL
            # 布局重备料：allocate_pwproj 清映射 ⇒ 不宣传；重建表后恢复宣传。
            session.allocate_pwproj(
                positions.shape[0],
                [angular],
                [np.array([0, 1, 0], dtype=np.int32)],
                [mesh],
            )
            assert "pwproj_p" not in resident_handles(session, session_id)
            init_pwproj_tables(session, [upf])
            assert "pwproj_p" in resident_handles(session, session_id)
        finally:
            table.close(session_id)
