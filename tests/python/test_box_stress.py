"""ADR-0085 D5（W5）自洽盒应力 threads 轨硬门：Voigt 探针 / 应变几何不变量 / 固定场分项 FD / SCF FD。"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf.stress import STRAIN_COMPONENTS
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    calc_stress as calc_stress_mod,
    init_box_cache,
    init_vloc_lr_g,
    set_positions_charges,
    stress_terms as stress_terms_mod,
)
from adm.session._layout import density_g_rows, scatter_rows
from adm.session._staging import calc_vh_vloc_vxc
from box_stress_state import (
    CHARGES,
    ETA,
    KWEIGHTS,
    OCC,
    ORDERS,
    POSITIONS,
    RC,
    SPECIES,
    UPF,
    angular,
    box_declaration,
    box_energy_dict,
    box_stress_parts,
    build_reference,
    cell_of,
    fixed_field_energies,
    prepare_session,
    run_scf,
    strain_deformation,
    strain_geometry,
    voigt6,
    box_stress,
    finish_session,
    stress_inputs,
)

COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")
CANDIDATE_STEPS = (4e-4, 2e-4, 1e-4, 5e-5)


def _wave_miller(session) -> np.ndarray:
    """波函数 G 参考下标集合（排序后的 Miller 整数三元组，字典序展平）。"""
    triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
    order = np.lexsort((triples[:, 2], triples[:, 1], triples[:, 0]))
    return triples[order].reshape(-1)


def _grid_shape(session) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _reference_psi(session) -> np.ndarray:
    """固定参考 ψ 系数（归一化随机向量，非全零响应）。"""
    from adm.session._layout import wave_rows

    ng = int(wave_rows(session, 0).size)
    rng = np.random.default_rng(97)
    wfc = rng.standard_normal((int(OCC.size), ng)) + 1j * rng.standard_normal((int(OCC.size), ng))
    wfc /= np.linalg.norm(wfc, axis=1, keepdims=True)
    return np.ascontiguousarray(wfc)


def test_voigt_probe_locks_offdiag_half_grid_factor() -> None:
    """第 0 步 Voigt 探针：锁 ``xx,yy,zz,yz,xz,xy`` 顺序、非对角半格因子与 ``1/Ω`` 缩放。

    合成能量 ``E(h) = 1/2 Σ w |F(h)^{-T} q|²/(trivial)`` 的 ``+(1/Ω)dE/dh`` 中心差分必须逐位
    对上 ``calc_strain_coupling_6`` 语义：对角 ``−Σ w q_i²/Ω``、非对角 ``−Σ w q_iq_j/Ω``（单次
    计数，无 1/2、无 2）。
    """
    rng = np.random.default_rng(7)
    q = rng.standard_normal((9, 3))
    weights = rng.random(9) + 0.2
    volume = 3.7

    def kinetic_energy(h: float, component: str) -> float:
        index = COMPONENTS.index(component)
        strain = np.zeros((3, 3))
        i, j = STRAIN_COMPONENTS[index]
        entry = h if i == j else 0.5 * h
        strain[i, j] = entry
        strain[j, i] = entry
        deformation = np.eye(3) + strain
        rotated = q @ np.linalg.inv(deformation)
        return 0.5 * float(np.sum(weights[:, None] * rotated**2))

    step = 1e-5
    for component in COMPONENTS:
        i, j = STRAIN_COMPONENTS[COMPONENTS.index(component)]
        expected = -float(np.sum(weights * q[:, i] * q[:, j])) / volume
        fd = (
            kinetic_energy(step, component) - kinetic_energy(-step, component)
        ) / (2.0 * step) / volume
        assert abs(fd - expected) <= 1e-9 * max(1.0, abs(expected)), (component, fd, expected)
    # 非对角半格因子 1/2 反证：若误把非对角扰动写成单格 ε_ij = h（缺 h/2），dE/dh 恰翻倍。
    i, j = STRAIN_COMPONENTS[3]

    def single_cell_energy(h: float) -> float:
        strain = np.zeros((3, 3))
        strain[i, j] = strain[j, i] = h
        return 0.5 * float(np.sum(weights[:, None] * (q @ np.linalg.inv(np.eye(3) + strain)) ** 2))

    single = (single_cell_energy(step) - single_cell_energy(-step)) / (2.0 * step) / volume
    half = -float(np.sum(weights * q[:, i] * q[:, j])) / volume
    assert abs(single - 2.0 * half) <= 1e-8 * max(1.0, abs(single))


def _assert_strain_invariants(reference: dict, leg: dict, deformation: np.ndarray) -> None:
    """硬门 0 几何不变量：grid_npt / 盒点仿射 / 球格点相对偏移仿射 / w_p·Ω⁻¹ 不变。"""
    assert leg["grid_npt"] == reference["grid_npt"]
    assert leg["grid_shape"] == reference["grid_shape"]
    assert np.array_equal(leg["miller"], reference["miller"])
    assert np.array_equal(leg["tile"], reference["tile"])
    assert leg["grid_shape_fft"] == reference["grid_shape_fft"]
    tolerance = 1e-13
    assert float(np.max(np.abs(leg["points"] - reference["points"] @ deformation.T))) <= tolerance
    assert abs(leg["volume"] - reference["volume"] * np.linalg.det(deformation)) <= 1e-11
    ratio_ref = reference["weights"] / reference["volume"]
    ratio_leg = leg["weights"] / leg["volume"]
    assert float(np.max(np.abs(ratio_leg - ratio_ref))) <= 1e-14 * max(
        1.0, float(np.max(np.abs(ratio_ref)))
    )
    if reference["spherical_points"] is not None:
        assert leg["spherical_points"] is not None
        assert float(
            np.max(
                np.abs(
                    leg["spherical_points"] - reference["spherical_points"] @ deformation.T
                )
            )
        ) <= tolerance
        ratio_sp_ref = reference["spherical_weights"] / reference["volume"]
        ratio_sp_leg = leg["spherical_weights"] / leg["volume"]
        assert float(np.max(np.abs(ratio_sp_leg - ratio_sp_ref))) <= 1e-14 * max(
            1.0, float(np.max(np.abs(ratio_sp_ref)))
        )
    assert leg["s1_key"] == reference["s1_key"]


def _state_of(session) -> dict:
    """采集几何不变量所需的小数组（驻留视图快照）。"""
    descriptor = session.boxes_descriptor()
    from adm.session._box_cache import require_box_cache
    from adm.session._boxes.anchor import anchor_box_points

    cache = require_box_cache(session)
    boxes = descriptor
    weights = np.asarray(session.box_grid_weights(), dtype=np.float64)
    points = np.asarray(anchor_box_points(descriptor), dtype=np.float64)
    spherical_points = None
    spherical_weights = None
    if boxes.get("spherical_grid") is not None:
        spherical_points = np.asarray(session.box_spherical_points(), dtype=np.float64)
        spherical_weights = np.asarray(session.box_spherical_weights(), dtype=np.float64)
    return {
        "grid_npt": list(descriptor["grid_npt"]),
        "grid_shape": [list(entry) for entry in descriptor["grid_shape"]],
        "miller": _wave_miller(session),
        "tile": np.sort(np.asarray(cache["kb_flat_index"], dtype=np.int64)),
        "grid_shape_fft": _grid_shape(session),
        "points": points.reshape(-1, 3),
        "weights": weights,
        "volume": float(session.volume),
        "spherical_points": None
        if spherical_points is None
        else spherical_points.reshape(-1, 3),
        "spherical_weights": spherical_weights,
        "s1_key": int(cache["s1_key"]),
    }


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_fixed_psi_sr_kb_fd_and_strain_invariants(
    cell_name: str, kb_strategy: str
) -> None:
    """硬门 0+1（threads）：应变重放不变量 + 固定 ψ 的 E_sr/E_kb FD vs S_sr/S_kb。"""
    cell0 = cell_of(cell_name)
    session, rho0 = build_reference(UPF, cell0, POSITIONS)
    try:
        psi = _reference_psi(session)
        session.push_wfc(0, psi)
        reference_state = _state_of(session)
        declaration = box_declaration(session)
        stress_inputs(session, UPF)
        parts = box_stress_parts(session, kb_strategy)
        step = 1e-4
        fd_sr = np.zeros((3, 3))
        fd_kb = np.zeros((3, 3))
        for component in COMPONENTS:
            energies = []
            for sign in (1.0, -1.0):
                cell, positions = strain_geometry(cell0, POSITIONS, component, sign * step)
                leg = prepare_session(UPF, cell, positions, declaration=declaration)
                try:
                    npt = int(leg.ngrid_x * leg.ngrid_y * leg.ngrid_z)
                    rho = np.full(npt, 8.0 / float(leg.volume), dtype=np.float64)
                    finish_session(leg, UPF, positions, rho)
                    deformation = strain_deformation(cell0, cell)
                    _assert_strain_invariants(
                        reference_state, _state_of(leg), deformation
                    )
                    leg.push_wfc(0, psi)
                    leg_init = fixed_field_energies(leg, kb_strategy, psi)
                    energies.append(leg_init)
                finally:
                    leg.clean()
            volume = float(session.volume)
            index = COMPONENTS.index(component)
            row, column = STRAIN_COMPONENTS[index]
            es = (energies[0][0] - energies[1][0]) / (2.0 * step) / volume
            ek = (energies[0][1] - energies[1][1]) / (2.0 * step) / volume
            fd_sr[row, column] = fd_sr[column, row] = es
            fd_kb[row, column] = fd_kb[column, row] = ek
        sr_scale = max(float(np.max(np.abs(voigt6(fd_sr)))), 1e-10)
        kb_scale = max(float(np.max(np.abs(voigt6(fd_kb)))), 1e-10)
        rel_sr = float(np.max(np.abs(voigt6(parts["sr"]) - voigt6(fd_sr)))) / sr_scale
        rel_kb = float(np.max(np.abs(voigt6(parts["kb"]) - voigt6(fd_kb)))) / kb_scale
        print(
            f"BOX_STRESS_FIXED_PSI {cell_name} {kb_strategy} rel_sr={rel_sr:.3e} "
            f"rel_kb={rel_kb:.3e} max|sr|={sr_scale:.4e} max|kb|={kb_scale:.4e}"
        )
        assert rel_sr <= 1e-5, rel_sr
        assert rel_kb <= 1e-5, rel_kb
    finally:
        session.clean()


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
def test_fixed_rho_lr_fd(cell_name: str) -> None:
    """硬门 1：固定 ρ（同一物理密度场仿射输运：``ρ_g(h)=ρ_g(0)/det F``，``ρ_g·det F`` 不变）的
    ``E_lr`` FD vs ``S_lr``。

    口径说明（机制 H 披露）：盒 SCF 的 ``ρ_g`` 随应变按 ``1/det F`` 输运（``rho_from_wfc`` 的
    ``1/Ω`` 归一），故同一离散泛函的固定 ρ 腿须把实空间密度 ``/det F`` 推入（等价于
    ``ρ_g(h)·det F == ρ_g(0)``，实测至机器精度）。把数租 ``ρ_g`` 逐位固定不动的腿对应另一个
    离散泛函，其 ``E_lr`` 导数少一个 ``−δ·E_lr/Ω`` 对角项（实测差恰为 ``E_lr/Ω``）。
    """
    cell0 = cell_of(cell_name)
    session, _rho0 = build_reference(UPF, cell0, POSITIONS)
    try:
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        rng = np.random.default_rng(53)
        rho_val = 8.0 / float(session.volume) + 0.05 * rng.standard_normal(npt) / np.sqrt(npt)
        finish_session(session, UPF, POSITIONS, rho_val)
        stress_inputs(session, UPF)
        rho_before = np.array(session.rho_g(), copy=True)
        declaration = box_declaration(session)
        parts = box_stress_parts(session, "box_uniform")

        def e_lr_now(leg) -> float:
            volume = float(leg.volume)
            rho_full = scatter_rows(
                np.asarray(leg.rho_g()), density_g_rows(leg), npt
            )
            vlr_full = scatter_rows(
                np.asarray(leg.vloc_lr_g()), density_g_rows(leg), npt
            )
            return float(volume * np.real(np.vdot(rho_full, vlr_full)))

        step = 1e-4
        fd_lr = np.zeros((3, 3))
        for component in COMPONENTS:
            values = []
            for sign in (1.0, -1.0):
                cell, positions = strain_geometry(cell0, POSITIONS, component, sign * step)
                deformation = strain_deformation(cell0, cell)
                leg = prepare_session(UPF, cell, positions, declaration=declaration)
                try:
                    determinant = float(np.linalg.det(deformation))
                    calc_vh_vloc_vxc(leg, rho_val / determinant, [UPF], SPECIES, positions)
                    leg.potential_grid()
                    init_box_cache(leg, [UPF])
                    init_vloc_lr_g(leg, "mask")
                    transported = np.asarray(leg.rho_g(), dtype=np.complex128) * determinant
                    scale = max(float(np.max(np.abs(rho_before))), 1e-30)
                    assert float(np.max(np.abs(transported - rho_before))) <= 1e-12 * scale
                    values.append(e_lr_now(leg))
                finally:
                    leg.clean()
            index = COMPONENTS.index(component)
            row, column = STRAIN_COMPONENTS[index]
            value = (values[0] - values[1]) / (2.0 * step) / float(session.volume)
            fd_lr[row, column] = fd_lr[column, row] = value
        scale = max(float(np.max(np.abs(voigt6(fd_lr)))), 1e-10)
        rel = float(np.max(np.abs(voigt6(parts["lr"]) - voigt6(fd_lr)))) / scale
        print(f"BOX_STRESS_LR_FD {cell_name} rel={rel:.3e} max|lr|={scale:.4e}")
        assert rel <= 1e-5, rel
    finally:
        session.clean()


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_box_scf_energy_fd_threads(cell_name: str, kb_strategy: str) -> None:
    """硬门 2（threads）：解析盒应力 vs 盒自身 SCF 收敛总能中心差分（全 6 Voigt 分量）。"""
    cell0 = cell_of(cell_name)
    session, rho0 = build_reference(UPF, cell0, POSITIONS)
    try:
        rho_new, dr2, denergy, nit = run_scf(session, UPF, POSITIONS, rho0, kb_strategy)
        stress = box_stress(session, UPF, kb_strategy, rho_new)
        assert float(np.max(np.abs(stress))) > 1e-6
        declaration = box_declaration(session)
        step = 2e-4
        fd = np.zeros((3, 3))
        floors = []
        for component in COMPONENTS:
            values = []
            for sign in (1.0, -1.0):
                cell, positions = strain_geometry(cell0, POSITIONS, component, sign * step)
                leg = prepare_session(UPF, cell, positions, declaration=declaration)
                try:
                    rho_p, dr2p, dep, nitp = run_scf(leg, UPF, positions, rho_new, kb_strategy)
                    floors.append((dr2p, dep, nitp))
                    energy = box_energy_dict(leg, UPF, positions, rho_p, kb_strategy)
                    values.append(float(energy["energy"]))
                finally:
                    leg.clean()
            index = COMPONENTS.index(component)
            row, column = STRAIN_COMPONENTS[index]
            value = (values[0] - values[1]) / (2.0 * step) / float(session.volume)
            fd[row, column] = fd[column, row] = value
        residual = np.abs(voigt6(stress) - voigt6(fd))
        worst = float(np.max(residual))
        print(
            f"BOX_STRESS_SCF_FD threads {cell_name} {kb_strategy} worst={worst:.3e} "
            f"max|sigma|={float(np.max(np.abs(voigt6(fd)))):.5e} step={step:.1e} "
            f"dr2={dr2:.2e} dE={denergy:.2e} iters={nit} "
            f"floor_dr2={max(x[0] for x in floors):.2e} floor_dE={max(x[1] for x in floors):.2e}"
        )
        assert worst <= 1e-6, worst
    finally:
        session.clean()


def test_box_strategy_guards(monkeypatch) -> None:
    """硬门 4 守卫：非法策略 ValueError、NLCC/自旋 NotImplementedError、positions 动未重算 RuntimeError。"""
    cell0 = cell_of("ortho")
    session, rho0 = build_reference(UPF, cell0, POSITIONS)
    try:
        rho_new, *_ = run_scf(session, UPF, POSITIONS, rho0, "box_uniform")
        box_stress(session, UPF, "box_uniform", rho_new)
        energies = {"hartree": 0.0, "xc": 0.0, "vloc": 0.0}
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        from adm.scf.stress_analytic import ewald_reference

        ewald = ewald_reference(
            cell, positions, charges, float(session.forces_cutoff_rho_hartree),
            float(session.volume),
        )
        with pytest.raises(ValueError, match="strategy"):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="bogus",
            )
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="box", kb_strategy="bogus",
            )
        with pytest.raises(NotImplementedError):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="box", use_nlcc=True,
            )
        session._vxc_state["nspin"] = 2
        try:
            # nspin=2 缺 stress_state → 明确 ValueError（须传 [ispin][ik] 波函数取数面）
            with pytest.raises(ValueError, match="stress_state"):
                calc_stress_mod(
                    session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                    strategy="box",
                )
            # nspin=2 正例（W6-1：嵌套 [ispin][ik] 占据 + 合法 stress_state 取数面）
            npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
            rho_spin = np.stack([0.5 * rho_new, 0.5 * rho_new], axis=-1)
            _rho_xc, _exc, vxc_spin = calc_vh_vloc_vxc(
                session, rho_spin, [UPF], SPECIES, POSITIONS, spin_index=0
            )
            session.potential_grid()
            init_box_cache(session, [UPF])
            init_vloc_lr_g(session, "mask")
            wave = np.array(session.wfc(0))
            stress_state = {
                "nspin": 2,
                "xc": "lda_pz",
                "rho_spin_grid": rho_spin,
                "vxc_spin": vxc_spin,
                "wfc": [[wave[:2]], [wave[2:4]]],
            }
            occ_nested = [[np.array([2.0, 2.0])], [np.array([2.0, 2.0])]]
            spin_stress = calc_stress_mod(
                session, occ_nested, KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                stress_state=stress_state, strategy="box",
            )
            assert np.all(np.isfinite(spin_stress))
            assert float(np.max(np.abs(spin_stress))) > 1e-8
        finally:
            session._vxc_state["nspin"] = 1
        monkeypatch.setattr(
            type(session), "core_form_factor", lambda self, kappa: np.ones(1, dtype=np.complex128)
        )
        with pytest.raises(NotImplementedError):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="box",
            )
        monkeypatch.undo()
        moved = POSITIONS.copy()
        moved[0, 0] += 1e-3
        set_positions_charges(session, moved, CHARGES)
        with pytest.raises(RuntimeError):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="box",
            )
    finally:
        session.clean()


def test_canonical_default_bitwise_and_no_rebuild() -> None:
    """canonical 缺省/显式 ``strategy="canonical"`` 逐位相等；盒应力重复调用逐位相等且不重建缓存。"""
    cell0 = cell_of("ortho")
    session, rho0 = build_reference(UPF, cell0, POSITIONS)
    try:
        rho_new, *_ = run_scf(session, UPF, POSITIONS, rho0, "box_uniform")
        first = box_stress(session, UPF, "box_uniform", rho_new)
        second = box_stress(session, UPF, "box_uniform", rho_new)
        assert np.array_equal(first, second)
        assert session.box_table_build_count == 1
        vloc_count = session.vloc_lr_g_build_count
        assert vloc_count == 1
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        ewald = ewald_reference(
            cell, positions, charges, float(session.forces_cutoff_rho_hartree),
            float(session.volume),
        )
        energies = {
            "hartree": float(box_energy_dict(session, UPF, positions, rho_new, "box_uniform")["hartree"]),
            "xc": float(box_energy_dict(session, UPF, positions, rho_new, "box_uniform")["xc"]),
            "vloc": float(box_energy_dict(session, UPF, positions, rho_new, "box_uniform")["vloc"]),
        }
        default = calc_stress_mod(
            session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald
        )
        explicit = calc_stress_mod(
            session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
            strategy="canonical",
        )
        assert np.array_equal(default, explicit)
        terms_default = stress_terms_mod(
            session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald
        )
        terms_explicit = stress_terms_mod(
            session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
            strategy="canonical",
        )
        assert np.array_equal(terms_default.total, terms_explicit.total)
        assert np.array_equal(terms_default.total, default)
        assert session.box_table_build_count == 1
        assert session.vloc_lr_g_build_count == vloc_count
    finally:
        session.clean()


def test_allocate_boxes_default_unchanged_by_declaration_metadata() -> None:
    """``fractional_geometry=None`` 的盒几何与权重与未加声明元数据的基线逐位一致（重入同值短路）。"""
    cell0 = cell_of("ortho")
    session, _rho0 = build_reference(UPF, cell0, POSITIONS)
    try:
        descriptor = session.boxes_descriptor()
        assert "fractional_geometry_declaration" in descriptor
        weights0 = np.array(session.box_grid_weights(), copy=True)
        origin0 = np.array(session.box_grid_origin(), copy=True)
        session.allocate_boxes(
            np.array([RC], dtype=np.float64), eta=ETA,
            box_refine_by_species=np.full(1, 1, dtype=np.int64), box_margin=2.0,
            spherical_radial_order=int(ORDERS[0]), spherical_angular_order=int(ORDERS[1]),
        )
        assert np.array_equal(session.box_grid_weights(), weights0)
        assert np.array_equal(session.box_grid_origin(), origin0)
        assert session.box_table_build_count == 1
        replay = session.boxes_descriptor()["fractional_geometry_declaration"]
        assert isinstance(replay, dict) and replay["cell0"] == descriptor["cell"]
    finally:
        session.clean()
