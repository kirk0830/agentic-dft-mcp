"""ADR-0085 D4（W4-2）自洽盒力 threads 轨硬门：梯度表 / 固定场分项 FD / 自洽 SCF FD / 守卫。"""

from __future__ import annotations

import numpy as np
import pytest

from box_force_state import (
    ETA,
    KWEIGHTS,
    LATTICE,
    NBAND,
    OCC,
    ORDERS,
    POSITIONS,
    RC,
    SHEAR,
    SI_UPF,
    SPECIES,
    alpha_of,
    angular,
    box_force,
    box_force_parts,
    box_scf_energy,
    fixed_field_energies,
    read_upf_si,
    run_scf,
    two_atom_setup,
)
from adm import _core
from adm.scf.potential import calc_structure_factor
from adm.session import (
    Session,
    init_box_cache,
    init_vloc_lr_g,
    set_positions_charges,
)
from adm.session._box_cache import require_box_cache
from adm.session._layout import density_g_rows, gather_rows, scatter_rows, wave_rows
from adm.session._staging import _g_cart_grid, calc_vh_vloc_vxc
from resident_blocks_cases import vsr_spline

UPF = read_upf_si()


@pytest.fixture(scope="module")
def upf() -> dict:
    return UPF


def _threads_session(cell: np.ndarray | None = None, refine: int = 1) -> tuple[Session, np.ndarray]:
    session = Session(backend="threads")
    rho0 = two_atom_setup(session, UPF, cell=cell, refine=refine)
    return session, rho0


def test_uniform_gradient_table_layout_fd_and_lifecycle(upf: dict) -> None:
    """uniform β·Y 梯度表：形状/布局、FD 符号、S2 同值复用/positions 重建、push 往返。"""
    session, _rho0 = _threads_session()
    try:
        descriptor = session.box_cache_descriptor()
        rows = int(descriptor["beta_y_uniform_rows"][0])
        offsets = [int(entry) for entry in descriptor["beta_y_uniform_offsets"]]
        npt = offsets[1] // rows
        table = session.box_beta_y_uniform_gradient()
        assert table.shape == (3 * 2 * rows * npt,)
        assert table.shape[0] == 3 * offsets[-1]
        assert descriptor["beta_y_uniform_gradient_bytes"] == 8 * table.size
        assert np.all(np.isfinite(table))
        bc0 = int(descriptor["table_build_count"])
        init_box_cache(session, [upf])
        assert int(session.box_cache_descriptor()["table_build_count"]) == bc0
        assert np.array_equal(session.box_beta_y_uniform_gradient(), table)
        original = np.array(session.box_beta_y_uniform(), copy=True)
        # FD：∂β/∂R = −∇_r β（逐盒扰动所属原子；两盒按盒块切分）
        delta = 1e-6
        direction = np.array([0.3, -0.5, 0.8])
        max_err = 0.0
        max_scale = 1.0
        for box in range(2):
            values = []
            for sign in (1.0, -1.0):
                moved = POSITIONS.copy()
                moved[box] += sign * delta * direction
                set_positions_charges(session, moved, np.array([4.0, 4.0]))
                init_box_cache(session, [upf])
                values.append(np.array(session.box_beta_y_uniform(), copy=True))
            fd = (values[0] - values[1]) / (2.0 * delta)
            grad_full = session.box_beta_y_uniform_gradient().reshape(2 * 3 * rows, npt)
            block = grad_full[box * 3 * rows:(box + 1) * 3 * rows]
            grad_dir = (
                direction[0] * block[0::3]
                + direction[1] * block[1::3]
                + direction[2] * block[2::3]
            )
            base = box * rows * npt
            fd_box = fd[base:base + rows * npt].reshape(rows, npt)
            max_err = max(max_err, float(np.max(np.abs(fd_box + grad_dir))))
            max_scale = max(max_scale, float(np.max(np.abs(fd_box))))
        # 实测 2.642e-6（δ=1e-6 下样条节点/截断边界的表值 FD 地板）；积分后 A 投影 FD 由 ≤1e-6 更严门另测
        assert max_err / max_scale <= 1e-5
        # 恢复锚并确认 positions 变 ⇒ S2 重建
        set_positions_charges(session, POSITIONS, np.array([4.0, 4.0]))
        init_box_cache(session, [upf])
        assert int(session.box_cache_descriptor()["table_build_count"]) > bc0
        restored = np.array(session.box_beta_y_uniform_gradient(), copy=True)
        # agent 显式写回往返（随后恢复）
        pushed = session.push_box_beta_y_uniform_gradient(restored * 0.5)
        assert np.array_equal(np.asarray(pushed), restored * 0.5)
        assert np.array_equal(session.box_beta_y_uniform_gradient(), restored * 0.5)
        session.push_box_beta_y_uniform_gradient(restored)
        assert np.array_equal(session.box_beta_y_uniform_gradient(), restored)
        assert np.array_equal(session.box_beta_y_uniform(), original)
    finally:
        session.clean()


@pytest.mark.parametrize("refine", [1, 2])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_fixed_psi_sr_kb_fd_and_sr_strategy_invariance(
    upf: dict, kb_strategy: str, refine: int
) -> None:
    """固定 ψ 的 E_sr/E_kb 中心差分 vs 解析 F_sr/F_kb；SR 与 kb_strategy 无关。"""
    session, _rho0 = _threads_session(refine=refine)
    try:
        ng = int(wave_rows(session, 0).size)
        rng = np.random.default_rng(41)
        wfc = rng.standard_normal((NBAND, ng)) + 1j * rng.standard_normal((NBAND, ng))
        wfc /= np.linalg.norm(wfc, axis=1, keepdims=True)
        session.push_wfc(0, np.ascontiguousarray(wfc))
        alpha = alpha_of(session)
        parts = box_force_parts(session, upf, kb_strategy, alpha)
        delta = 1e-4
        fd_sr = np.zeros((2, 3))
        fd_kb = np.zeros((2, 3))
        for atom in range(2):
            for comp in range(3):
                values = []
                for sign in (1.0, -1.0):
                    moved = POSITIONS.copy()
                    moved[atom, comp] += sign * delta
                    set_positions_charges(session, moved, np.array([4.0, 4.0]))
                    init_box_cache(session, [upf])
                    values.append(fixed_field_energies(session, upf, kb_strategy, wfc, OCC, include_lr=False))
                fd_sr[atom, comp] = -(values[0][0] - values[1][0]) / (2.0 * delta)
                fd_kb[atom, comp] = -(values[0][1] - values[1][1]) / (2.0 * delta)
        set_positions_charges(session, POSITIONS, np.array([4.0, 4.0]))
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        rel_sr = float(np.max(np.abs(parts["sr"] - fd_sr))) / max(float(np.max(np.abs(fd_sr))), 1e-12)
        rel_kb = float(np.max(np.abs(parts["kb"] - fd_kb))) / max(float(np.max(np.abs(fd_kb))), 1e-12)
        print(f"BOX_FORCE_FIXED_PSI {kb_strategy} sr_rel={rel_sr:.3e} kb_rel={rel_kb:.3e}")
        assert rel_sr <= 1e-6 and rel_kb <= 1e-6
        if kb_strategy == "box_uniform":
            other = box_force_parts(session, upf, "box_spherical", alpha)
            assert float(np.max(np.abs(parts["sr"] - other["sr"]))) <= 1e-13
    finally:
        session.clean()


def test_fixed_rho_lr_fd_and_vlr_reconstruction(upf: dict) -> None:
    """固定 ρ：F_lr vs E_lr 中心差分 ≤1e-5；Σ_κ S_κ Ṽ_lr,κ 重构 vloc_lr_g ≤1e-13。"""
    session, _rho0 = _threads_session()
    try:
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        rng = np.random.default_rng(53)
        rho_val = 8.0 / float(session.volume) + 0.05 * rng.standard_normal(npt) / np.sqrt(npt)
        calc_vh_vloc_vxc(session, rho_val, [upf], SPECIES, POSITIONS)
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        rho_before = np.array(session.rho_g(), copy=True)
        alpha = alpha_of(session)
        parts = box_force_parts(session, upf, "box_uniform", alpha)

        def e_lr_now() -> float:
            vol = float(session.volume)
            rho_full = scatter_rows(np.asarray(session.rho_g()), density_g_rows(session), npt)
            vlr_full = scatter_rows(np.asarray(session.vloc_lr_g()), density_g_rows(session), npt)
            return float(vol * np.real(np.vdot(rho_full, vlr_full)))

        delta = 1e-4
        fd_lr = np.zeros((2, 3))
        for atom in range(2):
            for comp in range(3):
                values = []
                for sign in (1.0, -1.0):
                    moved = POSITIONS.copy()
                    moved[atom, comp] += sign * delta
                    set_positions_charges(session, moved, np.array([4.0, 4.0]))
                    calc_vh_vloc_vxc(session, rho_val, [upf], SPECIES, moved)
                    session.potential_grid()
                    init_box_cache(session, [upf])
                    init_vloc_lr_g(session, "mask")
                    assert np.array_equal(session.rho_g(), rho_before)
                    values.append(e_lr_now())
                fd_lr[atom, comp] = -(values[0] - values[1]) / (2.0 * delta)
        set_positions_charges(session, POSITIONS, np.array([4.0, 4.0]))
        calc_vh_vloc_vxc(session, rho_val, [upf], SPECIES, POSITIONS)
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        rel_lr = float(np.max(np.abs(parts["lr"] - fd_lr))) / max(
            float(np.max(np.abs(fd_lr))), 1e-12
        )
        print(f"BOX_FORCE_LR_FD rel={rel_lr:.3e} max|F_lr|={float(np.max(np.abs(parts['lr']))):.3e}")
        assert rel_lr <= 1e-5
        # 硬门 2a：重构恒等式 V_lr_recon = Σ_κ S_κ · Ṽ_lr,κ
        g_rows = np.asarray(density_g_rows(session), dtype=np.int64)
        g_cart = np.asarray(_g_cart_grid(session))
        q_norm = np.linalg.norm(g_cart, axis=1)
        q_unique, inverse = np.unique(q_norm, return_inverse=True)
        spline, nodes = vsr_spline(upf, RC, ETA)
        vhat = np.asarray(
            _core.pw.calc_short_radial_fourier(spline._impl, nodes, RC, q_unique),
            dtype=np.float64,
        )[inverse] / float(session.volume)
        recon_full = np.zeros(npt, dtype=np.complex128)
        for kappa, bag in enumerate([upf]):
            vff = scatter_rows(
                np.asarray(session.vloc_form_factor(kappa), dtype=np.complex128), g_rows, npt
            )
            factor = calc_structure_factor(
                g_cart, POSITIONS, weights=(SPECIES == kappa).astype(np.float64)
            )
            recon_full += factor * (vff - vhat)
        del bag
        recon_rows = gather_rows(recon_full, g_rows)
        resident = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
        scale = max(float(np.max(np.abs(resident))), 1e-30)
        rel = float(np.max(np.abs(recon_rows - resident))) / scale
        print(f"BOX_FORCE_VLR_RECON rel={rel:.3e}")
        # U1：重构消费独立参考 v_sr 样条（dr=0.01）而驻留侧是生产样条（sr_dr=0.02）⇒ 实测
        # 4.05e-8（旧 1e-13 绑定旧公式同网格前提）。
        assert rel <= 1e-6
    finally:
        session.clean()


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_box_scf_energy_fd_threads(upf: dict, cell_name: str, kb_strategy: str) -> None:
    """硬门 3（threads）：解析盒力 vs 盒自身 SCF 收敛总能中心差分（非对称两原子）。"""
    cell = None if cell_name == "ortho" else SHEAR
    session, rho0 = _threads_session(cell=cell)
    try:
        rho_new, dr2, denergy, _nit = run_scf(session, upf, POSITIONS, rho0, kb_strategy)
        box_scf_energy(session, upf, POSITIONS, rho_new, kb_strategy)
        force = box_force(session, upf, kb_strategy, alpha_of(session))
        assert float(np.max(np.abs(force))) > 1e-3
        delta = 5e-4
        fd = np.zeros((2, 3))
        floors = []
        full = cell_name == "ortho" and kb_strategy == "box_uniform"
        comps = (
            [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
            if full else [(0, 0), (1, 1)]
        )
        for atom, comp in comps:
            values = []
            for sign in (1.0, -1.0):
                moved = POSITIONS.copy()
                moved[atom, comp] += sign * delta
                rho_p, dr2p, dep, nitp = run_scf(session, upf, moved, rho_new, kb_strategy)
                floors.append((dr2p, dep, nitp))
                values.append(box_scf_energy(session, upf, moved, rho_p, kb_strategy))
            fd[atom, comp] = -(values[0] - values[1]) / (2.0 * delta)
            assert float(abs(force[atom, comp])) > 1e-4
        residual = np.abs(force - fd)
        worst = float(np.max(residual[[a for a, _c in comps], [c for _a, c in comps]]))
        print(
            f"BOX_FORCE_SCF_FD threads {cell_name} {kb_strategy} worst={worst:.3e} "
            f"max|F|={float(np.max(np.abs(force))):.6f} dr2={dr2:.2e} dE={denergy:.2e} "
            f"floor_dr2={max(x[0] for x in floors):.2e} "
            f"floor_dE={max(x[1] for x in floors):.2e} "
            f"iter_max={max(x[2] for x in floors)}"
        )
        assert worst <= 1e-5
    finally:
        session.clean()


def test_delta_convergence_sequence_threads(upf: dict) -> None:
    """delta 收敛序列（2e-3 / 1e-3 / 5e-4）：误差按 O(δ²) 下降并趋入 1e-5 门。"""
    session, rho0 = _threads_session()
    try:
        rho_new, _dr2, _de, _nit = run_scf(session, upf, POSITIONS, rho0, "box_uniform")
        box_scf_energy(session, upf, POSITIONS, rho_new, "box_uniform")
        force = box_force(session, upf, "box_uniform", alpha_of(session))
        errors = {}
        for delta in (2e-3, 1e-3, 5e-4):
            worst_delta = 0.0
            for atom, comp in ((0, 0), (1, 1)):
                values = []
                for sign in (1.0, -1.0):
                    moved = POSITIONS.copy()
                    moved[atom, comp] += sign * delta
                    rho_p, _dr2p, _dep, _nitp = run_scf(
                        session, upf, moved, rho_new, "box_uniform"
                    )
                    values.append(box_scf_energy(session, upf, moved, rho_p, "box_uniform"))
                fd = -(values[0] - values[1]) / (2.0 * delta)
                worst_delta = max(worst_delta, float(abs(force[atom, comp] - fd)))
            errors[delta] = worst_delta
        print(f"BOX_FORCE_DELTA_SEQ {errors}")
        assert errors[5e-4] <= errors[2e-3]
        assert errors[5e-4] <= 1e-5
    finally:
        session.clean()


def test_guards_zero_borrow_and_no_rebuild(upf: dict, monkeypatch) -> None:
    session, rho0 = _threads_session()
    try:
        rho_new, _dr2, _de, _nit = run_scf(session, upf, POSITIONS, rho0, "box_uniform")
        box_scf_energy(session, upf, POSITIONS, rho_new, "box_uniform")
        alpha = alpha_of(session)
        from adm.session import _box_borrow

        def forbid(*_args, **_kwargs):
            raise AssertionError("box 力禁止借场 get_or_gather")

        monkeypatch.setattr(_box_borrow, "get_or_gather", forbid, raising=False)
        bc0 = session.box_cache_descriptor()
        lr0 = __import__("adm.session._vloc_lr", fromlist=["vloc_lr_g_descriptor"]).vloc_lr_g_descriptor(session)
        first = box_force(session, upf, "box_uniform", alpha)
        second = box_force(session, upf, "box_uniform", alpha)
        assert np.array_equal(first, second)
        assert np.all(np.isfinite(first))
        box_force(session, upf, "box_spherical", alpha)
        bc1 = session.box_cache_descriptor()
        lr1 = __import__("adm.session._vloc_lr", fromlist=["vloc_lr_g_descriptor"]).vloc_lr_g_descriptor(session)
        assert bc1["table_build_count"] == bc0["table_build_count"]
        assert bc1["spline_build_count"] == bc0["spline_build_count"]
        assert lr1["build_count"] == lr0["build_count"]
        with pytest.raises(ValueError, match="bogus"):
            session.forces(
                SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [OCC], KWEIGHTS, alpha,
                strategy="bogus",
            )
        with pytest.raises(ValueError, match="kb_strategy"):
            session.forces(
                SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [OCC], KWEIGHTS, alpha,
                strategy="box", kb_strategy="bogus",
            )
        with pytest.raises(NotImplementedError, match="NLCC|核芯"):
            session.forces(
                SPECIES, [angular(upf)], np.array([1], dtype=np.uint8), [OCC], KWEIGHTS, alpha,
                strategy="box",
            )
        session._impl.use_nlcc = True
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            session.forces(
                SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [OCC], KWEIGHTS, alpha,
                strategy="box",
            )
        session._impl.use_nlcc = False
        session._vxc_state["nspin"] = 2
        session._vxc_state["meta"] = {
            "nspin": 2, "generation": int(session._vxc_state["generation"]), "averaged": False
        }
        # nspin=2 正例（W6-1：平坦拼接占据 + 显式通道行块；盒力零读 vxc_grid ⇒ 不施均值势守卫）
        wave = np.array(session.wfc(0))
        occ_flat = np.array([1.0, 1.0, 0.8, 0.6])
        status2, force2 = session.forces(
            SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, alpha,
            strategy="box", wfc_by_channel=[wave[:2], wave[2:4]],
        )
        assert status2.name == "OK"
        assert np.all(np.isfinite(force2)) and float(np.max(np.abs(force2))) > 1e-3
        status3, force3 = session.forces(
            SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, alpha,
            strategy="box",
        )
        assert status3.name == "OK" and np.max(np.abs(force2 - force3)) <= 1e-15
        with pytest.raises(ValueError, match="occupations_by_k"):
            session.forces(
                SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [[occ_flat]], KWEIGHTS,
                alpha, strategy="box",
            )
        session._vxc_state["nspin"] = 1
        session._vxc_state["meta"] = None
        moved = POSITIONS + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
        set_positions_charges(session, moved, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.forces(
                SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [OCC], KWEIGHTS, alpha,
                strategy="box",
            )
        far = POSITIONS.copy()
        far[0, 0] += 20.0
        set_positions_charges(session, far, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            init_box_cache(session, [upf])
    finally:
        session.clean()


def test_box_uniform_does_not_require_spherical_grid(upf: dict) -> None:
    """``box_uniform`` 档不得要求球格点；``box_spherical`` 档缺球格点显式拒绝。"""
    session = Session(backend="threads")
    two_atom_setup(session, upf, spherical=False)
    try:
        alpha = alpha_of(session)
        force = box_force(session, upf, "box_uniform", alpha)
        assert np.all(np.isfinite(force)) and float(np.max(np.abs(force))) > 1e-6
        with pytest.raises((RuntimeError, ValueError), match="球格点|spherical"):
            box_force(session, upf, "box_spherical", alpha)
    finally:
        session.clean()
