"""ADR-0085 D3（W3-A）：threads 自洽盒总能量 ``calc_energy(strategy="box")`` 硬门测试。

覆盖：canonical 同键与逐位不变、Rayleigh 两恒等式（``A†DA/Ω`` 与 ``w·v_sr·|ψ_box|²/Ω``）、
Wirtinger 泛函导数（``δE/δψ* = f_eff·H_box ψ``，正交/非正交 × uniform/spherical 四组）、
统一守卫与零代际重建、盒- canonical 差值分解（含 ``vloc_lr_g`` G=0 常数项量级）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"

from adm.io import read_upf  # noqa: E402
from adm.scf.driver._energy import _calc_kinetic_energy  # noqa: E402
from adm.scf.ewald import calc_ewald_energy  # noqa: E402
from adm.scf.hamiltonian import apply_kb_d_blocks  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    calc_energy,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_vloc_lr_g,
    set_positions_charges,
)
from adm.session._box_cache import box_cache_descriptor, require_box_cache  # noqa: E402
from adm.session._boxes import require_boxes, spherical_grid_descriptor  # noqa: E402
from adm.session._boxes.kb_pair import assemble_bra  # noqa: E402
from adm.session._box_energy import _band_weights  # noqa: E402
from adm.session._expression_box import (  # noqa: E402
    _kb_integrate,
    _kb_spherical_blocks,
    _kb_uniform_blocks,
    _psi_boxes,
    _psi_spherical,
    kb_box_spherical,
    kb_box_uniform,
    vloc_sr_box,
)
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from adm.session._layout import (  # noqa: E402
    density_g_rows,
    density_rows,
    gather_rows,
    scatter_rows,
    wave_rows,
)
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402
from adm.session._vloc_lr import vloc_lr_g_descriptor  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
SHEAR = np.array([[8.0, 0.5, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]], dtype=np.float64)
KB_LEAVES = {"box_uniform": kb_box_uniform, "box_spherical": kb_box_spherical}


@pytest.fixture(scope="module")
def upf() -> dict:
    return read_upf(str(DATA))


def _setup_session(
    upf: dict,
    *,
    cell: np.ndarray | None = None,
    refine: int = 1,
    nband: int = 2,
    with_cache: bool = True,
    with_vloc_lr: bool = True,
) -> Session:
    """与 ``test_box_hpsi._session`` 同链的 setup（spherical 表恒建，支持双档 KB 盒）。"""
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64)
    session = Session()
    session.setup(sides.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_kbproj_vloc_core_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=6,
        spherical_angular_order=7,
        box_refine_by_species=np.array([refine]),
    )
    if with_cache:
        init_box_cache(session, [upf])
    rho_val = np.full(int(session.ngrid_x * session.ngrid_y * session.ngrid_z), 4.0 / float(session.volume))
    calc_vh_vloc_vxc(session, rho_val, [upf], np.zeros(1, dtype=np.int32), POSITIONS)
    session.potential_grid()
    if with_cache and with_vloc_lr:
        init_vloc_lr_g(session, "mask")
    return session


def _normalized_wfc(session: Session, nband: int, seed: int = 7) -> np.ndarray:
    ng = int(wave_rows(session, 0).size)
    rng = np.random.default_rng(seed)
    wfc = rng.standard_normal((nband, ng)) + 1j * rng.standard_normal((nband, ng))
    wfc /= np.linalg.norm(wfc, axis=1, keepdims=True)
    return np.ascontiguousarray(wfc, dtype=np.complex128)


def _refresh_density_potential(
    session: Session, upf: dict, occ_full: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按当前驻留 ``wfc`` 重算密度与三势（FD 每步必调，与盒 Hψ 消费同一 ``V_lr+V_H+V_xc`` 链）。"""
    session.rho_from_wfc(0, np.asarray(session.wfc(0))[: occ_full.size], occ_full)
    rho = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
    rho_total, exc, _vxc = calc_vh_vloc_vxc(
        session, rho, [upf], np.zeros(1, dtype=np.int32), POSITIONS
    )
    session.potential_grid()
    return rho, rho_total, exc


def _evals(session: Session, nband: int) -> np.ndarray:
    evals = np.linspace(0.2, 0.6, nband)
    session.push_evals(0, evals)
    return evals


def _args(session: Session, occ: np.ndarray, ewald: float, nband: int) -> dict:
    return {
        "kweights": np.array([1.0]),
        "occupations_by_k": [occ],
        "ewald_energy": ewald,
        "entropy": 0.35,
        "smearing_sigma": 0.02,
        "number_of_bands": [nband],
    }


def _call_energy(session: Session, occ: np.ndarray, ewald: float, nband: int, **kw) -> dict:
    opts = _args(session, occ, ewald, nband)
    opts.update(kw)
    occs = opts.pop("occupations_by_k")
    kw_weights = opts.pop("kweights")
    ew = opts.pop("ewald_energy")
    return calc_energy(session, occs, kw_weights, ew, **opts)


def _independent_kb_bra(session: Session, psi: np.ndarray, kb_strategy: str):
    """测试侧独立组装纯 bra ``A`` 与 ``dA``（``_kb_integrate`` + ``assemble_bra``，零 ``kb_p``）。"""
    descriptor = require_box_cache(session)
    owner = getattr(session, "_impl", session)
    if kb_strategy == "box_uniform":
        boxes = require_boxes(session)
        weights = np.asarray(session.box_grid_weights(), dtype=np.float64)
        _rows, counts, fb, wb = _kb_uniform_blocks(session, descriptor, boxes, weights)
        points = _psi_boxes(session, owner, 0, np.ascontiguousarray(psi), descriptor)
    else:
        spherical_grid_descriptor(session)
        weights = np.asarray(session.box_spherical_weights(), dtype=np.float64)
        _rows, counts, fb, wb = _kb_spherical_blocks(session, descriptor, weights)
        points = _psi_spherical(session, owner, 0, np.ascontiguousarray(psi), descriptor)
    per_band = _kb_integrate(session, points, counts, fb, wb)
    bra = assemble_bra(descriptor, per_band)
    blocks, offsets = kb_c_block_layout(session)
    d_a = apply_kb_d_blocks(bra, blocks, offsets)
    return bra, d_a


@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_keys_and_canonical_bitwise(upf: dict, kb_strategy: str) -> None:
    session = _setup_session(upf)
    try:
        wfc = _normalized_wfc(session, 2)
        session.push_wfc(0, wfc)
        occ = np.array([2.0, 2.0])
        rho, rt, exc = _refresh_density_potential(session, upf, occ)
        ewald = calc_ewald_energy(np.eye(3) * LATTICE, POSITIONS, np.array([4.0]), 11.2)
        _evals(session, 2)
        kw = dict(
            rho_val_grid=rho, rho_total_grid=rt, exc_grid=exc,
            entropy=0.35, smearing_sigma=0.02, number_of_bands=[2],
        )
        default_c = calc_energy(session, [occ], np.array([1.0]), ewald, **kw)
        explicit_c = calc_energy(
            session, [occ], np.array([1.0]), ewald, strategy="canonical", kb_strategy=kb_strategy, **kw
        )
        none_c = calc_energy(session, [occ], np.array([1.0]), ewald, strategy=None, **kw)
        assert set(default_c) == set(explicit_c)
        for key in default_c:
            assert default_c[key] == explicit_c[key] == none_c[key]
            assert type(default_c[key]) is float
        box = calc_energy(
            session, [occ], np.array([1.0]), ewald, strategy="box", kb_strategy=kb_strategy, **kw
        )
        assert set(box.keys()) == set(default_c.keys())
        assert all(type(v) is float and np.isfinite(v) for v in box.values())
        expected_energy = (
            box["kinetic"] + box["vloc"] + box["hartree"]
            + box["xc"] + box["nonlocal"] + box["ewald"]
        )
        assert box["energy"] == expected_energy
        assert box["free_energy"] == box["energy"] - 0.02 * 0.35
        for key in ("kinetic", "hartree", "xc", "ewald", "band", "rho_vxc"):
            assert box[key] == default_c[key], key
        # E_sr_box + E_lr 合并口径与独立分项核对（同时覆盖 E_kb_box 加权 Rayleigh）
        grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        npt = int(np.prod(grid_shape))
        sp = wave_rows(session, 0)
        ps = wfc[:2]
        es_n = np.real(np.sum(ps.conj() * vloc_sr_box(session, 0, ps, grid_shape, npt, sp), axis=1))
        ek_n = np.real(
            np.sum(ps.conj() * KB_LEAVES[kb_strategy](session, 0, ps, grid_shape, npt, sp), axis=1)
        )
        vlr_full = scatter_rows(np.asarray(session.vloc_lr_g()), density_g_rows(session), npt)
        rho_g_full = scatter_rows(np.asarray(session.rho_g()), density_g_rows(session), npt)
        e_lr = float(session.volume * np.real(np.vdot(rho_g_full, vlr_full)))
        w_eff = occ * 1.0
        assert box["nonlocal"] == pytest.approx(float(np.dot(w_eff, ek_n)), rel=1e-13)
        assert box["vloc"] == pytest.approx(
            float(np.dot(w_eff, es_n)) + e_lr, rel=1e-13, abs=1e-13
        )
        # _band_weights 权重口径与 canonical _calc_kinetic_energy 权重同源核对
        t_n = np.sum(np.abs(ps) ** 2 * np.asarray(session.kinetic(0))[None, :], axis=1)
        kin_canon = _calc_kinetic_energy(
            [{"kinetic": session.kinetic(0)}], [wfc.T], [occ], [2], np.array([1.0])
        )
        assert float(np.dot(_band_weights([occ], np.array([1.0]), [2]), t_n)) == pytest.approx(
            kin_canon, rel=1e-14
        )
        assert box["kinetic"] == pytest.approx(kin_canon, rel=0.0, abs=0.0)
    finally:
        session.clean()


@pytest.mark.parametrize("cell_name,kb_strategy", [
    ("ortho", "box_uniform"), ("ortho", "box_spherical"),
    ("shear", "box_uniform"), ("shear", "box_spherical"),
])
def test_rayleigh_pairing(upf: dict, cell_name: str, kb_strategy: str) -> None:
    cell = SHEAR if cell_name == "shear" else None
    session = _setup_session(upf, cell=cell, nband=3)
    try:
        psi = _normalized_wfc(session, 3, seed=19)
        session.push_wfc(0, psi)
        _refresh_density_potential(session, upf, np.array([2.0, 2.0, 0.0]))
        grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        npt = int(np.prod(grid_shape))
        sp = wave_rows(session, 0)
        vol = float(session.volume)
        # 门 1：H_kb_box Rayleigh == (1/Ω) Re(A† D A)
        h_kb = KB_LEAVES[kb_strategy](session, 0, psi, grid_shape, npt, sp)
        ray_kb = np.real(np.sum(psi.conj() * h_kb, axis=1))
        a_bra, d_a = _independent_kb_bra(session, psi, kb_strategy)
        quad_kb = np.real(np.sum(a_bra.conj() * d_a, axis=1)) / vol
        rel_kb = np.abs(ray_kb - quad_kb) / np.abs(quad_kb)
        assert float(np.max(rel_kb)) <= 1e-12, f"kb Rayleigh rel={rel_kb}"
        print(f"\n[rayleigh] {cell_name} {kb_strategy} kb_max_rel={np.max(rel_kb):.3e}")
        # 门 2：H_sr_box Rayleigh == (1/Ω) Σ_p w_p v_sr[p] |ψ_box,p|²（SR 统一走均匀盒点）
        descriptor = require_box_cache(session)
        owner = getattr(session, "_impl", session)
        psi_boxes = _psi_boxes(session, owner, 0, np.ascontiguousarray(psi), descriptor)
        box_w = np.asarray(session.box_grid_weights(), dtype=np.float64)
        v_sr = np.asarray(session.box_short_values(), dtype=np.float64)
        quad_sr = np.sum(box_w[None, :] * v_sr[None, :] * np.abs(psi_boxes) ** 2, axis=1) / vol
        h_sr = vloc_sr_box(session, 0, psi, grid_shape, npt, sp)
        ray_sr = np.real(np.sum(psi.conj() * h_sr, axis=1))
        nonzero = np.abs(quad_sr) > 1e-12
        rel_sr = np.abs(ray_sr - quad_sr) / np.maximum(np.abs(quad_sr), 1e-12)
        assert np.all(rel_sr[nonzero] <= 1e-12), f"sr Rayleigh rel={rel_sr}"
        print(f"[rayleigh] {cell_name} {kb_strategy} sr_max_rel={np.max(rel_sr):.3e}")
        # calc_energy 的 nonlocal / E_sr_box 与占据加权 Rayleigh 和一致
        occ = np.array([1.6, 1.2, 0.0])
        ewald = calc_ewald_energy(
            np.eye(3) * LATTICE if cell is None else cell, POSITIONS, np.array([4.0]), 11.2
        )
        box = _call_energy(session, occ, ewald, 2, strategy="box", kb_strategy=kb_strategy)
        f_eff = _band_weights([occ], np.array([1.0]), [2])
        assert box["nonlocal"] == pytest.approx(float(np.dot(f_eff, ray_kb[:2])), rel=1e-12)
        sr_part = box["vloc"] - _e_lr_resident(session)
        assert sr_part == pytest.approx(float(np.dot(f_eff, ray_sr[:2])), rel=1e-12)
    finally:
        session.clean()


def _e_lr_resident(session: Session) -> float:
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho_g = scatter_rows(np.asarray(session.rho_g()), density_g_rows(session), npt)
    vlr = scatter_rows(np.asarray(session.vloc_lr_g()), density_g_rows(session), npt)
    return float(session.volume * np.real(np.vdot(rho_g, vlr)))


@pytest.mark.parametrize("cell_name,kb_strategy", [
    ("ortho", "box_uniform"), ("ortho", "box_spherical"),
    ("shear", "box_uniform"), ("shear", "box_spherical"),
])
def test_functional_derivative_fd(upf: dict, cell_name: str, kb_strategy: str) -> None:
    """Wirtinger 泛函导数：``g_i/f_eff_n == (H_box ψ_n)_i``。

    推导：盒总能是直接能量泛函 ``E = Σ_n f_n⟨ψ_n|T+V_sr_box|ψ_n⟩ + Ω⟨ρ_G|V_lr_G⟩ +
    E_H[ρ] + E_xc[ρ] + Σ_n f_n⟨ψ_n|H_kb_box|ψ_n⟩ + E_ewald``（不用本征值和，故无 double-counting
    修正项；``H_box`` 势 = ``V_lr + V_H + V_xc`` + SR + KB，不含 double-counting）。固定占据
    ``f_n`` 与离子位置（Ewald 为常数），密度 ``ρ`` 每步由扰动后的 ``wfc`` 经 ``rho_from_wfc``
    与 ``calc_vh_vloc_vxc`` 重算，故 ``δE_H/δρ = V_H``、``δE_xc/δρ = v_xc``，Wirtinger 导数
    ``g_i = [E(c+εe_i)−E(c−εe_i)]/(4ε) + i[E(c+iεe_i)−E(c−iεe_i)]/(4ε)`` 恰给出 ``f_eff_n (H_box ψ_n)_i``。
    """
    cell = SHEAR if cell_name == "shear" else None
    session = _setup_session(upf, cell=cell)
    try:
        w0 = _normalized_wfc(session, 2, seed=31)
        occ = np.array([1.8, 1.4])  # 固定非整数占据，排除重算占据引入的额外导数
        session.push_wfc(0, w0)
        _evals(session, 2)
        ewald = calc_ewald_energy(
            np.eye(3) * LATTICE if cell is None else cell, POSITIONS, np.array([4.0]), 11.2
        )
        _refresh_density_potential(session, upf, occ)
        h_box = np.empty_like(w0)
        session.hpsi(0, w0, h_box, strategy="box", kb_strategy=kb_strategy)
        kinetic_rows = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:6]
        indices = [int(kinetic_rows[1]), int(kinetic_rows[3]), int(kinetic_rows[5])]
        f_eff = float(occ[0] * 1.0)
        max_err_by_eps: dict[float, float] = {}
        for eps in (1e-5, 3e-5):
            errs = []
            for col in indices:
                values = []
                for delta in (eps, -eps, 1j * eps, -1j * eps):
                    w = w0.copy()
                    w[0, col] += delta
                    session.push_wfc(0, w)
                    rho, rt, exc = _refresh_density_potential(session, upf, occ)
                    box = calc_energy(
                        session, [occ], np.array([1.0]), ewald,
                        entropy=0.1, smearing_sigma=0.0,
                        rho_val_grid=rho, rho_total_grid=rt, exc_grid=exc,
                        number_of_bands=[2], strategy="box", kb_strategy=kb_strategy,
                    )
                    values.append(box["energy"])
                gi = (values[0] - values[1]) / (4.0 * eps) + 1j * (
                    values[2] - values[3]
                ) / (4.0 * eps)
                ref = h_box[0, col]
                errs.append(abs(gi / f_eff - ref) / abs(ref))
            max_err_by_eps[eps] = max(errs)
        print(f"\n[fd] {cell_name} {kb_strategy} {max_err_by_eps}")
        assert min(max_err_by_eps.values()) <= 1e-5, max_err_by_eps
    finally:
        session.clean()


def test_box_vs_canonical_decomposition_and_kb_diff(upf: dict, capsys) -> None:
    """非正交/正交双档能量有限，并实测盒- canonical 差与 ``vloc_lr_g`` G=0 贡献（机制 H）。"""
    for cell_name, cell in (("ortho", None), ("shear", SHEAR)):
        session = _setup_session(upf, cell=cell, nband=2)
        try:
            w0 = _normalized_wfc(session, 2, seed=53)
            session.push_wfc(0, w0)
            occ = np.array([2.0, 2.0])
            rho, rt, exc = _refresh_density_potential(session, upf, occ)
            ewald = calc_ewald_energy(
                np.eye(3) * LATTICE if cell is None else cell, POSITIONS, np.array([4.0]), 11.2
            )
            _evals(session, 2)
            common = dict(
                rho_val_grid=rho, rho_total_grid=rt, exc_grid=exc, number_of_bands=[2]
            )
            canon = calc_energy(session, [occ], np.array([1.0]), ewald, **common)
            u = calc_energy(
                session, [occ], np.array([1.0]), ewald,
                strategy="box", kb_strategy="box_uniform", **common,
            )
            sp = calc_energy(
                session, [occ], np.array([1.0]), ewald,
                strategy="box", kb_strategy="box_spherical", **common,
            )
            assert np.isfinite(sp["energy"]) and np.isfinite(u["energy"])
            npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
            vlr = scatter_rows(np.asarray(session.vloc_lr_g()), density_g_rows(session), npt)
            rho_g = scatter_rows(np.asarray(session.rho_g()), density_g_rows(session), npt)
            g0_contrib = float(session.volume * np.real(np.conj(rho_g[0]) * vlr[0]))
            vlr_g0 = complex(np.asarray(session.vloc_lr_g())[0])
            # U1（卡 §4 闭合 test_box_energy.py:364 缺口；ADR-0087 A2）：数值上界断言 + 局域势
            # Rayleigh 商对拍（不再只断言 isfinite）。实测基线（s=1、cutoff 6 Ha、rc=2.5）：
            #   ortho: dvloc=-8.13e-4（|canon_vloc|~0.154）；shear: dvloc=-1.08e-3（~0.144）
            # 差值 = 盒格点求积混叠（修复版 mask v_sr 幅值 ~3.2 Ha ⇒ 地板较旧 V_loc·m 高）。
            d_vloc = u["vloc"] - canon["vloc"]
            d_lr = sp["vloc"] - canon["vloc"]
            assert abs(d_vloc) <= 5e-3, (cell_name, d_vloc)
            assert abs(d_lr) <= 5e-3, (cell_name, d_lr)
            assert abs(d_vloc) / max(abs(canon["vloc"]), 1e-12) <= 2e-2
            # 局域势 Rayleigh 商：同一随机归一化波函数下 box 与 canonical 的 ⟨ψ|H|ψ⟩ 相对差。
            ng = int(session.wave_count(0))
            rng = np.random.default_rng(61 if cell is None else 67)
            psi = rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng))
            psi = np.ascontiguousarray(
                psi / np.linalg.norm(psi, axis=1, keepdims=True), dtype=np.complex128
            )
            h_canon = np.empty_like(psi)
            h_box = np.empty_like(psi)
            session.hpsi(0, psi, h_canon, strategy="canonical")
            session.hpsi(0, psi, h_box, strategy="box", kb_strategy="box_uniform")
            q_canon = complex(np.sum(np.conj(psi) * h_canon))
            q_box = complex(np.sum(np.conj(psi) * h_box))
            rayleigh_rel = abs(q_box - q_canon) / max(abs(q_canon), 1e-12)
            with capsys.disabled():
                print(
                    f"\n[box-energy-stats] {cell_name}: canonE={canon['energy']:.12f} "
                    f"uniformE={u['energy']:.12f} (dE={u['energy']-canon['energy']:+.6e}, "
                    f"dvloc={d_vloc:+.6e}, dnl={u['nonlocal']-canon['nonlocal']:+.6e}) "
                    f"sphE={sp['energy']:.12f} (dE_u_s={u['energy']-sp['energy']:+.6e}) "
                    f"vloc_lr_G0={vlr_g0.real:.9f} E_lr_G0={g0_contrib:+.6e} "
                    f"vloc_g_G0={complex(np.asarray(session.vloc_g())[0]).real:.9f} "
                    f"canon_vloc={canon['vloc']:.6e} "
                    f"rayleigh_box={q_box.real:+.9f} rayleigh_canon={q_canon.real:+.9f} "
                    f"rayleigh_rel={rayleigh_rel:.3e}"
                )
            # 实测基线：ortho rayleigh_rel=5.36e-3、shear=8.39e-3（s=1 盒格点混叠地板）；阈值留
            # 余量 2e-2。dE 含非局域盒表项（dnl），不作绝对值硬门，只钉 vloc 分量（见上）。
            assert rayleigh_rel <= 2e-2, (cell_name, rayleigh_rel)
        finally:
            session.clean()


def test_guards_and_zero_rebuild(upf: dict, monkeypatch) -> None:
    session = _setup_session(upf)
    try:
        occ = np.array([2.0, 2.0])
        ewald = -2.837297
        kw = dict(strategy="box")
        with pytest.raises(ValueError, match="bogus"):
            calc_energy(session, [occ], np.array([1.0]), ewald, strategy="bogus")
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_energy(session, [occ], np.array([1.0]), ewald, strategy="box", kb_strategy="bogus")
        bc0 = box_cache_descriptor(session)
        lr0 = vloc_lr_g_descriptor(session)
        calc_energy(session, [occ], np.array([1.0]), ewald, **kw)
        calc_energy(session, [occ], np.array([1.0]), ewald, kb_strategy="box_spherical", **kw)
        bc1 = box_cache_descriptor(session)
        lr1 = vloc_lr_g_descriptor(session)
        assert bc1["spline_build_count"] == bc0["spline_build_count"]
        assert bc1["table_build_count"] == bc0["table_build_count"]
        assert lr1["build_count"] == lr0["build_count"]
        # nspin=2 正例（W6-1：合法 [ispin][ik] 嵌套 + 显式通道波函数/本征值 + 显式 (npt,2) 网格）
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        species = np.zeros(1, dtype=np.int32)
        rho_spin = np.full((npt, 2), 1.0 / float(session.volume))
        rho_xc, exc, vxc = calc_vh_vloc_vxc(session, rho_spin, [upf], species, POSITIONS)
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        wfc = np.array(session.wfc(0))
        spectrum = np.array(session.evals(0))
        spin_energy = calc_energy(
            session,
            [[np.array([2.0])], [np.array([2.0])]],
            np.array([1.0]), ewald, nspin=2, **kw,
            rho_val_grid=rho_spin, rho_total_grid=rho_xc, exc_grid=exc, vxc_grid=vxc,
            number_of_bands=[[1], [1]],
            wfc_by_channel=[[wfc[:1]], [wfc[1:2]]],
            evals_by_channel=[[spectrum[:1]], [spectrum[1:2]]],
        )
        assert np.isfinite(spin_energy["energy"])
        assert set(spin_energy) == {
            "kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald",
            "band", "rho_vxc", "energy", "free_energy",
        }
        with pytest.raises(ValueError, match="wfc_by_channel"):
            calc_energy(
                session, [[np.array([2.0])], [np.array([2.0])]], np.array([1.0]), ewald,
                nspin=2, **kw, rho_val_grid=rho_spin, rho_total_grid=rho_xc,
                exc_grid=exc, vxc_grid=vxc,
            )
        # 伪造 MPI track 验证 W3-C 边界分支
        from adm.session import _box_energy as be  # noqa: PLC0415
        monkeypatch.setattr(be, "_track", lambda _owner: "mpi")
        with pytest.raises(NotImplementedError, match="W3-C"):
            calc_energy(session, [occ], np.array([1.0]), ewald, **kw)
        monkeypatch.undo()
        # use_nlcc=True 拒 NotImplementedError
        monkeypatch.setattr(session._impl, "use_nlcc", True, raising=False)
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            calc_energy(session, [occ], np.array([1.0]), ewald, **kw)
        monkeypatch.undo()
        # positions 动后未 init_box_cache → positions 指纹 RuntimeError
        set_positions_charges(session, POSITIONS + np.array([[0.17, 0.0, 0.0]]), np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            calc_energy(session, [occ], np.array([1.0]), ewald, **kw)
    finally:
        session.clean()
    # 未 init_vloc_lr_g → 明确 RuntimeError
    no_lr = _setup_session(upf, with_vloc_lr=False)
    try:
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            calc_energy(no_lr, [np.array([2.0, 2.0])], np.array([1.0]), -2.8, strategy="box")
    finally:
        no_lr.clean()
