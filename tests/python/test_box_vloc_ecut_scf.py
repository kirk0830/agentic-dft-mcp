"""wave-21/R6：小盒局域势表达式的 Ecut 扫描与端到端 SCF 数值对照。

E4（提交 6690e54）删除旧单函数路线（已删除旧路）时漏迁的两类对照改接新表达式路径
（``kinetic + vloc_sr + vloc_lr``，两项均走驻留盒 slot）：

1. **Ecut 扫描**（10/15/20/30 Ry；内部 Hartree = Ryd/2）：合成零尾巴高斯局域势
   ``v_loc(r) = -exp(-r^2)``，单原子、Γ 点、立方胞 10 Bohr、``rc = 4``、``η = 15``；
   新表达式与原始倒空间 ``hpsi_potential`` 逐值/能量差按**合成口径**断言。零尾巴合成势
   在盒 mask 划分下是精确分解（无取样混叠），实测差异 ~1e-16（机器舍入量级）；断言
   ``< 1e-8`` 沿 E4 合成光滑参考口径并附 ``< 1e-11`` 防回归。真实 UPF 的取样混叠口径
   （<5e-4，随网格加密下降）见 ``test_box_strategies.py``，这里不 over-claim 到该场景。
2. **端到端 SCF**（单原子，Ecut = 20 Ry）：沿用旧测试物理设置（同零尾巴合成势/胞/参数），
   Γ-only 定点 SCF 只替换 vloc 作用项——原始倒空间 ``hpsi_potential`` vs 新表达式
   ``kinetic + vloc_sr + vloc_lr`` 去动能部分；能量与本征值差按合成口径断言
   ``< 1e-8``（实测 ~1e-16），且两条路径 SCF 迭代数差 ≤1。能量公式共用原始
   ``V_loc(G)``：新表达式把同一 ``V_loc`` 精确拆成 ``V_sr + V_lr``，能量口径一致。
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: I001（与其它 session 测试同一导入顺序：numpy 先于 adm）

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.davidson import davidson  # noqa: E402
from adm.scf.density import calc_rho_from_wfc  # noqa: E402
from adm.scf.ewald import calc_ewald_energy  # noqa: E402
from adm.scf.hamiltonian import hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.scf.mixing import mix_rho  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session._layout import density_g_rows  # noqa: E402

LENGTH = 10.0
RC = 4.0
ETA = 15.0
DR = 0.02
RMAX = 7.0
ECUT_RY = (10.0, 15.0, 20.0, 30.0)
TARGET_RY = 20.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
MESH = np.arange(1, int(round(RMAX / DR)) + 1) * DR
STEPS = np.diff(np.concatenate(([0.0], MESH)))
WEIGHTS = 0.5 * STEPS
WEIGHTS[:-1] += 0.5 * STEPS[1:]
VLOC = -np.exp(-MESH**2)
SYNTHETIC_TOL = 1e-8
SYNTHETIC_STRICT = 1e-11


def _free_session(cutoff: float) -> Session:
    """最小 Session：驻留 vloc/动能/盒几何（合成势单物种、Γ 点、立方胞）。"""
    session = Session()
    session.setup((np.eye(3) * LENGTH).ravel(), cutoff, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 1)
    session.allocate_potential()
    session.allocate_forces(
        1,
        [np.array([0], dtype=np.int32)],
        [4],
        np.array([0], dtype=np.uint8),
        np.zeros(1, dtype=np.int32),
        4.0 * cutoff,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    return session


def _build_case(ecut_ry: float) -> SimpleNamespace:
    """按 Ecut（Ryd）构建合成体系：驻留 vloc_g/动能 + 盒几何 + 倒空间参考势。"""
    cutoff = ecut_ry / 2.0
    session = _free_session(cutoff)
    try:
        basis = enumerate_planewaves(np.eye(3) * LENGTH, cutoff)
        rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
        shape = tuple(int(value) for value in basis["grid_shape"])
        volume = float(basis["volume"])
        vloc_full = calc_vloc(
            basis["g_cart"],
            calc_structure_factor(basis["g_cart"], POSITIONS),
            MESH,
            WEIGHTS,
            VLOC,
            volume,
            0.0,
        )
        session.push_vloc_g(
            np.asarray(vloc_full, dtype=np.complex128)[density_g_rows(session)]
        )
        session.kinetic(0)[:] = np.asarray(basis["kinetic"])[rows]
        session.allocate_boxes(np.array([RC]), eta=ETA)
        return SimpleNamespace(
            session=session,
            basis=basis,
            rows=rows,
            shape=shape,
            npt=int(np.prod(shape)),
            volume=volume,
            kinetic=np.asarray(session.kinetic(0)),
            vloc_full=vloc_full,
        )
    except Exception:
        session.clean()
        raise


def _random_wavefunctions(ng: int, nband: int = 3, seed: int = 20261218) -> np.ndarray:
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(nband, ng)) + 1j * generator.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _expression_act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def _edit_vloc_expression(session: Session) -> None:
    """移除默认项并挂上 ``vloc_sr`` + ``vloc_lr``（表达式只剩动能 + 新局域势两项）。"""
    for name in ("kb", "vxc", "vh", "vloc"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr")
    session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")


def _expression_vloc_only(session: Session, coefficients: np.ndarray, kinetic: np.ndarray) -> np.ndarray:
    """表达式总作用（动能 + 局域势两项）去动能 = 新路径的纯 vloc 作用项。"""
    single = coefficients.ndim == 1
    batch = np.asarray(
        coefficients[None, :] if single else coefficients, dtype=np.complex128
    )
    applied = np.zeros_like(batch)
    session.hpsi(0, batch, applied)
    vloc_only = applied - np.asarray(hpsi_kinetic(batch, kinetic), dtype=np.complex128)
    return vloc_only[0] if single else vloc_only


@pytest.mark.slow
def test_vloc_expression_ecut_scan_matches_reciprocal() -> None:
    """Ecut 10/15/20/30 Ry：新表达式 vs 倒空间 vloc 向量/能量差按合成口径 <1e-8。"""
    vector_differences: list[float] = []
    energy_differences: list[float] = []
    for ecut_ry in ECUT_RY:
        case = _build_case(ecut_ry)
        try:
            psi = _random_wavefunctions(int(case.rows.size))
            reference = hpsi_potential(psi, case.vloc_full, case.rows, case.shape)
            _edit_vloc_expression(case.session)
            try:
                computed = _expression_act(case.session, psi)
            finally:
                case.session.edit_operator_expression("reset")
            new_vloc = computed - np.asarray(
                hpsi_kinetic(psi, case.kinetic), dtype=np.complex128
            )
            assert np.max(np.abs(reference)) > 1e-4  # 非平凡（anti-vacuous）
            difference = new_vloc - reference
            vector_differences.append(float(np.max(np.abs(difference))))
            energy_differences.append(
                float(np.max(np.abs(np.real(np.sum(np.conj(psi) * difference, axis=1)))))
            )
        finally:
            case.session.clean()

    for difference in vector_differences:
        assert difference < SYNTHETIC_TOL  # 合成口径；实测 ~1e-16
        assert difference < SYNTHETIC_STRICT  # 防回归（实测 <=1.2e-16）
    for difference in energy_differences:
        assert difference < SYNTHETIC_TOL  # 实测 ~1e-17
        assert difference < SYNTHETIC_STRICT


def _run_scf_loop(
    case: SimpleNamespace,
    vloc_term: Callable[[np.ndarray], np.ndarray],
) -> dict[str, object]:
    """Γ-only 定点 SCF（闭壳层 2 电子，1 占据带）：只替换 vloc 作用项，其余原语全共享。"""
    basis = case.basis
    shape, npt = case.shape, case.npt
    rows, volume = case.rows, case.volume
    kinetic = case.kinetic
    occupation = np.array([2.0, 0.0, 0.0])
    nband = occupation.size
    ewald = calc_ewald_energy(
        np.eye(3) * LENGTH, POSITIONS, np.full(1, 2.0), 4.0 * (TARGET_RY / 2.0)
    )
    rho = np.full(npt, 2.0 / volume)
    history: list[tuple[np.ndarray, np.ndarray]] = []
    guess = None
    for iteration in range(1, 300):
        rho_g = fft_grid_to_g(rho, shape)
        vh_g = calc_vhartree(rho_g, basis["g2"])
        exc, vxc = calc_exc_vxc_lda_pz(rho)
        background_g = vh_g + fft_grid_to_g(vxc, shape)

        def apply_h(coefficients):
            applied = np.asarray(hpsi_kinetic(coefficients, kinetic), dtype=np.complex128)
            applied += hpsi_potential(coefficients, background_g, rows, shape)
            applied += vloc_term(coefficients)
            return applied

        if guess is None:
            order = np.argsort(kinetic, kind="stable")[:nband]
            guess = np.zeros((nband, int(rows.size)), dtype=np.complex128)
            guess[np.arange(nband), order] = 1.0
        evals, psi, _hpsi, _niter, converged = davidson(
            apply_h, guess, nband, kinetic, max_subspace=basis["ng"]
        )
        assert np.all(converged)
        guess = psi
        full = np.zeros((nband, npt), dtype=np.complex128)
        full[:, rows] = psi
        rho_new = calc_rho_from_wfc(full, occupation, volume, shape)
        energy = (
            float(occupation @ (np.abs(psi) ** 2 @ kinetic))
            + float(volume * np.real(np.vdot(rho_g, case.vloc_full)))
            + float(0.5 * volume * np.real(np.vdot(rho_g, vh_g)))
            + float(volume / npt * np.sum(rho * exc))
            + ewald
        )
        difference = rho_new - rho
        drho = float(np.sqrt(volume / npt * np.sum(difference**2)) / 2.0)
        mixed = mix_rho(rho_new, rho, history, method="pulay", alpha=0.4)
        history = (history + [(rho_new, difference)])[-8:]
        rho = np.real(mixed)
        if drho < 1e-10:
            break
    return {"energy": energy, "evals": evals, "drho": drho, "iterations": iteration}


@pytest.mark.slow
def test_scf_energy_and_eigenvalues_match_reciprocal_via_expression() -> None:
    """端到端 SCF（Ecut 20 Ry）：新表达式 vs 原始 vloc 能量/本征值差 <1e-8（实测 ~1e-16）。"""
    case = _build_case(TARGET_RY)
    try:
        original = _run_scf_loop(
            case,
            lambda coeff: hpsi_potential(coeff, case.vloc_full, case.rows, case.shape),
        )
        _edit_vloc_expression(case.session)
        try:
            separated = _run_scf_loop(
                case,
                lambda coeff: _expression_vloc_only(
                    case.session, coeff, case.kinetic
                ),
            )
        finally:
            case.session.edit_operator_expression("reset")
        assert original["drho"] < 1e-10 and separated["drho"] < 1e-10
        assert np.max(np.abs(original["evals"])) > 1e-2  # 非平凡
        assert abs(separated["energy"] - original["energy"]) < SYNTHETIC_TOL
        assert np.max(np.abs(separated["evals"] - original["evals"])) < SYNTHETIC_TOL
        # 实测 ~5.6e-16 / ~4.3e-16，收紧防回归
        assert abs(separated["energy"] - original["energy"]) < SYNTHETIC_STRICT
        assert np.max(np.abs(separated["evals"] - original["evals"])) < SYNTHETIC_STRICT
        assert abs(separated["iterations"] - original["iterations"]) <= 1
    finally:
        case.session.clean()
