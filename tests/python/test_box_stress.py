"""C21（ADR-0077 D5 步骤2）：CPU box 应力装配（part1-only 纯场注入胶水）。

覆盖卡面测试合同：
1. box vs canonical 实测容差地板（合成局部/NLCC + 真实 H2；钉死非机器精度，禁 over-claim）。
2. s=1→2 误差降见证（合成局部 + NLCC）。
3. FD 锚：box 应力 vs 全局 FD 应力（validate_stress_fd，h=1e-3）。
4. Ewald/动能/KB/Hartree/XC 分项逐位不变 + 缺省 canonical 逐位 + 同 rank 重复逐位。
5. box 支守卫（未知 strategy / 无盒 / 无 cache / 无 spectral / positions 变 / 非 Γ / 非正交 /
   多物种 / 自旋 / GGA / GPU/MPI 指路 canonical）。
6. 注入 canonical 场时 _box context 变体与 canonical 原语逐位相等（Python 面复核；C++ gtest
   另有 box_stress_test 钉同一硬门）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.scf.potential import calc_exc_vxc_lda_pz  # noqa: E402
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    allocate_stress,
    calc_stress,
    init_box_cache,
    init_box_spectral,
    init_pwproj_tables,
    init_rho_from_atomic,
    init_stress_staging,
    reference_scf,
    set_positions_charges,
    stress_terms,
)
from adm.session._box_cache import require_box_cache  # noqa: E402
from adm.session._layout import (  # noqa: E402
    density_g_rows,
    density_rows,
    gather_rows,
    scatter_rows,
)
from adm.session._prep import read_upf  # noqa: E402
from adm.session._staging import fill_forces_staging  # noqa: E402
from adm.session._stress_box import stress_box_terms  # noqa: E402
from adm.validation import validate_stress_fd  # noqa: E402

PP_H = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"
PP_C = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"
EV_PER_HARTREE_BOHR3 = HARTREE_TO_EV * BOHR_PER_ANGSTROM**3
#: 合成局部/NLCC box 应力实测地板（s=1 / s=2；钉死非机器精度）。
SYNTH_LOCAL_S1_TOL = 1.0e-6
SYNTH_LOCAL_S2_TOL = 5.0e-7
SYNTH_NLCC_S1_TOL = 1.0e-5
SYNTH_NLCC_S2_TOL = 5.0e-6
#: 真实 H2 box 应力实测地板（Ha/Bohr³；盒截断 rc=4 主导）。
REAL_BOX_FLOOR = 1.0e-6
#: FD 锚容差（Ha/Bohr³；实测 ~7e-6）。
FD_TOL = 1.0e-4
SYNTH_ENERGIES = {"hartree": 0.5, "xc": -0.3, "vloc": -1.0}


def _bag(path: Path) -> dict:
    return read_upf(str(path))[0]


def _angular(bag: dict) -> np.ndarray:
    return np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )


def _gaussian_field(session: Session, centers: np.ndarray, width: float, total: float) -> np.ndarray:
    """C-order 网格上的周期高斯和（总积分 = total）；用于合成盒求积场。"""
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    cell = np.diag(np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3))
    axes = [np.arange(count, dtype=np.float64) * (length / count)
            for count, length in zip(shape, cell, strict=True)]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([axis.ravel() for axis in mesh], axis=1)
    values = np.zeros(coords.shape[0], dtype=np.float64)
    for center in np.asarray(centers, dtype=np.float64).reshape(-1, 3):
        diff = (coords - center + cell / 2.0) % cell - cell / 2.0
        values += np.exp(-np.sum(diff * diff, axis=1) / (2.0 * width * width))
    volume = float(np.prod(cell))
    values *= float(total) / (float(values.sum()) * volume / coords.shape[0])
    return values


def _push_field(session: Session, push, values_c_order: np.ndarray) -> None:
    npt = int(np.prod([int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)]))
    push(scatter_rows(values_c_order, density_rows(session), npt))


def _base_session(bag: dict, positions: np.ndarray, *, presence: int, length: float, cutoff: float):
    """最小合成 Session（无 SCF；电荷清零，KB 耦合默认零）。"""
    session = Session()
    session.setup((np.eye(3) * float(length)).ravel(), float(cutoff), np.zeros((1, 3)))
    angular = _angular(bag)
    natom = int(positions.shape[0])
    session.allocate_eigensolve(1, 2)
    session.allocate_kb(angular, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom, [angular], [int(np.asarray(bag["mesh"]["r"]).size)],
        np.array([int(presence)], dtype=np.uint8), np.zeros(natom, dtype=np.int32),
        4.0 * float(cutoff),
    )
    session.push_positions(positions)
    set_positions_charges(session, positions, np.zeros(natom))
    fill_forces_staging(session, [bag], np.zeros(natom, dtype=np.int32), positions)
    init_pwproj_tables(session, [bag])
    set_positions_charges(session, positions, np.zeros(natom))  # 电荷清零 ⇒ Ewald 0
    return session, angular


def _synthetic_session(
    bag: dict, positions: np.ndarray, *, presence: int = 0, gauss: float = 1.2
) -> tuple[Session, np.ndarray, dict]:
    session, angular = _base_session(
        bag, positions, presence=presence, length=24.0, cutoff=4.0
    )
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = int(np.prod(shape))
    natom = int(positions.shape[0])
    core = None
    if presence:
        core = np.zeros(npt)
        init_rho_from_atomic(session, [bag], np.zeros(natom, dtype=np.int32), positions, core)
    density = _gaussian_field(session, positions, gauss, 2.0)
    _push_field(session, session.push_rho_grid, density)
    rho_g = np.asarray(fft_grid_to_g(density, shape), dtype=np.complex128).reshape(-1)
    rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
    session.push_rho_g(np.ascontiguousarray(rho_g[rows], dtype=np.complex128))
    if presence:
        _, vxc_grid = calc_exc_vxc_lda_pz(density + core)
        _push_field(session, session.push_vxc_grid, vxc_grid)
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    charges = np.zeros(natom)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), float(session.volume)
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(
        session, bag, positions, charges, ewald, use_nlcc=bool(presence), rho_core_grid=core
    )
    return session, angular, ewald


def _box_setup(session: Session, bag: dict, *, refine: int = 1, width: int = 8, rc: float = 4.5):
    session.allocate_boxes(
        np.array([float(rc)]), eta=15.0, box_refine_by_species=np.array([int(refine)]),
        box_margin=0.0,
    )
    init_box_cache(session, [bag])
    init_box_spectral(session, int(width))


def _terms(session: Session, angular: np.ndarray, ewald: dict, *, use_nlcc: bool = False,
           strategy: str | None = None, stress_state=None, angular_by_species=None):
    kwargs = {"ewald": ewald, "use_nlcc": use_nlcc, "stress_state": stress_state}
    if strategy is not None:
        kwargs["strategy"] = strategy
    species = [angular] if angular_by_species is None else angular_by_species
    return stress_terms(
        session, [np.zeros(1)], np.array([1.0]), SYNTH_ENERGIES, species, **kwargs
    )


def _assert_global_terms_bitwise(box, canonical) -> None:
    for name in ("kinetic", "hartree", "xc", "nonlocal_kb", "ewald"):
        assert box.terms()[name].tobytes() == canonical.terms()[name].tobytes(), name


def test_synthetic_local_box_floor_and_s_convergence() -> None:
    bag = _bag(PP_H)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    delta = np.array([[0.7, -0.5, 0.4], [-0.6, 0.8, -0.3]])
    session, angular, ewald = _synthetic_session(bag, positions)
    try:
        canonical = _terms(session, angular, ewald)
        default = _terms(session, angular, ewald)
        explicit = _terms(session, angular, ewald, strategy="canonical")
        assert default.total.tobytes() == canonical.total.tobytes()
        assert explicit.total.tobytes() == canonical.total.tobytes()
        # 盒场中心偏移（与 C20 同口径），验证 s 收敛。
        density = _gaussian_field(session, positions + delta, 1.2, 2.0)
        _push_field(session, session.push_rho_grid, density)
        shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        rho_g = np.asarray(fft_grid_to_g(density, shape), dtype=np.complex128).reshape(-1)
        rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
        session.push_rho_g(np.ascontiguousarray(rho_g[rows], dtype=np.complex128))
        canonical = _terms(session, angular, ewald)
        errors: dict[int, float] = {}
        for refine in (1, 2):
            _box_setup(session, bag, refine=refine, width=8)
            box = _terms(session, angular, ewald, strategy="box")
            _assert_global_terms_bitwise(box, canonical)
            error = float(np.max(np.abs(box.total - canonical.total)))
            errors[refine] = error
            print(
                f"BOX_STRESS_SYNTH_LOCAL refine={refine} max_diff={error:.3e} Ha/Bohr^3 "
                f"({error * EV_PER_HARTREE_BOHR3:.3e} eV/Ang^3)"
            )
            assert 0.0 < error
            assert error <= (SYNTH_LOCAL_S1_TOL if refine == 1 else SYNTH_LOCAL_S2_TOL)
        assert errors[2] < errors[1] / 1.5
        _box_setup(session, bag, refine=1, width=8)
        first = _terms(session, angular, ewald, strategy="box")
        second = _terms(session, angular, ewald, strategy="box")
        assert first.total.tobytes() == second.total.tobytes()
    finally:
        session.clean()


def test_synthetic_nlcc_box_floor_and_s_convergence() -> None:
    bag = _bag(PP_C)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    session, angular, ewald = _synthetic_session(bag, positions, presence=1)
    try:
        canonical = _terms(session, angular, ewald, use_nlcc=True)
        errors: dict[int, float] = {}
        for refine in (1, 2):
            _box_setup(session, bag, refine=refine, width=8)
            box = _terms(session, angular, ewald, use_nlcc=True, strategy="box")
            _assert_global_terms_bitwise(box, canonical)
            error = float(np.max(np.abs(box.nlcc - canonical.nlcc)))
            errors[refine] = error
            print(
                f"BOX_STRESS_SYNTH_NLCC refine={refine} max_diff={error:.3e} Ha/Bohr^3 "
                f"({error * EV_PER_HARTREE_BOHR3:.3e} eV/Ang^3)"
            )
            assert 0.0 < error
            assert error <= (SYNTH_NLCC_S1_TOL if refine == 1 else SYNTH_NLCC_S2_TOL)
        assert errors[2] < errors[1] / 1.5
    finally:
        session.clean()


def _h2_config() -> dict:
    length = 20.0
    length_ang = length / BOHR_PER_ANGSTROM
    positions_ang = np.array([[5.0, 10.0, 10.0], [15.0, 11.5, 12.5]]) / BOHR_PER_ANGSTROM
    return {
        "cell": np.diag([length_ang] * 3),
        "atoms": {"symbols": ["H", "H"], "positions": positions_ang},
        "kmesh": [1, 1, 1],
        "cutoff": 8.0,
        "xc": "lda_pz",
        "pp_path": str(PP_H),
    }


@pytest.fixture(scope="module")
def h2_state() -> dict:
    config = _h2_config()
    prepared = prepare_input(config)
    session = Session()
    result = reference_scf(
        session, prepared, max_iter=100, tol_drho=1.0e-9, tol_energy=1.0e-9,
        smearing_sigma=0.02,
    )
    bag = _bag(PP_H)
    angular = _angular(bag)
    occupation = result["occupation"]
    occ_list = occupation if isinstance(occupation, list) else [np.asarray(occupation)]
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), float(session.volume)
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, bag, positions, charges, ewald)
    state = {
        "session": session,
        "config": config,
        "bag": bag,
        "angular": angular,
        "occupations": [np.asarray(item, dtype=np.float64) for item in occ_list],
        "kweights": np.asarray(result["kpoints"]["weights"], dtype=np.float64),
        "energies": result["energy_terms"],
        "ewald": ewald,
    }
    try:
        yield state
    finally:
        session.clean()


def _h2_terms(state: dict, *, strategy: str | None = None):
    kwargs = {"ewald": state["ewald"]}
    if strategy is not None:
        kwargs["strategy"] = strategy
    return stress_terms(
        state["session"],
        state["occupations"],
        state["kweights"],
        state["energies"],
        [state["angular"]],
        **kwargs,
    )


def test_real_h2_box_floor_canonical_and_terms(h2_state: dict) -> None:
    session = h2_state["session"]
    canonical = _h2_terms(h2_state)
    default = _h2_terms(h2_state)
    explicit = _h2_terms(h2_state, strategy="canonical")
    assert default.total.tobytes() == canonical.total.tobytes()
    assert explicit.total.tobytes() == canonical.total.tobytes()
    for refine in (1, 2):
        _box_setup(session, h2_state["bag"], refine=refine, width=8, rc=4.0)
        box = _h2_terms(h2_state, strategy="box")
        _assert_global_terms_bitwise(box, canonical)
        error = float(np.max(np.abs(box.total - canonical.total)))
        print(
            f"BOX_STRESS_REAL_H2 refine={refine} max_diff={error:.3e} Ha/Bohr^3 "
            f"({error * EV_PER_HARTREE_BOHR3:.3e} eV/Ang^3)"
        )
        assert 0.0 < error <= REAL_BOX_FLOOR
    _box_setup(session, h2_state["bag"], refine=1, width=8, rc=4.0)
    first = _h2_terms(h2_state, strategy="box")
    second = _h2_terms(h2_state, strategy="box")
    assert first.total.tobytes() == second.total.tobytes()


def test_real_h2_box_stress_fd_anchor(h2_state: dict) -> None:
    session = h2_state["session"]
    _box_setup(session, h2_state["bag"], refine=1, width=8, rc=4.0)
    box = _h2_terms(h2_state, strategy="box")
    result = validate_stress_fd(
        h2_state["config"], components=[0], scf_kwargs={"smearing_sigma": 0.02}
    )
    finite_difference = np.asarray(result.finite_difference_stress, dtype=np.float64)
    deviation = float(abs(box.total[0, 0] - finite_difference[0, 0]))
    print(
        f"BOX_STRESS_FD box={box.total[0, 0]:.6e} fd={finite_difference[0, 0]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr^3 ({deviation * EV_PER_HARTREE_BOHR3:.3e} eV/Ang^3)"
    )
    assert deviation <= FD_TOL
    assert result.passed


def test_box_strategy_guards() -> None:
    bag = _bag(PP_H)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    session, angular, ewald = _synthetic_session(bag, positions)
    try:
        with pytest.raises(ValueError, match="strategy"):
            _terms(session, angular, ewald, strategy="bogus")
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            _terms(session, angular, ewald, strategy="box")
        session.allocate_boxes(
            np.array([4.5]), eta=15.0, box_refine_by_species=np.array([1]), box_margin=0.0
        )
        with pytest.raises(RuntimeError, match="init_box_cache"):
            _terms(session, angular, ewald, strategy="box")
        init_box_cache(session, [bag])
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            _terms(session, angular, ewald, strategy="box")
        init_box_spectral(session, 8)
        with pytest.raises(ValueError, match="canonical"):
            _terms(session, angular, ewald, strategy="box", angular_by_species=[angular, angular])
        with pytest.raises(ValueError, match="canonical"):
            _terms(
                session, angular, ewald, strategy="box",
                stress_state={"nspin": 2, "xc": "lda_pz"},
            )
        with pytest.raises(ValueError, match="canonical"):
            _terms(
                session, angular, ewald, strategy="box",
                stress_state={"nspin": 1, "xc": "pbe"},
            )
        set_positions_charges(session, positions + 0.05, np.zeros(2))
        with pytest.raises(RuntimeError, match="positions"):
            _terms(session, angular, ewald, strategy="box")
    finally:
        session.clean()


def test_box_strategy_rejects_non_gamma_and_non_orthogonal() -> None:
    bag = _bag(PP_H)
    positions = np.array([[4.0, 5.0, 5.0]])
    session = Session()
    try:
        session.setup(
            (np.eye(3) * 12.0).ravel(), 4.0, np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        )
        with pytest.raises(ValueError, match="canonical"):
            stress_terms(
                session, [np.zeros(1)], np.array([0.5, 0.5]), SYNTH_ENERGIES,
                [_angular(bag)], ewald={"alpha": 0.5, "g_cart": np.zeros((0, 3)),
                                        "pair_distances": np.zeros(0)}, strategy="box",
            )
    finally:
        session.clean()
    skew = Session()
    try:
        lattice = np.array([[12.0, 0.0, 0.0], [1.0, 12.0, 0.0], [0.0, 0.0, 12.0]])
        skew.setup(lattice.ravel(), 4.0, np.zeros((1, 3)))
        with pytest.raises(ValueError, match="canonical"):
            stress_terms(
                skew, [np.zeros(1)], np.array([1.0]), SYNTH_ENERGIES, [_angular(bag)],
                ewald={"alpha": 0.5, "g_cart": np.zeros((0, 3)),
                       "pair_distances": np.zeros(0)}, strategy="box",
            )
    finally:
        skew.clean()


def test_box_strategy_backend_guards() -> None:
    for backend, pattern in (("gpu", "declare-unsupported"), ("mpi", "canonical"),
                             ("other", "canonical")):
        fake = SimpleNamespace(backend=backend)
        with pytest.raises(NotImplementedError, match=pattern):
            stress_box_terms(
                fake, [np.zeros(1)], np.array([1.0]), SYNTH_ENERGIES, [np.zeros(0, dtype=np.int32)],
                ewald={},
            )


def test_forces_box_delegates_box_field_helpers() -> None:
    from adm.session import _box_field, _forces_box

    assert _forces_box._gather_field_g is _box_field._gather_field_g
    assert _forces_box._density_g_vectors is _box_field._density_g_vectors


def test_injection_canonical_field_matches_canonical_bitwise() -> None:
    bag = _bag(PP_H)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    session, _, _ = _synthetic_session(bag, positions)
    try:
        context = session._impl._context
        status_a, canonical_local = context.stress_local(-1.25, 0)
        status_b, box_local = context.stress_local_box(
            -1.25, np.asarray(session.rho_g(), dtype=np.complex128), 0
        )
        assert status_a.name == "OK" and status_b.name == "OK"
        assert canonical_local.tobytes() == box_local.tobytes()
    finally:
        session.clean()
    bag_c = _bag(PP_C)
    session_c, _, _ = _synthetic_session(bag_c, positions, presence=1)
    try:
        context = session_c._impl._context
        status_a, canonical_nlcc = context.stress_nlcc(0.35, 0)
        status_b, box_nlcc = context.stress_nlcc_box(
            0.35, np.asarray(session_c.stress_vxc_g(), dtype=np.complex128), 0
        )
        assert status_a.name == "OK" and status_b.name == "OK"
        assert canonical_nlcc.tobytes() == box_nlcc.tobytes()
    finally:
        session_c.clean()
