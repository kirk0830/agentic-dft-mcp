"""C20（ADR-0077 D5 步骤 1）：CPU box 力装配（裁决修正后仅 part1）。

覆盖卡面测试合同（R2b 起局域 HF/NLCC 直借能量驻留场，`_box_borrow.get_or_gather` 单一实现）：
1. 借用 vs 原 gather 数值对照：合成局部/NLCC 盒力 vs canonical / 独立参考（容差收紧实测地板，
   非机器精度；禁 over-claim）——局域/NLCC 场已精确，s 只影响 KB 盒求积（见第 2 条）。
2. KB 盒求积 s=1→2 误差降见证（真实 SCF 的 KB 项）。
3. FD 锚：validate_forces_fd（全局 FD 力）与 box 力容差对拍（非 box 能量 FD）。
4. Ewald 分量逐位不变（非 Ewald 项清零后 box/canonical 逐位相等）。
5. 缺省 canonical 逐位不变 + 同 rank 重复逐位。
6. box 支守卫（非 Γ / 无盒 / 无 cache / positions 变指纹重建 / 未知 strategy）。
7. NLCC box 路径（C.LDA 带芯，合成 v_xc 场，借驻留 vxc_grid FFT）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV  # noqa: E402
from adm.scf.forces import calc_force_local, calc_force_nlcc  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_box_spectral,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._layout import density_g_rows, density_rows, gather_rows, scatter_rows  # noqa: E402
from adm.session._prep import read_upf  # noqa: E402
from adm.session._reference import reference_scf  # noqa: E402
from adm.session._staging import fill_forces_staging  # noqa: E402
from adm.validation import validate_forces_fd  # noqa: E402

PP_H = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"
PP_C = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM
#: 合成局部/NLCC 盒力借用后实测地板（Ha/Bohr；实测局部 ≤7e-17、NLCC ≤2e-18，钉死非机器精度）。
SYNTH_LOCAL_TOL = 1.0e-12
SYNTH_NLCC_TOL = 1.0e-12
#: 真实 H2 KB 盒求积实测地板（Ha/Bohr；R2b 借用精确局域场后 s=1 实测 6.77e-7、s=2 8.92e-8）。
REAL_BOX_FLOOR = 2.0e-6


def _bag(path: Path) -> dict:
    return read_upf(str(path))[0]


def _angular(bag: dict) -> np.ndarray:
    return np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )


def _lattice_volume(session: Session) -> float:
    return float(session.volume)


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


def _sync_rho_g(session: Session, density_c_order: np.ndarray) -> None:
    """把实空间密度同步到驻留 ``rho_g()``（等价能量侧 ``push_rho_complex`` + ``grid_to_g``）。"""
    npt = int(np.prod([int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)]))
    session.push_rho_complex(
        scatter_rows(density_c_order.astype(np.complex128), density_rows(session), npt)
    )
    session.grid_to_g(None, None)


def _synthetic_session(
    bag: dict,
    positions: np.ndarray,
    *,
    length: float = 24.0,
    cutoff: float = 4.0,
    presence: int = 0,
) -> tuple[Session, np.ndarray]:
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
        natom,
        [angular],
        [int(np.asarray(bag["mesh"]["r"]).size)],
        np.array([int(presence)], dtype=np.uint8),
        np.zeros(natom, dtype=np.int32),
        4.0 * float(cutoff),
    )
    session.push_positions(positions)
    set_positions_charges(session, positions, np.zeros(natom))
    fill_forces_staging(session, [bag], np.zeros(natom, dtype=np.int32), positions)
    init_pwproj_tables(session, [bag])
    set_positions_charges(session, positions, np.zeros(natom))  # 电荷清零 ⇒ Ewald 0
    return session, angular


def _density_g_row(session: Session) -> tuple[np.ndarray, np.ndarray]:
    """canonical density G 行序系数 + 对应 g_cart（Bohr⁻¹）。"""
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    rho_slab = np.asarray(session.rho_grid(), dtype=np.float64).reshape(-1)
    grid_c = gather_rows(rho_slab, density_rows(session))
    coeff_c = np.asarray(fft_grid_to_g(grid_c, shape), dtype=np.complex128).reshape(-1)
    rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    g_cart = triples @ reciprocal
    return coeff_c[rows], g_cart[: rows.size]


def _box_setup(
    session: Session,
    bag: dict,
    *,
    rc: float = 4.5,
    refine: int = 1,
    width: int = 8,
    spherical_orders: tuple[int, int] = (20, 23),
) -> None:
    session.allocate_boxes(
        np.array([float(rc)]),
        eta=15.0,
        spherical_radial_order=spherical_orders[0],
        spherical_angular_order=spherical_orders[1],
        box_refine_by_species=np.array([int(refine)]),
        box_margin=0.0,
    )
    init_box_cache(session, [bag])
    init_box_spectral(session, int(width))


def _empty_occ() -> list[np.ndarray]:
    return [np.zeros(0, dtype=np.float64)]


def _box_call(session: Session, angular: np.ndarray, presence: int, *, strategy: str) -> np.ndarray:
    status, forces = session.forces(
        np.zeros(2, dtype=np.int32),
        [angular],
        np.array([presence], dtype=np.uint8),
        _empty_occ(),
        np.array([1.0]),
        0.8,
        strategy=strategy,
    )
    assert status.name == "OK", status
    return np.asarray(forces, dtype=np.float64)


def test_synthetic_local_box_matches_canonical_s_convergence() -> None:
    """合成紧凑支撑密度：box 局部力借能量驻留 rho_g，vs canonical / 参考实测地板 + 逐位重复。"""
    bag = _bag(PP_H)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    delta = np.array([[0.7, -0.5, 0.4], [-0.6, 0.8, -0.3]])
    session, angular = _synthetic_session(bag, positions)
    try:
        density = _gaussian_field(session, positions + delta, 1.2, 2.0)
        _push_field(session, session.push_rho_grid, density)
        _sync_rho_g(session, density)
        rho_g, g_cart = _density_g_row(session)
        vloc = np.asarray(session.vloc_form_factor(0), dtype=np.complex128)
        reference = calc_force_local(
            positions, g_cart, rho_g, vloc, _lattice_volume(session)
        )
        canonical = _box_call(session, angular, 0, strategy="canonical")
        assert np.max(np.abs(canonical - reference)) < 1.0e-12
        # 缺省 canonical 逐位不变。
        status, default = session.forces(
            np.zeros(2, dtype=np.int32), [angular], np.array([0], dtype=np.uint8), _empty_occ(),
            np.array([1.0]), 0.8,
        )
        assert status.name == "OK"
        assert np.asarray(default).tobytes() == canonical.tobytes()
        for refine in (1, 2):
            for width in (8, 12):
                _box_setup(session, bag, rc=4.5, refine=refine, width=width)
                box = _box_call(session, angular, 0, strategy="box")
                error = float(np.max(np.abs(box - reference)))
                vs_canonical = float(np.max(np.abs(box - canonical)))
                print(
                    f"BOX_FORCE_SYNTH_LOCAL refine={refine} width={width} "
                    f"max_err={error:.3e} Ha/Bohr vs_canonical={vs_canonical:.3e} "
                    f"({error * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
                )
                assert error <= SYNTH_LOCAL_TOL
                assert vs_canonical <= SYNTH_LOCAL_TOL
        # 同 rank 重复逐位（借用槽命中 ⇒ 同一场）。
        _box_setup(session, bag, rc=4.5, refine=1, width=8)
        first = _box_call(session, angular, 0, strategy="box")
        second = _box_call(session, angular, 0, strategy="box")
        assert first.tobytes() == second.tobytes()
    finally:
        session.clean()


def test_synthetic_nlcc_box_matches_canonical_and_s_convergence() -> None:
    """NLCC box 路径（C.LDA 带芯）：借驻留 vxc_grid FFT，box vs canonical / 参考实测地板。"""
    bag = _bag(PP_C)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    delta = np.array([[0.7, -0.5, 0.4], [-0.6, 0.8, -0.3]])
    session, angular = _synthetic_session(bag, positions, presence=1)
    try:
        _push_field(session, session.push_rho_grid, np.zeros_like(
            _gaussian_field(session, positions, 1.0, 1.0)
        ))
        vxc = _gaussian_field(session, positions + delta, 1.2, 1.0)
        _push_field(session, session.push_vxc_grid, vxc)
        shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        vxc_slab = np.asarray(session.vxc_grid(), dtype=np.float64).reshape(-1)
        grid_c = gather_rows(vxc_slab, density_rows(session))
        coeff_c = np.asarray(fft_grid_to_g(grid_c, shape), dtype=np.complex128).reshape(-1)
        rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
        triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
        reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
        g_cart = (triples @ reciprocal)[: rows.size]
        core = np.asarray(session.core_form_factor(0), dtype=np.complex128)
        reference = calc_force_nlcc(
            positions, g_cart, coeff_c[rows], core, _lattice_volume(session)
        )
        canonical = _box_call(session, angular, 1, strategy="canonical")
        assert np.max(np.abs(canonical - reference)) < 1.0e-12
        for refine in (1, 2):
            _box_setup(session, bag, rc=4.5, refine=refine, width=8)
            box = _box_call(session, angular, 1, strategy="box")
            error = float(np.max(np.abs(box - reference)))
            vs_canonical = float(np.max(np.abs(box - canonical)))
            print(
                f"BOX_FORCE_SYNTH_NLCC refine={refine} max_err={error:.3e} Ha/Bohr "
                f"vs_canonical={vs_canonical:.3e} ({error * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
            )
            assert error <= SYNTH_NLCC_TOL
            assert vs_canonical <= SYNTH_NLCC_TOL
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
        "cutoff": 4.0,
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
    charges = np.asarray(session.charges(), dtype=np.float64)
    from adm.scf.ewald import _select_alpha

    alpha = _select_alpha(
        float(np.sum(charges)), np.sqrt(2.0 * float(session.forces_cutoff_rho_hartree))
    )
    state = {
        "session": session,
        "config": config,
        "prepared": prepared,
        "result": result,
        "bag": bag,
        "angular": angular,
        "species_index": np.asarray(prepared["species_index"], dtype=np.int32),
        "occupations": [np.asarray(item, dtype=np.float64) for item in occ_list],
        "kweights": np.asarray(result["kpoints"]["weights"], dtype=np.float64),
        "alpha": float(alpha),
        "presence": np.array([0], dtype=np.uint8),
    }
    try:
        yield state
    finally:
        session.clean()


def _h2_forces(state: dict, strategy: str) -> np.ndarray:
    session = state["session"]
    status, forces = session.forces(
        state["species_index"],
        [state["angular"]],
        state["presence"],
        state["occupations"],
        state["kweights"],
        state["alpha"],
        strategy=strategy,
    )
    assert status.name == "OK", status
    return np.asarray(forces, dtype=np.float64)


def test_real_h2_box_force_floor_repeat_and_canonical_bitwise(h2_state: dict) -> None:
    """真实 SCF 态：box vs canonical 实测地板 + KB 盒求积 s 收敛 + 缺省 canonical 逐位 + 重复逐位。"""
    session = h2_state["session"]
    bag = h2_state["bag"]
    canonical = _h2_forces(h2_state, "canonical")
    status, default = session.forces(
        h2_state["species_index"], [h2_state["angular"]], h2_state["presence"],
        h2_state["occupations"], h2_state["kweights"], h2_state["alpha"],
    )
    assert status.name == "OK"
    assert np.asarray(default).tobytes() == canonical.tobytes()
    errors: dict[int, float] = {}
    for refine in (1, 2):
        _box_setup(session, bag, rc=4.0, refine=refine, width=8, spherical_orders=(40, 59))
        box = _h2_forces(h2_state, "box")
        error = float(np.max(np.abs(box - canonical)))
        errors[refine] = error
        print(
            f"BOX_FORCE_REAL_H2 refine={refine} max_diff={error:.3e} Ha/Bohr "
            f"({error * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
        )
        assert 0.0 < error <= REAL_BOX_FLOOR
    assert errors[2] < errors[1] / 2.0
    _box_setup(session, bag, rc=4.0, refine=1, width=8, spherical_orders=(40, 59))
    first = _h2_forces(h2_state, "box")
    second = _h2_forces(h2_state, "box")
    assert first.tobytes() == second.tobytes()


def test_real_h2_ewald_component_is_bitwise_unchanged(h2_state: dict) -> None:
    """非 Ewald 项清零后 box 与 canonical 只剩 Ewald 分量，必须逐位一致。"""
    session = h2_state["session"]
    bag = h2_state["bag"]
    context = session._impl._context
    vloc0 = np.asarray(session.vloc_form_factor(0), dtype=np.complex128).copy()
    blocks0 = np.asarray(context.kb_c_block(0), dtype=np.float64).copy()
    try:
        session.push_vloc_form_factor(0, np.zeros_like(vloc0))
        context.push_kb_c_block(0, np.zeros_like(blocks0))
        _box_setup(session, bag, rc=4.0, refine=1, width=8, spherical_orders=(40, 59))
        box = _h2_forces(h2_state, "box")
        canonical = _h2_forces(h2_state, "canonical")
        assert box.tobytes() == canonical.tobytes()
    finally:
        session.push_vloc_form_factor(0, vloc0)
        context.push_kb_c_block(0, blocks0)


def test_real_h2_box_force_fd_anchor(h2_state: dict) -> None:
    """FD 锚：box 力 vs 全局 FD 力（validate_forces_fd；非 box 能量 FD）。"""
    session = h2_state["session"]
    bag = h2_state["bag"]
    _box_setup(session, bag, rc=4.0, refine=1, width=8, spherical_orders=(40, 59))
    box = _h2_forces(h2_state, "box")
    result = validate_forces_fd(
        h2_state["config"],
        components=[(0, 2)],
        scf_kwargs={"smearing_sigma": 0.02, "use_symmetry": False},
    )
    finite_difference = np.asarray(result.finite_difference_force, dtype=np.float64)
    deviation = float(abs(box[0, 2] - finite_difference[0, 2]))
    print(
        f"BOX_FORCE_FD box={box[0, 2]:.6e} fd={finite_difference[0, 2]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr ({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
    )
    assert deviation <= 0.1 / EV_PER_HARTREE_BOHR
    assert result.passed


def test_box_strategy_guards() -> None:
    """box 支守卫：未知 strategy / 无盒 / 无 cache / 无 spectral / positions 变 / 非 Γ。"""
    bag = _bag(PP_H)
    positions = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
    session, angular = _synthetic_session(bag, positions)
    args = (
        np.zeros(2, dtype=np.int32),
        [angular],
        np.array([0], dtype=np.uint8),
        _empty_occ(),
        np.array([1.0]),
        0.8,
    )
    try:
        with pytest.raises(ValueError, match="strategy"):
            session.forces(*args, strategy="bogus")
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.forces(*args, strategy="box")
        session.allocate_boxes(
            np.array([4.5]), eta=15.0, spherical_radial_order=20, spherical_angular_order=23,
            box_margin=0.0,
        )
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.forces(*args, strategy="box")
        init_box_cache(session, [bag])
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.forces(*args, strategy="box")
        init_box_spectral(session, 8)
        set_positions_charges(session, positions + 0.05, np.zeros(2))
        with pytest.raises(RuntimeError, match="positions"):
            session.forces(*args, strategy="box")
    finally:
        session.clean()


def test_box_strategy_rejects_non_gamma() -> None:
    """非 Γ（nk > 1）：阶段 A 守卫显式 ValueError 并指路 canonical。"""
    bag = _bag(PP_H)
    positions = np.array([[4.0, 5.0, 5.0]])
    session = Session()
    try:
        k_cart = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        session.setup((np.eye(3) * 12.0).ravel(), 4.0, k_cart)
        angular = _angular(bag)
        session.allocate_eigensolve(1, 2)
        session.allocate_kb(angular, 1)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            1, [angular], [int(np.asarray(bag["mesh"]["r"]).size)],
            np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 16.0,
        )
        session.push_positions(positions)
        set_positions_charges(session, positions, np.zeros(1))
        fill_forces_staging(session, [bag], np.zeros(1, dtype=np.int32), positions)
        init_pwproj_tables(session, [bag])
        session.allocate_boxes(
            np.array([4.0]), eta=15.0, spherical_radial_order=20, spherical_angular_order=23,
            box_margin=0.0,
        )
        init_box_cache(session, [bag])
        init_box_spectral(session, 8)
        with pytest.raises(ValueError, match="canonical"):
            session.forces(
                np.zeros(1, dtype=np.int32),
                [angular],
                np.array([0], dtype=np.uint8),
                [np.zeros(0), np.zeros(0)],
                np.array([0.5, 0.5]),
                0.8,
                strategy="box",
            )
    finally:
        session.clean()
