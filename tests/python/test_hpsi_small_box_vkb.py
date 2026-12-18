"""小盒 vkb 注入（ADR-0058 D1 Layer 4a，wave-18/A3）验收：``hpsi_kb_blocks`` 注入缝 + 小盒投影路径。

覆盖三块：

1. **注入缝 ``becp_input``**：``None``（默认）走原流程逐位不变（与全矩阵核 :func:`hpsi_kb` 同结果）；
   注入 ``P†ψ`` 与默认路径逐位相同；形状护栏；一维单带入参。
2. **数值等价（两条参考，二者差的是离散化而不是实现，实测见下）**：

   - **网格一致参考**（卡面容差 **1e-10**）：把同一个小盒采样 ``β(r)Y_lm(r̂)`` 盒外补零后做一次
     FFT 回 G 得 ``P_grid``（离散 FT 恒等式），再走 ``hpsi_kb_blocks(..., becp_input=None)``。
     两条路径是同一个离散和的两种求和序 ⇒ 实测相对差 ~6e-16，探针能把注入缝、KB 列序、``ΔV``、
     实球谐与共轭约定的任何错误钉死。
   - **倒空间生产参考**（``calc_kb_factorization`` 的 P，径向表球贝塞尔变换）：与网格一致参考差的是
     **实空间取样混叠**（``β̃`` 在网格响应 ``2π/dx ≈ 19.4 Bohr⁻¹`` 处的尾巴，实测的 Si 赝势
     ``β̃_l=1(15)≈2.4e-4``、``β̃_l=1(19.4)≈3.7e-5``，相对 ``β̃_l=1(4.5)≈0.30``）。实测
     Ecut=20 Ry 相对差 ~2.1e-4、``Ecut 加倍``（40 Ha）降到 ~7.9e-5（断言随网格加密下降，证明差因是混叠）。

   **容差结论（重要，后人改用例前先读）**：卡面「小盒路径与倒空间路径逐位一致（容差 1e-10）」在
   **真实 Si 赝势 + Ecut=20 Ry** 下不可达——1e-10 量级只在 A2 的合成高斯投影子（实空间/倒空间表示
   都被网格充分解析）才成立（见 ``tests/python/test_atom_box.py`` 模块文档的容差口径）。小盒法用
   实空间格点取样 β，其混叠误差 ~1e-4 是方法本身的性质，不是实现 bug。故本文件把 1e-10 断言打在
   **网格一致参考**上，生产参考按实测混叠量级断言（< 5e-4，且网格加密后单调下降）。
3. **8 原子 Si 金刚石胞（a = 10.68 Bohr，Ecut=20 Ry）端到端 Γ-only SCF**：
   - 小盒路径 vs 网格一致倒空间路径：dE、max|Δε| < 1e-8（卡面容差，实测 ~3e-9 / ~9e-10）；
   - 小盒路径 vs 生产倒空间路径：dE ~1.2e-5 Ha、max|Δε| ~9e-6 Ha（混叠量级）；
   - 自写 SCF 循环的倒空间路径复现 :func:`run_scf` 参考（验证循环本身不失真）。

**阶段 A 边界**：正交胞 + Γ 点 + 串行 threads 轨（同 :mod:`adm.scf.atom_box`）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

# 真会话夹具（小盒几何的网格行序/FFT 驻留面）要 C++ 扩展 adm._core：未构建时整模块 skip，
# 不在纯 Python job 里报收集期/夹具期错误（同 test_bindings_kb_from_pwproj.py 口径）。
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    calc_ewald_energy,
    calc_exc_vxc_lda_pz,
    calc_kb_factorization,
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_rho_from_wfc,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
    davidson,
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
    mix_rho,
    run_scf,
)
from adm.scf.atom_box import (  # noqa: E402
    build_atom_boxes,
    calc_beta_values,
    hpsi_with_small_box_vkb,
)
from adm.scf.hamiltonian import (  # noqa: E402
    hpsi_kb,
    hpsi_kb_blocks,
    hpsi_kinetic,
    hpsi_potential,
)
from adm.session import Session, init_pwproj_tables  # noqa: E402
from adm.session._pwproj import session_mapping  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
CUTOFF_HARTREE = 10.0  # 20 Ryd
RC_ANGSTROM = 1.8  # 小盒截断半径（Si 赝核半径 0.95 Å 的 ~1.9 倍）
EXACT_TOL = 1e-10
ALIASING_REL_TOL = 5e-4  # 生产倒空间参考的混叠量级（实测 2.1e-4）
DIAMOND_A_BOHR = 10.68
DIAMOND_NBAND = 16  # 8 Si × 4 价电子 / 2
DIAMOND_SCF_TOL = 1e-10
DIAMOND_SCF_MAX_ITER = 120


# --------------------------------------------------------------------------- 公用夹具 / 工具


def _silicon_setup(upf, positions, cell, cutoff, nband):
    """真 Session（threads 轨）+ 平面波球 + 小盒几何 + 倒空间投影子（复用既有 pwproj/mapping/Dij）。"""
    natom = int(np.size(positions, axis=0))
    species = np.zeros(natom, dtype=np.int32)
    session = Session()
    session.setup(np.asarray(cell, dtype=np.float64).ravel(), cutoff, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.array([0, 1], dtype=np.int32), natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom, [np.array([0, 1], dtype=np.int32)],
        [int(np.asarray(upf["mesh"]["r"]).size)],
        np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8),
        species, 4.0 * cutoff,
    )
    session.push_positions(np.asarray(positions, dtype=np.float64))
    init_pwproj_tables(session, [upf])
    basis = enumerate_planewaves(np.asarray(cell, dtype=np.float64), cutoff)
    shape = tuple(int(value) for value in basis["grid_shape"])
    lengths = tuple(float(cell[axis, axis]) for axis in range(3))
    spacing = tuple(lengths[axis] / shape[axis] for axis in range(3))
    boxes = build_atom_boxes(
        np.asarray(positions, dtype=np.float64),
        np.full(natom, RC_ANGSTROM * BOHR_PER_ANGSTROM), species, shape, spacing, lengths,
    )
    gk = basis["g_cart"][basis["sphere_index"]]
    projectors, coupling = calc_kb_factorization(
        upf["nonlocal"]["beta"], upf["nonlocal"]["dij"], positions, gk,
        upf["mesh"]["r"], upf["mesh"]["rab"],
    )
    return SimpleNamespace(
        session=session, basis=basis, boxes=boxes, species=species, positions=positions,
        projectors=projectors, coupling=coupling, mapping=session_mapping(session), shape=shape,
        rank=int(projectors.shape[1]),
    )


def _grid_projectors(case, values):
    """小盒采样值的离散 FT 投影子（KB 列序）：``P[:, j] = Ω·fft_grid_to_g(βY_j 全网格)[G]``。

    与 :func:`adm.scf.atom_box.hpsi_with_small_box_vkb` 用**同一份**盒格点采样值（盒外补零），
    故它是把同一离散化搬到 G 空间的对照参考（两路径差只剩求和序）。
    """
    basis = case.basis
    sphere = basis["sphere_index"]
    order = {int(box.atom_index): index for index, box in enumerate(case.boxes)}
    grid = np.zeros(basis["npt"], dtype=np.float64)
    columns = np.zeros((basis["ng"], case.rank), dtype=np.complex128)
    for column in range(case.rank):
        _ityp, atom, angular, radial, magnetic = case.mapping.tuple_of(column)
        index = order[int(atom)]
        grid[:] = 0.0
        grid[case.boxes[index].grid_indices] = values[angular][index][
            int(radial) * (2 * int(angular) + 1) + int(magnetic) + int(angular)
        ]
        columns[:, column] = float(basis["volume"]) * fft_grid_to_g(grid, case.shape)[sphere]
    return columns


def _kb_term(case, projectors):
    """``hpsi_kb_blocks`` 闭包（单物种单块 = 全矩阵；``offsets = [0, rank]``）。"""
    volume = float(case.basis["volume"])
    blocks, offsets = [case.coupling], [0, case.rank]
    return lambda coefficients: hpsi_kb_blocks(
        coefficients, projectors, blocks, offsets, volume
    )


def _box_term(case, projectors):
    """``hpsi_with_small_box_vkb`` 闭包（同一 P 与同一块，只把 becp 换成小盒投影边）。"""
    volume = float(case.basis["volume"])
    blocks, offsets = [case.coupling], [0, case.rank]
    return lambda coefficients: hpsi_with_small_box_vkb(
        coefficients, case.boxes, case.species, projectors, blocks, offsets, volume, case.session
    )


def _random_bands(ng, nband=2, seed=7):
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(nband, ng)) + 1j * generator.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def si_upf():
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def si_atom(si_upf):
    """单原子 Si（12 Bohr 立方胞，Ecut=20 Ry）：小盒 + 两条参考投影子 + 随机波函数。"""
    length = 12.0
    cell = np.eye(3) * length
    positions = np.array([[0.5 * length] * 3])
    case = _silicon_setup(si_upf, positions, cell, CUTOFF_HARTREE, nband=4)
    try:
        values = calc_beta_values(case.session, case.boxes, case.species, [0, 1])
        case.values = values
        case.projectors_grid = _grid_projectors(case, values)
        case.wavefunctions = _random_bands(case.basis["ng"])
        yield case
    finally:
        case.session.clean()


# --------------------------------------------------------------------------- 1. 注入缝


def test_becp_input_none_keeps_original_flow(si_atom):
    """``becp_input=None`` 走原流程逐位不变；注入 ``P†ψ`` 与默认路径、全矩阵核 ``hpsi_kb`` 同结果。"""
    wavefunctions = si_atom.wavefunctions
    volume = float(si_atom.basis["volume"])
    blocks, offsets = [si_atom.coupling], [0, si_atom.rank]
    default = hpsi_kb_blocks(wavefunctions, si_atom.projectors, blocks, offsets, volume)
    full_matrix = hpsi_kb(wavefunctions, si_atom.projectors, si_atom.coupling, volume)
    np.testing.assert_allclose(default, full_matrix, rtol=0, atol=1e-13)
    overlaps = wavefunctions @ si_atom.projectors.conj()
    injected = hpsi_kb_blocks(
        wavefunctions, si_atom.projectors, blocks, offsets, volume, becp_input=overlaps
    )
    np.testing.assert_allclose(injected, default, rtol=0, atol=1e-14)


def test_becp_input_accepts_single_band_vector(si_atom):
    """一维单带入参 + 一维 ``becp``（``(rank,)``）等价于批量路径的第一行。"""
    wavefunctions = si_atom.wavefunctions
    volume = float(si_atom.basis["volume"])
    blocks, offsets = [si_atom.coupling], [0, si_atom.rank]
    overlaps = wavefunctions @ si_atom.projectors.conj()
    batched = hpsi_kb_blocks(
        wavefunctions[:1], si_atom.projectors, blocks, offsets, volume, becp_input=overlaps[:1]
    )
    single = hpsi_kb_blocks(
        wavefunctions[0], si_atom.projectors, blocks, offsets, volume,
        becp_input=overlaps[0],
    )
    assert single.shape == wavefunctions.shape[1:]
    np.testing.assert_allclose(single, batched[0], rtol=0, atol=1e-14)


def test_becp_input_shape_guard(si_atom):
    """``becp_input`` 形状不符立即 ``ValueError``（禁静默广播/截断）。"""
    wavefunctions = si_atom.wavefunctions
    volume = float(si_atom.basis["volume"])
    blocks, offsets = [si_atom.coupling], [0, si_atom.rank]
    with pytest.raises(ValueError):
        hpsi_kb_blocks(
            wavefunctions, si_atom.projectors, blocks, offsets, volume,
            becp_input=np.zeros((wavefunctions.shape[0], si_atom.rank - 1)),
        )
    with pytest.raises(ValueError):
        hpsi_kb_blocks(
            wavefunctions, si_atom.projectors, blocks, offsets, volume,
            becp_input=np.zeros((wavefunctions.shape[0] + 1, si_atom.rank)),
        )


# --------------------------------------------------------------------------- 2. 数值等价性


def test_small_box_hpsi_matches_grid_reference(si_atom):
    """小盒路径 vs 网格一致倒空间参考（容差 1e-10）：注入缝 / KB 列序 / ΔV / Y_lm / 共轭全一致。"""
    wavefunctions = si_atom.wavefunctions
    small_box = _box_term(si_atom, si_atom.projectors_grid)(wavefunctions)
    reciprocal = _kb_term(si_atom, si_atom.projectors_grid)(wavefunctions)
    scale = float(np.max(np.abs(reciprocal)))
    assert np.max(np.abs(small_box - reciprocal)) < EXACT_TOL * scale


def test_small_box_hpsi_matches_production_reciprocal(si_atom):
    """小盒路径 vs 生产倒空间参考：差的是实空间取样混叠（Ecut=20 Ry 实测相对 ~2.1e-4）。"""
    wavefunctions = si_atom.wavefunctions
    small_box = _box_term(si_atom, si_atom.projectors)(wavefunctions)
    reciprocal = _kb_term(si_atom, si_atom.projectors)(wavefunctions)
    relative = np.linalg.norm(small_box - reciprocal) / np.linalg.norm(reciprocal)
    assert 0.0 < relative < ALIASING_REL_TOL


def test_small_box_aliasing_shrinks_with_finer_grid(si_upf):
    """混叠随网格加密单调下降（证明差因是取样混叠，不是实现偏差）：Ecut 20 Ry → 40 Ha。"""
    length = 10.68
    cell = np.eye(3) * length
    positions = np.array([[0.5 * length] * 3])
    relative = []
    for cutoff in (10.0, 20.0):
        case = _silicon_setup(si_upf, positions, cell, cutoff, nband=4)
        try:
            wavefunctions = _random_bands(case.basis["ng"])
            small_box = _box_term(case, case.projectors)(wavefunctions)
            reciprocal = _kb_term(case, case.projectors)(wavefunctions)
            relative.append(
                float(np.linalg.norm(small_box - reciprocal) / np.linalg.norm(reciprocal))
            )
        finally:
            case.session.clean()
    assert relative[1] < relative[0] < ALIASING_REL_TOL


def test_nonlocal_energy_matches_reciprocal(si_atom):
    """``E_nl = (1/Ω) Σ f becp† D becp``：网格一致参考 1e-10；生产参考按混叠量级。"""
    wavefunctions = si_atom.wavefunctions
    volume = float(si_atom.basis["volume"])
    occupation = np.array([2.0, 2.0])

    def energy_from_becp(projectors):
        overlaps = wavefunctions @ projectors.conj()
        return float(
            np.sum(occupation * np.real(
                np.einsum("nr,rs,ns->n", overlaps.conj(), si_atom.coupling, overlaps)
            )) / volume
        )

    def energy_from_hpsi(projectors):
        applied = _box_term(si_atom, projectors)(wavefunctions)
        return float(np.sum(
            occupation * np.real(np.sum(wavefunctions.conj() * applied, axis=1))
        ))

    exact = energy_from_becp(si_atom.projectors_grid)
    applied_exact = energy_from_hpsi(si_atom.projectors_grid)
    production = energy_from_becp(si_atom.projectors)
    applied_production = energy_from_hpsi(si_atom.projectors)
    assert abs(applied_exact - exact) < EXACT_TOL * abs(exact)
    assert abs(applied_production - production) < ALIASING_REL_TOL * abs(production)
    assert abs(production - exact) < ALIASING_REL_TOL * abs(exact)


def test_small_box_vkb_single_band_is_squeezed(si_atom):
    """一维单带入参 → 输出少一维（与 ``hpsi_potential`` / ``atom_box_apply`` 同口径）。"""
    wavefunctions = si_atom.wavefunctions
    terms = _box_term(si_atom, si_atom.projectors_grid)
    batched = terms(wavefunctions)
    single = terms(wavefunctions[0])
    assert single.shape == wavefunctions.shape[1:]
    np.testing.assert_allclose(single, batched[0], rtol=0, atol=1e-14)


def test_small_box_vkb_rejects_mismatched_projectors(si_atom):
    """投影子列数与 mapping 的 KB 秩不符立即 ``ValueError``（禁静默错配列序）。"""
    volume = float(si_atom.basis["volume"])
    with pytest.raises(ValueError):
        hpsi_with_small_box_vkb(
            si_atom.wavefunctions, si_atom.boxes, si_atom.species,
            si_atom.projectors[:, :-1], [si_atom.coupling], [0, si_atom.rank],
            volume, si_atom.session,
        )


# --------------------------------------------------------------------------- 3. 8 原子 Si 端到端 SCF


def _run_scf_loop(case, upf, kb_term):
    """Γ-only 定点 SCF（固定占据 f=2/band）：只换 KB 项，势/密度/能量全走 ``adm.scf`` 公开原语。"""
    basis = case.basis
    shape, npt = case.shape, basis["npt"]
    sphere, volume = basis["sphere_index"], float(basis["volume"])
    kinetic = basis["kinetic"][sphere]
    mesh = upf["mesh"]
    z_valence = float(upf["header"]["z_valence"])
    g_norm = np.sqrt(basis["g2"])
    structure = calc_structure_factor(basis["g_cart"], case.positions)
    vloc_g = calc_vloc(
        basis["g_cart"], structure, mesh["r"], mesh["rab"], upf["local"], volume, z_valence
    )
    rho = fft_g_to_grid(
        calc_rho_from_atomic(
            g_norm, structure, mesh["r"], mesh["rab"], upf["rhoatom"], volume
        ), shape,
    ).real
    rho_core = fft_g_to_grid(
        calc_rho_from_core(g_norm, structure, mesh["r"], mesh["rab"], upf["nlcc"], volume), shape
    ).real
    ewald = calc_ewald_energy(
        basis["cell"], case.positions, np.full(len(case.positions), z_valence),
        4.0 * CUTOFF_HARTREE,
    )
    occupation = np.full(DIAMOND_NBAND, 2.0)
    n_electrons = z_valence * len(case.positions)
    guess, history = None, []
    for iteration in range(1, DIAMOND_SCF_MAX_ITER + 1):
        rho_g = fft_grid_to_g(rho, shape)
        vh_g = calc_vhartree(rho_g, basis["g2"])
        exc, vxc = calc_exc_vxc_lda_pz(rho + rho_core)
        potential_g = vh_g + vloc_g + fft_grid_to_g(vxc, shape)

        def apply_h(coefficients):
            applied = np.asarray(hpsi_kinetic(coefficients, kinetic), dtype=np.complex128)
            applied += hpsi_potential(coefficients, potential_g, sphere, shape)
            applied += kb_term(coefficients)
            return applied

        if guess is None:
            order = np.argsort(kinetic, kind="stable")[:DIAMOND_NBAND]
            guess = np.zeros((DIAMOND_NBAND, basis["ng"]), dtype=np.complex128)
            guess[np.arange(DIAMOND_NBAND), order] = 1.0
        evals, psi, _, _, _ = davidson(
            apply_h, guess, DIAMOND_NBAND, kinetic, max_subspace=basis["ng"]
        )
        guess = psi
        full = np.zeros((DIAMOND_NBAND, npt), dtype=np.complex128)
        full[:, sphere] = psi
        rho_new = calc_rho_from_wfc(full, occupation, volume, shape)
        e_kin = float(occupation @ (np.abs(psi) ** 2 @ kinetic))
        e_nl = float(np.sum(
            occupation * np.real(np.sum(psi.conj() * kb_term(psi), axis=1))
        ))
        energy = (
            e_kin
            + float(volume * np.real(np.vdot(rho_g, vloc_g)))
            + float(0.5 * volume * np.real(np.vdot(rho_g, vh_g)))
            + float(volume / npt * np.sum((rho + rho_core) * exc))
            + e_nl
            + ewald
        )
        difference = rho_new - rho
        drho = float(np.sqrt(volume / npt * np.sum(difference**2)) / n_electrons)
        mixed = mix_rho(rho_new, rho, history, method="pulay", alpha=0.4)
        history = (history + [(rho_new, difference)])[-8:]
        rho = np.real(mixed)
        if drho < DIAMOND_SCF_TOL:
            break
    return {"energy": energy, "evals": evals, "drho": drho, "iterations": iteration}


@pytest.fixture(scope="module")
def diamond(si_upf):
    """8 原子 Si 金刚石常规胞（a = 10.68 Bohr，正交胞 ⇒ 阶段 A 小盒可用）+ 两条参考投影子。"""
    cell = np.eye(3) * DIAMOND_A_BOHR
    fractional = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
         [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]]
    )
    case = _silicon_setup(si_upf, fractional * DIAMOND_A_BOHR, cell, CUTOFF_HARTREE,
                          DIAMOND_NBAND)
    try:
        values = calc_beta_values(case.session, case.boxes, case.species, [0, 1])
        case.projectors_grid = _grid_projectors(case, values)
        yield SimpleNamespace(case=case, upf=si_upf)
    finally:
        case.session.clean()


@pytest.fixture(scope="module")
def diamond_scf(diamond):
    """四次端到端 SCF：{生产倒空间, 小盒} × {生产投影子, 网格一致投影子}。"""
    case = diamond.case
    terms = {
        "reciprocal_production": _kb_term(case, case.projectors),
        "small_box_production": _box_term(case, case.projectors),
        "reciprocal_grid": _kb_term(case, case.projectors_grid),
        "small_box_grid": _box_term(case, case.projectors_grid),
    }
    return {
        name: _run_scf_loop(case, diamond.upf, kb_term) for name, kb_term in terms.items()
    }


@pytest.fixture(scope="module")
def diamond_reference(diamond):
    """``run_scf`` 参考驱动（同一体系、紧收敛）：验证上面自写循环不失真。"""
    cell_angstrom = np.eye(3) * (DIAMOND_A_BOHR / BOHR_PER_ANGSTROM)
    fractional = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
         [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]]
    )
    data = {
        "cell": cell_angstrom,
        "atoms": {"symbols": ["Si"] * 8, "positions": fractional.tolist(), "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF_HARTREE,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    return run_scf(data, max_iter=300, tol_drho=1e-10, tol_energy=1e-10)


@pytest.mark.slow
def test_diamond_scf_small_box_matches_grid_reference(diamond_scf):
    """端到端 SCF：小盒路径 vs 网格一致倒空间路径（容差 1e-8，卡面口径）。"""
    small_box = diamond_scf["small_box_grid"]
    reciprocal = diamond_scf["reciprocal_grid"]
    assert small_box["drho"] < DIAMOND_SCF_TOL and reciprocal["drho"] < DIAMOND_SCF_TOL
    assert abs(small_box["energy"] - reciprocal["energy"]) < 1e-8
    assert np.max(np.abs(small_box["evals"] - reciprocal["evals"])) < 1e-8


@pytest.mark.slow
def test_diamond_scf_small_box_vs_reciprocal_production(diamond_scf):
    """端到端 SCF：小盒路径 vs 生产倒空间路径——差在取样混叠（实测 dE 1.2e-5、Δε 9e-6 Ha）。"""
    small_box = diamond_scf["small_box_production"]
    reciprocal = diamond_scf["reciprocal_production"]
    assert small_box["drho"] < DIAMOND_SCF_TOL and reciprocal["drho"] < DIAMOND_SCF_TOL
    assert abs(small_box["energy"] - reciprocal["energy"]) < 1e-4
    assert np.max(np.abs(small_box["evals"] - reciprocal["evals"])) < 1e-4


@pytest.mark.slow
def test_diamond_scf_loop_reproduces_run_scf(diamond_scf, diamond_reference):
    """自写 SCF 循环（倒空间路径）复现 ``run_scf`` 参考驱动：E 与 ε_nk 同值（灵敏度锚点）。"""
    loop = diamond_scf["reciprocal_production"]
    assert diamond_reference["converged"]
    assert abs(loop["energy"] - diamond_reference["energy"]) < 1e-8
    assert np.max(np.abs(loop["evals"] - diamond_reference["evals"])) < 1e-8
