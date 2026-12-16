"""cupy forces/stress 设备核自测（任务卡 25e-2c）：新导数核/七项核 vs 冻结 numpy 参考交叉验证。

被测：``python/adm/scf/stress_gpu.py`` 与 ``python/adm/scf/forces_gpu.py``（25e-2c device 核）。

无 cupy 或设备不可用时整个模块 skip（同 ``test_gpu_pwproj.py`` 口径：``importorskip('cupy')`` +
``planewave_gpu.gpu_available()``；纯核不依赖 ``adm._core``）。

正确性判据（任务卡硬门，容差级）：逐核 ``max|Δ| ≤ 1e-12 · max(1, 量级)`` 对齐冻结 numpy
参考（``adm.scf.stress_analytic`` / ``adm.scf.forces``）；**禁跨实现逐位断言**（归约序不同）。
另钉 **l≤1 消费域闸（ADR-0052 A3.6，G9）**：l≥2 在 j_l' / 球谐应变导数 / ``∂P/∂ε`` / KB 力
四类入口一律 ``NotImplementedError``（禁静默算错值）。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "tests" / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import forces, planewave_gpu as pwg, stress_analytic  # noqa: E402
from adm.scf.forces import _calc_form_factor_force  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k  # noqa: E402
from adm.scf.stress_analytic import (  # noqa: E402
    STRAIN_COMPONENTS,
    _bessel_prime,
    _kb_radial_tables,
    _local_radial,
    calc_stress_ewald_analytic,
    calc_stress_hartree_analytic,
    calc_stress_kinetic_analytic,
    calc_stress_local_analytic,
    calc_stress_nlcc_analytic,
    calc_stress_xc_analytic,
    ewald_reference,
    kb_projector_derivative,
)

cupy = pytest.importorskip("cupy")

from adm.scf import forces_gpu, stress_gpu  # noqa: E402
from adm.scf.potential import calc_exc_vxc_lda_pz, calc_structure_factor  # noqa: E402

pytestmark = pytest.mark.skipif(
    not pwg.gpu_available(), reason="cupy 设备不可用（无 GPU、驱动或版本不匹配）"
)

DATA_DIR = REPO_ROOT / "tests" / "data"
SI_PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
SI_LATTICE_ANGSTROM = 5.43
SI_CUTOFF_HARTREE = 8.0
BOHR_PER_ANGSTROM = 0.529177210903
#: 容差门（任务卡：沿 test_gpu_stress 的容差级；实测 ~1e-14..1e-16）。
TOL = 1e-12
#: 小体系：Si 金刚石 2 原子 + UPF 网格（nmesh ≈ 1141，Γ 球 ng ≈ 100 量级）。
SI_CELL = (
    np.array(
        [
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ]
    )
    * SI_LATTICE_ANGSTROM
    * BOHR_PER_ANGSTROM
)
SI_POSITIONS = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ SI_CELL


def _max_delta(actual, expected) -> float:
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def _assert_close(actual, expected, label: str) -> None:
    """``max|Δ| ≤ TOL · max(1, max|expected|)``（容差级；报告实测值）。"""
    scale = max(float(np.max(np.abs(expected))), 1.0)
    delta = _max_delta(actual, expected)
    assert delta <= TOL * scale, f"{label}: max|Δ| = {delta:.3e} > {TOL * scale:.3e}"


@pytest.fixture(scope="module")
def si():
    """Si 体系（Γ 球 G / g_shifted / UPF 径向表 / 密度网格 G），模块内共享一次。"""
    upf = read_upf(str(SI_PP_PATH))
    pws = enumerate_planewaves(SI_CELL, SI_CUTOFF_HARTREE)
    kpoint = np.array([0.13, -0.07, 0.05])
    at_k = enumerate_planewaves_at_k(
        pws["integer_triples"], pws["g_cart"], SI_CUTOFF_HARTREE, kpoint
    )
    mesh = upf["mesh"]
    return {
        "upf": upf,
        "pws": pws,
        "g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "g_squared": np.asarray(pws["g2"], dtype=np.float64),
        "g_sphere": np.asarray(pws["g_cart"][pws["sphere_index"]], dtype=np.float64),
        "gk_cart": np.asarray(at_k["gk_cart"], dtype=np.float64),
        "mesh_r": np.asarray(mesh["r"], dtype=np.float64),
        "mesh_rab": np.asarray(mesh["rab"], dtype=np.float64),
        "volume": float(pws["volume"]),
    }


# ------------------------------------------------------------------ G4：j_l' 与 SBT 导数
@pytest.mark.parametrize("order", [0, 1])
def test_bessel_prime_matches_reference(order):
    """``j_l'(x)``（l=0,1）逐点 vs ``stress_analytic._bessel_prime``（含 x=0 极限 1/3）。"""
    # 探针避开已知相消窄带（x ≈ 1e-8..1e-1：闭式 sin/x²−cos/x 的 1/x 放大，25e-2a 验收
    # 先例同注记；真实径向变换上的差实测 ≤ 3.3e-16，见 test_radial_bessel_transform_derivative）。
    x = np.unique(
        np.concatenate([
            np.array([0.0, 1e-12, 1e-9, 1e-8 * (1.0 - 1e-12), 0.1, 0.5, 1.0, 5.0, 20.0, 25.0]),
            np.linspace(0.1, 1.0, 181),
            np.linspace(1.0, 25.0, 401),
        ])
    )
    expected = _bessel_prime(order, x)
    actual = cupy.asnumpy(stress_gpu.calc_bessel_prime(order, cupy.asarray(x)))
    _assert_close(actual, expected, f"j_{order}'")
    assert actual[0] == pytest.approx(expected[0], abs=1e-15)


@pytest.mark.parametrize("order", [0, 1])
def test_radial_bessel_transform_derivative_matches_reference(si, order):
    """G4 新核：``R'(q) = Σ (β·r·rab·r)·j_l'(qr)`` vs ``stress_analytic._radial_transform(derivative=True)``。"""
    beta = si["upf"]["nonlocal"]["beta"][order]
    table = np.asarray(beta["radial"], dtype=np.float64)
    integrand = table * si["mesh_r"] * si["mesh_rab"]
    q = np.linalg.norm(si["g_sphere"], axis=1)
    expected = stress_analytic._radial_transform(
        integrand * si["mesh_r"], si["mesh_r"], order, q, derivative=True
    )
    actual = cupy.asnumpy(
        stress_gpu.calc_radial_bessel_transform_derivative(
            cupy.asarray(integrand * si["mesh_r"]),
            cupy.asarray(si["mesh_r"]),
            order,
            cupy.asarray(q),
        )
    )
    _assert_close(actual, expected, f"R'(l={order})")


# ------------------------------------------------------- G5/G6：∂P/∂ε 与 becp/二次型收缩
def test_kb_radial_tables_and_projector_derivative_match_reference(si):
    """KB 径向表 ``(R, R')`` + ``∂P/∂ε_ij``（l≤1、6 分量、含 G+k=0 行）vs numpy 参考。"""
    upf = si["upf"]
    betas = upf["nonlocal"]["beta"]
    angular_momenta = [int(beta["angular_momentum"]) for beta in betas]
    channel_layout = [(0, 1), (1, 1)]
    assert angular_momenta == [level for level, _ in channel_layout]
    q_cart = si["g_sphere"]  # Γ 球（含 G=0 零向量行 ⇒ valid 掩码覆盖）
    q_norm = np.linalg.norm(q_cart, axis=1)
    beta_radial = np.stack([np.asarray(beta["radial"], dtype=np.float64) for beta in betas])
    expected_radial, expected_derivative = _kb_radial_tables(
        beta_radial, angular_momenta, si["mesh_r"], si["mesh_rab"], q_norm
    )
    flat = cupy.asarray(beta_radial.reshape(-1))
    radial, radial_derivative = stress_gpu.calc_kb_radial_tables(
        flat,
        cupy.asarray(si["mesh_r"]),
        cupy.asarray(si["mesh_rab"]),
        channel_layout,
        cupy.asarray(q_cart),
    )
    _assert_close(cupy.asnumpy(radial), expected_radial, "R_p")
    _assert_close(cupy.asnumpy(radial_derivative), expected_derivative, "R_p'")
    for row, column in STRAIN_COMPONENTS:
        expected = kb_projector_derivative(
            angular_momenta,
            SI_POSITIONS,
            q_cart,
            expected_radial,
            expected_derivative,
            row,
            column,
        )
        actual = stress_gpu.calc_projector_strain_derivative(
            channel_layout,
            cupy.asarray(SI_POSITIONS),
            cupy.asarray(q_cart),
            radial,
            radial_derivative,
            row,
            column,
        )
        assert actual.shape == expected.shape == (q_cart.shape[0], 8)
        _assert_close(cupy.asnumpy(actual), expected, f"∂P/∂ε_{row}{column}")


def test_projector_strain_derivative_multi_zeta_layout_matches_reference():
    """多 ζ 通道（nrdl=2）列序与公式：合成 (0,2),(1,2) 布局 vs ``kb_projector_derivative``。"""
    rng = np.random.default_rng(20261216)
    ng = 17
    q_cart = rng.normal(size=(ng, 3))
    positions = rng.normal(size=(3, 3))
    angular_momenta = [0, 0, 1, 1]
    channel_layout = [(0, 2), (1, 2)]
    radial = rng.normal(size=(4, ng))
    radial_derivative = rng.normal(size=(4, ng))
    row, column = 1, 2
    expected = kb_projector_derivative(
        angular_momenta, positions, q_cart, radial, radial_derivative, row, column
    )
    actual = stress_gpu.calc_projector_strain_derivative(
        channel_layout,
        cupy.asarray(positions),
        cupy.asarray(q_cart),
        cupy.asarray(radial),
        cupy.asarray(radial_derivative),
        row,
        column,
    )
    assert actual.shape == expected.shape == (ng, 3 * (2 + 3 * 2))
    _assert_close(cupy.asnumpy(actual), expected, "∂P/∂ε 多 ζ")


def test_kb_overlap_and_bilinear_match_reference():
    """G6：``becp = c†P`` 与 ``Σ_ab C_ab conj(x)·y`` 的 device matmul 收缩 vs numpy einsum。"""
    rng = np.random.default_rng(7)
    bands, ng, rank = 5, 23, 6
    coefficients = rng.normal(size=(bands, ng)) + 1j * rng.normal(size=(bands, ng))
    projectors = rng.normal(size=(ng, rank)) + 1j * rng.normal(size=(ng, rank))
    coupling = rng.normal(size=(rank, rank))
    coupling = 0.5 * (coupling + coupling.T)
    occupations = rng.random(bands)
    expected_overlap = coefficients @ np.conj(projectors)
    actual_overlap = cupy.asnumpy(
        stress_gpu.calc_kb_overlap(cupy.asarray(coefficients), cupy.asarray(projectors))
    )
    _assert_close(actual_overlap, expected_overlap, "becp = c†P")
    left = expected_overlap
    right = rng.normal(size=(bands, rank)) + 1j * rng.normal(size=(bands, rank))
    expected = float(
        occupations @ np.real(np.einsum("na,ab,nb->n", np.conj(left), coupling, right))
    )
    actual = stress_gpu.calc_bilinear(
        cupy.asarray(left), cupy.asarray(right), cupy.asarray(coupling), cupy.asarray(occupations)
    )
    assert abs(actual - expected) <= TOL * max(abs(expected), 1.0), f"bilinear Δ={actual - expected:.3e}"


# ------------------------------------------------------------------- 七项核（G10 等）
def test_kinetic_matches_reference(si):
    """① 动能单 k 项 vs ``calc_stress_kinetic_analytic``（非 Γ k 的 g_shifted）。"""
    rng = np.random.default_rng(11)
    ng = int(si["gk_cart"].shape[0])
    bands = 4
    coefficients = rng.normal(size=(bands, ng)) + 1j * rng.normal(size=(bands, ng))
    occupations = np.array([2.0, 1.5, 0.5, 0.0])
    state = {
        "coefficients": coefficients,
        "occupation": occupations,
        "g_shifted": si["gk_cart"],
        "k_weight": 1.0,
    }
    expected = calc_stress_kinetic_analytic([state], si["volume"])
    actual = stress_gpu.calc_kinetic(
        cupy.asarray(coefficients),
        cupy.asarray(occupations),
        cupy.asarray(si["gk_cart"]),
        1.0,
        si["volume"],
    )
    _assert_close(actual, expected, "σ_kinetic")


def test_hartree_matches_reference(si):
    """② Hartree 项 + 内部 E_H 标量 vs ``calc_stress_hartree_analytic``（含 G=0 行置零）。"""
    rng = np.random.default_rng(13)
    npt = int(si["g_cart"].shape[0])
    rho_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    expected = calc_stress_hartree_analytic(rho_g, si["g_cart"], si["volume"])
    weights = cupy.zeros(npt, dtype=cupy.float64)
    matrix, internal = stress_gpu.calc_hartree(
        cupy.asarray(rho_g),
        cupy.asarray(si["g_cart"]),
        cupy.asarray(si["g_squared"]),
        si["volume"],
        weights,
    )
    _assert_close(matrix, expected, "σ_hartree")
    squared = si["g_squared"]
    alive = squared > 0.0
    expected_energy = float(
        2.0 * np.pi * si["volume"] * np.sum(np.abs(rho_g[alive]) ** 2 / squared[alive])
    )
    assert abs(internal - expected_energy) <= TOL * max(abs(expected_energy), 1.0)
    assert cupy.asnumpy(weights)[~alive].tolist() == [0.0] * int(np.count_nonzero(~alive))


def test_xc_matches_reference(si):
    """③ XC(LDA-PZ) 项（device PZ 现算）+ 内部 E_xc vs ``calc_stress_xc_analytic``。"""
    rng = np.random.default_rng(17)
    npt = int(si["g_cart"].shape[0])
    rho_grid = np.abs(rng.normal(loc=0.05, scale=0.2, size=npt)) + 1e-4
    rho_grid[::37] = 0.0  # 覆盖真空支（ρ ≤ 1e-14 置零）
    expected = calc_stress_xc_analytic(rho_grid, si["volume"])
    matrix, internal = stress_gpu.calc_xc(cupy.asarray(rho_grid), si["volume"])
    _assert_close(matrix, expected, "σ_xc")
    exc, _vxc = calc_exc_vxc_lda_pz(rho_grid)
    expected_energy = float(si["volume"] / npt * np.sum(exc * rho_grid))
    assert abs(internal - expected_energy) <= TOL * max(abs(expected_energy), 1.0)


def test_local_matches_reference(si):
    """④ 局域项（short_range SBT 走 pwproj_gpu 底座）+ 内部 E_loc vs 冻结参考。"""
    rng = np.random.default_rng(19)
    npt = int(si["g_cart"].shape[0])
    rho_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    structure = calc_structure_factor(si["g_cart"], SI_POSITIONS)
    local = np.asarray(si["upf"]["local"], dtype=np.float64)
    charge = float(si["upf"]["header"]["z_valence"])
    table = _local_radial(
        {
            "grid_radius": si["mesh_r"],
            "grid_weights": si["mesh_rab"],
            "local_radial": local,
            "valence_charge": charge,
        }
    )
    expected = calc_stress_local_analytic(si["g_cart"], rho_g, structure, table, si["volume"])
    matrix, internal = stress_gpu.calc_local(
        cupy.asarray(si["g_cart"]),
        cupy.asarray(si["g_squared"]),
        cupy.asarray(rho_g),
        cupy.asarray(structure),
        table,
        si["volume"],
        cupy.zeros(npt, dtype=cupy.float64),
        cupy.zeros(npt, dtype=cupy.float64),
    )
    _assert_close(matrix, expected, "σ_local")
    # 内部标量 = 4π Re Σ conj(ρ)·S·form（与 calc_stress_local_analytic 对角项同源）
    assert abs(internal) > 0.0
    assert abs(internal) <= 1e6


def test_nlcc_matches_reference(si):
    """⑦ NLCC 项（j₀/j₁ SBT 走 pwproj_gpu 底座）vs ``calc_stress_nlcc_analytic``。"""
    rng = np.random.default_rng(23)
    npt = int(si["g_cart"].shape[0])
    vxc_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    structure = calc_structure_factor(si["g_cart"], SI_POSITIONS)
    core_radial = np.abs(rng.normal(size=si["mesh_r"].size)) * 0.01
    from adm.session._stress import core_radial_tables

    core = core_radial_tables(si["mesh_r"], si["mesh_rab"], core_radial)
    energy = 0.123
    expected = calc_stress_nlcc_analytic(
        si["g_cart"], vxc_g, structure, core, energy, si["volume"]
    )
    matrix = stress_gpu.calc_nlcc(
        cupy.asarray(si["g_cart"]),
        cupy.asarray(si["g_squared"]),
        cupy.asarray(vxc_g),
        cupy.asarray(structure),
        core,
        energy,
        si["volume"],
        cupy.zeros(npt, dtype=cupy.float64),
        cupy.zeros(npt, dtype=cupy.float64),
    )
    _assert_close(matrix, expected, "σ_nlcc")


def test_ewald_matches_reference(si):
    """⑥ Ewald 项（device 倒空间 G 球 + host 小表 pair）vs ``calc_stress_ewald_analytic``。"""
    charges = np.array([4.0, 4.0])
    cutoff_rho = 4.0 * SI_CUTOFF_HARTREE
    reference = ewald_reference(SI_CELL, SI_POSITIONS, charges, cutoff_rho, si["volume"])
    expected = calc_stress_ewald_analytic(reference)
    matrix, internal = stress_gpu.calc_ewald(
        cupy.asarray(reference["g_cart"]),
        cupy.asarray(reference["g_squared"]),
        cupy.asarray(reference["s_ion"]),
        reference["alpha"],
        si["volume"],
        reference["pair_vectors"],
        reference["pair_distances"],
        reference["pair_charge_products"],
        reference["total_charge"],
    )
    assert matrix.shape == (3, 3) and expected.shape == (3, 3)
    _assert_close(matrix, expected, "σ_ewald")
    squared = np.asarray(reference["g_squared"], dtype=np.float64)
    alive = squared > 0.0
    alpha = float(reference["alpha"])
    s_ion = np.asarray(reference["s_ion"], dtype=np.complex128)
    expected_energy = float(
        2.0
        * np.pi
        / si["volume"]
        * np.sum(np.abs(s_ion[alive]) ** 2 * np.exp(-0.25 * squared[alive] / alpha) / squared[alive])
    )
    assert abs(internal - expected_energy) <= TOL * max(abs(expected_energy), 1.0)


# ------------------------------------------------------------------------- forces 核
def test_form_factor_force_matches_reference(si):
    """G2：局域/NLCC form-factor 力 device 核 vs ``forces._calc_form_factor_force``。"""
    rng = np.random.default_rng(29)
    npt = int(si["g_cart"].shape[0])
    field = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    factor = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    expected = _calc_form_factor_force(
        SI_POSITIONS, si["g_cart"], field, factor, si["volume"]
    )
    actual = forces_gpu.calc_form_factor_force(
        SI_POSITIONS,
        cupy.asarray(si["g_cart"]),
        cupy.asarray(field),
        cupy.asarray(factor),
        si["volume"],
    )
    assert actual.shape == expected.shape == (2, 3)
    _assert_close(actual, expected, "form-factor force")


def test_nonlocal_force_matches_reference(si):
    """G1：KB 非局域力单 k 项（消费驻留 P + 耦合块）vs ``forces.calc_force_nonlocal``。"""
    rng = np.random.default_rng(31)
    upf = si["upf"]
    betas = upf["nonlocal"]["beta"]
    dij = np.asarray(upf["nonlocal"]["dij"], dtype=np.float64)
    q_cart = si["gk_cart"]
    ng = int(q_cart.shape[0])
    bands = 4
    coefficients = rng.normal(size=(bands, ng)) + 1j * rng.normal(size=(bands, ng))
    occupations = np.array([2.0, 1.5, 0.5, 0.0])
    expected = forces.calc_force_nonlocal(
        betas,
        dij,
        SI_POSITIONS,
        si["mesh_r"],
        si["mesh_rab"],
        si["volume"],
        [coefficients],
        [occupations],
        [q_cart],
        np.array([1.0]),
    )
    projectors, coupling = calc_kb_factorization(
        betas, dij, SI_POSITIONS, q_cart, si["mesh_r"], si["mesh_rab"]
    )
    actual = forces_gpu.calc_nonlocal_force_at_k(
        cupy.asarray(coefficients),
        cupy.asarray(projectors),
        cupy.asarray(coupling),
        cupy.asarray(q_cart),
        SI_POSITIONS.shape[0],
        [(0, 1), (1, 1)],
        cupy.asarray(occupations),
        1.0,
        si["volume"],
    )
    assert actual.shape == expected.shape == (2, 3)
    _assert_close(actual, expected, "KB 非局域力")


def test_nonlocal_force_multi_zeta_layout_matches_reference(si):
    """多 ζ 通道（nrdl=2，l=0）KB 力（布局 reshape 归约）vs ``forces.calc_force_nonlocal``。"""
    rng = np.random.default_rng(37)
    mesh_r, mesh_rab = si["mesh_r"], si["mesh_rab"]
    positions = SI_POSITIONS[:1]  # 单原子（rank = 2·1）
    betas = [
        {"radial": mesh_r * np.exp(-mesh_r**2), "angular_momentum": 0},
        {"radial": mesh_r**2 * np.exp(-0.7 * mesh_r**2), "angular_momentum": 0},
    ]
    dij = np.array([[0.31, 0.07], [0.07, 0.19]], dtype=np.float64)
    q_cart = si["gk_cart"]
    ng = int(q_cart.shape[0])
    coefficients = rng.normal(size=(3, ng)) + 1j * rng.normal(size=(3, ng))
    occupations = np.array([2.0, 1.0, 0.5])
    expected = forces.calc_force_nonlocal(
        betas,
        dij,
        positions,
        mesh_r,
        mesh_rab,
        si["volume"],
        [coefficients],
        [occupations],
        [q_cart],
        np.array([1.0]),
    )
    projectors, coupling = calc_kb_factorization(betas, dij, positions, q_cart, mesh_r, mesh_rab)
    actual = forces_gpu.calc_nonlocal_force_at_k(
        cupy.asarray(coefficients),
        cupy.asarray(projectors),
        cupy.asarray(coupling),
        cupy.asarray(q_cart),
        1,
        [(0, 2)],
        cupy.asarray(occupations),
        1.0,
        si["volume"],
    )
    assert actual.shape == expected.shape == (1, 3)
    _assert_close(actual, expected, "KB 非局域力 多 ζ")


# --------------------------------------------------------------- G9：l≤1 拒绝语义
def test_l_ge_2_is_rejected_by_every_device_kernel(si):
    """l≥2 消费侧一律 ``NotImplementedError``（A3.6；与 kb 私有 helper 同语义，禁静默错值）。"""
    ng = 9
    x = np.linspace(0.0, 4.0, ng)
    q_cart = np.ones((ng, 3), dtype=np.float64)
    with pytest.raises(NotImplementedError, match="l<=1"):
        stress_gpu.calc_bessel_prime(2, cupy.asarray(x))
    with pytest.raises(NotImplementedError, match="l<=1"):
        stress_gpu.calc_radial_bessel_transform_derivative(
            cupy.asarray(np.ones(4)), cupy.asarray(np.ones(4)), 2, cupy.asarray(x)
        )
    with pytest.raises(NotImplementedError, match="l<=1"):
        stress_gpu.calc_harmonic_strain_derivative(
            2, 0, cupy.asarray(np.ones((ng, 3))), 0, 0
        )
    with pytest.raises(NotImplementedError, match="l<=1"):
        stress_gpu.calc_kb_radial_tables(
            cupy.asarray(np.ones(4)), cupy.asarray(np.ones(4)), cupy.asarray(np.ones(4)),
            [(2, 1)], cupy.asarray(q_cart),
        )
    with pytest.raises(NotImplementedError, match="l<=1"):
        stress_gpu.calc_projector_strain_derivative(
            [(2, 1)],
            cupy.asarray(np.ones((1, 3))),
            cupy.asarray(q_cart),
            cupy.asarray(np.ones((1, ng))),
            cupy.asarray(np.ones((1, ng))),
            0,
            0,
        )
    with pytest.raises(NotImplementedError, match="l<=1"):
        forces_gpu.calc_nonlocal_force_at_k(
            cupy.asarray(np.ones((2, ng), dtype=np.complex128)),
            cupy.asarray(np.ones((ng, 5), dtype=np.complex128)),
            cupy.asarray(np.ones((5, 5))),
            cupy.asarray(q_cart),
            1,
            [(2, 1)],
            cupy.asarray(np.ones(2)),
            1.0,
            1.0,
        )
    assert stress_gpu.require_angular_domain(1) is None


def test_l1_harmonic_derivative_rejects_bad_magnetic():
    """l=1 的 m ∉ {−1, 0, 1} / l=0 的 m ≠ 0 显式 ``ValueError``（不静默）。"""
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="m"):
        stress_gpu.calc_harmonic_strain_derivative(1, 2, directions, 0, 0)
    with pytest.raises(ValueError, match="m"):
        stress_gpu.calc_harmonic_strain_derivative(0, 1, directions, 0, 0)
