"""GPU 矩阵自由 ``hpsi`` 自测：三项分别与稠密哈密顿量对齐（任务卡 wave-2/21）。

被测：``python/adm/scf/hamiltonian_gpu.py``（矩阵自由 ``hpsi`` = 动能对角 + 势 FFT 实空间乘 +
KB GEMV；``calc_kb_factorization`` 给出 KB 的 ``P·C·P†`` 分解）。

无 cupy 或设备/cuFFT 不可用时整个模块 skip（**abk-py 环境没有 cupy**，故常规套件里这些用例
全部跳过，不影响 numpy 基线）。

正确性判据（任务卡硬门）：``hpsi(ψ) == 稠密 H@ψ``，相对 ~1e-10——容差吸收的是 FFT 舍入与
GEMV 的结合律差异，**不是**逐位相等。**分项验**（仅动能 / 仅势 / 仅 KB 各对上稠密对应项）是关键：
三项混在一起时任何一项的错都能被其他项掩盖部分；分项过了才说明 scatter/抗混叠/k 相位/KB 相位
逐项正确。稠密参照物是 ``run_scf._calc_hamiltonian`` 与 ``kb.calc_kb_operator``（**不改它们**）。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import hamiltonian_gpu as hg  # noqa: E402
from adm.scf.density import calc_rho_from_atomic  # noqa: E402
from adm.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from adm.scf.kb import calc_kb_operator  # noqa: E402
from adm.scf.kpoints import enumerate_kpoints  # noqa: E402
from adm.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from adm.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from adm.scf.run_scf import _calc_hamiltonian, _calc_potential_matrix  # noqa: E402

cupy = pytest.importorskip("cupy")

from adm.scf import planewave_gpu as pwg  # noqa: E402

pytestmark = pytest.mark.skipif(
    not pwg.gpu_available(), reason="cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）"
)

#: 与 numpy 基线同一套 Si 参考体系（`tests/python/test_scf.py` 的 Γ 基准）。
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0
#: 硬门：相对 ~1e-10（实测 ~1e-15，见 docs/design/python-scf-flow.md 的 GPU hpsi 段）。
TOL = 1e-10
#: 批量能带数（单带 + 批量都要覆盖）。
NBANDS = 8


def _diamond_cell(length_angstrom):
    """金刚石 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def _potential_g(pws, pseudopotential, positions):
    """一步 SCF 里的总势 ``V(G) = v_h + v_xc + v_loc``（原子赝密度做试探密度，无需 SCF 迭代）。

    自洽与否不影响本卡的正确性判据：被测的是"给定 `potential_g` 时算符作用是否等于稠密
    ``V(G_i−G_j)@ψ``"，与势是怎么来的无关；用真实量级的势（含 −Z/r 长尾与 G=0 项）才检验得到
    小 G 分量与抗混叠。
    """
    grid_shape = tuple(pws["grid_shape"])
    mesh = pseudopotential["mesh"]
    volume = pws["volume"]
    structure_factor = calc_structure_factor(pws["g_cart"], positions)
    z_valence = float(pseudopotential["header"]["z_valence"])
    vloc_g = calc_vloc(
        pws["g_cart"],
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        z_valence,
    )
    rho_g = calc_rho_from_atomic(
        np.linalg.norm(pws["g_cart"], axis=1),
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["rhoatom"],
        volume,
    )
    rho_grid = np.real(fft_g_to_grid(rho_g, grid_shape))
    vh_g = calc_vhartree(rho_g, pws["g2"])
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_grid)
    return vh_g + fft_grid_to_g(vxc_grid, grid_shape) + vloc_g


@pytest.fixture(scope="module")
def si_case():
    """Si 金刚石：Γ 与一个 k≠0（2×2×2 的第 0、1 个 k）的基 + 稠密 H + KB 分解。"""
    cell = _diamond_cell(LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    pseudopotential = read_upf(PP_PATH)
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    # 金刚石的两个原子在分数坐标 (0,0,0) 与 (0.25,0.25,0.25)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    potential_g = _potential_g(pws, pseudopotential, positions)

    # 2×2×2 MP 网格：第 0 个 k 就不是 Γ（保证 k≠0 的球与 Γ 球不同），另单列 Γ 作对照。
    kpoints = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    k_vectors = [np.zeros(3), kpoints["k_cart"][0]]
    cases = []
    for k_vector in k_vectors:
        basis = enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], CUTOFF_HARTREE, k_vector
        )
        dense_kb = calc_kb_operator(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
            volume,
        )
        projectors, coupling = hg.calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
        )
        cases.append(
            {
                "kpoint": k_vector,
                "basis": basis,
                "dense_kb": dense_kb,
                "projectors": projectors,
                "coupling": coupling,
                "dense_h": _calc_hamiltonian(basis, dense_kb, potential_g, grid_shape),
            }
        )
    return {
        "pws": pws,
        "positions": positions,
        "grid_shape": grid_shape,
        "volume": volume,
        "potential_g": potential_g,
        "cases": cases,
    }


def _coeff(ng, seed):
    """球内系数 (NBANDS, ng)：固定种子的复高斯（两种实现吃同一份输入）。"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(NBANDS, ng)) + 1j * rng.normal(size=(NBANDS, ng))


def _relative_error(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))) / float(
        np.max(np.abs(np.asarray(expected)))
    )


# --------------------------------------------------------------------------- 分项验


def test_hpsi_kinetic_matches_dense_diagonal(si_case):
    """仅动能：``diag(kinetic)@ψ``（G 表象对角乘，无 FFT，应与稠密逐点相同）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250611)
    applied = cupy.asnumpy(hg.hpsi_kinetic(cupy.asarray(coefficients), basis["kinetic"]))
    assert applied.shape == coefficients.shape
    expected = coefficients * basis["kinetic"][None, :]
    assert _relative_error(applied, expected) < 1e-14


def test_hpsi_potential_matches_dense_potential_matrix(si_case):
    """仅势：FFT 实空间乘 == 稠密 ``V(G_i−G_j)@ψ``（padded 网格抗混叠的关键验证）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    grid_shape = si_case["grid_shape"]
    coefficients = _coeff(basis["ng"], 20250612)
    applied = cupy.asnumpy(
        hg.hpsi_potential(
            cupy.asarray(coefficients), si_case["potential_g"], basis["sphere_index"], grid_shape
        )
    )
    dense_matrix = _calc_potential_matrix(
        si_case["potential_g"], basis["sphere_triples"], grid_shape
    )
    assert _relative_error(applied, coefficients @ dense_matrix.T) < TOL
    # 稠密矩阵本身厄米（势是实场），FFT 路径应继承该性质
    assert np.max(np.abs(dense_matrix - dense_matrix.conj().T)) < TOL * np.max(np.abs(dense_matrix))


def test_kb_factorization_matches_dense_kb_operator(si_case):
    """``P·C·P†/volume`` == ``kb.calc_kb_operator``（逐原子相位、(-1)^l、1/Ω 归一都对上）。"""
    for case in si_case["cases"]:
        dense_kb = case["dense_kb"]
        rebuilt = (
            case["projectors"] @ case["coupling"] @ case["projectors"].conj().T
        ) / si_case["volume"]
        assert _relative_error(rebuilt, dense_kb) < 1e-12
        # 秩 = natom·Σ(2l+1)：Si 的 2 个原子、1 + 3 个通道 → 8
        assert case["projectors"].shape[1] == 8


def test_hpsi_kb_matches_dense_kb_matrix(si_case):
    """仅 KB：矩阵自由 GEMV == 稠密 ``kb_matrix@ψ``（含逐原子相位）。"""
    for case in si_case["cases"]:
        basis = case["basis"]
        coefficients = _coeff(basis["ng"], 20250613)
        applied = cupy.asnumpy(
            hg.hpsi_kb(
                cupy.asarray(coefficients),
                case["projectors"],
                [case["coupling"]],
                [0, int(case["projectors"].shape[1])],
                si_case["volume"],
            )
        )
        assert _relative_error(applied, coefficients @ case["dense_kb"].T) < TOL


# --------------------------------------------------------------------------- 总量（Γ / k≠0）


@pytest.mark.parametrize("case_index", [0, 1])
def test_hpsi_matches_dense_hamiltonian(si_case, case_index):
    """``hpsi(ψ) == 稠密 H@ψ``：Γ（case 0）与 k≠0（case 1），相对 ~1e-10。"""
    case = si_case["cases"][case_index]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250614)
    applied = hg.hpsi_numpy(
        coefficients,
        basis,
        si_case["potential_g"],
        case["projectors"],
        [case["coupling"]],
        [0, int(case["projectors"].shape[1])],
        si_case["grid_shape"],
        si_case["volume"],
    )
    assert applied.shape == coefficients.shape
    assert _relative_error(applied, coefficients @ case["dense_h"].T) < TOL


def test_hpsi_batch_matches_single_band(si_case):
    """批量 (nbands=8) 逐带对上单带调用（同一段代码，批量维只是前导维）。"""
    case = si_case["cases"][1]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250615)
    arguments = (
        basis,
        si_case["potential_g"],
        case["projectors"],
        [case["coupling"]],
        [0, int(case["projectors"].shape[1])],
        si_case["grid_shape"],
        si_case["volume"],
    )
    batched = hg.hpsi_numpy(coefficients, *arguments)
    scale = np.max(np.abs(batched))
    for band in range(coefficients.shape[0]):
        single = hg.hpsi_numpy(coefficients[band], *arguments)
        assert single.shape == (basis["ng"],)
        assert np.max(np.abs(single - batched[band])) < TOL * scale


def test_hpsi_device_input_returns_device_array(si_case):
    """数据常驻：cupy 进 → cupy 出，且与 numpy 便利路径逐位相同（同一段设备代码）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250616)
    arguments = (
        basis,
        si_case["potential_g"],
        case["projectors"],
        [case["coupling"]],
        [0, int(case["projectors"].shape[1])],
        si_case["grid_shape"],
        si_case["volume"],
    )
    expected = hg.hpsi_numpy(coefficients, *arguments)
    device_basis = {
        "kinetic": cupy.asarray(basis["kinetic"]),
        "sphere_index": cupy.asarray(basis["sphere_index"]),
    }
    applied = hg.hpsi(
        cupy.asarray(coefficients),
        device_basis,
        cupy.asarray(si_case["potential_g"]),
        cupy.asarray(case["projectors"]),
        [cupy.asarray(case["coupling"])],
        [0, int(case["projectors"].shape[1])],
        si_case["grid_shape"],
        si_case["volume"],
    )
    assert isinstance(applied, cupy.ndarray)
    assert np.max(np.abs(cupy.asnumpy(applied) - expected)) == 0.0
