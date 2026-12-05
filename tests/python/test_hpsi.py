"""numpy CPU 矩阵自由 ``hpsi`` 自测（任务卡 wave-4/01，ADR-0023 决策 1/3/5）。

被测：``python/abk/scf/hamiltonian.py``（矩阵自由 ``hpsi`` = 动能对角 + 势 FFT 实空间乘 +
KB GEMV；``calc_kb_factorization`` 给出 KB 的 ``P·C·P†`` 分解）。

正确性判据（任务卡硬门）：
- ``hpsi(ψ) == 稠密 H@ψ``（稠密只作**小 ng 测试 golden**，PW 生产永不物化 ng×ng）；
- ``hpsi`` 与 cupy 版 ``hamiltonian_gpu.hpsi`` 同输入一致（无 cupy/设备时该用例 skip）；
- **分项解析钉**：仅动能（独立算 ``|G+k|²/2``，不经 ``basis["kinetic"]``）/ 仅势（单 G 系数 →
  差矢索引的解析期望）/ 仅 KB（becp 三明治在 rank 空间重算）。三项混在一起时任何一项的错都能被
  其他项掩盖，分项过了才说明 scatter/抗混叠/k 相位/KB 相位逐项正确；
- **抗变异钉**：漏 1/Ω（KB 体积标度）、动能 Ry 误用（漏 1/2）或用 ``|G|²``（漏 k）、
  scatter 球外不清零（脏缓冲复用）、KB 坍缩成秩 1 的 ``S(G)S*(G')``（差矢 vs 秩1）——各有专门用例。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import hamiltonian as hn  # noqa: E402
from abk.scf.density import calc_rho_from_atomic  # noqa: E402
from abk.scf.input import BOHR_PER_ANGSTROM  # noqa: E402
from abk.scf.kb import calc_kb_operator  # noqa: E402
from abk.scf.kpoints import enumerate_kpoints  # noqa: E402
from abk.scf.planewave import (  # noqa: E402
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from abk.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from abk.scf.run_scf import _calc_hamiltonian, _calc_potential_matrix  # noqa: E402

#: 与 ``test_scf.py`` / ``test_gpu_hpsi.py`` 同一套 Si 参考体系。
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE_ANGSTROM = 5.43
CUTOFF_HARTREE = 8.0
#: 硬门容差：稠密/解析对照的相对误差（实测 ~1e-15，容差只吸收 FFT 舍入与求和结合律差异）。
TOL = 1e-12
#: numpy ↔ cupy 交叉容差（cuFFT 与 pocketfft 只在舍入上不同，故非逐位）。
TOL_CUPY = 1e-12
#: 批量能带数（单带 + 批量都要覆盖）。
NBANDS = 8


def _diamond_cell(length_angstrom):
    """金刚石 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64)


def _potential_g(pws, pseudopotential, positions):
    """一步 SCF 的总势 ``V(G) = v_h + v_xc + v_loc``（原子赝密度做试探密度，不迭代）。"""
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


def _build_case(cell, positions, k_vectors, pseudopotential):
    """一个体系的完整对照包：平面波球 + 稠密 golden + KB 的 P/C（逐 k）。"""
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    potential_g = _potential_g(pws, pseudopotential, positions)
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
        projectors, coupling = hn.calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
        )
        cases.append(
            {
                "kpoint": np.asarray(k_vector, dtype=np.float64),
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


@pytest.fixture(scope="module")
def pseudopotential():
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def si_case(pseudopotential):
    """Si 金刚石：Γ 与 k≠0（2×2×2 MP 的第 0、3 个 k）。"""
    cell = _diamond_cell(LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    kpoints = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    return _build_case(cell, positions, [np.zeros(3), kpoints["k_cart"][3]], pseudopotential)


@pytest.fixture(scope="module")
def triclinic_case(pseudopotential):
    """三斜晶胞 + 一般位置原子 + 非零 k（低对称：挡住"只有高对称点才碰巧对"的实现）。"""
    cell = np.array([[3.4, 0.0, 0.0], [0.9, 3.1, 0.0], [0.55, 0.7, 3.3]]) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.31, 0.17, 0.43]]) @ cell
    pws = enumerate_planewaves(cell, CUTOFF_HARTREE)
    kpoints = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    return _build_case(
        cell, positions, [np.zeros(3), kpoints["k_cart"][0], kpoints["k_cart"][3]], pseudopotential
    )


@pytest.fixture(params=["si_case", "triclinic_case"])
def any_case(request):
    """两套体系（高对称 Γ/k≠0 + 三斜一般位置）跑同一组分项钉。"""
    return request.getfixturevalue(request.param)


def _coeff(ng, seed):
    """球内系数 (NBANDS, ng)：固定种子的复高斯（两种实现吃同一份输入）。"""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(NBANDS, ng)) + 1j * rng.normal(size=(NBANDS, ng))


def _relative_error(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))) / float(
        np.max(np.abs(np.asarray(expected)))
    )


# --------------------------------------------------------------------------- 动能


def test_kinetic_pins_hartree_half_gk2(any_case):
    """动能：逐 G 乘 ``|G+k|²/2``（Hartree，**独立**由 ``gk_cart`` 算，不经 ``basis["kinetic"]``）。

    抗变异：漏 1/2（Ry 误用）或写成 ``|G|²/2``（漏 k）都会让相对误差变成 O(1)。
    """
    reciprocal = any_case["pws"]["reciprocal"]
    for case in any_case["cases"]:
        basis = case["basis"]
        gk_cart = basis["gk_cart"]
        expected_kinetic = 0.5 * np.einsum("ij,ij->i", gk_cart, gk_cart)
        assert np.max(np.abs(expected_kinetic - basis["kinetic"])) <= 1e-14 * np.max(
            expected_kinetic
        )
        coefficients = _coeff(basis["ng"], 20250611)
        applied = hn.hpsi_kinetic(coefficients, basis["kinetic"])
        assert applied.shape == coefficients.shape
        assert _relative_error(applied, coefficients * expected_kinetic[None, :]) < 1e-14
        # k≠0 时 |G+k|²/2 与 |G|²/2 必须实质不同（否则"漏 k"的实现也能过上面这句）
        if np.any(case["kpoint"] != 0.0):
            g_cart = np.asarray(basis["sphere_triples"]) @ reciprocal
            gamma_kinetic = 0.5 * np.einsum("ij,ij->i", g_cart, g_cart)
            assert _relative_error(gamma_kinetic, expected_kinetic) > 1e-3


# --------------------------------------------------------------------------- 局域势


def test_potential_single_g_matches_difference_vector(si_case, triclinic_case):
    """势：单个球内分量 → 结果**解析**等于 ``V(G_i − G_j)`` 差矢查表（无 FFT、无稠密矩阵）。

    这是 scatter→FFT→乘→FFT→gather 与 ``u_k gauge`` 的最锐利钉：``V`` 只依赖差矢，故 k≠0 的球
    也用同一张 ``potential_g`` 查表（k 相位被消去；若实现把 k 相位加进去，索引就会错）。
    """
    for case_set in (si_case, triclinic_case):
        potential_g = np.asarray(case_set["potential_g"])
        grid_shape = case_set["grid_shape"]
        for case in case_set["cases"]:
            basis = case["basis"]
            ng = basis["ng"]
            triples = np.asarray(basis["sphere_triples"])
            for column in (0, ng // 2, ng - 1):
                coefficients = np.zeros(ng, dtype=np.complex128)
                coefficients[column] = 1.0
                applied = hn.hpsi_potential(
                    coefficients, potential_g, basis["sphere_index"], grid_shape
                )
                difference = (triples - triples[column]) % np.asarray(grid_shape)
                expected = potential_g[
                    np.ravel_multi_index(difference.T, tuple(grid_shape))
                ]
                assert _relative_error(applied, expected) < TOL


def test_potential_single_component_shifts_weights(any_case):
    """势：``V(r) = 1.5·e^{i·h·r}``（单一 G 分量，``h = (1, −1, 0)``）→
    ``(Hψ)_i = 1.5·ψ_{j : h_j = h_i − h}``。

    差矢语义的直接数学表述；k≠0 与 Γ 同式（k 在差里消去）。
    """
    grid_shape = any_case["grid_shape"]
    npt = int(np.prod(grid_shape))
    shift = np.array([1, -1, 0])
    weight = 1.5
    potential_g = np.zeros(npt, dtype=np.complex128)
    potential_g[np.ravel_multi_index(shift % np.asarray(grid_shape), tuple(grid_shape))] = weight
    for case in any_case["cases"]:
        basis = case["basis"]
        ng = basis["ng"]
        triples = np.asarray(basis["sphere_triples"])
        coefficients = _coeff(ng, 20250612)[0]
        applied = hn.hpsi_potential(coefficients, potential_g, basis["sphere_index"], grid_shape)
        # 球内三元组是**有符号**代表（|h| ≤ hmax），差矢落在 [-2hmax, 2hmax]，远小于网格尺寸，
        # 故"差矢 == shift"等价于有符号相减后命中球内某点（不需要取模）。
        lookup = {tuple(triple): index for index, triple in enumerate(triples)}
        expected = np.zeros(ng, dtype=np.complex128)
        for index, triple in enumerate(triples):
            source = lookup.get(tuple(triple - shift))
            if source is not None:
                expected[index] = weight * coefficients[source]
        assert np.count_nonzero(expected) > 0.5 * ng  # 该分量确实命中大半球内差矢
        assert _relative_error(applied, expected) < TOL


def test_potential_three_buffers_equal_merged(si_case):
    """三势分离入口（vloc/vh/vxc 各自 buffer，内部 sum、单次 G→R→G）== 合并势（ADR-0023 决策 5）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250613)
    total = np.asarray(si_case["potential_g"])
    vloc_g, vh_g, vxc_g = 0.5 * total, 0.3 * total, 0.2 * total
    split = hn.hpsi_vloc_vh_vxc(
        coefficients, vloc_g, vh_g, vxc_g, basis["sphere_index"], si_case["grid_shape"]
    )
    merged = hn.hpsi_potential(
        coefficients, vloc_g + vh_g + vxc_g, basis["sphere_index"], si_case["grid_shape"]
    )
    assert _relative_error(split, merged) < 1e-12
    dense_matrix = _calc_potential_matrix(
        total, basis["sphere_triples"], si_case["grid_shape"]
    )
    assert _relative_error(split, coefficients @ dense_matrix.T) < TOL


def test_potential_scatter_is_clean(si_case):
    """scatter 球外必须显式清零：先跑非零系数、再跑全零系数，结果必须**精确**为零。

    抗变异：用 ``np.empty`` 之类的脏缓冲（不清零）会让上一轮的残留被 FFT 带回球内。
    """
    case = si_case["cases"][0]
    basis = case["basis"]
    arguments = (si_case["potential_g"], basis["sphere_index"], si_case["grid_shape"])
    hn.hpsi_potential(_coeff(basis["ng"], 20250614), *arguments)
    zeros = hn.hpsi_potential(np.zeros((NBANDS, basis["ng"]), dtype=np.complex128), *arguments)
    assert np.max(np.abs(zeros)) == 0.0


# --------------------------------------------------------------------------- KB


def test_kb_becp_sandwich_pin(any_case):
    """KB：``(1/Ω)·P·(C·(P†ψ))`` 在 rank 空间逐项重算（becp / C·becp / P·x 三步可分辨）。"""
    for case in any_case["cases"]:
        basis = case["basis"]
        coefficients = _coeff(basis["ng"], 20250615)
        projectors = case["projectors"]
        coupling = case["coupling"]
        volume = any_case["volume"]
        becp = coefficients @ projectors.conj()
        assert becp.shape == (NBANDS, projectors.shape[1])
        expected = ((becp @ coupling.T) @ projectors.T) / volume
        applied = hn.hpsi_kb(coefficients, projectors, coupling, volume)
        assert _relative_error(applied, expected) < 1e-13
        assert _relative_error(applied, coefficients @ case["dense_kb"].T) < TOL


def test_kb_volume_enters_as_inverse(si_case):
    """KB 的 ``1/Ω`` 只作用层乘一次：同一个 Ω 翻倍，结果精确减半（漏乘会差 1/Ω 量级）。"""
    case = si_case["cases"][1]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250616)
    volume = si_case["volume"]
    single = hn.hpsi_kb(coefficients, case["projectors"], case["coupling"], volume)
    doubled = hn.hpsi_kb(coefficients, case["projectors"], case["coupling"], 2.0 * volume)
    assert np.max(np.abs(doubled - 0.5 * single)) <= 1e-15 * np.max(np.abs(single))


def test_kb_does_not_collapse_to_rank_one(any_case):
    """KB 抗秩坍缩：``H_KB`` 不是 ``S(G)S*(G')`` 秩 1 形式（wave-2/11/12 根因）。

    逐原子相位使 ``H_KB`` 的秩 > 1；秩 1 近似与真值的相对差 O(1)，故"秩 1 坍缩"的实现会被抓住。
    """
    for case in any_case["cases"]:
        basis = case["basis"]
        dense_kb = case["dense_kb"]
        left, singular, right = np.linalg.svd(dense_kb)
        assert singular[1] / singular[0] > 1e-2  # 秩确实 > 1
        rank_one = singular[0] * np.outer(left[:, 0], right[0].conj())
        assert _relative_error(rank_one, dense_kb) > 1e-2
        coefficients = _coeff(basis["ng"], 20250617)
        applied = hn.hpsi_kb(
            coefficients, case["projectors"], case["coupling"], any_case["volume"]
        )
        assert _relative_error(coefficients @ rank_one.T, applied) > 1e-2


# --------------------------------------------------------------------------- 总量


@pytest.mark.parametrize("case_index", [0, 1])
def test_hpsi_matches_dense_hamiltonian_si(si_case, case_index):
    """``hpsi(ψ) == 稠密 H@ψ``：Si 的 Γ（case 0）与 k≠0（case 1）。"""
    case = si_case["cases"][case_index]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250618)
    applied = hn.hpsi(
        coefficients,
        basis,
        si_case["potential_g"],
        case["projectors"],
        case["coupling"],
        si_case["grid_shape"],
        si_case["volume"],
    )
    assert applied.shape == coefficients.shape
    assert applied.dtype == np.complex128
    assert _relative_error(applied, coefficients @ case["dense_h"].T) < TOL


@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_hpsi_matches_dense_hamiltonian_triclinic(triclinic_case, case_index):
    """``hpsi(ψ) == 稠密 H@ψ``：三斜晶胞 + 一般位置原子，Γ 与两个非零 k。"""
    case = triclinic_case["cases"][case_index]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250619)
    applied = hn.hpsi(
        coefficients,
        basis,
        triclinic_case["potential_g"],
        case["projectors"],
        case["coupling"],
        triclinic_case["grid_shape"],
        triclinic_case["volume"],
    )
    assert _relative_error(applied, coefficients @ case["dense_h"].T) < TOL


def test_hpsi_is_sum_of_terms(si_case):
    """顶层 ``hpsi`` 就是三项之和（分项与顶层走同一物理；无"顶层另加修正"）。"""
    case = si_case["cases"][1]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250620)
    arguments = (
        si_case["potential_g"],
        case["projectors"],
        case["coupling"],
        si_case["grid_shape"],
        si_case["volume"],
    )
    combined = hn.hpsi(coefficients, basis, *arguments)
    terms = (
        hn.hpsi_kinetic(coefficients, basis["kinetic"])
        + hn.hpsi_potential(
            coefficients, arguments[0], basis["sphere_index"], si_case["grid_shape"]
        )
        + hn.hpsi_kb(coefficients, case["projectors"], case["coupling"], si_case["volume"])
    )
    assert np.max(np.abs(combined - terms)) <= 1e-14 * np.max(np.abs(terms))


def test_hpsi_batch_matches_single_band(si_case):
    """批量 (nbands, ng) 逐带对上单带调用（同一段代码，批量维只是前导维；单带返回 (ng,)）。"""
    case = si_case["cases"][1]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250621)
    arguments = (
        basis,
        si_case["potential_g"],
        case["projectors"],
        case["coupling"],
        si_case["grid_shape"],
        si_case["volume"],
    )
    batched = hn.hpsi(coefficients, *arguments)
    scale = np.max(np.abs(batched))
    for band in range(coefficients.shape[0]):
        single = hn.hpsi(coefficients[band], *arguments)
        assert single.shape == (basis["ng"],)
        assert np.max(np.abs(single - batched[band])) < TOL * scale


def test_hpsi_single_band_input_matches_batch_row(si_case):
    """单带 (ng,) 输入也走矩阵自由路径（不是回退稠密），与批量同一物理。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250622)[3]
    applied = hn.hpsi(
        coefficients,
        basis,
        si_case["potential_g"],
        case["projectors"],
        case["coupling"],
        si_case["grid_shape"],
        si_case["volume"],
    )
    assert applied.shape == (basis["ng"],)
    assert _relative_error(applied, coefficients @ case["dense_h"].T) < TOL


# --------------------------------------------------------------------------- 内存 / 入参


class _RecordingNumpy:
    """代理 ``numpy``：记录本模块**分配**出来的每块 buffer 形状与**收缩**操作的操作数形状。

    覆盖 ``zeros/empty/ones/full/asarray/stack``（分配）与 ``outer/einsum/matmul/dot/tensordot``
    （收缩）：物化 ``ng×ng`` 必然在某一种里出现。局限：``ndarray.__matmul__``（``@``）在 C 层
    执行、不可拦截，故该探针与代码审查互补（KB 三明治的两次 GEMV 是审查点）。
    """

    def __init__(self, module):
        self._module = module
        self.shapes = []
        self.contractions = []

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _record(self, shape):
        self.shapes.append(tuple(shape))

    def zeros(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.zeros(shape, *args, **kwargs)

    def empty(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.empty(shape, *args, **kwargs)

    def ones(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.ones(shape, *args, **kwargs)

    def full(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.full(shape, *args, **kwargs)

    def asarray(self, values, *args, **kwargs):
        self._record(np.shape(values))
        return self._module.asarray(values, *args, **kwargs)

    def stack(self, arrays, *args, **kwargs):
        result = self._module.stack(arrays, *args, **kwargs)
        self._record(np.shape(result))
        return result

    def _contraction(self, operands, compute):
        self.contractions.append(tuple(operands))
        result = compute()
        self._record(np.shape(result))  # 收缩**结果**也是分配：ng×ng 会在这里露头
        return result

    def outer(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.outer(left, right, *args, **kwargs),
        )

    def einsum(self, subscripts, *operands, **kwargs):
        return self._contraction(
            (subscripts,) + tuple(np.shape(item) for item in operands),
            lambda: self._module.einsum(subscripts, *operands, **kwargs),
        )

    def matmul(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.matmul(left, right, *args, **kwargs),
        )

    def dot(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.dot(left, right, *args, **kwargs),
        )

    def tensordot(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.tensordot(left, right, *args, **kwargs),
        )


def test_hpsi_never_materializes_ng_square(si_case, triclinic_case, monkeypatch):
    """禁 ng×ng：顶层 ``hpsi`` 的全部分配都是 O(nbands·ng) / O(nbands·npt) / O(ng·rank)。"""
    for case_set in (si_case, triclinic_case):
        for case in case_set["cases"]:
            basis = case["basis"]
            ng = basis["ng"]
            probe = _RecordingNumpy(np)
            monkeypatch.setattr(hn, "np", probe)
            coefficients = _coeff(ng, 20250623)
            applied = hn.hpsi(
                coefficients,
                basis,
                case_set["potential_g"],
                case["projectors"],
                case["coupling"],
                case_set["grid_shape"],
                case_set["volume"],
            )
            monkeypatch.undo()
            assert applied.shape == coefficients.shape
            shapes = [shape for shape in probe.shapes if shape]
            assert (ng, ng) not in shapes
            assert (ng, ng, 3) not in shapes
            for contraction in probe.contractions:
                assert (ng, ng) not in contraction
            # 最大单块 = 势项的 scatter 网格 (nbands, npt)：ng×ng 会突破这个量级
            assert max(int(np.prod(shape)) for shape in shapes) <= NBANDS * int(
                np.prod(case_set["grid_shape"])
            )


def test_hpsi_rejects_bad_shapes(si_case):
    """非法入参尽早报错（不静默广播出错误物理）。"""
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    coefficients = _coeff(ng, 20250624)
    volume = si_case["volume"]
    with pytest.raises(ValueError):
        hn.hpsi_kinetic(coefficients, basis["kinetic"][:-1])
    with pytest.raises(ValueError):
        hn.hpsi_kinetic(np.zeros((2, 2, ng), dtype=np.complex128), basis["kinetic"])
    with pytest.raises(ValueError):
        hn.hpsi_potential(
            coefficients, si_case["potential_g"][:-1], basis["sphere_index"], si_case["grid_shape"]
        )
    with pytest.raises(ValueError):
        hn.hpsi_potential(
            coefficients, si_case["potential_g"], basis["sphere_index"][:-1], si_case["grid_shape"]
        )
    with pytest.raises(ValueError):
        hn.hpsi_kb(coefficients, case["projectors"][:-1], case["coupling"], volume)
    with pytest.raises(ValueError):
        hn.hpsi_kb(coefficients, case["projectors"], case["coupling"][:-1, :-1], volume)


# --------------------------------------------------------------------------- cupy 交叉


def _cupy_backend():
    """cupy 版被测对象；无 cupy / 设备不可用时 skip（abk-py 环境没有 cupy）。"""
    cupy = pytest.importorskip("cupy")
    from abk.scf import hamiltonian_gpu, planewave_gpu

    if not planewave_gpu.gpu_available():
        pytest.skip("cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）")
    return cupy, hamiltonian_gpu


@pytest.mark.parametrize("case_index", [0, 1])
def test_hpsi_matches_cupy_backend(si_case, case_index):
    """同输入下 numpy ``hpsi`` == cupy ``hpsi``（~1e-12；后端无关契约的核心硬门）。"""
    cupy, hamiltonian_gpu = _cupy_backend()
    case = si_case["cases"][case_index]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250625)
    arguments = (
        si_case["potential_g"],
        case["projectors"],
        case["coupling"],
        si_case["grid_shape"],
        si_case["volume"],
    )
    ours = hn.hpsi(coefficients, basis, *arguments)
    theirs = cupy.asnumpy(hamiltonian_gpu.hpsi(cupy.asarray(coefficients), basis, *arguments))
    assert _relative_error(ours, theirs) < TOL_CUPY
    # 单带也交叉一次（_as_batch 的 squeeze 路径两端都要一致）
    ours_single = hn.hpsi(coefficients[0], basis, *arguments)
    theirs_single = cupy.asnumpy(
        hamiltonian_gpu.hpsi(cupy.asarray(coefficients[0]), basis, *arguments)
    )
    assert ours_single.shape == theirs_single.shape == (basis["ng"],)
    assert _relative_error(ours_single, theirs_single) < TOL_CUPY


def test_hpsi_matches_cupy_backend_triclinic(triclinic_case):
    """三斜 + 一般位置 + 非零 k 的 numpy ↔ cupy 交叉（同一份 P/C 与 potential_g）。"""
    cupy, hamiltonian_gpu = _cupy_backend()
    case = triclinic_case["cases"][2]
    basis = case["basis"]
    coefficients = _coeff(basis["ng"], 20250626)
    arguments = (
        triclinic_case["potential_g"],
        case["projectors"],
        case["coupling"],
        triclinic_case["grid_shape"],
        triclinic_case["volume"],
    )
    ours = hn.hpsi(coefficients, basis, *arguments)
    theirs = cupy.asnumpy(hamiltonian_gpu.hpsi(cupy.asarray(coefficients), basis, *arguments))
    assert _relative_error(ours, theirs) < TOL_CUPY
