"""run 矩阵自由本征求解器集成自测（任务卡 wave-4/06；ADR-0023/0025/0017/0027/0028）。

被测：``adm.scf.driver`` 的**本征策略分派**（:class:`EigensolverStrategy`：``MATRIX_FREE``
= PW 生产默认，``DENSE`` = 小 ng golden）、``nband`` 自动策略与护栏、KB ``(P, C)`` 分解 +
非局域能量 P/C 三明治、暖启动（跨 SCF 复用上一代本征矢）、返回契约（``evals``/``occupation``
长度 ``ng → nband``）。

期望值来源（不是实现自证）：

- **稠密策略**（``_calc_hamiltonian`` + ``eigh``）是另一条求解路径：矩阵自由（``hpsi`` + RR +
  Davidson）对它的差是浮点/迭代容差量级。两条路径共用 setup / 占据 / 密度 / 能量 / 力，
  故"物理不变"= 能量 / 自由能 / 密度 / 力 / 本征值在容差内相同。**小 ng**（``cutoff = 3 Ha``
  → ``ng = 65``）是卡要求的"稠密可行处"对照点，也是本模块跑得动的原因。
- 策略枚举 / 自动策略 / 护栏是**契约**：非法枚举值必须 raise（禁则 5，拼错不得静默落默认）、
  ``nband`` 不得少于占据带数也不得超出各 k 球平面波数。
- KB 契约：``(P, C, Ω)`` 与稠密 ``calc_kb_operator`` 的关系是 ``H_KB = P·C·P†/Ω``
  （:func:`adm.scf.hamiltonian.hpsi_kb` 的口径），在测试内独立重算。
- 暖启动：Davidson 的迭代轮数（kernel 返回的 ``niter``）是"是否复用了上一代本征矢"的直观测度。

宽容差只在一处出现且带理由：smearing 用例里 Davidson 子空间**最边缘**的那一带未占据
（``occupation < 1e-10``）且收敛最慢；物理量（能量 / 自由能 / 密度 / 力 / 化学势）与**携电子**的
所有带仍按 ``1e-10`` 比较。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_run_matrixfree.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    EigensolverStrategy,
    calc_exc_vxc_lda_pz,
    calc_kb_factorization,
    calc_kb_operator,
    calc_vhartree,
    calc_vloc,
    run,
)
from adm.scf.davidson import davidson  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.driver import (  # noqa: E402
    _assemble_potential,
    _calc_hartree_potential,
    _calc_initial_guess,
    _calc_nonlocal_energy,
    _calc_number_of_bands,
    _calc_xc_grids,
    _check_eigensolver,
    _check_number_of_bands,
    _resolve_calc_kb,
    _setup_core_density,
    _setup_geometry,
    _setup_initial_rho,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
    _solve_k_point_matrixfree,
)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

SI_LATTICE_ANGSTROM = 5.43
#: 小 ng 的对照截断（``ng = 65``）：稠密 ``eigh`` 在此廉价，两条路径同物理可观测量比对。
GOLDEN_CUTOFF_HARTREE = 3.0
SI_SMEARING_SIGMA = 0.02
SI_N_ELECTRONS = 8.0
SI_NUMBER_OF_OCCUPIED = 4

#: 物理容差（卡硬门 ~1e-10）：对稠密策略的另一条求解路径，不是同一公式自证。
TOL_PHYSICS = 1e-10
#: 电荷守恒（``Σ_k w_k Σ_n f_nk = N_e``，occupation kernel 的 brentq 求根）。
TOL_CHARGE = 1e-12
#: 未占据尾带的宽容差（Ha）：只用于"不携电子"的最高带（见模块文档）。
TOL_UNOCCUPIED = 1e-5
#: "不携电子"判据：占据数低于它就是数值零。
NEGLIGIBLE_OCCUPATION = 1e-10

#: 两条路径都比较"收敛解"：SCF 容差须远严于物理容差，否则比的是收敛阈值而非求解器
#: （实测 tol 1e-8 时两条轨迹各自停在容差内，差 ~1e-8；1e-12/1e-14 时差 ~1e-11）。
SCF_CONTROLS = {"max_iter": 300, "tol_drho": 1e-12, "tol_energy": 1e-14}


def diamond_cell(length_angstrom):
    """金刚石结构的 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def si_input(cell=None, kmesh=(1, 1, 1), cutoff=GOLDEN_CUTOFF_HARTREE):
    """Si 金刚石输入 dict（几何 Å；``cell`` 可换成三斜变体）。"""
    return {
        "cell": diamond_cell(SI_LATTICE_ANGSTROM) if cell is None else cell,
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": list(kmesh),
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


def triclinic_cell():
    """三斜变体：fcc 原胞乘一个剪切/伸缩矩阵（行列式仍为正）。"""
    shear = np.array(
        [[1.0, 0.08, -0.05], [-0.03, 1.02, 0.06], [0.04, -0.07, 0.97]], dtype=np.float64
    )
    return diamond_cell(SI_LATTICE_ANGSTROM) @ shear


def _run_pair(data, **controls):
    """同一输入下跑稠密（golden）与矩阵自由（生产默认）两条策略。

    显式 ``use_symmetry=False`` 保留全 MP 网格对照腿（wave-26 S1 默认翻转后 driver 默认走 ir-k；
    本模块 shape 断言（1×1×2 两 k / 2×2×2 八 k）与稠密对比的 golden 数据都按全网格采集）。
    """
    dense = run(
        data, eigensolver=EigensolverStrategy.DENSE, use_symmetry=False, **controls
    )
    matrixfree = run(data, use_symmetry=False, **controls)
    return dense, matrixfree


@pytest.fixture(scope="module")
def gamma_pair():
    return _run_pair(si_input(), **SCF_CONTROLS)


@pytest.fixture(scope="module")
def nonzero_k_pair():
    return _run_pair(si_input(kmesh=(1, 1, 2)), **SCF_CONTROLS)


@pytest.fixture(scope="module")
def multik_pair():
    return _run_pair(si_input(kmesh=(2, 2, 2)), **SCF_CONTROLS)


@pytest.fixture(scope="module")
def triclinic_pair():
    return _run_pair(si_input(cell=triclinic_cell()), **SCF_CONTROLS)


@pytest.fixture(scope="module")
def smearing_pair():
    # 显式给足带数：1.4×N_e/2 = 6 带对 σ=0.02 **不足**（占据非零带到第 14 带）；实测后果
    # 见报告（6 带 → 能量差 1.4e-2；12 带 → 3e-8；16 带 → 1e-14）。
    return _run_pair(si_input(), **SCF_CONTROLS, smearing_sigma=SI_SMEARING_SIGMA, nband=16)


def _as_list(values):
    return values if isinstance(values, list) else [values]


def _assert_matches_dense(dense, matrixfree, evals_mask=None):
    """矩阵自由（最低 ``nband`` 个本征对）对稠密（全谱）的物理一致性。

    ``evals_mask`` 给定时只对掩码内的带按 :data:`TOL_PHYSICS` 比对，掩码外（未占据的尾带，
    含 Davidson 子空间最边缘那一带）用 :data:`TOL_UNOCCUPIED`——物理量仍全部按硬门比对。
    """
    matrixfree_evals = _as_list(matrixfree["evals"])
    dense_evals = _as_list(dense["evals"])
    assert len(matrixfree_evals) == len(dense_evals)
    for values, reference in zip(matrixfree_evals, dense_evals):
        nband = values.size
        assert nband < reference.size  # 矩阵自由只给最低 nband（契约变更 ng→nband）
        target = reference[:nband]
        if evals_mask is None:
            assert np.allclose(values, target, rtol=0.0, atol=TOL_PHYSICS)
            continue
        assert np.allclose(values[evals_mask], target[evals_mask], rtol=0.0, atol=TOL_PHYSICS)
        assert np.allclose(
            values[~evals_mask], target[~evals_mask], rtol=0.0, atol=TOL_UNOCCUPIED
        )
    assert matrixfree["energy"] == pytest.approx(dense["energy"], rel=0.0, abs=TOL_PHYSICS)
    assert matrixfree["free_energy"] == pytest.approx(
        dense["free_energy"], rel=0.0, abs=TOL_PHYSICS
    )
    assert np.allclose(matrixfree["rho_grid"], dense["rho_grid"], rtol=0.0, atol=TOL_PHYSICS)
    assert np.allclose(matrixfree["forces"], dense["forces"], rtol=0.0, atol=TOL_PHYSICS)
    assert matrixfree["charge"] == pytest.approx(dense["charge"], rel=0.0, abs=TOL_CHARGE)
    assert matrixfree["converged"] is True and dense["converged"] is True


# --------------------------------------------------------------------- 策略枚举 + 注入点契约


def test_eigensolver_strategy_rejects_non_enum_values():
    """禁则 5：策略是枚举成员，字符串 / None / 裸值都不得静默落默认。"""
    assert _check_eigensolver(EigensolverStrategy.MATRIX_FREE) is EigensolverStrategy.MATRIX_FREE
    assert _check_eigensolver(EigensolverStrategy.DENSE) is EigensolverStrategy.DENSE
    for value in ("matrix_free", "MATRIX_FREE", "dense", None, 0, 1, object()):
        with pytest.raises(ValueError):
            _check_eigensolver(value)
    with pytest.raises(ValueError):
        run(si_input(), max_iter=1, eigensolver="matrix_free")


def test_resolve_calc_kb_picks_the_kernel_whose_contract_matches_the_strategy():
    """两个 KB kernel 契约不同（``calc_kb_operator`` 收 volume 返 ng×ng；``calc_kb_factorization``
    返 ``(P, C)``），故缺省值必须按策略解析；显式传入的 callable 原样使用。"""
    assert _resolve_calc_kb(None, EigensolverStrategy.DENSE) is calc_kb_operator
    assert _resolve_calc_kb(None, EigensolverStrategy.MATRIX_FREE) is calc_kb_factorization

    def custom_kb(*args, **kwargs):
        raise AssertionError("不应被调用")

    assert _resolve_calc_kb(custom_kb, EigensolverStrategy.DENSE) is custom_kb
    assert _resolve_calc_kb(custom_kb, EigensolverStrategy.MATRIX_FREE) is custom_kb


def _setup_si(**overrides):
    """Si 的 setup 产物（几何 / k 球 / KB 静态数据 / 初始势），供不跑完整 SCF 的用例复用。"""
    config = prepare_input(si_input(**overrides))
    pseudopotential = read_upf(PP_PATH)
    species = [pseudopotential]
    pws, species_structure_factors, vloc_g, g_norm = _setup_geometry(
        config, species, config["species_index"], calc_vloc
    )
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    kpoints, _ = _setup_kpoints(config, pws, False, 1e-5)
    k_bases = _setup_k_bases(pws, config, kpoints)
    rho_grid = _setup_initial_rho(
        species_structure_factors, species, volume, grid_shape, g_norm
    )
    rho_g, vh_g = _calc_hartree_potential(rho_grid, pws["g2"], grid_shape, calc_vhartree)
    rho_core_grid = _setup_core_density(
        True,
        g_norm,
        species_structure_factors,
        species,
        volume,
        grid_shape,
        pws["npt"],
    )
    _, _, vxc_grid = _calc_xc_grids(rho_grid, rho_core_grid, calc_exc_vxc_lda_pz)
    potential_g = _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape)
    return {
        "config": config,
        "pseudopotential": pseudopotential,
        "pws": pws,
        "kpoints": kpoints,
        "k_bases": k_bases,
        "grid_shape": grid_shape,
        "volume": volume,
        "potential_g": potential_g,
    }


def test_setup_kb_data_matrixfree_factorization_reproduces_dense_operator():
    """``(P, C)`` 是稠密 ``ng×ng`` KB 算符的分解：``P·C·P†/Ω`` 逐元素回到 ``calc_kb_operator``。

    这是 1/Ω 归属（分解不乘、``hpsi_kb`` 乘一次）与 P/C 形状（``ng×rank`` / ``rank×rank``，
    非 ng×ng）的独立核对，不需要跑 SCF。
    """
    setup = _setup_si()
    arguments = (
        setup["k_bases"],
        [setup["pseudopotential"]],
        setup["config"]["species_index"],
        setup["config"]["atom_positions"],
        setup["volume"],
    )
    dense_kb = _setup_kb_data(
        *arguments, calc_kb=calc_kb_operator, eigensolver=EigensolverStrategy.DENSE
    )
    factorization = _setup_kb_data(
        *arguments, calc_kb=calc_kb_factorization, eigensolver=EigensolverStrategy.MATRIX_FREE
    )

    assert len(factorization) == len(dense_kb) == len(setup["k_bases"])
    for basis, dense_matrix, (projectors, coupling) in zip(
        setup["k_bases"], dense_kb, factorization
    ):
        ng = basis["ng"]
        rank = projectors.shape[1]
        assert projectors.shape == (ng, rank)
        assert coupling.shape == (rank, rank)
        assert rank < ng  # 分解只在 O(ng·rank + rank²) 上工作
        rebuilt = projectors @ coupling @ projectors.conj().T / setup["volume"]
        assert np.allclose(rebuilt, dense_matrix, rtol=0.0, atol=1e-12)


def test_calc_nonlocal_energy_matrixfree_matches_dense_contraction():
    """``E_nl`` 的 P/C 分支与稠密 einsum 同一物理：``(1/Ω)·becp†·C·becp`` 对 ``ψ†·H_KB·ψ``。"""
    rng = np.random.default_rng(20250606)
    ng, rank, nband = 9, 3, 2
    volume = 4.31
    projectors = rng.standard_normal((ng, rank)) + 1j * rng.standard_normal((ng, rank))
    coupling = rng.standard_normal((rank, rank)) + 1j * rng.standard_normal((rank, rank))
    coupling = 0.5 * (coupling + coupling.conj().T)  # D_ij 厄米
    coefficients = rng.standard_normal((ng, nband)) + 1j * rng.standard_normal((ng, nband))
    coefficients, _ = np.linalg.qr(coefficients)

    dense_operator = projectors @ coupling @ projectors.conj().T / volume
    occupations = [np.array([2.0, 1.0])]
    number_of_bands = [nband]
    kweights = np.array([1.0])

    dense_energy = _calc_nonlocal_energy(
        [dense_operator],
        [coefficients],
        occupations,
        number_of_bands,
        kweights,
        volume,
        EigensolverStrategy.DENSE,
    )
    matrixfree_energy = _calc_nonlocal_energy(
        [(projectors, coupling)],
        [coefficients],
        occupations,
        number_of_bands,
        kweights,
        volume,
        EigensolverStrategy.MATRIX_FREE,
    )
    expected = 2.0 * np.real(
        coefficients[:, 0].conj() @ dense_operator @ coefficients[:, 0]
    ) + 1.0 * np.real(coefficients[:, 1].conj() @ dense_operator @ coefficients[:, 1])
    assert matrixfree_energy == pytest.approx(dense_energy, rel=0.0, abs=1e-13)
    assert matrixfree_energy == pytest.approx(expected, rel=0.0, abs=1e-13)


# --------------------------------------------------------------------- nband 自动策略 + 护栏


def test_number_of_bands_policy_is_fixed_or_smearing_with_margin():
    """ADR-0025 决策 4：σ=0 → ``N_e/2``；σ>0 → ``ceil(factor·N_e/2)``；显式值优先。"""
    assert _calc_number_of_bands(SI_N_ELECTRONS, 0.0) == SI_NUMBER_OF_OCCUPIED
    assert _calc_number_of_bands(SI_N_ELECTRONS, SI_SMEARING_SIGMA) == 6  # ceil(1.4 × 4)
    assert _calc_number_of_bands(SI_N_ELECTRONS, SI_SMEARING_SIGMA, nband=11) == 11
    assert _calc_number_of_bands(SI_N_ELECTRONS, SI_SMEARING_SIGMA, smearing_factor=4.0) == 16
    # 小体系的展宽尾更重：余量按占据带数一起缩放（ceil 让 1 个占据带也要 2 个）
    assert _calc_number_of_bands(2.0, SI_SMEARING_SIGMA) == 2
    assert _calc_number_of_bands(4.0, SI_SMEARING_SIGMA) == 3


def test_number_of_bands_guards_reject_truncated_and_oversized_spectra():
    """``nband`` 不得少于占据带数（缺口占据）、不得超出 k 球平面波数（容量）。"""
    k_bases = [{"ng": 5}, {"ng": 6}]
    kpoints = {"k_cart": np.zeros((2, 3))}
    _check_number_of_bands(SI_NUMBER_OF_OCCUPIED, k_bases, SI_NUMBER_OF_OCCUPIED, kpoints)
    with pytest.raises(ValueError):
        _check_number_of_bands(3, k_bases, SI_NUMBER_OF_OCCUPIED, kpoints)
    with pytest.raises(ValueError):
        _check_number_of_bands(6, k_bases, SI_NUMBER_OF_OCCUPIED, kpoints)  # 第一个 k 只有 5 个

    # 走驱动的同一护栏：越过 k 球容量 / 少于占据带数都立即报错（不静默截断物理）
    with pytest.raises(ValueError):
        run(si_input(), max_iter=1, nband=100000)
    with pytest.raises(ValueError):
        run(si_input(), max_iter=1, nband=2)


def test_smearing_band_count_margin_is_resolved_by_explicit_nband(smearing_pair):
    """带数充足性：σ=0.02 时显式给足 16 带后，**携电子**的带与全部物理量对稠密一致。

    1.4×（6 带）不足以承载该展宽尾（占据非零带到第 14 带），后果在报告里给出；本条钉住
    "带数充足 ⇒ 矩阵自由与稠密同一物理"，并钉住尾带确实已不携电子（``< 1e-10``）。
    """
    dense, matrixfree = smearing_pair
    occupation = matrixfree["occupation"]
    assert matrixfree["evals"].size == 16
    charged = occupation > NEGLIGIBLE_OCCUPATION
    assert charged.sum() == 14  # 占据非零带 ⊆ nband（带数充足性判据）
    _assert_matches_dense(dense, matrixfree, evals_mask=charged)
    # 尾带不携电子：它们的本征值不进入任何物理量（这是宽容差的依据）
    assert np.all(occupation[~charged] < NEGLIGIBLE_OCCUPATION)
    assert occupation.sum() == pytest.approx(SI_N_ELECTRONS, rel=0.0, abs=TOL_CHARGE)
    assert matrixfree["fermi_energy"] == pytest.approx(
        dense["fermi_energy"], rel=0.0, abs=TOL_PHYSICS
    )


# --------------------------------------------------------------------- 物理：矩阵自由 vs 稠密


def test_matrixfree_matches_dense_gamma(gamma_pair):
    """Γ 点、σ=0：能量 / 自由能 / 密度 / 力 / 本征值 / 电荷对稠密 golden 一致。"""
    dense, matrixfree = gamma_pair
    _assert_matches_dense(dense, matrixfree)
    assert matrixfree["evals"].size == SI_NUMBER_OF_OCCUPIED
    assert matrixfree["occupation"].tolist() == [2.0] * SI_NUMBER_OF_OCCUPIED


def test_matrixfree_matches_dense_nonzero_k(nonzero_k_pair):
    """k ≠ 0（``1×1×2``）：各 k 球 ``ng`` 不同而 ``nband`` 相同，物理对稠密一致。"""
    dense, matrixfree = nonzero_k_pair
    _assert_matches_dense(dense, matrixfree)
    assert matrixfree["kpoints"]["nk"] == 2
    assert [values.size for values in matrixfree["evals"]] == [SI_NUMBER_OF_OCCUPIED] * 2


def test_matrixfree_matches_dense_multik(multik_pair):
    """多 k（``2×2×2``）：k 加权的能量 / 密度 / 力对稠密一致（k 求和顺序不变）。"""
    dense, matrixfree = multik_pair
    _assert_matches_dense(dense, matrixfree)
    assert len(matrixfree["evals"]) == 8
    assert all(values.size == SI_NUMBER_OF_OCCUPIED for values in matrixfree["evals"])


def test_matrixfree_matches_dense_triclinic(triclinic_pair):
    """三斜晶胞（差矢/结构因子非正交）：``hpsi`` 的 scatter→FFT→gather 与稠密装配同一物理。"""
    dense, matrixfree = triclinic_pair
    _assert_matches_dense(dense, matrixfree)


def test_dense_strategy_still_returns_the_full_spectrum(gamma_pair):
    """稠密策略保留为显式降级/golden：``evals`` 仍是全 ``ng``（生产路径不再是它）。"""
    dense, _ = gamma_pair
    assert dense["evals"].size == dense["pws"]["ng"]


# --------------------------------------------------------------------- 禁 ng×ng 生产路径


class _RecordingNumpy:
    """代理 ``numpy``：记录**分配**（形状）与**收缩**（操作数形状）；物化 ``ng×ng`` 必然露头。

    覆盖 ``zeros/empty/ones/full/asarray/stack`` 与 ``outer/einsum/matmul/dot/tensordot``。局限：
    ``ndarray.__matmul__``（``@``）在 C 层执行、不可拦截，故与"稠密装配点换成就地报错的哨兵"
    配合使用（两条证据互补）。
    """

    def __init__(self, module):
        self._module = module
        self.shapes = []
        self.contractions = []

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _record(self, shape):
        self.shapes.append(tuple(int(item) for item in np.atleast_1d(shape)))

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
        self._record(np.shape(result))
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


def _is_ng_square(shape, ng):
    """该形状里是否有**两个**维度都等于 ``ng`` ⇒ 它是 ``ng×ng`` 物化（含批量化写法）。

    判据是"出现两个 ng 维"而不是"元素总数接近 ng²"：生产路径的合法工作区
    （``hpsi`` 的 ``(nband, ng)``、Davidson 的 ``(2·nband, ng)``/``(nbase_x, ng)``、
    势步骤的 FFT 网格 ``(nband, npt)``）第二维**可以**是 ``ng`` 或 ``npt``，
    但任何一维都不该再有一个 ``ng``。批量化的 ``(batch, ng, ng)`` 同样被抓
    （这正是"按元素总数设阈值"漏不掉、而按形状判得出的一类）。
    """
    return sum(1 for extent in shape if extent == ng) >= 2


def test_matrixfree_production_path_never_materializes_ng_square(monkeypatch):
    """ADR-0023 硬门：生产路径（``hpsi``/RR/Davidson/KB ``(P, C)``）不得出现 ``ng×ng`` 分配。"""
    hamiltonian = importlib.import_module("adm.scf.hamiltonian")
    davidson_module = importlib.import_module("adm.scf.davidson")
    rayleigh_ritz = importlib.import_module("adm.scf.rayleigh_ritz")
    matrixfree = importlib.import_module("adm.scf.driver._matrixfree")
    dense = importlib.import_module("adm.scf.driver._dense")
    setup = importlib.import_module("adm.scf.driver._setup")

    probes = []
    for module in (hamiltonian, davidson_module, rayleigh_ritz, matrixfree):
        probe = _RecordingNumpy(np)
        probes.append(probe)
        monkeypatch.setattr(module, "np", probe)

    def forbid_dense_assembly(*args, **kwargs):
        raise AssertionError("matrix-free 生产路径调用了稠密装配（H / 势矩阵 / ng×ng KB 算符）")

    monkeypatch.setattr(dense, "_calc_potential_matrix", forbid_dense_assembly)
    monkeypatch.setattr(dense, "_calc_hamiltonian", forbid_dense_assembly)
    monkeypatch.setattr(setup, "calc_kb_operator", forbid_dense_assembly)

    result = run(si_input(), max_iter=3)
    ng = result["pws"]["ng"]
    shapes = [shape for probe in probes for shape in probe.shapes]
    contractions = [operands for probe in probes for operands in probe.contractions]

    assert shapes, "探针未记录到任何分配：np 代理没生效"
    # 硬门 = "不得出现 ng×ng 形状的分配/收缩"（不是"元素总数 < ng²/4"这类尺寸阈值——
    # 那会把合法的 (nband, npt) FFT 网格工作区误判，见 _is_ng_square）。
    squared_allocations = [shape for shape in shapes if _is_ng_square(shape, ng)]
    assert not squared_allocations, (
        f"矩阵自由生产路径物化了 ng×ng（ng={ng}）：{squared_allocations[:5]}"
    )
    for operands in contractions:
        for shape in operands:
            if isinstance(shape, tuple):
                assert not _is_ng_square(shape, ng), (
                    f"矩阵自由生产路径把 ng×ng 当收缩操作数（ng={ng}）：{shape}"
                )
    assert result["evals"].size == SI_NUMBER_OF_OCCUPIED


# --------------------------------------------------------------------- 暖启动


def _count_davidson_rounds(rounds):
    """包一层 Davidson：记录每次调用的迭代轮数（其余行为一字不改）。"""

    def counting_davidson(apply_h, psi_init, nband, kinetic, **kwargs):
        evals, psi, hpsi_values, niter, converged, residual_norms = davidson(
            apply_h, psi_init, nband, kinetic, **kwargs
        )
        rounds.append(niter)
        return evals, psi, hpsi_values, niter, converged, residual_norms

    return counting_davidson


def test_warm_start_reuses_previous_eigenvectors():
    """暖启动：把（近似）不变子空间当 ``psi_init`` 时 Davidson 轮数骤降，本征对不变。

    暖启动的物理前提是"上一代本征矢已接近不变子空间"——SCF 相邻两步的 ``H`` 只差当步势的
    变化量。这里用**同一个** ``H``（最理想）与"势乘 1+1e-4"（略变）两种情形，都比冷启动省轮数。
    """
    setup = _setup_si()
    basis = setup["k_bases"][0]
    kb_entry = _setup_kb_data(
        setup["k_bases"],
        [setup["pseudopotential"]],
        setup["config"]["species_index"],
        setup["config"]["atom_positions"],
        setup["volume"],
        calc_kb_factorization,
        EigensolverStrategy.MATRIX_FREE,
    )[0]
    nband = SI_NUMBER_OF_OCCUPIED
    rounds = []

    def solve(potential_g, psi_init):
        rounds.clear()
        evals, psi, _info = _solve_k_point_matrixfree(
            basis,
            kb_entry,
            potential_g,
            setup["grid_shape"],
            setup["volume"],
            nband,
            psi_init,
            _count_davidson_rounds(rounds),
        )
        return evals, psi, sum(rounds)

    cold_evals, cold_psi, cold_rounds = solve(
        setup["potential_g"], _calc_initial_guess(basis, nband)
    )
    warm_evals, _, warm_rounds = solve(setup["potential_g"], cold_psi)
    assert warm_rounds * 5 < cold_rounds  # 实测 2 轮 vs 71 轮
    assert np.allclose(warm_evals, cold_evals, rtol=0.0, atol=TOL_PHYSICS)

    perturbed = setup["potential_g"] * (1.0 + 1e-4)  # 略变的 H：暖启动不再是不变子空间
    perturbed_cold_evals, _, perturbed_cold_rounds = solve(
        perturbed, _calc_initial_guess(basis, nband)
    )
    perturbed_warm_evals, _, perturbed_warm_rounds = solve(perturbed, cold_psi)
    assert perturbed_warm_rounds * 5 < perturbed_cold_rounds  # 实测 4 轮 vs 71 轮
    assert np.allclose(
        perturbed_warm_evals, perturbed_cold_evals, rtol=0.0, atol=TOL_PHYSICS
    )


def test_driver_feeds_previous_eigenvectors_into_the_next_iteration():
    """驱动侧暖启动接线：首代冷启动轮数远多于后续代（循环局部值经入参传给求解步骤）。"""
    rounds = []
    run(si_input(), max_iter=4, davidson_kernel=_count_davidson_rounds(rounds))
    assert len(rounds) == 4  # 每迭代一次
    assert rounds[0] > 3 * max(rounds[1:])  # 实测 [71, 11, 11, 12]


def test_initial_guess_is_orthonormal_and_lowest_kinetic():
    """首代初始猜测：``|G+k|²/2`` 最低的 ``nband`` 个单位矢（确定性、正交归一）。"""
    kinetic = np.array([3.0, 0.5, 2.0, 0.1, 1.0])
    basis = {"kinetic": kinetic, "ng": kinetic.size}
    guess = _calc_initial_guess(basis, 3)
    assert guess.shape == (3, kinetic.size)
    assert np.allclose(guess @ guess.conj().T, np.eye(3), rtol=0.0, atol=1e-15)
    assert list(np.flatnonzero(np.abs(guess).sum(axis=0) > 0)) == [1, 3, 4]


# --------------------------------------------------------------------- 返回契约（ng → nband）


def test_return_contract_lengths_follow_nband(gamma_pair, multik_pair):
    """``evals``/``occupation`` 长度 = ``nband``；单 k 一维、多 k per-k list 形状不变。"""
    _, matrixfree_gamma = gamma_pair
    assert np.ndim(matrixfree_gamma["evals"]) == 1
    assert matrixfree_gamma["evals"].size == SI_NUMBER_OF_OCCUPIED
    assert np.ndim(matrixfree_gamma["occupation"]) == 1
    assert matrixfree_gamma["occupation"].size == SI_NUMBER_OF_OCCUPIED  # σ=0：占据带前缀

    _, matrixfree_multik = multik_pair
    assert isinstance(matrixfree_multik["evals"], list)
    assert all(np.ndim(values) == 1 for values in matrixfree_multik["evals"])
    assert all(values.size == SI_NUMBER_OF_OCCUPIED for values in matrixfree_multik["evals"])
