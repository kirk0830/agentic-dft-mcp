"""自旋势装配 + per-(k,spin) 独立对角化（BL-spin-05；ADR-0032 决策2/4/5，ADR-0008/0009）。

被测（自旋本征问题层，**不碰驱动主循环**）：

- ``driver._potential``：``_calc_xc_grids``（NLCC ``ρ_core/nspin`` 分通道 + ``v_xc`` 通道末轴
  + GGA ``g_cart/grid_shape`` 预留）与 ``_assemble_potential``（``V_σ = v_H[ρ_total] + v_xc^σ +
  v_loc``，``v_H``/``v_loc`` 共享，返回通道末轴堆叠）。
- ``driver._eigensolve``：``_solve_eigenvalues`` 的 per-(k,spin) 外层通道循环（每通道独立
  ``apply_h`` 闭包，``davidson``/``rayleigh_ritz``/``hpsi`` kernel 零改）；自旋层形状
  ``evals_all[ispin][ik]`` / ``evecs_all[ispin][ik]`` 与占据契约 ``(nspin, nk, nbands)`` 对齐。

期望值来源（不是实现自证）：

- **稠密策略**（``_calc_hamiltonian`` + ``numpy eigh``）是另一条求解路径：矩阵自由
  （``hpsi`` + RR + Davidson）对它的差是浮点/迭代容差量级（参照 wave-4/06 的 ~1e-10 对拍，
  本文件同一小截断 ``ng = 65`` 对照点）。
- **ζ=0 退化硬门**：``ρ_up = ρ_down = ρ/2`` ⇒ 两通道 ``v_xc`` 逐位相同（BL-spin-01 已钉）
  ⇒ 两通道 ``H`` 逐位相同 ⇒ 两通道谱/evecs **逐位相同**，且与 ``nspin=1`` 单通道求解逐位相同
  （本卡核心物理锚点；全 SCF 级退化留 BL-spin-06）。
- **共享势**：``v_H``/``v_loc`` 自旋无关（ADR-0008）。用"交换 ``v_xc`` 两通道 ⇒ 装配结果两列
  精确互换"钉住逐通道归属，而不是重算公式自证。
- **极化不对称**：``ρ_up > ρ_down`` ⇒ 多数自旋 ``v_xc`` 更低（交换主导，BL-spin-01 的同一
  物理），谱的分道是这条物理的直接后果。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_spin_eigen.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    EigensolverStrategy,
    calc_exc_vxc_lda_libxc,
    calc_exc_vxc_lda_pz,
    calc_exc_vxc_lda_spin,
    calc_kb_factorization,
    calc_kb_operator,
    calc_vhartree,
    calc_vloc,
    diagonalize,
    hpsi,
    libxc,
)
from adm.scf.davidson import davidson  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.scf.driver import (  # noqa: E402
    _assemble_potential,
    _calc_hartree_potential,
    _calc_xc_grids,
    _setup_core_density,
    _setup_geometry,
    _setup_initial_rho,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
    _solve_eigenvalues,
)
from adm.scf.driver._eigensolve import (  # noqa: E402
    _split_previous_evecs,
    _split_spin_channels,
)

from .conftest import si_input  # noqa: E402  (包级共享常量/体系 helper)

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：自旋 XC 用例跳过，合成势/回归用例仍跑
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: 小截断对照点（``ng = 65``）：稠密 ``eigh`` 在此廉价，两条求解路径同物理量比对。
GOLDEN_CUTOFF_HARTREE = 3.0
#: 每 k 请求的能带数（Si 价带 4 带；与 wave-4/06 的 golden 对照同口径）。
N_BANDS = 4
#: 物理容差（卡硬门 ~1e-10）：对稠密策略的另一条求解路径，不是同一公式自证。
TOL_PHYSICS = 1e-10
#: 谱对稠密参考的容差：本文件的势是**非自洽**合成势（更一般/更钝），两条路径的差由
#: Davidson 的逐带 ``|Δε| < 1e-10`` 停止判据主导——实测 max 1.12e-10（ζ=0）/1.02e-10（极化），
#: 故留一个量级的余量；错通道/错势会让差抬到 O(0.1)。
TOL_SPECTRUM = 1e-9


@pytest.fixture(scope="module")
def si_setup(si_pseudopotential):
    """Si 金刚石 setup 产物（``cutoff = 3 Ha``）；含两种策略的 KB 静态数据。"""
    config = prepare_input(si_input(cutoff=GOLDEN_CUTOFF_HARTREE))
    pseudopotential = si_pseudopotential
    species = [pseudopotential]
    pws, species_structure_factors, vloc_g, g_norm = _setup_geometry(
        config, species, config["species_index"], calc_vloc
    )
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    kpoints, _ = _setup_kpoints(config, pws, False, 1e-5)
    k_bases = _setup_k_bases(pws, config, kpoints)
    rho_val = _setup_initial_rho(
        species_structure_factors, species, volume, grid_shape, g_norm
    )
    rho_core = _setup_core_density(
        True,
        g_norm,
        species_structure_factors,
        species,
        volume,
        grid_shape,
        pws["npt"],
    )
    positions = config["atom_positions"]
    kb_data = {
        strategy: _setup_kb_data(
            k_bases, species, config["species_index"], positions, volume, calc_kb, strategy
        )
        for strategy, calc_kb in (
            (EigensolverStrategy.MATRIX_FREE, calc_kb_factorization),
            (EigensolverStrategy.DENSE, calc_kb_operator),
        )
    }
    return {
        "pws": pws,
        "grid_shape": grid_shape,
        "volume": volume,
        "k_bases": k_bases,
        "kpoints": kpoints,
        "vloc_g": vloc_g,
        "rho_val": rho_val,
        "rho_core": rho_core,
        "kb_data": kb_data,
    }


def _spin_potential(setup, rho_up, rho_down):
    """两通道价密度 → 自旋势 ``(npt, nspin)``：Hartree 用**总**密度，XC 分通道（NLCC /nspin）。"""
    rho_spin = np.stack([rho_up, rho_down], axis=-1)
    rho_total = rho_up + rho_down
    _, vh_g = _calc_hartree_potential(
        rho_total, setup["pws"]["g2"], setup["grid_shape"], calc_vhartree
    )
    _, _, vxc_spin = _calc_xc_grids(rho_spin, setup["rho_core"], calc_exc_vxc_lda_spin)
    return _assemble_potential(vh_g, vxc_spin, setup["vloc_g"], setup["grid_shape"])


def _solve(setup, potential_g, strategy, evecs_previous=None, nband=N_BANDS):
    """走唯一分派点 ``_solve_eigenvalues``（``k_pool = None``：矩阵自由本卡串行）；返回含诊断三元组。"""
    return _solve_eigenvalues(
        setup["k_bases"],
        setup["kb_data"][strategy],
        potential_g,
        setup["grid_shape"],
        diagonalize,
        None,
        strategy,
        nband,
        evecs_previous,
        setup["volume"],
        davidson,
    )


# --------------------------------------------------------------------- 势装配：单通道逐位不变


def test_single_channel_potential_paths_keep_the_legacy_expressions():
    """``(npt,)`` 分支（nspin=1）逐字保留原表达式：与直接调 kernel 逐位相同。"""
    rng = np.random.default_rng(20261206)
    npt = 12
    rho = rng.uniform(0.0, 0.4, npt)
    core = rng.uniform(0.0, 0.05, npt)
    rho_total, exc, vxc = _calc_xc_grids(rho, core, calc_exc_vxc_lda_pz)
    assert np.array_equal(rho_total, rho + core)
    expected_exc, expected_vxc = calc_exc_vxc_lda_pz(rho + core)
    assert np.array_equal(exc, expected_exc)
    assert np.array_equal(vxc, expected_vxc)
    assert vxc.ndim == 1

    grid_shape = (3, 2, 2)
    vh_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    vloc_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    potential_g = _assemble_potential(vh_g, vxc, vloc_g, grid_shape)
    assert potential_g.ndim == 1
    assert np.array_equal(potential_g, vh_g + fft_grid_to_g(vxc, grid_shape) + vloc_g)


# --------------------------------------------------------------------- 势装配：自旋通道末轴


@needs_libxc
def test_spin_xc_grids_split_core_per_channel_and_degenerate_at_zero_polarization():
    """``ρ_core/nspin`` 每通道 + ``v_xc`` 通道末轴；ζ=0 两通道逐位相同且等于非极化 LDA。"""
    rng = np.random.default_rng(20261207)
    npt = 40
    rho_val = rng.uniform(1e-3, 0.3, npt)
    core = rng.uniform(1e-3, 0.05, npt)
    half = 0.5 * rho_val
    rho_spin = np.stack([half, half], axis=-1)
    assert np.array_equal(rho_spin[:, 0], rho_spin[:, 1])

    rho_total_spin, exc, vxc = _calc_xc_grids(rho_spin, core, calc_exc_vxc_lda_spin)
    expected_total = rho_spin + (core / 2.0)[:, np.newaxis]
    assert np.array_equal(rho_total_spin, expected_total)
    # NLCC 必须除以 nspin：整份 ρ_core 加到每通道是错的（本卡回归锚点之一）。
    assert not np.array_equal(rho_total_spin, rho_spin + core[:, np.newaxis])

    expected_exc, expected_vxc = calc_exc_vxc_lda_spin(expected_total)
    assert np.array_equal(exc, expected_exc)
    assert np.array_equal(vxc, expected_vxc)
    assert vxc.shape == (npt, 2) and exc.shape == (npt,)
    # ζ=0：同一 libxc 求值给出逐位相同的两个偏导（BL-spin-01 已钉的总密度真空掩码下）。
    assert np.array_equal(vxc[:, 0], vxc[:, 1])
    # 独立物理锚点：ζ=0 的自旋势 = 非极化 LDA 在总密度 ρ_val+ρ_core 上的场。
    reference_exc, reference_vxc = calc_exc_vxc_lda_libxc(rho_val + core)
    assert np.allclose(exc, reference_exc, rtol=0.0, atol=1e-14)
    assert np.allclose(vxc[:, 0], reference_vxc, rtol=0.0, atol=1e-14)
    assert np.allclose(vxc[:, 1], reference_vxc, rtol=0.0, atol=1e-14)


@needs_libxc
def test_spin_xc_potentials_are_asymmetric_for_polarized_density():
    """``ρ_up > ρ_down`` ⇒ 多数自旋 ``v_xc`` 更低（交换主导）；两通道不再逐位相同。"""
    rng = np.random.default_rng(20261208)
    npt = 32
    rho_val = rng.uniform(1e-2, 0.3, npt)
    core = rng.uniform(0.0, 0.05, npt)
    rho_up = 0.7 * rho_val
    rho_down = rho_val - rho_up

    _, _, vxc = _calc_xc_grids(
        np.stack([rho_up, rho_down], axis=-1), core, calc_exc_vxc_lda_spin
    )
    assert vxc.shape == (npt, 2)
    assert not np.array_equal(vxc[:, 0], vxc[:, 1])
    assert np.all(vxc[:, 0] < vxc[:, 1])


def test_spin_potential_shares_hartree_and_local_and_swaps_with_vxc_channels():
    """共享 ``v_H``/``v_loc``（单一份输入）+ 逐通道归属：交换 ``v_xc`` 两列 ⇒ 势两列精确互换。"""
    rng = np.random.default_rng(20261209)
    npt, grid_shape = 16, (2, 2, 4)
    vh_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    vloc_g = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    vxc = np.stack([rng.uniform(0.0, 0.2, npt), rng.uniform(0.0, 0.05, npt)], axis=-1)

    potential = _assemble_potential(vh_g, vxc, vloc_g, grid_shape)
    assert potential.shape == (npt, 2)
    assert not np.array_equal(potential[:, 0], potential[:, 1])

    swapped = _assemble_potential(vh_g, vxc[:, ::-1], vloc_g, grid_shape)
    assert np.array_equal(potential[:, 0], swapped[:, 1])
    assert np.array_equal(potential[:, 1], swapped[:, 0])

    # 逐通道独立装配（单通道路径）与堆叠的对应列逐位相同：没有错轴/漏通道。
    for ispin in range(2):
        single = _assemble_potential(vh_g, vxc[:, ispin], vloc_g, grid_shape)
        assert np.array_equal(potential[:, ispin], single)

    # 两通道 v_xc 相同时两列逐位相同：共享项只有一份（v_H 用总密度、v_loc 自旋无关）。
    shared_vxc = np.stack([vxc[:, 0], vxc[:, 0]], axis=-1)
    shared = _assemble_potential(vh_g, shared_vxc, vloc_g, grid_shape)
    assert np.array_equal(shared[:, 0], shared[:, 1])


def test_xc_injection_contract_reserves_gga_grid_metrics():
    """ADR-0032 决策4：GGA 形参 ``g_cart/grid_shape`` 成对预留；缺省仍是既有 LDA 单参调用。"""
    npt = 6
    rho_spin = np.linspace(0.01, 0.2, npt)[:, np.newaxis].repeat(2, axis=1)
    core = np.full(npt, 0.02)
    g_cart = np.zeros((npt, 3))
    grid_shape = (2, 3, 1)

    seen = []

    def fake_gga(rho_grid, vectors, shape):
        seen.append((rho_grid.shape, np.array(vectors), tuple(shape)))
        return np.zeros(rho_grid.shape[:-1]), np.zeros(rho_grid.shape)

    with pytest.raises(ValueError):
        _calc_xc_grids(rho_spin, core, fake_gga, g_cart=g_cart)  # 单给一个不成对
    total, exc, vxc = _calc_xc_grids(
        rho_spin, core, fake_gga, g_cart=g_cart, grid_shape=grid_shape
    )
    assert len(seen) == 1
    assert seen[0][0] == (npt, 2)
    assert np.array_equal(seen[0][1], g_cart) and seen[0][2] == grid_shape
    assert np.array_equal(total, rho_spin + (core / 2.0)[:, np.newaxis])
    assert exc.shape == (npt,) and vxc.shape == (npt, 2)

    lda_calls = []

    def fake_lda(rho_grid):
        lda_calls.append(rho_grid.shape)
        return np.zeros(rho_grid.shape[:-1]), np.zeros(rho_grid.shape)

    _calc_xc_grids(rho_spin, core, fake_lda)
    assert lda_calls == [(npt, 2)]


def test_spin_container_validation_rejects_ambiguous_shapes():
    """通道末轴容器非法形状立即 ValueError（不按轴猜、不静默落 nspin=1）。"""
    core = np.full(5, 0.01)
    for bad in (np.zeros((5, 3)), np.zeros((2, 5, 2))):
        with pytest.raises(ValueError):
            _calc_xc_grids(bad, core, calc_exc_vxc_lda_pz)
        with pytest.raises(ValueError):
            _assemble_potential(np.zeros(5, dtype=complex), bad, np.zeros(5, dtype=complex), (5,))
    # 自旋模式下的芯密度必须是 (npt,)（自旋无关，按通道均分）
    with pytest.raises(ValueError):
        _calc_xc_grids(np.zeros((5, 2)), np.zeros((5, 2)), calc_exc_vxc_lda_pz)
    # 空 npt 网格不因真空判据被静默放过：通道数仍须合法
    with pytest.raises(ValueError):
        _calc_xc_grids(np.zeros((0, 3)), np.zeros(0), calc_exc_vxc_lda_pz)


# --------------------------------------------------------------------- 分派层契约


def test_spin_channel_split_and_previous_evecs_contract():
    """通道切分/暖启动层数校验：``(npt,)``/``(npt,1)`` 不包自旋层，``(npt,2)`` 包两层。"""
    assert len(_split_spin_channels(np.zeros(5))) == 1
    assert len(_split_spin_channels(np.zeros((5, 1)))) == 1
    channels = _split_spin_channels(np.arange(10, dtype=float).reshape(5, 2))
    assert len(channels) == 2
    assert np.array_equal(channels[0], np.arange(0, 10, 2))
    assert np.array_equal(channels[1], np.arange(1, 10, 2))
    for bad in (np.zeros((5, 3)), np.zeros((2, 5, 2)), np.zeros(())):
        with pytest.raises(ValueError):
            _split_spin_channels(bad)

    per_k = [np.zeros((3, 2)), np.zeros((3, 2))]
    assert _split_previous_evecs(None, 2) == [None, None]  # 首代广播到每通道
    assert _split_previous_evecs(per_k, 1)[0] is per_k  # nspin=1：暖启动行序/契约原样
    nested = [per_k, per_k]
    split = _split_previous_evecs(nested, 2)
    assert split[0] is nested[0] and split[1] is nested[1]
    with pytest.raises(ValueError):
        _split_previous_evecs(per_k, 2)  # 逐 k 平铺不是逐通道嵌套
    with pytest.raises(ValueError):
        _split_previous_evecs(nested[:1], 2)


# --------------------------------------------------------------------- 本征层：ζ=0 退化硬门


@needs_libxc
def test_zero_polarization_spin_spectrum_degenerates_to_nspin1(si_setup):
    """ζ=0：``V_up = V_down`` 逐位 ⇒ 两通道谱/evecs 逐位相同 ⇒ 退化 ``nspin=1`` 单通道求解。"""
    half = 0.5 * si_setup["rho_val"]
    potential_spin = _spin_potential(si_setup, half.copy(), half.copy())
    assert np.array_equal(potential_spin[:, 0], potential_spin[:, 1])  # 逐位（硬门前置）

    evals_spin, evecs_spin, _diagnostics = _solve(si_setup, potential_spin, EigensolverStrategy.MATRIX_FREE)
    assert len(evals_spin) == 2 and len(evecs_spin) == 2
    for ik in range(len(si_setup["k_bases"])):
        assert np.array_equal(evals_spin[0][ik], evals_spin[1][ik])
        assert np.array_equal(evecs_spin[0][ik], evecs_spin[1][ik])

    evals_single, evecs_single, _diagnostics = _solve(
        si_setup, potential_spin[:, 0], EigensolverStrategy.MATRIX_FREE
    )
    assert isinstance(evals_single, list) and len(evals_single) == 1  # 单 k：不包自旋层
    for ik in range(len(si_setup["k_bases"])):
        assert np.array_equal(evals_single[ik], evals_spin[0][ik])
        assert np.array_equal(evecs_single[ik], evecs_spin[0][ik])

    # nspin=1 超集：``(npt,1)`` 堆叠与 ``(npt,)`` 走同一路径、返回同一契约。
    evals_stacked, evecs_stacked, _diagnostics = _solve(
        si_setup, potential_spin[:, :1], EigensolverStrategy.MATRIX_FREE
    )
    assert isinstance(evals_stacked, list)
    for ik in range(len(si_setup["k_bases"])):
        assert np.array_equal(evals_stacked[ik], evals_single[ik])
        assert np.array_equal(evecs_stacked[ik], evecs_single[ik])


# --------------------------------------------------------------------- 本征层：稠密参考对拍


@needs_libxc
def test_matrixfree_spin_spectra_match_dense_reference(si_setup):
    """per-(k,spin) 谱对稠密 ``eigh`` 参考 ~1e-10（独立求解路径；ζ=0 与极化两种势）。"""
    half = 0.5 * si_setup["rho_val"]
    rho_up = 0.7 * si_setup["rho_val"]
    rho_down = si_setup["rho_val"] - rho_up
    potentials = {
        "zero_polarization": _spin_potential(si_setup, half.copy(), half.copy()),
        "polarized": _spin_potential(si_setup, rho_up, rho_down),
    }
    for name, potential_spin in potentials.items():
        matrixfree_evals, matrixfree_evecs, _diagnostics = _solve(
            si_setup, potential_spin, EigensolverStrategy.MATRIX_FREE
        )
        dense_evals, dense_evecs, _diagnostics = _solve(si_setup, potential_spin, EigensolverStrategy.DENSE)
        assert len(matrixfree_evals) == len(dense_evals) == 2, name
        for ispin in range(2):
            assert len(matrixfree_evals[ispin]) == len(si_setup["k_bases"])
            for ik in range(len(si_setup["k_bases"])):
                ng = si_setup["k_bases"][ik]["ng"]
                assert matrixfree_evecs[ispin][ik].shape == (ng, N_BANDS)
                assert dense_evecs[ispin][ik].shape == (ng, ng)
                reference = dense_evals[ispin][ik][:N_BANDS]
                assert np.allclose(
                    matrixfree_evals[ispin][ik], reference, rtol=0.0, atol=TOL_SPECTRUM
                ), (name, ispin, ik)


@needs_libxc
def test_polarized_spin_channels_have_distinct_spectra(si_setup):
    """``ρ_up ≠ ρ_down`` ⇒ 两通道 ``H`` 只差 ``v_xc^σ`` ⇒ 谱分道（多数自旋更低）。"""
    rho_up = 0.7 * si_setup["rho_val"]
    rho_down = si_setup["rho_val"] - rho_up
    potential_spin = _spin_potential(si_setup, rho_up, rho_down)
    assert not np.array_equal(potential_spin[:, 0], potential_spin[:, 1])

    evals_spin, _, _diagnostics = _solve(si_setup, potential_spin, EigensolverStrategy.MATRIX_FREE)
    for ik in range(len(si_setup["k_bases"])):
        assert not np.array_equal(evals_spin[0][ik], evals_spin[1][ik])
        # 多数自旋（up）的 XC 势更低 ⇒ 全部谱线更低（同一几何/动能/KB，只差 v_xc）。
        assert np.all(evals_spin[0][ik] < evals_spin[1][ik])

    # 通道归属：第 0 通道的谱必须等于用第 0 列势单独求解的谱（闭包没捕获错通道）。
    evals_channel0, _, _diagnostics = _solve(
        si_setup, potential_spin[:, 0], EigensolverStrategy.MATRIX_FREE
    )
    evals_channel1, _, _diagnostics = _solve(
        si_setup, potential_spin[:, 1], EigensolverStrategy.MATRIX_FREE
    )
    for ik in range(len(si_setup["k_bases"])):
        assert np.array_equal(evals_spin[0][ik], evals_channel0[ik])
        assert np.array_equal(evals_spin[1][ik], evals_channel1[ik])


@needs_libxc
def test_warm_start_accepts_per_channel_previous_eigenvectors(si_setup):
    """自旋暖启动：上一代 ``evecs_all`` 逐通道嵌套传入，谱不变（只省迭代）。"""
    rho_up = 0.7 * si_setup["rho_val"]
    rho_down = si_setup["rho_val"] - rho_up
    potential_spin = _spin_potential(si_setup, rho_up, rho_down)

    evals_cold, evecs_cold, _diagnostics = _solve(si_setup, potential_spin, EigensolverStrategy.MATRIX_FREE)
    evals_warm, evecs_warm, _diagnostics = _solve(
        si_setup,
        potential_spin,
        EigensolverStrategy.MATRIX_FREE,
        evecs_previous=evecs_cold,
    )
    for ispin in range(2):
        for ik in range(len(si_setup["k_bases"])):
            assert np.allclose(
                evals_warm[ispin][ik], evals_cold[ispin][ik], rtol=0.0, atol=TOL_PHYSICS
            )
            assert evecs_warm[ispin][ik].shape == evecs_cold[ispin][ik].shape

    # 平铺（漏自旋层）的上一代 evecs 必须被拒绝，而不是把 k=1 当通道 1。
    with pytest.raises(ValueError):
        _solve(
            si_setup,
            potential_spin,
            EigensolverStrategy.MATRIX_FREE,
            evecs_previous=evecs_cold[0],  # 单层逐 k 列表：层数不是 nspin
        )


@needs_libxc
def test_spin_eigen_solution_actually_diagonalizes_both_channels(si_setup):
    """残差锚点：自旋求解给出的每个 ``(k,spin,band)`` 满足 ``H|ψ⟩ = ε|ψ⟩``。

    Davidson 的停止判据是**逐带** ``|Δε| < 1e-10``（不是残差范数），故矩阵自由的残差是
    ~1e-6 量级（实测 max 2.75e-6）；错通道捕获会让它跳到 O(0.1)。稠密 ``eigh`` 的本征对
    另作 ~1e-10 对照（证明 ``hpsi`` 与两条求解路径的 H 同一物理）。
    """
    rho_up = 0.7 * si_setup["rho_val"]
    rho_down = si_setup["rho_val"] - rho_up
    potential_spin = _spin_potential(si_setup, rho_up, rho_down)
    evals_spin, evecs_spin, _diagnostics = _solve(si_setup, potential_spin, EigensolverStrategy.MATRIX_FREE)
    evals_dense, evecs_dense, _diagnostics = _solve(si_setup, potential_spin, EigensolverStrategy.DENSE)

    for ik, basis in enumerate(si_setup["k_bases"]):
        projectors, coupling = si_setup["kb_data"][EigensolverStrategy.MATRIX_FREE][ik]
        for ispin in range(2):
            for values, vectors, tolerance in (
                (evals_spin[ispin][ik], evecs_spin[ispin][ik].T, 1e-5),
                (evals_dense[ispin][ik][:N_BANDS], evecs_dense[ispin][ik][:, :N_BANDS].T, 1e-10),
            ):
                applied = hpsi(
                    vectors,
                    basis,
                    potential_spin[:, ispin],
                    projectors,
                    coupling,
                    si_setup["grid_shape"],
                    si_setup["volume"],
                )
                residual = applied - values[:, None] * vectors
                assert np.max(np.abs(residual)) < tolerance, (ispin, ik, tolerance)
