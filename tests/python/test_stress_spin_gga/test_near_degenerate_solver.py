"""solver 层近简并回归门（N3a2 素材首代势；ADR-0083 D1/D5，slow）。

**为什么需要**：残差双门判据的价值只在近简并体系上显现——N3a2 钉死的失效模式是「三 p 带分裂
2.4e-5 Ha 的价带顶，block Davidson 丢带/拿错带却判收敛」。SCF 闭环门（``test_closed_loop``）
要跑 400 代 SCF 才暴露，本门把同一份素材下沉到 **solver 层**：N3a2 几何（Si₂ 金刚石 Γ-only、
PBE、nspin=2、Voigt 3 = yz 分量 +1e-3 斜应变腿）的**首代**势下，直接对拍

- **DENSE 全谱**（``_calc_hamiltonian`` + ``eigh``，另一条求解路径）= 真值；最低 4 带与 N3a2 卡
  锚点逐位复现（三 p 带分裂 2.4e-5/2.5e-5 Ha）；
- **MATRIX_FREE**（生产默认：``hpsi`` + RR + block Davidson）= 被测实现：首代丢第 2 带
  （0.20920606）而取第 5 带附近的本征值，**残差门（缺省 tolR = 1e-5 Ha）须判它未收敛**
  （实测 ``residual_max`` ≈ 2.9e-1 ≫ tolR）。

**期望值来源**（不是实现自证）：DENSE 全谱与 MATRIX_FREE 是**两条独立求解路径**（全谱对角化 vs
子空间迭代）；锚点常量取自 N3a2 卡（wave-36 实测），本门复现它并交叉核对。

**几何口径**：应变按 ``validate_stress_fd._sample_component`` 的 **Å 口径**（``calc_strained_geometry``
作用在 Å 晶胞与笛卡尔坐标上，再喂 ``prepare_input``）；先转 Bohr 再应变会把晶胞放大 1.889×（另
一个体系，锚点对不上）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga/test_near_degenerate_solver.py -m slow
"""

import numpy as np
import pytest

from adm.io import read_upf
from adm.scf import (
    EigensolverStrategy,
    calc_ewald_energy,
    calc_kb_factorization,
    calc_kb_operator,
    calc_vhartree,
    calc_vloc,
)
from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE, davidson
from adm.scf.driver import (
    _assemble_potential,
    _calc_hartree_potential,
    _calc_number_of_bands,
    _calc_xc_grids,
    _setup_core_density,
    _setup_ewald,
    _setup_geometry,
    _setup_initial_rho,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
    _solve_eigenvalues,
)
from adm.scf.driver._density import _split_density_equally, _split_total_and_magnetization
from adm.scf.driver._setup import _resolve_calc_exc_vxc
from adm.scf.input import prepare_input
from adm.scf.linear_algebra import diagonalize
from adm.scf.stress import STRAIN_COMPONENTS, calc_strained_geometry

from .conftest import needs_libxc
from .test_closed_loop import _si_pbe_config

#: N3a2 素材首代 DENSE 全谱的最低 4 带（Hartree；N3a2 卡锚点，三 p 带分裂 2.4e-5/2.5e-5 Ha）。
DENSE_ANCHORS = np.array([-0.22551809, 0.20920606, 0.20922981, 0.20925432])
#: 锚点复现判据（绝对，Hartree）：锚点落盘 8 位小数，本机复现实测逐位（< 1e-8）。
ANCHOR_TOL = 1e-6
#: 残差门抓假收敛判据：错带残差须 ≥ 该倍数 × 缺省 tolR（实测 2.9e-1 ≈ 3e4× tolR）。
RESIDUAL_MARGIN = 100.0
#: 丢带可区分性：MATRIX_FREE 与 DENSE 真值的最小差（实测丢第 2 带 ⇒ 第 4 带差 ~5e-3 Ha）。
WRONG_BAND_TOL = 1e-3
#: Voigt 3 = yz 斜应变分量；步长 = N3a2 素材的 `+1e-3` 腿。
STRAIN_COMPONENT = 3
STRAIN = 1e-3


def _strained_first_generation() -> dict:
    """N3a2 几何首代（初始原子密度 → 势 → 两策略各解一次），返回两通道结果与势。

    逐步复用驱动自己的 setup/势/本征步骤函数（不复制公式）：``_setup_geometry`` →
    ``_setup_kpoints``（``use_symmetry=False``）→ ``_setup_k_bases`` → 两套 ``_setup_kb_data`` →
    ``_setup_initial_rho``（无磁矩播种 ⇒ ``_split_density_equally`` 的 ζ=0 均分）→
    ``_calc_hartree_potential`` / ``_calc_xc_grids`` / ``_assemble_potential`` →
    ``_solve_eigenvalues``（DENSE 与 MATRIX_FREE 各一次，同一份势）。
    """
    raw = _si_pbe_config(2)
    cell_angstrom = np.asarray(raw["cell"], dtype=np.float64)
    fractional = np.asarray(raw["atoms"]["positions"], dtype=np.float64)
    positions_angstrom = fractional @ cell_angstrom  # 分数坐标 → 笛卡尔（Å）
    strained_cell, strained_positions = calc_strained_geometry(
        cell_angstrom, positions_angstrom, STRAIN_COMPONENTS[STRAIN_COMPONENT], STRAIN
    )
    data = {
        **raw,
        "cell": strained_cell,
        "atoms": {**raw["atoms"], "positions": strained_positions, "fractional": False},
    }
    config = prepare_input(data)
    species = [read_upf(path) for path in config["pp_paths"]]
    pws, structure_factors, vloc_g, g_norm = _setup_geometry(
        config, species, config["species_index"], calc_vloc
    )
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    kpoints, _symmetry = _setup_kpoints(config, pws, False, 1e-5)
    k_bases = _setup_k_bases(pws, config, kpoints)
    positions = config["atom_positions"]
    _ewald, atom_charges = _setup_ewald(
        config, positions, species, config["species_index"], calc_ewald_energy
    )
    number_of_electrons = float(atom_charges.sum())
    nband = _calc_number_of_bands(number_of_electrons, 0.0, None, 1.4, 2)
    arguments = (k_bases, species, config["species_index"], positions, volume)
    kb_dense = _setup_kb_data(
        *arguments, calc_kb=calc_kb_operator, eigensolver=EigensolverStrategy.DENSE
    )
    kb_matrix_free = _setup_kb_data(
        *arguments, calc_kb=calc_kb_factorization, eigensolver=EigensolverStrategy.MATRIX_FREE
    )
    rho_grid = _setup_initial_rho(structure_factors, species, volume, grid_shape, g_norm)
    rho_grid = _split_density_equally(rho_grid, 2)  # 无磁矩播种 ⇒ ζ = 0（两通道势相同）
    rho_total, _moment = _split_total_and_magnetization(rho_grid)
    _rho_g, vh_g = _calc_hartree_potential(rho_total, pws["g2"], grid_shape, calc_vhartree)
    rho_core = _setup_core_density(
        False, g_norm, structure_factors, species, volume, grid_shape, pws["npt"]
    )
    calc_exc_vxc = _resolve_calc_exc_vxc(None, 2, config["xc"])
    _rho_xc, _exc, vxc = _calc_xc_grids(
        rho_grid, rho_core, calc_exc_vxc, g_cart=pws["g_cart"], grid_shape=grid_shape
    )
    potential_g = _assemble_potential(vh_g, vxc, vloc_g, grid_shape)
    dense = _solve_eigenvalues(
        k_bases, kb_dense, potential_g, grid_shape, diagonalize, None,
        EigensolverStrategy.DENSE, nband, None, volume, davidson,
    )
    matrix_free = _solve_eigenvalues(
        k_bases, kb_matrix_free, potential_g, grid_shape, diagonalize, None,
        EigensolverStrategy.MATRIX_FREE, nband, None, volume, davidson,
    )
    return {
        "config": config,
        "potential_g": potential_g,
        "dense_evals": dense[0],
        "matrix_free_evals": matrix_free[0],
        "matrix_free_diagnostics": matrix_free[2],
    }


@pytest.fixture(scope="module")
def first_generation():
    return _strained_first_generation()


@pytest.mark.slow
@needs_libxc
def test_dense_first_generation_reproduces_near_degenerate_anchors(first_generation):
    """DENSE 全谱首代最低 4 带 == N3a2 卡锚点；三 p 带近简并（分裂 2.4e-5/2.5e-5 Ha）如实。"""
    evals = np.asarray(first_generation["dense_evals"], dtype=np.float64)
    assert evals.shape[0] == 2  # nspin=2：两通道（ζ=0 ⇒ 同谱）
    for ispin in range(evals.shape[0]):
        lowest = np.asarray(evals[ispin][0])[:4]
        assert np.allclose(lowest, DENSE_ANCHORS, rtol=0.0, atol=ANCHOR_TOL), (
            f"spin {ispin}: DENSE 首代最低 4 带 {lowest} != N3a2 锚点 {DENSE_ANCHORS}"
        )
    # 前提复核：三 p 带分裂是近简并量级（2.4e-5/2.5e-5 Ha），不是"谱有间隙"的正常体系。
    triples = np.diff(DENSE_ANCHORS[1:])
    assert 1e-5 < float(triples.min()) and float(triples.max()) < 5e-5


@pytest.mark.slow
@needs_libxc
def test_residual_gate_catches_wrong_band_at_solver_level(first_generation):
    """近简并假收敛被抓：MATRIX_FREE 首代丢带，残差门（缺省 tolR）判它**未收敛** + 对 DENSE 真值差。

    DENSE 真值第 2 带 0.20920606 被丢（MATRIX_FREE 给 0.20922981/0.20925432 顶上来、第 4 带是
    第 5 带附近的值）⇒ 结果是"错的谱"；残差门必须把它判成 ``not_converged``（残差 ≫ tolR），
    且与 DENSE 真值的差远超可区分阈（不是"容差内的近似"）。
    """
    diagnostics = first_generation["matrix_free_diagnostics"]
    evals = np.asarray(first_generation["matrix_free_evals"], dtype=np.float64)
    dense = np.asarray(first_generation["dense_evals"], dtype=np.float64)
    for ispin in range(evals.shape[0]):
        info = diagnostics[ispin][0]
        assert info["status"] == "not_converged", (
            f"spin {ispin}: 丢带结果竟被判收敛（残差门失效）"
        )
        assert info["unconverged_bands"] >= 1
        assert info["residual_max"] > RESIDUAL_MARGIN * DEFAULT_RESIDUAL_TOLERANCE, (
            f"spin {ispin}: 错带残差 {info['residual_max']:.3e} 未远超 tolR "
            f"{DEFAULT_RESIDUAL_TOLERANCE:.1e}（残差门抓不住近简并假收敛）"
        )
        difference = float(np.max(np.abs(np.asarray(evals[ispin][0])[:4] - dense[ispin][0][:4])))
        assert difference > WRONG_BAND_TOL, (
            f"spin {ispin}: MATRIX_FREE 与 DENSE 真值只差 {difference:.3e}（未复现丢带素材）"
        )
        # 丢的正是 DENSE 的第 2 带（0.20920606 不在返回的 4 个本征值里：最近邻 = 三 p 带的分裂档）
        nearest = float(np.min(np.abs(np.asarray(evals[ispin][0])[:4] - DENSE_ANCHORS[1])))
        assert nearest > 1e-5, f"spin {ispin}: 丢带素材未复现（第 2 带仍在）"
