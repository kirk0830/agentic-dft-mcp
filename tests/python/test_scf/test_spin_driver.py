"""run 驱动自旋流 plumbing（BL-spin-06a；ADR-0032 决策1a/2/3/4/6，ADR-0008）。

被测（**驱动层**：占据自旋轴 / 密度逐通道累加 / 能量 Σ_σ / setup 均分播种 / 主循环编排 /
返回契约加法扩展 / 注入点随 nspin 解析）：

- ``driver._occupation``：``σ = 0`` 每通道整数占据 ``2/nspin``、``σ > 0`` 的 ``(nspin,nk,nbands)``
  堆叠与**共享唯一 μ**、容器随 ``nspin`` 加一层自旋轴。
- ``driver._density``：``_split_density_equally``（ζ=0 均分播种/重构）与 ``_calc_rho_from_bands``
  的逐通道累加（每次 ``calc_rho_from_wfc_spin`` 调用走 (nspin,nbands,npt) 规整张量）。
- ``driver._energy``：``Σ_σ`` 三项 k-求和能量 + ``∫ρv_xc = Σ_σ∫ρ_σ v_xc^σ`` + ``E_xc`` 用总密度。
- ``driver._setup``：注入点缺省值随 ``nspin`` 解析、磁矩播种的物理上限校验（播种本体见
  BL-spin-06b 的 :mod:`test_spin_magnetization`）。自旋 × 对称约化已由 ADR-0018 增补覆盖
  （磁群完整）：原来的「显式拒绝」钉已取代为接受/等价用例（磁群物理门的本体在
  :mod:`test_spin_symmetry`）。

期望值来源（不是实现自证）：

- **ζ=0 端到端退化硬门**（本卡唯一可靠物理锚点）：``nspin=2`` + 零初始磁矩 ⇒ 全程
  ``ρ_up ≡ ρ_down`` ⇒ 总能量 / 密度 / 电荷 / 占据（× degeneracy）/ μ 与 ``nspin=1`` 一致。
  实测差（Si 金刚石，本文件容差来源）：``|ΔE| ≤ 2.3e-10 Ha``、``Δρ ≤ 1.8e-9``（矩阵自由路径被
  Davidson 逐带收敛判据放大）、``|Δcharge| ≤ 3e-14``、``|Δε| ≤ 8.2e-11``、``|Δμ| ≤ 1.3e-11``。
  容差取 ``1e-8`` 量级（留两个量级余量，仍比任何错通道/漏 Σ_σ 的 O(1e-2) 小 6 个量级）。
- 手算锚点（占据/密度/能量步）：小合成数组上的显式数值（不是重跑同一公式）。
- ``nspin=1`` 向后兼容：返回键的形状/类型与既有契约一致（``rho_spin=None``、``total_moment=0``）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_spin_driver.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    BOHR_PER_ANGSTROM,
    EigensolverStrategy,
    HARTREE_TO_EV,
    calc_exc_vxc_lda_pz,
    calc_exc_vxc_lda_spin,
    calc_rho_from_wfc,
    calc_rho_from_wfc_spin,
    libxc,
    run,
)
from adm.scf.occupation import calc_occ_fermi_entropy  # noqa: E402
from adm.scf.driver import (  # noqa: E402
    _calc_band_energy,
    _calc_energy_terms,
    _calc_kinetic_energy,
    _calc_occupation,
    _calc_rho_from_bands,
    _pad_spectra,
    _resolve_calc_exc_vxc,
    _resolve_calc_rho,
    _split_density_equally,
)

from adm.scf.driver._setup import _check_spin_seeding  # noqa: E402  (新门未进包命名空间)

from .conftest import si_input  # noqa: E402  (包级共享常量/体系 helper)

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：ζ=0 端到端用例跳过，合成数组用例仍跑
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: 小截断对照点（``ng = 65``）：稠密 ``eigh`` 廉价，两条策略在同一体系上都能跑满 SCF。
GOLDEN_CUTOFF_HARTREE = 3.0
SI_SMEARING_SIGMA = 0.02
#: ζ=0 退化硬门容差（实测见模块 docstring：|ΔE| ≤ 2.3e-10、Δρ ≤ 1.8e-9、|Δε| ≤ 8.2e-11）。
TOL_ZETA0_ENERGY = 1e-8
TOL_ZETA0_DENSITY = 1e-7
TOL_ZETA0_SPECTRUM = 1e-8
#: ζ=0 自旋力退化容差（eV/Å）：拼接 KB 带的求和顺序 + libxc 自旋/非极化路径舍入（~1e-16）。
TOL_ZETA0_FORCE_EV_PER_ANGSTROM = 1e-4
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM


def _no_occupation_kernel(*args, **kwargs):
    """``σ = 0`` 不该调用的展宽 kernel（调用即测试失败）。"""
    raise AssertionError("smearing_sigma=0 不应调用 calc_occ_fermi_entropy")


# --------------------------------------------------------------------- 占据：自旋轴 + degeneracy


def test_fixed_occupation_uses_per_channel_degeneracy_and_nesting():
    """``σ = 0``：每通道每带 ``2/nspin``（nspin=1 逐位仍是 2.0），容器随 nspin 加一层自旋轴。"""
    evals_all = [np.array([-0.5, 0.1, 0.9]), np.array([-0.4, 0.2, 1.0])]
    weights = np.array([0.5, 0.5])
    legacy = _calc_occupation(
        evals_all, 4, 2, 0.0, "fermi-dirac", weights, _no_occupation_kernel, 1
    )
    assert [list(values) for values in legacy[0]] == [[2.0, 2.0], [2.0, 2.0]]
    assert legacy[1] == [2, 2] and legacy[2] is None and legacy[3] == 0.0

    nested = _calc_occupation(
        [evals_all, evals_all], 4, 2, 0.0, "fermi-dirac", weights, _no_occupation_kernel, 2
    )
    occupations, number_of_bands, fermi_energy, entropy = nested
    assert len(occupations) == len(number_of_bands) == 2
    for ispin in range(2):
        # 漏 degeneracy（仍写 2.0）会让每通道 4 个电子、总电荷翻倍。
        assert [list(values) for values in occupations[ispin]] == [[1.0, 1.0], [1.0, 1.0]]
        assert number_of_bands[ispin] == [2, 2]
    assert fermi_energy is None and entropy == 0.0


def test_pad_spectra_stacks_both_channels_into_one_tensor():
    """展宽张量：``nspin=1`` 首轴 1（既有契约）、``nspin=2`` 首轴 2，各 k 的 ``ng`` 差异照旧 pad。"""
    one = [np.array([1.0, 2.0]), np.array([1.5, 2.5, 3.5])]
    spectrum, valid = _pad_spectra(one)
    assert spectrum.shape == (1, 2, 3) and valid.shape == spectrum.shape
    assert np.array_equal(spectrum[0, 0, :2], one[0])
    assert np.isnan(spectrum[0, 0, 2]) and not valid[0, 0, 2]
    assert np.count_nonzero(valid) == 5

    spectrum_spin, valid_spin = _pad_spectra([one, one], 2)
    assert spectrum_spin.shape == (2, 2, 3)
    # pad 位是 nan：逐位比较须允许 nan 相等（有效位仍按原值比较）。
    assert np.array_equal(spectrum_spin[0], spectrum[0], equal_nan=True)
    assert np.array_equal(spectrum_spin[1], spectrum[0], equal_nan=True)
    assert np.array_equal(valid_spin[0], valid[0]) and np.array_equal(valid_spin[1], valid[0])


def test_smearing_occupation_shares_one_fermi_level_across_channels():
    """``σ > 0``：两通道谱进同一张量 ⇒ kernel 用**唯一** μ 定两通道占据，总占据 = 总电子数。"""
    spectrum = np.array(
        [
            [[-1.0, -0.2], [-0.9, -0.1]],  # 通道 up：k0 / k1
            [[-0.8, 0.0], [-0.7, 0.1]],  # 通道 down：整体更高（少数自旋）
        ]
    )
    weights = np.array([0.5, 0.5])
    valid = np.ones(spectrum.shape, dtype=bool)
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
        spectrum, 2.0, 0.1, nspin=2, kweights=weights, valid_bands=valid
    )
    assert occupation.shape == spectrum.shape
    # 唯一 μ ⇒ 两通道**合计** 2 个电子；通道各自不必是 1（同一 μ 下占据差即磁矩）。
    per_channel = [float(weights @ occupation[ispin].sum(axis=1)) for ispin in range(2)]
    assert per_channel[0] + per_channel[1] == pytest.approx(2.0, abs=1e-10)
    assert per_channel[0] > per_channel[1]  # 通道 up 谱更低 ⇒ 电子更多（少数自旋是 down）
    assert entropy > 0.0

    # 驱动层：容器多一层自旋轴（[ispin][ik]），且每个通道各自的分数占据与 kernel 切片一致。
    evals_all = [[spectrum[ispin, ik] for ik in range(2)] for ispin in range(2)]
    occupations, counts, mu, entropy_driver = _calc_occupation(
        evals_all, 2.0, 1, 0.1, "fermi-dirac", weights, calc_occ_fermi_entropy, 2
    )
    assert mu == pytest.approx(fermi_energy, rel=0.0, abs=1e-15)
    assert entropy_driver == pytest.approx(entropy, rel=0.0, abs=1e-15)
    for ispin in range(2):
        for ik in range(2):
            assert np.array_equal(occupations[ispin][ik], occupation[ispin, ik])
            assert counts[ispin][ik] == int(np.count_nonzero(occupation[ispin, ik]))


# --------------------------------------------------------------------- 密度：均分播种 + 逐通道累加


def test_split_density_equally_halves_channels_exactly():
    """ζ=0 播种/重构：``(npt,) → (npt,nspin)``，两通道逐位相等且和为总密度（2 的幂，无舍入）。"""
    total = np.linspace(0.0, 3.0, 7)
    spin = _split_density_equally(total, 2)
    assert spin.shape == (7, 2)
    assert np.array_equal(spin[:, 0], spin[:, 1])
    assert np.array_equal(spin.sum(axis=-1), total)
    assert np.array_equal(_split_density_equally(total, 1)[:, 0], total)


def _synthetic_basis(sphere_index, kinetic):
    """最小 k 基：球内索引 + 动能对角（``_calc_rho_from_bands``/能量步骤只用到这两项）。"""
    return {
        "ng": len(sphere_index),
        "sphere_index": np.asarray(sphere_index, dtype=np.intp),
        "kinetic": np.asarray(kinetic, dtype=np.float64),
    }


def test_density_accumulates_each_spin_channel_with_its_own_occupation():
    """逐通道累加：每通道等于用该通道系数单独调 :func:`calc_rho_from_wfc` 的结果（逐位）。"""
    rng = np.random.default_rng(20261206)
    grid_shape = (2, 2, 2)
    npt = 8
    volume = 1.0
    basis = _synthetic_basis([0, 2, 5], [0.5, 1.5, 2.5])
    coefficients = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    # 两通道占据带数不同（展宽时按通道各自下溢）：通道 1 只占 1 个带，验证零填充不贡献密度。
    evecs_all = [[coefficients, coefficients], [coefficients, coefficients]]
    occupations = [[np.array([1.0, 0.5]), np.array([0.8, 0.0])],
                   [np.array([0.0, 0.0]), np.array([0.25, 0.0])]]
    number_of_bands = [[2, 1], [0, 1]]
    weights = np.array([0.75, 0.25])

    rho_spin = _calc_rho_from_bands(
        [basis, basis], evecs_all, occupations, number_of_bands, weights, volume, npt,
        grid_shape, calc_rho_from_wfc_spin, 2,
    )
    assert rho_spin.shape == (npt, 2)

    for ispin in range(2):
        channel = np.zeros((coefficients.shape[1], npt), dtype=np.complex128)
        channel[:, basis["sphere_index"]] = coefficients.T
        expected = np.zeros(npt)
        for ik in range(2):
            nband = number_of_bands[ispin][ik]
            if nband == 0:  # 该通道该 k 无占据带（展宽下溢）：贡献恰为 0，不调 kernel
                continue
            expected += weights[ik] * calc_rho_from_wfc(
                channel[:nband], occupations[ispin][ik][:nband], volume, grid_shape
            )
        assert np.array_equal(rho_spin[:, ispin], expected)

    # 单通道路径（nspin=1）逐位仍是既有表达式：占据 2.0 的通道 = 2 × 占据 1.0 的通道。
    legacy = _calc_rho_from_bands(
        [basis], [coefficients], [np.array([2.0, 1.0])], [2], np.array([1.0]), volume, npt,
        grid_shape, calc_rho_from_wfc, 1,
    )
    single = _calc_rho_from_bands(
        [basis], [[coefficients], [coefficients]], [[np.array([1.0, 0.5])]] * 2, [[2]] * 2,
        np.array([1.0]), volume, npt, grid_shape, calc_rho_from_wfc_spin, 2,
    )
    assert legacy.shape == (npt,)
    assert np.array_equal(legacy, 2.0 * single[:, 0])
    assert np.array_equal(single[:, 0], single[:, 1])


# --------------------------------------------------------------------- 能量：Σ_σ 与总密度 E_xc


def test_kinetic_and_band_energy_sum_the_spin_channels():
    """``T_s``/``E_band`` 按通道求和（占据已含 degeneracy）：两通道相同 ⇒ 单通道手算值的 2 倍。"""
    basis = _synthetic_basis([0, 1, 2], [0.0, 2.0, 4.0])
    evecs = np.eye(3, dtype=np.complex128)  # 每个带一个平面波，⟨T⟩ = kinetic_n（手算 0/2/4）
    evecs_all = [[evecs], [evecs]]
    occupations = [[np.array([1.0, 1.0, 1.0])], [np.array([1.0, 1.0, 1.0])]]
    number_of_bands = [[3], [3]]
    weights = np.array([1.0])

    assert _calc_kinetic_energy(
        [basis], evecs_all, occupations, number_of_bands, weights, 2
    ) == 12.0
    assert _calc_kinetic_energy([basis], evecs_all[0], occupations[0], [3], weights, 1) == 6.0

    evals_all = [[np.array([1.0, 2.0, 4.0])], [np.array([1.0, 2.0, 4.0])]]
    assert _calc_band_energy(evals_all, occupations, number_of_bands, weights, 2) == 14.0
    assert _calc_band_energy(evals_all[0], occupations[0], [3], weights, 1) == 7.0


def test_energy_terms_sum_rho_vxc_over_channels_and_use_total_density_for_xc():
    """``∫ρv_xc = Σ_σ∫ρ_σ v_xc^σ``；``E_xc`` 用**总**密度（逐通道乘会双计），手算对照。"""
    rho_grid = np.array([[3.0, 4.0], [0.5, 0.25]])  # (npt=2, nspin=2)：[..., 0] = ρ_up
    rho_total_grid = np.array([[1.0, 2.0], [0.25, 0.125]])  # ρ_σ + ρ_core/2
    vxc_grid = np.array([[1.0, 0.5], [0.5, 1.0]])
    exc_grid = np.array([0.5, 0.25])
    terms, total, free = _calc_energy_terms(
        rho_g=np.array([1.0, 0.5]),
        vh_g=np.array([1.0, 1.0]),
        vloc_g=np.array([2.0, -1.0]),
        rho_grid=rho_grid,
        rho_total_grid=rho_total_grid,
        exc_grid=exc_grid,
        vxc_grid=vxc_grid,
        volume=8.0,
        cell_volume_per_point=2.0,
        kinetic_energy=1.0,
        nonlocal_energy=2.0,
        band_energy=3.0,
        ewald_energy=4.0,
        entropy=0.0,
        smearing_sigma=0.0,
    )
    # Σ_σ ρ_σ v_xc^σ = 3·1 + 4·0.5 + 0.5·0.5 + 0.25·1 = 5.5（两通道都要算）
    assert terms["rho_vxc"] == pytest.approx(2.0 * 5.5, rel=1e-15)
    # E_xc = ∫(ρ_up+ρ_down)·ε_xc：逐点按通道求和（[..., 0] + [..., 1]），不是取某一条通道。
    total_density = rho_total_grid.sum(axis=-1)  # [3.0, 0.375]
    assert terms["xc"] == pytest.approx(2.0 * np.sum(total_density * exc_grid), rel=1e-15)
    # 用**价**密度（ρ_val 行和，混入的两通道和与 ρ_total 不同）会得到另一个数：钉住 XC 输入的来源。
    valence_density = rho_grid.sum(axis=-1)  # [7.0, 0.75]
    assert terms["xc"] != pytest.approx(2.0 * np.sum(valence_density * exc_grid))
    assert total == pytest.approx(1.0 + 12.0 + 6.0 + terms["xc"] + 2.0 + 4.0, rel=1e-15)
    assert free == pytest.approx(total, rel=0.0)  # σ = 0 ⇒ F ≡ E


# --------------------------------------------------------------------- 注入点解析 / 对称组合门


def test_injection_defaults_are_resolved_by_xc_and_nspin():
    """``None`` 缺省值随 ``xc`` × ``nspin`` 解析；显式注入原样透传（不静默替换用户 kernel）。

    GGA（``xc="pbe"``）一维的具体核选择见 :mod:`test_gga_driver`（BL-spin-08）。
    """
    assert _resolve_calc_exc_vxc(None, 1, "lda_pz") is calc_exc_vxc_lda_pz
    assert _resolve_calc_exc_vxc(None, 2, "lda_pz") is calc_exc_vxc_lda_spin
    assert _resolve_calc_rho(None, 1) is calc_rho_from_wfc
    assert _resolve_calc_rho(None, 2) is calc_rho_from_wfc_spin

    custom = lambda rho: (rho, rho)  # noqa: E731  (测试替身)
    assert _resolve_calc_exc_vxc(custom, 2, "lda_pz") is custom
    assert _resolve_calc_rho(custom, 1) is custom


@needs_libxc
def test_spin_seeding_is_implemented_since_bl_spin_06b():
    """磁矩播种（BL-spin-06b）：06a 的显式拒绝已移除，合法播种不再报错（物理见 test_spin_magnetization）。"""
    _check_spin_seeding(1, None, np.array([4.0]))  # 非磁照旧
    _check_spin_seeding(1, np.zeros(2), np.array([4.0, 4.0]))  # nspin=1 零磁矩不触发（非零已由输入层拒绝）
    _check_spin_seeding(2, None, np.array([4.0]))  # 自旋 + 无播种（ζ=0）照旧
    _check_spin_seeding(2, np.array([0.5, -0.5]), np.array([4.0, 4.0]))  # 合法播种通过
    # 端到端：驱动 setup 边界不再拒绝播种（跑到第 1 步即返回，物理锚点在 06b 的测试模块）。
    result = run(
        si_input(nspin=2, initial_magnetization=[0.5, -0.5], cutoff=GOLDEN_CUTOFF_HARTREE),
        max_iter=1,
        eigensolver=EigensolverStrategy.DENSE,
    )
    assert result["n_iterations"] == 1 and result["converged"] is False


@needs_libxc
def test_spin_scf_runs_with_explicit_none_initial_magnetization():
    """``nspin=2`` + ``initial_magnetization=None`` 正常走 ζ=0 对称 SCF（``total_moment`` 恰为 0）。"""
    data = dict(cutoff=GOLDEN_CUTOFF_HARTREE, nspin=2, initial_magnetization=None)
    result = run(si_input(**data), max_iter=200)
    assert result["converged"] is True
    assert result["total_moment"] == 0.0
    assert result["charge"] == pytest.approx(result["n_electrons"], rel=1e-10)


@needs_libxc
def test_spin_with_symmetry_reduction_is_accepted():
    """自旋 × 对称约化**已验收**（ADR-0018 增补 D1–D11）：取代原「显式拒绝」钉，禁新旧共存。

    机制 G 取代闭合：原来的「自旋 + 对称约化」显式拒绝分支已删除（ADR-0018 增补 D9），
    ``nspin=2`` + ``use_symmetry=True`` 走磁群路（非磁 ζ=0 退化全空间群＋Θ；磁序走 Shubnikov
    磁群）。磁群 op 集/折叠/等价门在 :mod:`test_spin_symmetry`；此处只钉「入口接受 + ir-k 容器
    结构 + Γ-only 理想位力被投影」三条边界事实（实测：能量与全网格差 1.3e-7 Ha，力 9.2e-3 → 0）。
    """
    result = run(
        si_input(nspin=2, cutoff=GOLDEN_CUTOFF_HARTREE), max_iter=200, use_symmetry=True
    )
    assert result["converged"] is True
    assert set(result["kpoints"]) == {
        "kmesh", "nk", "nk_full", "k_fractional", "k_cart", "weights", "orbit_sizes",
        "mapping", "n_ops_used",
    }
    assert result["kpoints"]["nk"] == 1  # Γ-only 折叠后仍 1 k
    assert np.sum(result["kpoints"]["weights"]) == pytest.approx(1.0, abs=1e-14)
    assert result["total_moment"] == 0.0
    assert np.array_equal(result["rho_spin"][..., 0], result["rho_spin"][..., 1])
    assert result["charge"] == pytest.approx(result["n_electrons"], rel=1e-10)
    # 理想位力：全网格留 aliasing 残力（实测 9.2e-3 eV/Å），对称路径经投影清零。
    assert np.max(np.abs(result["forces"])) * EV_PER_HARTREE_BOHR < 1e-9
    plain = run(
        si_input(nspin=2, cutoff=GOLDEN_CUTOFF_HARTREE), max_iter=200, use_symmetry=False
    )
    assert np.max(np.abs(plain["forces"])) * EV_PER_HARTREE_BOHR > 1e-3
    assert result["energy"] == pytest.approx(plain["energy"], rel=0.0, abs=1e-5)


# --------------------------------------------------------------------- 端到端：ζ=0 退化硬门


@pytest.mark.parametrize(
    "eigensolver,cutoff",
    [(EigensolverStrategy.MATRIX_FREE, 8.0), (EigensolverStrategy.DENSE, GOLDEN_CUTOFF_HARTREE)],
)
@needs_libxc
def test_zeta0_spin_scf_degenerates_to_nspin1(eigensolver, cutoff):
    """ζ=0 端到端硬门：``nspin=2``（零初始磁矩）与 ``nspin=1`` 的能量/密度/电荷/谱一致。

    degeneracy 自动补偿（每通道占据 1 ⇒ 总占据仍 2）：ζ=0 时两通道势逐位相同、总密度不折半。
    返回契约另钉：``rho_spin`` 两通道逐位相等、``total_moment`` 恰为 0、``forces`` 是 (natom, 3)
    且退化到 ``nspin=1`` 的力（BL-spin-07：总密度 + 平均 ``v_xc`` + 拼接 KB 带 ⇒ 容差级）。
    """
    # 线程归约序/收敛噪声：默认 SCF 收敛门 1e-8 下，1 线程 BLAS 归约序使 nspin=1/2 收敛轨迹分叉
    # （迭代 22 vs 18），原差 1.119e-8 > TOL_ZETA0_ENERGY=1e-8（12 线程下 22 vs 22 差 8.5e-10）。
    # 收紧该测试的收敛门（不改断言容差）：实测 1 线程差 5.48e-11、12 线程差 9.08e-12。
    options = dict(
        max_iter=200,
        eigensolver=eigensolver,
        tol_drho=1e-10,
        tol_energy=1e-10,
    )
    reference = run(si_input(cutoff=cutoff, nspin=1), **options)
    spin = run(si_input(cutoff=cutoff, nspin=2), **options)

    assert spin["converged"] is True and reference["converged"] is True
    assert spin["energy"] == pytest.approx(reference["energy"], rel=0.0, abs=TOL_ZETA0_ENERGY)
    assert spin["free_energy"] == pytest.approx(
        reference["free_energy"], rel=0.0, abs=TOL_ZETA0_ENERGY
    )
    assert spin["entropy"] == reference["entropy"] == 0.0
    assert spin["fermi_energy"] is None and reference["fermi_energy"] is None
    assert float(np.max(np.abs(spin["rho_grid"] - reference["rho_grid"]))) < TOL_ZETA0_DENSITY
    assert spin["charge"] - reference["charge"] == pytest.approx(0.0, abs=1e-10)
    assert spin["charge"] == pytest.approx(spin["n_electrons"], rel=1e-10)

    # ρ_up ≡ ρ_down（ζ=0 逐位，硬门前置），总密度是通道和（返回的 rho_grid 语义）。
    assert np.array_equal(spin["rho_spin"][..., 0], spin["rho_spin"][..., 1])
    assert np.array_equal(spin["rho_spin"].sum(axis=-1), spin["rho_grid"])
    assert spin["total_moment"] == 0.0
    # 自旋力（BL-spin-07）在 ζ=0 退化到 nspin=1：形状同一、逐分量在容差内（实测 < 1e-9 eV/Å，
    # 见 test_spin_forces 的专用门槛与容差来源）。
    assert spin["forces"].shape == reference["forces"].shape == (2, 3)
    assert np.all(np.isfinite(spin["forces"]))
    assert np.max(np.abs(spin["forces"] - reference["forces"])) * EV_PER_HARTREE_BOHR < (
        TOL_ZETA0_FORCE_EV_PER_ANGSTROM
    )

    # 谱逐通道退化到 nspin=1；占据乘回 degeneracy（×2）后与 nspin=1 一致。
    assert len(spin["evals"]) == len(spin["occupation"]) == 2
    for ispin in range(2):
        assert np.array_equal(spin["evals"][0], spin["evals"][1])
        difference = float(np.max(np.abs(spin["evals"][ispin] - reference["evals"])))
        assert difference < TOL_ZETA0_SPECTRUM
        assert np.allclose(2.0 * spin["occupation"][ispin], reference["occupation"], atol=1e-10)


@needs_libxc
def test_zeta0_spin_scf_with_smearing_shares_the_fermi_level():
    """``σ > 0`` 自旋：两通道共享唯一 μ，分数占据 × degeneracy 与 nspin=1 一致、熵同量级。"""
    data = dict(kmesh=(2, 2, 2), cutoff=GOLDEN_CUTOFF_HARTREE)
    options = dict(max_iter=200, smearing_sigma=SI_SMEARING_SIGMA)
    reference = run(si_input(nspin=1, **data), **options)
    spin = run(si_input(nspin=2, **data), **options)

    assert reference["fermi_energy"] is not None and spin["fermi_energy"] is not None
    # 共享唯一 μ：两通道谱进同一张量、同一次 brentq（ADR-0032 决策1a）。
    assert spin["fermi_energy"] == pytest.approx(reference["fermi_energy"], abs=1e-8)
    assert spin["entropy"] == pytest.approx(reference["entropy"], abs=1e-7)
    assert spin["energy"] == pytest.approx(reference["energy"], rel=0.0, abs=TOL_ZETA0_ENERGY)
    assert spin["charge"] == pytest.approx(spin["n_electrons"], rel=1e-10)
    assert spin["total_moment"] == 0.0
    for ispin in range(2):
        assert np.allclose(
            2.0 * np.concatenate([np.asarray(occ) for occ in spin["occupation"][ispin]]),
            np.concatenate([np.asarray(occ) for occ in reference["occupation"]]),
            atol=1e-8,
        )


# --------------------------------------------------------------------- 返回契约：nspin=1 加法兼容


@needs_libxc
def test_nspin1_return_contract_is_additively_extended(si_scf):
    """``nspin=1`` 既有键（形状/类型/阈值）不变；自旋键是加法扩展（``None`` / ``0.0``）。"""
    assert si_scf["rho_spin"] is None
    assert si_scf["total_moment"] == 0.0
    assert isinstance(si_scf["evals"], np.ndarray) and si_scf["evals"].ndim == 1
    assert si_scf["occupation"].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert si_scf["forces"].shape == (2, 3)
    assert si_scf["rho_grid"].shape == (si_scf["pws"]["npt"],)
    # 既有键集合保持（自旋只新增两个键，不删/不改名）。
    assert {"rho_grid", "rho_spin", "total_moment", "energy", "forces"} <= set(si_scf)
    assert _assemble_result_key_contract(si_scf)


def _assemble_result_key_contract(result):
    """返回键集合的最后一道护栏：既有契约键一个都不能少。"""
    legacy = {
        "energy", "free_energy", "entropy", "fermi_energy", "energy_terms", "forces", "evals",
        "occupation", "kpoints", "drho_history", "energy_history", "n_iterations", "converged",
        "charge", "rho_grid", "n_electrons", "pws", "config",
    }
    return legacy <= set(result)
