"""自旋 SCF **磁矩自洽涌现**（BL-spin-06b；ADR-0032 决策1a/3/6，ADR-0008，ADR-0025）。

被测（**驱动层**：播种破对称 / 总密度+磁矩双 α 混合 / 磁矩残差并入收敛 / 开壳层占据）：

- ``driver._setup``：``_magnetization_structure_factor``（加权结构因子 ``S_m = Σ_a e^{-iG·R_a}ζ_a``）、
  ``_check_spin_seeding``（``|m_a| ≤ Z_κ(a)`` 逐原子上限）、``_check_occupied_bands`` /
  ``_calc_number_of_bands``（``nspin=2`` 解偶数约束、每通道 ``ceil(N_e/2)`` 带）。
- ``driver._density``：``_split_density_by_magnetization``（``ρ_up = (ρ_total+m)/2``、
  ``ρ_down = ρ_total − ρ_up``；``m = 0`` 逐位退化 ``_split_density_equally``）与
  ``_split_total_and_magnetization``（逆变换，混合两路的入口）。
- ``driver._convergence``：``_calc_spin_drho``（磁矩残差并入收敛判据）。
- ``driver.run``：播种 / 双 α 混合 / H 真磁收敛门的端到端行为。

期望值来源（**独立外部钉死**，不是实现自证）：

- **播种解析锚点**：``∫(ρ_up − ρ_down)dr = Σ_a m_a``（``G = 0`` 处径向形状因子
  ``∫4πr²ρdr = z_valence``，故 ``S_m(0) = Σ_a m_a/z_valence``）。实测残差（赝势径向网格的
  离散化精度）：Si 金刚石 FM ``[0.5, 0.5]`` → ``1.0000000000037``（误差 3.7e-12）；
  H 单原子 ``[1.0]`` → ``0.9999990759``（误差 9.2e-7）。容差取 ``1e-5``。
- **总密度守恒**：``ρ_up + ρ_down`` 与种子总密度 ``ρ_total`` **逐位**相等（构造保证：
  ``ρ_down := ρ_total − ρ_up``），``m = 0`` 时整对密度**逐位**等于均分。
- **H 真磁门**（1 电子全极化，LDA 解析上 moment = 1 μ_B）：6 Å 立方盒 / 12 Ha / Γ /
  ``σ = 0.005 Ha`` 实测 ``moment = 0.99999994``、``charge = 1.0000000000``、
  ``∫ρ_down dr = 3.03e-8``、``max ρ_down = 1.8e-9``、10 步收敛（末步 ``drho = 9.0e-9``）。
  ``σ = 0.02`` 时同一体系停在 ``moment ≈ 0.93``（有限温熵项的真实极小），故门用 ``σ = 0.005``。
- **Si 非磁弛豫**：播种 ``[0.5, 0.5]`` / ``[1, -1]`` 后自洽解回到 ``moment ≈ 0``（非磁体系的
  物理极小），13 / 11 步收敛（DENSE + 3 Ha golden 配置）；这同时证明「种子不会钉住假磁矩」。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_spin_magnetization.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    EigensolverStrategy,
    libxc,
    run,
)
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.mixing import mix_rho  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.potential import calc_structure_factor  # noqa: E402
from adm.scf.driver import (  # noqa: E402
    _calc_drho,
    _calc_spin_drho,
    _mix_density,
    _split_density_by_magnetization,
    _split_density_equally,
    _split_total_and_magnetization,
)
from adm.scf.driver._setup import (  # noqa: E402  (新步骤函数未进包命名空间)
    _calc_number_of_bands,
    _check_occupied_bands,
    _check_spin_seeding,
    _magnetization_structure_factor,
    _rho_grid_from_structure_factor,
    _setup_initial_rho,
)

from .conftest import H_CUTOFF_HARTREE, h_input, si_input  # noqa: E402

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：端到端用例跳过，合成数组用例仍跑
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: golden 小截断（稠密 ``eigh`` 廉价）：播种/退化类端到端用例在同一体系上都跑满 SCF。
GOLDEN_CUTOFF_HARTREE = 3.0
#: H 真磁门的展宽（Ha）：远小于交换劈裂，占据仍近似整数（σ=0.02 会停在 moment≈0.93）。
H_SMEARING_SIGMA = 0.005
#: 播种解析锚点容差（赝势径向网格离散化决定，实测 3.7e-12 / 9.2e-7）。
TOL_SEED_MOMENT = 1e-5


def _seeded_spin_density(data):
    """复现驱动 setup 的播种：``ρ_total`` 与 ``ρ_mag`` 各一次赝密度叠加，再按 (ρ_total, m) 拆分。

    ``data`` 须已含 ``nspin=2`` 与 ``initial_magnetization``（契约见 :mod:`adm.scf.input`）。
    返回 ``(density (npt,2), total (npt,), cell_volume_per_point)``。
    """
    config = prepare_input(data)
    pseudopotential = read_upf(config["pp_path"])
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    positions = config["atom_positions"]
    mesh = pseudopotential["mesh"]
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    structure_factor = calc_structure_factor(pws["g_cart"], positions)
    z_valence = float(pseudopotential["header"]["z_valence"])
    total = _setup_initial_rho(
        [structure_factor], [pseudopotential], pws["volume"], pws["grid_shape"], g_norm
    )
    factors = _magnetization_structure_factor(
        pws["g_cart"], positions, config["initial_magnetization"], z_valence
    )
    moment = _rho_grid_from_structure_factor(
        factors, mesh, pseudopotential, pws["volume"], pws["grid_shape"], g_norm
    )
    density = _split_density_by_magnetization(total, moment, 2)
    return density, total, pws["volume"] / pws["npt"]


# --------------------------------------------------------------------- 加权结构因子


def test_magnetization_structure_factor_is_the_zeta_weighted_atom_sum():
    """``S_m(G) = Σ_a e^{-iG·R_a}·(m_a/z_valence)``：G=0 是 Σζ、AFM 相消、ζ=0 恰为零。"""
    positions = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    g_cart = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    ferromagnetic = _magnetization_structure_factor(g_cart, positions, [1.0, 1.0], 4.0)
    assert ferromagnetic[0] == pytest.approx(2 * 0.25, rel=0, abs=1e-15)  # G=0：Σ m_a/z = 0.5
    # G≠0：e^{-iG·R} = [1, e^{-2i}]，故 Σ = ζ·(1 + e^{-2i})。
    assert ferromagnetic[1] == pytest.approx(0.25 * (1.0 + np.exp(-2.0j)), rel=0, abs=1e-15)

    antiferromagnetic = _magnetization_structure_factor(g_cart, positions, [1.0, -1.0], 4.0)
    assert antiferromagnetic[0] == pytest.approx(0.0, abs=1e-15)  # G=0 总磁矩为零
    assert abs(antiferromagnetic[1]) > 0.1  # 但局域破对称：G≠0 分量非零

    zero = _magnetization_structure_factor(g_cart, positions, [0.0, 0.0], 4.0)
    assert np.array_equal(zero, np.zeros(g_cart.shape[0]))  # ζ=0 恰为零（逐位）

    with pytest.raises(ValueError, match="initial_magnetization"):
        _magnetization_structure_factor(g_cart, positions, [1.0], 4.0)


def test_spin_seeding_validates_the_per_atom_physical_upper_bound_only():
    """``|m_a| ≤ Z_κ(a)``（逐原子上限）：越界 ValueError（非物理负权重），界内（含满极化）通过。"""
    _check_spin_seeding(1, None, np.array([4.0]))
    _check_spin_seeding(2, None, np.array([1.0]))
    _check_spin_seeding(2, np.array([1.0]), np.array([1.0]))  # 满极化（H：ζ=1，下通道权重恰 0）
    _check_spin_seeding(2, np.array([-1.0]), np.array([1.0]))  # 反向满极化
    with pytest.raises(ValueError, match="Z_kappa"):
        _check_spin_seeding(2, np.array([1.5]), np.array([1.0]))
    with pytest.raises(ValueError, match="Z_kappa"):
        _check_spin_seeding(2, np.array([0.5, -5.0]), np.array([4.0, 4.0]))


# --------------------------------------------------------------------- 拆分 / 重组


def test_split_density_by_magnetization_inverts_the_split_and_conserves_the_total():
    """``(ρ_total, m) → (ρ_up, ρ_down)``：m 复现到 1 ulp、总密度**逐位**守恒、m=0 逐位退化均分。"""
    total = np.linspace(0.0, 3.0, 7) + 0.1
    moment = np.array([0.4, -0.2, 0.0, 0.05, -0.9, 0.3, 1e-17])

    density = _split_density_by_magnetization(total, moment, 2)
    assert density.shape == (7, 2)
    # 总密度守恒逐位（构造：ρ_down := ρ_total − ρ_up）：混合每步重组都必须守这一条。
    assert np.array_equal(density.sum(axis=-1), total)
    # 磁矩只带一个舍入（≤ 1 ulp）：ρ_up − ρ_down 复现输入的 m。
    recovered = density[..., 0] - density[..., 1]
    assert np.all(np.abs(recovered - moment) <= 2 * np.spacing(np.max(np.abs(moment))))

    # 逆变换：同时拆出 ρ_total 与 m（混合两路的入口）。
    total_again, moment_again = _split_total_and_magnetization(density)
    assert np.array_equal(total_again, total)
    assert np.array_equal(moment_again, recovered)

    # m = 0 / None 逐位退化均分（ζ=0 硬门的一部分）。
    zeros = np.zeros_like(total)
    assert np.array_equal(
        _split_density_by_magnetization(total, zeros, 2), _split_density_equally(total, 2)
    )
    assert np.array_equal(
        _split_density_by_magnetization(total, None, 2), _split_density_equally(total, 2)
    )

    with pytest.raises(ValueError, match="magnetization must be"):
        _split_density_by_magnetization(total, moment[:-1], 2)
    with pytest.raises(ValueError, match="nspin=2"):
        _split_density_by_magnetization(total, moment, 1)
    with pytest.raises(ValueError, match="rho_spin must be"):
        _split_total_and_magnetization(np.zeros(7))


@pytest.mark.slow
def test_spin_seeded_density_has_the_analytic_total_moment():
    """播种锚点：``∫(ρ_up − ρ_down)dr = Σ_a m_a``（容差 1e-5）、总密度逐位守恒、ζ=0 逐位均分。"""
    cases = [
        ("Si FM", si_input(nspin=2, initial_magnetization=[0.5, 0.5]), 1.0),
        ("Si AFM", si_input(nspin=2, initial_magnetization=[1.0, -1.0]), 0.0),
        ("H full", h_input(nspin=2, initial_magnetization=[1.0]), 1.0),
    ]
    for name, data, target in cases:
        density, total, cell_volume_per_point = _seeded_spin_density(data)
        moment = cell_volume_per_point * np.sum(density[..., 0] - density[..., 1])
        assert moment == pytest.approx(target, abs=TOL_SEED_MOMENT), name
        # 总密度守恒（逐位）+ 两通道非负（权重 (1±ζ)/2 ∈ [0,1]）。
        assert np.array_equal(density.sum(axis=-1), total), name
        assert np.all(density >= -1e-30), name

    # 满极化播种（H，ζ=1）：上通道就是总密度、下通道恰为零（逐位）——真磁门的起点。
    density, total, _ = _seeded_spin_density(
        h_input(nspin=2, initial_magnetization=[1.0])
    )
    assert np.array_equal(density[..., 0], total)
    assert np.all(density[..., 1] == 0.0)

    # 零播种（nspin=2 显式给 0）：逐位等于均分（ζ=0 硬门）。
    zero_density, zero_total, _ = _seeded_spin_density(
        si_input(nspin=2, initial_magnetization=[0.0, 0.0])
    )
    assert np.array_equal(zero_density, _split_density_equally(zero_total, 2))
    assert np.array_equal(zero_density[..., 0], zero_density[..., 1])


# --------------------------------------------------------------------- 开壳层 / 带数


def _synthetic_bases(ng, nk=1):
    """``ng`` 个平面波的合成 k 基（占据带数校验只看 ``ng``）。"""
    return [{"ng": ng} for _ in range(nk)]


_kpoints = {"k_cart": np.zeros((1, 3))}


def test_occupied_bands_opens_the_shell_only_for_spin():
    """``nspin=1`` 保持闭壳层（奇电子拒绝且消息不变）；``nspin=2`` 解偶数约束、每通道 ``ceil(N_e/2)``。"""
    bases = _synthetic_bases(8)
    assert _check_occupied_bands(8.0, bases, _kpoints) == 4  # nspin=1 默认逐位不变
    with pytest.raises(ValueError, match="closed-shell only"):
        _check_occupied_bands(1.0, bases, _kpoints)

    assert _check_occupied_bands(8.0, bases, _kpoints, 2, 0.0) == 4  # 偶数：与 N_e/2 相同
    assert _check_occupied_bands(1.0, bases, _kpoints, 2, 0.01) == 1  # 开壳层 + 展宽：ceil(0.5)
    assert _check_occupied_bands(3.0, bases, _kpoints, 2, 0.01) == 2  # ceil(1.5) = 2
    # σ=0 的固定整数占据在奇电子下无解：拒绝并指向展宽（而不是静默少算电荷）。
    with pytest.raises(ValueError, match="smearing"):
        _check_occupied_bands(1.0, bases, _kpoints, 2, 0.0)


def test_number_of_bands_is_per_channel_and_unchanged_without_spin():
    """自动带数：``nspin=1`` 逐位不变；``nspin=2`` 每通道 ``ceil``（开壳层 +1 带余量）。"""
    assert _calc_number_of_bands(8.0, 0.0) == 4
    assert _calc_number_of_bands(8.0, 0.02) == 6  # ceil(1.4·4)
    assert _calc_number_of_bands(8.0, 0.02, nband=9) == 9  # 显式覆盖点

    assert _calc_number_of_bands(8.0, 0.0, nspin=2) == 4
    assert _calc_number_of_bands(8.0, 0.02, nspin=2) == 6
    # 1 电子（H）：每通道 1 个占据带，展宽余量给出 2 个（电荷守恒不依赖这项，但余量更稳）。
    assert _calc_number_of_bands(1.0, 0.0, nspin=2) == 1
    assert _calc_number_of_bands(1.0, 0.005, nspin=2) == 2


# --------------------------------------------------------------------- 收敛残差 / 双 α 混合


def test_spin_drho_takes_the_larger_of_density_and_moment_residuals():
    """收敛残差 = max(总密度残差, 磁矩残差)；``None``（单通道）逐位退回总密度残差。"""
    density_only = np.array([1.0, 0.0])
    moment_only = np.array([0.0, 1.0])
    zeros = np.zeros(2)
    volume = 2.0
    electrons = 4.0

    assert _calc_spin_drho(density_only, None, volume, electrons) == _calc_drho(
        density_only, volume, electrons
    )
    # 总密度不动、只磁矩变：仍必须给出非零残差（否则磁矩漂移会被判绿）。
    assert _calc_spin_drho(zeros, moment_only, volume, electrons) == pytest.approx(
        _calc_drho(moment_only, volume, electrons), rel=1e-15
    )
    assert _calc_spin_drho(density_only, moment_only, volume, electrons) == pytest.approx(
        np.sqrt(2.0) / 4.0, rel=1e-15
    )
    # ζ=0：磁矩残差恰为 0，max 逐位退回总密度残差（nspin=1 / 06a ζ=0 轨迹不变）。
    assert _calc_spin_drho(density_only, zeros, volume, electrons) == _calc_drho(
        density_only, volume, electrons
    )


def test_two_alpha_mixing_conserves_charge_and_degenerates_at_zero_moment():
    """总密度 / 磁矩两路各用一个 α（磁矩 m=0 时该路恒 0、重组逐位退化均分）。"""
    total_in = np.linspace(0.1, 0.9, 5)
    # 同电荷的新密度（差一个零均值扰动）：线性混合必须保持电荷。
    total_out = total_in + np.array([0.1, -0.1, 0.05, -0.05, 0.0])
    moment_in = np.array([0.3, 0.2, 0.1, 0.0, -0.1])
    moment_out = moment_in + np.array([0.05, -0.05, 0.02, -0.02, 0.0])

    new_total, _ = _mix_density(
        total_out, total_in, total_out - total_in, [], "linear", 0.4, 8, mix_rho
    )
    new_moment, _ = _mix_density(
        moment_out, moment_in, moment_out - moment_in, [], "linear", 0.3, 8, mix_rho
    )
    density = _split_density_by_magnetization(new_total, new_moment, 2)
    assert np.sum(density) == pytest.approx(np.sum(total_in), rel=0, abs=1e-15)
    assert np.array_equal(density.sum(axis=-1), new_total)  # 重组不破坏总密度

    # 两 α 独立：磁矩一路用 0.3 与用 0.4 给出不同结果（不是一个共享 α）。
    moment_shared, _ = _mix_density(
        moment_out, moment_in, moment_out - moment_in, [], "linear", 0.4, 8, mix_rho
    )
    assert not np.allclose(new_moment, moment_shared)

    # m ≡ 0（ζ=0）：磁矩一路混合恒 0（kernel 退化无损），重组逐位等于均分。
    zero_moment, _ = _mix_density(
        np.zeros(5), np.zeros(5), np.zeros(5), [], "linear", 0.3, 8, mix_rho
    )
    assert np.all(zero_moment == 0.0)
    assert np.array_equal(
        _split_density_by_magnetization(new_total, zero_moment, 2),
        _split_density_equally(new_total, 2),
    )


# --------------------------------------------------------------------- 端到端：真磁 / 退化


@pytest.mark.slow
@needs_libxc
def test_hydrogen_spin_scf_keeps_the_full_moment():
    """H 真磁门（核心物理锚点）：moment ≈ 1 μ_B 持续非零、SCF 收敛、ρ_down ≈ 0、charge = 1。"""
    data = h_input(nspin=2, initial_magnetization=1.0)

    # 播种后的前几步不允许坍缩（种子 1 → 迭代 3 仍 > 0.99）：磁矩是**自洽涌现**而非逐步衰减。
    for steps in (1, 3):
        early = run(data, max_iter=steps, smearing_sigma=H_SMEARING_SIGMA)
        assert early["converged"] is False
        assert early["total_moment"] == pytest.approx(1.0, abs=1e-5), steps

    result = run(data, max_iter=200, smearing_sigma=H_SMEARING_SIGMA)
    assert result["converged"] is True
    assert result["total_moment"] == pytest.approx(1.0, abs=TOL_SEED_MOMENT)
    assert result["charge"] == pytest.approx(1.0, abs=1e-9)
    # 全极化：下通道只留展宽尾的极小分量（实测 ∫ρ_down = 3.0e-8、max ρ_down = 1.8e-9）。
    down_charge = float(np.sum(result["rho_spin"][..., 1]) * result["pws"]["volume"]
                        / result["pws"]["npt"])
    assert down_charge < 1e-6
    assert np.max(result["rho_spin"][..., 1]) < 1e-6
    assert np.array_equal(result["rho_spin"].sum(axis=-1), result["rho_grid"])
    # 共享 μ 下交换劈裂让上通道谱更低（自旋向上占优）；H 无 NLCC，自旋力是局域(总密度)+KB(拼接)
    # 的装配结果（BL-spin-07，解析力 vs FD 硬门见 test_spin_forces）。
    assert result["evals"][0][0] < result["evals"][1][0]
    assert result["fermi_energy"] is not None
    assert result["forces"].shape == (1, 3)
    assert np.all(np.isfinite(result["forces"]))


@needs_libxc
def test_odd_electron_spin_scf_without_smearing_is_rejected_end_to_end():
    """``nspin=2`` + 奇电子 + ``σ = 0``：setup 边界拒绝并指向展宽（不静默少算电荷）。"""
    with pytest.raises(ValueError, match="smearing"):
        run(h_input(nspin=2, initial_magnetization=1.0), max_iter=2)
    # 越界播种同样在 setup 边界拒绝（|m_a| > Z_κ(a) = 1）。
    with pytest.raises(ValueError, match="Z_kappa"):
        run(h_input(nspin=2, initial_magnetization=2.0), max_iter=1,
                smearing_sigma=H_SMEARING_SIGMA)


@pytest.mark.parametrize("magnetization", [[0.5, 0.5], [1.0, -1.0]])
@needs_libxc
def test_seeded_nonmagnetic_system_relaxes_back_to_zero_moment(magnetization):
    """播种不钉假磁矩：非磁 Si 从破对称起点收敛回 ``moment ≈ 0``（物理极小）。"""
    # 收紧收敛门（不改 moment 断言）：默认对称约化（磁群）下 1e-8 停机点 residual moment
    # ~1.5e-6，1e-10 收敛到 ~1e-11（S1 实测），故仍钉 <1e-6「播种不钉假磁矩」。
    result = run(
        si_input(nspin=2, initial_magnetization=magnetization, cutoff=GOLDEN_CUTOFF_HARTREE),
        max_iter=200,
        smearing_sigma=0.02,
        eigensolver=EigensolverStrategy.DENSE,
        tol_drho=1e-10,
        tol_energy=1e-10,
    )
    assert result["converged"] is True
    assert abs(result["total_moment"]) < 1e-6
    assert result["charge"] == pytest.approx(8.0, abs=1e-9)
    assert np.array_equal(result["rho_spin"].sum(axis=-1), result["rho_grid"])


@needs_libxc
def test_explicit_zero_seed_is_bitwise_the_unseeded_zeta0_flow():
    """``initial_magnetization=[0, 0]`` 与省略播种**逐位**同一轨迹（ζ=0 退化硬门）。"""
    options = dict(max_iter=200, eigensolver=EigensolverStrategy.DENSE)
    seeded = run(
        si_input(nspin=2, initial_magnetization=[0.0, 0.0], cutoff=GOLDEN_CUTOFF_HARTREE),
        **options,
    )
    unseeded = run(
        si_input(nspin=2, cutoff=GOLDEN_CUTOFF_HARTREE),
        **options,
    )
    assert seeded["converged"] is True and unseeded["converged"] is True
    assert seeded["n_iterations"] == unseeded["n_iterations"]
    assert np.array_equal(seeded["drho_history"], unseeded["drho_history"])
    assert np.array_equal(seeded["rho_spin"], unseeded["rho_spin"])
    assert seeded["energy"] == unseeded["energy"]
    assert seeded["total_moment"] == unseeded["total_moment"] == 0.0
    for ispin in range(2):
        assert np.array_equal(seeded["evals"][ispin], unseeded["evals"][ispin])
        assert np.array_equal(seeded["occupation"][ispin], unseeded["occupation"][ispin])


def test_h_gate_cutoff_constant_matches_the_documented_configuration():
    """护栏：H 门的截断常量与任务卡实测配置一致（改包/改常量都会让实测数字失效）。"""
    assert H_CUTOFF_HARTREE == 12.0
    assert H_SMEARING_SIGMA == 0.005
