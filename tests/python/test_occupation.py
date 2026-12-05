"""smearing / 分数占据自测（任务卡 wave-2/10；谱判据重标 wave-2/12；ADR-0008；张量接口 + brentq 见 wave-4/04 / ADR-0025）。

被测：
- ``python/abk/scf/occupation.py`` 的 :func:`calc_occ_fermi_entropy`（温度展宽占据 + Fermi 能 + 电子熵，
  ``(nspin, nk, nbands)`` 张量接口、brentq 电荷精确求根、与带数解耦、ragged 有效带掩码）；
- ``run_scf`` 的有限温度（Mermin）组装：``F = E_total − σ·S``、自由能与恒等式、收敛判据。

期望值来源（不是实现自证）：

- **电荷守恒是求根约束**：``Σ_k w_k Σ_n occupation_nk = n_electrons`` 必须到求根容差（~1e-12）。
  这条同时钉住"占据含自旋简并、未乘 k 权重"的口径与"Fermi 能跨全部 k 统一"的表述；
- **热力学自洽**：``F = Σf·ε − σ·S`` 必须是占据的变分量，于是 ``dF/dσ = −S``（测试用中心差分
  独立核对）。这一条同时钉住"占据函数与熵公式必须成对"——把 Fermi-Dirac 的熵配 Gaussian 的
  占据会立刻违反它；
- **解析锚点**：简并态 ``f = N/(g·n_state)``、``S = −g·Σ[f ln f + (1−f)ln(1−f)]``（可手算）；
  Gaussian 的 ``occupation = 2·½erfc(x)``（``math.erfc`` 逐点对照）；
- ``σ → 0``：干净带隙谱必须回到整数占据（σ = 1e-4 Ha，残差 < 1e-9）；
- **重构前快照**（``PRE_REFACTOR_*`` 常量）：wave-4/04 把求根器从 bisection 换成 brentq、接口换成
  张量，**物理不许动**，故把重构前实现的输出钉成参考值（同输入比到 1e-10）；
- **Si 金刚石 Γ-only 的收敛数值**：本卡实测并记录在 ``docs/design/python-scf-flow.md`` §7
  （``converged = True``、``∫ρ_val dr = 8``、能量恒等式残差 ~1e-11 Ha）。

**谱（wave-2/12 修 KB 结构因子后）**：收敛后的 Γ 点价带宽 ``Γ1 → Γ25'`` ≈ 12.29 eV、直接带隙
``Γ25' → Γ15c`` ≈ 2.09 eV、价带态数 = 4（``Γ1`` 单重 + ``Γ25'`` 三重），与真实 Si
（≈ 12.5 eV / ≈ 3.4 eV 实验、LDA ≈ 2.5 eV）同量级。下面的谱断言因此是**物理判据**
（价宽 ∈ [11, 14] eV、隙 ∈ [1.8, 3.0] eV、价带 4 态、``Γ1`` 以 ``G=0`` 为主），不再是
"记录错误实现"的回归护栏；根因与修复见 ``docs/tasks/wave-2/11-report-spectrum-rootcause.md``
与 ``docs/design/python-scf-flow.md`` §7.1。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_occupation.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    HARTREE_TO_EV,
    EigensolverStrategy,
    calc_occ_fermi_entropy,
    diagonalize,
    run_scf,
)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

#: 测试基准体系：Si 金刚石，实验晶格常数 5.43 Å。
SI_LATTICE_ANGSTROM = 5.43
#: 小截断（Hartree）：秒级，且足以让 SCF 自洽收敛（本卡实测）。
SI_CUTOFF_HARTREE = 8.0
#: 温度展宽 σ = k_B T（Hartree）。0.02 Ha ≈ 0.54 eV ≈ 6300 K：足够宽以抹平 Γ 点的退化流形，
#: 又窄到不模糊占据结构（见 docs/design/python-scf-flow.md §7）。
SI_SMEARING_SIGMA = 0.02


def diamond_cell(length_angstrom):
    """金刚石结构的 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def si_input(cutoff=SI_CUTOFF_HARTREE, **overrides):
    """Si 金刚石 Gamma-only 输入 dict（几何 Å，契约见 abk.scf.input）。"""
    data = {
        "cell": diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    data.update(overrides)
    return data


@pytest.fixture(scope="module")
def si_scf_smeared():
    """Si 金刚石 Γ-only + Fermi-Dirac smearing（σ = 0.02 Ha）的 SCF，要求**收敛**。

    **显式钉 ``eigensolver=DENSE``**：本文件这一族断言钉的是 wave-2/10 在稠密**全谱**上记录的
    展宽基线（``PRE_REFACTOR_SI_GAMMA_FD`` 快照到 1e-9、价带三重态的简并分裂 < 1e-4、``Γ1`` 的
    ``G=0`` 权重 = 0.917 需要看本征矢）。矩阵自由策略（生产默认，wave-4/06）只求最低 ``nband``
    个本征对，展宽的占据尾**依赖谱的范围**：同一体系 σ = 0.02 的自动策略给 6 带，实测收敛值对
    稠密全谱差 ``ΔE = 1.4e-2 Ha``、``Δμ = 7.0e-3 Ha``（把带数补到 16 则回到 ``ΔE = 2.8e-8``、
    同一 SCF 容差下的残差）。故严格基线留在稠密路径，矩阵自由 σ > 0 的物理一致性（能量 / μ /
    密度 / 电荷 ~1e-10、电荷精确 ~1e-12）由 ``tests/python/test_run_scf_matrixfree.py`` 的
    ``smearing_pair``（显式补足带数）钉。生产默认路径在本文件仍由下面几条走：
    ``test_run_scf_smearing_off_keeps_fixed_integer_occupation`` /
    ``test_run_scf_calc_occ_fermi_entropy_injection_point``。
    """
    return run_scf(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        smearing_sigma=SI_SMEARING_SIGMA,
        eigensolver=EigensolverStrategy.DENSE,
    )


@pytest.fixture(scope="module")
def si_scf_smeared_gaussian():
    """同上，但用 Gaussian 展宽（另一条热力学自洽分支）。"""
    return run_scf(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        smearing_sigma=SI_SMEARING_SIGMA,
        smearing_method="gaussian",
        eigensolver=EigensolverStrategy.DENSE,
    )


# --------------------------------------------------------------------------- 占据 kernel

#: 稠密合成谱：态间距 ~ σ，让展宽真正起作用（不是"深占据 + 大带隙"的退化情形）。
DENSE_SPECTRUM = np.linspace(-0.4, 0.6, 21)
#: 多 k 合成谱（各 k 带数 5 / 7 / 4 不同）与权重（``Σ_k w_k = 1``）：稠密路径各 k 球不一样大的缩影。
RAGGED_SPECTRA = (
    np.linspace(-0.4, 0.2, 5),
    np.linspace(-0.3, 0.5, 7),
    np.linspace(-0.5, 0.3, 4),
)
RAGGED_WEIGHTS = np.array([0.5, 0.3, 0.2])
#: 各 k 带数统一的多 k 谱（同样的 k 权重），用于维数/广播与加权电荷断言。
UNIFORM_SPECTRA = np.array(
    [
        np.linspace(-0.4, 0.6, 21),
        np.linspace(-0.3, 0.5, 21),
        np.linspace(-0.5, 0.3, 21),
    ]
)

#: 重构前（bisection 200 折半）实现的输出快照，采集于 wave-4/04 改动前：
#: ``(fermi_energy, entropy, (下标, 占据) 抽样)``。同输入必须一致到 1e-10——本卡只换求根器与接口。
PRE_REFACTOR_SNAPSHOT = {
    ("fermi-dirac", 0.05): (
        -0.22588711761298463,
        6.364276466710511,
        [0, 2, 4, 7, 20],
        [
            1.9403574156056553,
            1.6298266858135446,
            0.7467605971920052,
            0.05762320224752426,
            1.3411137322894007e-07,
        ],
    ),
    ("gaussian", 0.05): (
        -0.2250000000049162,
        0.9998965527218984,
        [0, 2, 4, 7, 20],
        [
            1.9999992569016272,
            1.966105146463617,
            0.47950012210054804,
            7.430983718105171e-07,
            # 高能尾在 Gaussian 下溢到 1e-120 量级（不是 0），比较时只看相对量级
            1.979130569119789e-120,
        ],
    ),
}

#: 重构前**逐 k**（list 输入）路径的多 k 快照：pad + 有效带掩码必须复现它。
PRE_REFACTOR_RAGGED = (
    0.1817509556813394,
    1.1776923885505937,
    (
        [
            1.9999999924260519,
            1.9999988759270475,
            1.9998331866028014,
            1.975543396669249,
            0.7048935024075893,
        ],
        [
            1.9999997876899465,
            1.999981921417429,
            1.9984617325826493,
            1.8769753146701924,
            0.30389368290564633,
            0.004199407799921007,
            4.941883127795865e-05,
        ],
        [
            1.999999999729807,
            1.999998040843954,
            1.9858944180529923,
            0.038093257445832474,
        ],
    ),
)


def mermin_free_energy(spectrum, n_electrons, sigma, method):
    """``F = Σf·ε − σ·S``（测试内独立重算，只借用 kernel 给出的 f / S）。"""
    occupation, _, entropy = calc_occ_fermi_entropy(spectrum, n_electrons, sigma, method=method)
    return float(occupation[0, 0] @ spectrum - sigma * entropy)


def weighted_charge(occupation, kweights=None):
    """``Σ_k w_k Σ_n occupation_nk``（自旋通道一并求和）。

    kernel 返回的占据**未**乘 k 权重（乘了就会随 ``w_k`` 双重计数），故电荷守恒断言必须在这里
    把权重补回去；``(nspin, nk, nbands)`` 张量与 ``(nk, nbands)`` 二维写法都支持。
    """
    tensor = np.asarray(occupation, dtype=np.float64)
    if tensor.ndim < 2:
        return float(tensor.sum())
    blocks = tensor.reshape(-1, tensor.shape[-1])  # (nspin·nk, nbands)
    if kweights is None:
        return float(blocks.sum())
    weights = np.asarray(kweights, dtype=np.float64).reshape(-1)
    assert blocks.shape[0] % weights.size == 0
    tiled = np.tile(weights, blocks.shape[0] // weights.size)  # 每个自旋通道各一份 k 权重
    return float(np.sum(tiled[:, None] * blocks))


def test_calc_occ_fermi_entropy_conserves_electrons_and_is_monotone():
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.05)

    # 张量接口：占据与谱同形（单 k 单通道 → (1, 1, nbands)）
    assert occupation.shape == (1, 1, DENSE_SPECTRUM.size)
    filling = occupation[0, 0]
    # 电荷守恒：Σf = N_e（自旋简并口径：每带 2 电子），brentq 求根到电荷精确
    assert filling.sum() == pytest.approx(8.0, rel=1e-12)
    assert np.all(filling >= 0.0) and np.all(filling <= 2.0)
    # 占据随本征值单调不增（谱升序）；Fermi 能落在谱内
    assert np.all(np.diff(filling) <= 1e-15)
    assert DENSE_SPECTRUM.min() < fermi_energy < DENSE_SPECTRUM.max()
    # 熵非负；温度越高熵越大（占据越"软"）
    assert entropy > 0.0
    _, _, warmer_entropy = calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.1)
    assert warmer_entropy > entropy
    # 低温 → 占据更接近 0/2（更"硬"）
    steeper, _, _ = calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.005)
    assert np.count_nonzero((steeper[0, 0] > 0.1) & (steeper[0, 0] < 1.9)) < np.count_nonzero(
        (filling > 0.1) & (filling < 1.9)
    )


@pytest.mark.parametrize("method", ["fermi-dirac", "gaussian"])
@pytest.mark.parametrize("sigma", [0.1, 0.02, 0.01])
def test_calc_occ_fermi_entropy_charge_is_exact_for_k_weighted_spectra(method, sigma):
    """电荷守恒是**求根约束**（brentq xtol 机器精度）：单 k 与多 k 加权谱都精确到 ~1e-12。"""
    single, _, _ = calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, sigma, method=method)
    assert weighted_charge(single) == pytest.approx(8.0, rel=1e-12)

    occupation, _, _ = calc_occ_fermi_entropy(
        UNIFORM_SPECTRA, 8.0, sigma, method=method, kweights=RAGGED_WEIGHTS
    )
    # 未乘 wk：各 k 的占据和本身不等于 N_e，只有加权和才是 N_e（把 wk 漏掉就露馅）
    assert weighted_charge(occupation, RAGGED_WEIGHTS) == pytest.approx(8.0, rel=1e-12)
    per_k = [float(occupation[0, ik].sum()) for ik in range(occupation.shape[1])]
    assert per_k != pytest.approx([8.0, 8.0, 8.0])
    assert np.all(occupation <= 2.0 + 1e-12) and np.all(occupation >= 0.0)


def test_calc_occ_fermi_entropy_matches_pre_refactor_snapshot():
    """物理不变：占据 / Fermi 能 / 熵对重构前 bisection 实现一致到 1e-10（同输入）。"""
    for (method, sigma), (mu_reference, entropy_reference, indices, values) in (
        PRE_REFACTOR_SNAPSHOT.items()
    ):
        occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
            DENSE_SPECTRUM, 8.0, sigma, method=method
        )
        assert fermi_energy == pytest.approx(mu_reference, abs=1e-10)
        assert entropy == pytest.approx(entropy_reference, abs=1e-10)
        for index, reference in zip(indices, values):
            assert occupation[0, 0, index] == pytest.approx(reference, rel=1e-10, abs=1e-14)


def test_calc_occ_fermi_entropy_tensor_dimensions_and_low_dim_regularization():
    """维数接口：``(nbands,)`` / ``(nk, nbands)`` / ``(nspin, nk, nbands)`` 与 ``(nk,)`` / ``(nk, 1)`` 等价。"""
    reference, mu_reference, entropy_reference = calc_occ_fermi_entropy(
        UNIFORM_SPECTRA, 8.0, 0.03, kweights=RAGGED_WEIGHTS
    )
    assert reference.shape == (1, 3, 21)

    # (nk, nbands) 与 (1, nk, nbands) 同一物理态；(nk,) 与 (nk, 1) 权重同一约定
    as_tensor, mu_tensor, entropy_tensor = calc_occ_fermi_entropy(
        UNIFORM_SPECTRA[np.newaxis, :, :], 8.0, 0.03, kweights=RAGGED_WEIGHTS.reshape(3, 1)
    )
    assert np.allclose(as_tensor, reference, rtol=0.0, atol=1e-15)
    assert mu_tensor == pytest.approx(mu_reference, abs=1e-15)
    assert entropy_tensor == pytest.approx(entropy_reference, abs=1e-15)

    # 单 k：一维谱与 (1, 1, nbands) 张量等价
    flat, mu_flat, entropy_flat = calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.05)
    tube, mu_tube, entropy_tube = calc_occ_fermi_entropy(
        DENSE_SPECTRUM.reshape(1, 1, DENSE_SPECTRUM.size), 8.0, 0.05
    )
    assert np.allclose(tube, flat, rtol=0.0, atol=1e-15)
    assert mu_tube == pytest.approx(mu_flat, abs=1e-15)
    assert entropy_tube == pytest.approx(entropy_flat, abs=1e-15)


def test_calc_occ_fermi_entropy_valid_bands_mask_makes_padding_irrelevant():
    """各 k 带数不同：pad 到统一 nbands + 有效带掩码，结果与重构前逐 k 路径一致（1e-10）。

    pad 位故意填 ``-1.0``（"本会满占据"的哨兵）：若掩码没生效，这些位会抢走 8 个电子中的大部分，
    ``μ`` 与电荷都会明显错。它们同时也不该计入容量、不该出熵。
    """
    padded = np.full((1, 3, 7), -1.0)
    valid_bands = np.zeros((1, 3, 7), dtype=bool)
    for ik, block in enumerate(RAGGED_SPECTRA):
        padded[0, ik, : block.size] = block
        valid_bands[0, ik, : block.size] = True

    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
        padded, 8.0, 0.03, kweights=RAGGED_WEIGHTS, valid_bands=valid_bands
    )
    mu_reference, entropy_reference, blocks_reference = PRE_REFACTOR_RAGGED
    assert occupation.shape == (1, 3, 7)
    assert np.all(occupation[~valid_bands] == 0.0)  # 无效位不给占据
    assert fermi_energy == pytest.approx(mu_reference, abs=1e-10)
    assert entropy == pytest.approx(entropy_reference, abs=1e-10)
    for ik, reference in enumerate(blocks_reference):
        assert np.allclose(
            occupation[0, ik, : len(reference)], reference, rtol=0.0, atol=1e-10
        )
    assert weighted_charge(occupation, RAGGED_WEIGHTS) == pytest.approx(8.0, rel=1e-12)

    # pad 值换成 nan / 巨大哨兵都不影响（无效位根本不进求和，也不进容量护栏）
    for sentinel in (np.nan, 1e30):
        alternative = np.full((1, 3, 7), sentinel)
        for ik, block in enumerate(RAGGED_SPECTRA):
            alternative[0, ik, : block.size] = block
        other, other_mu, other_entropy = calc_occ_fermi_entropy(
            alternative, 8.0, 0.03, kweights=RAGGED_WEIGHTS, valid_bands=valid_bands
        )
        assert np.allclose(other, occupation, rtol=0.0, atol=1e-13, equal_nan=False)
        assert other_mu == pytest.approx(fermi_energy, abs=1e-13)
        assert other_entropy == pytest.approx(entropy, abs=1e-13)


def test_calc_occ_fermi_entropy_valid_bands_mask_scales_capacity():
    """容量护栏按**有效**带数算：同一张 pad 张量，掩码一变容量就变（掩码真的在起作用）。"""
    padded = np.full((1, 1, 6), -1.0)
    padded[0, 0, :4] = [-0.5, -0.4, -0.3, -0.2]
    mask = np.zeros((1, 1, 6), dtype=bool)
    mask[0, 0, :4] = True
    # 有效 4 带 × 2 电子 = 容量 8 = N_e → 没有有限 μ（报错，不静默凑数）
    with pytest.raises(ValueError):
        calc_occ_fermi_entropy(padded, 8.0, 0.02, valid_bands=mask)
    # 去掉掩码就变成 6 带（容量 12），但 -1.0 的 pad 位会把电子抢走 → 结果必然是错的物理
    unmasked, mu_unmasked, _ = calc_occ_fermi_entropy(padded, 8.0, 0.02)
    assert unmasked[0, 0, 4] > 1.0 and unmasked[0, 0, 5] > 1.0  # 哨兵位被当成真实能带占据
    assert mu_unmasked < -0.3  # μ 被拽到真实谱下方
    # 有效 4 带 + 1 个真实空带 → 有解
    padded[0, 0, 4] = -0.1
    mask[0, 0, 4] = True
    occupation, fermi_energy, _ = calc_occ_fermi_entropy(padded, 8.0, 0.02, valid_bands=mask)
    assert occupation[0, 0].sum() == pytest.approx(8.0, rel=1e-12)
    assert occupation[0, 0, 5] == 0.0  # 仍在掩码外的哨兵位
    assert -0.25 < fermi_energy < -0.05


@pytest.mark.parametrize("n_electrons", [0.1, 41.9])
def test_calc_occ_fermi_entropy_expands_bracket_for_extreme_fillings(n_electrons):
    """接近空/满的填充需要**扩张**初始括号（``[min ε − σ, max ε + σ]`` 在那里不变号）。

    扩张路径是求根器的另一半：只把括号固定在谱宽两端时，这两种填充会直接求根失败
    （或给出谱内的假 μ），故这里同时钉住电荷精确与"μ 确实跑到谱外"。
    """
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
        DENSE_SPECTRUM, n_electrons, 0.05
    )
    assert occupation[0, 0].sum() == pytest.approx(n_electrons, rel=1e-12)
    assert np.all(occupation >= 0.0) and np.all(occupation <= 2.0 + 1e-12)
    assert entropy > 0.0
    if n_electrons < 1.0:
        assert fermi_energy < DENSE_SPECTRUM.min()  # 几乎空：μ 在谱下方
    else:
        assert fermi_energy > DENSE_SPECTRUM.max()  # 几乎满：μ 在谱上方


def test_calc_occ_fermi_entropy_entropy_satisfies_mermin_derivative():
    """``dF/dσ = −S``：占据函数与熵公式必须成对（Mermin 泛函的驻点条件 ``s'(f) = (ε−μ)/σ``）。

    只把这一条当"熵公式对不对"的判据：任何把 FD 的熵配 Gaussian 占据（或反之）的实现都会在
    这里差出 O(1) 的相对误差，而正确配对能到 1e-7 以内。
    """
    for method in ("fermi-dirac", "gaussian"):
        for sigma in (0.1, 0.05, 0.02):
            step = sigma * 1e-4
            derivative = (
                mermin_free_energy(DENSE_SPECTRUM, 8.0, sigma + step, method)
                - mermin_free_energy(DENSE_SPECTRUM, 8.0, sigma - step, method)
            ) / (2.0 * step)
            _, _, entropy_plus = calc_occ_fermi_entropy(
                DENSE_SPECTRUM, 8.0, sigma + step, method=method
            )
            _, _, entropy_minus = calc_occ_fermi_entropy(
                DENSE_SPECTRUM, 8.0, sigma - step, method=method
            )
            reference = -0.5 * (entropy_plus + entropy_minus)
            assert derivative == pytest.approx(reference, rel=1e-6)


def test_calc_occ_fermi_entropy_degenerate_states_share_occupation():
    """三重退化态 + 一个高位态：退化带等占据，且与手算解析值一致。

    ``nspin = 1``（每带 2 电子）→ 每通道 2 个电子分给 3 个等能态：``f = 2/3``、``occ = 4/3``；
    ``S = −g·Σ[f ln f + (1−f)ln(1−f)]``（``g = 2``，3 个态）。
    """
    spectrum = np.array([0.1, 0.1, 0.1, 0.9])
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(spectrum, 4.0, 0.05)
    filling = occupation[0, 0]

    assert filling[0] == filling[1] == filling[2]  # 逐位相同：f 只是 ε 的函数
    assert filling[0] == pytest.approx(4.0 / 3.0, abs=1e-6)
    assert filling[3] < 1e-5  # 高位态几乎空
    # 退化态的 Fermi 能与占据自洽：f = 2/3 ⇒ (ε − μ)/σ = ln(1/2)
    assert fermi_energy == pytest.approx(0.1 + 0.05 * math.log(2.0), rel=1e-6)

    expected_entropy = -2.0 * 3.0 * (
        (2.0 / 3.0) * math.log(2.0 / 3.0) + (1.0 / 3.0) * math.log(1.0 / 3.0)
    )
    # 容差 1e-5：高位态漏走 ~1e-7 个电子，让 f 比 2/3 低一点点（解析锚点仍分辨得出错公式）
    assert entropy == pytest.approx(expected_entropy, rel=1e-5)


@pytest.mark.parametrize("method", ["fermi-dirac", "gaussian"])
def test_calc_occ_fermi_entropy_sigma_to_zero_recovers_integer_occupation(method):
    """干净带隙谱在 σ → 0 时回到整数占据（每带 2 电子），熵 → 0。"""
    spectrum = np.array([-0.5, -0.4, -0.3, -0.2, 0.3, 0.5])
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(spectrum, 8.0, 1e-4, method=method)
    assert np.allclose(occupation[0, 0], [2.0, 2.0, 2.0, 2.0, 0.0, 0.0], atol=1e-9)
    assert entropy < 1e-9
    # μ 落进带隙（−0.2 与 0.3 之间），而不是被推到谱外
    assert -0.2 <= fermi_energy <= 0.3

    # 对照：退化流形在 σ → 0 也不回到整数（等占据是被对称性钉住的），这是物理而非数值噪声
    degenerate, _, degeneracy_entropy = calc_occ_fermi_entropy(np.zeros(3), 4.0, 1e-4, method=method)
    assert np.allclose(degenerate[0, 0], 4.0 / 3.0, atol=1e-6)
    assert degeneracy_entropy > 0.1  # 简并占据仍是"熵"的正则对象


def test_calc_occ_fermi_entropy_gaussian_follows_erfc_and_its_entropy():
    """Gaussian：``occupation = 2·½erfc((ε−μ)/σ)``，``S = g·Σe^{−x²}/(2√π)``（逐点对照）。"""
    sigma = 0.05
    occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
        DENSE_SPECTRUM, 8.0, sigma, method="gaussian"
    )
    scaled = (DENSE_SPECTRUM - fermi_energy) / sigma
    expected_occupation = np.array([math.erfc(value) for value in scaled])
    assert np.allclose(occupation[0, 0], expected_occupation, rtol=1e-13, atol=1e-15)
    expected_entropy = float(np.sum(np.exp(-scaled**2) / (2.0 * math.sqrt(math.pi))) * 2.0)
    assert entropy == pytest.approx(expected_entropy, rel=1e-12)
    assert entropy > 0.0


def test_calc_occ_fermi_entropy_nspin_two_capacity_per_channel():
    """``nspin = 2``：每带每通道最多 1 个电子（``Σ occupation = n_electrons`` 仍成立，含通道维）。"""
    spectrum = np.repeat(DENSE_SPECTRUM[np.newaxis, np.newaxis, :], 2, axis=0)  # (2, 1, nbands)
    occupation, _, entropy = calc_occ_fermi_entropy(spectrum, 4.0, 0.05, nspin=2)
    assert occupation.shape == (2, 1, DENSE_SPECTRUM.size)
    assert occupation.sum() == pytest.approx(4.0, rel=1e-12)  # 两个通道之和
    assert occupation.max() <= 1.0  # degeneracy = 2/nspin = 1
    assert entropy > 0.0
    # 容量 = 通道数 × 带数 × 每带容量（1）：4 带 × 2 通道 = 8 < 9 → 超容量报错
    with pytest.raises(ValueError):
        calc_occ_fermi_entropy(spectrum[:, :, :4], 9.0, 0.05, nspin=2)


def test_calc_occ_fermi_entropy_is_decoupled_from_band_count():
    """与带数解耦：截掉谱顶的空带，``μ`` 与非零占据带不变；带数策略归本征求解器侧（ADR-0025 决策 3/4）。"""
    gapped = np.array([-0.5, -0.4, -0.3, -0.2, 0.3, 5.0])  # 最后一个态远在 μ 之上
    full, mu_full, entropy_full = calc_occ_fermi_entropy(gapped, 8.0, 0.02)
    truncated, mu_truncated, _ = calc_occ_fermi_entropy(gapped[:5], 8.0, 0.02)
    assert mu_truncated == pytest.approx(mu_full, abs=1e-11)
    assert np.allclose(truncated[0, 0], full[0, 0, :5], rtol=0.0, atol=1e-12)
    assert truncated[0, 0].sum() == pytest.approx(8.0, rel=1e-12)
    assert entropy_full > 0.0

    # 容量护栏：截到 4 带（容量 = 8 = N_e）没有有限 μ → 报错，不静默给错误物理
    with pytest.raises(ValueError):
        calc_occ_fermi_entropy(gapped[:4], 8.0, 0.02)


def test_calc_occ_fermi_entropy_rejects_bad_input():
    with pytest.raises(ValueError):  # σ = 0 没有阶跃函数的求根（整数占据由调用方处理）
        calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.0)
    with pytest.raises(ValueError):
        calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, -0.1)
    with pytest.raises(ValueError):  # 未实现的方法
        calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.05, method="methfessel-paxton")
    with pytest.raises(ValueError):
        calc_occ_fermi_entropy(DENSE_SPECTRUM, 8.0, 0.05, nspin=3)
    # 容量护栏是**先于求根**的显式检查（报错口径 "exceed the capacity"，不静默凑数）
    with pytest.raises(ValueError, match="exceed the capacity"):
        calc_occ_fermi_entropy(DENSE_SPECTRUM, 100.0, 0.05)
    with pytest.raises(ValueError):  # 四维不是谱张量
        calc_occ_fermi_entropy(np.zeros((1, 1, 2, 2)), 1.0, 0.05)
    with pytest.raises(ValueError):
        calc_occ_fermi_entropy(np.array([]), 1.0, 0.05)
    with pytest.raises(ValueError):  # nspin=2 的二维写法有歧义
        calc_occ_fermi_entropy(np.zeros((2, 2)), 1.0, 0.05, nspin=2)
    with pytest.raises(ValueError):  # 张量第一维与 nspin 必须一致
        calc_occ_fermi_entropy(np.zeros((2, 1, 4)), 1.0, 0.05, nspin=1)
    with pytest.raises(ValueError):  # 两个 k 点却没有 k 权重
        calc_occ_fermi_entropy(np.zeros((2, 4)), 1.0, 0.05)
    with pytest.raises(ValueError):  # 权重数与 k 点数不符
        calc_occ_fermi_entropy(np.zeros((2, 4)), 1.0, 0.05, kweights=[0.5, 0.4, 0.1])
    with pytest.raises(ValueError):  # 权重未归一化
        calc_occ_fermi_entropy(np.zeros((2, 4)), 1.0, 0.05, kweights=[0.5, 0.4])
    with pytest.raises(ValueError):  # 有效位含非有限本征值（nan 只会让求根失效，必须报错）
        calc_occ_fermi_entropy(np.array([0.0, np.nan, 0.1]), 2.0, 0.05)
    with pytest.raises(ValueError):  # 掩码不可广播
        calc_occ_fermi_entropy(
            np.zeros((3, 4)), 1.0, 0.05, kweights=[0.5, 0.5], valid_bands=np.ones((5, 5), bool)
        )
    with pytest.raises(ValueError):  # 掩码全 False：没有谱可求根
        calc_occ_fermi_entropy(np.zeros((3, 4)), 1.0, 0.05, valid_bands=np.zeros((3, 4), bool))


# --------------------------------------------------------------------------- SCF 收敛

#: 重构前（bisection）实现的 Si 金刚石 Γ-only σ = 0.02 Ha 收敛值（wave-4/04 改动前采集）。
#: 换求根器 + 张量接口后这些量必须不动（容差见断言）。
PRE_REFACTOR_SI_GAMMA_FD = {
    "energy": -8.9938022757704,
    "free_energy": -9.08510280192704,
    "entropy": 4.56502630783183,
    "fermi_energy": 0.2892505805381834,
}


def test_si_scf_smearing_converges(si_scf_smeared):
    """Γ-only + 分数占据下 Si 金刚石**自洽收敛**（wave-2/09 的 blocker 已解除）。

    修 KB 结构因子（wave-2/12）后 σ = 0 的整数占据分支也收敛（见 ``test_scf.py``），
    展宽仍保留为收敛工具与 kernel 覆盖。
    """
    result = si_scf_smeared
    drho = np.asarray(result["drho_history"])

    assert result["converged"] is True
    assert result["n_iterations"] < 60  # 实测 10 步（修 KB 结构因子前是 14 步）
    assert drho[-1] < 1e-8  # tol_drho
    assert drho[-1] < 1e-4 * drho[0]  # 从初猜的 3.0e-2 一路降到 1e-12，不是平台抖动

    # 电荷守恒：∫ρ_val dr = 8，且占据之和 = 8（分数占据也不能漏电子）
    assert result["n_electrons"] == 8.0
    assert result["charge"] == pytest.approx(8.0, rel=1e-9)
    assert result["occupation"].sum() == pytest.approx(8.0, rel=1e-12)
    assert result["occupation"].shape == result["evals"].shape  # 展宽时占据覆盖全部本征值
    assert np.all(result["occupation"] >= 0.0) and np.all(result["occupation"] <= 2.0)
    # 占据非零的带只是前缀（谱升序），密度累积据此截断而不丢电子
    nonzero = np.count_nonzero(result["occupation"])
    assert np.all(result["occupation"][:nonzero] > 0.0)
    assert np.all(result["occupation"][nonzero:] == 0.0)


def test_si_scf_smearing_matches_pre_refactor_bisection(si_scf_smeared):
    """物理不变：σ > 0 的 SCF 收敛值对重构前 bisection 实现一致（能量/自由能/熵/Fermi 能）。

    快照是 wave-4/04 改动前在**稠密全谱**上采集的（见 :func:`si_scf_smeared` 的策略说明），
    故按原容差（1e-9）原样比对，不重录。
    """
    result = si_scf_smeared
    assert result["fermi_energy"] == pytest.approx(
        PRE_REFACTOR_SI_GAMMA_FD["fermi_energy"], abs=1e-9
    )
    assert result["entropy"] == pytest.approx(PRE_REFACTOR_SI_GAMMA_FD["entropy"], abs=1e-9)
    assert result["energy"] == pytest.approx(PRE_REFACTOR_SI_GAMMA_FD["energy"], abs=1e-9)
    assert result["free_energy"] == pytest.approx(
        PRE_REFACTOR_SI_GAMMA_FD["free_energy"], abs=1e-9
    )


def test_si_scf_smearing_mermin_energy_accounting(si_scf_smeared):
    """Mermin 组装：``F = E − σ·S``、六项装配、自洽处的能量恒等式。"""
    result = si_scf_smeared
    terms = result["energy_terms"]
    sigma = SI_SMEARING_SIGMA

    # 电子的熵为正 ⇒ 自由能低于内部能；E = F + σ·S 是定义关系，必须到舍入精度
    assert result["entropy"] > 0.0
    assert result["free_energy"] < result["energy"]
    assert result["energy"] == pytest.approx(
        result["free_energy"] + sigma * result["entropy"], rel=0.0, abs=1e-12
    )
    # Fermi 能落在谱内，且与占据一致：占据 > 1.5 的态必须在 μ 之下
    fermi_energy = result["fermi_energy"]
    assert result["evals"].min() < fermi_energy < result["evals"].max()
    deep = result["occupation"] > 1.5
    assert np.all(result["evals"][deep] < fermi_energy)

    # 六项装配 = 总能（同一密度、同一套量）
    total = sum(
        terms[key] for key in ("kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald")
    )
    assert total == pytest.approx(result["energy"], rel=1e-12)
    assert terms["kinetic"] > 0.0 and terms["vloc"] < 0.0 and terms["hartree"] > 0.0
    assert terms["xc"] < 0.0 and terms["ewald"] < 0.0

    # 恒等式 E = Σf·ε − E_H − ∫ρ_val·v_xc + E_xc + E_Ewald：自洽处应到 1e-9 Ha 量级
    # （实测 1.9e-11；wave-2/09 的极限环上是 ~1e-2，这正是"真的收敛了"的独立证据）
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(result["energy"], rel=0.0, abs=1e-6)

    # 量级：修 KB 结构因子（wave-2/12）后总能 −9.0528 Ha（wave-2/10 的错误 KB 给 −8.9938 Ha）；
    # 动能实测 ≈ 0.512 Ha/电子
    assert -11.0 < result["energy"] < -8.0
    assert 0.5 < terms["kinetic"] / result["n_electrons"] < 1.5


def test_si_scf_smearing_degenerate_bands_equally_occupied(si_scf_smeared):
    """退化带等占据：Γ25' 三重态（价带索引 1–3）的占据相同 ⇒ 密度不破坏立方对称性。"""
    result = si_scf_smeared
    evals = result["evals"]
    occupation = result["occupation"]

    triplet = evals[1:4]  # 价带 = Γ1（索引 0）+ Γ25' 三重态（索引 1–3）
    assert np.ptp(triplet) < 1e-4  # 三重态在本征值上就是简并的（数值分裂 ~1e-6 Ha）
    assert np.ptp(occupation[1:4]) < 1e-3 * occupation[1]
    assert 1.0 < occupation[1] < 2.0  # 分数量（整数占据下无解，见 docs §6.3）


def test_si_scf_smearing_spectrum_is_physical(si_scf_smeared):
    """**收敛后**的 Γ 谱物理判据（wave-2/12 修 KB 结构因子后的实测值）。

    真实 Si：价带宽 ``Γ1 → Γ25'`` ≈ 12.5 eV（LDA 同量级）、Γ 点直接带隙 ``Γ25' → Γ15c``
    ≈ 3.4 eV 实验 / LDA ≈ 2.5 eV；价带 4 个态（``Γ1`` 单重 + ``Γ25'`` 三重）。

    实测（8 Ha，σ = 0.02）：``Γ1 = −5.42 eV``、``Γ25' = +6.79 eV``、``Γ15c = +8.99 eV``
    ⇒ 价宽 12.22 eV、直接隙 2.20 eV。修复前的 46.0 eV / 12.7 eV（~4 倍）是 KB 秩塌缩
    （``S(G)S*(G')`` 而非 ``S(G−G')``）的下游症状，见
    ``docs/tasks/wave-2/11-report-spectrum-rootcause.md``。
    """
    evals_ev = si_scf_smeared["evals"] * HARTREE_TO_EV
    gamma_1 = evals_ev[0]
    gamma_25 = evals_ev[1]  # 三重态（Γ25'）的最低位；Γ1 → Γ25' 即价带宽度
    gamma_15 = evals_ev[4]  # 最低导带态

    bandwidth = gamma_25 - gamma_1
    direct_gap = gamma_15 - gamma_25

    assert 11.0 < bandwidth < 14.0
    assert 1.8 < direct_gap < 3.0
    # 价带 4 个态：占据 > 0.5 的带数正好是 4（Γ1 满占据 + Γ25' 三重态分数量占据）
    assert np.count_nonzero(si_scf_smeared["occupation"] > 0.5) == 4
    # 带隙内没有束缚态：Fermi 能落在 VBM（索引 3）与 CBM（索引 4）之间，且二者之间无本征值
    fermi_energy_ev = si_scf_smeared["fermi_energy"] * HARTREE_TO_EV
    valence_top = evals_ev[3]
    assert valence_top < fermi_energy_ev < gamma_15
    assert np.count_nonzero((evals_ev > valence_top) & (evals_ev < gamma_15)) == 0


def test_si_scf_smearing_valence_top_is_g0_dominated(si_scf_smeared):
    """``Γ1`` 价带顶是 ``G=0`` 为主的杂化 s 态（修复后 ``|G=0|² ≈ 0.917``）。

    修复前这里是"第 2 个态 ~95% 纯 ``G=0`` 的多余 A1 态"（5 个价态夹 8 电子），那是 KB 秩塌缩
    把反对称芯样组合的排斥漏掉后的 anti-crossing 上分支。修复后该幽灵态消失、``G=0`` 分量
    直接成为 ``Γ1`` 的主成分（真实 Si 的 Γ1 价带本就如此）。

    本条检查的是**本征矢**（``G=0`` 权重），故必须走 ``DENSE``：``diagonalize_kernel`` 是稠密
    策略的注入点，矩阵自由策略的求解器不返回本征矢（只回 ``evals``/密度），也无法与
    ``si_scf_smeared`` 的全谱逐带对齐。
    """
    captured = {}

    def spy_diagonalize(hamiltonian):
        evals, evecs = diagonalize(hamiltonian)
        captured["evals"] = evals
        captured["evecs"] = evecs
        return evals, evecs

    result = run_scf(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        smearing_sigma=SI_SMEARING_SIGMA,
        eigensolver=EigensolverStrategy.DENSE,
        diagonalize_kernel=spy_diagonalize,
    )
    assert result["converged"] is True
    assert np.allclose(captured["evals"], si_scf_smeared["evals"], rtol=0.0, atol=1e-10)

    sphere_index = result["pws"]["sphere_index"]
    g0_local = int(np.where(sphere_index == 0)[0][0])
    g0_weight = np.abs(captured["evecs"][g0_local, :]) ** 2
    assert g0_weight[0] > 0.5  # 实测 0.917：Γ1 以 G=0 为主
    assert g0_weight[1:4].max() < 0.1  # Γ25' 三重态没有 G=0 分量（p 型）
    # 该态满占据（Γ25' 三重态分担剩下 6 个电子）
    assert result["occupation"][0] == pytest.approx(2.0, abs=1e-6)
    assert 1.5 < result["occupation"][1] < 2.0


def test_si_scf_gaussian_smearing_converges(si_scf_smeared_gaussian):
    """Gaussian 展宽同样收敛（另一条热力学自洽分支），电荷与熵关系不变。"""
    result = si_scf_smeared_gaussian
    assert result["converged"] is True
    assert result["drho_history"][-1] < 1e-8
    assert result["charge"] == pytest.approx(8.0, rel=1e-9)
    assert result["occupation"].sum() == pytest.approx(8.0, rel=1e-12)
    assert result["energy"] == pytest.approx(
        result["free_energy"] + SI_SMEARING_SIGMA * result["entropy"], rel=0.0, abs=1e-12
    )


def test_run_scf_smearing_off_keeps_fixed_integer_occupation():
    """``smearing_sigma = 0``（默认）逐位退化为 wave-2/09 的固定整数占据路径。"""
    default = run_scf(si_input(), max_iter=4)
    explicit_zero = run_scf(si_input(), max_iter=4, smearing_sigma=0.0)

    assert default["occupation"].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert default["entropy"] == 0.0
    assert default["fermi_energy"] is None
    assert default["free_energy"] == default["energy"]  # σ = 0 ⇒ F ≡ E
    assert default["drho_history"] == explicit_zero["drho_history"]
    assert default["energy"] == explicit_zero["energy"]


def test_run_scf_calc_occ_fermi_entropy_injection_point():
    """``calc_occ_fermi_entropy`` 是第 8 个 ML 注入点：签名即契约（张量谱 + k 权重 + 有效带掩码）。"""
    calls = []

    def spy_calc_occ_fermi_entropy(
        evals,
        n_electrons,
        smearing_sigma,
        method="fermi-dirac",
        nspin=1,
        kweights=None,
        valid_bands=None,
    ):
        occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
            evals,
            n_electrons,
            smearing_sigma,
            method=method,
            nspin=nspin,
            kweights=kweights,
            valid_bands=valid_bands,
        )
        calls.append(
            (
                np.asarray(evals).shape,
                n_electrons,
                smearing_sigma,
                method,
                occupation.sum(),
                None if valid_bands is None else int(np.count_nonzero(valid_bands)),
            )
        )
        return occupation, fermi_energy, entropy

    result = run_scf(
        si_input(), max_iter=3, smearing_sigma=SI_SMEARING_SIGMA,
        calc_occ_fermi_entropy=spy_calc_occ_fermi_entropy,
    )
    assert len(calls) == 3  # 每步一次
    shape, n_electrons, smearing_sigma, method, total, n_valid = calls[-1]
    assert n_electrons == 8.0
    assert smearing_sigma == SI_SMEARING_SIGMA
    assert method == "fermi-dirac"
    # 单 k 也走 (nspin, nk, nbands) 张量接口；有效带数 = 该 k 的**谱长度**。生产策略
    # （矩阵自由，wave-4/06）只给最低 nband 个本征对，故这里是 nband = ceil(1.4·N_e/2) = 6，
    # 不再是全 ng（返回契约 ng → nband，ADR-0023/0025；occupation kernel 与带数解耦）。
    assert shape == (1, 1, result["evals"].size)
    assert n_valid == result["evals"].size
    assert total == pytest.approx(8.0, rel=1e-12)
