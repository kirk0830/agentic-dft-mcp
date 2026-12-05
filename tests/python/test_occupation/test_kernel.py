"""占据 kernel 单测：``abk.scf.occupation.calc_occ_fermi_entropy``。

原 ``tests/python/test_occupation.py`` 的"占据 kernel"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参数化 / 参考数据一字未改）。期望值来源（不是实现自证）见包级契约文档
:mod:`conftest`：电荷守恒是求根约束、热力学自洽 ``dF/dσ = −S``、简并态解析锚点、
Gaussian 的 ``erfc`` 逐点对照、``σ → 0`` 回到整数占据、``PRE_REFACTOR_*`` 重构前快照。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_occupation/test_kernel.py
"""

import math

import numpy as np
import pytest

from abk.scf import calc_occ_fermi_entropy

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
