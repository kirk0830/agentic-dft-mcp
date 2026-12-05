"""占据数 kernel：分数占据（Fermi-Dirac / Gaussian smearing）、Fermi 能与电子熵。

决策依据 ADR-0008（用 smearing / 部分占据保证 SCF 收敛；全 MP k 网格留后续卡）、ADR-0009
（free function + 独立数组参数，签名即 ML 注入契约）、RULES §5（内部 Hartree / Bohr）。

有限温度（Mermin）泛函（``σ = k_B T``，Hartree）::

    F[{f}, σ] = E_total[{f}] − σ·S[{f}]

对占据 ``f`` 在 ``Σ f = N_e`` 约束下变分取驻点，给出占据方程 ``s'(f_i) = (ε_i − μ)/σ``
（``s`` = 每个态的熵贡献），即下表两列必须成对使用：

=============  ===============================  ====================================
方案            ``f(x)``，``x = (ε − μ)/σ``      ``s(f)``（每态熵，自然对数单位）
=============  ===============================  ====================================
``fermi-dirac`` ``1/(1+e^x) = ½[1 − tanh(x/2)]`` ``−[f ln f + (1−f)ln(1−f)]``
``gaussian``    ``½ erfc(x)``                    ``e^{−x²}/(2√π)``
=============  ===============================  ====================================

Gaussian 的 ``s`` 由 ``s'(f) = x`` 积出：``s = (1/√π)∫_x^∞ x' e^{−x'²}dx' = e^{−x²}/(2√π)``。
它与 ``f = ½erfc(x)`` 配对时才让 ``F`` 成为变分量（``dF/dσ = −S``，与 Fermi-Dirac 同构）；
把 Fermi-Dirac 的熵公式与 Gaussian 的占据混用会破坏这一条，故两者在本模块里绑定在一起。

**自旋简并口径**：本参考流程是闭壳层非磁性（``nspin = 1``），每个能带容纳 2 个电子，
返回的 ``occupation`` 已含自旋简并（``Σ occupation = n_electrons``），与
:func:`abk.scf.density.calc_rho_from_wfc` 的占据口径一致。``nspin = 2`` 时每带每通道最多 1 个
电子（``occupation`` 按单通道给出，调用方传入该通道的谱与该通道的电子数）。

退化带自然等占据：``f`` 只是 ``ε`` 的函数，同 ``ε`` 的带得到相同 ``f``，故密度不破坏对称性。

k 点（wave-2/14，ADR-0008 全 MP）：Fermi 能**跨全部 k 统一**（晶体只有一个电子库），守恒条件
变成 ``Σ_k w_k Σ_n f_nk = N_e``、熵按 ``Σ_k w_k`` 加权。实现上只把 ``Σ_n`` 换成
``Σ_k w_k Σ_n``（``kweights`` 参数），填充函数与熵函数与单 k 完全同一套——``kweights=None``
时算术逐位不变（单 k 路径不回归）。
"""

from __future__ import annotations

import math

import numpy as np

#: 支持的温度展宽方案（ADR-0008）。
SUPPORTED_SMEARING = ("fermi-dirac", "gaussian")

#: 二分求 Fermi 能：最大折半步数与相对收敛容差（区间宽度，相对 ``max(1, |μ|)``）。
BISECTION_MAX_STEP = 200
BISECTION_RTOL = 1e-15

#: 括号扩张的每次跨度和最多扩张次数（仅用于病态输入的报错路径）。
BRACKET_MAX_EXPAND = 64


def _calc_x_log_x(value):
    """``x ln x``，``x = 0`` 处取极限 0（熵里到处是 ``f ln f`` / ``(1−f)ln(1−f)``）。"""
    array = np.asarray(value, dtype=np.float64)
    result = np.zeros_like(array)
    positive = array > 0.0
    result[positive] = array[positive] * np.log(array[positive])
    return result


def _calc_filling(offset, method):
    """占据概率 ``f``（**每自旋态**，∈ [0, 1]），参数 ``offset = (ε − μ)/σ``。

    Fermi-Dirac 用 ``½[1 − tanh(x/2)]`` 而不是 ``1/(1+e^x)``：后者在大 ``|x|`` 时 ``exp``
    会溢出（σ 小到 1e-4 Ha 时常见），前者对任意 ``x`` 都稳定，且在下溢处给出精确 0 / 1。
    """
    scaled = np.asarray(offset, dtype=np.float64)
    if method == "fermi-dirac":
        return 0.5 * (1.0 - np.tanh(0.5 * scaled))
    if method == "gaussian":
        return 0.5 * _erfc_grid(scaled)
    raise ValueError(f"unknown smearing method {method!r}; expected one of {SUPPORTED_SMEARING}")


def _erfc_grid(values):
    """``erfc`` 逐点求值：标准库 ``math.erfc`` 向量化（本层不引入 scipy 依赖）。"""
    data = np.asarray(values, dtype=np.float64)
    flat = np.fromiter(
        (math.erfc(value) for value in data.ravel()), dtype=np.float64, count=data.size
    )
    return flat.reshape(data.shape)


def _calc_entropy_density(filling, offset, method):
    """每态熵贡献 ``s``（自然对数单位；乘 ``σ`` 后是 Hartree）。

    ``s`` 与 :func:`_calc_filling` 必须成对：``s'(f) = offset`` 是 Mermin 变分驻点条件，
    也是 ``E = F + σ·S`` 之外唯一能把 ``σ``、``f``、``S`` 三者钉在一起的关系。
    """
    probability = np.asarray(filling, dtype=np.float64)
    if method == "fermi-dirac":
        return -(_calc_x_log_x(probability) + _calc_x_log_x(1.0 - probability))
    if method == "gaussian":
        return np.exp(-np.asarray(offset, dtype=np.float64) ** 2) / (2.0 * np.sqrt(np.pi))
    raise ValueError(f"unknown smearing method {method!r}; expected one of {SUPPORTED_SMEARING}")


def _calc_total_filling(spectrum, fermi_energy, sigma, method, weights=None):
    """``Σ f``（每通道电子数）在给定 Fermi 能下的值；二分求根的单调函数。

    ``weights`` 给 ``None`` 时是**未加权**求和（单 k 路径，逐位不变）；否则按 ``Σ w·f`` 求和
    （k 点加权，``w`` 长 ``nk``、已展平到每个态的母数组上，见 :func:`calc_occ_fermi_entropy`）。
    """
    filling = _calc_filling((np.asarray(spectrum) - fermi_energy) / sigma, method)
    if weights is None:
        return float(np.sum(filling))
    return float(np.sum(np.asarray(weights) * filling))


def _solve_fermi_energy(spectrum, electrons_per_channel, sigma, method, weights=None):
    """二分求 Fermi 能 ``μ``，使 ``Σ f((ε − μ)/σ) = electrons_per_channel``。

    ``Σ f`` 对 ``μ`` 单调**递增**（``μ`` 越高占据越多），故先在谱宽的两端各留 ``σ`` 再按谱宽
    扩张，直到 ``Σ f(μ_lo) ≤ N ≤ Σ f(μ_hi)``，然后折半到机器精度。区间折半不需要导数也不需要
    初值，代价（几百个浮点求和）在 SCF 里可忽略。

    ``weights=None`` 是单 k（未加权）路径，算术与引入 k 点前**逐位相同**；加权路径只把
    ``Σ f`` 换成 ``Σ w·f``，括号扩张与折半逻辑完全一致。
    """
    low = float(np.min(spectrum)) - sigma
    high = float(np.max(spectrum)) + sigma
    width = high - low
    for _ in range(BRACKET_MAX_EXPAND):
        if _calc_total_filling(spectrum, low, sigma, method, weights) <= electrons_per_channel:
            break
        low -= width
    else:
        raise ValueError(
            f"cannot bracket the Fermi level from below for {electrons_per_channel:.6g} electrons"
        )
    for _ in range(BRACKET_MAX_EXPAND):
        if _calc_total_filling(spectrum, high, sigma, method, weights) >= electrons_per_channel:
            break
        high += width
    else:
        capacity = np.size(spectrum) if weights is None else float(np.sum(weights))
        raise ValueError(
            f"cannot bracket the Fermi level: {electrons_per_channel:.6g} electrons per spin "
            f"channel exceed the capacity {capacity} of the given spectrum"
        )

    middle = 0.5 * (low + high)
    for _ in range(BISECTION_MAX_STEP):
        if high - low <= BISECTION_RTOL * max(1.0, abs(middle)):
            break
        middle = 0.5 * (low + high)
        if _calc_total_filling(spectrum, middle, sigma, method, weights) > electrons_per_channel:
            high = middle  # 电子太多 → Fermi 能偏高
        else:
            low = middle
    return 0.5 * (low + high)


def calc_occ_fermi_entropy(
    evals, n_electrons, smearing_sigma, method="fermi-dirac", nspin=1, kweights=None
):
    """温度展宽的分数占据、Fermi 能与电子熵（单位 Hartree / 无量纲）。

    Args
        evals: 本征值（Hartree，任意顺序；返回的占据按输入顺序对齐）。``kweights=None`` 时是
            (nbands,) 的**单谱**；给了 ``kweights`` 时是**每 k 一条谱**——list/元组的 (nk,) 个
            ``(nbands(k),)`` 数组（各 k 的 ``ng`` 可以不同），或 (nk, nbands) 的二维数组。
        n_electrons: 电子数（含自旋简并，即 ``Σ occupation`` 的目标值；多 k 时
            ``Σ_k w_k Σ_n occupation_nk`` 的目标值）。
        smearing_sigma: ``σ = k_B T``（Hartree），必须为正；``σ = 0`` 的整数占据极限由调用方
            自己处理（:func:`abk.scf.run_scf` 的固定占据分支），本函数不做阶跃函数的二分。
        method: ``"fermi-dirac"`` 或 ``"gaussian"``（公式见模块 docstring）。
        nspin: 自旋通道数（1 = 非磁性，每带 2 电子；2 = 每通道每带 1 电子）。这是**密度分量数**，
            与波函数旋量分量数 ``npol``（共线 = 1、二分量 = 2）不是同一个量；本流程只用 ``nspin = 1``。
        kweights: (nk,) k 点权重（``Σ_k w_k = 1``，见 :func:`abk.scf.kpoints.enumerate_kpoints`）。
            ``None``（默认）= 单 k，行为与引入 k 点前逐位相同。给了权重时 **Fermi 能跨全部 k
            统一**（一个 ``μ``），电荷守恒条件变成 ``Σ_k w_k Σ_n f_nk = N_e``，熵同样按
            ``Σ_k w_k`` 加权（``F = E − σS`` 因此仍是变分量）。

    Returns
        ``(occupation, fermi_energy, entropy)``：

        - ``occupation``：(nbands,)（单 k）或每 k 一个数组（多 k，形状镜像 ``evals`` 的输入
          结构）分数占据，已含自旋简并、**未**乘 k 权重，故多 k 时
          ``Σ_k w_k Σ_n occupation_nk = n_electrons``；同 ``ε`` 的带得到相同占据（退化带等占据）。
        - ``fermi_energy``：Fermi（电化学）能 ``μ``（Hartree），多 k 时是**全局唯一**的 μ。
        - ``entropy``：电子熵 ``S``（自然对数单位，无量纲）；自由能 ``F = E − σ·S``。

    Raises
        ValueError: ``evals`` 为空/形状不对、``σ ≤ 0``、未知 ``method``、非法 ``nspin``、
            ``kweights`` 未归一化或与谱数不符、或电子数超过能带容量。
    """
    sigma = float(smearing_sigma)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(
            f"smearing_sigma must be a positive temperature in Hartree, got {smearing_sigma!r}"
        )
    if method not in SUPPORTED_SMEARING:
        raise ValueError(f"unknown smearing method {method!r}; expected {SUPPORTED_SMEARING}")
    if nspin not in (1, 2):
        raise ValueError(f"nspin must be 1 or 2, got {nspin!r}")
    degeneracy = 2.0 / nspin  # 每带容量（nspin = 1 时 2 个电子，nspin = 2 时每通道 1 个）

    if kweights is not None:
        return _calc_occ_fermi_entropy_over_k(
            evals, n_electrons, sigma, method, kweights, degeneracy
        )

    spectrum = np.asarray(evals, dtype=np.float64)
    if spectrum.ndim != 1 or spectrum.size == 0:
        raise ValueError(f"evals must be a non-empty 1d array, got shape {spectrum.shape}")
    electrons = float(n_electrons)
    if not np.isfinite(electrons) or electrons < 0.0:
        raise ValueError(f"n_electrons must be finite and non-negative, got {n_electrons!r}")
    if electrons > degeneracy * spectrum.size + 1e-12:
        raise ValueError(
            f"{electrons:.6g} electrons exceed the capacity {degeneracy * spectrum.size:.6g} "
            f"of {spectrum.size} bands with nspin={nspin}"
        )

    fermi_energy = _solve_fermi_energy(spectrum, electrons / degeneracy, sigma, method)
    offset = (spectrum - fermi_energy) / sigma
    filling = _calc_filling(offset, method)
    entropy = float(degeneracy * np.sum(_calc_entropy_density(filling, offset, method)))
    return degeneracy * filling, float(fermi_energy), entropy


def _calc_occ_fermi_entropy_over_k(evals, n_electrons, sigma, method, kweights, degeneracy):
    """多 k 加权谱的占据 / 全局 Fermi 能 / 熵（:func:`calc_occ_fermi_entropy` 的 k 分支）。

    与单 k 分支共用填充函数、熵函数与二分求解器，只把 ``Σ_n`` 换成 ``Σ_k w_k Σ_n``：一个
    跨全部 k 的 ``μ`` 是"整个晶体一个电子库"的表述，权重只是把每个 k 的态密度记进来。
    """
    weights = np.asarray(kweights, dtype=np.float64).reshape(-1)
    if weights.size == 0:
        raise ValueError("kweights is empty: at least one k point is required")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError(f"kweights must be finite and non-negative, got {kweights!r}")
    if abs(float(np.sum(weights)) - 1.0) > 1e-9:
        raise ValueError(f"kweights must sum to 1, got {float(np.sum(weights))!r}")

    # 各 k 的 ng 可以不同 → 逐 k 展平成一条谱，并把 w_k 铺到该 k 的每个态上。
    array_input = isinstance(evals, np.ndarray) and np.ndim(evals) == 2
    if array_input:
        spectra = [np.asarray(evals[index], dtype=np.float64) for index in range(evals.shape[0])]
    else:
        spectra = [np.asarray(block, dtype=np.float64).reshape(-1) for block in evals]
    if len(spectra) != weights.size:
        raise ValueError(
            f"got {len(spectra)} k spectra but {weights.size} k weights"
        )
    if any(block.size == 0 for block in spectra):
        raise ValueError("every k spectrum must be non-empty")

    electrons = float(n_electrons)
    if not np.isfinite(electrons) or electrons < 0.0:
        raise ValueError(f"n_electrons must be finite and non-negative, got {n_electrons!r}")
    capacity = degeneracy * sum(
        float(weight) * block.size for weight, block in zip(weights, spectra)
    )
    if electrons > capacity + 1e-12:
        raise ValueError(
            f"{electrons:.6g} electrons exceed the k-averaged capacity {capacity:.6g} "
            f"of {len(spectra)} k points with degeneracy {degeneracy:.6g}"
        )

    flat = np.concatenate(spectra)
    flat_weights = np.concatenate(
        [np.full(block.size, float(weight)) for weight, block in zip(weights, spectra)]
    )
    fermi_energy = _solve_fermi_energy(
        flat, electrons / degeneracy, sigma, method, weights=flat_weights
    )
    offset = (flat - fermi_energy) / sigma
    filling = _calc_filling(offset, method)
    entropy = float(
        degeneracy * np.sum(flat_weights * _calc_entropy_density(filling, offset, method))
    )

    occupation = degeneracy * filling
    boundaries = np.cumsum([block.size for block in spectra])[:-1]
    blocks = np.split(occupation, boundaries)
    if array_input:
        return np.stack(blocks), float(fermi_energy), entropy
    return blocks, float(fermi_energy), entropy
