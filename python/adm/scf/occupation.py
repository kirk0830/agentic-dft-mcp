"""占据数 kernel：分数占据（Fermi-Dirac / Gaussian smearing）、Fermi 能与电子熵。

决策依据 ADR-0008（用 smearing / 部分占据保证 SCF 收敛；全 MP k 网格留后续卡）、ADR-0009
（free function + 独立数组参数，签名即 ML 注入契约）、ADR-0025（与本征求解器解耦的张量接口 +
brentq 电荷精确求根）、RULES §5（内部 Hartree / Bohr）。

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
:func:`adm.scf.density.calc_rho_from_wfc` 的占据口径一致。``nspin = 2`` 时每带每通道最多 1 个
电子（``occupation`` 按通道给出，各通道共用同一个 ``μ``）。

退化带自然等占据：``f`` 只是 ``ε`` 的函数，同 ``ε`` 的带得到相同 ``f``，故密度不破坏对称性。

**接口是张量，与本征求解器解耦（ADR-0025 决策 1/3）**：``evals`` 是
``(nspin, nk, nbands)`` 的本征值张量（Hartree；低维规整成单 k / 单通道，见
:func:`calc_occ_fermi_entropy`），``kweights`` 是 ``(nk,)`` 或 ``(nk, 1)``（``Σ_k w_k = 1``），
``n_electrons`` 是标量总电子数。返回的 ``occupation`` 与谱同形、已含自旋简并
（``degeneracy = 2/nspin``）、**未**乘 k 权重，故 ``Σ_k w_k Σ_n occupation_nk = n_electrons``
是求根约束本身，而不是近似。

kernel **不关心** ``nbands`` 从哪来：矩阵自由 Davidson 只给最低 ``nband``、稠密对角化给全
``ng``，同一 kernel 通吃（带数充足性由本征求解器侧的 ``nbands`` 自动策略保证，ADR-0025 决策 4；
本 kernel 只保留容量护栏：电子数超谱容量报错，不静默给错误物理）。稠密路径各 k 的平面波数不同
（球不一样大）时，调用方 pad 到统一 ``nbands`` 并把真实本征值标进 ``valid_bands`` 掩码——无效位
既不出电荷、不出熵，也不计入容量（不依赖"哨兵值一定下溢成 0"这种隐性约定）。

**电荷精确靠求根，不靠折半**：``Q(μ) = Σ_i g_i·f((ε_i − μ)/σ) − n_electrons``（``g_i`` 已含
自旋简并与 k 权重）对 μ 单调不减（μ 越高占据越多）且连续，用 :func:`scipy.optimize.brentq` 在
``[min ε − σ, max ε + σ]``（不成号时按谱宽扩张）求根，``xtol`` 取浮点 eps 级 ⇒
``Σ_k w_k Σ_n occupation_nk = n_electrons`` 精确到求根容差。

k 点（wave-2/14，ADR-0008 全 MP）：Fermi 能**跨全部 k 统一**（晶体只有一个电子库），守恒条件
变成 ``Σ_k w_k Σ_n f_nk = N_e``、熵按 ``Σ_k w_k`` 加权。实现上只把 ``Σ_n`` 换成
``Σ_k w_k Σ_n``（``kweights`` 参数），填充函数与熵函数与单 k 完全同一套。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

#: 支持的温度展宽方案（ADR-0008）。
SUPPORTED_SMEARING = ("fermi-dirac", "gaussian")

#: brentq 求根容差：``xtol`` 到浮点 eps 级、``rtol`` 取 scipy 允许的最小值（``4·eps``），
#: 于是 ``μ`` 收敛到机器精度、电荷精确到求根容差（旧实现的 200 折半达不到这一点）。
ROOT_XTOL = 1e-15
ROOT_RTOL = 4.0 * float(np.finfo(np.float64).eps)

#: 初始括号 ``[min ε − margin·σ, max ε + margin·σ]``；不成号时每次扩张一个谱宽，
#: 至多 :data:`BRACKET_MAX_EXPAND` 次（仅用于病态输入的报错路径）。
BRACKET_MARGIN_SIGMA = 1.0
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
    """``erfc`` 逐点求值：标准库 ``math.erfc`` 向量化。

    不换成 ``scipy.special.erfc``（本模块只为求根引入 scipy）：这里的数值是既有基线的来源，
    换实现会让所有占据/熵的最低位变化。
    """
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


def _calc_charge(spectrum, state_weights, fermi_energy, sigma, method):
    """给定 ``μ`` 的电子数 ``Σ_i g_i·f((ε_i − μ)/σ)``（``g_i`` 已含自旋简并与 k 权重）。

    ``state_weights`` 与 ``spectrum`` 同形且已把无效（pad）位权重置零，故它同时是
    :func:`_solve_fermi_energy` 的单调被求根函数与容量（``Σ g_i``）。
    """
    filling = _calc_filling((np.asarray(spectrum) - fermi_energy) / sigma, method)
    return float(np.sum(np.asarray(state_weights) * filling))


def _solve_fermi_energy(spectrum, state_weights, n_electrons, sigma, method):
    """brentq 求 Fermi 能 ``μ``，使 ``Σ_i g_i·f((ε_i − μ)/σ) = n_electrons``。

    ``Σ g_i f`` 对 ``μ`` 单调**递增**（``μ`` 越高占据越多），故 ``Q(μ) = Σ g_i f − n_e``
    单调不减且连续，brentq 的超线性收敛在此适用。先在谱宽两端各留 ``margin·σ`` 构成括号，
    不成号时按谱宽扩张（最多 :data:`BRACKET_MAX_EXPAND` 次），仍不成号即报错——上端不成号
    等价于"电子数超过谱容量"，是物理错误输入，不静默凑数。

    brentq 的 ``xtol``/``rtol`` 取浮点 eps 级：电荷守恒条件的残差因此降到求根容差
    （旧实现的折半受 200 步上限约束，残差停在 ``λ·2^-200`` 量级且依赖初值区间）。
    """
    low = float(np.min(spectrum)) - BRACKET_MARGIN_SIGMA * sigma
    high = float(np.max(spectrum)) + BRACKET_MARGIN_SIGMA * sigma
    width = high - low
    for _ in range(BRACKET_MAX_EXPAND):
        if _calc_charge(spectrum, state_weights, low, sigma, method) < n_electrons:
            break
        low -= width
    else:
        raise ValueError(
            f"cannot bracket the Fermi level from below for {n_electrons:.6g} electrons"
        )
    for _ in range(BRACKET_MAX_EXPAND):
        if _calc_charge(spectrum, state_weights, high, sigma, method) > n_electrons:
            break
        high += width
    else:
        capacity = float(np.sum(state_weights))
        raise ValueError(
            f"cannot bracket the Fermi level: {n_electrons:.6g} electrons reach the capacity "
            f"{capacity:.6g} of the given spectrum (the Fermi level would run to infinity)"
        )
    def residual(fermi_energy):
        """``Q(μ) = Σ g_i f((ε_i − μ)/σ) − n_e``（brentq 的被求根函数，单调不减）。"""
        return _calc_charge(spectrum, state_weights, fermi_energy, sigma, method) - n_electrons

    return float(brentq(residual, low, high, xtol=ROOT_XTOL, rtol=ROOT_RTOL))


def _as_spectrum_tensor(evals, nspin):
    """把本征值规整成 ``(nspin, nk, nbands)``。

    ``(nbands,)`` → 单 k、单通道；``(nk, nbands)`` → 单通道多 k（``nspin != 1`` 时这种二维写法
    有歧义，直接报错要求显式三维）；``(nspin, nk, nbands)`` 原样返回。
    """
    spectrum = np.asarray(evals, dtype=np.float64)
    if spectrum.ndim == 1:
        spectrum = spectrum.reshape(1, 1, spectrum.shape[0])
    elif spectrum.ndim == 2:
        if nspin != 1:
            raise ValueError(
                f"2d evals (nk, nbands) means nspin=1; pass the (nspin, nk, nbands) tensor "
                f"explicitly for nspin={nspin}"
            )
        spectrum = spectrum.reshape(1, spectrum.shape[0], spectrum.shape[1])
    elif spectrum.ndim != 3:
        raise ValueError(
            f"evals must be 1d (nbands,), 2d (nk, nbands) or 3d (nspin, nk, nbands), "
            f"got shape {spectrum.shape}"
        )
    if spectrum.shape[0] != nspin:
        raise ValueError(
            f"evals has {spectrum.shape[0]} spin channels but nspin={nspin}"
        )
    if spectrum.shape[1] < 1 or spectrum.shape[2] < 1:
        raise ValueError(f"evals must be non-empty in k and band, got shape {spectrum.shape}")
    return spectrum


def _as_k_weights(kweights, nk):
    """把 k 权重规整成 ``(nk,)`` 并校验 ``Σ w = 1``（``(nk,)`` 与 ``(nk, 1)`` 两种写法都接受）。"""
    if kweights is None:
        if nk != 1:
            raise ValueError(
                f"kweights is required for {nk} k points (Σ_k w_k must be 1)"
            )
        return np.ones(1)
    weights = np.asarray(kweights, dtype=np.float64).reshape(-1)
    if weights.size != nk:
        raise ValueError(f"got {weights.size} k weights for {nk} k points")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError(f"kweights must be finite and non-negative, got {kweights!r}")
    if abs(float(np.sum(weights)) - 1.0) > 1e-9:
        raise ValueError(f"kweights must sum to 1, got {float(np.sum(weights))!r}")
    return weights


def _as_valid_bands(valid_bands, shape):
    """把有效带掩码规整成 ``shape`` 的 bool 数组（``None`` = 全部有效；低维写法按广播解读）。"""
    if valid_bands is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(valid_bands, dtype=bool)
    try:
        return np.broadcast_to(mask, shape)
    except ValueError:
        raise ValueError(
            f"valid_bands shape {mask.shape} does not broadcast to the evals shape {shape}"
        ) from None


def calc_occ_fermi_entropy(
    evals,
    n_electrons,
    smearing_sigma,
    method="fermi-dirac",
    nspin=1,
    kweights=None,
    valid_bands=None,
):
    """温度展宽的分数占据、Fermi 能与电子熵（单位 Hartree / 无量纲）。

    Args
        evals: 本征值张量（Hartree，任意顺序；返回的占据按输入顺序对齐）。
            ``(nspin, nk, nbands)``，或低维规整：``(nbands,)`` = 单 k 单通道、``(nk, nbands)`` =
            单通道多 k。**与带数解耦**：``nbands`` 多少、从哪来都不影响本函数，只要求覆盖
            占据态 + 展宽尾（容量护栏见下）。
        n_electrons: 电子数（含自旋简并，即 ``Σ_s Σ_k w_k Σ_n occupation_snk`` 的目标值；
            ``nspin = 2`` 时是**两个通道之和**，不是每通道的电子数）。
        smearing_sigma: ``σ = k_B T``（Hartree），必须为正；``σ = 0`` 的整数占据极限由调用方
            自己处理（:func:`adm.scf.run_scf` 的固定占据分支），本函数不做阶跃函数求根。
        method: ``"fermi-dirac"`` 或 ``"gaussian"``（公式见模块 docstring）。
        nspin: 自旋通道数（1 = 非磁性，每带 2 电子；2 = 每通道每带 1 电子），**必须等于
            ``evals`` 的第一维**：``nspin = 2`` 时把两个通道的谱放进同一张 ``(2, nk, nbands)``
            张量。这是**密度分量数**，与波函数旋量分量数 ``npol`` 不是同一个量。旧接口"单通道谱 +
            ``nspin = 2``"的写法已取消（它把通道数与自旋简并混成一个标量）。
        kweights: ``(nk,)`` 或 ``(nk, 1)`` k 点权重（``Σ_k w_k = 1``，见
            :func:`adm.scf.kpoints.enumerate_kpoints`）。``None``（默认）= 单 k（``nk = 1``），
            Fermi 能跨全部 k **统一**（一个 ``μ``），电荷守恒条件是 ``Σ_k w_k Σ_n f_nk = N_e``，
            熵同样按 ``Σ_k w_k`` 加权（``F = E − σS`` 因此仍是变分量）。
        valid_bands: 可选的布尔掩码（可广播到 ``evals`` 的形状），``True`` = 该位是真实本征值。
            用于"各 k 有效带数不同"（稠密路径各 k 平面波球不一样大）时把 pad 出来的无效位剔除：
            无效位**不出电荷、不出熵、也不计入容量**，故 pad 值本身（0、``nan``、任意哨兵）都
            不影响结果。矩阵自由 Davidson 路径每 k 带数统一，可以不传。

    Returns
        ``(occupation, fermi_energy, entropy)``：

        - ``occupation``：与 ``evals`` 同形（``(nspin, nk, nbands)``，无效位为 0）的分数占据，
          已含自旋简并、**未**乘 k 权重，故 ``Σ_k w_k Σ_n occupation_nk = n_electrons``
          （求根约束本身，精确到求根容差）；同 ``ε`` 的带得到相同占据（退化带等占据）。
        - ``fermi_energy``：Fermi（电化学）能 ``μ``（Hartree），跨全部 k / 全部自旋通道**唯一**。
        - ``entropy``：电子熵 ``S``（自然对数单位，无量纲）；自由能 ``F = E − σ·S``。

    Raises
        ValueError: ``σ ≤ 0``、未知 ``method``、非法 ``nspin``、``evals`` 形状/维数不符、
            ``kweights`` 未归一化或与 k 点数不符、``valid_bands`` 不可广播、有效位含非有限
            本征值、或电子数超过谱容量（不静默给出错误物理：宁可报错）。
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
    electrons = float(n_electrons)
    if not np.isfinite(electrons) or electrons < 0.0:
        raise ValueError(f"n_electrons must be finite and non-negative, got {n_electrons!r}")

    spectrum = _as_spectrum_tensor(evals, nspin)
    weights = _as_k_weights(kweights, spectrum.shape[1])
    active = _as_valid_bands(valid_bands, spectrum.shape)
    # 逐态权重 g_i = degeneracy·w_k，无效位为 0：它同时给出电荷被求根函数的求和权重与容量。
    state_weights = np.broadcast_to(degeneracy * weights[np.newaxis, :, np.newaxis], spectrum.shape)
    state_weights = state_weights[active]
    capacity = float(np.sum(state_weights))
    if electrons > capacity + 1e-12:
        raise ValueError(
            f"{electrons:.6g} electrons exceed the capacity {capacity:.6g} of "
            f"{spectrum.shape[1]} k points × {spectrum.shape[2]} bands with nspin={nspin}"
        )

    # 只对**真实**本征值求和/求根：无效位（pad）不进电荷、不进熵、不占容量。
    state_spectrum = spectrum[active]
    if not np.all(np.isfinite(state_spectrum)):
        raise ValueError("evals contains non-finite eigenvalues at valid_bands positions")
    fermi_energy = _solve_fermi_energy(state_spectrum, state_weights, electrons, sigma, method)
    offset = (state_spectrum - fermi_energy) / sigma
    filling = _calc_filling(offset, method)
    occupation = np.zeros(spectrum.shape)
    occupation[active] = degeneracy * filling
    entropy = float(np.sum(state_weights * _calc_entropy_density(filling, offset, method)))
    return occupation, float(fermi_energy), entropy
