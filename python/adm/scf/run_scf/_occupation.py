"""占据数步骤：固定整数占据 / 温度展宽（Mermin），以及"占据带前缀"的共用取用口径。

``σ = 0`` 是固定整数占据（每带 ``2/nspin`` 电子，闭壳层 ``nspin=1`` 时即 2），``σ > 0`` 走注入的
:func:`adm.scf.occupation.calc_occ_fermi_entropy`（分数占据 + 全局唯一 Fermi 能 + 电子熵）。
:func:`_occupied_bands` 是密度与三项能量 k-求和的**唯一**取用口径（只对占据非零前缀带求和），
避免四处各写一遍（ADR-0027 禁则 4：禁复制式重复）。

**自旋轴**（ADR-0032 决策1a/2）：``nspin=1`` 的容器是逐 k 平铺列表（``occupations[ik]``，既有
契约逐位不变）；``nspin=2`` 的容器多一层自旋轴（``occupations[ispin][ik]``，与
:func:`adm.scf.run_scf._eigensolve._solve_eigenvalues` 的 ``[ispin][ik]`` 返回同形）。两通道共享
唯一 Fermi 能（kernel 的 flatten + 单次 brentq 已实现），故每通道整数占据是 ``2/nspin``。
"""

from __future__ import annotations

import numpy as np


def _channel_indices(nspin):
    """自旋通道遍历序：``(None,)``（``nspin=1``，不包自旋层的平铺容器）或 ``0..nspin-1``。"""
    return (None,) if nspin == 1 else tuple(range(nspin))


def _channel_view(container, ispin):
    """取通道视图：``ispin is None`` 是平铺容器本身，否则是 ``container[ispin]``（逐通道嵌套）。"""
    return container if ispin is None else container[ispin]


def _pad_spectra(evals_all, nspin=1):
    """把各 k 的本征值列表 pad 成统一 ``nbands`` 的 ``(nspin, nk, nbands)`` 张量 + 有效带掩码。

    :func:`adm.scf.occupation.calc_occ_fermi_entropy` 只认规整张量（ADR-0025 决策 1），而稠密
    路径每个 k 的平面波球不一样大（``ng`` 随 k 变）。这里 pad 到最大 ``ng``，把无效位标进
    ``valid_bands``：占据 kernel 只对掩码内的态解电荷，故 pad 值（``nan``）不参与任何求和，
    也不占容量——不依赖"哨兵本征值足够高以致占据下溢成 0"这种隐性约定。

    ``nspin=1``（默认）时首轴长为 1，``evals_all`` 是逐 k 一维列表（既有契约）；``nspin=2`` 时
    ``evals_all`` 是逐通道嵌套 ``[ispin][ik]``，两通道共享同一张量以求解唯一 Fermi 能。
    """
    channels = [_channel_view(evals_all, ispin) for ispin in _channel_indices(nspin)]
    nbands = int(max(values.size for channel in channels for values in channel))
    spectrum = np.full((len(channels), len(channels[0]), nbands), np.nan)
    valid_bands = np.zeros((len(channels), len(channels[0]), nbands), dtype=bool)
    for ispin, channel in enumerate(channels):
        for ik, values in enumerate(channel):
            spectrum[ispin, ik, : values.size] = values
            valid_bands[ispin, ik, : values.size] = True
    return spectrum, valid_bands


def _calc_occupation(
    evals_all,
    number_of_electrons,
    number_of_occupied,
    smearing_sigma,
    smearing_method,
    kweights,
    calc_occ_fermi_entropy,
    nspin=1,
):
    """占据数 / 每 k 带数 / Fermi 能 / 熵：``σ > 0`` 走分数占据，``σ = 0`` 走固定整数占据。

    整数占据是**每通道**的 ``degeneracy = 2/nspin``（nspin=1 时 2 电子/带逐位不变；nspin=2
    时每通道每带 1 电子，两通道合计仍是 ``N_e``）。返回容器随 ``nspin`` 加一层自旋轴。
    """
    if smearing_sigma > 0.0:
        return _calc_occupation_smearing(
            evals_all,
            number_of_electrons,
            smearing_sigma,
            smearing_method,
            kweights,
            calc_occ_fermi_entropy,
            nspin,
        )
    degeneracy = 2.0 / nspin
    spectra = [_channel_view(evals_all, ispin) for ispin in _channel_indices(nspin)]
    occupations = [
        [np.full(number_of_occupied, degeneracy) for _ in channel] for channel in spectra
    ]
    number_of_bands = [[number_of_occupied] * len(channel) for channel in spectra]
    if nspin == 1:
        return occupations[0], number_of_bands[0], None, 0.0
    return occupations, number_of_bands, None, 0.0


def _calc_occupation_smearing(
    evals_all,
    number_of_electrons,
    smearing_sigma,
    smearing_method,
    kweights,
    calc_occ_fermi_entropy,
    nspin=1,
):
    """``σ > 0``：由**全部**本征值定分数占据与全局唯一 Fermi 能（谱不截断，电荷守恒无近似）。

    占据在远离 μ 处下溢为精确 0，于是密度只需前缀里占据非零的带，不需要人为的能带截断阈值。
    ``calc_occ_fermi_entropy`` 只认 ``(nspin, nk, nbands)`` 规整张量（ADR-0025 决策 1），故先
    把各 k 不同 ``ng`` 的谱 pad 成统一 ``nbands`` 并带上有效带掩码；单 k 也走同一条路径
    （``nk = 1``、``w = 1`` 时代数恒等），与引入 k 点前逐位相同。返回的占据按各 k 的 ``ng``
    切回一维（单 k 一维、多 k 每 k 一个数组的契约由驱动侧保持）。

    自旋（``nspin=2``）：两通道谱进同一张张量 ⇒ kernel 用**唯一** μ 同时定两个通道的占据
    （固定总电子数、磁矩自洽涌现，ADR-0032 决策1a），返回容器多一层自旋轴。
    """
    spectrum, valid_bands = _pad_spectra(evals_all, nspin)
    occupation_all, fermi_energy, entropy = calc_occ_fermi_entropy(
        spectrum,
        number_of_electrons,
        smearing_sigma,
        method=smearing_method,
        nspin=nspin,
        kweights=kweights,
        valid_bands=valid_bands,
    )
    spectra = [_channel_view(evals_all, ispin) for ispin in _channel_indices(nspin)]
    occupations = [
        [occupation_all[ispin, ik, : values.size] for ik, values in enumerate(channel)]
        for ispin, channel in enumerate(spectra)
    ]
    number_of_bands = [
        [int(np.count_nonzero(values)) for values in channel] for channel in occupations
    ]
    if nspin == 1:
        return occupations[0], number_of_bands[0], fermi_energy, entropy
    return occupations, number_of_bands, fermi_energy, entropy


def _occupied_bands(evecs_all, occupations, number_of_bands, ik, ispin=None):
    """第 ``ispin`` 通道第 ``ik`` 个 k 的占据带系数 ``(nband, ng)`` 与占据数。

    密度与三项能量的 k-求和共用这一取用口径（只对占据非零的前缀带求和），避免四处各写一遍。
    ``ispin is None``（``nspin=1``）时三层容器都按逐 k 平铺取（既有契约）；自旋时按逐通道嵌套
    ``[ispin][ik]`` 取（ADR-0032 决策2，与 :mod:`._eigensolve` 的返回同形）。
    """
    coefficients = _channel_view(evecs_all, ispin)
    per_band = _channel_view(occupations, ispin)
    counts = _channel_view(number_of_bands, ispin)
    nband = counts[ik]
    return coefficients[ik][:, :nband].T, per_band[ik][:nband]
