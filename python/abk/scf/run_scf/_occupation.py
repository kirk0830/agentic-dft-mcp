"""占据数步骤：固定整数占据 / 温度展宽（Mermin），以及"占据带前缀"的共用取用口径。

``σ = 0`` 是闭壳层固定占据（每带 2 电子），``σ > 0`` 走注入的
:func:`abk.scf.occupation.calc_occ_fermi_entropy`（分数占据 + 全局唯一 Fermi 能 + 电子熵）。
:func:`_occupied_bands` 是密度与三项能量 k-求和的**唯一**取用口径（只对占据非零前缀带求和），
避免四处各写一遍（ADR-0027 禁则 4：禁复制式重复）。
"""

from __future__ import annotations

import numpy as np


def _pad_spectra(evals_all):
    """把各 k 的本征值列表 pad 成统一 ``nbands`` 的 ``(1, nk, nbands)`` 张量 + 有效带掩码。

    :func:`abk.scf.occupation.calc_occ_fermi_entropy` 只认规整张量（ADR-0025 决策 1），而稠密
    路径每个 k 的平面波球不一样大（``ng`` 随 k 变）。这里 pad 到最大 ``ng``，把无效位标进
    ``valid_bands``：占据 kernel 只对掩码内的态解电荷，故 pad 值（``nan``）不参与任何求和，
    也不占容量——不依赖"哨兵本征值足够高以致占据下溢成 0"这种隐性约定。
    """
    widths = np.array([values.size for values in evals_all], dtype=np.intp)
    nbands = int(widths.max())
    spectrum = np.full((1, widths.size, nbands), np.nan)
    valid_bands = np.zeros((1, widths.size, nbands), dtype=bool)
    for ik, values in enumerate(evals_all):
        spectrum[0, ik, : values.size] = values
        valid_bands[0, ik, : values.size] = True
    return spectrum, valid_bands


def _calc_occupation(
    evals_all,
    number_of_electrons,
    number_of_occupied,
    smearing_sigma,
    smearing_method,
    kweights,
    calc_occ_fermi_entropy,
):
    """占据数 / 每 k 带数 / Fermi 能 / 熵：``σ > 0`` 走分数占据，``σ = 0`` 走固定整数占据。"""
    if smearing_sigma > 0.0:
        return _calc_occupation_smearing(
            evals_all,
            number_of_electrons,
            smearing_sigma,
            smearing_method,
            kweights,
            calc_occ_fermi_entropy,
        )
    occupations = [np.full(number_of_occupied, 2.0) for _ in evals_all]
    return occupations, [number_of_occupied] * len(evals_all), None, 0.0


def _calc_occupation_smearing(
    evals_all,
    number_of_electrons,
    smearing_sigma,
    smearing_method,
    kweights,
    calc_occ_fermi_entropy,
):
    """``σ > 0``：由**全部**本征值定分数占据与全局唯一 Fermi 能（谱不截断，电荷守恒无近似）。

    占据在远离 μ 处下溢为精确 0，于是密度只需前缀里占据非零的带，不需要人为的能带截断阈值。
    ``calc_occ_fermi_entropy`` 只认 ``(nspin, nk, nbands)`` 规整张量（ADR-0025 决策 1），故先
    把各 k 不同 ``ng`` 的谱 pad 成统一 ``nbands`` 并带上有效带掩码；单 k 也走同一条路径
    （``nk = 1``、``w = 1`` 时代数恒等），与引入 k 点前逐位相同。返回的占据按各 k 的 ``ng``
    切回一维（单 k 一维、多 k 每 k 一个数组的契约由驱动侧保持）。
    """
    spectrum, valid_bands = _pad_spectra(evals_all)
    occupation_all, fermi_energy, entropy = calc_occ_fermi_entropy(
        spectrum,
        number_of_electrons,
        smearing_sigma,
        method=smearing_method,
        kweights=kweights,
        valid_bands=valid_bands,
    )
    occupations = [
        occupation_all[0, ik, : values.size] for ik, values in enumerate(evals_all)
    ]
    number_of_bands = [int(np.count_nonzero(values)) for values in occupations]
    return occupations, number_of_bands, fermi_energy, entropy


def _occupied_bands(evecs_all, occupations, number_of_bands, ik):
    """第 ``ik`` 个 k 的占据带系数 ``(nband, ng)`` 与占据数。

    密度与三项能量的 k-求和共用这一取用口径（只对占据非零的前缀带求和），避免四处各写一遍。
    """
    nband = number_of_bands[ik]
    return evecs_all[ik][:, :nband].T, occupations[ik][:nband]
