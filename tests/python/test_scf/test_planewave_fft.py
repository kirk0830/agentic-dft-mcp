"""平面波枚举与 FFT 往返/归一化（原 ``test_scf.py`` "平面波与 FFT" 节的纯搬移）。

共享夹具/常量见包级 :mod:`conftest`；断言 / 容差一字未改。
"""

import numpy as np
import pytest

from abk.scf import calc_kinetic, calc_rho_from_wfc, fft_g_to_grid, fft_grid_to_g

from .conftest import SI_CUTOFF_HARTREE


# --------------------------------------------------------------------------- 平面波与 FFT


def test_enumerate_planewaves_sphere_and_padded_grid(si_planewaves):
    pws = si_planewaves
    shape = np.asarray(pws["grid_shape"])
    # 抗混叠：网格必须能表示到 2·Gmax，即四周留够一倍余量（奇数点，含 0）
    assert np.all(shape % 2 == 1)
    assert np.prod(shape) == pws["npt"]
    assert pws["integer_triples"].shape == (pws["npt"], 3)

    # 球内/球外由 |G|²/2 ≤ cutoff 精确定义，边界分量不被浮点舍入丢掉
    sphere_kinetic = pws["kinetic"][pws["sphere_index"]]
    outside_kinetic = pws["kinetic"][~pws["inside"]]
    assert np.all(sphere_kinetic <= SI_CUTOFF_HARTREE * (1.0 + 1e-12))
    assert np.all(outside_kinetic > SI_CUTOFF_HARTREE)
    assert pws["ng"] == sphere_kinetic.size > 0

    # 球对 -G 封闭（实场密度可无失真往返 FFT 的前提）；三元组按网格取模后唯一定位分量
    modulus = tuple(int(v) for v in shape)
    sphere = {
        tuple(int(value) % size for value, size in zip(triple, modulus))
        for triple in pws["sphere_triples"]
    }
    for triple in sphere:
        opposite = tuple((-value) % size for value, size in zip(triple, modulus))
        assert opposite in sphere
    assert np.allclose(pws["g_cart"][pws["sphere_index"]].sum(axis=0), 0.0, atol=1e-10)

    # 整数三元组必须按 FFT 频率序排列：展平下标 = 三元组的取模位置
    flat = np.ravel_multi_index(
        (pws["integer_triples"] % shape).T, shape
    )
    assert np.array_equal(flat, np.arange(pws["npt"]))


def test_fft_round_trip_and_normalization(si_planewaves):
    pws = si_planewaves
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    npt = pws["npt"]

    rng = np.random.default_rng(20240501)
    coefficients = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    grid = fft_g_to_grid(coefficients, grid_shape)
    assert np.allclose(fft_grid_to_g(grid, grid_shape), coefficients, atol=1e-12)

    # G = 0 单分量 → 常场 1；其积分 = 体积（ρ(G)=1 即平均密度 1）
    unit = np.zeros(npt, dtype=np.complex128)
    unit[0] = 1.0
    constant = fft_g_to_grid(unit, grid_shape)
    assert np.allclose(constant, 1.0)
    assert constant.real.sum() * volume / npt == pytest.approx(volume, rel=1e-12)


def test_calc_kinetic_free_electron_matches_analytic(si_planewaves):
    """自由电子气（最低若干平面波各占 2 电子）的动能与解析值 2·Σ|G|²/2 一致。"""
    pws = si_planewaves
    volume = pws["volume"]
    grid_shape = tuple(pws["grid_shape"])
    kinetic = pws["kinetic"][pws["sphere_index"]]  # 球内（wfc_sphere 的下标空间）

    number_of_bands = 4
    order = np.argsort(kinetic, kind="stable")[:number_of_bands]
    # 球内波函数系数（每个 band 一个平面波）
    wfc_sphere = np.zeros((number_of_bands, pws["ng"]), dtype=np.complex128)
    for band, index in enumerate(order):
        wfc_sphere[band, index] = 1.0
    wfc_g = np.zeros((number_of_bands, pws["npt"]), dtype=np.complex128)
    wfc_g[:, pws["sphere_index"]] = wfc_sphere
    occupation = np.full(number_of_bands, 2.0)

    applied = calc_kinetic(wfc_sphere, kinetic)
    assert np.allclose(applied, wfc_sphere * kinetic[None, :])

    kinetic_energy = float(occupation @ (np.abs(wfc_sphere) ** 2 @ kinetic))
    # 测试内独立重算 |G|²：倒格矢 = 2π·inv(cell)ᵀ，整数三元组由 FFT 频率序给出
    reciprocal = 2.0 * np.pi * np.linalg.inv(pws["cell"]).T
    reference = 0.5 * np.einsum(
        "ij,ij->i", pws["integer_triples"] @ reciprocal, pws["integer_triples"] @ reciprocal
    )
    analytic = float(occupation @ np.sort(reference)[:number_of_bands])
    assert kinetic_energy == pytest.approx(analytic, rel=1e-12)

    # 单平面波的 |ψ|² 处处为 1/Ω：4 个 band × 2 电子 → ρ = 8/Ω，电荷 = 8
    rho_grid = calc_rho_from_wfc(wfc_g, occupation, volume, grid_shape)
    assert np.allclose(rho_grid, 8.0 / volume)
    assert rho_grid.sum() * volume / rho_grid.size == pytest.approx(8.0, rel=1e-12)
