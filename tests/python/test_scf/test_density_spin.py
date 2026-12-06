"""自旋分辨价电子密度 kernel（``calc_rho_from_wfc_spin``，ADR-0032 决策2 通道末轴）。

合成波函数锚点全部独立于 kernel 实现：电荷归一用平面波基的正交归一
（``∫|ψ|² = Σ_G|c_G|²``），解析锚点直接用 ``e^{iG·r}`` 在网格点上求值，
不经 ``fft_g_to_grid``。期望 ρ_σ(r) = Σ_b f_{σb}|ψ_{σb}(r)|²，输出 ``(npt, nspin)``。
"""

import numpy as np
import pytest

from abk.scf import calc_rho_from_wfc
from abk.scf.density import calc_rho_from_wfc_spin


def _flat_coefficients(pws, sphere_values):
    """球内系数 ``sphere_values``（长度 ng）铺到展平网格（球外为 0）。"""
    flat = np.zeros(pws["npt"], dtype=np.complex128)
    flat[pws["sphere_index"]] = sphere_values
    return flat


def _local_index(pws, triple):
    """球内整数三元组 ``triple`` 的局部索引（球对 -G 封闭，故 -triple 必在球内）。"""
    matches = np.flatnonzero(np.all(pws["sphere_triples"] == np.asarray(triple), axis=1))
    assert matches.size == 1, f"triple {triple} not in the plane-wave sphere"
    return int(matches[0])


def _psi_analytic(pws, terms):
    """网格点上直接求 ``ψ(r) = (1/√V) Σ_G c_G e^{iG·r}``（独立于 FFT 实现）。

    ``terms`` 是 ``(局部球内索引, 系数)`` 列表；网格点取 FFT 频率序整数三元组对应的
    ``r = n/N``（分数坐标），故 ``G·r = 2π t·(n/N)``。
    """
    shape = np.asarray(pws["grid_shape"], dtype=np.float64)
    mesh = np.indices(tuple(int(v) for v in shape)).reshape(3, -1) / shape[:, None]
    psi = np.zeros(pws["npt"], dtype=np.complex128)
    for local, coefficient in terms:
        triple = np.asarray(pws["sphere_triples"][local], dtype=np.float64)
        psi += coefficient * np.exp(2j * np.pi * (triple @ mesh))
    return psi / np.sqrt(pws["volume"])


def test_charge_normalization_per_channel_and_total(si_planewaves):
    """Σ_r ρ_σ·dV = Σ_b f_σb（每通道）；总电荷 = Σ_σ Σ_b f_σb。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]
    rng = np.random.default_rng(20261206)

    nspin, nbands = 2, 4
    wfc_g_spin = np.zeros((nspin, nbands, npt), dtype=np.complex128)
    for ispin in range(nspin):
        for band in range(nbands):
            values = rng.normal(size=pws["ng"]) + 1j * rng.normal(size=pws["ng"])
            wfc_g_spin[ispin, band] = _flat_coefficients(pws, values / np.linalg.norm(values))
    occupation_spin = np.array([[1.0, 0.5, 1.0, 0.25], [0.25, 1.0, 0.0, 0.5]])

    rho_grid = calc_rho_from_wfc_spin(wfc_g_spin, occupation_spin, volume, grid_shape)
    assert rho_grid.shape == (npt, nspin)
    assert np.isrealobj(rho_grid)

    # 平面波基正交归一：每带 ∫|ψ|² = Σ_G|c_G|²，故电荷 = Σ_b f_σb Σ_G |c_σbG|²。
    norms = np.sum(np.abs(wfc_g_spin) ** 2, axis=2)
    expected = np.sum(occupation_spin * norms, axis=1)
    charge = rho_grid.sum(axis=0) * volume / npt
    assert np.allclose(charge, expected, rtol=1e-12, atol=1e-14)
    assert np.allclose(charge, np.sum(occupation_spin, axis=1), rtol=1e-12, atol=1e-14)
    assert charge[0] == pytest.approx(2.75, rel=1e-12)
    assert charge[1] == pytest.approx(1.75, rel=1e-12)
    assert charge.sum() == pytest.approx(np.sum(occupation_spin), rel=1e-12)


def test_zero_magnetization_channels_split_total_density(si_planewaves):
    """两通道相同波函数 + 占据各半 ⇒ ρ_up = ρ_down = ρ_total/2，ζ = 0。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]
    rng = np.random.default_rng(20261207)

    nbands = 3
    wfc_g = np.zeros((nbands, npt), dtype=np.complex128)
    for band in range(nbands):
        values = rng.normal(size=pws["ng"]) + 1j * rng.normal(size=pws["ng"])
        wfc_g[band] = _flat_coefficients(pws, values)

    rho_total = calc_rho_from_wfc(wfc_g, np.full(nbands, 2.0), volume, grid_shape)
    rho_spin = calc_rho_from_wfc_spin(
        np.stack([wfc_g, wfc_g]),
        np.stack([np.full(nbands, 1.0), np.full(nbands, 1.0)]),
        volume,
        grid_shape,
    )
    assert np.array_equal(rho_spin[:, 0], rho_spin[:, 1])
    assert np.allclose(2.0 * rho_spin[:, 0], rho_total, rtol=1e-12, atol=1e-15)
    assert np.all(rho_spin[:, 0] - rho_spin[:, 1] == 0.0)


def test_nspin1_superset_matches_calc_rho_from_wfc(si_planewaves):
    """nspin=1（occupation 含简并 2）与 :func:`calc_rho_from_wfc` 逐位一致。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]
    rng = np.random.default_rng(20261208)

    nbands = 4
    wfc_g = np.zeros((nbands, npt), dtype=np.complex128)
    for band in range(nbands):
        values = rng.normal(size=pws["ng"]) + 1j * rng.normal(size=pws["ng"])
        wfc_g[band] = _flat_coefficients(pws, values)
    occupation = np.array([2.0, 1.0, 0.5, 0.0])

    reference = calc_rho_from_wfc(wfc_g, occupation, volume, grid_shape)
    rho_spin = calc_rho_from_wfc_spin(
        wfc_g[None], occupation[None], volume, grid_shape
    )
    assert rho_spin.shape == (npt, 1)
    assert np.array_equal(rho_spin[:, 0], reference)


def test_full_polarization_drops_down_channel(si_planewaves):
    """f_down = 0 ⇒ ρ_down ≡ 0，ρ_up 等于同一占据的 nspin=1 结果。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]
    rng = np.random.default_rng(20261209)

    nbands = 3
    wfc_g = np.zeros((nbands, npt), dtype=np.complex128)
    for band in range(nbands):
        values = rng.normal(size=pws["ng"]) + 1j * rng.normal(size=pws["ng"])
        wfc_g[band] = _flat_coefficients(pws, values)
    occupation_up = np.array([1.0, 0.5, 0.25])
    occupation_spin = np.stack([occupation_up, np.zeros(nbands)])

    rho_spin = calc_rho_from_wfc_spin(
        np.stack([wfc_g, wfc_g]), occupation_spin, volume, grid_shape
    )
    assert np.all(rho_spin[:, 1] == 0.0)
    reference = calc_rho_from_wfc(wfc_g, occupation_up, volume, grid_shape)
    assert np.array_equal(rho_spin[:, 0], reference)


def test_analytic_complex_plane_wave(si_planewaves):
    """单一复平面波：|ψ|² = 1/V 处处（ψ² 会带 e^{2iG·r} 相位，故本锚点抓复数错）。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]

    nonzero = np.flatnonzero(np.any(pws["sphere_triples"] != 0, axis=1))
    local = int(nonzero[0])
    wfc_g_spin = np.zeros((2, 1, npt), dtype=np.complex128)
    wfc_g_spin[0, 0, pws["sphere_index"][local]] = 1.0
    wfc_g_spin[1, 0, pws["sphere_index"][local]] = 1.0
    occupation_spin = np.array([[1.0], [0.5]])

    rho_grid = calc_rho_from_wfc_spin(wfc_g_spin, occupation_spin, volume, grid_shape)
    psi = _psi_analytic(pws, [(local, 1.0)])
    assert np.allclose(rho_grid[:, 0], np.abs(psi) ** 2, rtol=1e-12, atol=1e-18)
    assert np.allclose(rho_grid[:, 1], 0.5 * np.abs(psi) ** 2, rtol=1e-12, atol=1e-18)
    # 解析常数：单平面波归一化后 |ψ|² = 1/V（与网格无关）。
    assert np.allclose(rho_grid[:, 0], 1.0 / volume, rtol=1e-12)


def test_analytic_cosine_superposition(si_planewaves):
    """±G 等权叠加 ⇒ ψ(r) = √(2/V)cos(G·r)，ρ(r) = f·(2/V)cos²(G·r)。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]

    nonzero = np.flatnonzero(np.any(pws["sphere_triples"] != 0, axis=1))
    local = int(nonzero[0])
    triple = pws["sphere_triples"][local]
    opposite = _local_index(pws, -triple)
    assert opposite != local

    amplitude = 1.0 / np.sqrt(2.0)
    wfc_g = np.zeros(npt, dtype=np.complex128)
    wfc_g[pws["sphere_index"][local]] = amplitude
    wfc_g[pws["sphere_index"][opposite]] = amplitude
    occupation_spin = np.array([[1.0], [1.0]])

    rho_grid = calc_rho_from_wfc_spin(
        np.stack([wfc_g[None], wfc_g[None]]), occupation_spin, volume, grid_shape
    )
    psi = _psi_analytic(pws, [(local, amplitude), (opposite, amplitude)])
    assert np.allclose(rho_grid[:, 0], np.abs(psi) ** 2, rtol=1e-12, atol=1e-18)
    assert np.allclose(rho_grid[:, 1], np.abs(psi) ** 2, rtol=1e-12, atol=1e-18)
    assert rho_grid.sum(axis=0).sum() * volume / npt == pytest.approx(2.0, rel=1e-12)


def test_calc_rho_from_wfc_spin_rejects_bad_inputs(si_planewaves):
    """nspin ∉ {1,2}、维数/占据形状不符、非有限输入均 ValueError。"""
    pws = si_planewaves
    volume, grid_shape, npt = pws["volume"], tuple(pws["grid_shape"]), pws["npt"]
    coefficients = np.zeros((2, 2, npt), dtype=np.complex128)
    occupation = np.ones((2, 2))

    with pytest.raises(ValueError, match="nspin"):
        calc_rho_from_wfc_spin(np.zeros((3, 2, npt)), np.ones((3, 2)), volume, grid_shape)
    with pytest.raises(ValueError, match="wfc_g_spin"):
        calc_rho_from_wfc_spin(np.zeros((2, npt)), occupation, volume, grid_shape)
    with pytest.raises(ValueError, match="occupation_spin"):
        calc_rho_from_wfc_spin(coefficients, np.ones((2, 3)), volume, grid_shape)

    nonfinite = coefficients.copy()
    nonfinite[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        calc_rho_from_wfc_spin(nonfinite, occupation, volume, grid_shape)
    nonfinite_occupation = occupation.copy()
    nonfinite_occupation[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        calc_rho_from_wfc_spin(coefficients, nonfinite_occupation, volume, grid_shape)


def test_calc_rho_from_wfc_spin_is_exported_from_package_namespace():
    """BL-spin-05 补 BL-spin-04 的导出缺口：包命名空间可见、与 density 模块是同一对象。"""
    import abk.scf

    assert abk.scf.calc_rho_from_wfc_spin is calc_rho_from_wfc_spin
    assert "calc_rho_from_wfc_spin" in abk.scf.__all__
