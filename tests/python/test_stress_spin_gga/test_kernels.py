"""自旋 / GGA XC 应力参考核、通量场构造、错值变体与核守卫。

原 ``tests/python/test_stress_spin_gga.py`` 的"参考核 / 通量场 / TrapPinning / 守卫"段
（ADR-0028 §3 包化拆分，纯搬移：断言 / 容差 / 参数化 / 参考数据一字未改）。期望值来源与共享
常量 / helper 见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga/test_kernels.py
"""

import numpy as np
import pytest

from adm.scf.stress_analytic import voigt
from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin,
    calc_stress_gga_flux,
    calc_stress_xc_spin,
    calc_stress_xc_diagonal,
    gga_flux_field,
)

from .conftest import (
    GGA_CASES,
    GGA_DIR,
    GOLDEN_FD_TOL,
    GRID_SHAPE,
    SPIN_CASES,
    SPIN_DIR,
    TRAP_TOL,
    ZETA0_CASES,
    _array,
    _cartesian,
    _flux_from_vsigma,
    _gga_case,
    _gga_diagonal,
    _golden_bound,
    _golden_grid,
    _penalty,
    _read,
    _scalar,
    _spin_case,
    _spin_diagonal,
    needs_libxc,
)


# ------------------------------------------------------- nspin=1 GGA 三核对 golden 与 FD
@pytest.mark.parametrize("path", GGA_CASES, ids=lambda path: path.stem)
def test_gga_kernels_match_golden_and_finite_difference(path):
    """``A = 2·vsigma·∇ρ`` 通量核与对角核：逐分量 ``1e-12`` 对 golden、``1e-6`` 对 FD。"""
    case = _gga_case(path)
    raw = case["raw"]
    diagonal = _gga_diagonal(case)
    flux = calc_stress_gga_flux(case["flux"], case["gradient"], case["npt"])
    _penalty("diagonal", voigt(diagonal), _array(raw, "analytic_diagonal", 6))
    _penalty("flux", voigt(flux), _array(raw, "analytic_flux", 6))
    total = voigt(diagonal + flux)
    _penalty("total", total, _array(raw, "analytic_total", 6), _array(raw, "fd_xc", 6))
    # 迹等式 Tr σ_xc = (3/Ω)∂E_xc/∂lnΩ（体变 FD 交叉，实测 ~7e-11）。
    assert abs(float(total[:3].sum()) - _scalar(raw, "trace_fd_xc")) < 1e-9


@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_kernels_match_golden_and_finite_difference(path):
    """自旋 per-channel 对角核与交叉通道通量核：逐分量 ``1e-12`` 对 golden、``1e-6`` 对 FD。"""
    case = _spin_case(path)
    raw = case["raw"]
    diagonal = _spin_diagonal(case)
    flux = calc_stress_flux_spin(case["flux"], case["gradient"], case["npt"])
    _penalty("diagonal", voigt(diagonal), _array(raw, "analytic_diagonal", 6))
    _penalty("flux", voigt(flux), _array(raw, "analytic_flux", 6))
    total = voigt(diagonal + flux)
    _penalty("total", total, _array(raw, "analytic_total", 6), _array(raw, "fd_xc", 6))
    assert abs(float(total[:3].sum()) - _scalar(raw, "trace_fd_xc")) < 1e-9


@pytest.mark.parametrize("path", ZETA0_CASES, ids=lambda path: path.stem)
def test_zeta0_spin_kernels_degenerate_to_the_scalar_kernels(path):
    """``ρ_up = ρ_down``：自旋两核与 nspin=1 两核在同一批数组上逐位退化（实测 ≤5e-20）。"""
    raw = _read(path)
    npt, volume = int(_scalar(raw, "npt")), _scalar(raw, "volume")
    total_density = _array(raw, "rho_total", npt)
    total_potential = _array(raw, "vxc_total", npt)
    energy = _scalar(raw, "exc_energy_total")
    integral = volume / npt * float(np.sum(total_potential * total_density))
    scalar_diagonal = calc_stress_xc_diagonal(energy, integral, volume)
    spin_diagonal = calc_stress_xc_spin(
        energy, total_potential[:, None], total_density[:, None], volume, npt)
    assert np.max(np.abs(spin_diagonal - scalar_diagonal)) < _golden_bound(scalar_diagonal)
    gradient = _cartesian(raw, ("gradient_total",) * 3, npt)
    flux = _cartesian(raw, ("flux_total",) * 3, npt)
    scalar_flux = calc_stress_gga_flux(flux, gradient, npt)
    spin_flux = calc_stress_flux_spin(flux[:, None], gradient[:, None], npt)
    assert np.max(np.abs(spin_flux - scalar_flux)) < _golden_bound(scalar_flux)
    _penalty("zeta0 flux", voigt(spin_flux), _array(raw, "analytic_flux", 6))


@pytest.mark.parametrize("path", [GGA_DIR / "pbe_uniform.txt", SPIN_DIR / "spin_uniform.txt"],
                         ids=("pbe_uniform", "spin_uniform"))
def test_uniform_density_has_zero_flux_so_gga_equals_lda(path):
    """``∇ρ = 0`` ⇒ 通量逐位 0 ⇒ GGA XC 应力逐位等于纯对角项（LDA 退化）。"""
    if path.parent == GGA_DIR:
        case, kernel = _gga_case(path), calc_stress_gga_flux
    else:
        case, kernel = _spin_case(path), calc_stress_flux_spin
    assert np.array_equal(case["flux"], np.zeros_like(case["flux"]))
    assert np.array_equal(kernel(case["flux"], case["gradient"], case["npt"]), np.zeros((3, 3)))


# ----------------------------------------------- 通量场构造（A = 2·vsigma·∇ρ）对 golden 逐场
@needs_libxc
@pytest.mark.parametrize("path", GGA_CASES + SPIN_CASES, ids=lambda path: path.stem)
def test_flux_field_reproduces_the_golden_gradient_and_flux(path):
    """``gga_flux_field`` 从密度独立重建 ``∇ρ`` 与 ``A``：与 golden 逐位相同（实测差 0.0）。

    这一条独立于三个核，钉死「对角系数 2·vsigma_aa / 交叉 vsigma_ud 无因子 2 / 总密度掩码」
    三件事——它们任一错都会让重建的 ``A`` 偏离 golden。
    """
    if path.parent == GGA_DIR:
        case = _gga_case(path)
        density = case["rho"][:, None]
        gradient, flux = case["gradient"][:, None], case["flux"][:, None]
    else:
        case = _spin_case(path)
        density, gradient, flux = case["density"], case["gradient"], case["flux"]
    computed_gradient, computed_flux = gga_flux_field(density, _golden_grid(), GRID_SHAPE)
    assert np.max(np.abs(computed_gradient - gradient)) < _golden_bound(gradient)
    assert np.max(np.abs(computed_flux - flux)) < _golden_bound(flux)


@needs_libxc
def test_vacuum_points_carry_no_flux_field():
    """总密度掩码：真空点（``ρ_up + ρ_down ≤ 1e-14``）的 ``A`` 逐位 0（vsigma ∝ ρ^{-4/3} 不得进通量）。"""
    case = _spin_case(SPIN_DIR / "spin_vacuum.txt")
    _gradient, flux = gga_flux_field(case["density"], _golden_grid(), GRID_SHAPE)
    vacuum = case["density"].sum(axis=-1) <= 1e-14
    assert int(vacuum.sum()) > 0
    assert np.all(flux[vacuum] == 0.0)


# ------------------------------------------------------------------- 错值变体（TrapPinning）
@pytest.mark.parametrize("name", ["pbe_isotropic", "pbe_anisotropic"])
def test_gga_flux_sign_factor_and_presence_are_pinned_by_fd(name):
    """漏通量 / 翻符号 / 错因子 2 都与 FD 差出 ``1e-6`` 以上（正确式 < ``1e-6``）。"""
    case = _gga_case(GGA_DIR / f"{name}.txt")
    finite_difference = _array(case["raw"], "fd_xc", 6)
    diagonal = voigt(_gga_diagonal(case))
    flux = voigt(calc_stress_gga_flux(case["flux"], case["gradient"], case["npt"]))
    assert np.max(np.abs(diagonal + flux - finite_difference)) < GOLDEN_FD_TOL
    variants = {
        "missing flux": diagonal,
        "flipped sign": diagonal - flux,
        "doubled flux": diagonal + 2.0 * flux,
    }
    for label, variant in variants.items():
        assert np.max(np.abs(variant - finite_difference)) > TRAP_TOL, label


@pytest.mark.parametrize("path", [p for p in SPIN_CASES if "uniform" not in p.stem],
                         ids=lambda path: path.stem)
def test_cross_channel_vsigma_is_pinned_by_fd(path):
    """交叉通道 ``vsigma_ud``：漏项 / 错因子 2 / 翻符号都与 FD 差出 ``1e-6`` 以上。"""
    case = _spin_case(path)
    finite_difference = _array(case["raw"], "fd_xc", 6)
    diagonal = _spin_diagonal(case)
    gradient = case["gradient"]
    correct = calc_stress_flux_spin(
        _flux_from_vsigma(case["vsigma"], gradient), gradient, case["npt"])
    assert np.max(np.abs(voigt(diagonal + correct) - finite_difference)) < GOLDEN_FD_TOL
    # 重建的通量场必须与 golden 的 A 逐位一致（系数口径的唯一性）。
    assert np.max(
        np.abs(_flux_from_vsigma(case["vsigma"], gradient) - case["flux"])
    ) < _golden_bound(case["flux"])
    for label, cross in (("missing cross", 0.0), ("double cross", 2.0), ("flipped cross", -1.0)):
        variant = calc_stress_flux_spin(
            _flux_from_vsigma(case["vsigma"], gradient, cross), gradient, case["npt"])
        assert np.max(np.abs(voigt(diagonal + variant) - finite_difference)) > TRAP_TOL, label


@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_diagonal_needs_the_full_vxc_not_vrho(path):
    """U8 自旋版：对角只喂 ``vrho``（漏 ``−∇·A``）与 FD 差出 ``1e-6`` 以上。

    ``spin_uniform`` 是**如实记录的退化**：``∇ρ = 0 ⇒ A = 0 ⇒ vrho == v_xc``，两种口径无法区分。
    """
    case = _spin_case(path)
    finite_difference = _array(case["raw"], "fd_xc", 6)
    flux = voigt(calc_stress_flux_spin(case["flux"], case["gradient"], case["npt"]))
    deviation = np.max(np.abs(voigt(_spin_diagonal(case, case["vrho"])) + flux
                              - finite_difference))
    if "uniform" in path.stem:
        assert deviation < TRAP_TOL
    else:
        assert deviation > TRAP_TOL


# ----------------------------------------------------------------------------- 核的守卫
def _small_fields(npt=4):
    gradient = np.zeros((npt, 3))
    flux = np.zeros((npt, 3))
    density = np.full((npt, 2), 0.5)
    potential = np.full((npt, 2), -0.25)
    return flux, gradient, density, potential


def test_kernels_reject_bad_shapes_and_non_finite_values():
    """形状/有限性/标量守卫在任何计算前拒绝（不静默给错值）。"""
    flux, gradient, density, potential = _small_fields()
    with pytest.raises(ValueError, match=r"flux_cart must be \(npt, 3\)"):
        calc_stress_gga_flux(flux[:, :2], gradient, 4)
    with pytest.raises(ValueError, match="non-finite"):
        calc_stress_gga_flux(np.full((4, 3), np.nan), gradient, 4)
    with pytest.raises(ValueError, match="npt must be positive"):
        calc_stress_gga_flux(flux, gradient, 0)
    with pytest.raises(ValueError, match="shapes differ"):
        calc_stress_gga_flux(flux[:3], gradient, 4)
    with pytest.raises(ValueError, match=r"flux_spin must be \(npt, nspin, 3\)"):
        calc_stress_flux_spin(flux, gradient, 4)
    with pytest.raises(ValueError, match="nspin in"):
        calc_stress_xc_spin(-1.0, np.zeros((4, 3)), density, 8.0, 4)
    with pytest.raises(ValueError, match="differ"):
        calc_stress_xc_spin(-1.0, potential, np.full((4, 1), 0.5), 8.0, 4)
    with pytest.raises(ValueError, match="volume must be positive"):
        calc_stress_xc_diagonal(-1.0, -2.0, -8.0)
