"""应力 XC 组装入口（state → ③ 项）对 golden 与守卫。

原 ``tests/python/test_stress_spin_gga.py`` 的"组装入口（state → ③）"段（ADR-0028 §3 包化拆分，
纯搬移：断言 / 容差 / 参数化 / 参考数据一字未改）。期望值来源与共享常量 / helper 见包级
:mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_spin_gga/test_assembly.py
"""

import numpy as np
import pytest

from adm.scf.stress_analytic import (
    TERM_NAMES,
    calc_stress_analytic,
    calc_stress_xc_analytic,
    voigt,
)
from adm.scf.stress_xc_spin import calc_stress_xc_terms

from .conftest import (
    GGA_CASES,
    GOLDEN_CELL,
    GRID_SHAPE,
    SPIN_CASES,
    _array,
    _gga_case,
    _golden_bound,
    _golden_grid,
    _penalty,
    _spin_case,
    needs_libxc,
)


# ------------------------------------------------------------------- 组装入口（state → ③）
def _density_grid():
    """golden 网格上的光滑正密度（``pbe_uniform`` 的常密度 + 两个谐波，与黄金文件同网格）。"""
    grid = np.arange(216)
    index = [grid // 36, (grid // 6) % 6, grid % 6]
    x = np.array([2.0 * np.pi * value / 6.0 for value in index])
    return 1.0 + 0.3 * np.cos(x[0]) + 0.2 * np.cos(x[1]) - 0.1 * np.cos(x[2])


def _cubic_pbe_state():
    return {
        "volume": float(np.linalg.det(GOLDEN_CELL)),
        "xc": "pbe",
        "rho_grid": _density_grid(),
        "grid_g_cart": _golden_grid(),
        "grid_shape": GRID_SHAPE,
    }


@needs_libxc
@pytest.mark.parametrize("path", GGA_CASES, ids=lambda path: path.stem)
def test_gga_assembly_reproduces_golden_total_from_the_density(path):
    """**只给密度**：③ 的组装（口径现算 ``E_xc``/``Σv·ρ`` + ``A`` 通量）等于 golden 总装。

    这一条把「state → :func:`gga_flux_field` → 三个核 → 对角+通量」整条链路对 golden 钉死；
    另给参考 SCF 的 ``xc_energy``/``rho_vxc_integral`` 时必须**直接用**（与 golden 标量同源）。
    """
    case = _gga_case(path)
    volume = case["volume"]
    state = {
        "volume": volume, "xc": "pbe", "rho_grid": case["rho"],
        "grid_g_cart": _golden_grid(), "grid_shape": GRID_SHAPE,
    }
    xc, flux = calc_stress_xc_terms(state, volume)
    _penalty("assembled total", voigt(xc), _array(case["raw"], "analytic_total", 6))
    _penalty("assembled flux", voigt(flux), _array(case["raw"], "analytic_flux", 6))
    weighted = {
        **state,
        "xc_energy": case["exc_energy"],
        "rho_vxc_integral": volume / case["npt"] * float(np.sum(case["vxc"] * case["rho"])),
    }
    xc_given, flux_given = calc_stress_xc_terms(weighted, volume)
    assert np.max(np.abs(xc_given - xc)) < _golden_bound(xc)
    assert np.array_equal(flux_given, flux)


@needs_libxc
@pytest.mark.parametrize("path", SPIN_CASES, ids=lambda path: path.stem)
def test_spin_assembly_reproduces_golden_total_from_the_density(path):
    """自旋分支：``rho_spin_grid`` → per-channel 对角 + 交叉通道通量 = golden 总装。"""
    case = _spin_case(path)
    volume = case["volume"]
    state = {
        "volume": volume, "xc": "pbe", "rho_spin_grid": case["density"],
        "grid_g_cart": _golden_grid(), "grid_shape": GRID_SHAPE,
    }
    xc, flux = calc_stress_xc_terms(state, volume)
    _penalty("assembled total", voigt(xc), _array(case["raw"], "analytic_total", 6))
    _penalty("assembled flux", voigt(flux), _array(case["raw"], "analytic_flux", 6))


def _scalar_state(density, volume):
    """最小 state：只给 ③ 需要的密度；球内数组给空（① ② ④⑤⑥⑦ 键缺失即留零矩阵）。"""
    return {
        "volume": volume,
        "cutoff": 0.0,
        "k_states": [],
        "g_cart": np.zeros((0, 3)),
        "rho_g": np.zeros(0, dtype=np.complex128),
        "rho_grid": density,
    }


def test_lda_scalar_state_keeps_the_legacy_xc_path():
    """``nspin=1`` + ``lda_pz``：③ 仍走 ``calc_stress_xc_analytic``（逐位零 churn），``xc_flux`` 恒零。"""
    density = _density_grid()
    volume = float(np.linalg.det(GOLDEN_CELL))
    stress = calc_stress_analytic(_scalar_state(density, volume))
    assert np.array_equal(stress.xc, calc_stress_xc_analytic(density, volume))
    assert np.array_equal(stress.xc_flux, np.zeros((3, 3)))
    assert set(stress.terms()) == set(TERM_NAMES)  # 七项名不变（xc_flux 只是诊断场）


@needs_libxc
def test_spin_lda_assembly_degenerates_to_the_scalar_kernel():
    """ζ=0（``ρ_up = ρ_down = ρ/2``）的 per-channel 对角项 == nspin=1 LDA-PZ 标量式。"""
    density = _density_grid()
    volume = float(np.linalg.det(GOLDEN_CELL))
    state = {"volume": volume, "rho_spin_grid": np.stack([density / 2.0, density / 2.0], axis=-1)}
    xc, flux = calc_stress_xc_terms(state, volume)
    scalar = calc_stress_xc_analytic(density, volume)
    assert np.max(np.abs(xc - scalar)) < _golden_bound(scalar)
    assert np.array_equal(flux, np.zeros((3, 3)))


@needs_libxc
def test_reference_xc_scalars_are_used_verbatim():
    """给出参考 SCF 标量时直接用：``xc_energy`` 加 Δ ⇒ 对角整体平移 ``Δ/Ω``（不重算 XC）。"""
    state = _cubic_pbe_state()
    volume = state["volume"]
    base = calc_stress_xc_terms({**state, "xc_energy": 2.0, "rho_vxc_integral": 1.0}, volume)[0]
    shifted = calc_stress_xc_terms(
        {**state, "xc_energy": 5.0, "rho_vxc_integral": 1.0}, volume)[0]
    assert np.allclose(shifted - base, np.eye(3) * 3.0 / volume, rtol=0.0, atol=1e-15)


def test_assembly_guards_reject_missing_inputs_and_unknown_xc():
    """缺密度 / 缺全网格谱入参 / 未知 ``xc`` 都显式报错（不猜、不静默给零）。"""
    volume = float(np.linalg.det(GOLDEN_CELL))
    with pytest.raises(ValueError, match="needs 'rho_spin_grid'"):
        calc_stress_xc_terms({"volume": volume}, volume)
    with pytest.raises(ValueError, match="full-grid spectral inputs"):
        calc_stress_xc_terms({"volume": volume, "xc": "pbe", "rho_grid": _density_grid()},
                             volume)
    with pytest.raises(ValueError, match="unsupported"):
        calc_stress_xc_terms({"volume": volume, "xc": "lda", "rho_grid": _density_grid()},
                             volume)
    with pytest.raises(ValueError, match=r"grid_g_cart must be"):
        calc_stress_xc_terms(
            {"volume": volume, "xc": "pbe", "rho_grid": _density_grid(),
             "grid_g_cart": _golden_grid()[:10], "grid_shape": GRID_SHAPE}, volume)
