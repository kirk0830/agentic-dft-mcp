"""势能 kernel 的 cupy device 对应物：LDA-PZ 泛函（非极化 / 共线自旋分辨 XC **势**）。

**单一 PZ 公式**（ADR-0019 / ADR-0027 禁重复实现）：两类泛函共用同一个相关闭式
:func:`_pz_correlation`（``(A, B, C, D, β1, β2, γ)`` 参数化），非极化与全极化各一套常数
（非极化常数**唯一来源** = :mod:`adm.scf.potential` 的 ``_PZ_*``）。

- :func:`calc_lda_pz`（原先在 :mod:`adm.scf.stress_gpu`，wave-26/N1 迁此；``stress_gpu``
  重导出保持 API 不变）：非极化 ``(ε_xc, v_xc)``，镜像
  :func:`adm.scf.potential.calc_exc_vxc_lda_pz`。
- :func:`calc_lda_pz_spin`（wave-26/N1 新）：共线自旋分辨 ``(..., nspin)``
  ``nspin ∈ {1, 2}`` 的 XC 势核，镜像 :func:`adm.scf.potential.calc_exc_vxc_lda_spin`
  （libxc ``LDA_X`` + ``LDA_C_PZ``）：交换精确自旋标度 + PZ81 ζ 插值。

**辨析**：本模块是 **XC 势核**（ρ → ε_xc, v_xc^σ）；应力张量核 :mod:`adm.scf.stress_spin_gpu`
（``calc_xc_spin`` 以 ``v_xc^σ`` 为输入、算 ``σ_xc``）不是势核，勿混淆。全部运算是逐点式
（elementwise），无 FFT、无布尔 mask 动态形状（分支一律 ``cupy.where`` 合并）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import potential

if TYPE_CHECKING:
    import cupy as cp

__all__ = ["calc_lda_pz", "calc_lda_pz_spin"]

#: PZ81 非极化相关参数组 ``(A, B, C, D, β1, β2, γ)``——**单一来源** :mod:`adm.scf.potential`。
_PZ_PARAMAGNETIC = (
    potential._PZ_A,
    potential._PZ_B,
    potential._PZ_C,
    potential._PZ_D,
    potential._PZ_BETA1,
    potential._PZ_BETA2,
    potential._PZ_GAMMA,
)

#: PZ81 全极化（ζ=±1）相关参数组 ``(A, B, C, D, β1, β2, γ)``（Hartree，e²=1）：与非极化同一
#: 闭式（``rs < 1`` 对数支 / ``rs ≥ 1`` 有理支），常数取自 Perdew-Zunger 1981 极化行。
_PZ_FERROMAGNETIC = (0.01555, -0.0269, 0.0007, -0.0048, 1.3981, 0.2611, -0.0843)

#: PZ81 自旋插值函数 ``f(ζ)`` 的归一化分母 ``2^{4/3} − 2``（``f(±1) = 1``、``f(0) = 0``）。
_PZ_SPIN_DENOMINATOR = 2.0 ** (4.0 / 3.0) - 2.0

#: 交换能/势的无量纲前因子 ``−(3/4)(3/π)^{1/3}``（``ε_x(n) = 前因子·n^{1/3}``）。
_PZ_EXCHANGE_PREFACTOR = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0)


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.potential_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _pz_correlation(cupy, rs: cp.ndarray, params: tuple) -> tuple[cp.ndarray, cp.ndarray]:
    """PZ81 相关能/势闭式 ``(ε_c, v_c)``，``params`` = ``(A, B, C, D, β1, β2, γ)``。

    ``v_c = ε_c − (rs/3)·dε_c/drs`` 的等价闭式；``rs < 1`` 对数支 / ``rs ≥ 1`` 有理支用
    ``cupy.where`` 合并（无布尔 mask 动态形状）。非极化与全极化两套参数共用本式（禁第二套）。
    """
    coefficient_a, coefficient_b, coefficient_c, coefficient_d, beta1, beta2, gamma = params
    low = rs < 1.0
    rs_low = cupy.where(low, rs, 1.0)
    log_rs = cupy.log(rs_low)
    correlation_low = (
        coefficient_a * log_rs
        + coefficient_b
        + coefficient_c * rs_low * log_rs
        + coefficient_d * rs_low
    )
    potential_low = (
        coefficient_a * log_rs
        + (coefficient_b - coefficient_a / 3.0)
        + (2.0 / 3.0) * coefficient_c * rs_low * log_rs
        + (2.0 * coefficient_d - coefficient_c) / 3.0 * rs_low
    )
    rs_high = cupy.where(low, 1.0, rs)
    sqrt_high = cupy.sqrt(rs_high)
    denominator = 1.0 + beta1 * sqrt_high + beta2 * rs_high
    correlation_high = gamma / denominator
    potential_high = (
        correlation_high
        * (1.0 + (7.0 / 6.0) * beta1 * sqrt_high + (4.0 / 3.0) * beta2 * rs_high)
        / denominator
    )
    return (
        cupy.where(low, correlation_low, correlation_high),
        cupy.where(low, potential_low, potential_high),
    )


def calc_lda_pz(density: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """LDA-PZ 泛函的 device 逐点式（``(ε_xc, v_xc)``；常量取自 :mod:`adm.scf.potential`）。

    同 :func:`adm.scf.potential.calc_exc_vxc_lda_pz` 逐式同构；真空（``ρ ≤ 1e-14``）置零、
    ``rs < 1`` / ``rs ≥ 1`` 两支用 ``cupy.where`` 合并（无布尔 mask 动态形状）。
    """
    cupy = _import_cupy()
    values = cupy.asarray(density, dtype=cupy.float64)
    occupied = values > 1e-14
    safe_rho = cupy.where(occupied, values, 1.0)
    rs = (3.0 / (4.0 * np.pi * safe_rho)) ** (1.0 / 3.0)
    exchange_energy = _PZ_EXCHANGE_PREFACTOR * safe_rho ** (1.0 / 3.0)
    exchange_potential = 4.0 / 3.0 * exchange_energy
    correlation_energy, correlation_potential = _pz_correlation(cupy, rs, _PZ_PARAMAGNETIC)
    exc = cupy.where(occupied, exchange_energy + correlation_energy, 0.0)
    vxc = cupy.where(occupied, exchange_potential + correlation_potential, 0.0)
    return exc, vxc


def calc_lda_pz_spin(rho_spin: cp.ndarray | np.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """共线自旋极化 LDA-PZ 的 device 逐点式（``(ε_xc, v_xc)``，末轴自旋通道）。

    与 CPU 参考 :func:`adm.scf.potential.calc_exc_vxc_lda_spin`（libxc ``LDA_X`` +
    ``LDA_C_PZ``）**同代数**（CPU 表达式为权威，device 侧逐式镜像、不新造物理）：

    - 交换按精确自旋标度：``ε_x = [ρ_up·ε_x(2ρ_up) + ρ_dn·ε_x(2ρ_dn)]/ρ``（每粒子）、
      ``v_x^σ = v_x(2ρ_σ)``，``ε_x(n) = −(3/4)(3/π)^{1/3} n^{1/3}``；
    - 相关按 PZ81 ``ζ`` 插值：``ε_c(rs,ζ) = ε_P(rs) + f(ζ)·[ε_F(rs) − ε_P(rs)]``，其中
      ``f(ζ) = [(1+ζ)^{4/3} + (1−ζ)^{4/3} − 2]/(2^{4/3} − 2)``、``ζ = (ρ_up − ρ_dn)/ρ``；
      ``v_c^σ = ε_c − (rs/3)∂ε_c/∂rs|_{ζ} ± (1∓ζ)·f'(ζ)·[ε_F − ε_P]``（``∂ζ/∂ρ_σ`` 的
      链式项；``(1+ζ) = 2ρ_up/ρ``、``(1−ζ) = 2ρ_dn/ρ`` 直接由密度给出，免 ζ 相减的抵消误差）；
    - 真空：**总密度** ``ρ_up + ρ_dn > 1e-14`` 才算占据（同 CPU 的掩码口径），否则 ``ε_xc`` 与
      两个通道的 ``v_xc^σ`` 都取 0。

    数值地板（实测，禁机器精度宣称 ADR-0067 D2）：两通道均为正时与 CPU（libxc）相对范数差
    ~2e-16（同一代数的浮点求值路径差）；``ζ = ±1``（某通道**恰为 0** 或 < ~1e-15）点上 libxc
    对被压到 0 的通道有 ~1e-15 内部下限，本核按解析式取 ``ρ_σ = 0``，该处实测 ``exc`` 差
    ~4.7e-12、``v_xc^σ`` 差 ~1.5e-5（记录于 ``tests/python/test_gpu_session/test_gpu_box_energy_spin.py``）。

    Args
        rho_spin: ``(..., nspin)`` 密度（Bohr⁻³），``nspin ∈ {1, 2}``（通道末轴）。

    Returns
        ``(exc, vxc)``：``exc`` 形状 ``(...)``（每粒子能量 Hartree/电子）、``vxc`` 形状
        ``(..., nspin)``（``v_xc^up``/``v_xc^down``，Hartree）；均为 device 数组。

    Raises
        ValueError: 末轴不是 ``nspin ∈ {1, 2}`` 的 ``(..., nspin)`` 形状。
    """
    cupy = _import_cupy()
    values = cupy.asarray(rho_spin, dtype=cupy.float64)
    if values.ndim < 2 or int(values.shape[-1]) not in (1, 2):
        raise ValueError(
            f"rho_spin 须为 (..., nspin) 且 nspin ∈ (1, 2)，收到形状 {tuple(values.shape)}"
        )
    if int(values.shape[-1]) == 1:
        # nspin=1：非极化（末轴单通道即总密度）；复用 calc_lda_pz（单一非极化 PZ 公式）。
        exc_single, vxc_single = calc_lda_pz(values[..., 0])
        return exc_single, vxc_single[..., None]
    spin_up = values[..., 0]
    spin_down = values[..., 1]
    total = spin_up + spin_down
    occupied = total > 1e-14
    safe_total = cupy.where(occupied, total, 1.0)
    rs = (3.0 / (4.0 * np.pi * safe_total)) ** (1.0 / 3.0)
    ratio_up = 2.0 * spin_up / safe_total  # 1 + ζ
    ratio_down = 2.0 * spin_down / safe_total  # 1 − ζ
    root_up = cupy.cbrt(ratio_up)
    root_down = cupy.cbrt(ratio_down)
    fraction = (
        ratio_up ** (4.0 / 3.0) + ratio_down ** (4.0 / 3.0) - 2.0
    ) / _PZ_SPIN_DENOMINATOR
    fraction_derivative = (4.0 / 3.0) * (root_up - root_down) / _PZ_SPIN_DENOMINATOR
    para_energy, para_potential = _pz_correlation(cupy, rs, _PZ_PARAMAGNETIC)
    ferro_energy, ferro_potential = _pz_correlation(cupy, rs, _PZ_FERROMAGNETIC)
    correlation_delta = ferro_energy - para_energy
    correlation_energy = para_energy + fraction * correlation_delta
    correlation_radial = (1.0 - fraction) * (para_potential - para_energy) + fraction * (
        ferro_potential - ferro_energy
    )
    correlation_up = (
        correlation_energy
        + correlation_radial
        + ratio_down * fraction_derivative * correlation_delta
    )
    correlation_down = (
        correlation_energy
        + correlation_radial
        - ratio_up * fraction_derivative * correlation_delta
    )
    exchange_up = _PZ_EXCHANGE_PREFACTOR * cupy.cbrt(2.0 * spin_up)
    exchange_down = _PZ_EXCHANGE_PREFACTOR * cupy.cbrt(2.0 * spin_down)
    exchange_energy = (spin_up * exchange_up + spin_down * exchange_down) / safe_total
    exc = cupy.where(occupied, exchange_energy + correlation_energy, 0.0)
    vxc_up = cupy.where(occupied, (4.0 / 3.0) * exchange_up + correlation_up, 0.0)
    vxc_down = cupy.where(occupied, (4.0 / 3.0) * exchange_down + correlation_down, 0.0)
    return exc, cupy.stack([vxc_up, vxc_down], axis=-1)
