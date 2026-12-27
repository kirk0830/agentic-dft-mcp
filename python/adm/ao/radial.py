"""径向双中心积分：k 空间球贝塞尔变换（FFT 主路径 / 直接求积回退）+ ``R→0`` 解析极限。

物理定义（Bohr / Ry 制；径向函数 ``χ(r)`` 满足 ``∫|χ|²r²dr = 1``；
本模块只返回原始 ``k²`` 积分即 ``−∇²`` 的 Ry 数值，Ha 换算 ``×0.5`` 在
:mod:`adm.ao.two_center` 建表处统一做一次）::

    F_l(k)   = sqrt(2/pi) · ∫_0^∞ r² χ(r) j_l(k r) dr
    T_l(R)   = ∫_0^∞ dk k^(2+p) F_a(k) F_b(k) j_l(k R)      p = 0 重叠 / 2 动能（−∇²，Ry）
    G_l(R)   = T_l(R) / R^l                                  （表存值，配正则立体谐 r^l·y_lm）
    G_l(0)   = (1/(2l+1)!!) · ∫_0^∞ dk k^(l+2+p) F_a F_b     （R→0 解析极限）

离散化（I6a 算法事实）：均匀网格 ``r_n = n·dr``（``n = 0..N−1``，``r_max = (N−1)dr``），
对偶 k 网格 ``k_m = m·dk``、``dk = π/((N−1)·dr)``（**dr·dk = π/(N−1)**，FFT 相容条件），
``k_max = π/dr``。积分用**梯形权重**（端点半权）：实测 Simpson 交替权（1,4,2,4,…）在
``k·dr ≈ π`` 的高 k 段产生混叠噪声（∫k²F² 相对误差 1e-1），梯形权重无此问题（∫k²F² 精确到
1e-15）——本实现与"Simpson 更精确"的直觉相反的关键数值坑。

**FFT 主路径**：``j_l`` 的多项式分解 ``j_l(x) = x^{-(l+1)} [P_l(x) sin x + Q_l(x) cos x]``
把变换化成正弦/余弦离散变换（``np.fft.fft``，长度 ``2(N−1)`` 零填充，见
:func:`_calc_sine_cosine_transforms`），只在所需 ``r`` 幂次全部非负时适用 ⇒ **l ≤ 1**
（l=0 只用 ``S_1``；l=1 用 ``S_0`` 与 ``C_1``）。l ≥ 2 与极小 R（``R < FFT_MIN_RADIUS``，
1/R³ 抵消损失相对精度）走**直接求积回退**（唯一球贝塞尔核
:func:`adm.scf.bessel.calc_spherical_bessel`，同一梯形权重）。

单测（``tests/python/test_ao/test_radial.py``）钉死：两条路径对同一离散求和逐位等价、
``R→0`` 极限对同中心重叠解析式、与实空间直接三维积分一致。
"""

from __future__ import annotations

import numpy as np

from adm.scf.bessel import calc_spherical_bessel

__all__ = [
    "OPERATOR_OVERLAP",
    "OPERATOR_KINETIC",
    "OPERATORS",
    "OPERATOR_K_POWER",
    "FFT_MAX_L",
    "FFT_MIN_RADIUS",
    "calc_k_grid",
    "calc_trapezoid_weights",
    "calc_radial_fourier",
    "calc_coupling_values",
]

#: 支持的算子名：重叠、动能（原始 ``k²`` 积分即 ``−∇²``，Ry 制；Ha 换算在 two_center 建表处唯一一次）。
OPERATOR_OVERLAP = "overlap"
OPERATOR_KINETIC = "kinetic"
OPERATORS = (OPERATOR_OVERLAP, OPERATOR_KINETIC)
#: 算子额外的 k 幂次（``∫ dk k^{2+p} …``）：重叠 0（k² 体积元本身），动能 2（×k²）。
OPERATOR_K_POWER = {OPERATOR_OVERLAP: 0, OPERATOR_KINETIC: 2}

#: 正弦/余弦 FFT 分解可用（所需幂次全部 ≥ 0）的最大耦合 l。
FFT_MAX_L = 1
#: 反向变换走 FFT 路径的最小 R（Bohr）：l=1 含 ``1/R³`` 抵消，相对误差 ~ eps/R²，
#: R ≥ 1e-3 时 ≤ 1e-10；更小的 R 改走直接求积。
FFT_MIN_RADIUS = 1e-3


def calc_trapezoid_weights(step: float, n_points: int) -> np.ndarray:
    """均匀网格梯形权重（端点半权）：``h·[½, 1, …, 1, ½]``。"""
    weights = np.full(int(n_points), float(step), dtype=np.float64)
    weights[0] = 0.5 * float(step)
    weights[-1] = 0.5 * float(step)
    return weights


def calc_k_grid(radial_step: float, n_points: int) -> np.ndarray:
    """对偶 k 网格 ``k_m = m·dk``、``dk = π/((N−1)·dr)``（dr·dk = π/(N−1)）。"""
    if radial_step <= 0.0 or n_points < 2:
        raise ValueError(
            f"need radial_step > 0 and n_points >= 2, got {radial_step!r}, {n_points!r}"
        )
    spacing = np.pi / ((int(n_points) - 1) * float(radial_step))
    return spacing * np.arange(int(n_points), dtype=np.float64)


def calc_radial_fourier(chi: np.ndarray, angular_momentum: int, radial_step: float) -> np.ndarray:
    """球贝塞尔变换 ``F_l(k_m) = sqrt(2/π) Σ_n w_n r_n² χ_n j_l(k_m r_n)``（k 网格同点数）。

    Args
        chi: (N,) 径向函数 ``χ(r)`` 在 ``r_n = n·radial_step`` 上的值（支撑外须为 0）。
        angular_momentum: 轨道角动量 ``l ≥ 0``。
        radial_step: 径向网格步长 ``dr``（Bohr）；对偶 k 网格由 :func:`calc_k_grid` 定。

    Returns
        (N,) float64：``F_l`` 在 k 网格上的值（k=0 取解析极限：l=0 为 ``sqrt(2/π)Σ w r²χ``，
        l ≥ 1 为 0）。

    Raises
        ValueError: 形状/参数非法。
    """
    values = np.asarray(chi, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"chi must be 1-D with >= 2 points, got shape {values.shape}")
    n_points = values.size
    grid = np.arange(n_points, dtype=np.float64) * float(radial_step)
    weights = calc_trapezoid_weights(radial_step, n_points)
    k_grid = calc_k_grid(radial_step, n_points)
    if angular_momentum == 0:
        source = weights * grid * values  # Σ source_n sin(k r_n) / k
        sine, _ = _calc_sine_cosine_transforms(source)
        result = np.zeros(n_points, dtype=np.float64)
        result[1:] = np.sqrt(2.0 / np.pi) * sine[1:] / k_grid[1:]
        result[0] = np.sqrt(2.0 / np.pi) * float(np.sum(source * grid))
        return result
    if angular_momentum == 1:
        sine, _ = _calc_sine_cosine_transforms(weights * values)
        _, cosine = _calc_sine_cosine_transforms(weights * grid * values)
        result = np.zeros(n_points, dtype=np.float64)
        result[1:] = np.sqrt(2.0 / np.pi) * (
            sine[1:] - k_grid[1:] * cosine[1:]
        ) / k_grid[1:] ** 2
        return result
    matrix = calc_spherical_bessel(angular_momentum, np.outer(k_grid, grid))
    return np.sqrt(2.0 / np.pi) * (matrix @ (weights * grid**2 * values))


def calc_coupling_values(
    fourier_a: np.ndarray,
    fourier_b: np.ndarray,
    angular_momentum: int,
    radial_step: float,
    operator: str,
) -> np.ndarray:
    """径向双中心表值 ``G_l(R_p) = T_l(R_p)/R_p^l`` 在 R 网格（= r 网格）上的数组。

    Args
        fourier_a, fourier_b: (N,) 两个径向函数的球贝塞尔变换（:func:`calc_radial_fourier`）。
        angular_momentum: 耦合角动量 ``l``（``0 ≤ l``）。
        radial_step: 网格步长（Bohr）。
        operator: :data:`OPERATOR_OVERLAP` 或 :data:`OPERATOR_KINETIC`。

    Returns
        (N,) float64：``[0]`` 为 ``R→0`` 解析极限，其余为 ``R_p = p·dr`` 处表值。

    Raises
        ValueError: 未知算子名、形状不符或 ``l < 0``。
    """
    if operator not in OPERATOR_K_POWER:
        raise ValueError(f"unknown operator {operator!r}; expected one of {OPERATORS!r}")
    if angular_momentum < 0:
        raise ValueError(f"angular_momentum must be >= 0, got {angular_momentum}")
    first = np.asarray(fourier_a, dtype=np.float64)
    second = np.asarray(fourier_b, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError(f"fourier shapes differ: {first.shape} vs {second.shape}")
    n_points = first.size
    k_grid = calc_k_grid(radial_step, n_points)
    weights = calc_trapezoid_weights(k_grid[1], n_points)
    source = weights * k_grid ** (2 + OPERATOR_K_POWER[operator]) * first * second
    return calc_profile_from_source(source, angular_momentum, radial_step)


def calc_profile_from_source(source: np.ndarray, angular_momentum: int, radial_step: float) -> np.ndarray:
    """由 k 网格权重 ``source_m`` 算 ``G_l(R_p) = Σ_m source_m j_l(k_m R_p) / R_p^l``。

    FFT 路径（``l ≤ FFT_MAX_L`` 且 ``R ≥ FFT_MIN_RADIUS``）与直接求积回退并存；``R=0`` 恒取
    解析极限 ``(1/(2l+1)!!)·Σ_m source_m k_m^l``。

    Args
        source: (N,) k 网格上的权重数组（已含梯形权重与 ``k^{2+p}`` 因子）。
        angular_momentum: 耦合 ``l ≥ 0``。
        radial_step: 网格步长（Bohr）。

    Returns
        (N,) float64：R 网格上的表值 ``G_l``（首元素为解析极限）。
    """
    values = np.asarray(source, dtype=np.float64)
    n_points = values.size
    k_grid = calc_k_grid(radial_step, n_points)
    radial = np.arange(n_points, dtype=np.float64) * float(radial_step)
    profile = np.zeros(n_points, dtype=np.float64)
    double_factorial = 1.0
    for step in range(1, angular_momentum + 1):
        double_factorial *= 2.0 * step + 1.0
    profile[0] = float(np.sum(values * k_grid**angular_momentum)) / double_factorial
    if angular_momentum <= FFT_MAX_L and radial[1] >= FFT_MIN_RADIUS:
        profile[1:] = _calc_profile_fft(values, angular_momentum, radial_step, radial[1:])
    else:
        profile[1:] = _calc_profile_direct(values, angular_momentum, k_grid, radial[1:])
    return profile


def _calc_profile_fft(
    source: np.ndarray, angular_momentum: int, radial_step: float, radii: np.ndarray
) -> np.ndarray:
    """FFT 正弦/余弦路径（``l = 0, 1``；``R > 0``）。"""
    n_points = source.size
    k_grid = calc_k_grid(radial_step, n_points)
    inverse_k = _calc_divide_by_k(source, k_grid, 1)
    if angular_momentum == 0:
        sine, _ = _calc_sine_cosine_transforms(inverse_k)
        return sine[1:] / radii
    inverse_k2 = _calc_divide_by_k(source, k_grid, 2)
    sine, _ = _calc_sine_cosine_transforms(inverse_k2)
    _, cosine = _calc_sine_cosine_transforms(inverse_k)
    return (sine[1:] - radii * cosine[1:]) / radii**3


def _calc_profile_direct(
    source: np.ndarray, angular_momentum: int, k_grid: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """直接求积回退：``T_l(R) = Σ_m source_m j_l(k_m R)``（唯一球贝塞尔核）。"""
    matrix = calc_spherical_bessel(angular_momentum, np.outer(radii, k_grid))
    return (matrix @ source) / radii**angular_momentum


def _calc_divide_by_k(source: np.ndarray, k_grid: np.ndarray, power: int) -> np.ndarray:
    """``source_m / k_m^power``（``k_0 = 0`` 项置 0：sin(k_0 R) ≡ 0，该项不进求和）。"""
    result = np.zeros(source.size, dtype=np.float64)
    result[1:] = source[1:] / k_grid[1:] ** power
    return result


def _calc_sine_cosine_transforms(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """离散正弦/余弦变换 ``S_m = Σ_n v_n sin(π m n/(N−1))``、``C_m = Σ_n v_n cos(π m n/(N−1))``。

    ``m = 0..N−1``。用长度 ``2(N−1)`` 的偶/奇镜像零填充 + ``np.fft.fft`` 实现（即
    ``dr·dk = π/(N−1)`` 相容网格上的标准 FFT 球贝塞尔变换核）：``S_m = −Im(Â[m])/2``、
    ``C_m = (Re(B̂[m]) − v_0 − (−1)^m v_L)/2``。
    """
    values = np.asarray(values, dtype=np.float64)
    n_points = values.size
    length = 2 * (n_points - 1)
    sine_padding = np.zeros(length, dtype=np.float64)
    sine_padding[:n_points] = values
    sine_padding[n_points:] = -values[1:-1][::-1]
    sine_padding[n_points - 1] = 0.0  # n=L 项 sin(πm)=0
    cosine_padding = np.zeros(length, dtype=np.float64)
    cosine_padding[:n_points] = values
    cosine_padding[n_points:] = values[1:-1][::-1]
    sine_spectrum = np.fft.fft(sine_padding)[:n_points]
    cosine_spectrum = np.fft.fft(cosine_padding)[:n_points]
    sine = -0.5 * sine_spectrum.imag
    signs = 1.0 - 2.0 * (np.arange(n_points) % 2)
    cosine = 0.5 * (cosine_spectrum.real - values[0] - signs * values[-1])
    return sine, cosine
