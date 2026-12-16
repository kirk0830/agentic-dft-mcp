"""解析应力的 cupy device 核（25e-2c，ADR-0052 增补 A3.5/A3.6/A3.7）。

本模块是 :mod:`adm.scf.stress_analytic` 七项解析应力核的 **cupy device 对应物**（公式与符号
约定以冻结的 numpy 参考为权威，**逐式同构**；本模块不新造物理）。GPU session 轨的
``stress_*`` 原语消费**驻留 device 数组**（staging 的 ``g_cart``/``g_squared``/``structure_factor``
/``vxc_g``/Ewald 三表 + 驻留 ``rho_g``/``rho_grid``/``wfc``/``kb_p``/``kb_c_block`` + F 组径向
小表 ``pwproj_radial``/``pwproj_grid_radius``/``pwproj_grid_weights``）在设备上就地算，**零
G 规模 host↔device 往返**（ADR-0053 D1）；只有小归约量（(3, 3) 应力项、能量标量、O(nband·rank)
重叠）回传 host。

底座复用（机制 G，禁第二套实现）：

- ``j₀``/``j₁`` 与分块 SBT 复用 :func:`adm.scf.pwproj_gpu.calc_spherical_bessel` /
  ``calc_radial_bessel_transform``（分块 ``SBT_CHUNK`` 契约，禁物化 ``(ng, nmesh)`` 稠密表）；
- 实球谐 ``y_lm``（l≤1）复用 :func:`adm.scf.pwproj_gpu.calc_real_spherical_harmonic`；
- 常量 ``COULOMB_FACTOR``/``STRAIN_COMPONENTS`` 与 l≤1 球谐映射 ``_MAGNETIC_COMPONENT``/
  ``_HARMONIC_PREFACTOR`` 取自 :mod:`adm.scf.stress_analytic`（公式单一来源）。

**缺口核（25e-2a/b 未覆盖的导数类）**：

- :func:`calc_radial_bessel_transform_derivative`（G4）：``R_p'(q) = Σ (β·r·rab·r)_i·j_l'(q r_i)``——
  F 组径向槽只给 ``F_{lζ}`` 不给 ``F'``；``j_l'`` 的 l≤1 显式式（``j₀' = −j₁``、
  ``j₁' = j₀ − 2j₁/x``、``x = 0`` 取极限 1/3）换 cupy 后端。
- :func:`calc_harmonic_strain_derivative`（G5）：``∂Y_lm/∂ε_ij``（l≤1 解析式）。
- :func:`calc_projector_strain_derivative`（G5/G6）：``∂P/∂ε`` 在 KB 列序（l 升序 → m −l..+l →
  atom 升序 → projector/ζ 升序）就地组装；消费**驻留 P**（不重算 β̂，路线 (b)）。
- :func:`calc_kb_overlap` / :func:`calc_bilinear`（G6）：``becp = c†P`` 与
  ``Σ_ab C_ab·conj(x_a)·y_b`` 的 device matmul 收缩。
- :func:`calc_xc` 内含 :func:`calc_lda_pz`（PZ LDA 泛函的 cupy 逐点式，常量取自
  :mod:`adm.scf.potential`；**无布尔 mask 动态形状**，分支用 ``cupy.where`` 合并）。

**自旋 / GGA 三核**在同族姊妹模块 :mod:`adm.scf.stress_spin_gpu`（25e-2e，ADR-0028 尺寸门拆分；
公式权威 = 冻结的 :mod:`adm.scf.stress_xc_spin`）——本模块保持七项主场核的单一职责。

**l≤1 消费域（A3.6，不扩）**：:func:`calc_bessel_prime` / :func:`calc_harmonic_strain_derivative` /
:func:`calc_projector_strain_derivative` 对 l≥2 一律 **NotImplementedError**（与
``kb._real_spherical_harmonic`` 同语义；禁静默算错值）。

**小表豁免（ADR-0053 D2）**：径向表（``mesh_r``/``integrand``）/原子位置/占据数/通道元数据为
小表，可一次性 host→device（或直接给 device 数组零拷贝）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import potential
from .pwproj_gpu import (
    SBT_CHUNK,
    calc_radial_bessel_transform,
    calc_real_spherical_harmonic,
    calc_spherical_bessel,
)
from .stress_analytic import (
    COULOMB_FACTOR,
    _HARMONIC_PREFACTOR,
    _MAGNETIC_COMPONENT,
    _erfc,
)

if TYPE_CHECKING:
    from typing import Sequence

    import cupy as cp

__all__ = [
    "calc_bessel_prime",
    "calc_bilinear",
    "calc_ewald",
    "calc_harmonic_strain_derivative",
    "calc_hartree",
    "calc_kb_overlap",
    "calc_kb_radial_tables",
    "calc_kinetic",
    "calc_lda_pz",
    "calc_local",
    "calc_nlcc",
    "calc_projector_strain_derivative",
    "calc_radial_bessel_transform_derivative",
    "calc_xc",
    "require_angular_domain",
]

#: GPU forces/stress 消费侧允许的最大角动量（ADR-0052 A3.6：l≤1 域不扩）。
MAX_ANGULAR_MOMENTUM = 1


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.stress_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _device_floats(cupy, values) -> cp.ndarray:
    """numpy / cupy 小表 → device float64 数组（cupy 输入零拷贝；小表允许一次性下行）。"""
    if isinstance(values, cupy.ndarray):
        return values.astype(cupy.float64, copy=False)
    return cupy.asarray(np.asarray(values, dtype=np.float64))


def require_angular_domain(angular_momentum: int) -> None:
    """l≤1 闸（A3.6）：l≥2 消费侧未实现 ⇒ ``NotImplementedError``（与 kb 私有 helper 同语义）。"""
    if int(angular_momentum) > MAX_ANGULAR_MOMENTUM:
        raise NotImplementedError(
            f"GPU forces/stress 消费侧只支持 l<={MAX_ANGULAR_MOMENTUM}（ADR-0052 A3.6）："
            f"收到 l={int(angular_momentum)}；l≥2 的径向导数/球谐应变导数未实现，禁算错值"
        )


# ------------------------------------------------------------------------- 导数类新核（G4/G5）
def calc_bessel_prime(angular_momentum: int, argument: cp.ndarray | np.ndarray) -> cp.ndarray:
    """球 Bessel 导数 ``j_l'(x)``（l≤1 显式式，cupy device 版）。

    同 :func:`adm.scf.stress_analytic._bessel_prime`：``j₀' = −j₁``、
    ``j₁' = j₀ − 2j₁/x``（``x = 0`` 取极限 ``1/3``）。``j₀``/``j₁`` 复用
    :func:`adm.scf.pwproj_gpu.calc_spherical_bessel`（不另建第二套 j_l）。

    Raises
        NotImplementedError: ``l ≥ 2``（A3.6 消费域）。
    """
    require_angular_domain(angular_momentum)
    cupy = _import_cupy()
    values = cupy.asarray(argument, dtype=cupy.float64)
    if angular_momentum == 0:
        return -calc_spherical_bessel(1, values)
    near_zero = values == 0.0
    safe = cupy.where(near_zero, 1.0, values)
    result = calc_spherical_bessel(0, values) - 2.0 * calc_spherical_bessel(1, values) / safe
    return cupy.where(near_zero, 1.0 / 3.0, result)


def calc_radial_bessel_transform_derivative(
    integrand: cp.ndarray | np.ndarray,
    mesh_r: cp.ndarray | np.ndarray,
    angular_momentum: int,
    g_norm: cp.ndarray | np.ndarray,
    chunk: int = SBT_CHUNK,
) -> cp.ndarray:
    """球 Bessel 导数变换 ``f'(q) = Σ_k integrand_k·j_l'(q·r_k)``（G4 新核，cupy device）。

    契约同 :func:`adm.scf.pwproj_gpu.calc_radial_bessel_transform`（权重折入 integrand、
    ``chunk`` 分块，峰值中间表 ``(chunk, nmesh)``；禁物化 ``(ng, nmesh)`` 稠密表）。

    Raises
        ValueError: 形状不符或 ``chunk < 1``。
        NotImplementedError: ``l ≥ 2``（A3.6 消费域）。
    """
    require_angular_domain(angular_momentum)
    cupy = _import_cupy()
    values = cupy.asarray(g_norm, dtype=cupy.float64)
    radial = cupy.asarray(mesh_r, dtype=cupy.float64)
    source = cupy.asarray(integrand, dtype=cupy.float64)
    if radial.shape != source.shape:
        raise ValueError(f"integrand shape {source.shape} != mesh_r shape {radial.shape}")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    result = cupy.empty(values.shape[0], dtype=cupy.float64)
    for start in range(0, values.shape[0], chunk):
        block = values[start : start + chunk]
        result[start : start + chunk] = calc_bessel_prime(
            angular_momentum, block[:, None] * radial[None, :]
        ) @ source
    return result


def calc_harmonic_strain_derivative(
    angular_momentum: int,
    magnetic: int,
    unit_vectors: cp.ndarray | np.ndarray,
    strain_row: int,
    strain_column: int,
) -> cp.ndarray:
    """实球谐应变导数 ``∂y_lm/∂ε_ij``（l≤1 解析式，cupy device；G5 新核）。

    同 :func:`adm.scf.stress_analytic.kb_projector_derivative` 的解析式：``l = 0`` 导数为 0；
    ``l = 1`` 取 ``√(3/4π)(−δ_{c,j}·u_i + u_c·u_i·u_j)``（``c`` 为 ``m`` 的笛卡尔分量映射，
    ``_MAGNETIC_COMPONENT`` = (−1→y, 0→z, 1→x)）。

    Raises
        ValueError: ``unit_vectors`` 形状非 ``(n, 3)`` 或 l=1 的 ``m ∉ {−1, 0, 1}``。
        NotImplementedError: ``l ≥ 2``（A3.6 消费域）。
    """
    require_angular_domain(angular_momentum)
    cupy = _import_cupy()
    directions = cupy.asarray(unit_vectors, dtype=cupy.float64)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError(f"unit_vectors must be (n, 3), got {directions.shape}")
    if angular_momentum == 0:
        if magnetic != 0:
            raise ValueError(f"l=0 只允许 m=0，收到 m={magnetic}")
        return cupy.zeros(directions.shape[0], dtype=cupy.float64)
    if magnetic not in _MAGNETIC_COMPONENT:
        raise ValueError(f"l=1 只允许 m ∈ {{−1, 0, 1}}，收到 m={magnetic}")
    component = _MAGNETIC_COMPONENT[magnetic]
    delta = (
        -directions[:, int(strain_row)]
        if component == int(strain_column)
        else cupy.zeros(directions.shape[0], dtype=cupy.float64)
    )
    return _HARMONIC_PREFACTOR * (
        delta
        + directions[:, component]
        * directions[:, int(strain_row)]
        * directions[:, int(strain_column)]
    )


def calc_kb_radial_tables(
    flat_radial: cp.ndarray | np.ndarray,
    radius: cp.ndarray | np.ndarray,
    weights: cp.ndarray | np.ndarray,
    channel_layout: Sequence[tuple[int, int]],
    q_cart: cp.ndarray | np.ndarray,
) -> tuple[cp.ndarray, cp.ndarray]:
    """KB 径向表 ``R_p(q)`` 与 ``R_p'(q)``（device ``(nproj, ng)``；同 ``stress_analytic._kb_radial_tables``）。

    ``flat_radial`` 是 F 组通道表（``r·β(r)`` 逐通道串联，device 零拷贝）；逐通道组合出
    ``integrand = (r·β)·r·rab`` 后，值变换走 :func:`adm.scf.pwproj_gpu.calc_radial_bessel_transform`
    底座、导数变换走 G4 新核 :func:`calc_radial_bessel_transform_derivative`
    （被积函数再乘一个 ``r``：``R_p' = Σ (β·r·rab·r)·j_l'(q r)``）。

    Raises
        ValueError: 表长与 ``nproj·nmesh`` 不符。
        NotImplementedError: 含 ``l ≥ 2`` 通道（A3.6 消费域）。
    """
    cupy = _import_cupy()
    channels = [(int(level), int(count)) for level, count in channel_layout]
    for level, _count in channels:
        require_angular_domain(level)
    radial_grid = cupy.asarray(radius, dtype=cupy.float64)
    mesh_weights = cupy.asarray(weights, dtype=cupy.float64)
    table = cupy.asarray(flat_radial, dtype=cupy.float64)
    projectors = int(sum(count for _level, count in channels))
    size = int(radial_grid.shape[0])
    if int(table.size) != projectors * size or mesh_weights.shape != radial_grid.shape:
        raise ValueError(
            f"pwproj_radial 长度 {int(table.size)} / mesh {size} / weights {mesh_weights.shape} 不自洽"
        )
    integrand = table.reshape(projectors, size) * radial_grid[None, :] * mesh_weights[None, :]
    q_norm = cupy.linalg.norm(cupy.asarray(q_cart, dtype=cupy.float64), axis=1)
    radial_rows: list = []
    derivative_rows: list = []
    index = 0
    for level, count in channels:
        for _ in range(count):
            radial_rows.append(
                calc_radial_bessel_transform(integrand[index], radial_grid, level, q_norm)
            )
            derivative_rows.append(
                calc_radial_bessel_transform_derivative(
                    integrand[index] * radial_grid, radial_grid, level, q_norm
                )
            )
            index += 1
    return cupy.stack(radial_rows), cupy.stack(derivative_rows)


def calc_projector_strain_derivative(
    channel_layout: Sequence[tuple[int, int]],
    positions: cp.ndarray | np.ndarray,
    q_cart: cp.ndarray | np.ndarray,
    radial: cp.ndarray | np.ndarray,
    radial_derivative: cp.ndarray | np.ndarray,
    strain_row: int,
    strain_column: int,
) -> cp.ndarray:
    """``∂P/∂ε_ij``（device ``(ng, rank_κ)``，KB 列序）——G5/G6 新核。

    同 :func:`adm.scf.stress_analytic.kb_projector_derivative` 逐式同构：
    ``∂P/∂ε = 4π(−i)^l e^{−iq·R}[∂Y·R_p + Y·R_p'·(−q_i q_j/|q|)]``，列序 **l 升序 → m −l..+l →
    atom 升序 → projector/ζ 升序**（= KB 列块序；否则与同一 ``C_ab`` 的收缩错配）。

    Args
        channel_layout: ``((l, nrdl), ...)``（l 升序；物种通道布局，mapping 元数据）。投影子总数
            ``nproj = Σ nrdl``，秩 = ``natom · Σ_l (2l+1)·nrdl``。
        positions: (natom_κ, 3) 该物种原子子集（Bohr；小表）。
        q_cart: (ng, 3) ``G+k``（device 数组零搬运）。
        radial / radial_derivative: (nproj, ng) device，``R_p`` 与 ``R_p'``（按投影子序）。
        strain_row / strain_column: 应变分量 ``(i, j)``。

    Raises
        ValueError: 形状/布局不自洽。
        NotImplementedError: 含 ``l ≥ 2`` 通道（A3.6 消费域）。
    """
    cupy = _import_cupy()
    vectors = cupy.asarray(q_cart, dtype=cupy.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"q_cart must be (ng, 3), got {vectors.shape}")
    points = _device_floats(cupy, positions)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"positions must be (natom, 3), got {points.shape}")
    channels = [(int(level), int(count)) for level, count in channel_layout]
    for level, _count in channels:
        require_angular_domain(level)
    projectors = int(sum(count for _level, count in channels))
    radial_table = cupy.asarray(radial, dtype=cupy.float64)
    derivative_table = cupy.asarray(radial_derivative, dtype=cupy.float64)
    if radial_table.shape != (projectors, vectors.shape[0]):
        raise ValueError(
            f"radial shape {radial_table.shape} != (nproj, ng) = ({projectors}, {vectors.shape[0]})"
        )
    if derivative_table.shape != radial_table.shape:
        raise ValueError(
            f"radial_derivative shape {derivative_table.shape} != {radial_table.shape}"
        )
    q_norm = cupy.linalg.norm(vectors, axis=1)
    valid = q_norm > 0.0
    safe_norm = cupy.where(valid, q_norm, 1.0)
    unit_vectors = vectors / safe_norm[:, None]
    radial_argument = cupy.where(
        valid,
        -vectors[:, int(strain_row)] * vectors[:, int(strain_column)] / safe_norm,
        0.0,
    )
    natom = int(points.shape[0])
    rank = natom * sum((2 * level + 1) * count for level, count in channels)
    phases = cupy.exp(-1j * (vectors @ points.T))  # (ng, natom)
    result = cupy.zeros((vectors.shape[0], rank), dtype=cupy.complex128)
    column = 0
    projector = 0
    for level, count in channels:
        phase = (-1j) ** level
        for magnetic in range(-level, level + 1):
            harmonic = calc_real_spherical_harmonic(level, magnetic, unit_vectors)
            harmonic_derivative = calc_harmonic_strain_derivative(
                level, magnetic, unit_vectors, int(strain_row), int(strain_column)
            )
            for atom in range(natom):
                for index in range(projector, projector + count):
                    value = COULOMB_FACTOR * (
                        harmonic_derivative * radial_table[index]
                        + harmonic * derivative_table[index] * radial_argument
                    )
                    result[:, column] = (
                        cupy.where(valid, value, 0.0) * phases[:, atom] * phase
                    )
                    column += 1
        projector += count
    return result


# ------------------------------------------------------------------- 收缩类新核（G6）
def calc_kb_overlap(
    coefficients: cp.ndarray | np.ndarray, projectors: cp.ndarray | np.ndarray
) -> cp.ndarray:
    """``becp = c†P``（device matmul；同 ``stress_analytic.py:334`` 的 ``coefficients @ conj(P)``）。"""
    cupy = _import_cupy()
    coeff = cupy.asarray(coefficients, dtype=cupy.complex128)
    matrix = cupy.asarray(projectors, dtype=cupy.complex128)
    if coeff.ndim != 2 or matrix.ndim != 2:
        raise ValueError(
            f"coefficients/projectors 须为二维（收到 {coeff.shape}/{matrix.shape}）"
        )
    if int(coeff.shape[1]) != int(matrix.shape[0]):
        raise ValueError(
            f"coefficients 的平面波数 {int(coeff.shape[1])} != projectors 的行数 {int(matrix.shape[0])}"
        )
    return coeff @ cupy.conj(matrix)


def calc_bilinear(
    left: cp.ndarray | np.ndarray,
    right: cp.ndarray | np.ndarray,
    coupling: cp.ndarray | np.ndarray,
    occupations: cp.ndarray | np.ndarray,
) -> float:
    """``Σ_n f_n·Re[Σ_ab C_ab·conj(left[n,a])·right[n,b]]``（device matmul 收缩，返回 host 标量）。

    与 ``stress_analytic.py:335-336 / 342-343`` 的 ``occupation @ real(einsum("na,ab,nb->n"))``
    同式（能量与应变通量共用的二次型）。
    """
    cupy = _import_cupy()
    a = cupy.asarray(left, dtype=cupy.complex128)
    b = cupy.asarray(right, dtype=cupy.complex128)
    matrix = cupy.asarray(coupling, dtype=cupy.float64)
    weights = cupy.asarray(occupations, dtype=cupy.float64).reshape(-1)
    if a.ndim != 2 or b.shape != a.shape:
        raise ValueError(f"left {a.shape} 与 right {b.shape} 须同形二维")
    if matrix.shape != (int(a.shape[1]), int(a.shape[1])):
        raise ValueError(f"coupling shape {matrix.shape} != rank² ({int(a.shape[1])}, {int(a.shape[1])})")
    if int(weights.size) != int(a.shape[0]):
        raise ValueError(f"occupations 长度 {int(weights.size)} != 带数 {int(a.shape[0])}")
    product = cupy.conj(a) @ matrix  # (nband, rank)
    values = cupy.real(cupy.sum(product * b, axis=1))
    return float(cupy.asnumpy(weights @ values))


# ------------------------------------------------------------------------- 七项核（G10）
def calc_kinetic(
    coefficients: cp.ndarray | np.ndarray,
    occupations: cp.ndarray | np.ndarray,
    g_shifted: cp.ndarray | np.ndarray,
    k_weight: float,
    volume: float,
) -> np.ndarray:
    """① 动能单 k 项 ``σ_kin = −(1/Ω)·Σ_n f_nk Σ_G |c|² q_i q_j``（同 ``calc_stress_kinetic_analytic``）。"""
    cupy = _import_cupy()
    coeff = cupy.asarray(coefficients, dtype=cupy.complex128)
    weights = cupy.asarray(occupations, dtype=cupy.float64).reshape(-1)
    vectors = cupy.asarray(g_shifted, dtype=cupy.float64)
    if coeff.ndim != 2 or vectors.shape != (int(coeff.shape[1]), 3):
        raise ValueError(
            f"coefficients {coeff.shape} / g_shifted {vectors.shape} 形状不自洽"
        )
    if int(weights.size) != int(coeff.shape[0]):
        raise ValueError(f"occupations 长度 {int(weights.size)} != 带数 {int(coeff.shape[0])}")
    band_weights = (weights[:, None] * cupy.abs(coeff) ** 2).sum(axis=0) * float(k_weight)
    flux = (vectors * band_weights[:, None]).T @ vectors
    return cupy.asnumpy(-flux / float(volume))


def _strain_flux(weights: cp.ndarray, vectors: cp.ndarray) -> cp.ndarray:
    """唯一求导原语 ``Σ_G w_G·vector_i·vector_j``（device matmul；同 stress_analytic._strain_flux）。"""
    return (vectors * weights[:, None]).T @ vectors


def calc_hartree(
    rho_g: cp.ndarray | np.ndarray,
    g_cart: cp.ndarray | np.ndarray,
    g_squared: cp.ndarray | np.ndarray,
    volume: float,
    weights: cp.ndarray,
) -> tuple[np.ndarray, float]:
    """② Hartree 项（device）：返回 ``(σ_H (3,3) host, E_H 标量 host)``。

    ``σ_H = −δ·(E_H/Ω) + 4π Σ_{G≠0} |ρ|² G_iG_j/G⁴``；``G = 0`` 行用 ``cupy.where`` 置零
    （无布尔 mask 动态形状）。``weights`` 为调用方的 device 中间量槽（写 ``(npt,)`` 通量权重）。
    """
    cupy = _import_cupy()
    density = cupy.asarray(rho_g, dtype=cupy.complex128)
    vectors = cupy.asarray(g_cart, dtype=cupy.float64)
    squared = cupy.asarray(g_squared, dtype=cupy.float64)
    if vectors.shape != (int(density.shape[0]), 3) or squared.shape != (int(density.shape[0]),):
        raise ValueError(
            f"rho_g {density.shape} / g_cart {vectors.shape} / g_squared {squared.shape} 形状不符"
        )
    nonzero = squared > 0.0
    safe = cupy.where(nonzero, squared, 1.0)
    magnitude = cupy.abs(density) ** 2
    energy = 2.0 * np.pi * float(volume) * cupy.sum(cupy.where(nonzero, magnitude / safe, 0.0))
    weights[...] = cupy.where(nonzero, COULOMB_FACTOR * magnitude / safe**2, 0.0)
    matrix = _strain_flux(weights, vectors) - cupy.eye(3) * energy / float(volume)
    return cupy.asnumpy(matrix), float(cupy.asnumpy(energy))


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
    exchange_energy = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * safe_rho ** (1.0 / 3.0)
    exchange_potential = 4.0 / 3.0 * exchange_energy
    low = rs < 1.0
    rs_low = cupy.where(low, rs, 1.0)
    log_rs = cupy.log(rs_low)
    correlation_low = (
        potential._PZ_A * log_rs
        + potential._PZ_B
        + potential._PZ_C * rs_low * log_rs
        + potential._PZ_D * rs_low
    )
    potential_low = (
        potential._PZ_A * log_rs
        + (potential._PZ_B - potential._PZ_A / 3.0)
        + (2.0 / 3.0) * potential._PZ_C * rs_low * log_rs
        + (2.0 * potential._PZ_D - potential._PZ_C) / 3.0 * rs_low
    )
    rs_high = cupy.where(low, 1.0, rs)
    sqrt_high = cupy.sqrt(rs_high)
    denominator = 1.0 + potential._PZ_BETA1 * sqrt_high + potential._PZ_BETA2 * rs_high
    correlation_high = potential._PZ_GAMMA / denominator
    potential_high = (
        correlation_high
        * (1.0 + (7.0 / 6.0) * potential._PZ_BETA1 * sqrt_high
           + (4.0 / 3.0) * potential._PZ_BETA2 * rs_high)
        / denominator
    )
    correlation_energy = cupy.where(low, correlation_low, correlation_high)
    correlation_potential = cupy.where(low, potential_low, potential_high)
    exc = cupy.where(occupied, exchange_energy + correlation_energy, 0.0)
    vxc = cupy.where(occupied, exchange_potential + correlation_potential, 0.0)
    return exc, vxc


def calc_xc(rho_grid: cp.ndarray | np.ndarray, volume: float) -> tuple[np.ndarray, float]:
    """③ XC(LDA-PZ) 项（device）：返回 ``(σ_xc (3,3) host, E_xc 内部标量 host)``。

    ``σ_xc = +δ·(E_xc − ∫v_xc·ρ_val)/Ω``，``E_xc = (Ω/npt)Σ ε_xc(ρ)·ρ``（PZ 在 device 现算，
    同 ``calc_stress_xc_analytic``）。
    """
    cupy = _import_cupy()
    values = cupy.asarray(rho_grid, dtype=cupy.float64)
    exc, vxc = calc_lda_pz(values)
    factor = float(volume) / float(values.size)
    energy = factor * cupy.sum(exc * values)
    integral = factor * cupy.sum(vxc * values)
    matrix = cupy.eye(3) * (energy - integral) / float(volume)
    return cupy.asnumpy(matrix), float(cupy.asnumpy(energy))


def calc_local(
    g_cart: cp.ndarray | np.ndarray,
    g_squared: cp.ndarray | np.ndarray,
    rho_g: cp.ndarray | np.ndarray,
    structure_factor: cp.ndarray | np.ndarray,
    radial,
    volume: float,
    g_norm: cp.ndarray,
    weights: cp.ndarray,
) -> tuple[np.ndarray, float]:
    """④ 局域赝势项（device）：返回 ``(σ_loc (3,3) host, E_loc 内部标量 host)``。

    ``radial`` 是 :func:`adm.scf.stress_analytic._local_radial` 的 ``_LocalRadial``（host 小表：
    ``radius``/``integrand``/``derivative_integrand``/``alpha_zero``/``valence_charge``）。
    short_range 的 ``j₀``/``j₁`` SBT 走 :func:`adm.scf.pwproj_gpu.calc_radial_bessel_transform`
    底座（G4 的「复用 j_l/SBT，禁第二套」）；``g_norm``/``weights`` 为 device 中间量槽。
    """
    cupy = _import_cupy()
    vectors = cupy.asarray(g_cart, dtype=cupy.float64)
    squared = cupy.asarray(g_squared, dtype=cupy.float64)
    density = cupy.asarray(rho_g, dtype=cupy.complex128)
    factor = cupy.asarray(structure_factor, dtype=cupy.complex128)
    if vectors.shape != (int(density.shape[0]), 3) or squared.shape != (int(density.shape[0]),):
        raise ValueError(
            f"g_cart {vectors.shape} / g_squared {squared.shape} / rho_g {density.shape} 形状不符"
        )
    g_norm[...] = cupy.sqrt(squared)
    radius = cupy.asarray(np.asarray(radial.radius, dtype=np.float64))
    integrand = cupy.asarray(np.asarray(radial.integrand, dtype=np.float64))
    derivative_integrand = cupy.asarray(
        np.asarray(radial.derivative_integrand, dtype=np.float64)
    )
    charge = float(radial.valence_charge)
    nonzero = squared > 0.0
    safe_norm = cupy.where(nonzero, g_norm, 1.0)
    safe_squared = cupy.where(nonzero, squared, 1.0)
    form = calc_radial_bessel_transform(integrand, radius, 0, g_norm)
    derivative_raw = calc_radial_bessel_transform(derivative_integrand, radius, 1, g_norm)
    type3 = cupy.where(nonzero, -0.5 * derivative_raw / safe_norm, 0.0)
    coulomb = cupy.where(
        nonzero,
        charge * cupy.exp(-0.25 * squared) * (0.25 * squared + 1.0) / safe_squared**2,
        0.0,
    )
    derivative = (COULOMB_FACTOR / float(volume)) * (type3 + coulomb)
    form = cupy.where(
        nonzero,
        form - charge * cupy.exp(-0.25 * squared) / safe_squared,
        float(radial.alpha_zero),
    )
    weight = cupy.conj(density) * factor
    energy = COULOMB_FACTOR * cupy.real(cupy.sum(weight * form))
    weights[...] = -2.0 * derivative * cupy.real(weight)
    flux = _strain_flux(weights, vectors)
    matrix = flux - cupy.eye(3) * energy / float(volume)
    return cupy.asnumpy(matrix), float(cupy.asnumpy(energy))


def calc_nlcc(
    g_cart: cp.ndarray | np.ndarray,
    g_squared: cp.ndarray | np.ndarray,
    vxc_g: cp.ndarray | np.ndarray,
    structure_factor: cp.ndarray | np.ndarray,
    core,
    core_energy: float | None,
    volume: float,
    g_norm: cp.ndarray,
    weights: cp.ndarray,
) -> np.ndarray:
    """⑦ NLCC 项（device）：``σ_cc = −δ·E_cc/Ω − Σ_{G≠0}Re[V_xc*·S·dρ_c/dG]·G_iG_j/|G|``。

    ``core`` 是 :func:`adm.session._stress.core_radial_tables` 的 ``_CoreRadial``（host 小表：
    ``radius``/``integrand_zero``/``integrand_one``）。``g_norm``/``weights`` 为 device 中间量槽。
    ``core_energy=None``（25e-2d 驱动 GPU 能力分支）= 本核在 device 上从驻留 ``vxc_g``/``S_κ``
    重算 ``E_cc = 4π Σ_G Re[V_xc*·S]·R_0(|G|)``（同 :func:`calc_stress_nlcc_core_energy`；
    ``R_0`` 走 :func:`adm.scf.pwproj_gpu.calc_radial_bessel_transform` 底座），不再要 host 标量。
    """
    cupy = _import_cupy()
    vectors = cupy.asarray(g_cart, dtype=cupy.float64)
    squared = cupy.asarray(g_squared, dtype=cupy.float64)
    potential_g = cupy.asarray(vxc_g, dtype=cupy.complex128)
    factor = cupy.asarray(structure_factor, dtype=cupy.complex128)
    if vectors.shape != (int(potential_g.shape[0]), 3) or squared.shape != (
        int(potential_g.shape[0]),
    ):
        raise ValueError(
            f"g_cart {vectors.shape} / g_squared {squared.shape} / vxc_g {potential_g.shape} 形状不符"
        )
    g_norm[...] = cupy.sqrt(squared)
    radius = cupy.asarray(np.asarray(core.radius, dtype=np.float64))
    integrand_one = cupy.asarray(np.asarray(core.integrand_one, dtype=np.float64))
    if core_energy is None:
        radial_zero = calc_radial_bessel_transform(
            cupy.asarray(np.asarray(core.integrand_zero, dtype=np.float64)), radius, 0, g_norm
        )
        overlap = cupy.real(cupy.conj(potential_g) * factor)
        core_energy = float(COULOMB_FACTOR * cupy.sum(overlap * radial_zero))
    nonzero = squared > 0.0
    safe_norm = cupy.where(nonzero, g_norm, 1.0)
    derivative_raw = calc_radial_bessel_transform(integrand_one, radius, 1, g_norm)
    derivative = cupy.where(nonzero, -COULOMB_FACTOR / float(volume) * derivative_raw, 0.0)
    weights[...] = cupy.where(
        nonzero,
        -cupy.real(cupy.conj(potential_g) * factor * derivative) / safe_norm,
        0.0,
    )
    matrix = _strain_flux(weights, vectors) - cupy.eye(3) * float(core_energy) / float(volume)
    return cupy.asnumpy(matrix)


def calc_ewald(
    g_cart: cp.ndarray | np.ndarray,
    g_squared: cp.ndarray | np.ndarray,
    s_ion: cp.ndarray | np.ndarray,
    alpha: float,
    volume: float,
    pair_vectors: np.ndarray,
    pair_distances: np.ndarray,
    pair_charge_products: np.ndarray,
    total_charge: float,
) -> tuple[np.ndarray, float]:
    """⑥ Ewald 项（device 倒空间 G 球 + 小表实空间 pair）：返回 ``(σ_ew (3,3) host, E_rec host)``。

    倒空间 G 球（``g_cart``/``g_squared``/``s_ion`` 为 staging device 槽，G 规模）在 device 上
    算通量与 ``E_rec``；实空间 pair 项是 ``O(natom²)`` 小表（``pair_*`` host numpy），留在 host
    （小表段豁免）。同 :func:`adm.scf.stress_analytic.calc_stress_ewald_analytic` 逐式同构。
    """
    cupy = _import_cupy()
    vectors = cupy.asarray(g_cart, dtype=cupy.float64)
    squared = cupy.asarray(g_squared, dtype=cupy.float64)
    ions = cupy.asarray(s_ion, dtype=cupy.complex128)
    splitting = float(alpha)
    if vectors.shape != (int(squared.shape[0]), 3) or ions.shape != squared.shape:
        raise ValueError(
            f"g_cart {vectors.shape} / g_squared {squared.shape} / s_ion {ions.shape} 形状不符"
        )
    nonzero = squared > 0.0
    safe = cupy.where(nonzero, squared, 1.0)
    magnitude = cupy.abs(ions) ** 2
    damping = cupy.where(nonzero, cupy.exp(-0.25 * squared / splitting) / safe, 0.0)
    energy = 2.0 * np.pi / float(volume) * cupy.sum(magnitude * damping)
    weights = cupy.where(
        nonzero,
        COULOMB_FACTOR / float(volume) ** 2
        * magnitude
        * cupy.exp(-0.25 * squared / splitting)
        * (0.25 * squared / splitting + 1.0)
        / safe**2,
        0.0,
    )
    matrix = cupy.asnumpy(_strain_flux(weights, vectors) - cupy.eye(3) * energy / float(volume))
    distances = np.asarray(pair_distances, dtype=np.float64)
    if distances.size:
        inverse = 1.0 / distances
        kernel = _erfc(np.sqrt(splitting) * distances) * inverse**3 + 2.0 * np.sqrt(
            splitting / np.pi
        ) * np.exp(-splitting * distances**2) * inverse**2
        pair_weights = (
            -0.5 / float(volume) * np.asarray(pair_charge_products, dtype=np.float64) * kernel
        )
        pair_cart = np.asarray(pair_vectors, dtype=np.float64)
        matrix += np.einsum("g,gi,gj->ij", pair_weights, pair_cart, pair_cart)
    matrix += np.eye(3) * np.pi * float(total_charge) ** 2 / (2.0 * splitting * float(volume) ** 2)
    return matrix, float(cupy.asnumpy(energy))
