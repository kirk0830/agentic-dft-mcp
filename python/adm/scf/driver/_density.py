"""密度步骤：``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。

自旋（ADR-0032 决策2）：``nspin=2`` 时逐 k 把两通道占据带装成 ``(nspin, nbands, npt)`` 再调
:func:`adm.scf.density.calc_rho_from_wfc_spin`，返回通道末轴的 ``(npt, nspin)``。``nspin=1`` 的
单通道路径**逐字保留**原表达式（既有 SCF 轨迹逐位不变）。

总密度 / 磁矩的**分解与重组**（ADR-0032 决策3，BL-spin-06b）也在这里：
:func:`_split_total_and_magnetization`（``ρ_total = ρ_up + ρ_down``、``m = ρ_up − ρ_down``）与
:func:`_split_density_by_magnetization`（其逆，磁矩为 0 时**逐位退化**
:func:`_split_density_equally`）。磁矩是混合的独立一路（驱动侧两 α），故它的定义只此一处。
"""

from __future__ import annotations

import numpy as np

from ._convergence import _mix_density
from ._occupation import _occupied_bands


def _split_density_equally(total_density, nspin):
    """把总密度按通道均分：``(npt,) → (npt, nspin)``，每通道 ``ρ_total/nspin``（ζ=0 对称）。

    ζ=0 对称流（无磁矩播种 / 磁矩恒 0）的播种与混合还原共用这一条均分口径，故
    ``ρ_up = ρ_down = ρ_total/2``（磁矩非零时的破对称播种见
    :func:`_split_density_by_magnetization`）。
    """
    share = np.asarray(total_density, dtype=np.float64) / float(nspin)
    return np.stack([share] * nspin, axis=-1)


def _split_total_and_magnetization(rho_spin):
    """``(npt, 2)`` 自旋密度 → ``(ρ_total, m)``：``ρ_total = ρ_up + ρ_down``、``m = ρ_up − ρ_down``。

    混合的两路输入（ADR-0032 决策3：总密度与磁矩各用一个 α）。``m`` 的单位与密度相同
    （``ρ_up − ρ_down``，积分即磁矩 μ_B）。
    """
    values = np.asarray(rho_spin, dtype=np.float64)
    if values.ndim != 2 or values.shape[-1] != 2:
        raise ValueError(f"rho_spin must be (npt, 2), got {values.shape}")
    return values.sum(axis=-1), values[..., 0] - values[..., 1]


def _split_density_by_magnetization(total_density, magnetization, nspin):
    """``(ρ_total, m) → (npt, nspin)``：``ρ_up = (ρ_total + m)/2``、``ρ_down = (ρ_total − m)/2``。

    磁矩 ``m = ρ_up − ρ_down``（``(npt,)``；``None`` 或全零表示 ζ=0）。**m = 0 时逐位退化**
    :func:`_split_density_equally`（同一表达式、同一舍入），这是 ζ=0 退化硬门的一部分。

    实现上**永远让被减的那一侧 ≥ ρ_total/2**：``m ≥ 0`` 时取 ``ρ_up = (ρ_total + m)/2``、
    ``ρ_down = ρ_total − ρ_up``；``m < 0``（局部下自旋占优）时镜像成 ``ρ_down = (ρ_total − m)/2``、
    ``ρ_up = ρ_total − ρ_down``。两者都落在 Sterbenz 引理的精确区（``x/2 ≤ y ≤ 2x``），故
    ``ρ_up + ρ_down == ρ_total``（总密度守恒）**逐位**成立，磁矩一侧只带一个舍入（≤1 ulp）。
    总电荷严格不变是混合每步重组都必须守的不变量（电荷守恒不依赖收敛判据的容差）。

    Raises
        ValueError: ``m`` 形状与 ``ρ_total`` 不符，或 ``nspin != 2`` 却给非零磁矩（非共线未实现）。
    """
    total = np.asarray(total_density, dtype=np.float64)
    if magnetization is None:
        return _split_density_equally(total, nspin)
    moment = np.asarray(magnetization, dtype=np.float64)
    if moment.shape != total.shape:
        raise ValueError(
            f"magnetization must be (npt,) = {total.shape}, got {moment.shape}"
        )
    if not np.any(moment):
        return _split_density_equally(total, nspin)
    if nspin != 2:
        raise ValueError(f"nonzero magnetization requires nspin=2, got nspin={nspin}")
    up = 0.5 * (total + moment)
    down = total - up
    flipped = moment < 0.0
    if np.any(flipped):
        down_flipped = 0.5 * (total - moment)
        up = np.where(flipped, total - down_flipped, up)
        down = np.where(flipped, down_flipped, down)
    return np.stack([up, down], axis=-1)


def _assemble_band_wfc(evecs_all, occupations, number_of_bands, ik, basis, npt, nspin):
    """第 ``ik`` 个 k 的占据带系数与占据数：单通道 ``(nbands, npt)`` 或自旋 ``(nspin, nbands, npt)``。

    单通道是既有逐 k 注入契约（``calc_rho`` 收到该 k 的 ``(nbands, npt)``，逐位不变）；自旋时
    把两通道堆到首轴（:func:`adm.scf.density.calc_rho_from_wfc_spin` 的规整张量契约）。各通道的
    占据带数**可以不同**（展宽时按通道各自下溢）：取最大者做 ``nbands``，较短通道的空位补零
    系数与零占据（零占据不贡献密度，也不改变其余算术）。
    """
    if nspin == 1:
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        wfc_g = np.zeros((wfc_sphere.shape[0], npt), dtype=np.complex128)
        wfc_g[:, basis["sphere_index"]] = wfc_sphere
        return wfc_g, occupied
    channels = [
        _occupied_bands(evecs_all, occupations, number_of_bands, ik, ispin)
        for ispin in range(nspin)
    ]
    nbands = max(wfc_sphere.shape[0] for wfc_sphere, _ in channels)
    coefficients = np.zeros((nspin, nbands, npt), dtype=np.complex128)
    band_occupations = np.zeros((nspin, nbands))
    for ispin, (wfc_sphere, occupied) in enumerate(channels):
        # 高级索引把球内维放到最前（(ng, nband)），故系数转置后写入。
        coefficients[ispin, : wfc_sphere.shape[0], basis["sphere_index"]] = wfc_sphere.T
        band_occupations[ispin, : occupied.size] = occupied
    return coefficients, band_occupations


def _calc_rho_from_bands(
    k_bases,
    evecs_all,
    occupations,
    number_of_bands,
    kweights,
    volume,
    npt,
    grid_shape,
    calc_rho,
    nspin=1,
):
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。

    ψ 的 k 相位在 ``|·|²`` 中消去，故每 k 只需把 ``u_nk = Σ_G c e^{iG·r}``（周期部分）放回
    FFT 网格再取模方。

    自旋（``nspin=2``）时返回 ``(npt, nspin)``：``calc_rho`` 收到该 k 的 ``(nspin, nbands, npt)``
    并返回 ``(npt, nspin)``（通道末轴，ADR-0032 决策2）。``nspin=1`` 返回 ``(npt,)``，与既有逐位相同。
    """
    rho_grid = np.zeros(npt) if nspin == 1 else np.zeros((npt, nspin))
    for ik, basis in enumerate(k_bases):
        coefficients, band_occupations = _assemble_band_wfc(
            evecs_all, occupations, number_of_bands, ik, basis, npt, nspin
        )
        rho_grid += kweights[ik] * calc_rho(coefficients, band_occupations, volume, grid_shape)
    return rho_grid


def _split_iteration_density(rho_grid, nspin):
    """迭代入口/产物密度拆合分派：``nspin=1`` 原样（磁矩位 ``None``）；``nspin=2`` 拆总密度与磁矩。

    ``nspin=1`` 返回 ``(rho_grid, None)`` 逐位不变；``nspin=2`` 复用
    :func:`_split_total_and_magnetization`（``ρ_total = ρ_up + ρ_down``、``m = ρ_up − ρ_down``）。
    """
    if int(nspin) == 1:
        return rho_grid, None
    return _split_total_and_magnetization(rho_grid)


def _mix_iteration_density(
    rho_new_total,
    rho_total_grid_in,
    difference,
    moment_grid_new,
    moment_grid_in,
    difference_spin,
    nspin,
    history,
    history_spin,
    mix_method,
    mix_alpha,
    mix_alpha_spin,
    history_size,
    mix,
):
    """混合一步（自旋两路分派）：返回 ``(rho_grid, history, history_spin)``（返回值传递）。

    ``nspin=1`` 只混总密度一路并原样返回 ``(npt,)``；``nspin=2`` 磁矩一路用独立
    ``mix_alpha_spin``（缺省跟随 ``mix_alpha``）与独立历史，混合后按
    :func:`_split_density_by_magnetization` 重组回通道末轴。每步产物与历史都是返回值，不翻
    对象成员或模块全局（ADR-0027 禁则 1/3）。
    """
    rho_grid, history = _mix_density(
        rho_new_total,
        rho_total_grid_in,
        difference,
        history,
        mix_method,
        mix_alpha,
        history_size,
        mix,
    )
    if int(nspin) == 1:
        return rho_grid, history, history_spin
    alpha_spin = mix_alpha if mix_alpha_spin is None else mix_alpha_spin
    moment_grid, history_spin = _mix_density(
        moment_grid_new,
        moment_grid_in,
        difference_spin,
        history_spin,
        mix_method,
        alpha_spin,
        history_size,
        mix,
    )
    return (
        _split_density_by_magnetization(rho_grid, moment_grid, nspin),
        history,
        history_spin,
    )
