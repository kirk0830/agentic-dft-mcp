"""Hellmann-Feynman 解析力的 cupy device 核（25e-2c，ADR-0052 增补 A3.5/A3.6/A3.7）。

本模块是 :mod:`adm.scf.forces`（冻结 numpy 参考）的 **cupy device 对应物**，只补导数类/
收缩类新核（**路线 (b)**：消费 25e-2a/b 的 device 驻留 P + F 组径向槽 + 驻留形状因子/密度）：

- **局域 / NLCC form-factor 力**（G2）：:func:`calc_form_factor_force` —— 逐式同构
  ``forces._calc_form_factor_force``（消费驻留 ``vloc_form_factor``/``core_form_factor`` 与
  驻留 ``density_g``/``vxc_g``）。
- **KB 非局域力**（G1/G6）：:func:`calc_nonlocal_force_at_k` —— 消费驻留 ``kb_p(ik)``
  的物种列块（KB 列序，**不重算 β̂ / SBT / 球谐 / 相位**，机制 G 禁重实现）+ 逐物种耦合块
  ``kb_c_block(κ)`` + ``g_shifted(ik)``/``wfc(ik)``；新核只是 ``(G+k)`` 加权梯度收缩
  ``u_i = i Σ_G (G+k)·conj(P)·ψ``（``forces.py:269-271``）。

``density_g``/``vxc_g`` 的 FFT 不在本模块（复用 :mod:`adm.scf.planewave_gpu` 的 cuFFT，
调用方 ``adm.session._gpu.hotops`` 就地算）；Ewald 力项（``forces.calc_force_ewald``）输入输出
均为几何小表（cell/positions/charges），留冻结 numpy 参考（小表段豁免，ADR-0053 D2）。

**l≤1 消费域（A3.6，不扩）**：通道含 ``l ≥ 2`` 即 ``NotImplementedError``（与冻结参考经
``kb._real_spherical_harmonic`` 的拒绝同语义，禁静默算错值）。

**小表豁免**：原子位置/占据数/(l, ζ) 通道元数据为小表（可 host→device 一次性）；G 规模输入
（``coefficients``/``kb_projectors``/``g_cart``/``form_factor``/``field_g``）传 device 数组时
零搬运（numpy 会被 ``cupy.asarray`` 搬一次，仅便利/测试用）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .stress_gpu import require_angular_domain

if TYPE_CHECKING:
    from typing import Sequence

    import cupy as cp

__all__ = ["calc_form_factor_force", "calc_nonlocal_force_at_k"]


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.forces_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def calc_form_factor_force(
    atom_positions: np.ndarray,
    g_cart: cp.ndarray | np.ndarray,
    field_g: cp.ndarray | np.ndarray,
    form_factor: cp.ndarray | np.ndarray,
    volume: float,
) -> np.ndarray:
    """``−Ω Re Σ_G field*(G)·f(G)·(−iG)·e^{−iG·R_a}``（G2 device 核；局域力与 NLCC 力共用）。

    逐式同构 :func:`adm.scf.forces._calc_form_factor_force`：把不依赖原子的部分合成权重
    ``w_G = −Ω·conj(field)·f``，再按 ``Σ_G w_G·(−iG_r)·e^{−iG·R_a}`` 做一次 ``(3, npt)@(npt, natom)``
    的 device matmul（禁物化 ``(npt, natom, 3)`` 中间张量）。

    Args
        atom_positions: (natom, 3) 笛卡尔坐标（Bohr；小表）。
        g_cart: (npt, 3) 倒格矢（device 数组零搬运）。
        field_g: (npt,) complex device，``field(G)``（驻留 ``density_g`` 或 ``vxc_g``）。
        form_factor: (npt,) complex device，单原子形状因子（驻留槽）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (natom, 3) float64（Hartree / Bohr，host 小归约量）。

    Raises
        ValueError: 形状不符。
    """
    cupy = _import_cupy()
    positions = (
        atom_positions.astype(cupy.float64, copy=False)
        if isinstance(atom_positions, cupy.ndarray)
        else cupy.asarray(np.asarray(atom_positions, dtype=np.float64))
    )
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    vectors = cupy.asarray(g_cart, dtype=cupy.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"g_cart must be (npt, 3), got {vectors.shape}")
    field = cupy.asarray(field_g, dtype=cupy.complex128)
    factor = cupy.asarray(form_factor, dtype=cupy.complex128)
    if field.shape != (int(vectors.shape[0]),) or factor.shape != field.shape:
        raise ValueError(
            f"field_g {field.shape} / form_factor {factor.shape} do not match "
            f"g_cart ({int(vectors.shape[0])},)"
        )
    weight = -float(volume) * cupy.conj(field) * factor  # (npt,)
    scaled = weight[:, None] * (-1j * vectors)  # (npt, 3)
    phases = cupy.exp(-1j * (vectors @ positions.T))  # (npt, natom)
    force = cupy.real(scaled.T @ phases)  # (3, natom)
    return cupy.asnumpy(force.T)


def calc_nonlocal_force_at_k(
    coefficients: cp.ndarray | np.ndarray,
    kb_projectors: cp.ndarray | np.ndarray,
    coupling: cp.ndarray | np.ndarray,
    g_shifted: cp.ndarray | np.ndarray,
    atom_count: int,
    channel_layout: Sequence[tuple[int, int]],
    occupations: cp.ndarray | np.ndarray,
    k_weight: float,
    volume: float,
) -> np.ndarray:
    """KB 非局域力单 k 单物种项（G1/G6 device 核；消费驻留 P）。

    同 :func:`adm.scf.forces.calc_force_nonlocal` 逐式同构（列序 = KB 列序，故 ``P`` 直接用
    驻留 ``kb_p(ik)`` 的物种列块）：

        A_i = Σ_G conj(P_i)·ψ_n,   u_i^r = i Σ_G (G+k)_r·conj(P_i)·ψ_n,
        F_a -= w_k/Ω · Σ_n f_n Re[ Σ_l Σ_{m,ζ,ζ'} C[ζ,ζ'] (conj(u_ζ)·A_ζ' + conj(A_ζ)·u_ζ') ]

    通道块按 ``channel_layout``（l 升序 → m −l..+l → atom 升序 → projector/ζ 升序）reshape
    成 ``(nband, 2l+1, atom, nrdl, 3)`` 后对 ``(m, ζ)`` 求和得逐原子项（原子归属精确来自
    KB 列序，不做隐式 walk）。

    Args
        coefficients: (nband, ng) device complex，该 k 的占据带系数。
        kb_projectors: (ng, rank_κ) device complex，驻留 ``kb_p(ik)`` 的物种列块。
        coupling: (rank_κ, rank_κ) device float，物种耦合块 ``kb_c_block(κ)``。
        g_shifted: (ng, 3) device float，``G+k``。
        atom_count: 该物种原子数 ``natom_κ``。
        channel_layout: ``((l, nrdl), ...)``（l 升序；物种通道布局）。
        occupations: (nband,) 该 k 占据数 ``f_nk``（未乘 k 权重；小表）。
        k_weight / volume: k 权重与该单 k 口径的 1/Ω。

    Returns
        (atom_count, 3) float64（Hartree / Bohr，host 小归约量）。

    Raises
        ValueError: 形状/布局不自洽。
        NotImplementedError: 含 ``l ≥ 2`` 通道（A3.6 消费域）。
    """
    cupy = _import_cupy()
    coeff = cupy.asarray(coefficients, dtype=cupy.complex128)
    projectors = cupy.asarray(kb_projectors, dtype=cupy.complex128)
    matrix = cupy.asarray(coupling, dtype=cupy.float64)
    vectors = cupy.asarray(g_shifted, dtype=cupy.float64)
    atoms = int(atom_count)
    channels = [(int(level), int(count)) for level, count in channel_layout]
    for level, _count in channels:
        require_angular_domain(level)
    rank = atoms * sum((2 * level + 1) * count for level, count in channels)
    if coeff.ndim != 2:
        raise ValueError(f"coefficients must be (nband, ng), got {coeff.shape}")
    ng = int(coeff.shape[1])
    if projectors.shape != (ng, rank):
        raise ValueError(f"kb_projectors shape {projectors.shape} != (ng, rank) = ({ng}, {rank})")
    if matrix.shape != (rank, rank):
        raise ValueError(f"coupling shape {matrix.shape} != rank² ({rank}, {rank})")
    if vectors.shape != (ng, 3):
        raise ValueError(f"g_shifted shape {vectors.shape} != (ng, 3) = ({ng}, 3)")
    weights = cupy.asarray(occupations, dtype=cupy.float64).reshape(-1)
    if int(weights.size) != int(coeff.shape[0]):
        raise ValueError(f"occupations 长度 {int(weights.size)} != 带数 {int(coeff.shape[0])}")
    conjugated = cupy.conj(projectors)  # (ng, rank)
    projection = coeff @ conjugated  # (nband, rank)
    gradient = cupy.stack(
        [1j * ((coeff * vectors[:, axis]) @ conjugated) for axis in range(3)], axis=2
    )  # (nband, rank, 3)
    target = projection @ matrix.T  # y1[n, c] = Σ_{c'} C[c, c']·proj[n, c']
    partner = cupy.stack(
        [gradient[:, :, axis] @ matrix.T for axis in range(3)], axis=2
    )  # y2[n, c, r] = Σ_{c'} C[c, c']·grad[n, c', r]
    terms = (
        cupy.conj(gradient) * target[:, :, None]
        + cupy.conj(projection)[:, :, None] * partner
    )
    quadratic = cupy.zeros((int(coeff.shape[0]), atoms, 3), dtype=cupy.complex128)
    cursor = 0
    for level, count in channels:
        width = (2 * level + 1) * atoms * count
        quadratic += terms[:, cursor : cursor + width, :].reshape(
            int(coeff.shape[0]), 2 * level + 1, atoms, count, 3
        ).sum(axis=(1, 3))
        cursor += width
    weighted = cupy.real((quadratic * weights[:, None, None]).sum(axis=0))  # (atoms, 3)
    force = -(float(k_weight) / float(volume)) * weighted
    return cupy.asnumpy(force)
