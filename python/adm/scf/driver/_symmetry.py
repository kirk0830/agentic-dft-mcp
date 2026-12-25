"""对称群对称化步骤（ADR-0018 及其增补 D1–D11）：密度投回对称子空间、力投到不变子空间。

两者分工不同且都不可省：偶数 MP 网格的对称破缺靠**密度**对称化修掉；ir-k 的 k 求和对矢量量
不协变（``F(R^{-T}k) = M_R F(k)``），理想位假力只能靠**力**投影修掉。

自旋（nspin=2）：总密度是自旋标量（Θ 恒等）用 :func:`adm.scf.symmetry.calc_symmetrized_rho_g`；
磁化密度 m 在 Θ 下翻号，用 :func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`（逐 op
符号 (−1)^θ）。两条都走同一条 G 空间路线（两次 FFT），op 集是**磁群**（非线性空间群）。
"""

from __future__ import annotations

import numpy as np

from ..planewave import fft_g_to_grid, fft_grid_to_g
from ..symmetry import (
    calc_symmetrized_forces,
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
)
from ._density import _split_iteration_density


def _symmetrize_field(field_grid, kernel, symmetry_ops, integer_triples, grid_shape):
    """实空间网格场 → G 空间 → ``kernel``（(★) 类群平均）→ 实空间（两次 FFT，ADR-0018）。

    ``kernel`` 决定逐 op 符号：总密度用 :func:`calc_symmetrized_rho_g`（无符号），磁化密度用
    :func:`calc_symmetrized_magnetization_g`（(−1)^θ）。实部取出是精确的（被对称化的场实值 ⇒
    其 G 空间系数保厄米，投影也保厄米 ⇒ 逆变换虚部只是舍入）。
    """
    return np.real(
        fft_g_to_grid(
            kernel(
                fft_grid_to_g(field_grid, grid_shape),
                symmetry_ops,
                integer_triples,
                grid_shape,
            ),
            grid_shape,
        )
    )


def _symmetrize_density(rho_grid, symmetry_ops, integer_triples, grid_shape):
    """把 k-求和后的**总**密度投回对称子空间（G 空间做，两次 FFT）。

    偶数 MP 网格不闭合于 fcc 点群（wave-2/15/17），k-求和出的密度带一个静态破缺 → 理想位残力
    6e-2 eV/Å；这一步（含非简并平移相位，见 adm.scf.symmetry）把它修掉。对称化对**带限**密度
    精确（wfc 之积带限于 ``|G| ≤ 2G_max``，正是此情形），且是投影算子：自洽不动点上的密度已经
    对称，故不影响收敛判据的定义。
    """
    return _symmetrize_field(
        rho_grid, calc_symmetrized_rho_g, symmetry_ops, integer_triples, grid_shape
    )


def _symmetrize_magnetization(magnetization_grid, symmetry_ops, integer_triples, grid_shape):
    """把磁化密度 m(r) 投回**磁群**不变子空间（符号 (−1)^θ；ADR-0018 增补 D3）。

    与总密度同一条路线，只是核带 Θ 符号：共线无 SOC 下空间操作不动自旋、Θ 翻 m 的号。
    op 集是磁群（判据 ``m_{g(a)} = (−1)^θ m_a``）⇒ 投影不会把真实磁序抹平（核空间群 op 若
    不保持磁图案就不在 op 集里）。ζ=0 时 m ≡ 0 ⇒ 结果恒 0。
    """
    return _symmetrize_field(
        magnetization_grid,
        calc_symmetrized_magnetization_g,
        symmetry_ops,
        integer_triples,
        grid_shape,
    )


def _symmetrize_iteration_density(rho_new_grid, nspin, symmetry_ops, integer_triples, grid_shape):
    """一步新密度拆合＋对称投影：返回 ``(rho_new_total, moment_grid_new)``。

    ``nspin=1`` 只回总密度（磁矩位 ``None``）；``nspin=2`` 总密度按空间群投影（Θ 恒等）、
    磁化密度按磁群逐 op ``(−1)^θ`` 符号投影（ζ=0 时 m ≡ 0 退化）；``symmetry_ops=None`` 跳过投影。
    """
    total, moment = _split_iteration_density(rho_new_grid, nspin)
    if symmetry_ops is not None:
        total = _symmetrize_density(total, symmetry_ops, integer_triples, grid_shape)
        if int(nspin) == 2:
            moment = _symmetrize_magnetization(moment, symmetry_ops, integer_triples, grid_shape)
    return total, moment


def _symmetrize_forces(forces, config, positions, symmetry_ops):
    """把力投到对称操作的不变子空间（ir-k 路径**必须**：k 求和对矢量量不协变）。

    k 求和是协变的（``F(R^{-T}k) = M_R F(k)``），"代表点 × 轨道大小"的加权和不等于全网格的
    轨道和；不投影会在理想位留下 3.5 eV/Å 的假力。公式与实测见
    :func:`adm.scf.symmetry.calc_symmetrized_forces`。op 集对 nspin=2 是磁群（总力自旋无关，
    公式不变——Θ 不动矢量力）。
    """
    return calc_symmetrized_forces(forces, config["cell"], positions, symmetry_ops)
