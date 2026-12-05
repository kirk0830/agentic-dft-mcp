"""空间群对称化步骤（ADR-0018）：密度投回对称子空间、力投到不变子空间。

两者分工不同且都不可省：偶数 MP 网格的对称破缺靠**密度**对称化修掉；ir-k 的 k 求和对矢量量
不协变（``F(R^{-T}k) = M_R F(k)``），理想位假力只能靠**力**投影修掉。
"""

from __future__ import annotations

import numpy as np

from ..planewave import fft_g_to_grid, fft_grid_to_g
from ..symmetry import calc_symmetrized_forces, calc_symmetrized_rho_g


def _symmetrize_density(rho_grid, symmetry_ops, integer_triples, grid_shape):
    """把 k-求和后的密度投回空间群对称子空间（ADR-0018，G 空间做，两次 FFT）。

    偶数 MP 网格不闭合于 fcc 点群（wave-2/15/17），k-求和出的密度带一个静态破缺 → 理想位残力
    6e-2 eV/Å；这一步（含非简并平移相位，见 abk.scf.symmetry）把它修掉。对称化对**带限**密度
    精确（wfc 之积带限于 ``|G| ≤ 2G_max``，正是此情形），且是投影算子：自洽不动点上的密度已经
    对称，故不影响收敛判据的定义。
    """
    return np.real(
        fft_g_to_grid(
            calc_symmetrized_rho_g(
                fft_grid_to_g(rho_grid, grid_shape),
                symmetry_ops,
                integer_triples,
                grid_shape,
            ),
            grid_shape,
        )
    )


def _symmetrize_forces(forces, config, positions, symmetry_ops):
    """把力投到空间群的不变子空间（ir-k 路径**必须**：k 求和对矢量量不协变）。

    k 求和是协变的（``F(R^{-T}k) = M_R F(k)``），"代表点 × 轨道大小"的加权和不等于全网格的
    轨道和；不投影会在理想位留下 3.5 eV/Å 的假力。公式与实测见
    :func:`abk.scf.symmetry.calc_symmetrized_forces`。
    """
    return calc_symmetrized_forces(forces, config["cell"], positions, symmetry_ops)
