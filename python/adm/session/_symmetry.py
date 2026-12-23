"""倒空间价密度的空间群群平均（非热点数值，三轨同形；ADR-0018 / ADR-0042 增补 A1）。

本模块是 MCP tool ``symmetrize_rho_g`` 的**数值与布局**那一半：它只做两件事——把驻留
``rho_g()`` 的行序翻成 C-order 全网格对齐的 Miller 三元组，以及逐（自旋）通道调用
:func:`adm.scf.symmetry.calc_symmetrized_rho_g` 并收集诊断。写回驻留由 MCP 数据平面负责
（``push_field``），本模块不碰 session 状态。

**为什么需要布局桥**：驻留 ``rho_g`` 是 C++ density G 布局的**行序**（FFTW transpose 线性化），
而 :func:`calc_symmetrized_rho_g` 的 ``integer_triples`` 按 numpy C-order 展平网格解释下标
（``(mx%nx·ny + my%ny)·nz + mz%nz``）。两者逐元素对齐（同一 `i` 既指密度行也指三元组行）是
"禁假设行序"的具体内容：**不能**把 ``g_miller_index`` 原样当 C-order 三元组用，否则非立方
网格/不同 rank 切分下会静默把密度搬到错误的 G 上（结果看起来仍"对称"）。

**通道语义**（``nspin=2``）：驻留 ``rho_g`` 是单通道（``(npt,)``）；自旋密度由调用方以
caller-owned 会话槽给出（``(npt, nspin)``，末轴为自旋通道，与 ``calc_exc_vxc_spin`` 同一约定）。
群平均是逐通道独立的一元运算（标量密度、Θ 恒等），故本模块沿末轴逐通道复用同一公式；通道间
不做任何混合（磁化密度的 Θ 符号混合走 :func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..scf.symmetry import calc_symmetrized_rho_g
from ._layout import density_g_rows, scatter_rows

if TYPE_CHECKING:
    from numpy.typing import NDArray


def density_g_triples(session: object) -> NDArray[np.int64]:
    """驻留 ``rho_g`` 行序的 Miller 三元组 → **C-order 全网格对齐**的 ``(npt, 3)`` 整数表。

    ``scatter_rows`` 把"行序三元组"散射到 C-order 位置（``rows`` 是 ``density_g_rows`` 给出的
    C-order 下标置换，逐元素一一对应），于是返回表的第 ``i`` 行就是 ``calc_symmetrized_rho_g``
    对 C-order 展平密度第 ``i`` 个元素所理解的 ``G``。未列点为 0 的情形不会发生（``rows`` 是
    置换），但即便发生，0 三元组也只对应 ``G = 0``，不会被静默当成别的 G。
    """
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.int64).reshape(-1, 3)
    return scatter_rows(triples, density_g_rows(session), npt)


def _zero_index(triples: NDArray[np.int64]) -> int:
    """``G = 0`` 在 C-order 展平网格里的下标（padded 网格恰有一行全零；缺失即几何不自洽）。"""
    rows = np.flatnonzero(np.all(triples == 0, axis=1))
    if rows.size != 1:
        raise ValueError(f"integer_triples 应恰有一个 G=0 行，实际 {rows.size} 个")
    return int(rows[0])


def symmetrize_channels(
    rho_g: NDArray[np.complex128],
    symmetry_ops: dict,
    integer_triples: NDArray[np.int64],
    grid_shape: tuple[int, ...],
) -> tuple[NDArray[np.complex128], dict]:
    """把倒空间价密度投回空间群对称子空间：对每个操作做 ``(1/N)Σ_g e^{-iG·τ_g}ρ(R_g^T G)`` 的群平均
    （含非简并平移相位），逐自旋通道独立，返回 ``(symmetrized, diagnostics)``。

    参数：
        rho_g: ``(npt,)`` 或 ``(npt, nspin)`` complex128，**C-order 全网格**对齐（驻留行序须先经
            :func:`density_g_triples` 同一 ``scatter_rows`` 桥翻过来）。
        symmetry_ops: :func:`adm.scf.symmetry.calc_symmetry_ops` 的输出（用 rotations/translations；
            容器另带 (nops,) 的 ``time_reversal`` 数组——标量/总密度的群平均里 Θ 恒等，不消费它，
            磁化密度的 (−1)^θ 符号在 :func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`）。
        integer_triples: ``(npt, 3)`` int64，与 ``rho_g`` 逐行对齐的 Miller 三元组。
        grid_shape: ``(nx, ny, nz)`` padded FFT 网格形状（C-order 的对齐基准）。

    返回：
        ``symmetrized`` 与输入同形；``diagnostics`` 是可直接进 metadata 的纯量字典：

        - ``channels``：通道数（1 或 ``rho_g.shape[-1]``）；
        - ``n_operations``：参与群平均的操作数；
        - ``max_delta_rho_g``：``max|sym(ρ) − ρ|``（G 空间系数口径，含所有通道）；
        - ``charge_before`` / ``charge_after`` / ``charge_delta``：``ρ(G=0)`` 的实部（∝ 电子数，
          归一化口径见 :func:`calc_symmetrized_rho_g`）与其变化——群平均保 ``Σ_G``，故这一项必须
          只差舍入；
        - ``zero_imag_before`` / ``zero_imag_after``：``G = 0`` 的虚部（物理上应为 0，给诊断）。

    Raises
        ValueError: 形状/通道轴不自洽，或 ``integer_triples`` 与网格不匹配（由
            :func:`calc_symmetrized_rho_g` 报）。
    """
    density = np.asarray(rho_g, dtype=np.complex128)
    if density.ndim not in (1, 2):
        raise ValueError(f"rho_g 须为 (npt,) 或 (npt, nspin)，收到 shape {density.shape}")
    triples = np.asarray(integer_triples, dtype=np.int64)
    if triples.ndim != 2 or triples.shape != (density.shape[0], 3):
        raise ValueError(
            f"integer_triples {triples.shape} 与 rho_g ({density.shape[0]}, 3) 不对齐"
        )
    channels = 1 if density.ndim == 1 else int(density.shape[-1])
    if channels < 1:
        raise ValueError("rho_g 的通道轴长度为 0：没有可对称化的密度")
    symmetrized = np.empty_like(density)
    for channel in range(channels):
        source = density if density.ndim == 1 else density[:, channel]
        target = symmetrized if density.ndim == 1 else symmetrized[:, channel]
        target[...] = calc_symmetrized_rho_g(source, symmetry_ops, triples, grid_shape)
    zero = _zero_index(triples)
    # 一维时 ``density[zero]`` 是标量，二维时是一行（逐通道）——两条路径同一写法。
    zero_before = density[zero]
    zero_after = symmetrized[zero]
    delta = np.abs(symmetrized - density)
    return symmetrized, {
        "channels": channels,
        "n_operations": int(np.asarray(symmetry_ops["rotations"]).shape[0]),
        "max_delta_rho_g": float(delta.max()) if delta.size else 0.0,
        "charge_before": float(np.real(zero_before).sum()),
        "charge_after": float(np.real(zero_after).sum()),
        "charge_delta": float(np.real(zero_after).sum() - np.real(zero_before).sum()),
        "zero_imag_before": float(np.imag(zero_before).sum()),
        "zero_imag_after": float(np.imag(zero_after).sum()),
    }
