"""倒空间价密度的空间群/磁群群平均（非热点数值，三轨同形；ADR-0018 / ADR-0042 增补 A1）。

本模块是 MCP tool ``symmetrize_rho_g`` 的**数值与布局**那一半：它只做两件事——把驻留
``rho_g()`` 的行序翻成 C-order 全网格对齐的 Miller 三元组，以及逐（自旋）通道调用
:func:`adm.scf.symmetry` 的群平均核并收集诊断。写回驻留由 MCP 数据平面负责
（``push_field``），本模块不碰 session 状态。

**为什么需要布局桥**：驻留 ``rho_g`` 是 C++ density G 布局的**行序**（FFTW transpose 线性化），
而群平均核的 ``integer_triples`` 按 numpy C-order 展平网格解释下标
（``(mx%nx·ny + my%ny)·nz + mz%nz``）。两者逐元素对齐（同一 `i` 既指密度行也指三元组行）是
"禁假设行序"的具体内容：**不能**把 ``g_miller_index`` 原样当 C-order 三元组用，否则非立方
网格/不同 rank 切分下会静默把密度搬到错误的 G 上（结果看起来仍"对称"）。

**统一密度对称化（A (ρ_total, m) 对角基；ADR-0081 D4，用户裁统一）**：密度按 time-reversal
character（Θ 宇称）不可约分解成对角通道，逐通道取 signs —— 通道 0 ``total``（Θ 偶，signs=+1，
签 :func:`adm.scf.symmetry.calc_symmetrized_rho_g`）；通道 1 ``magnetization``（Θ 奇，
signs=(−1)^θ，签 :func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`；灰群容器 ⇒ m≡0）。
两通道**不做 Θ 混通道**（对角），匹配 driver S2「拆 (total,m) 各自对称化」口径；nspin=4/GKS/
spinor 的 (total,m_x,m_y,m_z) 基是同一 character 分解的推广（未实装）。

**机制 G（禁第二实现）**：本模块不写群平均公式——``total`` 与 ``magnetization`` 两个 character
分别直调既有 :func:`adm.scf.symmetry.calc_symmetrized_rho_g` /
:func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`（两者共享唯一核
``_calc_group_average``，只差 signs 数组）；本模块只做通道轴、character 分派与诊断。

**向后兼容**：``characters=None`` ⇒ 逐通道 ``total``（全标量群平均，nspin=1 标量路逐位不变）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..scf.symmetry import calc_symmetrized_magnetization_g, calc_symmetrized_rho_g
from ._layout import density_g_rows, scatter_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: ``total`` 通道（Θ 偶：signs=+1，总密度是自旋标量）。
CHARACTER_TOTAL = "total"
#: ``magnetization`` 通道（Θ 奇：signs=(−1)^θ；灰群容器含纯 Θ ⇒ 投影恒 0）。
CHARACTER_MAGNETIZATION = "magnetization"
#: A (ρ_total, m) 对角基的两个合法通道 character。
CHANNEL_CHARACTERS: tuple[str, ...] = (CHARACTER_TOTAL, CHARACTER_MAGNETIZATION)


def density_g_triples(session: object) -> NDArray[np.int64]:
    """驻留 ``rho_g`` 行序的 Miller 三元组 → **C-order 全网格对齐**的 ``(npt, 3)`` 整数表。

    ``scatter_rows`` 把"行序三元组"散射到 C-order 位置（``rows`` 是 ``density_g_rows`` 给出的
    C-order 下标置换，逐元素一一对应），于是返回表的第 ``i`` 行就是群平均核对 C-order 展平密度
    第 ``i`` 个元素所理解的 ``G``。未列点为 0 的情形不会发生（``rows`` 是置换），但即便发生，
    0 三元组也只对应 ``G = 0``，不会被静默当成别的 G。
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


def _characters_of(characters: Sequence[str] | None, channels: int) -> tuple[str, ...]:
    """入参 character → 逐通道元组（缺省全 ``total``：全标量群平均，nspin=1 逐位不变）。"""
    if characters is None:
        return (CHARACTER_TOTAL,) * channels
    resolved = tuple(str(item) for item in characters)
    if len(resolved) != channels:
        raise ValueError(
            f"characters 长度 {len(resolved)} 与 rho_g 通道数 {channels} 不符（逐通道给 character）"
        )
    unknown = sorted(set(resolved) - set(CHANNEL_CHARACTERS))
    if unknown:
        raise ValueError(
            f"未知通道 character {unknown}：合法值 {list(CHANNEL_CHARACTERS)}"
            "（total=Θ 偶 signs=+1；magnetization=Θ 奇 signs=(−1)^θ）"
        )
    return resolved


def symmetrize_channels(
    rho_g: NDArray[np.complex128],
    symmetry_ops: dict,
    integer_triples: NDArray[np.int64],
    grid_shape: tuple[int, ...],
    characters: Sequence[str] | None = None,
) -> tuple[NDArray[np.complex128], dict]:
    """把密度场投回空间群/磁群对称子空间（**统一密度对称化**；逐通道按 Θ character 取 signs）。

    A (ρ_total, m) 对角基：``nspin=1`` 给 ``(npt,)`` 单通道（character ``total``，signs=+1）；
    ``nspin=2`` 给 ``(npt, 2) = (ρ_total, m)``，``characters=("total", "magnetization")``——
    通道 0 走 :func:`adm.scf.symmetry.calc_symmetrized_rho_g`（Θ 恒等）、通道 1 走
    :func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`（(−1)^θ；灰群 ⇒ 全零）。**对角**：
    通道间不做任何混合。``characters=None`` ⇒ 逐通道 ``total``（向后兼容，nspin=1 逐位不变）。

    参数：
        rho_g: ``(npt,)`` 或 ``(npt, nspin)`` complex128，**C-order 全网格**对齐（驻留行序须先经
            :func:`density_g_triples` 同一 ``scatter_rows`` 桥翻过来）。
        symmetry_ops: :func:`adm.scf.symmetry.calc_symmetry_ops` 的输出（用 rotations/translations；
            含 ``magnetization`` character 时另用逐 op ``time_reversal`` 数组取 (−1)^θ）。
        integer_triples: ``(npt, 3)`` int64，与 ``rho_g`` 逐行对齐的 Miller 三元组。
        grid_shape: ``(nx, ny, nz)`` padded FFT 网格形状（C-order 的对齐基准）。
        characters: 逐通道 time-reversal character（``"total"`` / ``"magnetization"``）；缺省全
            ``"total"``。长度须等于通道数。

    返回：
        ``symmetrized`` 与输入同形；``diagnostics`` 是可直接进 metadata 的纯量字典：

        - ``channels`` / ``characters``：通道数与逐通道 character（A 基：total + m）；
        - ``n_operations``：参与群平均的操作数（所有通道共用同一 op 集）；
        - ``max_delta_rho_g``：``max|sym(ρ) − ρ|``（G 空间系数口径，含所有通道）；
        - ``charge_before`` / ``charge_after`` / ``charge_delta``：**total** 通道的 ``ρ(G=0)``
          实部（∝ 电子数）与其变化——群平均保 ``Σ_G``，故这一项必须只差舍入；
        - ``zero_imag_before`` / ``zero_imag_after``：total 通道 ``G = 0`` 的虚部（物理上应为 0）；
        - ``moment_before`` / ``moment_after`` / ``moment_delta`` / ``moment_max_abs_after``：
          **magnetization** 通道的 ``m(G=0)`` 实部（∝ 净磁矩）与 ``max|m_sym|``（灰群 ⇒ 恰 0）；
        - ``grey_group``：容器 ``time_reversal`` 全 True（灰群紧凑编码）⇒ True；磁群 ⇒ False；
          容器无 ``time_reversal`` 键（标量手搓 ops）⇒ None；
        - ``per_channel``：逐通道诊断（character / max_delta / G=0 实虚部 / max_abs）。

    Raises
        ValueError: 形状/通道轴/character 不自洽，或 ``integer_triples`` 与网格不匹配（由群平均
            核报），或 ``magnetization`` 通道缺 ``time_reversal`` 键（容器契约不完整）。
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
    channel_characters = _characters_of(characters, channels)
    symmetrized = np.empty_like(density)
    for channel, character in enumerate(channel_characters):
        source = density if density.ndim == 1 else density[:, channel]
        target = symmetrized if density.ndim == 1 else symmetrized[:, channel]
        if character == CHARACTER_TOTAL:
            target[...] = calc_symmetrized_rho_g(source, symmetry_ops, triples, grid_shape)
        else:
            target[...] = calc_symmetrized_magnetization_g(
                source, symmetry_ops, triples, grid_shape
            )
    zero = _zero_index(triples)
    per_channel = []
    for channel, character in enumerate(channel_characters):
        source = density if density.ndim == 1 else density[:, channel]
        result = symmetrized if density.ndim == 1 else symmetrized[:, channel]
        per_channel.append(
            {
                "channel": channel,
                "character": character,
                "max_delta_rho_g": float(np.abs(result - source).max()) if result.size else 0.0,
                "zero_real_before": float(np.real(source[zero])),
                "zero_real_after": float(np.real(result[zero])),
                "zero_imag_before": float(np.imag(source[zero])),
                "zero_imag_after": float(np.imag(result[zero])),
                "max_abs_after": float(np.abs(result).max()) if result.size else 0.0,
            }
        )
    total_items = [item for item in per_channel if item["character"] == CHARACTER_TOTAL]
    moment_items = [
        item for item in per_channel if item["character"] == CHARACTER_MAGNETIZATION
    ]
    charge_before = sum(item["zero_real_before"] for item in total_items)
    charge_after = sum(item["zero_real_after"] for item in total_items)
    zero_imag_before = sum(item["zero_imag_before"] for item in total_items)
    zero_imag_after = sum(item["zero_imag_after"] for item in total_items)
    moment_before = sum(item["zero_real_before"] for item in moment_items)
    moment_after = sum(item["zero_real_after"] for item in moment_items)
    n_operations = int(np.asarray(symmetry_ops["rotations"]).shape[0])
    grey_group = None
    if "time_reversal" in symmetry_ops:
        flags = np.asarray(symmetry_ops["time_reversal"])
        if flags.shape == (n_operations,):
            grey_group = bool(flags.astype(bool).all())
    delta = np.abs(symmetrized - density)
    return symmetrized, {
        "channels": channels,
        "characters": list(channel_characters),
        "n_operations": n_operations,
        "max_delta_rho_g": float(delta.max()) if delta.size else 0.0,
        "charge_before": float(charge_before),
        "charge_after": float(charge_after),
        "charge_delta": float(charge_after - charge_before),
        "zero_imag_before": float(zero_imag_before),
        "zero_imag_after": float(zero_imag_after),
        "moment_before": float(moment_before),
        "moment_after": float(moment_after),
        "moment_delta": float(moment_after - moment_before),
        "moment_max_abs_after": max(
            (item["max_abs_after"] for item in moment_items), default=0.0
        ),
        "grey_group": grey_group,
        "per_channel": per_channel,
    }
