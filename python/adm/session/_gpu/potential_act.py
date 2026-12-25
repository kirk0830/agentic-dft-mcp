"""GPU 轨能量内环的势场装配 act（wave-25/G6b；ADR-0078 D1/D4/D10/D11）。

**一句话**：``calc_vh_vloc_vxc`` 的 GPU device 支——三势（``vh_g`` / ``vloc_g`` / ``vxc_grid``）
在 device 上就地装配并**直写**驻留槽（免 host 装配、免 H2D ``push_*``、免 device→host 快照）：

- ``rho_g`` 直取 ``workspace.array("rho_g")`` device 槽（GPU 恒等行序 ⇒ 免 ``scatter_rows``）；
- ``g² = einsum("ij,ij->i")`` 走 device ``g_cart`` 槽；``V_H(G) = 4πρ_val(G)/G²``（``G=0→0``）
  逐式镜像 :func:`adm.scf.potential.calc_vhartree`；
- ``V_loc(G) = Σ_κ Ṽ_κ(G)·S_κ(G)`` 直取 device ``vloc_form_factor`` 槽＋结构因子复用 G6a
  :func:`_gpu.box_vloc_act.calc_structure_factor_device`（逐式镜像 ``_staging._vloc_from_tables``）；
- XC（``xc="lda_pz"``）：``nspin=1`` 复用 :func:`adm.scf.potential_gpu.calc_lda_pz`（G5 vxc device
  路径）；``nspin=2`` 用自旋分辨 XC 势核 :func:`adm.scf.potential_gpu.calc_lda_pz_spin`
  （wave-26/N1，镜像 CPU :func:`adm.scf.potential.calc_exc_vxc_lda_spin`）；
- XC（``xc="pbe"``，wave-36/N3b 路线 C）：device 谱梯度/σ/通量/散度
  （:mod:`adm.scf.planewave_gpu`）＋ libxc **device 求值**（:mod:`adm.scf.libxc_device`）＋
  掩码/ζ=0 对称化（:mod:`adm.scf.potential_gga_gpu`）——逐式镜像 CPU
  :func:`adm.scf.potential.calc_exc_vxc_gga_spin_libxc`，公式权威仍是 libxc（禁闭式复刻）；
  两者后接 ``_record_vxc_meta``。

**自旋（``nspin=2``，wave-26/N1）**：通道末轴密度 ``(npt, 2)``；**Hartree/局域两项只用总密度**
（ADR-0008：两通道 H 只差 ``v_xc^σ``——``push_rho_complex``/``rho_g`` 二者本就是总密度），
XC 输入 ``ρ_val + ρ_core/nspin``（NLCC 分通道，沿 CPU ``_calc_xc_grids``）；驻留 ``vxc_grid()``
是**单通道槽**，故由 ``spin_index`` 选一通道写入（缺省 0），全 ``(npt, 2)`` 场随返回值
caller-owned（与 CPU host 路同口径）。

**口径与例外（ADR-0056 / ADR-0078 D10）**：``push_rho_complex``（caller host 入参一次性下推，
既定例外）与返回的三元组（与 CPU 同形的 caller-owned host numpy）保留；``nspin=1`` 的 XC 输入
直接取 ``rho_complex`` 槽的实部（GPU 恒等行序 ⇒ 即 caller 价密度的 device 副本），仅 NLCC 芯
密度（caller host 入参）需下推；``nspin=2`` 的 XC 输入**是 caller 入参 ``(npt, 2)`` 价密度＋
``ρ_core/2``**（``rho_complex`` 槽只有总密度，无法拆通道），故一次性下推该 caller 输入（显式
入参上传，与 ``push_rho_complex`` 同类；非冗余快照）。写点事件（``note_potential_write`` /
``record_vloc_g_write``）用设备场小标量摘要（非整场快照）进入既有通知函数：同内容重入不 bump、
内容变才 bump。

**物理面**（判据在 :func:`adm.session._staging.calc_vh_vloc_vxc`）：``nspin ∈ {1, 2}`` ×
``xc ∈ {"lda_pz", "pbe"}``，``nspin=1`` 为 ``(npt,)`` 价密度、``nspin=2`` 为 ``(npt, 2)``；
其余组合（``(npt, 1)`` 2-D 密度等）走既有 host 路径，数值零改。

**GGA（``pbe``）搬运口径**：谱梯度/σ/通量/散度与 libxc 求值全在设备（A = flux 场不进 host），
全网格 G 取驻留 ``g_cart`` 槽（setup 一次下推）、FFT 形状取 ``layout.grid_shape``；逐代搬运与
LDA 支同形（只剩 ``push_rho_complex`` 既定例外 ＋ caller 入参/芯场的显式下推 ＋ 返回值 D2H），
即 :mod:`adm.scf.potential_gga_gpu` 的**零泛函场往返**。显存瞬态 O(npt·nspin·3)（梯度/通量），
无 ``ng×ng`` 稠密表（ADR-0082 D5）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf import potential_gga_gpu, potential_gpu

from .._potential_group import note_potential_write
from .._stress import _record_vxc_meta
from .._vloc_lr import record_vloc_g_write
from .box_vloc_act import calc_structure_factor_device

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["calc_vh_vloc_vxc_device"]


def _vh_from_squared(cupy: object, rho_g: object, g2: object) -> object:
    """``V_H(G) = 4πρ(G)/|G|²``（``G=0→0``）device 式（逐式镜像 ``potential.calc_vhartree``）。"""
    vh = cupy.zeros_like(rho_g)
    nonzero = g2 > 0.0
    vh[nonzero] = 4.0 * np.pi * rho_g[nonzero] / g2[nonzero]
    return vh


def _vh_device(cupy: object, rho_g: object, g_cart: object) -> object:
    """``V_H(G) = 4πρ_val(G)/|G|²``（``G=0→0``）device 式（``|G|²`` 现算，同 :func:`_vh_from_squared`）。"""
    return _vh_from_squared(cupy, rho_g, cupy.einsum("ij,ij->i", g_cart, g_cart))


def _vloc_device(
    cupy: object,
    workspace: object,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    g_cart: object,
) -> object:
    """``V_loc(G) = Σ_κ Ṽ_κ(G)·S_κ(G)`` device 式（逐式镜像 ``_staging._vloc_from_tables``）。

    ``positions`` / ``species_index`` 是 caller 入参（小表 O(natom)；ADR-0053 D2 小表豁免）——
    与 CPU 路径同一权威来源（禁隐式取驻留 positions 槽，避免与入参不一致时静默漂移）。
    """
    index = np.asarray(species_index).reshape(-1)
    coordinates = np.asarray(positions, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or index.size != coordinates.shape[0]:
        raise ValueError(
            f"species_index ({index.size},) 与 positions {coordinates.shape} 须逐原子对应（(natom, 3)）"
        )
    total = int(g_cart.shape[0])
    vloc = cupy.zeros(total, dtype=cupy.complex128)
    for kappa, _ in enumerate(species_bag):
        atoms = np.flatnonzero(index == kappa)
        if atoms.size == 0:
            continue
        tau = cupy.asarray(np.ascontiguousarray(coordinates[atoms], dtype=np.float64))
        structure = calc_structure_factor_device(cupy, g_cart, tau)
        vloc += workspace.array("vloc_form_factor", kappa) * structure
    return vloc


def _xc_device(
    cupy: object,
    workspace: object,
    density: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None,
    nspin: int,
) -> tuple[NDArray[np.float64], object, object]:
    """``ρ_xc = ρ_val + ρ_core/nspin``（host 返回）＋ LDA-PZ ``(ε_xc, v_xc)`` device（同 ``_calc_xc_grids``）。

    ``nspin=1``：``ρ_xc = ρ_val + ρ_core``，XC 输入直取 ``rho_complex`` 槽实部（免再上传）；
    ``nspin=2``：``ρ_xc = ρ_val + (ρ_core/2)`` 每通道加一半芯（NLCC 分通道，沿
    ``driver._potential._calc_xc_grids``），XC 走自旋分辨核
    :func:`adm.scf.potential_gpu.calc_lda_pz_spin`，
    XC 输入是 caller 入参 ``(npt, 2)`` 价密度的一次性下推（``rho_complex`` 槽只有总密度）。
    """
    core, rho_total, xc_input = _xc_inputs(cupy, workspace, density, rho_core_grid, nspin)
    if int(nspin) == 2:
        exc_grid, vxc_grid = potential_gpu.calc_lda_pz_spin(xc_input)
        return rho_total, exc_grid, vxc_grid
    exc_grid, vxc_grid = potential_gpu.calc_lda_pz(xc_input)
    return rho_total, exc_grid, vxc_grid


def _xc_inputs(
    cupy: object,
    workspace: object,
    density: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None,
    nspin: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], object]:
    """XC 输入组装（两条 XC 支共用）：``(ρ_core, ρ_total host, ρ_xc device)``。

    NLCC 分通道口径沿 ``driver._potential._calc_xc_grids``（芯只进 XC、按 ``/nspin`` 均分）；
    ``nspin=1`` 取 ``rho_complex`` 槽实部免再上传（仅芯密度一次性下推），``nspin=2`` 下推
    caller 入参 ``(npt, 2)`` 价密度（``rho_complex`` 槽只有总密度）。所有上传都是**显式**
    caller 入参/芯场（ADR-0056：非冗余快照）。
    """
    core = (
        np.zeros(int(density.shape[0]), dtype=np.float64)
        if rho_core_grid is None
        else np.asarray(rho_core_grid, dtype=np.float64)
    )
    if int(nspin) == 2:
        if core.shape != (int(density.shape[0]),):
            raise ValueError(
                f"rho_core_grid 形状 {core.shape} 与自旋价密度 {density.shape} 不符（须为 (npt,) C-order 全网格）"
            )
        rho_total = density + (core / int(nspin))[:, np.newaxis]
        return core, rho_total, cupy.asarray(rho_total)
    if core.shape != density.shape:
        raise ValueError(
            f"rho_core_grid 形状 {core.shape} 与价密度 {density.shape} 不符（须同为 (npt,) C-order 全网格）"
        )
    rho_total = density + core
    # GPU 恒等行序：push_rho_complex 写的 rho_complex 槽即价密度的复数加宽 ⇒ 取实部免再上传。
    xc_input = cupy.ascontiguousarray(workspace.array("rho_complex").real)
    if rho_core_grid is not None:
        xc_input = xc_input + cupy.asarray(core)
    return core, rho_total, xc_input


def _xc_gga_device(
    cupy: object,
    workspace: object,
    density: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None,
    nspin: int,
) -> tuple[NDArray[np.float64], object, object]:
    """PBE（GGA）``(ε_xc, v_xc)`` device（wave-36/N3b，路线 C：device libxc ＋ device 谱梯度/散度）。

    XC 输入 ``ρ_val + ρ_core/nspin`` 走 :func:`_xc_inputs`（与 LDA 支同一口径）；全程在设备上：
    谱梯度/σ/通量/谱散度（:mod:`adm.scf.planewave_gpu`）＋ libxc device 求值
    （:mod:`adm.scf.libxc_device`）＋掩码/ζ=0 对称化（:mod:`adm.scf.potential_gga_gpu`）
    ——逐式镜像 host :func:`adm.scf.potential.calc_exc_vxc_gga_spin_libxc`，**无闭式复刻**。
    全网格 G 取驻留 ``g_cart`` 槽（setup 一次下推），FFT 形状取 ``workspace.layout.grid_shape``。
    返回与 :func:`_xc_device` 同形（``nspin=1`` 的 ``v_xc`` 为 ``(npt,)``，``nspin=2`` 为 ``(npt, 2)``）。
    """
    _core, rho_total, xc_input = _xc_inputs(cupy, workspace, density, rho_core_grid, nspin)
    grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
    channels = cupy.ascontiguousarray(xc_input)[:, np.newaxis] if int(nspin) == 1 else xc_input
    exc_grid, vxc_grid = potential_gga_gpu.calc_exc_vxc_gga_spin(
        channels, workspace.array("g_cart"), grid_shape
    )
    if int(nspin) == 1:
        return rho_total, exc_grid, vxc_grid[:, 0]
    return rho_total, exc_grid, vxc_grid


def _field_summary(cupy: object, values: object) -> object:
    """device 场内容摘要（5 个标量：和 / 源行号加权和 / 绝对和，复场按实虚部展开）。"""
    flat = values.reshape(-1)
    index = cupy.arange(int(flat.size), dtype=cupy.float64)
    total = cupy.sum(flat)
    weighted = cupy.sum(index * flat)
    if bool(cupy.iscomplexobj(flat)):
        parts = [total.real, total.imag, weighted.real, weighted.imag]
    else:
        zero = cupy.zeros((), dtype=cupy.float64)
        parts = [total, zero, weighted, zero]
    return cupy.stack([*parts, cupy.sum(cupy.abs(flat))])


def _note_writes(owner: object, cupy: object, vh: object, vloc: object, vxc: object) -> None:
    """device 直写后的三写点事件（内容摘要走既有 ``note_potential_write`` / ``record_vloc_g_write``）。"""
    summary = cupy.asnumpy(
        cupy.stack(
            [_field_summary(cupy, vh), _field_summary(cupy, vloc), _field_summary(cupy, vxc)]
        )
    )
    note_potential_write(owner, "vh", summary[0])
    record_vloc_g_write(owner, summary[1])
    note_potential_write(owner, "vxc", summary[2])


def calc_vh_vloc_vxc_device(
    session: object,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    density: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None,
    spin_index: int | None,
    xc: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """GPU 轨 ``calc_vh_vloc_vxc`` device 支（``xc ∈ {"lda_pz", "pbe"}`` × ``nspin ∈ {1, 2}``；返回 CPU 同形 caller-owned 三元组）。

    ``density`` 是 ``(npt,)``（``nspin=1``）或 ``(npt, 2)``（共线自旋，通道末轴）价密度。
    Hartree/局域两项只消费**总密度**的 ``rho_g`` 设备槽（ADR-0008：两通道 H 只差 ``v_xc^σ``）；
    XC 逐通道求值，驻留单通道槽 ``vxc_grid()`` 由 ``spin_index`` 选一通道写入（缺省 0），全通道
    ``v_xc`` 场随返回值交出。前置与 CPU 同（``push_rho_complex`` + ``grid_to_g`` 已跑 ⇒
    ``rho_g`` device 槽为当前总 ρ(G)；``g_cart``/``vloc_form_factor`` 属 forces 组、三势槽属
    potential 组均已 allocate）。
    """
    owner = getattr(session, "_impl", session)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    g_cart = workspace.array("g_cart")
    nspin = 1 if density.ndim == 1 else int(density.shape[-1])
    vh = _vh_device(cupy, workspace.array("rho_g"), g_cart)
    vloc = _vloc_device(cupy, workspace, species_bag, species_index, positions, g_cart)
    if str(xc) == "pbe":
        rho_total, exc_grid, vxc_grid = _xc_gga_device(
            cupy, workspace, density, rho_core_grid, nspin
        )
    else:
        rho_total, exc_grid, vxc_grid = _xc_device(cupy, workspace, density, rho_core_grid, nspin)
    channel = vxc_grid if nspin == 1 else vxc_grid[:, int(spin_index or 0)]
    workspace.array("vh_g")[...] = vh
    workspace.array("vloc_g")[...] = vloc
    workspace.array("vxc_grid")[...] = channel
    for name in ("vh_g", "vloc_g", "vxc_grid"):
        owner._refresh(name)
    _note_writes(owner, cupy, vh, vloc, channel)
    _record_vxc_meta(session, nspin, spin_index, rho_core_grid=rho_core_grid, xc=xc)
    return rho_total, cupy.asnumpy(exc_grid), cupy.asnumpy(vxc_grid)
