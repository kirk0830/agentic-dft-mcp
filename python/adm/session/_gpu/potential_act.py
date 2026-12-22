"""GPU 轨能量内环的势场装配 act（wave-25/G6b；ADR-0078 D1/D4/D10/D11）。

**一句话**：``calc_vh_vloc_vxc`` 的 GPU device 支——三势（``vh_g`` / ``vloc_g`` / ``vxc_grid``）
在 device 上就地装配并**直写**驻留槽（免 host 装配、免 H2D ``push_*``、免 device→host 快照）：

- ``rho_g`` 直取 ``workspace.array("rho_g")`` device 槽（GPU 恒等行序 ⇒ 免 ``scatter_rows``）；
- ``g² = einsum("ij,ij->i")`` 走 device ``g_cart`` 槽；``V_H(G) = 4πρ_val(G)/G²``（``G=0→0``）
  逐式镜像 :func:`adm.scf.potential.calc_vhartree`；
- ``V_loc(G) = Σ_κ Ṽ_κ(G)·S_κ(G)`` 直取 device ``vloc_form_factor`` 槽＋结构因子复用 G6a
  :func:`_gpu.box_vloc_act.calc_structure_factor_device`（逐式镜像 ``_staging._vloc_from_tables``）；
- XC 复用 :func:`adm.scf.stress_gpu.calc_lda_pz`（G5 vxc device 路径）＋ ``_record_vxc_meta``。

**口径与例外（ADR-0056 / ADR-0078 D10）**：``push_rho_complex``（caller host 入参一次性下推，
既定例外）与返回的三元组（与 CPU 同形的 caller-owned host numpy）保留；XC 输入密度直接取
``rho_complex`` 槽的实部（GPU 恒等行序 ⇒ 即 caller 价密度的 device 副本），仅 NLCC 芯密度
（caller host 入参）需下推。写点事件（``note_potential_write`` / ``record_vloc_g_write``）用
设备场小标量摘要（非整场快照）进入既有通知函数：同内容重入不 bump、内容变才 bump。

**阶段 A 物理面**：仅 ``nspin=1`` + ``xc="lda_pz"`` + 一维 ``rho_val_grid``（判据在
:func:`adm.session._staging.calc_vh_vloc_vxc`）；其余组合（``nspin=2`` / GGA / 2-D 密度）
走既有 host 路径，数值零改（其 device XC 核不在本卡 scope）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf import stress_gpu

from .._potential_group import note_potential_write
from .._stress import _record_vxc_meta
from .._vloc_lr import record_vloc_g_write
from .box_vloc_act import calc_structure_factor_device

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["calc_vh_vloc_vxc_device"]


def _vh_device(cupy: object, rho_g: object, g_cart: object) -> object:
    """``V_H(G) = 4πρ_val(G)/|G|²``（``G=0→0``）device 式（逐式镜像 ``potential.calc_vhartree``）。"""
    g2 = cupy.einsum("ij,ij->i", g_cart, g_cart)
    vh = cupy.zeros_like(rho_g)
    nonzero = g2 > 0.0
    vh[nonzero] = 4.0 * np.pi * rho_g[nonzero] / g2[nonzero]
    return vh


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
) -> tuple[NDArray[np.float64], object, object]:
    """``ρ_xc = ρ_val + ρ_core``（host 返回）＋ LDA-PZ ``(ε_xc, v_xc)`` device（同 ``_calc_xc_grids``）。"""
    core = (
        np.zeros(int(density.shape[0]), dtype=np.float64)
        if rho_core_grid is None
        else np.asarray(rho_core_grid, dtype=np.float64)
    )
    if core.shape != density.shape:
        raise ValueError(
            f"rho_core_grid 形状 {core.shape} 与价密度 {density.shape} 不符（须同为 (npt,) C-order 全网格）"
        )
    rho_total = density + core
    # GPU 恒等行序：push_rho_complex 写的 rho_complex 槽即价密度的复数加宽 ⇒ 取实部免再上传。
    xc_input = cupy.ascontiguousarray(workspace.array("rho_complex").real)
    if rho_core_grid is not None:
        xc_input = xc_input + cupy.asarray(core)
    exc_grid, vxc_grid = stress_gpu.calc_lda_pz(xc_input)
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
    """GPU 轨 ``calc_vh_vloc_vxc`` device 支（``lda_pz`` + ``nspin=1``；返回 CPU 同形 caller-owned 三元组）。

    前置与 CPU 同（``push_rho_complex`` + ``grid_to_g`` 已跑 ⇒ ``rho_g`` device 槽为当前 ρ(G)；
    ``g_cart``/``vloc_form_factor`` 属 forces 组、三势槽属 potential 组均已 allocate）。
    """
    owner = getattr(session, "_impl", session)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    g_cart = workspace.array("g_cart")
    vh = _vh_device(cupy, workspace.array("rho_g"), g_cart)
    vloc = _vloc_device(cupy, workspace, species_bag, species_index, positions, g_cart)
    rho_total, exc_grid, vxc_grid = _xc_device(cupy, workspace, density, rho_core_grid)
    workspace.array("vh_g")[...] = vh
    workspace.array("vloc_g")[...] = vloc
    workspace.array("vxc_grid")[...] = vxc_grid
    for name in ("vh_g", "vloc_g", "vxc_grid"):
        owner._refresh(name)
    _note_writes(owner, cupy, vh, vloc, vxc_grid)
    _record_vxc_meta(session, 1, spin_index, rho_core_grid=rho_core_grid, xc=xc)
    return rho_total, cupy.asnumpy(exc_grid), cupy.asnumpy(vxc_grid)
