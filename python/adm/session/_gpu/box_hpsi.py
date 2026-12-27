"""GPU device-native 盒 ``H_box ψ`` 闭包（ADR-0085 D2/D7，wave-39/W2-C）。

公式与 W2-A C++ ``make_box_hpsi_applier`` 同源：
``H_box ψ = T_kin ψ + (V_lr + V_H + V_xc) ψ + H_sr_box ψ + H_kb_box ψ``。

- 组合局域势在工厂期一次装配 ``(vh_g + fft(vxc_grid)) + vloc_lr_g``（全网格 ``npt`` G 系数，与
  canonical ``calc_potential_grid``/``potential_grid`` 左结合序一致；``vxc_g`` 槽在 ``potential_grid``
  后已被覆写为全量总势 V(G) 故禁直接用，改从实空间 ``vxc_grid`` 现场 FFT 得纯 ``V_xc(G)``；全量
  ``vloc_g`` 换成已含 ``1/Ω`` 的驻留 ``vloc_lr_g``），
  内环交 canonical ``hpsi_potential``（实空间乘 ``V(r)``）作用；**绝不加全量 ``vloc_g``**。
- 短程与 KB 盒项分别复用 W1 device 内部函数 ``_vloc_sr_box_device`` 与 ``_kb_box_device``
  （后者共享 ``_kb_box_q_dagger_d_q`` 同一 ``Q†DQ`` 尾链，无 psinkr 副作用）。
- ``apply_h(psi_dev)`` 接受并返回 device complex128 ``(batch, ng_w)``，执行体零 D2H（无
  ``cupy.asnumpy`` / ``.get()`` / host numpy 组合）。闭包附 ``vram_bytes`` 属性报告工厂期分配的
  驻留显存字节数（``potential_box_g``；其余瞬态由 cupy 内存池跨调用复用，``B``/权重/KB 表均为
  既有驻留槽 device view 不重复计分配）。

本模块顶层不 ``import cupy``（保证非 CUDA 环境可安全 import ``GpuSession``）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.hamiltonian_gpu import hpsi_kinetic, hpsi_potential
from adm.scf.planewave_gpu import fft_grid_to_g

from .._box_cache import require_box_cache
from .._box_hpsi import prepare_box_operator, validate_strategy
from .._boxes import require_boxes
from .box_kb_act import _kb_box_device
from .box_vloc_act import _vloc_sr_box_device

__all__ = ["gpu_box_hpsi", "make_box_hpsi_device"]


def make_box_hpsi_device(session: object, ik: int, kb_strategy: str):
    """构造 device-native ``apply_h(psi_dev) -> cupy.ndarray (batch, ng_w)``（工厂准备只跑一次）。

    先跑共享守卫（Γ-only / ``use_nlcc`` / 球格点 / 盒几何 / S2 盒缓存 / ``vloc_lr_g`` 指纹），
    再一次性固定本轮组合局域势 ``V_lr + V_H + V_xc`` 与动能/行索引 device 驻留视图。
    返回闭包 ``apply_h``（附 ``vram_bytes: int`` 属性 = 工厂期新分配 device 缓冲字节数）。
    """
    owner = getattr(session, "_impl", session)
    key = int(ik)
    validate_strategy("box", kb_strategy, default_strategy="box")
    kb_spherical, _layout = prepare_box_operator(owner, key, kb_strategy)
    descriptor = require_box_cache(owner)
    boxes = require_boxes(owner)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
    kinetic = workspace.array("kinetic", key)
    sphere_index = workspace.array("sphere_index", key)
    # 与 canonical calc_potential_grid 的 (vh + fft(vxc_grid)) + vloc 同序，只换 vloc_lr_g。
    # 注意 vxc_g 槽在 potential_grid() 后已被原位覆写为总势 V(G)，必须从 vxc_grid 重取纯 vxc FFT。
    vxc_g_pure = fft_grid_to_g(
        cupy.asarray(workspace.array("vxc_grid"), dtype=cupy.complex128), grid_shape
    )
    potential_box_g = (workspace.array("vh_g") + vxc_g_pure) + workspace.array("vloc_lr_g")
    del vxc_g_pure
    vram_bytes = int(potential_box_g.nbytes)
    ik_value = int(key)

    def apply_h(psi_dev):
        batch = cupy.asarray(psi_dev, dtype=cupy.complex128)
        if batch.ndim == 1:
            batch = batch[None, :]
        applied = hpsi_kinetic(batch, kinetic) + hpsi_potential(
            batch, potential_box_g, sphere_index, grid_shape
        )
        applied = applied + _vloc_sr_box_device(
            owner, workspace, ik_value, batch, descriptor, boxes
        )
        applied = applied + _kb_box_device(
            owner, workspace, ik_value, batch, kb_spherical, descriptor, boxes
        )
        return applied

    apply_h.vram_bytes = vram_bytes  # type: ignore[attr-defined]
    return apply_h


def gpu_box_hpsi(
    session: object,
    ik: int,
    psi: object,
    result: object,
    kb_strategy: str,
) -> None:
    """GPU ``hpsi(strategy='box')`` 薄委托：与 canonical 相同的驻留槽/显式 ``result`` 契约。"""
    apply_h = make_box_hpsi_device(session, int(ik), kb_strategy)
    owner = getattr(session, "_impl", session)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    key = int(ik)
    coefficients = (
        workspace.array("wfc", key)
        if psi is None
        else cupy.asarray(psi, dtype=cupy.complex128)
    )
    applied = apply_h(coefficients)
    if result is None:
        workspace.array("hpsi_apply", key)[...] = applied
        owner._refresh("hpsi_apply", key)
        return
    np.copyto(np.asarray(result), cupy.asnumpy(applied))
