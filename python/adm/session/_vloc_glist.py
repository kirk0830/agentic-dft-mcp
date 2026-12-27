"""显式 ``g_cart`` 列表的长程局域势纯函数 ``V_LR(G)``（U1 收尾；ADR-0087 增补 A2）。

**一句话**：为 AO 球格点「``V_tot(r_g) = V_SR^{real-space}(r_g) + V_LR^{G-list}(r_g)``」提供
不依赖 session ``vloc_g`` FFT 网格槽、不建三维网格的纯函数入口：

    V_LR(G) = Σ_κ V_loc,κ(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)

其中 ``V_loc,κ(G)`` 由既有 :func:`adm.scf.potential.calc_vloc`（逐物种 ``S_κ`` 筛原子后调用，
多物种异构逐项累加，**禁单物种 ``S_total`` 近似**）在显式 ``g_cart`` 上计算；
``S_κ(G) = Σ_{a∈κ} e^{−iG·τ_a}`` 取 :func:`adm.scf.potential.calc_structure_factor`；
``v̂_sr,κ(q) = 4π∫₀^{r_cut,κ} v_sr,κ(r)·sinc(qr)·r²dr`` 取既有 pybind
``adm._core.pw.calc_short_radial_fourier`` 对 ``v_sr_tables`` 重建的同一
``CubicSpline1D``（NOT_A_KNOT）求值；``1/Ω`` 显式相除（与 ``vloc_g`` 的 ``(1/Ω)∫``
系数口径一致，范围分离恒等式 ``V_SR(G)+V_LR(G)=V_loc(G)`` 由它闭合）。

**空间 / 布局 / 内积口径**：
- ``g_cart``：``(n_G, 3)`` float64，Cartesian 倒格矢（Bohr⁻¹），不含 ``2π``；
- ``positions``：``(natom, 3)`` float64，Cartesian 离子位置（Bohr）；
- ``species_of_atom``：``(natom,)`` int，逐原子物种号（0..nspecies−1）；
- ``upf_meta``：逐物种 UPF 解析袋序列，每项含 ``mesh.r`` / ``mesh.rab``（Bohr）、
  ``local``（``V_loc(r)``，Hartree）、``header.z_valence``；
- ``v_sr_tables``：``{"nodes": [逐物种一维 float64], "values": [逐物种一维 float64],
  "cutoff_radii": (nspecies,) float64}``（即 ``session.vloc_sr_radial_tables()`` 的形状；
  改 ``values`` 乘常数立即改变输出，显式数据面自检）；
- ``volume``：晶胞体积（Bohr³，有限正数）；
- 返回 ``(n_G,)`` complex128 系数 ``V_LR(G)``（Hartree，物理 ``(1/Ω)∫V(r)e^{−iG·r}d³r``
  约定）；点值用 :func:`adm.scf.g_series.eval_g_field_on_points` 取
  ``prefactor=1.0``：``Re Σ_G V_LR(G)·exp(+iG·r)``（无暗乘 ``Ω`` / ``npt``）。

**G=0 处理**：``calc_vloc`` 在 ``G=0`` 返回有限 ``S_κ(0)·(4π/Ω)∫[r²V_loc+Zr]dr``；
``v̂_sr,κ(0) = 4π∫v_sr,κ(r)·r²dr``（``sinc(0)=1``）。两者相减后 ``V_LR(0)`` 有限，
与 ``init_vloc_lr_g`` 驻留表同口径。

本函数无 session / 通信 / 驻留槽依赖；``n_G`` 去重后按唯一 ``|G|`` 求积，单次 ``O(n_G·natom)``。
"""

from __future__ import annotations

import numpy as np

from adm.scf.potential import calc_structure_factor, calc_vloc

__all__ = ["calc_vloc_lr_on_g_list"]


def calc_vloc_lr_on_g_list(
    g_cart: object,
    positions: object,
    species_of_atom: object,
    upf_meta: object,
    v_sr_tables: dict[str, object],
    volume: float,
) -> np.ndarray:
    """显式 ``g_cart`` 列表计算 ``V_LR(G)``（纯函数，零 session / 零三维 FFT 槽）。

    Args
        g_cart: ``(n_G, 3)`` Cartesian 倒格矢（Bohr⁻¹，无 ``2π``）。
        positions: ``(natom, 3)`` Cartesian 离子位置（Bohr）。
        species_of_atom: ``(natom,)`` 逐原子物种号。
        upf_meta: 逐物种 UPF 袋序列（``mesh.r`` / ``mesh.rab`` / ``local`` / ``header.z_valence``）。
        v_sr_tables: 逐物种 ``v_sr`` 径向节点/值/截断表（同 ``session.vloc_sr_radial_tables()``）。
        volume: 晶胞体积（Bohr³，显式正标量）。

    Returns
        ``(n_G,)`` complex128 的 ``V_LR(G)``（Hartree；含 G=0 有限分量）。

    Raises
        ValueError: 形状/物种数/体积非法；未就绪输入返回可恢复错误，不崩进程。
    """
    from adm import _core  # noqa: PLC0415（adm._core 提供统一径向 FT 核与 CubicSpline1D）

    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not np.all(np.isfinite(vectors)):
        raise ValueError(f"g_cart 须为有限 (n_G, 3) float64 数组，收到形状 {vectors.shape}")
    coords = np.asarray(positions, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"positions 须为有限 (natom, 3) float64 数组，收到形状 {coords.shape}")
    labels = np.asarray(species_of_atom, dtype=np.int64).reshape(-1)
    if labels.size != coords.shape[0]:
        raise ValueError(f"species_of_atom 长 {labels.size} != 原子数 {coords.shape[0]}")
    cell_volume = float(volume)
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(f"volume 须为有限正数（Bohr³），收到 {volume!r}")
    bags = list(upf_meta)
    nspecies = len(bags)
    nodes_list = list(v_sr_tables["nodes"])
    values_list = list(v_sr_tables["values"])
    cutoffs = np.asarray(v_sr_tables["cutoff_radii"], dtype=np.float64).reshape(-1)
    if nspecies < 1 or len(nodes_list) != nspecies or len(values_list) != nspecies or (
        cutoffs.size != nspecies
    ):
        raise ValueError("upf_meta / v_sr_tables 的逐物种项数须一致且至少为 1")
    if np.any(labels < 0) or np.any(labels >= nspecies):
        raise ValueError("species_of_atom 含越界物种号")
    if not np.all(np.isfinite(cutoffs)) or np.any(cutoffs <= 0.0):
        raise ValueError("v_sr_tables.cutoff_radii 须全为有限正数")

    g_norm = np.linalg.norm(vectors, axis=1)
    q_unique = np.unique(g_norm)
    q_index = np.searchsorted(q_unique, g_norm)
    total = int(vectors.shape[0])
    result = np.zeros(total, dtype=np.complex128)
    for kappa, bag in enumerate(bags):
        atoms = np.flatnonzero(labels == kappa)
        if atoms.size == 0:
            continue
        structure = calc_structure_factor(vectors, coords[atoms])
        mesh_r = np.asarray(bag["mesh"]["r"], dtype=np.float64).reshape(-1)
        mesh_rab = np.asarray(bag["mesh"]["rab"], dtype=np.float64).reshape(-1)
        local = np.asarray(bag["local"], dtype=np.float64).reshape(-1)
        valence = float(bag["header"]["z_valence"])
        result += calc_vloc(vectors, structure, mesh_r, mesh_rab, local, cell_volume, valence)
        nodes = np.ascontiguousarray(nodes_list[kappa], dtype=np.float64).reshape(-1)
        values = np.ascontiguousarray(values_list[kappa], dtype=np.float64).reshape(-1)
        spline = _core.spline.CubicSpline1D(nodes, values, "not_a_knot")
        vhat = np.asarray(
            _core.pw.calc_short_radial_fourier(
                spline, nodes, float(cutoffs[kappa]), q_unique
            ),
            dtype=np.float64,
        )
        result -= structure * (vhat[q_index] / cell_volume)
    return result
