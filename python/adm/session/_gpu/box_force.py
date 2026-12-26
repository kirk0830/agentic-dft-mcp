"""GPU 轨自洽盒力 device 链（ADR-0085 D4，W4-2）。

全 device 组装（**零大数组 D2H**）：ψ 系数 → cuFFT 实空间场（``_psi_field_device``）→ 均匀盒点
/球格点取值（``_psi_boxes_device`` / ``upload_points``）→ 与 threads/server 同一代数：

- ``F_sr``：``(1/Ω) Σ_n f_n Σ_{p∈box(a)} w_p · ∇v_sr[p,α] · |ψ[n,p]|²``（``box_grid_weights``
  × ``box_short_gradient`` device 槽）；
- ``F_kb``：``A = flat[flat_index]``（G7 ``integrate_boxes``）→ ``dA = D A``（
  ``apply_kb_d_blocks_device``）→ 三段 ∇β·Y device 梯度块（uniform 新槽
  ``box_beta_y_uniform_gradient`` / 球 ``box_beta_y_gradient``）求 ``u_raw = ∫∇β·Y ψ`` →
  ``u = −u_raw = ∂A/∂R`` → ``−(2/Ω) Re Σ_n f_n Σ_c conj((dA)_{n,c}) u_{n,c,α}``；
- ``F_lr``：逐物种 ``Ṽ_lr,κ = vloc_form_factor_κ − v̂_sr,κ(|G|)/Ω``（复用 ``_radial_fourier`` /
  ``_unique_momenta``）→ ``forces_gpu.calc_form_factor_force``（device 核）；
- ``F_ewald``：canonical GPU 同款小表参考 ``adm.scf.forces.calc_force_ewald``。

唯一显式 D2H 是最终 ``(natom,3)`` 小数组（以及 LR 逐物种 (natom_κ,3) 小量）；梯度表/ψ 盒点/
耦合块全在 device 槽消费。与 threads/server 同带权口径（调用方传 ``f_eff``），零借场。
"""

from __future__ import annotations

import math

import numpy as np

from adm.scf.ewald import _select_alpha
from adm.scf.forces import calc_force_ewald
from adm.scf.forces_gpu import calc_form_factor_force
from adm.scf.hamiltonian_gpu import apply_kb_d_blocks_device

from .box_kb_act import _coupling_device
from .box_quadrature import (
    integrate_boxes,
    spherical_blocks,
    spherical_gradient_blocks,
    uniform_blocks,
    upload_points,
)
from .box_vloc_act import (
    _psi_boxes_device,
    _psi_field_device,
    _radial_fourier,
    _species_atom_groups,
    _unique_momenta,
)

__all__ = ["box_forces_device"]


def _uniform_gradient_blocks(workspace, descriptor: dict, point_counts):
    """``box_uniform`` ∇β·Y 梯度表 device 块视图（逐盒 ``(3·rows_b, npt_b)``；盒 b 块起点 =
    ``3·beta_y_uniform_offsets[b]``；与 ``uniform_blocks`` 同切分）。"""
    table = workspace.array("box_beta_y_uniform_gradient")
    rows = [int(entry) for entry in descriptor["beta_y_uniform_rows"]]
    offsets = [int(entry) for entry in descriptor["beta_y_uniform_offsets"]]
    counts = [int(entry) for entry in point_counts]
    total = sum(rows[box] * counts[box] for box in range(len(rows)))
    if int(table.size) != 3 * total:
        raise RuntimeError(f"uniform β·Y 梯度表长 {int(table.size)} != 3·{total}（缓存表不完整）")
    return [
        table[3 * offsets[box]:3 * offsets[box] + 3 * rows[box] * counts[box]].reshape(
            3 * rows[box], counts[box]
        )
        for box in range(len(rows))
    ]


def _atom_of_column(rows, flat_index: np.ndarray, natom: int) -> np.ndarray:
    """KB 列 → 所属原子（盒号）小索引表（盒行基址 = ``cumsum(rows)``，与 ``assemble_bra``
    行空间及 C++ 侧同一规则；越界显式报错）。"""
    row_bases = np.zeros(len(rows) + 1, dtype=np.int64)
    row_bases[1:] = np.cumsum(np.asarray(rows, dtype=np.int64))
    total_rows = int(row_bases[-1])
    if flat_index.size and (int(flat_index.min()) < 0 or int(flat_index.max()) >= total_rows):
        raise RuntimeError("kb_flat_index 指向的行下标超出逐盒 β·Y 行表总行数")
    atoms = (np.searchsorted(row_bases, flat_index, side="right") - 1).astype(np.int64)
    if atoms.size and (int(atoms.min()) < 0 or int(atoms.max()) >= natom):
        raise RuntimeError("kb_flat_index 指向的盒号超出原子数")
    return atoms


def _short_force_device(cupy, workspace, descriptor, boxes, psi_boxes, weights_d, volume):
    """F_sr device：``(1/Ω) Σ_n f_n Σ_p w_p ∇v_sr[p,α] |ψ[n,p]|²``（均匀盒点）。"""
    del descriptor
    natom = int(workspace.natom)
    counts = [int(entry) for entry in boxes["grid_npt"]]
    if len(counts) != natom:
        raise RuntimeError("盒力要求一盒一原子（nbox == natom）")
    grad = workspace.array("box_short_gradient")
    weights_grid = workspace.array("box_grid_weights")
    total_points = int(grad.shape[0])
    if int(psi_boxes.shape[1]) != total_points or int(weights_grid.size) != total_points:
        raise RuntimeError("v_sr 梯度表/权重长与盒点数不符（须重跑 init_box_cache）")
    density = cupy.dot(weights_d, cupy.abs(psi_boxes) ** 2)  # (total_points,)
    contrib = ((weights_grid / float(volume)) * density)[:, None] * grad
    force = cupy.zeros((natom, 3), dtype=cupy.float64)
    offset = 0
    for box, count in enumerate(counts):
        if count:
            force[box] = cupy.sum(contrib[offset:offset + count], axis=0)
        offset += count
    return force


def _kb_force_device(cupy, workspace, descriptor, boxes, kb_spherical, psi_points,
                     weights_d, volume):
    """F_kb device：``−(2/Ω) Re Σ_n f_n Σ_c conj((D A)_{n,c}) u_{n,c,α}``（``u = ∂A/∂R``）。"""
    natom = int(workspace.natom)
    suffix = "spherical" if kb_spherical else "uniform"
    rows = [int(entry) for entry in descriptor[f"beta_y_{suffix}_rows"]]
    if kb_spherical:
        f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
        gradient_blocks = spherical_gradient_blocks(workspace, descriptor)
    else:
        counts = [int(entry) for entry in boxes["grid_npt"]]
        f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
        gradient_blocks = _uniform_gradient_blocks(workspace, descriptor, counts)
    flat = integrate_boxes(workspace, psi_points, f_blocks, weight_blocks)
    index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    index_dev = cupy.asarray(index)
    bra = flat[:, index_dev]
    kb_rank = int(bra.shape[1])
    if kb_rank == 0:
        return cupy.zeros((natom, 3), dtype=cupy.float64)
    blocks, offsets = _coupling_device(workspace)
    d_a = apply_kb_d_blocks_device(cupy, bra, blocks, offsets, rank=kb_rank)
    parts = []
    for component in range(3):
        gf_blocks = [block[component::3, :] for block in gradient_blocks]
        u_flat = integrate_boxes(workspace, psi_points, gf_blocks, weight_blocks)
        parts.append(-u_flat[:, index_dev])  # ∂A/∂R = −∫∇β·Y ψ
    grad_bra = cupy.stack(parts, axis=-1)
    weighted_d_a = cupy.conj(d_a) * weights_d[:, None]
    contr = (-2.0 / float(volume)) * cupy.real(
        cupy.einsum("nc,nca->ca", weighted_d_a, grad_bra)
    )
    atom_of_column = _atom_of_column(rows, index, natom)
    force = cupy.zeros((natom, 3), dtype=cupy.float64)
    for atom in range(natom):
        mask = cupy.asarray(atom_of_column == atom)
        if bool(cupy.any(mask)):
            force[atom] = cupy.sum(contr[mask], axis=0)
    return force


def _lr_force_device(cupy, workspace, boxes, volume):
    """F_lr device：逐物种 Ṽ_lr,κ = vloc_form_factor_κ − v̂_sr,κ/Ω → form-factor 力核。"""
    cutoff_by_species = np.asarray(boxes["rc_by_species"], dtype=np.float64).reshape(-1)
    g_cart = workspace.array("g_cart")
    rho_g = workspace.array("rho_g")
    unique, inverse = _unique_momenta(cupy, g_cart)
    positions = workspace.array("positions")
    natom = int(workspace.natom)
    force = cupy.zeros((natom, 3), dtype=cupy.float64)
    for kappa, atoms in enumerate(_species_atom_groups(workspace)):
        if atoms.size == 0:
            continue
        nodes = workspace.array("pwproj_grid_radius", kappa)
        spline = workspace.array("box_short_spline", kappa)
        vhat = _radial_fourier(
            cupy, spline, nodes, float(cutoff_by_species[kappa]), unique
        ) / float(volume)
        form_factor = workspace.array("vloc_form_factor", kappa) - vhat[inverse]
        index_dev = cupy.asarray(atoms, dtype=cupy.int64)
        part = calc_form_factor_force(
            positions[index_dev], g_cart, rho_g, form_factor, float(volume)
        )
        force[index_dev] = cupy.asarray(part, dtype=cupy.float64)
    return force


def _ewald_force(workspace, owner, alpha: float):
    """F_ewald：canonical GPU 同款小表参考（alpha <= 0 哨兵 = 自动规则；正 alpha 须一致）。"""
    lattice = np.asarray(owner._layout.lattice, dtype=np.float64).reshape(3, 3)
    positions = np.asarray(owner._snapshot("positions"), dtype=np.float64)
    charges = np.asarray(owner._snapshot("charges"), dtype=np.float64).reshape(-1)
    cutoff_rho = float(workspace.cutoff_rho_hartree)
    expected = float(_select_alpha(float(charges.sum()), math.sqrt(2.0 * cutoff_rho)))
    if not (float(alpha) > 0.0):
        alpha = expected
    if not math.isclose(float(alpha), expected, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(
            f"alpha={alpha!r} 与 GPU 轨的 Ewald 分裂规则 {expected!r} 不符"
            "（按 _select_alpha(ΣZ, √(2·cutoff_rho_hartree)) 自动选取）"
        )
    return np.asarray(
        calc_force_ewald(lattice, positions, charges, cutoff_rho, float(alpha)),
        dtype=np.float64,
    )


def _psi_argument(cupy, workspace, count: int, psi):
    """显式通道拼接波函数（host ``(count, ng)``）或驻留 ``wfc(0)`` 前缀 → device 视图。

    ``psi`` 显式给出即上 device（调用方给的波函数本就 host 数组，无 D2H）；``None`` 回退读驻留
    ``wfc(0)`` 前 ``count`` 行（``nspin=1`` 与 canonical 拼接驻留约定逐字不变）。
    """
    if psi is None:
        return workspace.array("wfc", 0)[: int(count)]
    bands = cupy.asarray(np.ascontiguousarray(np.asarray(psi, dtype=np.complex128)))
    if bands.ndim != 2 or int(bands.shape[0]) != int(count):
        raise ValueError(
            f"显式 ψ 须为 ({int(count)}, ng) 的二维数组，收到 {tuple(bands.shape)}"
        )
    return bands


def box_forces_device(
    session, owner, kb_spherical: bool, layout: dict, weights, alpha: float, psi=None
):
    """GPU 轨自洽盒力入口：返回 ``(ForcesStatus.OK, force_host[natom,3])``（Ha/Bohr）。

    ``psi``（可选）为两通道/单通道波函数**显式 host 矩阵** ``(count, ng)``（``nspin=2`` 时由
    ``forces_dispatch`` 拼接两条通道行块）；缺省 ``None`` 读驻留 ``wfc(0)`` 前缀（``nspin=1``
    路径逐字不变）。
    """
    del layout  # GPU 轨恒等行序：KB 行映射由 descriptor 直读（同 kb_box_* device act）
    from adm import _core

    from .._box_cache import require_box_cache
    from .._boxes import require_boxes

    boxes = require_boxes(session)
    descriptor = require_box_cache(session)
    workspace = owner._open_workspace()
    workspace.require("setup", "eigensolve", "kb", "forces", "potential", "boxes")
    cupy = workspace.cupy
    volume = float(owner._layout.volume)
    weights = np.ascontiguousarray(np.asarray(weights, dtype=np.float64).reshape(-1))
    count = int(weights.size)
    natom = int(workspace.natom)
    if int(descriptor["nbox"]) != natom:
        raise RuntimeError("盒力要求一盒一原子（nbox == natom）")
    force = cupy.zeros((natom, 3), dtype=cupy.float64)
    if count > 0:
        weights_d = cupy.asarray(weights, dtype=cupy.float64)
        psi_dev = _psi_argument(cupy, workspace, count, psi)
        field = _psi_field_device(owner, workspace, 0, psi_dev, descriptor)
        psi_boxes = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
        force += _short_force_device(
            cupy, workspace, descriptor, boxes, psi_boxes, weights_d, volume
        )
        shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
        if kb_spherical:
            psi_kb = upload_points(workspace, field, shape)
            if not bool(psi_kb.shape[1] > 0):
                raise RuntimeError("球格点未 setup ⇒ box_spherical 档不可用")
        else:
            psi_kb = psi_boxes
        force += _kb_force_device(
            cupy, workspace, descriptor, boxes, bool(kb_spherical), psi_kb, weights_d, volume
        )
    force += _lr_force_device(cupy, workspace, boxes, volume)
    force += cupy.asarray(_ewald_force(workspace, owner, float(alpha)))
    host = cupy.asnumpy(force)  # 唯一 D2H：最终 (natom,3) 小数组
    return _core.binding.ForcesStatus.OK, np.asarray(host, dtype=np.float64).reshape(natom, 3)
