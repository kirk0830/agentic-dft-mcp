"""GPU 轨自洽盒应力 device 链（ADR-0085 D5，W5 三轨同核）。

全 device 组装（**零大数组 D2H**，只回三个长度 6 的 float64 Voigt 数组）：

- ``S_sr_box``：``(1/Ω²) Σ_n f_n Σ_p w_p |ψ_box[n,p]|² · J_p[g_p, u_p]``（均匀盒点；
  ``J_p`` 为外积 Voigt 6 半格组合，``u_p = box_points[p] − positions[box(p)]``）；
- ``S_kb_box``：``A = flat[flat_index]`` → ``dA = D A`` → 6 个 Voigt 方向 ∇β·Y 投影
  （``u[n,c,c6] = Σ_p w_p β′_c(row,p)·ψ[n,p]·J_voigt(u_p)``，6 次 ``integrate_boxes``）→
  ``(2/Ω²) Re Σ_n f_n Σ_c conj(dA) u`` ＋ KB 对角体积项 ``Re Σ_n f_n A† D A / Ω²``（加 0/1/2）；
- ``S_lr``：逐物种 ``dṼ_lr/dG² = dṽ_loc/dG² − (dv̂_sr/dG²)/Ω``（GPU 径向 SBT / 样条面板导数，
  复用 ``_gpu/box_vloc_act`` 求积面板与 ``pwproj_gpu`` 球 Bessel 底座）→ G 空间通量收缩 ＋
  ``−δ·E_lr/Ω`` 对角项（与 ``calc_stress_local`` 同一口径）。

与 threads/server C++ ``calc_box_stress_parts`` 同带权口径（调用方传 ``f_eff``），零借场。
"""

from __future__ import annotations

import math

import numpy as np

from adm.scf.hamiltonian_gpu import apply_kb_d_blocks_device
from adm.scf.pwproj_gpu import calc_radial_bessel_transform, calc_spherical_bessel
from adm.scf.stress_analytic import COULOMB_FACTOR

from .box_force import _psi_argument, _uniform_gradient_blocks
from .box_kb_act import _coupling_device
from .box_quadrature import (
    integrate_boxes,
    spherical_blocks,
    spherical_gradient_blocks,
    uniform_blocks,
    upload_points,
)
from .box_spline import evaluate_spline
from .box_vloc_act import (
    _SINC_ENTRIES,
    _psi_boxes_device,
    _psi_field_device,
    _radial_fourier,
    _short_quadrature,
    _unique_momenta,
)

__all__ = ["box_stress_device"]

_FOUR_PI = 4.0 * math.pi


def _voigt_pairs(grad_row, offset):
    """单点（或逐行广播）Voigt 6 外积：``J = [g0u0, g1u1, g2u2, (g1u2+g2u1)/2, ...]``。"""
    g0, g1, g2 = grad_row
    u0, u1, u2 = offset
    return (
        g0 * u0,
        g1 * u1,
        g2 * u2,
        0.5 * (g1 * u2 + g2 * u1),
        0.5 * (g0 * u2 + g2 * u0),
        0.5 * (g0 * u1 + g1 * u0),
    )


def _short_stress_device(cupy, workspace, boxes, psi_boxes, weights_d, volume):
    """S_sr device：点集 ``w_p·|ψ|²`` 加权 × 梯度×相对偏移外积 Voigt 6（归一 1/Ω²）。"""
    natom = int(workspace.natom)
    counts = [int(entry) for entry in boxes["grid_npt"]]
    if len(counts) != natom:
        raise RuntimeError("盒应力要求一盒一原子（nbox == natom）")
    grad = workspace.array("box_short_gradient")
    weights_grid = workspace.array("box_grid_weights")
    points = workspace.array("box_points")
    positions = workspace.array("positions")
    total_points = int(points.shape[0])
    if int(grad.shape[0]) != total_points or int(weights_grid.size) != total_points:
        raise RuntimeError("v_sr 梯度表/权重长与盒点数不符（须重跑 init_box_cache）")
    if int(psi_boxes.shape[1]) != total_points:
        raise RuntimeError("ψ 均匀盒点列数与盒点数不符")
    density = cupy.dot(weights_d, cupy.abs(psi_boxes) ** 2)  # (total_points,)
    factor = (weights_grid / (float(volume) ** 2)) * density
    box_of_point = np.repeat(np.arange(natom, dtype=np.int64), np.asarray(counts, dtype=np.int64))
    shifts = positions[cupy.asarray(box_of_point)]  # (total_points, 3)
    offsets = (points - shifts).T  # (3, total_points)
    grad_t = grad.T  # (3, total_points)
    voigt = _voigt_pairs(grad_t, offsets)
    return cupy.stack([cupy.sum(factor * component) for component in voigt])


def _kb_offsets_per_box(cupy, workspace, descriptor, boxes, kb_spherical, box_species):
    """KB 逐盒点的相对偏移 ``u_p``（``(3, npt_b)``；与 ``S2`` 相对位移自变量同源）。"""
    positions = workspace.array("positions")
    result = []
    if kb_spherical:
        points = workspace.array("box_spherical_points")
        anchor = cupy.asarray(
            np.asarray(boxes["box_anchor_centers"], dtype=np.float64).reshape(-1, 3)
        )
        offsets = [int(value) for value in descriptor["spherical_offsets"]]
        counts = [int(value) for value in descriptor["spherical_point_counts"]]
        for box, kappa in enumerate(box_species):
            npt = counts[kappa]
            if npt == 0:
                result.append(None)
                continue
            first = offsets[kappa]
            shift = positions[box] - anchor[box]
            result.append((points[first:first + npt] - shift).T)
        return result
    points = workspace.array("box_points")
    counts = [int(entry) for entry in boxes["grid_npt"]]
    starts = np.zeros(len(counts), dtype=np.int64)
    if counts:
        starts[1:] = np.cumsum(np.asarray(counts[:-1], dtype=np.int64))
    for box, npt in enumerate(counts):
        if npt == 0:
            result.append(None)
            continue
        first = int(starts[box])
        result.append((points[first:first + npt] - positions[box]).T)
    return result


def _kb_stress_device(
    cupy, workspace, descriptor, boxes, kb_spherical, psi_points, weights_d, volume
):
    """S_kb device：D A 与 6 个 Voigt 方向 ∇β·Y 导数投影收缩 ＋ KB 对角体积项。"""
    natom = int(workspace.natom)
    box_species = [int(value) for value in descriptor["box_species"]]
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
        return cupy.zeros(6, dtype=cupy.float64)
    blocks, offsets = _coupling_device(workspace)
    d_a = apply_kb_d_blocks_device(cupy, bra, blocks, offsets, rank=kb_rank)
    npts = [int(weight.size) for weight in weight_blocks]
    u_boxes = _kb_offsets_per_box(cupy, workspace, descriptor, boxes, kb_spherical, box_species)
    parts = []
    for component in range(6):
        voigt_blocks = []
        for box in range(len(rows)):
            rows_b, npt_b = rows[box], npts[box]
            if rows_b == 0 or npt_b == 0 or u_boxes[box] is None:
                voigt_blocks.append(cupy.zeros((rows_b, npt_b), dtype=cupy.float64))
                continue
            grad = gradient_blocks[box].reshape(rows_b, 3, npt_b)
            pairs = _voigt_pairs(
                (grad[:, 0, :], grad[:, 1, :], grad[:, 2, :]),
                (u_boxes[box][0][None, :], u_boxes[box][1][None, :], u_boxes[box][2][None, :]),
            )
            voigt_blocks.append(pairs[component])
        u_raw = integrate_boxes(workspace, psi_points, voigt_blocks, weight_blocks)
        parts.append(u_raw[:, index_dev])
    gradient_projection = cupy.stack(parts, axis=-1)  # (nband, kb_rank, 6)
    weighted_d = cupy.conj(d_a) * weights_d[:, None]
    contraction = cupy.real(cupy.einsum("nc,nck->k", weighted_d, gradient_projection))
    kb6 = (2.0 / (float(volume) ** 2)) * contraction
    quality = cupy.real(cupy.sum(weights_d[:, None] * cupy.conj(bra) * d_a))
    diagonal = quality / (float(volume) ** 2)
    kb6 = kb6 + diagonal * cupy.asarray([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    return kb6


def _radial_fourier_deriv(cupy, spline, nodes, cutoff_radius: float, momenta):
    """``∂v̂_sr(q)/∂|G|² = −(4π/(2q))∫v_sr(r)·r³·j₁(qr)dr``（同 C++ ``radial_fourier_derivative``）。"""
    points, weights = _short_quadrature(cupy, nodes, cutoff_radius)
    values = evaluate_spline(cupy, spline, nodes, points)[0]
    weighted = values * weights * points * points * points
    output = cupy.zeros(int(momenta.size), dtype=cupy.float64)
    chunk = max(1, _SINC_ENTRIES // max(int(points.size), 1))
    for start in range(0, int(momenta.size), chunk):
        stop = min(start + chunk, int(momenta.size))
        momentum = momenta[start:stop]
        argument = momentum[:, None] * points[None, :]
        total = calc_spherical_bessel(1, argument) @ weighted
        safe = cupy.where(momentum > 0.0, momentum, 1.0)
        output[start:stop] = cupy.where(momentum > 0.0, -0.5 * _FOUR_PI * total / safe, 0.0)
    return output


def _local_derivative_device(cupy, nodes, radial_weights, local_radial, g_squared, volume, charge):
    """``dṽ_loc/dG²``（device；同 C++ ``calc_vloc_derivative``：4π/Ω·[type3 + coulomb]）。"""
    from cupyx.scipy.special import erf  # noqa: PLC0415（device 亲和的 erf，免径向表 D2H）

    nodes = nodes.reshape(-1)
    radial_weights = radial_weights.reshape(-1)
    local_radial = local_radial.reshape(-1)
    short_range = nodes * local_radial + charge * erf(nodes)
    integrand = short_range * nodes * nodes * radial_weights
    g_norm = cupy.sqrt(g_squared)
    nonzero = g_squared > 0.0
    safe_norm = cupy.where(nonzero, g_norm, 1.0)
    safe_sq = cupy.where(nonzero, g_squared, 1.0)
    transform = calc_radial_bessel_transform(integrand, nodes, 1, g_norm)
    type3 = cupy.where(nonzero, -0.5 * transform / safe_norm, 0.0)
    coulomb = (
        charge * cupy.exp(-0.25 * g_squared) * (0.25 * g_squared + 1.0) / (safe_sq * safe_sq)
    )
    prefactor = COULOMB_FACTOR / float(volume)
    return cupy.where(nonzero, prefactor * (type3 + coulomb), 0.0)


def _lr_stress_device(owner, workspace, boxes, volume):
    """S_lr device：逐物种 ``dṼ_lr/dG²`` 通量收缩 ＋ ``−δ·E_lr/Ω`` 对角项。"""
    workspace.require("setup", "eigensolve", "kb", "forces", "pwproj", "boxes")
    cupy = workspace.cupy
    staging = workspace.require_stress()
    g_cart = staging.g_cart
    g_squared = staging.g_squared
    rho = workspace.array("rho_g")
    unique, inverse = _unique_momenta(cupy, g_cart)
    cutoff_by_species = np.asarray(boxes["rc_by_species"], dtype=np.float64).reshape(-1)
    nspecies = int(workspace.nspecies)
    flux = cupy.zeros(6, dtype=cupy.float64)
    diagonal = cupy.zeros((), dtype=cupy.float64)
    for kappa in range(nspecies):
        nodes = workspace.array("pwproj_grid_radius", kappa).reshape(-1)
        short_nodes = workspace.array("box_short_nodes", kappa).reshape(-1)
        radial_weights = workspace.array("pwproj_grid_weights", kappa).reshape(-1)
        spline = workspace.array("box_short_spline", kappa)
        local_radial = staging.slot("local_radial", kappa)
        structure = staging.slot("structure_factor", kappa)
        valence = staging.slot("valence_charge", kappa).reshape(-1)[0]
        vloc = workspace.array("vloc_form_factor", kappa)
        short_range_radius = float(cutoff_by_species[kappa])
        radial_fourier = _radial_fourier(cupy, spline, short_nodes, short_range_radius, unique)
        radial_deriv = _radial_fourier_deriv(cupy, spline, short_nodes, short_range_radius, unique)
        local_deriv = _local_derivative_device(
            cupy, nodes, radial_weights, local_radial, g_squared, volume, valence
        )
        long_deriv = local_deriv - radial_deriv[inverse] / float(volume)
        long_form = vloc - radial_fourier[inverse] / float(volume)
        energy_long = float(volume) * cupy.real(cupy.sum(cupy.conj(rho) * structure * long_form))
        overlap = cupy.real(cupy.conj(rho) * structure)
        weights_flux = -2.0 * long_deriv * overlap
        g_x, g_y, g_z = g_cart[:, 0], g_cart[:, 1], g_cart[:, 2]
        flux = flux + cupy.stack([
            cupy.sum(weights_flux * g_x * g_x),
            cupy.sum(weights_flux * g_y * g_y),
            cupy.sum(weights_flux * g_z * g_z),
            cupy.sum(weights_flux * g_y * g_z),
            cupy.sum(weights_flux * g_x * g_z),
            cupy.sum(weights_flux * g_x * g_y),
        ])
        diagonal = diagonal + energy_long / float(volume)
    flux = flux - diagonal * cupy.asarray([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    return flux


def box_stress_device(
    session, owner, kb_spherical: bool, layout: dict, weights, psi=None
):
    """GPU 轨自洽盒应力入口：返回 ``[S_sr_box, S_kb_box, S_lr]`` 三个 Voigt 6 host 数组。

    ``psi``（可选）为波函数**显式 host 矩阵** ``(count, ng)``（``nspin=2`` 时是两通道行块拼接）；
    缺省 ``None`` 读驻留 ``wfc(0)`` 前缀（``nspin=1`` 路径逐字不变）。
    """
    del layout  # GPU 轨恒等行序：KB 行映射由 descriptor 直读
    from .._box_cache import require_box_cache
    from .._boxes import require_boxes

    boxes = require_boxes(session)
    descriptor = require_box_cache(session)
    workspace = owner._open_workspace()
    workspace.require("setup", "eigensolve", "kb", "forces", "potential", "pwproj", "boxes")
    cupy = workspace.cupy
    volume = float(owner._layout.volume)
    weights = np.ascontiguousarray(np.asarray(weights, dtype=np.float64).reshape(-1))
    count = int(weights.size)
    natom = int(workspace.natom)
    if int(descriptor["nbox"]) != natom:
        raise RuntimeError("盒应力要求一盒一原子（nbox == natom）")
    short6 = cupy.zeros(6, dtype=cupy.float64)
    kb6 = cupy.zeros(6, dtype=cupy.float64)
    if count > 0:
        weights_d = cupy.asarray(weights, dtype=cupy.float64)
        psi_dev = _psi_argument(cupy, workspace, count, psi)
        field = _psi_field_device(owner, workspace, 0, psi_dev, descriptor)
        psi_boxes = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
        short6 = _short_stress_device(cupy, workspace, boxes, psi_boxes, weights_d, volume)
        shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
        if kb_spherical:
            psi_kb = upload_points(workspace, field, shape)
            if not bool(psi_kb.shape[1] > 0):
                raise RuntimeError("球格点未 setup ⇒ box_spherical 档不可用")
        else:
            psi_kb = psi_boxes
        kb6 = _kb_stress_device(
            cupy, workspace, descriptor, boxes, bool(kb_spherical), psi_kb, weights_d, volume
        )
    lr6 = _lr_stress_device(owner, workspace, boxes, volume)
    return [
        np.asarray(cupy.asnumpy(short6), dtype=np.float64),
        np.asarray(cupy.asnumpy(kb6), dtype=np.float64),
        np.asarray(cupy.asnumpy(lr6), dtype=np.float64),
    ]
