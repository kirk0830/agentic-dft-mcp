"""AO-P03 点集回积/密度求值的活动点过滤与内存回归硬门（独立暴力参考）。"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np

from adm.ao.neighbors import build_image_offsets
from adm.ao.point_quadrature import (
    eval_ao_basis_on_points,
    eval_ao_density_on_points,
    integrate_field_matrix_blocks,
)
from .conftest import gaussian_basis


def _image_phi(bases, mapping, positions, points, cell, shifts):
    """逐镜像调用公开 ``eval_ao_basis_on_points``，不触碰被测内部缓存路径。"""
    images = {}
    for shift in shifts:
        cart = np.asarray(shift, dtype=np.float64) @ cell
        images[shift] = eval_ao_basis_on_points(bases, mapping, positions, points - cart)
    return images


def _required_shifts(positions, points, cell, rcut, extra_offsets):
    max_radius = max(
        float(np.linalg.norm(points - position, axis=1).max()) for position in positions
    )
    extra = max(
        (float(np.linalg.norm(np.asarray(offset, dtype=np.float64) @ cell)) for offset in extra_offsets),
        default=0.0,
    )
    return [
        tuple(int(v) for v in shift)
        for shift in build_image_offsets(cell, max_radius + rcut + extra)
    ]


def test_point_quadrature_matches_brute_force_random_cells(tmp_path):
    """非正交晶格/非中心对称位置/复场/稀疏块/厄米档：与独立暴力直算差 <1e-12。"""
    rng = np.random.default_rng(20261228)
    cell = np.array([[13.0, 1.2, -0.7], [0.9, 12.0, 1.1], [-0.5, 0.8, 14.0]])
    positions = np.array([[1.3, 2.7, 3.1], [8.4, 6.9, 5.2]])
    basis_a = gaussian_basis(tmp_path / "basis-a.npz", [0, 0, 1, 1, 2], rcut=5.0, alpha=0.6)
    basis_b = gaussian_basis(tmp_path / "basis-b.npz", [0, 1, 2], rcut=4.5, alpha=0.8)
    bases = [basis_a, basis_b]
    mapping = np.array([0, 1])
    offsets_R = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, -1], [1, -1, 0], [-1, 1, 1]],
        dtype=np.int64,
    )
    offset_tuples = [tuple(int(v) for v in row) for row in offsets_R]
    keys = [
        (atom_i, atom_j, offset)
        for offset in offset_tuples
        for atom_i in range(2)
        for atom_j in range(2)
        if (atom_i + atom_j + sum(abs(v) for v in offset)) % 2 == 0
    ]
    points = rng.uniform(-2.0, 16.0, size=(180, 3))
    weights = rng.uniform(0.01, 0.3, size=points.shape[0])
    field = rng.normal(size=points.shape[0]) + 0.4j * rng.normal(size=points.shape[0])
    weighted = weights * field
    shifts = _required_shifts(positions, points, cell, 5.0, offset_tuples)
    images = _image_phi(bases, mapping, positions, points, cell, shifts)
    slices = [(0, 13), (13, 22)]

    def brute_block(atom_i, atom_j, offset):
        sl_i, sl_j = slices[atom_i], slices[atom_j]
        total = np.zeros((sl_i[1] - sl_i[0], sl_j[1] - sl_j[0]), dtype=np.complex128)
        for shift in shifts:
            ket_shift = tuple(shift[axis] + offset[axis] for axis in range(3))
            if ket_shift not in images:
                continue
            phi_i = images[shift][0][:, sl_i[0] : sl_i[1]]
            phi_j = images[ket_shift][0][:, sl_j[0] : sl_j[1]]
            total += (phi_i.conj() * weighted[:, None]).T @ phi_j
        return total

    for hermitian_pair in (False, True):
        expected = {key: brute_block(*key) for key in keys}
        if hermitian_pair and np.isrealobj(field) and np.isrealobj(weights):
            for key in list(expected):
                partner = (key[1], key[0], tuple(-v for v in key[2]))
                if partner not in expected:
                    expected[partner] = brute_block(*partner)
                averaged = 0.5 * (expected[key] + expected[partner].conj().T)
                expected[key], expected[partner] = averaged, averaged.conj().T
        actual = integrate_field_matrix_blocks(
            field,
            weights,
            bases,
            mapping,
            positions,
            cell,
            offsets_R=offsets_R,
            block_keys=keys,
            points=points,
            hermitian_pair=hermitian_pair,
        )
        assert set(actual) == set(expected)
        max_error = max(float(np.max(np.abs(actual[key] - expected[key]))) for key in expected)
        print(f"brute_matrix_max_error={max_error:.3e} hermitian_pair={hermitian_pair}")
        assert max_error < 1e-12

    # 密度与解析梯度的独立暴力参考
    d_blocks = {}
    for key in keys[:10]:
        shape = (slices[key[0]][1] - slices[key[0]][0], slices[key[1]][1] - slices[key[1]][0])
        raw = rng.normal(size=shape) + 0.2j * rng.normal(size=shape)
        d_blocks[key] = raw
    density, grad_density = eval_ao_density_on_points(
        d_blocks, bases, mapping, positions, points, cell
    )
    ref_density = np.zeros(points.shape[0], dtype=np.float64)
    ref_grad = np.zeros((points.shape[0], 3), dtype=np.float64)
    for shift in shifts:
        phi_i, dphi_i = images[shift]
        for (atom_i, atom_j, offset), block in d_blocks.items():
            ket_shift = tuple(shift[axis] + offset[axis] for axis in range(3))
            if ket_shift not in images:
                continue
            phi_j, dphi_j = images[ket_shift]
            sl_i, sl_j = slices[atom_i], slices[atom_j]
            phi_i_sub = phi_i[:, sl_i[0] : sl_i[1]]
            phi_j_sub = phi_j[:, sl_j[0] : sl_j[1]]
            prod = phi_i_sub @ block
            ref_density += np.einsum("gb,gb->g", prod, phi_j_sub).real
            grad_prod = np.matmul(dphi_i[:, sl_i[0] : sl_i[1], :].swapaxes(1, 2), block)
            ref_grad += np.einsum("gkb,gb->gk", grad_prod, phi_j_sub).real
            ref_grad += np.einsum("gb,gbk->gk", prod, dphi_j[:, sl_j[0] : sl_j[1], :]).real
    density_error = float(np.max(np.abs(density - ref_density)))
    grad_error = float(np.max(np.abs(grad_density - ref_grad)))
    print(f"brute_density_max_error={density_error:.3e} brute_grad_max_error={grad_error:.3e}")
    assert density_error < 1e-12
    assert grad_error < 1e-12


def test_bra_image_shifts_candidate_set_consistency(tmp_path):
    """向量化平移枚举与朴素半径上界枚举给出完全相同的候选镜像集合。"""
    cell = np.array([[12.0, 0.5, 0.0], [-0.4, 11.0, 0.8], [0.3, -0.2, 13.0]])
    positions = np.array([[1.5, 2.0, 3.5], [7.0, 8.0, 6.0]])
    basis = gaussian_basis(tmp_path / "basis-shifts.npz", [0, 1], rcut=5.0)
    rng = np.random.default_rng(77)
    points = np.vstack([rng.uniform(-3.0, 15.0, size=(80, 3)), positions[0] + cell[0]])
    from adm.ao.point_quadrature import _bra_image_shifts, _make_context

    context = _make_context([basis], np.array([0, 0]), positions, cell)
    actual = _bra_image_shifts(context, points, [])
    expected = set()
    for atom in range(2):
        radii = np.linalg.norm(points - positions[atom], axis=1)
        for shift in build_image_offsets(cell, float(radii.max()) + 5.0):
            displaced = np.linalg.norm(
                points - np.asarray(shift, dtype=np.float64) @ cell - positions[atom], axis=1
            )
            if displaced.min() < 5.0:
                expected.add(tuple(int(v) for v in shift))
    assert actual == sorted(expected)


def test_integrate_field_matrix_blocks_200k_points_memory_peak(tmp_path, capsys):
    """200k 点 / 27 offsets 的 tracemalloc Python 堆峰值硬门 <512 MB。"""
    basis = gaussian_basis(tmp_path / "basis-2s2p1d.npz", [0, 0, 1, 1, 2], rcut=5.0, step=0.02)
    bases = [basis]
    mapping = np.array([0, 0])
    cell = np.diag([14.0, 14.0, 14.0])
    positions = np.array([[2.0, 3.0, 3.0], [9.0, 7.0, 5.0]])
    rng = np.random.default_rng(20261229)
    offsets = np.stack(
        np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int64)
    points = np.vstack(
        [
            positions[atom] + rng.uniform(-5.5, 5.5, size=(100_000, 3))
            for atom in range(2)
        ]
    )
    weights = np.full(points.shape[0], 0.001)
    field = np.sin(points[:, 0] * 0.7) + 0.5 * np.cos(points[:, 1] * 0.9)
    keys = [
        (atom_i, atom_j, tuple(int(v) for v in offset))
        for offset in offsets
        for atom_i in range(2)
        for atom_j in range(2)
    ]
    tracemalloc.start()
    started = time.perf_counter()
    blocks = integrate_field_matrix_blocks(
        field,
        weights,
        bases,
        mapping,
        positions,
        cell,
        offsets_R=offsets,
        block_keys=keys,
        points=points,
    )
    elapsed = time.perf_counter() - started
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)
    print(f"pq_mem_peak_mb={peak_mb:.2f} elapsed_s={elapsed:.3f}")
    assert peak < 5e8, f"tracemalloc peak {peak_mb:.1f} MB >= 512 MB"
    assert elapsed < 60.0, f"elapsed {elapsed:.1f} s exceeded 60 s guard"
    assert set(blocks) == set(keys)
    assert all(block.shape == (13, 13) and np.all(np.isfinite(block)) for block in blocks.values())
