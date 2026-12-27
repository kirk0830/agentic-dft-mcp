"""AO-P03 跨 ``bra_shift`` 有界 LRU 缓存的逐位不变、工作量、性能与内存硬门。"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np

import adm.ao.point_quadrature as pq
from .conftest import gaussian_basis


def _reference_integrate(
    field,
    weights,
    bases,
    mapping,
    positions,
    cell,
    offsets,
    keys,
    points,
    *,
    hermitian_pair=True,
    counter=None,
):
    """优化前每 ``bra_shift`` 轮次清空字典缓存的直算参考（同循环顺序、同累加顺序）。"""
    context = pq._make_context(bases, mapping, positions, cell)
    weighted = weights * field
    blocks = {
        key: np.zeros(
            (
                context["atom_offsets"][key[0] + 1] - context["atom_offsets"][key[0]],
                context["atom_offsets"][key[1] + 1] - context["atom_offsets"][key[1]],
            ),
            dtype=np.result_type(weighted, np.float64),
        )
        for key in keys
    }

    def cached(cache, atom, offset):
        cache_key = (atom, offset)
        if cache_key not in cache:
            shift = np.asarray(offset, dtype=np.float64) @ context["cell"]
            disp = points - context["positions"][atom] - shift
            active = np.flatnonzero(np.linalg.norm(disp, axis=1) <= pq._atom_limit(context, atom))
            if active.size == 0:
                cache[cache_key] = (active, None)
            else:
                phi, _ = pq._eval_atom(context, atom, disp[active], need_grad=False)
                if counter is not None:
                    counter[0] += 1
                    counter[1] += int(active.size)
                cache[cache_key] = (active, phi)
        return cache[cache_key]

    bra_shifts = pq._bra_image_shifts(context, points, [key[2] for key in keys])
    for bra_shift in bra_shifts:
        cache = {}
        for atom_i, atom_j, offset in keys:
            active_i, phi_i = cached(cache, atom_i, bra_shift)
            if phi_i is None:
                continue
            active_j, phi_j = cached(cache, atom_j, pq._add_offset(bra_shift, offset))
            if phi_j is None:
                continue
            common, row_i, row_j = pq._common_rows(active_i, active_j)
            blocks[(atom_i, atom_j, offset)] += (phi_i[row_i].conj() * weighted[common, None]).T @ phi_j[row_j]
    if hermitian_pair and np.isrealobj(field) and np.isrealobj(weights):
        cache = {}
        for atom_i, atom_j, offset in list(blocks):
            partner = (atom_j, atom_i, tuple(-value for value in offset))
            key = (atom_i, atom_j, offset)
            if partner not in blocks:
                active_i, phi_i = cached(cache, atom_j, (0, 0, 0))
                active_j, phi_j = cached(cache, atom_i, partner[2])
                if phi_i is not None and phi_j is not None:
                    common, row_i, row_j = pq._common_rows(active_i, active_j)
                    blocks[partner] = (phi_i[row_i] * weighted[common, None]).T @ phi_j[row_j]
                else:
                    blocks[partner] = np.zeros_like(blocks[key])
            averaged = 0.5 * (blocks[key] + blocks[partner].conj().T)
            blocks[key], blocks[partner] = averaged, averaged.conj().T
    return blocks


def _reference_density(d_blocks, bases, mapping, positions, cell, points):
    """优化前每 ``bra_shift`` 轮次清空字典缓存的密度/梯度参考。"""
    context = pq._make_context(bases, mapping, positions, cell)
    density = np.zeros(points.shape[0], dtype=np.float64)
    grad_density = np.zeros((points.shape[0], 3), dtype=np.float64)
    parsed = [(*pq._validate_key(key, context["natom"]), np.asarray(block)) for key, block in d_blocks.items()]
    bra_shifts = pq._bra_image_shifts(context, points, [item[2] for item in parsed])
    for bra_shift in bra_shifts:
        cache = {}

        def cached(atom, offset):
            cache_key = (atom, offset)
            if cache_key not in cache:
                shift = np.asarray(offset, dtype=np.float64) @ context["cell"]
                disp = points - context["positions"][atom] - shift
                active = np.flatnonzero(np.linalg.norm(disp, axis=1) <= pq._atom_limit(context, atom))
                cache[cache_key] = (
                    (active, *pq._eval_atom(context, atom, disp[active], need_grad=True))
                    if active.size
                    else (active, None, None)
                )
            return cache[cache_key]

        for atom_i, atom_j, offset, block in parsed:
            active_i, phi_i, dphi_i = cached(atom_i, bra_shift)
            if phi_i is None:
                continue
            active_j, phi_j, dphi_j = cached(atom_j, pq._add_offset(bra_shift, offset))
            if phi_j is None:
                continue
            common, row_i, row_j = pq._common_rows(active_i, active_j)
            phi_i_sub, phi_j_sub = phi_i[row_i], phi_j[row_j]
            prod = phi_i_sub @ block
            density[common] += np.einsum("gb,gb->g", prod, phi_j_sub).real
            grad_prod = np.matmul(dphi_i[row_i].swapaxes(1, 2), block)
            grad_density[common] += np.einsum("gkb,gb->gk", grad_prod, phi_j_sub).real
            grad_density[common] += np.einsum("gb,gbk->gk", prod, dphi_j[row_j]).real
    return density, grad_density


def _probe_case(tmp_path, n_grid, basis_name="probe-2s2p1d.npz"):
    """13 轨道 / rcut=8.0 / 2 原子 FCC 晶胞 / 27 offsets 的合成契约基组与网格。"""
    basis = gaussian_basis(
        tmp_path / basis_name, [0, 0, 1, 1, 2], rcut=8.0, alpha=0.6, step=0.04
    )
    lattice_constant = 10.2612
    cell = (lattice_constant / 2.0) * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    positions = np.array(
        [[0.0, 0.0, 0.0], [lattice_constant / 4.0] * 3], dtype=np.float64
    )
    offsets = np.stack(
        np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int64)
    frac = np.stack(
        np.meshgrid(
            np.arange(n_grid) / n_grid,
            np.arange(n_grid) / n_grid,
            np.arange(n_grid) / n_grid,
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    points = frac @ cell
    weights = np.full(points.shape[0], abs(float(np.linalg.det(cell))) / points.shape[0])
    field = np.sin(points[:, 0] * 0.5) + 0.3 * np.cos(points[:, 1] * 0.4)
    keys = [
        (atom_i, atom_j, tuple(int(v) for v in row))
        for row in offsets
        for atom_i in range(2)
        for atom_j in range(2)
    ]
    return basis, np.array([0, 0]), positions, cell, offsets, keys, points, weights, field


def test_lru_bitwise_equal_to_uncached_reference(tmp_path):
    """非正交晶格/复实场/稀疏块/厄米档：回积与密度梯度逐位 ``np.array_equal``。"""
    rng = np.random.default_rng(20261228)
    cell = np.array([[13.0, 1.2, -0.7], [0.9, 12.0, 1.1], [-0.5, 0.8, 14.0]])
    positions = np.array([[1.3, 2.7, 3.1], [8.4, 6.9, 5.2]])
    basis_a = gaussian_basis(tmp_path / "basis-a.npz", [0, 0, 1, 1, 2], rcut=5.0, alpha=0.6)
    basis_b = gaussian_basis(tmp_path / "basis-b.npz", [0, 0, 1, 1, 2], rcut=4.5, alpha=0.8)
    bases = [basis_a, basis_b]
    mapping = np.array([0, 1])
    offsets = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, -1], [1, -1, 0], [-1, 1, 1]],
        dtype=np.int64,
    )
    offset_tuples = [tuple(int(v) for v in row) for row in offsets]
    keys = [
        (atom_i, atom_j, offset)
        for offset in offset_tuples
        for atom_i in range(2)
        for atom_j in range(2)
        if (atom_i + atom_j + sum(abs(v) for v in offset)) % 2 == 0
    ]
    points = rng.uniform(-2.0, 16.0, size=(180, 3))
    weights = rng.uniform(0.01, 0.3, size=points.shape[0])
    real_field = np.sin(points[:, 0] * 0.7) + 0.5 * np.cos(points[:, 1] * 0.9)
    complex_field = real_field + 0.4j * rng.normal(size=points.shape[0])

    for field in (complex_field, real_field):
        for hermitian_pair in (False, True):
            expected = _reference_integrate(
                field, weights, bases, mapping, positions, cell, offsets, keys, points,
                hermitian_pair=hermitian_pair,
            )
            actual = pq.integrate_field_matrix_blocks(
                field, weights, bases, mapping, positions, cell,
                offsets_R=offsets, block_keys=keys, points=points,
                hermitian_pair=hermitian_pair,
            )
            assert set(actual) == set(expected)
            assert all(np.array_equal(actual[key], expected[key]) for key in expected)

    # 非方阵块档（不同原子轨道数）：复场不做厄米投影，逐位对拍
    basis_c = gaussian_basis(tmp_path / "basis-c.npz", [0, 1, 2], rcut=4.5, alpha=0.8)
    mixed_bases = [basis_a, basis_c]
    expected = _reference_integrate(
        complex_field, weights, mixed_bases, mapping, positions, cell, offsets, keys, points,
        hermitian_pair=False,
    )
    actual = pq.integrate_field_matrix_blocks(
        complex_field, weights, mixed_bases, mapping, positions, cell,
        offsets_R=offsets, block_keys=keys, points=points, hermitian_pair=False,
    )
    assert set(actual) == set(expected)
    assert all(np.array_equal(actual[key], expected[key]) for key in expected)

    slices = [(0, 13), (13, 26)]
    d_blocks = {}
    for key in keys[:10]:
        shape = (slices[key[0]][1] - slices[key[0]][0], slices[key[1]][1] - slices[key[1]][0])
        d_blocks[key] = rng.normal(size=shape) + 0.2j * rng.normal(size=shape)
    ref_density, ref_grad = _reference_density(d_blocks, bases, mapping, positions, cell, points)
    density, grad_density = pq.eval_ao_density_on_points(
        d_blocks, bases, mapping, positions, points, cell
    )
    assert np.array_equal(density, ref_density)
    assert np.array_equal(grad_density, ref_grad)


def test_lru_workload_reduction(tmp_path, monkeypatch, capsys):
    """高重叠 13 轨道基组：累计活动点行数相对旧循环显著下降且绝对量级受控。"""
    basis, mapping, positions, cell, offsets, keys, points, weights, field = _probe_case(tmp_path, 32)
    n_pts = points.shape[0]
    origin = pq._eval_atom
    counter = [0, 0]

    def counting_eval(context, atom, displacements, *, need_grad=True):
        counter[0] += 1
        counter[1] += int(displacements.shape[0])
        return origin(context, atom, displacements, need_grad=need_grad)

    monkeypatch.setattr(pq, "_eval_atom", counting_eval)
    _reference_integrate(
        field, weights, [basis], mapping, positions, cell, offsets, keys, points, counter=counter
    )
    old_calls, old_rows = counter
    counter[:] = [0, 0]
    pq.integrate_field_matrix_blocks(
        field, weights, [basis], mapping, positions, cell,
        offsets_R=offsets, block_keys=keys, points=points,
    )
    new_calls, new_rows = counter
    ratio = new_rows / old_rows
    print(f"lru_workload_old_calls={old_calls} old_rows={old_rows} new_calls={new_calls} new_rows={new_rows} ratio={ratio:.4f}")
    assert ratio < 0.50, f"workload ratio {ratio:.3f} >= 0.50"
    assert new_rows < 140 * n_pts, f"new rows {new_rows} >= 140 * {n_pts}"


def test_lru_large_grid_perf_and_memory(tmp_path, capsys):
    """48³/64³ 大网格回积：输出有限、墙钟宽门、tracemalloc 峰值 <512 MB。"""
    for n_grid, wall_limit, n_pts in ((48, 60.0, 110592), (64, 40.0, 262144)):
        basis, mapping, positions, cell, offsets, keys, sub_points, sub_weights, sub_field = _probe_case(
            tmp_path, n_grid, basis_name=f"probe-{n_grid}.npz"
        )
        tracemalloc.start()
        started = time.perf_counter()
        blocks = pq.integrate_field_matrix_blocks(
            sub_field, sub_weights, [basis], mapping, positions, cell,
            offsets_R=offsets, block_keys=keys, points=sub_points,
        )
        elapsed = time.perf_counter() - started
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        peak_mb = peak / (1024.0 * 1024.0)
        print(f"lru_grid_n={n_grid} npts={n_pts} wall_s={elapsed:.3f} peak_mb={peak_mb:.2f}")
        assert elapsed < wall_limit, f"N={n_grid} elapsed {elapsed:.1f} s >= {wall_limit} s"
        assert peak < 512 * 1024 * 1024, f"N={n_grid} tracemalloc peak {peak_mb:.1f} MB >= 512 MB"
        assert set(blocks) == set(keys)
        assert all(block.shape == (13, 13) and np.all(np.isfinite(block)) for block in blocks.values())
