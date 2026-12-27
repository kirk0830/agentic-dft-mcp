"""U1（ADR-0087 增补 A2）：通用 G 级数点值原语 + 实空间短程点值原语的纯 numpy 硬门。

**纯 numpy（零 ``adm._core``）**：本文件只依赖 ``adm.scf`` 的纯 numpy 原语，CI ``python-pure``
轨可跑（不 ``importorskip`` 扩展）。

覆盖：
  - ``eval_g_field_on_points`` 与 ``np.fft.ifftn`` 的精确恒等式（硬校准；``prefactor=1.0`` /
    ``take_real=True`` 的写死语义）；
  - 分块一致性（chunk 1/7/512/5000 逐点差 < 1e-13）、``g_mask``、``take_real=False``、非法输入；
  - ``eval_vloc_sr_on_points`` 斜晶胞周期镜像壳层翻倍对拍 < 1e-12、恒定表解析值、非法输入。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python",):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.scf import eval_g_field_on_points, eval_vloc_sr_on_points  # noqa: E402

__all__ = ["test_eval_g_field_ifft_identity", "test_eval_g_field_chunking_and_options"]


def test_eval_g_field_ifft_identity() -> None:
    """硬校准：``eval_g_field_on_points(g_grid, arr.ravel(), grid_points)`` 与
    ``np.fft.ifftn(arr·npt).real`` 逐点最大差 < 1e-11（单元胞 L=1，G = 2πk，x = m/n）。"""
    shape = (4, 3, 5)
    npt = int(np.prod(shape))
    rng = np.random.default_rng(20261227)
    coefficients = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    g_axes = [2.0 * np.pi * np.fft.fftfreq(int(n), d=1.0 / int(n)) for n in shape]
    x_axes = [np.arange(int(n), dtype=np.float64) / float(n) for n in shape]
    grid_g = np.stack(np.meshgrid(*g_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    grid_points = np.stack(np.meshgrid(*x_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    computed = eval_g_field_on_points(grid_g, coefficients.ravel(), grid_points)
    expected = np.fft.ifftn(coefficients * npt).real.ravel()
    worst = float(np.max(np.abs(computed - expected)))
    print(f"G_SERIES_IFFT_IDENTITY_WORST {worst:.6e}")
    assert worst <= 1e-11
    # take_real=False 返回复值（与同相位约定一致）
    complex_values = eval_g_field_on_points(
        grid_g, coefficients.ravel(), grid_points, take_real=False
    )
    assert np.iscomplexobj(complex_values)
    assert float(np.max(np.abs(complex_values.imag))) >= 0.0
    # prefactor 显式缩放（不暗乘任何因子）
    scaled = eval_g_field_on_points(grid_g, coefficients.ravel(), grid_points, prefactor=2.5)
    assert np.allclose(scaled, 2.5 * computed, rtol=0.0, atol=1e-12)


def test_eval_g_field_chunking_and_options() -> None:
    """分块一致性 + ``g_mask`` + 非法输入（形状/NaN/chunk_size<=0/mask 长度）。"""
    rng = np.random.default_rng(7)
    g_cart = rng.normal(size=(37, 3)) * 0.9
    coefficients = rng.normal(size=37) + 1j * rng.normal(size=37)
    points = rng.normal(size=(123, 3)) * 2.0
    reference = eval_g_field_on_points(g_cart, coefficients, points, chunk_size=512)
    for chunk in (1, 7, 512, 5000):
        other = eval_g_field_on_points(g_cart, coefficients, points, chunk_size=chunk)
        assert float(np.max(np.abs(other - reference))) <= 1e-13, chunk
    mask = np.zeros(37, dtype=bool)
    mask[::3] = True
    masked = eval_g_field_on_points(g_cart, coefficients, points, g_mask=mask)
    manual = eval_g_field_on_points(g_cart[mask], coefficients[mask], points)
    assert float(np.max(np.abs(masked - manual))) <= 1e-13
    # 子集求值（AO 短/长程在同一 G 子集上求点值，应精确相加）
    subset = np.arange(0, 37, 2)
    total = eval_g_field_on_points(g_cart, coefficients, points)
    part = eval_g_field_on_points(g_cart[subset], coefficients[subset], points)
    rest = eval_g_field_on_points(
        g_cart, coefficients, points, g_mask=np.isin(np.arange(37), subset, invert=True)
    )
    assert float(np.max(np.abs(part + rest - total))) <= 1e-12
    with pytest.raises(ValueError):
        eval_g_field_on_points(g_cart, coefficients, points, chunk_size=0)
    with pytest.raises(ValueError):
        eval_g_field_on_points(g_cart, coefficients[:-1], points)
    bad_points = points.copy()
    bad_points[3, 1] = np.nan
    with pytest.raises(ValueError):
        eval_g_field_on_points(g_cart, coefficients, bad_points)
    with pytest.raises(ValueError):
        eval_g_field_on_points(g_cart, coefficients, points, g_mask=np.ones(5, dtype=bool))


def test_eval_vloc_sr_on_points_skew_cell_image_shells() -> None:
    """斜晶胞：改表枚举与「2 倍壳层手算」对拍 < 1e-12（不漏镜像）；恒定表解析值。"""
    cell = np.array([[6.0, 0.0, 0.0], [1.7, 5.5, 0.0], [0.9, -1.3, 5.0]])
    positions = np.array([[0.4, 0.5, 0.6], [3.1, 2.2, 2.9]])
    species = np.array([0, 1], dtype=np.int64)
    nodes = np.linspace(0.0, 3.0, 301)
    cutoff = 3.0
    # v_sr = (3 − r)²（在 rc 处值与斜率都连续到 0，外推严格 0）
    tables = [np.maximum(cutoff - nodes, 0.0) ** 2, 0.5 * np.maximum(cutoff - nodes, 0.0) ** 3]
    rng = np.random.default_rng(11)
    points = rng.uniform(low=-1.0, high=7.0, size=(40, 3))
    values = eval_vloc_sr_on_points(
        points, positions, species, cell, tables, nodes, np.array([cutoff, cutoff])
    )
    # 手算：对每个点穷举 [-3, 3]³ 全部整数镜像（远大于所需壳层 ⇒ 冗余壳层）
    shifts = np.stack(
        np.meshgrid(np.arange(-3, 4), np.arange(-3, 4), np.arange(-3, 4), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3) @ cell
    manual = np.zeros(points.shape[0])
    from adm.scf.vloc_sr_points import _not_a_knot_second_derivatives, _evaluate_spline  # noqa: PLC0415

    seconds = [_not_a_knot_second_derivatives(nodes, table) for table in tables]
    for point_index, point in enumerate(points):
        for atom in range(positions.shape[0]):
            kappa = int(species[atom])
            radii = np.linalg.norm(point - (positions[atom] + shifts), axis=1)
            inside = radii <= cutoff
            if np.any(inside):
                manual[point_index] += float(
                    np.sum(_evaluate_spline(radii[inside], nodes, tables[kappa], seconds[kappa]))
                )
    worst = float(np.max(np.abs(values - manual)))
    print(f"VLOC_SR_POINTS_SKEW_SHELL_WORST {worst:.6e}")
    assert worst <= 1e-12
    # 恒定表解析值：每原子贡献 = 常数 × 截断球内镜像数
    constant = [np.full(nodes.size, 2.5)]
    got = eval_vloc_sr_on_points(
        np.zeros((1, 3)), np.zeros((1, 3)), np.zeros(1, dtype=np.int64), np.diag([8.0, 8.0, 8.0]),
        constant, nodes, np.array([3.0]),
    )
    assert abs(float(got[0]) - 2.5) <= 1e-12  # 只有 L=0 镜像落在 3 Bohr 球内
    with pytest.raises(ValueError):
        eval_vloc_sr_on_points(
            np.full((1, 3), np.inf), positions, species, cell, tables, nodes, np.array([3.0, 3.0])
        )
    with pytest.raises(ValueError):
        eval_vloc_sr_on_points(
            points, positions, species, cell, tables, nodes, np.array([3.0, 3.0]), chunk_size=-1
        )
    with pytest.raises(ValueError):
        eval_vloc_sr_on_points(
            points, positions, np.array([0, 5], dtype=np.int64), cell, tables, nodes,
            np.array([3.0, 3.0]),
        )
