"""wave-21/W3：周期网格插值原语（``adm.scf.periodic_grid``）单测。

独立参照：跨缝周期解析场（分数坐标 cos/sin）收敛 + 晶格平移周期；复场手算小例
（exp(i2πf_x) 在 4³ 网格的节点值 {1, i, −1, −i}）；句柄复用与「构造后改输入不影响句柄」
（证明 setup/求值分离、求值期不重建样条表）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf.periodic_grid import build_interpolator, interpolate_grid

_CELL = np.array([[4.0, 0.0, 0.0], [0.7, 3.8, 0.0], [0.4, 0.6, 4.2]], dtype=np.float64)


def _periodic_field(fraction_x: np.ndarray, fraction_y: np.ndarray, fraction_z: np.ndarray):
    return np.cos(2.0 * np.pi * fraction_x) * np.sin(2.0 * np.pi * fraction_y) + 0.5 * np.sin(
        4.0 * np.pi * fraction_z
    )


def _sample_grid(ngrid: int) -> np.ndarray:
    axes = np.arange(ngrid, dtype=np.float64) / ngrid
    fraction_x, fraction_y, fraction_z = np.meshgrid(axes, axes, axes, indexing="ij")
    return _periodic_field(fraction_x, fraction_y, fraction_z)


def _target_fraction(count: int = 400, seed: int = 20261218) -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(seed)
    fraction = generator.random((count, 3))
    fraction[:4] = [[0.0, 0.3, 0.7], [1.0 - 1e-9, 0.3, 0.7], [0.99, 0.1, 0.2], [0.25, 0.75, 0.6]]
    return fraction, fraction @ _CELL


def test_interpolate_grid_real_periodic_convergence_and_lattice_periodicity():
    fraction, points = _target_fraction()
    analytic = _periodic_field(fraction[:, 0], fraction[:, 1], fraction[:, 2])
    errors = []
    for ngrid in (8, 16, 32):
        handle = build_interpolator(_sample_grid(ngrid), _CELL)
        values = interpolate_grid(handle, points)
        assert values.shape == (fraction.shape[0],) and values.dtype == np.float64
        errors.append(float(np.max(np.abs(values - analytic))))
    assert errors[0] / errors[1] > 8.0  # 4 阶收敛（h 减半误差降 > 8×）
    assert errors[1] / errors[2] > 8.0
    assert errors[2] < 1e-3

    handle = build_interpolator(_sample_grid(16), _CELL)
    base = interpolate_grid(handle, points)
    for row in _CELL:  # r 与 r + a_i（晶格平移）一致：值周期
        shifted = interpolate_grid(handle, points + row)
        assert np.max(np.abs(shifted - base)) < 1e-10


def test_interpolate_grid_complex_hand_computed():
    cell = np.diag([4.0, 4.0, 4.0])
    angle = 2.0 * np.pi * np.arange(4, dtype=np.float64) / 4.0
    values = np.broadcast_to(
        (np.cos(angle) + 1j * np.sin(angle))[:, None, None], (4, 4, 4)
    ).copy()
    handle = build_interpolator(values, cell)
    queries = np.array(
        [
            [0.0, 0.0, 0.0],  # frac_x = 0 ⇒ 1
            [1.0, 2.0, 3.0],  # frac_x = 0.25 ⇒ i
            [2.0, 0.0, 0.0],  # frac_x = 0.5 ⇒ −1
            [3.0, 1.0, 2.0],  # frac_x = 0.75 ⇒ −i
            [5.0, 0.0, 0.0],  # 跨缝：frac_x = 1.25 → 0.25 ⇒ i
            [-1.0, 0.0, 0.0],  # 负坐标：frac_x = −0.25 → 0.75 ⇒ −i
        ],
        dtype=np.float64,
    )
    expected = np.array([1.0, 1.0j, -1.0, -1.0j, 1.0j, -1.0j], dtype=np.complex128)
    got = interpolate_grid(handle, queries)
    assert got.shape == (6,) and got.dtype == np.complex128
    assert np.max(np.abs(got - expected)) < 1e-12


def test_interpolate_grid_reuses_handle_and_owns_table():
    values = _sample_grid(16)
    handle = build_interpolator(values, _CELL)
    fraction, points = _target_fraction(count=128)
    first = interpolate_grid(handle, points)
    second = interpolate_grid(handle, points)  # 同一句柄反复求值（不重建表）
    assert np.array_equal(first, second)
    # 句柄拥有自己的系数表：构造后改输入数组不影响结果（setup/求值分离）。
    values[:] = -12345.0
    third = interpolate_grid(handle, points)
    assert np.array_equal(first, third)
    # 新句柄对同一网格同点结果一致（确定性，无状态）。
    fresh = build_interpolator(_sample_grid(16), _CELL)
    assert np.array_equal(fresh_values := interpolate_grid(fresh, points), first)
    assert fresh_values.flags.c_contiguous


def test_periodic_grid_rejects_bad_inputs():
    values = _sample_grid(8)
    with pytest.raises(TypeError):
        build_interpolator(values.tolist(), _CELL)  # 非 numpy 数组：不隐式拷贝
    with pytest.raises(ValueError):
        build_interpolator(_sample_grid(2), _CELL)  # 每轴点数 < 3（样条下限）
    handle = build_interpolator(values, _CELL)
    with pytest.raises(ValueError):
        interpolate_grid(handle, np.zeros((4, 2), dtype=np.float64))
    with pytest.raises(TypeError):
        interpolate_grid(handle, np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(TypeError):
        interpolate_grid("not-a-handle", np.zeros((4, 3), dtype=np.float64))
