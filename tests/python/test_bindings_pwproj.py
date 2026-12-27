"""adm.binding.CpuCalculationContext 的 pwproj F 组（wave-14/25c-1，⟨G|f⟩ 投影驻留）。

钉住四件事：

1. ``prepare_pwproj`` 备料后的形状/列块记账（``pwproj_channel_count`` / ``pwproj_radial_size`` /
   ``pwproj_columns`` / ``pwproj_column_total``）；
2. staging 视图是**零拷贝可写**视图（``pwproj_radial`` / ``pwproj_grid_radius`` /
   ``pwproj_grid_weights`` 由 Python 填；``pwproj_angular_momenta`` / ``pwproj_radial_indices``
   只读 int32）；
3. ``pwproj(ik)`` 的数值只能来自驻留 staging：结果对 Python oracle
   ``adm.scf.pwproj.calc_pwproj`` 逐元素一致（绑定层只搬参，无新数值）；
4. 错误口径：乱序通道 / natom 不符 → ``ValueError``；未备料调用 → ``RuntimeError``。

数据流（ADR-0053）：径向小表经 staging 下行、投影系数 P 在 C++ 驻留侧就地算并驻留
（``pwproj_p`` 只是零拷贝视图）；本测试不搬运 G 规模数据。
"""

import numpy as np
import pytest

import adm
from adm.scf.pwproj import calc_pwproj

#: 本文件直接构造绑定对象 ⇒ 需要 C++ 扩展 adm._core（未构建时整模块 skip，循仓库既有口径）。
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

CHANNEL_ANGULAR = np.array([0, 1], dtype=np.int32)
CHANNEL_INDICES = np.array([0, 0], dtype=np.int32)
MESH_SIZE = 159


def build_context():
    """setup → eigensolve → kb → forces → pwproj（小简立方胞，单原子）。"""
    lattice = np.ravel(8.0 * np.eye(3), order="C").astype(np.float64)
    k_cart = np.array([[0.31, -0.47, 0.23]], dtype=np.float64)
    context = adm.binding.CpuCalculationContext()
    context.init(1)
    context.setup(lattice, 0.5, k_cart)
    context.prepare_eigensolve(1, 2)
    context.prepare_kb(CHANNEL_ANGULAR, 1)
    context.prepare_forces(
        1,
        [CHANNEL_ANGULAR],
        [MESH_SIZE],
        np.zeros(1, dtype=np.uint8),
        np.zeros(0, dtype=np.int32),
        4.0,
    )
    context.prepare_pwproj(1, [CHANNEL_ANGULAR], [CHANNEL_INDICES], [MESH_SIZE])
    return context


def gaussian_channels(mesh_r):
    """合成高斯通道（r·f = r^{l+1}·e^{−αr²}，与 tools/gen_pwproj_golden.py 同形）。"""
    return [
        {
            "radial": np.exp(-1.0 * mesh_r**2) * mesh_r ** (angular_momentum + 1),
            "angular_momentum": angular_momentum,
            "zeta_index": 0,
        }
        for angular_momentum in (0, 1)
    ]


def fill_staging(context):
    """把 Python 侧小表（径向/网格/位置）写进驻留 staging；返回 oracle 需要的同源数组。"""
    mesh_r = np.arange(1, MESH_SIZE + 1, dtype=np.float64) * 0.05
    mesh_rab = np.full(MESH_SIZE, 0.05, dtype=np.float64)
    channels = gaussian_channels(mesh_r)

    # 内部写句柄：绑定层对外递出只读（ADR-0072 D5），staging 经 writeable=True 供数。
    radial_view = context.pwproj_radial(0, writeable=True).reshape(2, MESH_SIZE)
    for channel, values in enumerate(channels):
        radial_view[channel, :] = values["radial"]
    context.pwproj_grid_radius(0, writeable=True)[:] = mesh_r
    context.pwproj_grid_weights(0, writeable=True)[:] = mesh_rab

    positions = np.array([[0.7, -0.3, 1.1]], dtype=np.float64)
    context.positions(writeable=True)[:] = positions

    shifted = context.g_shifted(0, writeable=True)
    rows = np.arange(shifted.shape[0], dtype=np.float64)[:, None]
    gk_cart = np.hstack(
        (
            0.11 * rows - 0.37,
            0.23 * rows - 0.11,
            -0.13 * rows + 0.29,
        )
    )
    gk_cart[0, :] = 0.0  # 覆盖 G+k = 0 退化行（l≥1 列须精确 0）
    shifted[:] = gk_cart
    return channels, positions, gk_cart, mesh_r, mesh_rab


def test_prepare_shape_bookkeeping():
    context = build_context()
    assert context.pwproj_ready
    assert context.pwproj_natom == 1
    assert context.pwproj_nspecies == 1
    assert context.pwproj_channel_count(0) == 2
    assert context.pwproj_radial_size(0) == MESH_SIZE
    assert context.pwproj_columns(0) == 4  # (2·0+1 + 2·1+1)·1 原子
    assert context.pwproj_column_total == 4
    assert context.pwproj_angular_momenta(0).tolist() == [0, 1]
    assert context.pwproj_radial_indices(0).tolist() == [0, 0]


def test_staging_views_are_zero_copy_read_only_with_internal_write_handle():
    context = build_context()
    first = context.pwproj_radial(0)
    second = context.pwproj_radial(0)
    assert first.shape == (2 * MESH_SIZE,)
    assert not first.flags.writeable
    assert first.ctypes.data == second.ctypes.data
    assert np.shares_memory(first, second)
    with pytest.raises(ValueError):
        first[0] = 1.0
    internal = context.pwproj_radial(0, writeable=True)
    assert internal.flags.writeable and np.shares_memory(internal, first)

    angular = context.pwproj_angular_momenta(0)
    indices = context.pwproj_radial_indices(0)
    assert angular.dtype == np.int32 and indices.dtype == np.int32
    assert not angular.flags.writeable and not indices.flags.writeable
    assert angular.tolist() == [0, 1] and indices.tolist() == [0, 0]


def test_pwproj_matches_python_oracle():
    context = build_context()
    channels, positions, gk_cart, mesh_r, mesh_rab = fill_staging(context)
    context.pwproj(0)

    projection = context.pwproj_p(0)
    assert projection.shape == (gk_cart.shape[0], 4)
    expected = calc_pwproj(channels, positions, gk_cart, mesh_r, mesh_rab)
    np.testing.assert_allclose(projection, expected, rtol=1e-12, atol=1e-14)

    # G+k = 0 行：l = 0 两列有限、l ≥ 1 三列精确 0（内核契约，经绑定原样透出）。
    assert np.all(np.isfinite(projection[0, :2].real))
    assert np.all(projection[0, 2:] == 0.0)


def test_pwproj_overwrites_resident_slot():
    context = build_context()
    _channels, _positions, _gk_cart, _mesh_r, _mesh_rab = fill_staging(context)
    slot = context.pwproj_p(0)
    assert not slot.flags.writeable
    context.pwproj_p(0, writeable=True)[:] = np.complex128(-12345.5 + 6789.25j)
    context.pwproj(0)
    assert not np.any(slot == np.complex128(-12345.5 + 6789.25j))


def test_prepare_rejects_unsorted_and_mismatched_channels():
    context = build_context()
    with pytest.raises(ValueError):
        context.prepare_pwproj(
            1,
            [np.array([1, 0], dtype=np.int32)],
            [np.array([0, 0], dtype=np.int32)],
            [MESH_SIZE],
        )
    with pytest.raises(ValueError):
        context.prepare_pwproj(
            1,
            [np.array([0, 0], dtype=np.int32)],
            [np.array([1, 0], dtype=np.int32)],
            [MESH_SIZE],
        )
    with pytest.raises(ValueError):
        context.prepare_pwproj(1, [CHANNEL_ANGULAR], [CHANNEL_INDICES], [0])
    # natom 必须等于 prepare_forces 的原子数（positions 槽共用）。
    with pytest.raises(ValueError):
        context.prepare_pwproj(2, [CHANNEL_ANGULAR], [CHANNEL_INDICES], [MESH_SIZE])
    # 失败路径不动已备料的通道族。
    assert context.pwproj_columns(0) == 4


def test_unprepared_entries_raise_runtime_error():
    lattice = np.ravel(8.0 * np.eye(3), order="C").astype(np.float64)
    k_cart = np.array([[0.31, -0.47, 0.23]], dtype=np.float64)
    context = adm.binding.CpuCalculationContext()
    context.init(1)
    context.setup(lattice, 0.5, k_cart)
    context.prepare_eigensolve(1, 2)
    context.prepare_kb(CHANNEL_ANGULAR, 1)
    context.prepare_forces(
        1,
        [CHANNEL_ANGULAR],
        [MESH_SIZE],
        np.zeros(1, dtype=np.uint8),
        np.zeros(0, dtype=np.int32),
        4.0,
    )
    assert not context.pwproj_ready
    with pytest.raises(RuntimeError):
        context.pwproj(0)
    with pytest.raises(RuntimeError):
        context.pwproj_p(0)
    with pytest.raises(RuntimeError):
        context.pwproj_radial(0)
