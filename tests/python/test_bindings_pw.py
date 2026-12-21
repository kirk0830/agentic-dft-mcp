"""adm.pw 绑定：T003 每 k 点平面波索引映射（wave-2/01）。

T003 只装索引：不含动能对角、不含 rank 划分。表是连续 ints，绑为零拷贝 numpy 视图，
布局 [ik*ngmax + ig]（k 外、本地 G 连续）。
"""

import numpy as np
import pytest

import adm


def mapping_of(nk, ngmax, ng_per_k):
    """按 [nk][ngmax] 行宽造一个自洽的索引集（T003 的行主布局）。"""
    g_miller = np.zeros(nk * ngmax * 3, dtype=np.int32)
    for ik in range(nk):
        for ig in range(ngmax):
            base = (ik * ngmax + ig) * 3
            g_miller[base : base + 3] = [ik, 0, -ig]
    local = np.arange(nk * ngmax, dtype=np.int32)
    return adm.pw.PlanewaveParallelMapping(
        nk=nk,
        ngmax=ngmax,
        ng_per_k=ng_per_k,
        g_miller_index=g_miller,
        g_index_glb=local,
        g_index_fft=local,
        g_index_grid=local,
    )


def test_default_mapping_is_empty_and_valid():
    empty = adm.pw.PlanewaveParallelMapping()
    assert (empty.nk, empty.ngmax) == (0, 0)
    assert empty.ng_per_k.shape == (0,)
    assert adm.pw.is_mapping_valid(empty) is True


def test_tables_are_zero_copy_views():
    mapping = mapping_of(nk=2, ngmax=3, ng_per_k=[3, 2])

    assert mapping.ng_per_k.dtype == np.uint64
    assert mapping.g_miller_index.dtype == np.int32
    assert mapping.g_miller_index.shape == (2 * 3 * 3,)
    assert mapping.g_index_glb.shape == (2 * 3,)
    assert mapping.g_miller_index.base is mapping

    # 行主布局：[ik][ig] → 3 个整数指标
    assert mapping.g_miller_index.reshape(2, 3, 3)[1, 2].tolist() == [1, 0, -2]
    assert mapping.ng_per_k.tolist() == [3, 2]

    # ADR-0072 D5：驻留布局表递出只读（写是本机 C++ 存储上的 alias，但 numpy 侧拒写）。
    assert not mapping.g_index_glb.flags.writeable
    with pytest.raises(ValueError):
        mapping.g_index_glb[0] = 42
    assert int(mapping.g_index_glb[0]) == 0


def test_row_offset_is_free_function():
    mapping = mapping_of(nk=2, ngmax=3, ng_per_k=[3, 3])
    assert adm.pw.pw_row_offset(mapping, 1) == 3
    assert not hasattr(mapping, "pw_row_offset")  # ADR-0009：派生量不挂类型


def test_mapping_validity_checks_table_sizes():
    assert adm.pw.is_mapping_valid(mapping_of(nk=1, ngmax=2, ng_per_k=[2])) is True
    # ng_per_k 长度不符
    assert adm.pw.is_mapping_valid(mapping_of(nk=2, ngmax=2, ng_per_k=[1])) is False
    # ng_per_k 超过行宽
    assert adm.pw.is_mapping_valid(mapping_of(nk=1, ngmax=2, ng_per_k=[3])) is False
    # 只有计数、没有表
    assert adm.pw.is_mapping_valid(adm.pw.PlanewaveParallelMapping(nk=1, ngmax=2)) is False


def test_mapping_fits_partition():
    partition = adm.parallel.build_fft_partition_contiguous([2, 2], 4, 1, 0)
    assert partition.ng_local == 4

    fits = mapping_of(nk=1, ngmax=4, ng_per_k=[3])
    assert adm.pw.mapping_fits_partition(fits, partition) is True

    too_wide = mapping_of(nk=1, ngmax=5, ng_per_k=[3])
    assert adm.pw.mapping_fits_partition(too_wide, partition) is False


def test_buffer_covers_wfc_accepts_both_scalar_types():
    mapping = adm.pw.PlanewaveParallelMapping(nk=2, ngmax=3)
    required = 2 * 2 * 1 * 3  # nk * nb * npol * ngmax

    assert adm.pw.buffer_covers_wfc(adm.core.BufferComplex128(required), mapping, 2, 1) is True
    assert adm.pw.buffer_covers_wfc(adm.core.BufferComplex128(required - 1), mapping, 2, 1) is False
    assert adm.pw.buffer_covers_wfc(adm.core.BufferFloat64(required), mapping, 2, 1) is True


def test_buffer_covers_wfc_rejects_unbound_scalar():
    mapping = adm.pw.PlanewaveParallelMapping(nk=1, ngmax=1)
    with pytest.raises(TypeError):
        adm.pw.buffer_covers_wfc([0.0, 0.0], mapping, 1, 1)


# ---- wave-21/W1：格点无关盒求积核（BoxQuadrature 句柄 + integrate_boxes 单入口）-------------


def _box_quadrature():
    comm = adm.parallel.CommunicationDomain()
    return comm, adm.pw.BoxQuadrature(comm)


def test_box_quadrature_handle_keeps_communication_domain_alive():
    import gc
    import weakref

    comm = adm.parallel.CommunicationDomain()
    quadrature = adm.pw.BoxQuadrature(comm)
    assert quadrature.domain is comm
    reference = weakref.ref(comm)
    del comm
    gc.collect()
    assert reference() is not None  # keep_alive<1, 2>：句柄活着 ⇒ 被引用域不被回收
    points = [np.zeros((1, 3), dtype=np.float64)]
    weights = [np.ones(1, dtype=np.float64)]
    f_values = [np.ones(1, dtype=np.complex128)]
    g_values = [np.ones(1, dtype=np.complex128)]
    result = adm.pw.integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert result.tolist() == [1.0 + 0.0j]


def test_box_quadrature_conjugate_first_argument_hand_computed():
    _, quadrature = _box_quadrature()
    points = [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)]
    weights = [np.array([2.0, 3.0], dtype=np.float64)]
    f_values = [np.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=np.complex128)]
    g_values = [np.array([2.0 - 1.0j, 1.0 + 2.0j], dtype=np.complex128)]
    # 手算：conj(1+2i)(2-i)·2 + conj(3-i)(1+2i)·3 = -10i + (3+21i) = 3+11i
    result = adm.pw.integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert result.shape == (1,) and result.dtype == np.complex128
    assert result[0] == 3.0 + 11.0j
    swapped = adm.pw.integrate_boxes(quadrature, points, weights, g_values, f_values)
    assert swapped[0] == 3.0 - 11.0j  # ⟨g|f⟩ = conj(⟨f|g⟩)
    pure_i = [np.array([1.0j], dtype=np.complex128)]
    pure_one = [np.array([1.0], dtype=np.complex128)]
    result = adm.pw.integrate_boxes(
        quadrature, [np.zeros((1, 3), dtype=np.float64)], [np.ones(1)], pure_i, pure_one
    )
    assert result[0] == -1.0j  # 共轭第一参数：conj(i)·1 = -i（不共轭会得 +i）


def test_box_quadrature_real_scalar_path():
    _, quadrature = _box_quadrature()
    points = [np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)]
    weights = [np.array([0.5, 1.5], dtype=np.float64)]
    f_values = [np.array([2.0, -1.0], dtype=np.float64)]
    g_values = [np.array([3.0, 4.0], dtype=np.float64)]
    result = adm.pw.integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert result.dtype == np.float64
    assert result[0] == -3.0  # 2·3·0.5 + (−1)·4·1.5


def test_box_quadrature_batch_matches_numpy_reference():
    _, quadrature = _box_quadrature()
    rng = np.random.default_rng(11)
    sizes = [0, 1, 5, 17]
    points = [rng.standard_normal((size, 3)) for size in sizes]
    weights = [rng.random(size) for size in sizes]
    f_values = [rng.standard_normal(size) + 1j * rng.standard_normal(size) for size in sizes]
    g_values = [rng.standard_normal(size) + 1j * rng.standard_normal(size) for size in sizes]
    result = adm.pw.integrate_boxes(quadrature, points, weights, f_values, g_values)
    expected = np.array(
        [
            np.sum(np.conj(f_values[i]) * g_values[i] * weights[i]) if sizes[i] else 0.0
            for i in range(len(sizes))
        ],
        dtype=np.complex128,
    )
    assert result.shape == (len(sizes),) and result.dtype == np.complex128
    assert np.allclose(result, expected, rtol=0.0, atol=1e-12)


def test_box_quadrature_empty_batch_and_new_output_array():
    _, quadrature = _box_quadrature()
    empty = adm.pw.integrate_boxes(quadrature, [], [], [], [])
    assert empty.shape == (0,)
    points = [np.zeros((2, 3), dtype=np.float64)]
    weights = [np.ones(2, dtype=np.float64)]
    f_values = [np.ones(2, dtype=np.complex128)]
    g_values = [np.ones(2, dtype=np.complex128)]
    result = adm.pw.integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert result.base is None  # 出参是新分配数组（不借用输入内存）
    assert not np.shares_memory(result, f_values[0])
    assert not np.shares_memory(result, weights[0])


def test_box_quadrature_rejects_bad_inputs():
    _, quadrature = _box_quadrature()
    points = [np.zeros((2, 3), dtype=np.float64)]
    weights = [np.ones(2, dtype=np.float64)]
    f_values = [np.ones(2, dtype=np.complex128)]
    g_values = [np.ones(2, dtype=np.complex128)]
    # 盒内尺寸不符（f 长 != weights 长）→ 核内 ValueError。
    with pytest.raises(ValueError):
        adm.pw.integrate_boxes(quadrature, points, weights, [np.ones(1, dtype=np.complex128)], g_values)
    # 四表盒数不一致 → ValueError。
    with pytest.raises(ValueError):
        adm.pw.integrate_boxes(quadrature, points, weights + weights, f_values, g_values)
    # points 每项必须 (npt, 3)。
    with pytest.raises(ValueError):
        adm.pw.integrate_boxes(
            quadrature, [np.zeros(6, dtype=np.float64)], weights, f_values, g_values
        )
    with pytest.raises(ValueError):
        adm.pw.integrate_boxes(
            quadrature, [np.zeros((2, 2), dtype=np.float64)], weights, f_values, g_values
        )
    # 零拷贝硬条件：非 C 连续 / dtype 不符 / list 代数组一律拒绝（不隐式拷贝）。
    strided = np.ones(4, dtype=np.complex128)[::2]
    with pytest.raises(ValueError):
        adm.pw.integrate_boxes(quadrature, points, weights, [strided], [strided])
    with pytest.raises(TypeError):
        adm.pw.integrate_boxes(
            quadrature,
            points,
            weights,
            [np.ones(2, dtype=np.float32)],
            [np.ones(2, dtype=np.float32)],
        )
    with pytest.raises(TypeError):
        adm.pw.integrate_boxes(quadrature, points, weights, [[1.0, 1.0]], g_values)
    # 混合档 (f=float64 × g=complex128) 是合法组合（wave-23/H1 B 路线）；反向 (complex, float64)
    # 未实例化 ⇒ 显式 TypeError（分支闭合，不做隐式转换）。
    with pytest.raises(TypeError):
        adm.pw.integrate_boxes(
            quadrature,
            points,
            weights,
            [np.ones(2, dtype=np.complex128)],
            [np.ones(2, dtype=np.float64)],
        )
    # 句柄入参必须是 BoxQuadrature。
    with pytest.raises(TypeError):
        adm.pw.integrate_boxes(adm.parallel.CommunicationDomain(), points, weights, f_values, g_values)


def test_box_quadrature_releases_gil():
    import threading

    _, quadrature = _box_quadrature()
    npt = 5_000
    box_count = 8_192
    rng = np.random.default_rng(3)
    points = rng.standard_normal((npt, 3))
    weights = rng.random(npt)
    f_values = rng.standard_normal(npt) + 1j * rng.standard_normal(npt)
    g_values = rng.standard_normal(npt) + 1j * rng.standard_normal(npt)
    point_list = [points] * box_count
    weight_list = [weights] * box_count
    f_list = [f_values] * box_count
    g_list = [g_values] * box_count

    counter = [0]
    stop = threading.Event()

    def spin() -> None:
        while not stop.is_set():
            counter[0] += 1

    worker = threading.Thread(target=spin)
    worker.start()
    try:
        before = counter[0]
        adm.pw.integrate_boxes(quadrature, point_list, weight_list, f_list, g_list)
        after = counter[0]
    finally:
        stop.set()
        worker.join()
    # 计算段释放 GIL：Python 计数线程在核执行期间持续跑（若持 GIL 则 during ≈ 0）。
    assert after - before > 1000, f"核执行期间 GIL 未释放（during={after - before}）"


# ---- wave-21/W2：周期均匀网格批量插值核（PeriodicGridInterpolator + interpolate_points）----

#: 三斜胞（行 = 晶格矢 a_1/a_2/a_3，Bohr；planewave.py:6 约定）。
_TRICLINIC_CELL = np.array([[2.0, 0.0, 0.0], [0.7, 1.9, 0.0], [0.4, 0.6, 2.1]], dtype=np.float64)


def _periodic_field(fraction_x, fraction_y, fraction_z):
    """跨缝周期解析场：cos(2π fx)·sin(2π fy) + 0.5·sin(4π fz)（分数坐标）。"""
    return np.cos(2 * np.pi * fraction_x) * np.sin(2 * np.pi * fraction_y) + 0.5 * np.sin(
        4 * np.pi * fraction_z
    )


def _sample_periodic_grid(ngrid, as_complex=False):
    """在 (ngrid, ngrid, ngrid) 网格上采样解析场（节点分数坐标 k/ngrid）。"""
    axes = np.arange(ngrid, dtype=np.float64) / ngrid
    fraction_x, fraction_y, fraction_z = np.meshgrid(axes, axes, axes, indexing="ij")
    values = _periodic_field(fraction_x, fraction_y, fraction_z)
    if as_complex:
        return values + 1j * np.cos(2 * np.pi * fraction_z)
    return values


def _target_points(cell, count=500, seed=20261218):
    """目标点：确定性随机分数坐标 + 跨缝点，经 r = frac·cell 搬到笛卡尔。"""
    generator = np.random.default_rng(seed)
    fraction = generator.random((count, 3))
    fraction[:6] = [
        [0.0, 0.3, 0.7],
        [1.0 - 1e-9, 0.3, 0.7],
        [1e-9, 0.5, 0.5],
        [0.999999, 0.1, 0.2],
        [0.25, 0.75, 0.6],
        [0.5, 0.5, 0.5],
    ]
    return fraction, fraction @ cell


def _scipy_padded_tensor_spline(ngrid, values):
    """scipy 独立参照：pad+wrap 后 not-a-knot 张量积（口径同 tests/python/test_spline.py）。

    ``RegularGridInterpolator(method='cubic')`` 默认构造走迭代法（gcrotmk, atol=1e-6），
    与精确张量积差 ~1e-5；同对象改用直接解法器（spsolve）重建系数才是 1e-10 级对照。
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.sparse.linalg import spsolve

    nodes = np.arange(ngrid + 1, dtype=np.float64) / ngrid
    padded = np.empty((ngrid + 1, ngrid + 1, ngrid + 1), dtype=np.float64)
    padded[:ngrid, :ngrid, :ngrid] = values
    padded[ngrid, :ngrid, :ngrid] = values[0]  # 复制 f = 0 的节点值（值周期）
    padded[:, ngrid, :ngrid] = padded[:, 0, :ngrid]
    padded[:, :, ngrid] = padded[:, :, 0]
    interpolator = RegularGridInterpolator((nodes, nodes, nodes), padded, method="cubic")
    interpolator._spline = interpolator._construct_spline("cubic", solver=spsolve)
    return interpolator


def test_grid_interpolator_matches_scipy_tensor_product():
    """与 scipy not-a-knot 张量积逐点对照（容差 1e-10；直接解法器口径实测 ≈ 3e-15）。"""
    cell = _TRICLINIC_CELL
    ngrid = 16
    values = _sample_periodic_grid(ngrid)
    handle = adm.pw.PeriodicGridInterpolator(values, cell)
    assert handle.component_count == 1
    assert (handle.ngrid_x, handle.ngrid_y, handle.ngrid_z) == (ngrid, ngrid, ngrid)

    fraction, points = _target_points(cell)
    got = adm.pw.interpolate_points(handle, points)
    assert got.shape == (fraction.shape[0],) and got.dtype == np.float64
    reference = _scipy_padded_tensor_spline(ngrid, values)(fraction)
    np.testing.assert_allclose(got, reference, rtol=0.0, atol=1e-10)
    # 解析场对照（16³ 实测最大误差 4.1e-3，含跨缝点；判据取 2e-2）。
    analytic = _periodic_field(fraction[:, 0], fraction[:, 1], fraction[:, 2])
    assert np.max(np.abs(got - analytic)) < 2e-2


def test_grid_interpolator_periodic_convergence_and_lattice_periodicity():
    """跨缝解析场 4 阶收敛（h 减半误差降 > 8× 实测 ≈ 21/29）+ 晶格平移值周期。"""
    cell = _TRICLINIC_CELL
    fraction, points = _target_points(cell)
    analytic = _periodic_field(fraction[:, 0], fraction[:, 1], fraction[:, 2])
    errors = []
    for ngrid in (8, 16, 32):
        handle = adm.pw.PeriodicGridInterpolator(_sample_periodic_grid(ngrid), cell)
        errors.append(float(np.max(np.abs(adm.pw.interpolate_points(handle, points) - analytic))))
    assert errors[0] / errors[1] > 8.0
    assert errors[1] / errors[2] > 8.0
    assert errors[2] < 1e-3

    handle = adm.pw.PeriodicGridInterpolator(_sample_periodic_grid(16), cell)
    base = adm.pw.interpolate_points(handle, points)
    for row in cell:  # r 与 r + a_i（晶格平移）一致
        shifted = adm.pw.interpolate_points(handle, points + row)
        np.testing.assert_allclose(shifted, base, rtol=0.0, atol=1e-10)


def test_grid_interpolator_complex_hand_computed_and_separate_components():
    """复场：手算小例（节点 exp(i2π fx) → {1, i, −1, −i}）+ 实/虚分别插值逐位对照。"""
    cell = np.diag([4.0, 4.0, 4.0])  # 4³ 网格、格距 1 Bohr
    angle = 2 * np.pi * np.arange(4, dtype=np.float64) / 4.0
    values = np.broadcast_to(
        (np.cos(angle) + 1j * np.sin(angle))[:, None, None], (4, 4, 4)
    ).copy()
    handle = adm.pw.PeriodicGridInterpolator(values, cell)
    assert handle.component_count == 2

    queries = np.array(
        [
            [0.0, 0.0, 0.0],    # frac_x = 0 ⇒ 1
            [1.0, 2.0, 3.0],    # frac_x = 0.25 ⇒ i
            [2.0, 0.0, 0.0],    # frac_x = 0.5 ⇒ −1
            [3.0, 1.0, 2.0],    # frac_x = 0.75 ⇒ −i
            [5.0, 0.0, 0.0],    # 跨缝：frac_x = 1.25 → 0.25 ⇒ i
            [-1.0, 0.0, 0.0],   # 负坐标：frac_x = −0.25 → 0.75 ⇒ −i
        ],
        dtype=np.float64,
    )
    expected = np.array([1.0, 1.0j, -1.0, -1.0j, 1.0j, -1.0j], dtype=np.complex128)
    got = adm.pw.interpolate_points(handle, queries)
    assert got.shape == (6,) and got.dtype == np.complex128
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)

    # 实/虚部分别插值：复场结果 == 两个实场句柄的结果（逐位）。
    ngrid = 16
    real_part = _sample_periodic_grid(ngrid)
    axes = np.arange(ngrid, dtype=np.float64) / ngrid
    imaginary_part = np.cos(
        2 * np.pi * np.meshgrid(axes, axes, axes, indexing="ij")[2]
    )
    complex_values = real_part + 1j * imaginary_part
    _, points = _target_points(_TRICLINIC_CELL)
    complex_result = adm.pw.interpolate_points(
        adm.pw.PeriodicGridInterpolator(complex_values, _TRICLINIC_CELL), points
    )
    real_result = adm.pw.interpolate_points(
        adm.pw.PeriodicGridInterpolator(real_part, _TRICLINIC_CELL), points
    )
    imaginary_result = adm.pw.interpolate_points(
        adm.pw.PeriodicGridInterpolator(imaginary_part.copy(), _TRICLINIC_CELL), points
    )
    assert np.array_equal(complex_result.real, real_result)
    assert np.array_equal(complex_result.imag, imaginary_result)
    # (n,) complex128 的内存布局即 (n, 2) 实虚交错。
    assert np.array_equal(
        complex_result.view(np.float64), np.column_stack((real_result, imaginary_result)).ravel()
    )


def test_grid_interpolator_owns_tables_and_returns_new_array():
    """句柄拥有自己的系数表（构造后改输入不影响）；出参新数组；空批合法。"""
    cell = _TRICLINIC_CELL
    values = _sample_periodic_grid(8)
    handle = adm.pw.PeriodicGridInterpolator(values, cell)
    _, points = _target_points(cell, count=64)
    before = adm.pw.interpolate_points(handle, points)
    values[:] = -12345.0  # 句柄持有建表拷贝（CubicSpline3D 系数表）：改原数组不影响结果
    after = adm.pw.interpolate_points(handle, points)
    assert np.array_equal(before, after)
    assert before.base is None  # 出参是新分配数组（不借用输入内存）
    assert not np.shares_memory(before, points)

    empty = adm.pw.interpolate_points(handle, np.zeros((0, 3), dtype=np.float64))
    assert empty.shape == (0,) and empty.dtype == np.float64


def test_grid_interpolator_rejects_bad_inputs():
    """负例：形状不符 / dtype 不符 / 非 C 连续 / cell 奇异或非有限 / 标量档边界。"""
    cell = _TRICLINIC_CELL
    values = _sample_periodic_grid(8)
    handle = adm.pw.PeriodicGridInterpolator(values, cell)
    points = np.zeros((4, 3), dtype=np.float64)

    # 每轴点数低于样条要求（pad+wrap 后 4 节点 = NOT_A_KNOT 下限 ⇒ 每轴 ≥ 3）。
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(_sample_periodic_grid(2), cell)
    # values 非 3-D / dtype 不符 / 非 numpy / 非 C 连续。
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(values.reshape(8, 64), cell)
    with pytest.raises(TypeError):
        adm.pw.PeriodicGridInterpolator(values.astype(np.float32), cell)
    with pytest.raises(TypeError):
        adm.pw.PeriodicGridInterpolator(values.tolist(), cell)
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(np.asfortranarray(values), cell)
    # cell 形状/dtype/非有限/奇异。
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(values, cell.reshape(3, 1, 3))
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(values, cell[0])  # cell 必须 (3,3)，一维行被拒
    with pytest.raises(TypeError):
        adm.pw.PeriodicGridInterpolator(values, cell.astype(np.float32))
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(values, np.asfortranarray(cell))
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(values, np.array([[2.0, 0, 0], [0, 2.0, 0], [2.0, 2.0, 0]]))
    bad_cell = cell.copy()
    bad_cell[0, 0] = np.nan
    with pytest.raises(ValueError):
        adm.pw.PeriodicGridInterpolator(values, bad_cell)
    # 目标点：形状 / dtype / 非 C 连续 / 非 numpy。
    with pytest.raises(ValueError):
        adm.pw.interpolate_points(handle, np.zeros((4, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        adm.pw.interpolate_points(handle, np.zeros(12, dtype=np.float64))
    with pytest.raises(TypeError):
        adm.pw.interpolate_points(handle, points.astype(np.float32))
    with pytest.raises(TypeError):
        adm.pw.interpolate_points(handle, points.tolist())
    with pytest.raises(ValueError):
        adm.pw.interpolate_points(handle, np.zeros((4, 6), dtype=np.float64)[:, ::2])
    # 句柄入参必须是 PeriodicGridInterpolator。
    with pytest.raises(TypeError):
        adm.pw.interpolate_points(points, points)


def test_grid_interpolator_releases_gil_in_setup_and_evaluate():
    """GIL 释放：构造期（建表）与求值期都放 GIL（背景 Python 线程在期间持续推进）。"""
    import threading

    cell = _TRICLINIC_CELL
    counter = [0]
    stop = threading.Event()

    def spin() -> None:
        while not stop.is_set():
            counter[0] += 1

    big_values = _sample_periodic_grid(40)  # 建表 ~10 ms
    worker = threading.Thread(target=spin)
    worker.start()
    try:
        before = counter[0]
        adm.pw.PeriodicGridInterpolator(big_values, cell)
        after = counter[0]
    finally:
        stop.set()
        worker.join()
    assert after - before > 1000, f"建表期 GIL 未释放（during={after - before}）"

    small_handle = adm.pw.PeriodicGridInterpolator(_sample_periodic_grid(8), cell)
    generator = np.random.default_rng(5)
    many_points = generator.random((1_000_000, 3)) * 4.0  # 求值 ~5–20 ms
    counter = [0]
    stop = threading.Event()
    worker = threading.Thread(target=spin)
    worker.start()
    try:
        before = counter[0]
        adm.pw.interpolate_points(small_handle, many_points)
        after = counter[0]
    finally:
        stop.set()
        worker.join()
    assert after - before > 1000, f"求值期 GIL 未释放（during={after - before}）"

