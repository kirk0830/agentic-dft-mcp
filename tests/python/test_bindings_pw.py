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

    mapping.g_index_glb[0] = 42  # 写入落在 C++ 存储上
    assert int(mapping.g_index_glb[0]) == 42
    assert int(mapping.g_index_glb[1]) == 1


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
    # f/g 标量档必须一致。
    with pytest.raises(TypeError):
        adm.pw.integrate_boxes(
            quadrature,
            points,
            weights,
            [np.ones(2, dtype=np.float64)],
            [np.ones(2, dtype=np.complex128)],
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
