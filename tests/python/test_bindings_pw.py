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
