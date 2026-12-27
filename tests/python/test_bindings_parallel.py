"""adm.parallel 绑定：T004 通讯域 / T005 FFT 网格划分 / T008 请求句柄（wave-2/01）。

本扩展只从 serial 构建产出（ADR-0014：Python 侧 comm 为 mock），故通讯域恒为单 rank；
划分表是 plain data，绑为可写的零拷贝 numpy 视图。
"""

import gc
import weakref

import numpy as np
import pytest

import adm


def test_serial_mock_domain():
    assert adm.parallel.has_mpi is False
    domain = adm.parallel.CommunicationDomain()
    assert (domain.rank, domain.size) == (0, 1)
    assert "rank=0" in repr(domain)


def test_split_and_duplicate_return_owned_domains():
    parent = adm.parallel.CommunicationDomain()
    child = adm.parallel.split_comm(parent, 0, 0)
    duplicate = adm.parallel.duplicate_comm(parent)
    assert (child.rank, child.size) == (0, 1)
    assert (duplicate.rank, duplicate.size) == (0, 1)
    del child, duplicate, parent
    gc.collect()  # 析构路径（owned 句柄释放）不得崩


def test_domain_handle_is_not_copyable():
    import copy

    domain = adm.parallel.CommunicationDomain()
    with pytest.raises(TypeError):
        copy.copy(domain)


def test_request_handle_is_empty_in_serial_build():
    request = adm.parallel.MpiRequest()
    assert request.is_active is False
    request.wait()
    request.wait()  # 重复调用安全
    assert request.is_active is False


def test_balanced_partition_tables():
    stick_len = [3, 1, 4, 1, 5]
    part = adm.parallel.build_fft_partition_balanced(stick_len, 8, 2, 0)

    assert part.ns_total == len(stick_len)
    assert (part.nrank, part.irank) == (2, 0)
    assert part.stick_owner.dtype == np.int32
    assert part.stick_owner.shape == (len(stick_len),)
    assert part.ns_per_rank.shape == (2,)
    assert int(part.ns_per_rank.sum()) == len(stick_len)
    assert int(part.ng_per_rank.sum()) == sum(stick_len)
    # z-slab 连续切段：8 层分给 2 rank → 4/4，前缀和起点 0
    assert part.nplane_per_rank.tolist() == [4, 4]
    assert part.plane_start.tolist() == [0, 4]
    assert part.ns_local == int(part.ns_per_rank[part.irank])
    assert adm.parallel.is_fft_partition_valid(part) is True


def test_contiguous_partition_splits_in_stick_order():
    part = adm.parallel.build_fft_partition_contiguous([1, 1, 1, 1], 4, 2, 1)
    assert part.stick_owner.tolist() == [0, 0, 1, 1]
    assert part.irank == 1
    assert part.ns_local == 2
    assert adm.parallel.is_fft_partition_valid(part) is True


def test_inherit_partition_keeps_smooth_owner():
    smooth = adm.parallel.build_fft_partition_contiguous([1, 1, 1, 1], 4, 2, 0)
    # 密集网格多一根新 stick（parent = -1），其余继承光滑网格的 owner。
    dense = adm.parallel.build_fft_partition_inherit([1, 1, 1, 1, 1], [-1, 0, 1, 2, 3], smooth, 8, 2, 0)

    assert dense.ns_total == 5
    assert dense.stick_owner.tolist()[1:] == smooth.stick_owner.tolist()
    assert adm.parallel.is_fft_partition_valid(dense) is True


def test_partition_tables_are_read_only_shared_memory():
    """零拷贝且只读（ADR-0072 D5）：视图 base 指回划分记录，就地写物理上被拒。"""
    part = adm.parallel.build_fft_partition_balanced([2, 2], 4, 1, 0)
    assert adm.parallel.is_fft_partition_valid(part) is True

    owner = part.stick_owner
    assert owner.base is part
    assert owner.ctypes.data == part.stick_owner.ctypes.data  # 同一驻留 C++ 存储
    assert owner.flags.writeable is False
    with pytest.raises(ValueError):
        owner[0] = 7
    assert adm.parallel.is_fft_partition_valid(part) is True


def test_partition_view_lifetime_is_tied_to_record():
    reference = weakref.ref(adm.parallel.build_fft_partition_balanced([1, 1], 4, 1, 0))
    gc.collect()
    assert reference() is None  # 无引用时立刻释放（RAII）


def test_invalid_partition_is_rejected():
    empty = adm.parallel.FftGridRankPartition()
    assert adm.parallel.is_fft_partition_valid(empty) is False

    hand_made = adm.parallel.FftGridRankPartition()
    hand_made.ns_total = 2
    hand_made.nrank = 1
    hand_made.irank = 0
    assert hand_made.ns_total == 2  # plain data：标量字段可读写
    assert adm.parallel.is_fft_partition_valid(hand_made) is False
