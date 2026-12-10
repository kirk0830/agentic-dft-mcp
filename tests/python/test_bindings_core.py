"""adm.core 绑定：T006 Buffer / T007 BufferView（wave-2/01，ADR-0014 零拷贝）。

覆盖：dtype 映射、零拷贝双向 roundtrip、view strides（元素 vs 字节）、只读视图、
越界/维数拒绝、lifetime（buffer 不得早于引用它的 numpy 视图释放）。

T007 BufferView 是非拥有 plain-data 结构，在 Python 侧的唯一物化形态是 strided ndarray
（`adm.core.make_view`），不另立视图类：numpy 已承担 strided 视图角色，多造一层
非拥有对象只会把 lifetime 风险搬进 Python。
"""

import gc
import weakref

import numpy as np
import pytest

import adm

BUFFERS = [
    pytest.param(adm.core.BufferFloat64, np.float64, "float64", id="float64"),
    pytest.param(adm.core.BufferComplex128, np.complex128, "complex128", id="complex128"),
]


@pytest.mark.parametrize(("factory", "dtype", "scalar_name"), BUFFERS)
def test_dtype_mapping(factory, dtype, scalar_name):
    buf = factory(3)
    assert buf.dtype == np.dtype(dtype)
    assert buf.scalar_name == scalar_name
    assert buf.numpy.dtype == np.dtype(dtype)
    assert buf.size == 3
    assert len(buf) == 3


@pytest.mark.parametrize(("factory", "dtype", "scalar_name"), BUFFERS)
def test_new_buffer_starts_zeroed(factory, dtype, scalar_name):
    buf = factory(4)
    assert np.all(buf.numpy == np.zeros(4, dtype=dtype))


def test_numpy_array_shares_cpp_memory():
    """零拷贝：两次取到的数组指向同一块 C++ 内存，任一侧写入另一侧都可见。"""
    buf = adm.core.BufferFloat64(6)
    first = buf.numpy
    second = buf.numpy
    assert first.ctypes.data == second.ctypes.data
    assert np.shares_memory(first, second)

    first[2] = 3.5
    assert second[2] == 3.5

    second[1:3] = [-1.0, -2.0]
    assert buf.numpy[1:3].tolist() == [-1.0, -2.0]


def test_numpy_view_holds_buffer_as_base():
    buf = adm.core.BufferFloat64(4)
    arr = buf.numpy
    assert arr.base is buf
    assert arr.flags.writeable


def test_complex_roundtrip_through_numpy():
    buf = adm.core.BufferComplex128(3)
    buf.numpy[:] = [1 + 2j, -3j, 4.5 - 0.25j]
    assert buf.numpy.tolist() == [1 + 2j, -3j, 4.5 - 0.25j]

    buf.numpy[2] = 9 - 1j
    assert buf.numpy[2] == 9 - 1j


def test_empty_buffer_gives_empty_array():
    buf = adm.core.BufferFloat64(0)
    arr = buf.numpy
    assert arr.shape == (0,)
    assert arr.size == 0


def test_view_shape_and_stride_are_byte_units():
    """C++ 侧 stride 以元素为单位，numpy 侧必须是字节：换算在绑定层一次完成。"""
    buf = adm.core.BufferFloat64(6)
    arr = adm.core.make_view(buf, [2, 3])

    assert arr.shape == (2, 3)
    assert arr.strides == (3 * 8, 8)
    assert np.shares_memory(arr, buf.numpy)
    assert arr.base is buf


def test_view_roundtrip_writes_into_cpp_buffer():
    buf = adm.core.BufferFloat64(6)
    arr = adm.core.make_view(buf, [2, 3])
    arr[1, 2] = 9.0
    assert buf.numpy[5] == 9.0

    buf.numpy[0] = -4.0
    assert arr[0, 0] == -4.0


def test_explicit_stride_maps_element_offsets():
    buf = adm.core.BufferFloat64(8)
    buf.numpy[:] = np.arange(8, dtype=np.float64)

    arr = adm.core.make_view(buf, [2, 2], [4, 1])
    assert arr.strides == (4 * 8, 8)
    assert arr[0, 0] == 0.0
    assert arr[1, 0] == 4.0
    assert arr[1, 1] == 5.0

    arr[1, 0] = -9.0
    assert buf.numpy[4] == -9.0


def test_complex_view_keeps_complex_dtype():
    buf = adm.core.BufferComplex128(4)
    buf.numpy[:] = [1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j]

    arr = adm.core.make_view(buf, [2, 2])
    assert arr.dtype == np.complex128
    assert arr.strides == (2 * 16, 16)
    assert arr.tolist() == [[1 + 1j, 2 + 2j], [3 + 3j, 4 + 4j]]


def test_view_can_be_read_only():
    buf = adm.core.BufferFloat64(4)
    buf.numpy[:] = [1.0, 2.0, 3.0, 4.0]

    writable = adm.core.make_view(buf, [4])
    assert writable.flags.writeable

    frozen = adm.core.make_view(buf, [4], read_only=True)
    assert not frozen.flags.writeable
    assert frozen.tolist() == [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValueError):
        frozen[0] = 7.0


def test_view_out_of_bounds_is_rejected():
    buf = adm.core.BufferFloat64(4)
    with pytest.raises(ValueError):
        adm.core.make_view(buf, [3, 3])  # 元素数 9 > 4
    with pytest.raises(ValueError):
        adm.core.make_view(buf, [2, 2], [3, 3])  # 最高偏移 6 > 3


def test_view_accepts_degenerate_zero_length_shape():
    buf = adm.core.BufferFloat64(16)
    arr = adm.core.make_view(buf, [0, 3])
    assert arr.shape == (0, 3)
    assert arr.size == 0


def test_view_rejects_bad_shape_or_stride_rank():
    buf = adm.core.BufferFloat64(64)
    with pytest.raises(ValueError):
        adm.core.make_view(buf, [])  # 0 维
    with pytest.raises(ValueError):
        adm.core.make_view(buf, [2, 2, 2, 2, 2])  # 超 BUFFER_VIEW_MAX_RANK
    with pytest.raises(ValueError):
        adm.core.make_view(buf, [2, 2], [1])  # stride 与 shape 长度不一致


def test_view_rejects_non_buffer_argument():
    with pytest.raises(TypeError):
        adm.core.make_view([0.0, 1.0, 2.0, 3.0], [2, 2])


def test_buffer_outlives_python_name_while_array_lives():
    """lifetime：numpy 数组以 Buffer 为 base，故 Buffer 不会早于数组析构。"""
    buf = adm.core.BufferFloat64(4)
    buf.numpy[:] = [1.0, 2.0, 3.0, 4.0]

    reference = weakref.ref(buf)
    arr = buf.numpy
    del buf
    gc.collect()

    assert reference() is not None
    assert reference() is arr.base
    assert arr.tolist() == [1.0, 2.0, 3.0, 4.0]
    arr[0] = 42.0
    assert arr[0] == 42.0

    del arr
    gc.collect()
    assert reference() is None  # 最后一个引用消失后才 RAII 释放


def test_view_outlives_python_buffer_name():
    """lifetime：make_view 产出的数组同样以 Buffer 为 base，视图不悬垂。"""
    buf = adm.core.BufferFloat64(4)
    arr = adm.core.make_view(buf, [2, 2])

    reference = weakref.ref(buf)
    del buf
    gc.collect()

    assert reference() is not None
    assert arr.base is reference()
    arr[1, 1] = 5.0
    assert arr[1, 1] == 5.0

    del arr
    gc.collect()
    assert reference() is None
