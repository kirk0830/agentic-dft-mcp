"""Python 侧烟囱测试（wave-1/05）。

只验证 abk-py 环境本身可用：解释器、numpy/pybind11 可导入、pytest 插件（xdist）
能把用例分发到多个 worker。不依赖任何 C++ 绑定——pybind11 模块是后续任务卡的事。
"""

import numpy
import pybind11
import pytest


def test_import_numpy():
    assert numpy.__version__


def test_import_pybind11():
    assert pybind11.__version__


def test_arithmetic_identity():
    assert sum(range(10)) == 45
    assert 2**10 == 1024


def test_numpy_vector_sum():
    values = numpy.arange(8, dtype=numpy.float64)
    assert numpy.sum(values * 2.0) == pytest.approx(56.0)


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_partitioned_workers(count):
    # 多参数用例给了 xdist 做分发的最小素材（-n auto 时落到不同 worker）。
    assert count * count == count**2
