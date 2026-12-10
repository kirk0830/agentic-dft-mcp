"""adm.geometry 绑定：T001 实空间 / T002 倒空间剖分方案（wave-2/01）。

两者都是零方法 plain data，绑定目标是"字段可读写 + 派生量走 free function"。
"""

import numpy as np
import pytest

import adm

LATTICE = [[5.0, 0.0, 0.0], [0.0, 5.1, 0.0], [0.0, 0.0, 5.2]]


def test_real_space_scheme_defaults():
    scheme = adm.geometry.RealSpacePartitionScheme()
    assert scheme.method == adm.geometry.RealSpacePartitionMethod.UNIFORM
    assert list(scheme.ngrid) == [0, 0, 0]
    assert [list(row) for row in scheme.lattice] == [[0.0] * 3] * 3


def test_real_space_scheme_field_roundtrip():
    scheme = adm.geometry.RealSpacePartitionScheme()
    scheme.ngrid = (4, 6, 8)
    scheme.lattice = LATTICE
    assert list(scheme.ngrid) == [4, 6, 8]
    assert [list(row) for row in scheme.lattice] == LATTICE
    assert adm.geometry.npt(scheme) == 4 * 6 * 8


def test_real_space_scheme_rejects_wrong_shape():
    scheme = adm.geometry.RealSpacePartitionScheme()
    with pytest.raises(TypeError):
        scheme.ngrid = (1, 2)
    with pytest.raises(TypeError):
        scheme.lattice = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def test_npt_is_free_function_not_method():
    scheme = adm.geometry.RealSpacePartitionScheme()
    scheme.ngrid = (2, 3, 5)
    assert adm.geometry.npt(scheme) == 30
    assert not hasattr(scheme, "npt")  # ADR-0009：派生量不挂到类型上


def test_reciprocal_scheme_field_roundtrip():
    scheme = adm.geometry.ReciprocalSpacePartitionScheme()
    scheme.lattice = LATTICE
    scheme.reciprocal_lattice = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]
    scheme.cutoff = 10.0

    assert [list(row) for row in scheme.lattice] == LATTICE
    assert [list(row) for row in scheme.reciprocal_lattice] == [
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
    ]
    assert scheme.cutoff == 10.0


@pytest.mark.parametrize(
    ("cutoff", "g_cart", "inside"),
    [
        (10.0, (0.0, 0.0, 0.0), True),
        (10.0, (4.0, 0.0, 0.0), True),  # |G|²/2 = 8 ≤ 10
        (10.0, (4.5, 0.0, 0.0), False),  # |G|²/2 = 10.125 > 10
        # 边界取二进制可精确表示的数值：判据是 |G|²/2 ≤ cutoff（取等号通过）。
        # 刻意避开 sqrt(20) 这类值，0.5*sqrt(20)^2 在浮点下略大于 10。
        (8.0, (4.0, 0.0, 0.0), True),
        (8.0, (0.0, 0.0, 4.0), True),
    ],
)
def test_is_inside_cutoff(cutoff, g_cart, inside):
    scheme = adm.geometry.ReciprocalSpacePartitionScheme()
    scheme.cutoff = cutoff
    assert adm.geometry.is_inside_cutoff(scheme, g_cart) is inside


def test_is_inside_cutoff_rejects_non_cartesian_triple():
    scheme = adm.geometry.ReciprocalSpacePartitionScheme()
    with pytest.raises(TypeError):
        adm.geometry.is_inside_cutoff(scheme, (1.0, 2.0))
