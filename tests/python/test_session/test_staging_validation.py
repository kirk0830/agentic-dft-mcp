"""价密度入参的长度/通道校验（26q / 修复 2）：长度 ≠ ``npt`` 必须在边界抛 ``ValueError``。

为什么（第一性原理审阅 REAL_BUG）：旧实现只校验维数与末轴通道数，``(npt+1,)`` 会静默穿过
布局桥按错长度取值；错误必须停在边界并报出实际/期望长度（含 MCP 层不再盲目 ``reshape(-1)``）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.session import calc_vh_vloc_vxc
from adm.session._layout import mesh_point_count
from adm.session._staging import _check_density_channels
from si_fixtures import SI_POSITIONS_BOHR, SI_SPECIES_INDEX

NPT = 16


def test_check_density_channels_accepts_expected_shapes() -> None:
    density, nspin = _check_density_channels(np.zeros(NPT), NPT)
    assert density.shape == (NPT,) and nspin == 1
    density, nspin = _check_density_channels(np.zeros((NPT, 1)), NPT)
    assert density.shape == (NPT, 1) and nspin == 1
    density, nspin = _check_density_channels(np.zeros((NPT, 2)), NPT)
    assert density.shape == (NPT, 2) and nspin == 2


@pytest.mark.parametrize(
    "shape",
    [(NPT - 1,), (NPT + 1,), (NPT - 1, 2), (NPT + 1, 2), (NPT, 3), (1, NPT, 1)],
)
def test_check_density_channels_rejects_bad_length_or_channels(shape) -> None:
    with pytest.raises(ValueError) as excinfo:
        _check_density_channels(np.zeros(shape), NPT)
    assert str(NPT) in str(excinfo.value)


def test_calc_vh_vloc_vxc_rejects_wrong_density_length(si_resident) -> None:
    session = si_resident["session"]
    npt = mesh_point_count(session)
    with pytest.raises(ValueError) as excinfo:
        calc_vh_vloc_vxc(
            session,
            np.zeros(npt + 1),
            [si_resident["pseudopotential"]],
            SI_SPECIES_INDEX,
            SI_POSITIONS_BOHR,
        )
    message = str(excinfo.value)
    assert str(npt + 1) in message and str(npt) in message
