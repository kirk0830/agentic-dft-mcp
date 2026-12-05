"""输入契约：单位换算 / 校验 / 序列化读回与 ``run_scf`` 拒绝越界输入。

原 ``test_scf.py`` "输入契约" 节的纯搬移；共享 helper / 常量见包级 :mod:`conftest`。
"""

import json

import numpy as np
import pytest

from abk.scf import prepare_input, read_input, run_scf

from .conftest import BOHR_PER_ANGSTROM, SI_LATTICE_ANGSTROM, diamond_cell, si_input


# --------------------------------------------------------------------------- 输入契约


def test_prepare_input_units_and_validation(tmp_path):
    config = prepare_input(si_input())
    assert np.allclose(config["cell"], diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM)
    fractional = np.array([0.25, 0.25, 0.25])  # 相对于 5.43 Å fcc 原胞 → Å
    assert np.allclose(
        config["atom_positions"][1],
        fractional @ diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM,
    )

    path = tmp_path / "si.json"
    serializable = si_input()
    serializable["cell"] = np.asarray(serializable["cell"]).tolist()
    path.write_text(json.dumps(serializable), encoding="utf-8")
    assert np.allclose(read_input(path)["cell"], config["cell"])

    with pytest.raises(ValueError):
        prepare_input({key: value for key, value in si_input().items() if key != "cutoff"})
    # kmesh 自 wave-2/14 起支持任意全 MP 网格（ADR-0008）；非法网格才报错
    assert prepare_input(si_input(kmesh=[2, 2, 2]))["kmesh"] == [2, 2, 2]
    with pytest.raises(ValueError):
        prepare_input(si_input(kmesh=[0, 2, 2]))
    with pytest.raises(ValueError):
        prepare_input(si_input(kmesh=[2, 2]))
    with pytest.raises(NotImplementedError):
        prepare_input(si_input(xc="pbe"))


def test_run_scf_rejects_out_of_scope_inputs():
    with pytest.raises(ValueError):  # kmesh 必须是三个正整数（全 MP 网格本身已支持）
        run_scf(si_input(kmesh=[2, 0, 2]))
    with pytest.raises(NotImplementedError):  # 泛函不支持
        run_scf(si_input(xc="gga_pbe"))
    with pytest.raises(ValueError):  # 元素与赝势不符
        run_scf(si_input(atoms={"symbols": ["C", "C"], "positions": [[0, 0, 0], [0.25, 0.25, 0.25]], "fractional": True}))
    with pytest.raises(NotImplementedError):  # 多物种
        run_scf(si_input(atoms={"symbols": ["Si", "C"], "positions": [[0, 0, 0], [0.25, 0.25, 0.25]], "fractional": True}))
