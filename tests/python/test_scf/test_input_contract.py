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
    # XC 白名单（BL-spin-08）：lda_pz（默认）与 pbe（GGA）接受，其余仍 NotImplementedError。
    assert prepare_input(si_input(xc="pbe"))["xc"] == "pbe"
    assert prepare_input(si_input())["xc"] == "lda_pz"
    with pytest.raises(NotImplementedError):
        prepare_input(si_input(xc="b88"))


def test_run_scf_rejects_out_of_scope_inputs():
    with pytest.raises(ValueError):  # kmesh 必须是三个正整数（全 MP 网格本身已支持）
        run_scf(si_input(kmesh=[2, 0, 2]))
    with pytest.raises(NotImplementedError):  # 泛函不支持
        run_scf(si_input(xc="gga_pbe"))
    with pytest.raises(ValueError):  # 元素与赝势不符
        run_scf(si_input(atoms={"symbols": ["C", "C"], "positions": [[0, 0, 0], [0.25, 0.25, 0.25]], "fractional": True}))
    with pytest.raises(NotImplementedError):  # 多物种
        run_scf(si_input(atoms={"symbols": ["Si", "C"], "positions": [[0, 0, 0], [0.25, 0.25, 0.25]], "fractional": True}))


# ------------------------------------------------------------ 自旋输入契约（ADR-0008/0032）

#: si_input() 的原子数（Si 金刚石双原子）。
_NATOM = 2


def test_spin_defaults_to_nonmagnetic_nspin1():
    """缺省自旋：nspin=1、uks=False、npol=1、无初始磁矩（现有非自旋键逐位不变）。"""
    baseline = prepare_input(si_input())
    assert baseline["nspin"] == 1
    assert baseline["uks"] is False
    assert baseline["npol"] == 1
    assert baseline["initial_magnetization"] is None
    # 显式 nspin=1 与缺省逐位一致。
    explicit = prepare_input(si_input(nspin=1))
    for key in ("cell", "atom_positions", "cell_angstrom", "positions_angstrom"):
        assert np.array_equal(explicit[key], baseline[key])
    assert explicit["nspin"] == 1 and explicit["initial_magnetization"] is None


@pytest.mark.parametrize("kwargs, nspin, uks", [
    ({"nspin": 2}, 2, True),
    ({"uks": True}, 2, True),
    ({"nspin": 2, "uks": True}, 2, True),
    ({"uks": False}, 1, False),
])
def test_spin_nspin2_and_uks_alias(kwargs, nspin, uks):
    config = prepare_input(si_input(**kwargs))
    assert config["nspin"] == nspin
    assert config["uks"] is uks
    assert config["npol"] == 1


@pytest.mark.parametrize("nspin", [0, 3, 4, -1, 1.5, "2", True])
def test_spin_rejects_invalid_nspin(nspin):
    with pytest.raises(ValueError):
        prepare_input(si_input(nspin=nspin))


def test_spin_rejects_noncollinear_npol():
    with pytest.raises(NotImplementedError):  # npol=2 非共线预留不实现
        prepare_input(si_input(npol=2))
    with pytest.raises(ValueError):  # npol 非正
        prepare_input(si_input(npol=0))


def test_spin_rejects_uks_nspin_inconsistency():
    with pytest.raises(ValueError):  # uks=True 但 nspin=1
        prepare_input(si_input(nspin=1, uks=True))
    with pytest.raises(ValueError):  # uks=False 但 nspin=2
        prepare_input(si_input(nspin=2, uks=False))
    with pytest.raises(ValueError):  # uks 非 bool
        prepare_input(si_input(uks="yes"))


def test_initial_magnetization_per_atom_and_unit():
    """每原子 (natom,) 磁矩（单位 μ_B）原样保留为 float64。"""
    config = prepare_input(si_input(nspin=2, initial_magnetization=[0.5, -0.5]))
    mag = config["initial_magnetization"]
    assert isinstance(mag, np.ndarray) and mag.dtype == np.float64
    assert mag.shape == (_NATOM,)
    assert np.array_equal(mag, np.array([0.5, -0.5]))


def test_initial_magnetization_scalar_broadcast():
    config = prepare_input(si_input(nspin=2, initial_magnetization=1.0))
    assert config["initial_magnetization"].shape == (_NATOM,)
    assert np.all(config["initial_magnetization"] == 1.0)


@pytest.mark.parametrize("value", [[0.1], [1.0, 2.0, 3.0], [np.nan, 0.0], [np.inf, 0.0]])
def test_initial_magnetization_rejects_bad_shape_or_nonfinite(value):
    with pytest.raises(ValueError):
        prepare_input(si_input(nspin=2, initial_magnetization=value))


def test_initial_magnetization_nspin1_must_be_nonmagnetic():
    assert prepare_input(si_input(initial_magnetization=[0.0, 0.0]))["initial_magnetization"].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):  # nspin=1 却给非零磁矩
        prepare_input(si_input(initial_magnetization=[0.1, 0.0]))


def test_read_input_passes_spin_keys(tmp_path):
    payload = si_input(nspin=2, initial_magnetization=[0.2, 0.3])
    payload["cell"] = np.asarray(payload["cell"]).tolist()
    path = tmp_path / "spin.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    config = read_input(path)
    assert config["nspin"] == 2 and config["uks"] is True
    assert np.allclose(config["initial_magnetization"], [0.2, 0.3])

