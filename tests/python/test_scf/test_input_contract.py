"""输入契约：单位换算 / 校验 / 序列化读回与 ``run_scf`` 拒绝越界输入。

原 ``test_scf.py`` "输入契约" 节的纯搬移；共享 helper / 常量见包级 :mod:`conftest`。
"""

import json

import numpy as np
import pytest

from adm.scf import prepare_input, read_input, run_scf

from .conftest import BOHR_PER_ANGSTROM, SI_LATTICE_ANGSTROM, diamond_cell, h_input, si_input
from .conftest import H_PP_PATH, PP_PATH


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
    # 多物种（ADR-0033 决策1）：``str`` pp_path 只允许单一物种，故本场景现在由**输入边界**
    # 拒绝（ValueError）——早于 ``_setup.py`` 的入口物种门（NotImplementedError，门未放开，
    # 本卡不碰；多物种 PP 装载/放行属 MS-03）。归属核实：该断言测的是 ``run_scf`` 调用链，
    # 但 prepare_input 在 read_upf/入口门之前，故错误类型随输入契约收紧而变。
    with pytest.raises(ValueError):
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


# ------------------------------------------------- 多物种输入契约（ADR-0033 决策1/2/3）

#: H+Si 异核体系（输入层用例：H 与 Si 的赝势路径不同即可，不含 SCF 物理）。
_HSI_SYMBOLS = ["H", "Si"]


def hsi_input(**overrides):
    """H+Si 两原子输入（H 在原点、Si 在 1/4 处；LDA-family 赝势对，ADR-0033 决策9 锚点）。"""
    atoms = {
        "symbols": list(_HSI_SYMBOLS),
        "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        "fractional": True,
    }
    return si_input(atoms=atoms, **overrides)


def _assert_species_consistent(config):
    """species_index ↔ species_symbols ↔ symbols 一致性 + dtype/shape 契约。"""
    index = config["species_index"]
    assert isinstance(index, np.ndarray) and index.dtype == np.int64
    assert index.shape == (len(config["symbols"]),)
    assert config["symbols"] == [config["species_symbols"][i] for i in index]
    assert len(config["pp_paths"]) == len(config["species_symbols"])
    assert list(dict.fromkeys(config["symbols"])) == config["species_symbols"]


def test_species_single_str_additive_keys():
    """``str`` pp_path：既有 ``pp_path`` 仍为 str，species 三键为退化值（ADR-0033 决策3）。"""
    config = prepare_input(si_input())
    assert isinstance(config["pp_path"], str)
    assert config["pp_path"] == str(PP_PATH)
    assert config["species_symbols"] == ["Si"]
    assert config["pp_paths"] == [str(PP_PATH)]
    assert np.array_equal(config["species_index"], np.zeros(_NATOM, dtype=np.int64))
    _assert_species_consistent(config)

    single = prepare_input(h_input())
    assert single["species_symbols"] == ["H"]
    assert single["pp_paths"] == [str(H_PP_PATH)]
    assert np.array_equal(single["species_index"], np.zeros(1, dtype=np.int64))
    _assert_species_consistent(single)


def test_species_nspecies1_existing_keys_bitwise_regression():
    """nspecies==1 全输出既有 13 键逐位回归（改动前基线快照的硬编码期望）。"""
    cell = diamond_cell(SI_LATTICE_ANGSTROM)
    config = prepare_input(si_input())
    expected = {
        "cell": cell * BOHR_PER_ANGSTROM,
        "atom_positions": (np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell)
        * BOHR_PER_ANGSTROM,
        "cell_angstrom": cell,
        "positions_angstrom": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
    }
    for key, value in expected.items():
        assert np.array_equal(config[key], value), key
    assert config["symbols"] == ["Si", "Si"]
    assert config["kmesh"] == [1, 1, 1]
    assert config["cutoff_hartree"] == 8.0
    assert config["xc"] == "lda_pz"
    assert config["pp_path"] == str(PP_PATH)
    assert config["nspin"] == 1 and config["uks"] is False and config["npol"] == 1
    assert config["initial_magnetization"] is None

    h = prepare_input(h_input())
    assert h["symbols"] == ["H"]
    assert h["cutoff_hartree"] == 12.0
    assert h["pp_path"] == str(H_PP_PATH)
    assert h["cell_angstrom"].shape == (3, 3) and h["atom_positions"].shape == (1, 3)


def test_species_list_multi_positional_mapping():
    """``list[str]``：位置对应 ``species_symbols``（符号首次出现序，dict.fromkeys 保序）。"""
    config = prepare_input(hsi_input(pp_path=[str(H_PP_PATH), str(PP_PATH)]))
    assert config["species_symbols"] == ["H", "Si"]
    assert config["pp_paths"] == [str(H_PP_PATH), str(PP_PATH)]
    assert np.array_equal(config["species_index"], np.array([0, 1], dtype=np.int64))
    assert not isinstance(config["pp_path"], str)  # 多物种 pp_path 键非 str（容器溯源）
    _assert_species_consistent(config)

    # 首次出现序决定 species 序：symbols=[Si, H, Si] ⇒ species_symbols=[Si, H]。
    ordered = prepare_input(
        si_input(
            atoms={
                "symbols": ["Si", "H", "Si"],
                "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
                "fractional": True,
            },
            pp_path=[str(PP_PATH), str(H_PP_PATH)],
        )
    )
    assert ordered["species_symbols"] == ["Si", "H"]
    assert ordered["pp_paths"] == [str(PP_PATH), str(H_PP_PATH)]
    assert np.array_equal(ordered["species_index"], np.array([0, 1, 0], dtype=np.int64))
    _assert_species_consistent(ordered)


def test_species_dict_multi_explicit_mapping():
    """``{symbol: path}``：显式映射；species 序仍由 symbols 派生，pp_paths 按该序取。"""
    config = prepare_input(
        hsi_input(pp_path={"Si": str(PP_PATH), "H": str(H_PP_PATH)})
    )
    assert config["species_symbols"] == ["H", "Si"]  # symbols 首现序，非 dict 插入序
    assert config["pp_paths"] == [str(H_PP_PATH), str(PP_PATH)]
    assert np.array_equal(config["species_index"], np.array([0, 1], dtype=np.int64))
    _assert_species_consistent(config)


def test_species_list_length_mismatch_raises():
    with pytest.raises(ValueError):  # 2 物种只给 1 条路径
        prepare_input(hsi_input(pp_path=[str(H_PP_PATH)]))
    with pytest.raises(ValueError):  # 1 物种给 2 条路径
        prepare_input(si_input(pp_path=[str(PP_PATH), str(PP_PATH)]))


def test_species_dict_mapping_inconsistency_raises():
    with pytest.raises(ValueError):  # 缺 Si 键
        prepare_input(hsi_input(pp_path={"H": str(H_PP_PATH)}))
    with pytest.raises(ValueError):  # 多余键（symbols 里没有 C）
        prepare_input(
            hsi_input(pp_path={"H": str(H_PP_PATH), "Si": str(PP_PATH), "C": str(PP_PATH)})
        )


def test_species_str_but_multiple_symbols_raises():
    with pytest.raises(ValueError):  # str pp_path 要求单物种
        prepare_input(hsi_input())


@pytest.mark.parametrize("pp_path", [None, 5, True, "", "   ", [], {}, [1], 3.5, {"H": 5}])
def test_species_rejects_illegal_pp_path(pp_path):
    with pytest.raises(ValueError):
        prepare_input(hsi_input(pp_path=pp_path))


@pytest.mark.parametrize("symbols", [["SI", "SI"], ["si", "si"], ["Si4", "Si4"], ["", ""], [7, 7]])
def test_species_rejects_noncanonical_symbols(symbols):
    """大小写变体 / 价态后缀 / 空 / 非字符串：边界明确 ValueError（不改物理）。"""
    with pytest.raises(ValueError):
        prepare_input(si_input(atoms={"symbols": symbols, "positions": [[0, 0, 0], [0, 0, 1]]}))


def test_species_symbols_are_stripped_at_boundary():
    config = prepare_input(
        si_input(atoms={"symbols": ["Si ", " Si"], "positions": [[0, 0, 0], [0, 0, 1]]})
    )
    assert config["symbols"] == ["Si", "Si"]
    assert config["species_symbols"] == ["Si"]
    assert config["pp_paths"] == [str(PP_PATH)]
    _assert_species_consistent(config)


def test_read_input_passes_species_keys(tmp_path):
    payload = hsi_input(pp_path={"H": str(H_PP_PATH), "Si": str(PP_PATH)})
    payload["cell"] = np.asarray(payload["cell"]).tolist()
    path = tmp_path / "hsi.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    config = read_input(path)
    assert config["species_symbols"] == ["H", "Si"]
    assert config["pp_paths"] == [str(H_PP_PATH), str(PP_PATH)]
    assert np.array_equal(config["species_index"], np.array([0, 1], dtype=np.int64))

