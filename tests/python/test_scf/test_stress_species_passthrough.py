"""应力 FD/ASE 层的多物种透传 + spin 键缺口（任务卡 backlog/MS-10，ADR-0033 决策3/9、A19）。

被测（**只做透传，不改数值**）：

- :func:`adm.scf.stress.calc_stress` 的可选 ``input_options`` 加法扩展：缺省 ⇒ 输入 dict 与既有
  6 键逐位相同；给出 ⇒ 追加并入（自旋键 ``nspin`` / ``uks`` / ``npol`` /
  ``initial_magnetization``）。
- :class:`adm.ase.Calculator` 的 ``pp_path`` 多态保留（不再 ``str`` 强转破坏 ``list`` / ``dict``）
  与 ``input_options`` 透传到 ``run_scf`` 及应力注入点。

期望值来源（**不跑真 SCF**，与 :mod:`test_stress` 的注入核探针同一模式）：

1. 注入核捕获传给 ``run_scf`` 的输入 dict，再经**边界** :func:`adm.scf.input.prepare_input`
   归一化，断言 ``pp_paths`` / ``species_index`` / ``species_symbols`` 与自旋键正确到达。
   这样绕开流级守卫（MS-11 移除），不付 12 次 SCF 的成本。
2. 抗变异：把正确 dict 人为改回旧缺陷（``str`` 强转多物种 ``pp_path`` / 漏转发自旋键 /
   ``pp_path`` 顺序错位），``prepare_input`` 必须给出显著不同的结果或直接报错。
3. ``nspecies == 1`` 逐位的数值回归由 :mod:`test_stress` 的既有锚点（Si 金刚石、tol 1e-11）
   覆盖；本文件只钉住缺省输入 dict 的键集合与自旋缺省 ``nspin=1``。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_stress_species_passthrough.py
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import calc_stress, prepare_input  # noqa: E402

from .conftest import H_PP_PATH, PP_PATH  # noqa: E402

ase = pytest.importorskip("ase", reason="adm.ase 需要 ASE（micromamba install -n abk-py ... ase）")
from ase import Atoms  # noqa: E402

from adm.ase import Calculator  # noqa: E402

CUTOFF = 8.0  # Hartree（与 test_stress.py 同一配置）
STRAIN_STEP = 1e-3
MIXED_SYMBOLS = ["H", "Si"]
SPIN_KEYS = {"nspin": 2, "uks": True, "npol": 1, "initial_magnetization": [0.5, -0.5]}


def mixed_pp_path() -> dict[str, str]:
    """H+Si 显式映射（ADR-0033 决策9 的 LDA-family 异核对）。"""
    return {"H": str(H_PP_PATH), "Si": str(PP_PATH)}


def mixed_pp_list() -> list[str]:
    """``list[str]`` 按 ``species_symbols``（H 首现序）位置对应。"""
    return [str(H_PP_PATH), str(PP_PATH)]


def mixed_geometry() -> tuple[np.ndarray, np.ndarray]:
    """简单立方盒里放 H + Si（只需非退化几何；注入核不读能量）。"""
    cell = np.diag([4.0, 4.0, 4.0])
    positions = np.array([[0.5, 0.5, 0.5], [2.0, 2.0, 2.0]], dtype=np.float64)
    return cell, positions


def si_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Si 金刚石（与 test_stress.py 同几何，只用于缺省逐位键检查）。"""
    half = 5.43 / 2.0
    cell = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    return cell, np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


def capture_kernel(records: list[dict]) -> object:
    """注入核：记录输入 dict（不跑 SCF），返回常数能量让 FD 走完 12 次。"""

    def kernel(data: dict, **kwargs: object) -> dict:
        records.append(dict(data))
        return {"free_energy": 0.0, "converged": True, "n_iterations": 1}

    return kernel


def run_capture(
    pp_path: object,
    symbols: list[str],
    input_options: dict | None = None,
) -> list[dict]:
    """跑一遍 ``calc_stress``（注入核），返回 12 次捕获的输入 dict。"""
    cell, positions = mixed_geometry()
    records: list[dict] = []
    calc_stress(
        cell,
        positions,
        symbols,
        kmesh=[1, 1, 1],
        cutoff=CUTOFF,
        xc="lda_pz",
        pp_path=pp_path,
        strain_step=STRAIN_STEP,
        run_scf_kernel=capture_kernel(records),
        input_options=input_options,
    )
    assert len(records) == 12  # 6 个 Voigt 分量 × ±h
    return records


# --- 多物种 pp_path 透传（calc_stress）-----------------------------------------------


def test_calc_stress_forwards_multispecies_list():
    """``pp_path=list`` + 全符号列表原样进输入 dict，边界派生正确的 species 元数据。"""
    pp_path = mixed_pp_list()
    records = run_capture(pp_path, MIXED_SYMBOLS)
    for data in records:
        assert data["pp_path"] == pp_path
        assert data["atoms"]["symbols"] == MIXED_SYMBOLS
    config = prepare_input(records[0])
    assert config["species_symbols"] == MIXED_SYMBOLS
    assert config["pp_paths"] == pp_path
    np.testing.assert_array_equal(config["species_index"], np.array([0, 1], dtype=np.int64))


def test_calc_stress_forwards_multispecies_dict():
    """``pp_path={symbol: path}`` 原样透传（键值由边界校验映射一致）。"""
    pp_path = mixed_pp_path()
    records = run_capture(pp_path, MIXED_SYMBOLS)
    for data in records:
        assert data["pp_path"] == pp_path
    config = prepare_input(records[0])
    assert config["pp_paths"] == [pp_path["H"], pp_path["Si"]]
    assert config["species_symbols"] == MIXED_SYMBOLS


# --- spin 键透传（calc_stress）-------------------------------------------------------


def test_calc_stress_forwards_spin_keys():
    """``input_options`` 的自旋键并入输入 dict，经边界归一化后 ``nspin=2`` 生效。"""
    records = run_capture(mixed_pp_list(), MIXED_SYMBOLS, input_options=dict(SPIN_KEYS))
    for data in records:
        assert data["nspin"] == 2
        assert data["uks"] is True
        assert data["npol"] == 1
        np.testing.assert_array_equal(data["initial_magnetization"], [0.5, -0.5])
    config = prepare_input(records[0])
    assert config["nspin"] == 2
    assert config["uks"] is True
    assert config["npol"] == 1
    np.testing.assert_allclose(config["initial_magnetization"], [0.5, -0.5])


def test_calc_stress_default_is_six_keys_and_nspin1():
    """缺省 ``input_options`` ⇒ 输入 dict 仍恰好 6 键、``nspin=1``（逐位退化）。"""
    cell, positions = si_geometry()
    records: list[dict] = []
    baseline = calc_stress(
        cell,
        positions,
        ["Si", "Si"],
        kmesh=[1, 1, 1],
        cutoff=CUTOFF,
        xc="lda_pz",
        pp_path=str(PP_PATH),
        strain_step=STRAIN_STEP,
        run_scf_kernel=capture_kernel(records),
        input_options=None,
    )
    assert baseline.shape == (3, 3)
    expected_keys = {"cell", "atoms", "kmesh", "cutoff", "xc", "pp_path"}
    for data in records:
        assert set(data) == expected_keys
        assert data["pp_path"] == str(PP_PATH)
        assert data["atoms"]["symbols"] == ["Si", "Si"]
        assert data["kmesh"] == [1, 1, 1]
        assert data["cutoff"] == CUTOFF
        assert data["xc"] == "lda_pz"
    config = prepare_input(records[0])
    assert config["nspin"] == 1
    assert config["uks"] is False
    assert config["npol"] == 1
    assert config["initial_magnetization"] is None
    assert config["species_symbols"] == ["Si"]
    assert config["pp_paths"] == [str(PP_PATH)]


def test_calc_stress_rejects_geometry_override():
    """``input_options`` 不得篡改有限差分负责的几何键（防静默改变应变拓扑）。"""
    cell, positions = mixed_geometry()
    with pytest.raises(ValueError, match="input_options"):
        calc_stress(
            cell,
            positions,
            MIXED_SYMBOLS,
            kmesh=[1, 1, 1],
            cutoff=CUTOFF,
            xc="lda_pz",
            pp_path=mixed_pp_list(),
            run_scf_kernel=capture_kernel([]),
            input_options={"cell": np.eye(3) * 9.0},
        )


# --- 抗变异（旧缺陷在边界必须显形）---------------------------------------------------


def test_str_coerced_multispecies_pp_path_is_detected():
    """``str(pp_path)`` 会毁掉 list 多态；边界对单路径多物种必须报错，而正确 list 通过。"""
    records = run_capture(mixed_pp_list(), MIXED_SYMBOLS)
    assert prepare_input(records[0])["pp_paths"] == mixed_pp_list()
    mutated = dict(records[0])
    mutated["pp_path"] = str(mixed_pp_list())
    assert isinstance(mutated["pp_path"], str)
    with pytest.raises(ValueError, match="single path but atoms.symbols has 2 species"):
        prepare_input(mutated)


def test_dropped_spin_keys_fall_back_to_nspin1():
    """漏转发自旋键 ⇒ 边界回到 ``nspin=1``（与请求的 ``nspin=2`` 显著不同）。"""
    records = run_capture(mixed_pp_list(), MIXED_SYMBOLS, input_options=dict(SPIN_KEYS))
    assert prepare_input(records[0])["nspin"] == 2
    mutated = dict(records[0])
    for key in SPIN_KEYS:
        mutated.pop(key)
    assert prepare_input(mutated)["nspin"] == 1


def test_swapped_pp_path_order_misassigns_species():
    """``pp_path`` 顺序错位 ⇒ ``pp_paths`` 与物种序不一致（边界不会猜测修正）。"""
    records = run_capture(mixed_pp_list(), MIXED_SYMBOLS)
    correct = prepare_input(records[0])
    assert correct["pp_paths"] == mixed_pp_list()
    mutated = dict(records[0])
    mutated["pp_path"] = mixed_pp_list()[::-1]
    wrong = prepare_input(mutated)
    assert wrong["pp_paths"] == mixed_pp_list()[::-1]
    assert wrong["pp_paths"] != correct["pp_paths"]
    np.testing.assert_array_equal(wrong["species_index"], correct["species_index"])


# --- ASE 边界：pp_path 多态 + spin 键 ------------------------------------------------


def mixed_atoms() -> Atoms:
    cell, positions = mixed_geometry()
    return Atoms("HSi", positions=positions, cell=cell, pbc=True)


def test_ase_build_input_keeps_pp_path_polymorphic():
    """``Calculator`` 不再 ``str`` 强转：list / dict / str 三种多态原样到达输入 dict。"""
    atoms = mixed_atoms()
    for pp_path in (mixed_pp_list(), mixed_pp_path(), str(PP_PATH)):
        calculator = Calculator(cutoff=CUTOFF, pp_path=pp_path)
        assert calculator.pp_path is pp_path
        data = calculator.build_input(atoms)
        assert data["pp_path"] is pp_path


def test_ase_build_input_forwards_spin_keys():
    """``input_options`` 的 spin 键并入 ``build_input``（缺省逐位不含这些键）。"""
    atoms = mixed_atoms()
    plain = Calculator(cutoff=CUTOFF, pp_path=mixed_pp_list()).build_input(atoms)
    assert set(plain) == {"cell", "atoms", "kmesh", "cutoff", "xc", "pp_path"}
    with_spin = Calculator(
        cutoff=CUTOFF, pp_path=mixed_pp_list(), input_options=dict(SPIN_KEYS)
    ).build_input(atoms)
    for key, value in SPIN_KEYS.items():
        assert with_spin[key] == value
    config = prepare_input(with_spin)
    assert config["nspin"] == 2
    np.testing.assert_allclose(config["initial_magnetization"], [0.5, -0.5])


def install_fake_run_scf(monkeypatch: pytest.MonkeyPatch, seen: dict) -> None:
    """替换 ``adm.ase.run_scf``：把输入 dict 记进 ``seen``，返回零能量/零力（不跑 SCF）。"""

    def fake_run_scf(data: dict, **kwargs: object) -> dict:
        seen.update(data)
        return {
            "energy": 0.0,
            "free_energy": 0.0,
            "forces": np.zeros((2, 3), dtype=np.float64),
        }

    monkeypatch.setattr("adm.ase.run_scf", fake_run_scf)


def test_ase_forwards_spin_keys_to_run_scf_and_stress(monkeypatch: pytest.MonkeyPatch):
    """``calculate`` 把同一份 spin 键同时交给 ``run_scf`` 与应力注入点（pp_path 也保持 list）。"""
    seen: dict = {}
    install_fake_run_scf(monkeypatch, seen)
    captured: list[dict] = []

    def fake_stress(
        cell: object,
        atom_positions: object,
        symbols: object,
        kmesh: object,
        cutoff: object,
        xc: object,
        pp_path: object,
        strain_step: object = None,
        scf_options: object = None,
        input_options: dict | None = None,
    ) -> np.ndarray:
        captured.append(
            {"pp_path": pp_path, "input_options": input_options, "symbols": symbols}
        )
        return np.zeros((3, 3), dtype=np.float64)

    calculator = Calculator(
        cutoff=CUTOFF,
        pp_path=mixed_pp_list(),
        input_options=dict(SPIN_KEYS),
        calc_stress_kernel=fake_stress,
    )
    atoms = mixed_atoms()
    atoms.calc = calculator
    stress = atoms.get_stress()
    assert stress.shape == (6,)
    assert seen["nspin"] == 2
    assert seen["pp_path"] == mixed_pp_list()
    assert len(captured) == 1
    assert captured[0]["pp_path"] == mixed_pp_list()
    assert captured[0]["input_options"] == SPIN_KEYS
    assert captured[0]["symbols"] == MIXED_SYMBOLS


def test_ase_default_does_not_pass_input_options(monkeypatch: pytest.MonkeyPatch):
    """缺省 ``input_options`` 时应力注入点收到旧契约（无该形参也能工作）。"""
    seen: dict = {}
    install_fake_run_scf(monkeypatch, seen)
    captured: list[dict] = []

    def old_contract_stress(
        cell: object,
        atom_positions: object,
        symbols: object,
        kmesh: object,
        cutoff: object,
        xc: object,
        pp_path: object,
        strain_step: object = None,
        scf_options: object = None,
    ) -> np.ndarray:
        captured.append({"pp_path": pp_path})
        return np.zeros((3, 3), dtype=np.float64)

    calculator = Calculator(
        cutoff=CUTOFF, pp_path=str(PP_PATH), calc_stress_kernel=old_contract_stress
    )
    atoms = Atoms(
        "Si2",
        positions=[[0.0, 0.0, 0.0], [1.35, 1.35, 1.35]],
        cell=np.diag([5.43, 5.43, 5.43]),
        pbc=True,
    )
    atoms.calc = calculator
    atoms.get_stress()
    assert len(captured) == 1
    assert captured[0]["pp_path"] == str(PP_PATH)
    assert set(seen) == {"cell", "atoms", "kmesh", "cutoff", "xc", "pp_path"}


# --- typing / 命名硬门 ---------------------------------------------------------------


def test_calc_stress_signature_is_fully_annotated():
    signature = inspect.signature(calc_stress)
    for name, parameter in signature.parameters.items():
        assert parameter.annotation is not inspect.Parameter.empty, name
    assert signature.return_annotation is not inspect.Signature.empty
    optional = signature.parameters["input_options"]
    assert optional.default is None


def test_ase_methods_are_fully_annotated():
    for function in (Calculator.__init__, Calculator.build_input, Calculator.calculate):
        signature = inspect.signature(function)
        for name, parameter in signature.parameters.items():
            if name == "self":
                continue
            assert parameter.annotation is not inspect.Parameter.empty, name
        assert signature.return_annotation is not inspect.Signature.empty


def test_new_identifiers_respect_underscore_limit():
    """RULES §3：新函数名 ``lstrip("_").count("_") <= 3``（含本次新增的透传入口）。"""
    for name in ("calc_stress", "calc_strained_geometry", "input_options", "build_input"):
        assert name.lstrip("_").count("_") <= 3, name
