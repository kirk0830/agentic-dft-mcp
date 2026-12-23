"""PP 数据袋装配 + 逐物种校验（任务卡 backlog/MS-03，ADR-0033 决策1/2/3）。

被测（Python 驱动层）：

- ``driver._driver``：``species = [read_upf(path) for path in config["pp_paths"]]``（袋序 ==
  ``species_symbols`` 序）→ ``_validate_species_bag`` → 下游数值流经 ``species`` +
  ``config["species_index"]`` 逐物种装配（MS-04..MS-10 已全部多物种化，MS-11 移除流级单物种守卫）。
- ``driver._setup``：``_validate_pp_content``（单 PP 内容门：NC / 泛函同族 / PP_LOCAL / PP_DIJ）
  与 ``_validate_species_bag``（长度对齐 + 逐 i 元素匹配 + 逐 PP 内容门）。

核心硬门（ADR-0033 决策3「退化由构造成立」）：``nspecies==1`` 时袋恰 1 元素、``species[0]`` 以
与今日相同参数/调用序喂 flow helpers ⇒ 全链路 ``run`` 与 ``git show HEAD`` 版逐位相同
（能量/力/密度/谱/轨迹 ``array_equal``，不是容差）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_pp_species_bag.py
"""

import importlib
import inspect
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import prepare_input, run  # noqa: E402
# ``adm.scf`` 命名空间把 ``run`` 绑成函数，子包须经 importlib 取模块对象。
driver_module = importlib.import_module("adm.scf.driver._driver")  # noqa: E402
from adm.scf.driver._setup import (  # noqa: E402
    _validate_pp_content,
    _validate_species_bag,
)

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 已验收的 H+Si 输入 helper)

#: H 自旋 SCF 的展宽（单电子开壳层；同 ``test_spin_magnetization``）。
H_SMEARING_SIGMA = 0.005


# --------------------------------------------------------------------- 递归逐位比较 helper


def _assert_pp_equal(actual, expected):
    """``read_upf`` 返回的自包含 dict 逐层逐位比较（header/mesh/beta/dij/local/nlcc/rhoatom）。"""
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _assert_pp_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_pp_equal(actual_item, expected_item)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert np.array_equal(actual, expected)
    else:
        assert actual == expected


# ------------------------------------------------------- HEAD 版 run（逐位回归基线）


def _git_show(relative_path):
    return subprocess.run(
        ["git", "show", f"HEAD:{relative_path}"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _git_head_driver_module(filename: str) -> str:
    """HEAD 树里驱动子模块的路径（**按文件名定位**：包目录名会随改名波次变，不写死）。"""
    listing = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "--", "python/adm/scf"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    matches = [p for p in listing if Path(p).name == filename and len(Path(p).parts) == 5]
    assert len(matches) == 1, matches
    return matches[0]


def _load_head_run():
    """加载 MS-03 之前的 ``_driver.py`` + ``_setup.py`` + ``_forces.py``（逐位回归基线）。

    HEAD 版驱动的相对导入（``from ._setup import ...`` / ``from ._forces import
    _calc_hellmann_feynman_forces``）需要解析到 HEAD 版模块，故执行期间用临时模块遮蔽这两个
    名字；其余步骤模块（``_density``/``_energy``/...）直接复用当前版本。MS-08a 改了
    ``_forces`` 的装配函数签名，HEAD 驱动 + HEAD 装配 + 当前 ``calc_forces``（19 位置参缺省
    ``species_index``）才是旧基线。
    """
    setup_source = _git_show(_git_head_driver_module("_setup.py"))
    forces_source = _git_show(_git_head_driver_module("_forces.py"))
    driver_source = _git_show(_git_head_driver_module("_driver.py"))

    head_setup = types.ModuleType("adm.scf.driver._head_setup")
    head_setup.__package__ = "adm.scf.driver"
    exec(compile(setup_source, "HEAD:_setup.py", "exec"), head_setup.__dict__)

    head_forces = types.ModuleType("adm.scf.driver._head_forces")
    head_forces.__package__ = "adm.scf.driver"
    exec(compile(forces_source, "HEAD:_forces.py", "exec"), head_forces.__dict__)

    head_driver = types.ModuleType("adm.scf.driver._head_driver")
    head_driver.__package__ = "adm.scf.driver"
    shadowed_setup = sys.modules["adm.scf.driver._setup"]
    shadowed_forces = sys.modules["adm.scf.driver._forces"]
    sys.modules["adm.scf.driver._setup"] = head_setup
    sys.modules["adm.scf.driver._forces"] = head_forces
    try:
        exec(compile(driver_source, "HEAD:_driver.py", "exec"), head_driver.__dict__)
    finally:
        sys.modules["adm.scf.driver._setup"] = shadowed_setup
        sys.modules["adm.scf.driver._forces"] = shadowed_forces
    # 驱动入口名随改名波次变（HEAD 侧可能是旧名）：按「本模块定义的唯一 ``run*`` 函数」取。
    entries = [
        value
        for key, value in vars(head_driver).items()
        if key.startswith("run") and inspect.isfunction(value)
    ]
    assert len(entries) == 1, entries
    return entries[0]


HEAD_RUN = _load_head_run()


def _si_case():
    return {"data": si_input(), "max_iter": 200}


def _h_spin_case():
    return {
        "data": h_input(nspin=2, initial_magnetization=[1.0]),
        "max_iter": 200,
        "smearing_sigma": H_SMEARING_SIGMA,
    }


CASES = {"si": _si_case(), "h_spin": _h_spin_case()}

#: 逐位硬门覆盖的返回键（能量 / 力 / 密度 / 谱 / 轨迹 / 占据 / 电荷 / 能项）。
_BITWISE_KEYS = (
    "energy",
    "free_energy",
    "entropy",
    "fermi_energy",
    "energy_terms",
    "forces",
    "evals",
    "occupation",
    "rho_grid",
    "rho_spin",
    "total_moment",
    "drho_history",
    "energy_history",
    "n_iterations",
    "converged",
    "charge",
    "n_electrons",
)


def _assert_results_bitwise_equal(actual, expected):
    for key in _BITWISE_KEYS:
        if isinstance(expected[key], (np.ndarray, list, dict, tuple)):
            _assert_pp_equal(actual[key], expected[key])
        else:
            assert actual[key] == expected[key], key


@pytest.mark.slow
@pytest.mark.parametrize("name", ["si", "h_spin"])
def test_nspecies1_full_chain_is_bitwise_identical_to_head(name):
    """核心硬门：``nspecies==1`` 全链路 ``run`` 与 HEAD 版逐位相同（array_equal）。"""
    case = CASES[name]
    kwargs = {"max_iter": case["max_iter"]}
    if "smearing_sigma" in case:
        kwargs["smearing_sigma"] = case["smearing_sigma"]
    actual = run(case["data"], **kwargs)
    expected = HEAD_RUN(case["data"], **kwargs)
    assert actual["converged"] is True
    _assert_results_bitwise_equal(actual, expected)


# --------------------------------------------------------------- 袋装配（单物种 / 多物种）


class _CaptureStop(Exception):
    """从注入点提前跳出 ``run``（只为截获袋/喂流的赝势，不跑数值循环）。"""


def test_single_species_bag_is_one_read_upf_element(monkeypatch):
    """单物种袋恰 1 元素，且喂 flow helpers 的 ``species[0]`` == ``read_upf(pp_path)``。"""
    captured = {}

    def capture_geometry(config, species, species_index, calc_vloc):
        captured["pp"] = species[0]
        raise _CaptureStop

    monkeypatch.setattr(driver_module, "_setup_geometry", capture_geometry)
    with pytest.raises(_CaptureStop):
        run(si_input())
    pp = captured["pp"]
    _assert_pp_equal(pp, read_upf(PP_PATH))
    assert pp["header"]["element"] == "Si"
    assert float(pp["header"]["z_valence"]) == 4.0
    assert pp["mesh"]["r"].shape == (1141,)
    assert pp["nlcc"] is not None


def _capture_bag(monkeypatch, data):
    """在逐物种校验处截获驱动装配的袋（校验照常执行，之后由 spy 自抛中止，不跑 SCF）。"""
    captured = []
    real_validator = _validate_species_bag

    def spy(species, config):
        real_validator(species, config)
        captured.append(species)
        raise _CaptureStop

    monkeypatch.setattr(driver_module, "_validate_species_bag", spy)
    with pytest.raises(_CaptureStop):
        run(data)
    return captured[0]


def test_multi_species_bag_matches_read_upf_in_species_symbol_order(monkeypatch):
    """``list[str]`` 多物种：袋 == ``[read_upf(H), read_upf(Si)]``（各 mesh/z/core 逐位）。"""
    bag = _capture_bag(
        monkeypatch, hsi_input(pp_path=[str(H_PP_PATH), str(PP_PATH)])
    )
    assert len(bag) == 2
    _assert_pp_equal(bag[0], read_upf(H_PP_PATH))
    _assert_pp_equal(bag[1], read_upf(PP_PATH))
    assert bag[0]["header"]["element"] == "H"
    assert bag[0]["mesh"]["r"].shape == (1180,)
    assert float(bag[0]["header"]["z_valence"]) == 1.0
    assert bag[0]["nlcc"] is None  # H.LDA.UPF: core_correction=F
    assert bag[1]["header"]["element"] == "Si"
    assert bag[1]["mesh"]["r"].shape == (1141,)
    assert float(bag[1]["header"]["z_valence"]) == 4.0
    assert bag[1]["nlcc"] is not None  # Si.pz-n-nc.UPF: core_correction=T


def test_dict_pp_path_bag_follows_species_symbol_first_seen_order(monkeypatch):
    """``{symbol: path}``：袋按 ``species_symbols``（symbols 首现序）而非 dict 插入序。"""
    bag = _capture_bag(
        monkeypatch,
        hsi_input(pp_path={"Si": str(PP_PATH), "H": str(H_PP_PATH)}),
    )
    assert [pp["header"]["element"] for pp in bag] == ["H", "Si"]


# ------------------------------------------------------------- 逐物种校验（内容门 + 元素映射）


def _copy_pp(path):
    """读一份 PP（每次调用是新 dict）；改嵌套字段前先复制该层，避免共享状态。"""
    return read_upf(path)


@pytest.mark.parametrize("xc", ["pbe"])
def test_pp_content_gate_rejects_functional_mismatch(xc):
    with pytest.raises(ValueError, match="does not match"):
        _validate_pp_content(_copy_pp(PP_PATH), xc)


def test_pp_content_gate_rejects_missing_local_and_dij():
    pp = _copy_pp(PP_PATH)
    pp["local"] = None
    with pytest.raises(ValueError, match="PP_LOCAL"):
        _validate_pp_content(pp, "lda_pz")

    pp = _copy_pp(PP_PATH)
    pp["nonlocal"] = dict(pp["nonlocal"])
    pp["nonlocal"]["dij"] = None
    with pytest.raises(ValueError, match="PP_DIJ"):
        _validate_pp_content(pp, "lda_pz")


def test_pp_content_gate_rejects_non_norm_conserving():
    pp = _copy_pp(PP_PATH)
    pp["header"] = dict(pp["header"])
    pp["header"]["pseudo_type"] = "US"
    with pytest.raises(NotImplementedError, match="norm-conserving NC"):
        _validate_pp_content(pp, "lda_pz")


def test_species_bag_rejects_element_symbol_mismatch():
    """Si 物种配 H 赝势：逐 i 元素失配 → ValueError（不静默错配）。"""
    config = prepare_input(si_input())
    with pytest.raises(ValueError, match="pseudopotential element"):
        _validate_species_bag([_copy_pp(H_PP_PATH)], config)


def test_species_bag_rejects_length_mismatch():
    config = prepare_input(si_input())
    with pytest.raises(ValueError, match="pseudopotential species"):
        _validate_species_bag([], config)


def test_run_rejects_swapped_multi_species_paths():
    """合法多物种输入但路径序错：逐物种元素匹配在数值流之前拒绝（ValueError）。"""
    with pytest.raises(ValueError, match="pseudopotential element"):
        run(hsi_input(pp_path=[str(PP_PATH), str(H_PP_PATH)]))


def test_single_species_validation_error_semantics_preserved():
    """单物种既有语义保留：元素不符 / 泛函失配仍是 ``ValueError``（不经物种数守卫）。"""
    with pytest.raises(ValueError):
        run(
            si_input(
                atoms={
                    "symbols": ["C", "C"],
                    "positions": [[0, 0, 0], [0.25, 0.25, 0.25]],
                    "fractional": True,
                }
            )
        )
    with pytest.raises(ValueError, match="does not match"):
        run(si_input(xc="pbe"))


# ----------------------------------------------- 多物种流级守卫已移除（MS-11 端到端放开）


@pytest.mark.slow
def test_multi_species_completes():
    """合法多物种（list / dict pp_path）装载 + 校验后**跑到底**（不再 NotImplementedError）。

    端到端物理硬门（收敛/电荷/ΣF/力应力 FD）见 :mod:`test_force_fd_multispecies` /
    :mod:`test_stress_fd_multispecies`；这里只钉
    守卫已移除这一件事，故用默认（小）截断控制成本。
    """
    for pp_path in (
        [str(H_PP_PATH), str(PP_PATH)],
        {"H": str(H_PP_PATH), "Si": str(PP_PATH)},
    ):
        result = run(
            hsi_input(pp_path=pp_path, nspin=2),
            max_iter=200,
            smearing_sigma=0.02,
        )
        assert result["converged"] is True
        assert np.all(np.isfinite(result["forces"]))
        assert result["charge"] == pytest.approx(5.0, abs=1e-8)
