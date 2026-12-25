"""PP 数据袋装配 + 逐物种校验（任务卡 backlog/MS-03，ADR-0033 决策1/2/3）。

被测（Python 驱动层）：

- ``driver._driver``：``species = [read_upf(path) for path in config["pp_paths"]]``（袋序 ==
  ``species_symbols`` 序）→ ``_validate_species_bag`` → 下游数值流经 ``species`` +
  ``config["species_index"]`` 逐物种装配（MS-04..MS-10 已全部多物种化，MS-11 移除流级单物种守卫）。
- ``driver._setup``：``_validate_pp_content``（单 PP 内容门：NC / 泛函同族 / PP_LOCAL / PP_DIJ）
  与 ``_validate_species_bag``（长度对齐 + 逐 i 元素匹配 + 逐 PP 内容门）。

核心硬门（ADR-0033 决策3「退化由构造成立」）：``nspecies==1`` 时袋恰 1 元素、``species[0]`` 以
与今日相同参数/调用序喂 flow helpers。
〔retired by ADR-0083，2026-12-25：原「全链路 ``run`` 与 ``git show HEAD`` 版逐位相同」
不变量废——ADR-0083 是**故意数值变更**（残差双门/首轮语义），vs-HEAD 逐位不再成立；
数值回归锚见 ``test_session/test_reference/test_bitwise_golden.py``〕

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_pp_species_bag.py
"""

import importlib
import sys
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

from .conftest import H_PP_PATH, PP_PATH, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 已验收的 H+Si 输入 helper)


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


# ---------------- HEAD 版 run 逐位基线（已退休）


# 〔retired by ADR-0083，2026-12-25：故意数值变更（残差双门/首轮语义）使
# 「nspecies==1 全链路 ``run`` 与 HEAD 逐位相同」（原 ``HEAD_RUN`` 拼接 + 17 键逐位门
# ``test_nspecies1_full_chain_is_bitwise_identical_to_head[si/h_spin]``）不变量废；
# 数值回归锚见 ``test_session/test_reference/test_bitwise_golden.py``〕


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
