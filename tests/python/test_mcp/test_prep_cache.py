"""Wave C / C3：PrepBook 去重缓存（cached_prep / cache_stats / clear_prep_cache）。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from adm.mcp._prep_cache import cache_stats, clear_prep_cache
from adm.mcp._tools_prep import generate_gbas_k, read_upf
from adm.mcp._values import prep_book
from adm.mcp.server import TOOL_COUNT
from adm.session import generate_gbas_k as session_generate_gbas_k

REPO_ROOT = Path(__file__).resolve().parents[3]
SI_UPF = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
C_UPF = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    clear_prep_cache()
    yield
    clear_prep_cache()


def test_same_args_second_call_hits_cache() -> None:
    """相同参数第二次调用命中缓存。"""
    first = read_upf(str(SI_UPF))
    second = read_upf(str(SI_UPF))
    stats = cache_stats()
    assert "error" not in first and "error" not in second
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["size"] == 1
    assert second["data"] == first["data"]


def test_different_args_do_not_hit_cache() -> None:
    """不同参数不命中缓存。"""
    read_upf(str(SI_UPF))
    read_upf(str(C_UPF))
    stats = cache_stats()
    assert stats["hits"] == 0
    assert stats["misses"] == 2
    assert stats["size"] == 2


def test_clear_prep_cache_empties_stats_and_entries() -> None:
    """clear_prep_cache 清空缓存与统计。"""
    read_upf(str(SI_UPF))
    read_upf(str(SI_UPF))
    assert cache_stats()["hits"] == 1
    clear_prep_cache()
    assert cache_stats() == {"size": 0, "hits": 0, "misses": 0, "hit_rate": 0.0}


def test_generate_gbas_k_diagnostics_and_handle_payload() -> None:
    """``generate_gbas_k`` 诊断按逐 k 的 ``k_bases`` 统计，句柄载荷保持原结构（下游 setup 兼容）。"""
    cell = np.diag([10.0, 12.0, 14.0])  # 非立方正交晶胞
    k_cart = np.array([[0.0, 0.0, 0.0], [0.15, 0.1, 0.0]])
    cutoff = 8.0
    res = generate_gbas_k(cell=cell.tolist(), cutoff_hartree=cutoff, k_cart=k_cart.tolist())
    assert "error" not in res, res.get("error")

    reference, _ = session_generate_gbas_k(cell, cutoff, k_cart)
    expected_ng = [int(item["ng"]) for item in reference["k_bases"]]
    diagnostics = res["diagnostics"]
    assert diagnostics["nk"] == 2
    ng_per_k = diagnostics["ng_per_k"]
    assert isinstance(ng_per_k, list) and len(ng_per_k) == 2
    assert all(type(value) is int and value > 0 for value in ng_per_k)
    assert ng_per_k == expected_ng
    assert ng_per_k == [int(np.asarray(item["gk_cart"]).shape[0]) for item in reference["k_bases"]]

    handle = res["handles"]["artifact"]
    assert isinstance(handle, str) and handle.startswith("buf://prep/")
    payload = prep_book().get(handle)
    assert isinstance(payload, dict)
    assert set(payload) == {"pws", "k_bases", "k_cart", "ng"}
    assert len(payload["k_bases"]) == 2
    assert [int(item["ng"]) for item in payload["k_bases"]] == ng_per_k
    assert TOOL_COUNT == 85
