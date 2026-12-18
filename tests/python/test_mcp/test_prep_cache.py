"""Wave C / C3：PrepBook 去重缓存（cached_prep / cache_stats / clear_prep_cache）。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from adm.mcp._prep_cache import cache_stats, clear_prep_cache
from adm.mcp._tools_prep import read_upf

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
