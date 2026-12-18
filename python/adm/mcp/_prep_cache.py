"""Prep 原语结果缓存（避免重复计算；ADR-0057 后续）。

备料原语（read_upf / make_mp_kmesh / generate_gbas_k / estimate_nbands / calc_vnn）
是纯函数，相同输入应返回相同输出。缓存键 = 函数名 + 参数哈希。

注意：缓存在 setup 重入时须清空（由 clean tool 触发）。
"""

from __future__ import annotations

import functools
import hashlib
import json
from typing import Any, Callable


def _make_key(fn_name: str, args: tuple, kwargs: dict) -> str:
    """生成缓存键（函数名 + 参数规范化哈希）。"""

    def normalize(obj: Any) -> Any:
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: normalize(v) for k, v in sorted(obj.items())}
        if isinstance(obj, (list, tuple)):
            return [normalize(x) for x in obj]
        return obj

    key_data = {"fn": fn_name, "args": normalize(args), "kwargs": normalize(kwargs)}
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


_PREP_CACHE: dict[str, Any] = {}
_CACHE_HITS: int = 0
_CACHE_MISSES: int = 0


def cached_prep(fn: Callable) -> Callable:
    """装饰器：缓存 prep 原语结果。

    命中时返回浅拷贝（dict 结果），避免外层 ``@wired`` 写 ``cost`` 等字段污染缓存本体。
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        global _CACHE_HITS, _CACHE_MISSES
        key = _make_key(fn.__name__, args, kwargs)
        if key in _PREP_CACHE:
            _CACHE_HITS += 1
            cached = _PREP_CACHE[key]
            return dict(cached) if isinstance(cached, dict) else cached
        _CACHE_MISSES += 1
        result = fn(*args, **kwargs)
        _PREP_CACHE[key] = result
        return result

    return wrapper


def clear_prep_cache() -> None:
    """清空 prep 缓存（setup 重入 / clean 时调用）。"""
    global _CACHE_HITS, _CACHE_MISSES
    _PREP_CACHE.clear()
    _CACHE_HITS = 0
    _CACHE_MISSES = 0


def cache_stats() -> dict:
    """缓存统计（测试/诊断用）。"""
    total = _CACHE_HITS + _CACHE_MISSES
    return {
        "size": len(_PREP_CACHE),
        "hits": _CACHE_HITS,
        "misses": _CACHE_MISSES,
        "hit_rate": round(_CACHE_HITS / total, 2) if total > 0 else 0.0,
    }
