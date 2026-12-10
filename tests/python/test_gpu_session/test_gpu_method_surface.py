"""07a 门 1：GpuSession 的原语面逐方法同形于 threads 轨（编排层不换形态）。

对照基准是 :class:`adm.session._threads.ThreadsSession`（``CpuCalculationContext`` 的 Python 面，
已被 threads 轨全量验收冻结）。本模块只做**静态面**对照（名字集 + 参数表），不跑数值：

- 名字集：threads 的每个公开名在 GPU 轨都必须存在；GPU 轨唯一允许的额外名字是
  ``residency_bytes``（显存预算审计 affordance，卡外、不进入编排路径）。
- 参数表：同名的可调用对象实参名 / 种类 / 默认值逐个相同（含关键字参数位），这样
  ``_reference`` / ``_warmstart`` / ``_staging`` 的调用点才能在三轨之间共用。
"""

from __future__ import annotations

import inspect

from gpu_cases import SURFACE_GAP, GpuSession, ThreadsSession, public_surface


def _parameter_table(member: object) -> list[tuple[str, object, object]] | None:
    """``(参数名, 种类, 默认值)`` 序列；不可内省（property/非可调用）时给 ``None``。"""
    try:
        signature = inspect.signature(member)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return [(item.name, item.kind, item.default) for item in signature.parameters.values()]


def test_gpu_surface_covers_threads_surface() -> None:
    """threads 轨的每个公开名 GPU 轨都有（同形面缺失即编排层会在 GPU 轨崩掉）。"""
    missing = sorted(set(public_surface(ThreadsSession)) - set(public_surface(GpuSession)))
    assert missing == [], f"GpuSession 缺 threads 轨的公开原语/访问器：{missing}"


def test_gpu_surface_extra_names_are_declared() -> None:
    """GPU 轨相对 threads 的额外公开名**只有** ``residency_bytes``（其余即越界设计）。"""
    extra = set(public_surface(GpuSession)) - set(public_surface(ThreadsSession))
    assert extra == set(SURFACE_GAP), f"GpuSession 多出未登记公开名：{sorted(extra - set(SURFACE_GAP))}"


def test_gpu_surface_signatures_match_threads() -> None:
    """同名可调用对象的实参表逐个相同（位置/关键字/默认值；注解不参与契约）。"""
    threads = public_surface(ThreadsSession)
    gpu = public_surface(GpuSession)
    mismatches = {
        name: (_parameter_table(threads[name]), _parameter_table(gpu[name]))
        for name in sorted(set(threads) & set(gpu))
        if _parameter_table(threads[name]) is not None
        and _parameter_table(threads[name]) != _parameter_table(gpu[name])
    }
    assert mismatches == {}, f"签名不一致：{mismatches}"
