"""MC-C4 门：MpiSession 的原语面逐方法同形于 threads 轨（编排层不换形态）。

镜像 ``tests/python/test_gpu_session/test_gpu_method_surface.py`` 的静态面门（名字集 + 参数表），
只做**静态面**对照，不跑数值、不起 server（``MpiSession`` 可无 mpirun 导入：客户端纯 socket
零 MPI，见 ``adm/session/_mpi/session.py:95``）：

- 名字集：threads 的每个公开名在 MPI 轨都必须存在（差集⊆白名单）；MPI 轨允许的额外公开名
  逐名登记于 ``MPI_ONLY``（RPC/进程机制 + 驻留面落点差异，MC-C3 认定全合法轨特异）。
- gap 白名单：额外名须**恰等于**白名单（新增/消失即红，防静默漂移；白名单变更须显式）。
- 参数表：同名的可调用对象实参名 / 序 / 种类 / 默认值 / 注解逐个相同，这样
  ``_reference`` / ``_warmstart`` / ``_staging`` 的调用点才能在三轨之间共用。

豁免依据锚点（防 threads 日后把三接口提到类面或 MPI 获 pwproj 帧时静默漂移）：
- ``_staging.py:115-132``：三接口落点差异——threads 三接口在 C++ ``CpuCalculationContext``
  （``_context``）绑定，MPI/GPU 在客户端实现对象类面。
- ``_pwproj.py:158-179``：pwproj MPI 无独立 wire op（RPC 分支 :170-178 显式 NotImplementedError
  并指路 ``kb_from_pwproj``）。
- ``_mpi/mask.py:11-12``：mask_radial threads 轨留 Python（阶段 A 串行参考），无同名属设计。
"""

from __future__ import annotations

import inspect

from adm.session._mpi.session import MpiSession
from adm.session._threads import ThreadsSession


#: threads 轨独有、MPI 轨无该帧的公开名（``_pwproj.py:158-179``：op 枚举冻结无该帧）。
THREADS_ONLY: frozenset[str] = frozenset({"pwproj"})

#: MPI 轨额外公开名（MC-C3 认定 10 名全合法轨特异：RPC/进程机制 + 驻留面落点差异）。
MPI_ONLY: frozenset[str] = frozenset(
    {
        "batch_call",
        "clear_sub_reply",
        "close",
        "kb_from_pwproj",
        "mask_radial",
        "n_ranks",
        "prepare_kb_from_pwproj",
        "prime_sub_reply",
        "push_kb_c_block",
        "rpc_view",
    }
)


def public_surface(session_type: type) -> dict[str, object]:
    """类上非下划线开头的公开属性/方法表（同 ``gpu_cases.py:127-129``）。"""
    return {
        name: getattr(session_type, name)
        for name in dir(session_type)
        if not name.startswith("_")
    }


def _parameter_table(member: object) -> list[tuple[str, object, object, object]] | None:
    """``(参数名, 种类, 默认值, 注解)`` 序列；不可内省（property/非可调用）时给 ``None``。"""
    try:
        signature = inspect.signature(member)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return [
        (item.name, item.kind, item.default, item.annotation)
        for item in signature.parameters.values()
    ]


def test_mpi_surface_covers_threads_surface() -> None:
    """threads 的每个公开名 MPI 都有；缺的只能是已登记的 ``THREADS_ONLY``（1 名）。"""
    gap = set(public_surface(ThreadsSession)) - set(public_surface(MpiSession))
    assert gap == THREADS_ONLY, (
        f"MPI 轨同形面漂移：缺 {sorted(gap - THREADS_ONLY)}，"
        f"多余豁免 {sorted(THREADS_ONLY - gap)}"
    )


def test_mpi_surface_extra_names_are_declared() -> None:
    """MPI 轨相对 threads 的额外公开名**恰等于** ``MPI_ONLY``（10 名；其余即越界设计）。"""
    extra = set(public_surface(MpiSession)) - set(public_surface(ThreadsSession))
    assert extra == MPI_ONLY, (
        f"MpiSession 多出未登记公开名：{sorted(extra - MPI_ONLY)}，"
        f"多余豁免：{sorted(MPI_ONLY - extra)}"
    )


def test_mpi_surface_signatures_match_threads() -> None:
    """同名可调用对象的实参表逐个相同（名字/序/种类/默认值/注解；MC-C0 实测 0 mismatch）。"""
    threads = public_surface(ThreadsSession)
    mpi = public_surface(MpiSession)
    mismatches = {
        name: (_parameter_table(threads[name]), _parameter_table(mpi[name]))
        for name in sorted(set(threads) & set(mpi))
        if _parameter_table(threads[name]) is not None
        and _parameter_table(threads[name]) != _parameter_table(mpi[name])
    }
    assert mismatches == {}, f"签名不一致：{mismatches}"
