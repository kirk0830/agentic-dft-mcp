"""MCP tool 族：性能理智面（1 个）——``performance_report``（ADR-0046 D5，wave-9/20d）。

**只读**（唯一例外 ``reset=True`` 清计量，物理态不变）：报告由 tool 边界（``cost`` 计时 / transport
搬运）与 session 求值点（逐项 act）的计量环**机械汇总**而成，agent 无法写入——「性能真值 oracle」
与 FD 的物理真值 oracle 同一角色：给运行期 agent 理智，不让它靠猜。

报告内容（``data``；容量见 ``data.capacity``）：

- ``tools`` / ``hot_tools``：逐原语调用数 + 累计/均值/最大 ``wall_ms`` + 失败数（按累计耗时降序）；
- ``acts`` / ``hot_items``：逐算符项 act 次数/耗时（``share`` 注明归因口径：组内共享 / 独占）；
- ``transport``：bulk 段搬运次数、字节数、拷贝次数、通道分布（shm vs socket）、逐 tool 分解；
- ``custom_rounds``：自定义项两轮环拆分（phase 1 导出 / agent 间隙 / phase 2 校验累加）；
- ``structured``：结构快路径汇总（bulk transport 往返恒 0；mpi 现状诚实注明）；
- ``suggestions``：由计量数字生成的矫正 affordance（声明结构 → 快路径 / 固化 / 批处理）；
- ``rpc``（仅 mpi 轨）：client 往返双时钟 + opt-in 的 server 核内估计；
- ``recent``：最近 ``window`` 条调用（有界，默认 32，上限 = 环形容量）。
"""

from __future__ import annotations

from adm.session import _metering

from ._performance import RECENT_DEFAULT, meter_for, process_meter
from ._registry import default_registry
from ._wiring import backend_of, global_meta, wired

__all__ = ["performance_report"]


@wired
def performance_report(
    session_id: str | None = None,
    window: int = RECENT_DEFAULT,
    reset: bool = False,
) -> dict:
    """见 ``adm.mcp._performance.SessionMeter.report``（性能理智面：逐原语/逐项计量 + transport 账）。

    参数：
        session_id: 会话 id；省略即报**进程级环**（无会话 tool 与解析失败调用都记在这里）。
        window: ``recent`` 回传的最近调用条数（默认 32；上限 = 环形容量 256）。
        reset: ``True`` 时在汇总后清零该会话的计量（**只清计量，不动物理态**）；返回的仍是清零
            前那一刻的数字（``reset: true`` 注明）。

    报告是**机械汇总**：调用数/耗时来自 tool 边界与 session 求值点的计量环，agent 不能写入，
    故可当「性能真值」用；矫正动作（声明结构 / 固化 / 批处理）仍属 agent 编排自由，报告只给
    ``suggestions`` 与证据数字。环形容量与归因口径写在 ``data.capacity`` / 每行的 ``share``。
    """
    if session_id in (None, ""):
        data = process_meter().report(worker=_metering.snapshot(None), window=int(window))
        data["scope"] = {
            "session_id": None,
            "backend": "",
            "note": "进程级环：无会话 tool（备料/验证）与解析失败调用",
        }
    else:
        session = default_registry().get(str(session_id))
        impl = getattr(session, "_impl", session)
        view = getattr(impl, "rpc_view", None)
        rpc = view() if callable(view) else None
        data = meter_for(str(session_id)).report(
            worker=_metering.snapshot(impl),
            rpc=rpc,
            backend=backend_of(session),
            window=int(window),
        )
        data["scope"] = {"session_id": str(session_id), "backend": backend_of(session)}
        data["process_calls"] = process_meter().tool_rows()
    if reset:
        meter_for(None if session_id in (None, "") else str(session_id)).clear()
        if session_id not in (None, ""):
            _metering.clear_meter(getattr(default_registry().get(str(session_id)), "_impl", None))
        data["reset"] = True
    return global_meta(
        "performance_report",
        performance_report,
        quantity="performance_report",
        units="ms",
        values=data,
        actions=("session_status", "inspect_field"),
    )
