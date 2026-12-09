"""abk.session —— backend-agnostic SCF 原语 facade（ADR-0039 D1-D5，T4）。

接缝 = **原语方法面**（名字 / 参数 / 返回 tuple 形状）：未来 MpiSession 以 RPC 实现同一面
（F-RHO 跨界只小量 + 句柄），故调用方按本面书写的编排代码不随 backend 改写。T4 只提供
in-process `threads` 轨；MPI/RPC 轨归 Stage M（ADR-0038:73 / ADR-0039:38）。

诚实边界：零拷贝 numpy 视图是 in-process 固有能力，**视图访问器是 threads 轨专属 affordance**
（=`ThreadsSession` 的 `wfc`/`rho_grid`/... 方法）；MPI 轨的 gather/scatter 显式取数原语归
Stage M。原语本身两轨形状一致。
"""

from ._threads import Session

__all__ = ["Session"]
