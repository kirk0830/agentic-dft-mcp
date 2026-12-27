"""join 点批量取全 k 驻留 ``evals`` 的 host 副本（ADR-0080 A4 的接口落点）。

**为什么有它**：参考 SCF 逐 k 暖启动求解后，占据数（``calc_occupation``）要在 join 点拿到**全 k**
谱做 Fermi 跨 k 求根。逐 k 各做一次 ``evals(ik)`` 小表 D2H（每 k 32B）的真实成本不是带宽而是
同步钉（K2 普查：每 (gen,k) 15.3 次 asnumpy，成本在 host/device 同步）；批量取＝同值小表的传输
合并，算术一行不改 ⇒ 逐位不变。

**契约**：返回 ``[ (nband,) float64 host 副本 × nk ]``（ik 升序），与
``np.array(session.evals(ik))[:nband]`` **逐位同值**；每个 ik 一份独立、C-连续、caller-owned 的
副本（改它不污染驻留槽与其它 k），且**不登记别名刷新表**（沿今日 ``np.array(session.evals(ik))``
副本口径：登记用的中间快照当拍即亡，后续写入不刷新旧副本）。

**轨差异（能力鸭子判据，沿 ``_stress._stress_device_face`` 先例，不按 backend 名判轨）**：
后端实现暴露 ``_evals_batch_snapshot(nband)`` ⇒ 用它（GPU 轨：device ``cupy.stack`` 拼接 →
**单次** ``cupy.asnumpy``，1 次 D2H ＋ 1 个同步钉/代）；否则逐 k ``np.array(evals(ik))[:nband]``
（threads 轨＝既有零拷贝驻留视图的 host 副本；MPI 轨＝逐 k ``FETCH_FIELD``，wire 未合并为
批量帧，**诚实保持现行为**）。

**无新公开面**：不进 :mod:`adm.session` 的 ``__all__``、不进 MCP 字段表；agent 显式数据面仍是
``session.evals(ik)``（语义零改，ADR-0056 §3）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def read_evals_batch(session: object, nband: int) -> list[NDArray[np.float64]]:
    """一次取全 k 驻留 ``evals`` 的 ``(nband,)`` host 副本列表（见模块 docstring 契约）。"""
    owner = getattr(session, "_impl", session)
    band = int(nband)
    snapshot = getattr(owner, "_evals_batch_snapshot", None)
    if callable(snapshot):
        return snapshot(band)
    return [
        np.array(owner.evals(ik))[:band]  # type: ignore[attr-defined]
        for ik in range(int(owner.nk))  # type: ignore[attr-defined]
    ]
