"""abk.session._gpu —— GPU 驻留轨（cupy）第三 backend（wave-4/07a，ADR-0030 增补 A1）。

本包把既有 cupy 原语（``abk.scf.*_gpu``）包装成 threads 轨同形的 Session 原语面，并持一份
device 驻留工作区（``GpuWorkspace``，C++ ``CpuCalculationContext`` 的 GPU 对应物）：

- :class:`GpuSession`（模块 ``session`` + mixin ``hotops``/``scalars``/``accessors``）——原语面；
- :class:`GpuWorkspace`（模块 ``workspace``）——device 数组 + 分组生命周期（单次 SCF 驻留）；
- :class:`GpuLayout` / :class:`GpuPlanewaveMap`（模块 ``layout``）——恒等行序的几何/球/网格表；
- ``fields`` ——驻留场表（dtype / 索引槽 / 所属 prepare 组）。

公开入口仍是 :class:`abk.session.Session`（facade 的 ``backend="gpu"`` 分支惰性导入本包）。
"""

from __future__ import annotations

from .layout import GpuLayout, GpuPlanewaveMap
from .session import GpuSession, Session
from .workspace import GpuWorkspace

__all__ = ["GpuLayout", "GpuPlanewaveMap", "GpuSession", "GpuWorkspace", "Session"]
