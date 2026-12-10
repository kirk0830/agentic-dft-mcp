"""16c-1 metadata/句柄层单测的共享常量与 helper（唯一命名，避免 sibling ``conftest`` 裸名碰撞）。

本目录只测**原语基础设施**（field/session 双 registry、``buf://`` 句柄、五要素 metadata、
数据平面原语 ``inspect_field``/``push_field``/``session_status``、facade 三轨同形追加成员），
不跑 SCF 数值。故 Si 几何只作"有一个合法 setup 的 session"用，物理量一律不比对。

导入顺序：``numpy`` 先于 ``adm``（与 ``si_fixtures`` 同一理由：``adm._core`` 与 numpy 各带
一份 BLAS，逐位 golden 基线按"numpy 先"录；本目录不做逐位比对，但保持同一顺序以免偶发差异）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
_EXTRA_PATHS = (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
)
for _extra in _EXTRA_PATHS:
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.mcp import SessionRegistry  # noqa: E402
from si_fixtures import (  # noqa: E402  (Si 几何 + threads 轨 session 构造)
    SI_ANGULAR,
    SI_EXPANSION,
    SI_NBAND,
    make_session,
)

__all__ = [
    "SI_ANGULAR",
    "SI_EXPANSION",
    "SI_NBAND",
    "SessionRegistry",
    "make_resident_session",
    "np",
]


def make_resident_session() -> object:
    """setup + 四个 allocate 组的 threads 轨 session（每用例 ~1 ms，故一律函数作用域）。

    不含 forces 组：那份 ragged 表要赝势文件，而本卡不测力的数值；"力组未分配"反而是
    ``group_not_ready`` 错误 metadata 的现成用例。
    """
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    return session
