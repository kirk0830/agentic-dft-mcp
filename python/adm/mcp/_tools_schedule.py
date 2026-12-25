"""MCP tool 族：Davidson 收敛阈调度与密度残差能量（ADR-0083 D8/D9；非热点数值族）。

两条原语都是**显式数据面**（ADR-0056 §3.2 合法显式入参）：agent 主动喂 ``ethr_prev`` /
``dr2_energy`` / ``rho_out`` / ``rho_in``，拿回**标量**——不给默认 SCF 环增搬运，也不在 server
持 schedule 状态（``ethr_prev`` 由 agent 跨轮自己携带；复位用 ``anchor`` 显式表达）。

- :func:`get_davidson_conv_thr`：纯标量 tool（无 ``session_id``，与 ``check_rho_e_conv`` 同构）；
- :func:`calc_density_residual_energy`：吃会话网格几何与两个密度入参，回 ``dr2`` 标量。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.scf.schedule import (
    DEFAULT_SCHEDULE_COEFFICIENT,
    DEFAULT_SCHEDULE_FLOOR,
    get_davidson_conv_thr as schedule_conv_thr,
)
from adm.session import calc_density_residual_energy as reduce_residual_energy

from ._registry import RegistryError
from ._tools_kernel import _NEXT
from ._values import BAD_ARGUMENT, resolve_array
from ._wiring import global_meta, session_of, tool_meta, wired

__all__ = ["SPEC", "calc_density_residual_energy", "get_davidson_conv_thr"]


@wired
def get_davidson_conv_thr(
    ethr_prev: float,
    dr2_energy: float,
    n_electrons: float,
    coefficient: float = DEFAULT_SCHEDULE_COEFFICIENT,
    floor: float = DEFAULT_SCHEDULE_FLOOR,
    anchor: float | None = None,
) -> dict:
    """见 :func:`adm.scf.schedule.get_davidson_conv_thr`。"""
    ethr_next = schedule_conv_thr(
        ethr_prev, dr2_energy, n_electrons, coefficient=coefficient, floor=floor, anchor=anchor
    )
    return global_meta(
        "get_davidson_conv_thr",
        schedule_conv_thr,
        quantity="eigenvalue_threshold",
        symbol="ethr",
        units="Hartree",
        values={
            "ethr_next": float(ethr_next),
            "ethr_prev": float(ethr_prev),
            "dr2_energy": float(dr2_energy),
            "n_electrons": float(n_electrons),
            "coefficient": float(coefficient),
            "floor": float(floor),
            "anchor": None if anchor is None else float(anchor),
        },
        diagnostics={
            "anchor_used": anchor is not None,
            "clamped_to_floor": bool(float(ethr_next) == float(floor)),
        },
        actions=_NEXT["get_davidson_conv_thr"],
    )


def _density_operand(reference: object, session_id: str, name: str) -> np.ndarray:
    """密度入参解析（本会话槽句柄或内联 C-order 全网格）；缺参显式报错（不静默变 NaN）。"""
    if reference is None:
        raise RegistryError(
            BAD_ARGUMENT,
            f"calc_density_residual_energy 需要 {name}（(npt,) 或 (npt, nspin) C-order 全网格密度）："
            "rho_out 取 accumulate_rho 的句柄，rho_in 取 init_rho_from_atomic / mix_rho 的句柄",
        )
    return np.asarray(resolve_array(reference, session_id), dtype=np.float64)


@wired
def calc_density_residual_energy(
    session_id: str, rho_out: Any = None, rho_in: Any = None
) -> dict:
    """见 :func:`adm.session.calc_density_residual_energy`。"""
    session = session_of(session_id)
    out = _density_operand(rho_out, session_id, "rho_out")
    into = _density_operand(rho_in, session_id, "rho_in")
    value = reduce_residual_energy(session, out, into)
    nspin = 1 if out.ndim == 1 else int(out.shape[-1])
    return tool_meta(
        "calc_density_residual_energy",
        reduce_residual_energy,
        session,
        session_id,
        quantity="density_residual_energy",
        symbol="dr2",
        units="Hartree",
        values={"dr2": float(value), "nspin": int(nspin)},
        diagnostics={"nspin": int(nspin), "magnetization_term_included": False},
        actions=_NEXT["calc_density_residual_energy"],
    )


#: ``server._SPEC`` 的两条登记（与 server.py 的表同形：tool 名 → (实现, 描述来源, 可供性, 组名)）。
#: 独立成表只为让 server.py 的代码行数硬门（ADR-0028 §1）不因新增登记而超限。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "get_davidson_conv_thr": (
        get_davidson_conv_thr,
        schedule_conv_thr,
        _NEXT["get_davidson_conv_thr"],
        "scf",
    ),
    "calc_density_residual_energy": (
        calc_density_residual_energy,
        reduce_residual_energy,
        _NEXT["calc_density_residual_energy"],
        "scf",
    ),
}
