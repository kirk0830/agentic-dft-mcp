"""admmod 数据层测试的共享夹具（纯 Python，不 import ``adm._core``）。

放在 test 目录里的唯名模块（沿用 ``si_fixtures`` 的「避免裸 conftest 碰撞」纪律）：提供
一个含内置项 + 两轮自定义项 + 两种结构表（float64 / complex128）的表达式，供 manifest 与
包 IO 两组测试共用。
"""

from __future__ import annotations

import numpy as np

from adm.session._expression import OperatorExpression

#: 自定义项 output 契约（与 Hψ 兼容：nband × ng_w(ik)、complex128）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}


def build_expression() -> OperatorExpression:
    """默认五项 + 一个两轮自定义项 + 两个 g_diagonal 结构项（表 float64 / complex128）。"""
    expression = OperatorExpression()
    expression.add(
        "xc_corr",
        "custom",
        contract={
            "inputs": ["psi", "vxc_grid"],
            "output": dict(OUTPUT),
            "quantity": "custom_xc_correction",
            "symbol": "dX",
            "physical_description": "测试用 XC 修正项（两轮 client 环）",
        },
    )
    expression.add(
        "diag",
        "custom",
        contract={"inputs": ["psi"], "structure": "g_diagonal", "output": dict(OUTPUT)},
        table=float_table(),
    )
    expression.add(
        "diag_c",
        "custom",
        contract={"inputs": ["psi"], "structure": "g_diagonal", "output": dict(OUTPUT)},
        table=complex_table(),
    )
    return expression


def float_table() -> np.ndarray:
    return np.arange(6, dtype=np.float64) + 0.25


def complex_table() -> np.ndarray:
    return (np.arange(4) + 1j * np.arange(4)).astype(np.complex128)


def tables_of(expression: OperatorExpression) -> dict[str, np.ndarray]:
    return {str(record["name"]): array for record, array in expression.structured_entries()}


def code_refs() -> list[dict[str, object]]:
    return [
        {
            "file": "code/xc_corr.py",
            "contract": {"inputs": ["psi", "vxc_grid"], "output": dict(OUTPUT)},
            "provenance": "test-client",
        }
    ]
