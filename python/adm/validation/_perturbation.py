"""构型位置扰动（config-agnostic；`run_scf` 输入 dict 的 Cartesian 口径）。

`run_scf` 的输入契约（:mod:`adm.scf.input`）：``atoms.positions`` 是 **Å**，``fractional``
为真时先乘晶格。中心差分对单个原子做 ``±h`` 的**笛卡尔**位移，故与输入是否分数坐标无关：
本模块先把构型解析成笛卡尔 Å，再复制一份只改一个分量，``fractional`` 显式置 ``False``
（避免把笛卡尔坐标二次乘晶格）。单位换算仍只发生在 :mod:`adm.scf.input` 边界（RULES §5）。
"""

from __future__ import annotations

import numpy as np


def cartesian_positions_angstrom(config):
    """构型的笛卡尔原子坐标（Å），``(natom, 3)``；支持 ``atoms.fractional`` 输入。"""
    atoms = config["atoms"]
    positions = np.asarray(atoms.get("positions", []), dtype=np.float64).reshape(-1, 3)
    if atoms.get("fractional", False):
        positions = positions @ np.asarray(config["cell"], dtype=np.float64)
    return positions


def shift_position(config, atom, axis, step_angstrom):
    """返回构型副本，只把 ``atom`` 的 ``axis`` 分量平移 ``step_angstrom``（Å）。

    输入 dict 不被修改（其余键按引用共享，``run_scf`` 只读）；``atoms`` 换成为笛卡尔坐标的
    新 dict，这样分数坐标输入与笛卡尔输入走同一条扰动路径。
    """
    positions = cartesian_positions_angstrom(config)
    if positions.shape[0] == 0:
        raise ValueError("config has no atoms")
    if not 0 <= atom < positions.shape[0]:
        raise ValueError(f"atom index {atom} outside [0, {positions.shape[0]})")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")
    shifted = dict(config)
    moved = positions.copy()
    moved[atom, axis] += float(step_angstrom)
    shifted["atoms"] = {
        "symbols": list(config["atoms"]["symbols"]),
        "positions": moved,
        "fractional": False,
    }
    return shifted
