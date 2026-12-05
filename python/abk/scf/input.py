"""SCF 输入（json/dict）归一化：单位换算只在 I/O 边界（RULES §5）。

输入契约（ADR-0017 step2：Python 初期简单 dict，不建框架）::

    {
      "cell":   [[ax, ay, az], [bx, by, bz], [cx, cy, cz]],   # Angstrom，行是晶格矢量
      "atoms":  {"symbols": ["Si", "Si"],
                 "positions": [[x, y, z], [x, y, z]],          # Angstrom
                 "fractional": false},                          # true 则 positions 为分数坐标
      "kmesh":  [1, 1, 1],                                     # 完整 MP 网格（无对称约化）
      "cutoff": 10.0,                                          # 动能截断，Hartree
      "xc":     "lda_pz",                                      # 仅 LDA-PZ
      "pp_path": "tests/data/Si.pz-n-nc.UPF"
    }

输出（:func:`prepare_input`）把长度换成 **Bohr**、截断保持 Hartree（内部单位，RULES §5）；
``cell_angstrom`` / ``positions_angstrom`` 作为溯源信息保留。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: CODATA: 1 Bohr = 0.529177210903 Å。
BOHR_PER_ANGSTROM = 1.8897261246257702

#: CODATA: 1 Hartree = 27.211386245988 eV（供 ASE 边界使用）。
HARTREE_TO_EV = 27.211386245988

#: 本波次唯一支持的 XC（范围限制：LDA only）。
SUPPORTED_XC = ("lda_pz",)


def read_input(path):
    """读取 json 输入文件并归一化（见 :func:`prepare_input`）。"""
    source = Path(path)
    with source.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{source}: input must be a json object")
    return prepare_input(data)


def prepare_input(data):
    """校验 dict 输入并把长度换算到 Bohr。

    Args
        data: 输入 dict（契约见模块 docstring）。

    Returns
        dict，键：``cell``（(3,3) Bohr）、``atom_positions``（(natom,3) Bohr）、``symbols``、
        ``kmesh``（完整 MP 网格尺寸，不约化）、``cutoff_hartree``、``xc``、``pp_path``，外加上
        溯源的 ``cell_angstrom``、``positions_angstrom``。

    Raises
        ValueError: 缺字段 / 形状不对 / 体积为零 / ``kmesh`` 不是三个正整数。
        NotImplementedError: ``xc`` 不是本波次支持的 LDA-PZ。
    """
    for key in ("cell", "atoms", "kmesh", "cutoff", "xc", "pp_path"):
        if key not in data:
            raise ValueError(f"input is missing key {key!r}")

    cell = np.asarray(data["cell"], dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {cell.shape}")
    if abs(np.linalg.det(cell)) <= 0.0:
        raise ValueError("cell is degenerate (zero volume)")

    atoms = data["atoms"]
    if not isinstance(atoms, dict):
        raise ValueError("atoms must be a dict with 'symbols' and 'positions'")
    symbols = list(atoms.get("symbols", []))
    positions = np.asarray(atoms.get("positions", []), dtype=np.float64).reshape(-1, 3)
    if len(symbols) != positions.shape[0]:
        raise ValueError(
            f"atoms.symbols has {len(symbols)} entries but atoms.positions has "
            f"{positions.shape[0]}"
        )
    if not symbols:
        raise ValueError("atoms is empty")
    if atoms.get("fractional", False):
        positions = positions @ cell

    kmesh = [int(value) for value in np.asarray(data["kmesh"]).reshape(-1)]
    if len(kmesh) != 3 or any(value < 1 for value in kmesh):
        raise ValueError(f"kmesh must be three positive integers, got {kmesh}")

    xc = str(data["xc"]).strip().lower()
    if xc not in SUPPORTED_XC:
        raise NotImplementedError(f"xc={xc!r} unsupported; reference kernel implements {SUPPORTED_XC}")

    cutoff_hartree = float(data["cutoff"])
    if cutoff_hartree <= 0.0:
        raise ValueError(f"cutoff must be positive, got {cutoff_hartree}")

    return {
        "cell": cell * BOHR_PER_ANGSTROM,
        "atom_positions": positions * BOHR_PER_ANGSTROM,
        "symbols": symbols,
        "kmesh": kmesh,
        "cutoff_hartree": cutoff_hartree,
        "xc": xc,
        "pp_path": str(data["pp_path"]),
        "cell_angstrom": cell,
        "positions_angstrom": np.asarray(atoms.get("positions", []), dtype=np.float64).reshape(-1, 3),
    }
