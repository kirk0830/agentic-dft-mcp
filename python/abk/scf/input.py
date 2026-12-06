"""SCF 输入（json/dict）归一化：单位换算只在 I/O 边界（RULES §5）。

输入契约（ADR-0017 step2：Python 初期简单 dict，不建框架）::

    {
      "cell":   [[ax, ay, az], [bx, by, bz], [cx, cy, cz]],   # Angstrom，行是晶格矢量
      "atoms":  {"symbols": ["Si", "Si"],
                 "positions": [[x, y, z], [x, y, z]],          # Angstrom
                 "fractional": false},                          # true 则 positions 为分数坐标
      "kmesh":  [1, 1, 1],                                     # 完整 MP 网格（无对称约化）
      "cutoff": 10.0,                                          # 动能截断，Hartree
      "xc":     "lda_pz",                                      # "lda_pz"（LDA）| "pbe"（GGA）
      "pp_path": "tests/data/Si.pz-n-nc.UPF",

      # 以下自旋键均为可选（ADR-0008 / ADR-0032）。缺省即非磁 nspin=1。
      "nspin":   1,                    # 自旋通道/密度分量数 ∈ {1, 2}（共线）；缺省 1
      "uks":     false,                # 非限制 KS 标志（可选别名，须与 nspin 一致：uks ⟺ nspin=2）
      "npol":    1,                    # 旋量分量数（共线恒 1；npol≠1 非共线预留，拒绝）
      "initial_magnetization": [0.0, 0.0],  # 每原子初始磁矩猜测，单位 μ_B（玻尔磁子）；可选
    }

输出（:func:`prepare_input`）把长度换成 **Bohr**、截断保持 Hartree（内部单位，RULES §5）；
``cell_angstrom`` / ``positions_angstrom`` 作为溯源信息保留。

自旋约定（ADR-0008）：``nspin`` 是**密度分量数**（LDA=1、共线 LSDA=2），``npol`` 是**旋量分量数**
（共线恒 1）——两者严格区分，共线 nspin=1/2 恒 npol=1；非共线 nspin=4/npol=2 本里程碑预留不实现。
``initial_magnetization`` 是**每原子**磁矩猜测（单位 **玻尔磁子 μ_B**），仅在 nspin=2 有意义：共享
Fermi μ 固定总电子数、磁矩自洽涌现（ADR-0032 决策1a），无初始磁矩则非磁初值收敛回 ζ=0。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

#: CODATA: 1 Bohr = 0.529177210903 Å。
BOHR_PER_ANGSTROM = 1.8897261246257702

#: CODATA: 1 Hartree = 27.211386245988 eV（供 ASE 边界使用）。
HARTREE_TO_EV = 27.211386245988

#: 支持的 XC：``lda_pz``（LDA-PZ，默认）与 ``pbe``（GGA-PBE）。默认仍是 LDA（BL-spin-08：
#: GGA 为 opt-in，默认后端翻转属用户决策的未来卡）；赝势泛函须与之匹配（_validate_pseudopotential）。
SUPPORTED_XC = ("lda_pz", "pbe")

#: 支持的自旋通道数（ADR-0008）：LDA=1、共线 LSDA=2；非共线 nspin=4 预留不实现。
SUPPORTED_NSPIN = (1, 2)


def _check_nspin(nspin):
    """校验自旋通道数：整数且 ∈ :data:`SUPPORTED_NSPIN`（非共线 nspin=4 拒绝）。"""
    if isinstance(nspin, bool) or not isinstance(nspin, (int, np.integer)):
        raise ValueError(f"nspin must be an integer in {SUPPORTED_NSPIN}, got {nspin!r}")
    nspin = int(nspin)
    if nspin not in SUPPORTED_NSPIN:
        raise ValueError(
            f"nspin must be one of {SUPPORTED_NSPIN}, got {nspin} (noncollinear nspin=4 预留不实现)"
        )
    return nspin


def _check_npol(npol):
    """校验旋量分量数：共线恒 npol=1；npol≥2（非共线）本里程碑预留守不实现。"""
    if isinstance(npol, bool) or not isinstance(npol, (int, np.integer)):
        raise ValueError(f"npol must be an integer, got {npol!r}")
    npol = int(npol)
    if npol < 1:
        raise ValueError(f"npol must be positive, got {npol}")
    if npol != 1:
        raise NotImplementedError(
            f"npol={npol} unsupported; collinear SCF requires npol=1 (noncollinear 预留不实现)"
        )
    return npol


def _parse_spin(data):
    """解析并校验 nspin/uks/npol 一致性（ADR-0008：密度分量数 vs 旋量分量数）。

    Returns
        ``(nspin, uks, npol)``，``uks`` 为 ``nspin == 2`` 的派生布尔。``uks`` 别名须与 ``nspin`` 一致。
    """
    uks = data.get("uks")
    if uks is not None and not isinstance(uks, bool):
        raise ValueError(f"uks must be a bool, got {uks!r}")
    nspin = data.get("nspin")
    nspin = (2 if uks else 1) if nspin is None else _check_nspin(nspin)
    if uks is not None and uks != (nspin == 2):
        raise ValueError(f"uks={uks} inconsistent with nspin={nspin} (collinear uks ⟺ nspin=2)")
    return nspin, nspin == 2, _check_npol(data.get("npol", 1))


def _parse_initial_magnetization(data, nspin, natom):
    """每原子初始磁矩猜测（单位 μ_B，可标量广播）。nspin=1 时仅允许零磁矩（非磁）。"""
    value = data.get("initial_magnetization")
    if value is None:
        return None
    mag = np.asarray(value, dtype=np.float64)
    if mag.ndim == 0:
        mag = np.full(natom, float(mag), dtype=np.float64)
    mag = mag.reshape(-1)
    if mag.shape != (natom,):
        raise ValueError(
            f"initial_magnetization must be a scalar or shape ({natom},), got {np.shape(value)}"
        )
    if not np.all(np.isfinite(mag)):
        raise ValueError("initial_magnetization must be finite")
    if nspin == 1 and np.any(mag != 0.0):
        raise ValueError("initial_magnetization must be zero when nspin=1 (non-magnetic)")
    return mag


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
        溯源的 ``cell_angstrom``、``positions_angstrom``；自旋键 ``nspin``（int∈{1,2}）、``uks``
        （bool，``nspin==2`` 派生）、``npol``（int，共线恒 1）、``initial_magnetization``
        （(natom,) float64，单位 μ_B；未给出为 ``None``）。现有非自旋键逐位不变（加法扩展）。

    Raises
        ValueError: 缺字段 / 形状不对 / 体积为零 / ``kmesh`` 不是三个正整数 / 自旋键非法
            （``nspin``∉{0..}白名单、``uks`` 非 bool 或与 ``nspin`` 矛盾、初始磁矩形状/有限性不符、
            ``nspin=1`` 却给非零初始磁矩）。
        NotImplementedError: ``xc`` 不在 :data:`SUPPORTED_XC`（``lda_pz`` / ``pbe``）；
            ``npol≥2``（非共线预留守不实现）。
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
    natom = positions.shape[0]

    nspin, uks, npol = _parse_spin(data)
    initial_magnetization = _parse_initial_magnetization(data, nspin, natom)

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
        "nspin": nspin,
        "uks": uks,
        "npol": npol,
        "initial_magnetization": initial_magnetization,
    }
