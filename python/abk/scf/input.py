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
      "pp_path": "tests/data/Si.pz-n-nc.UPF",   # 多态，见下「多物种」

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

多物种（ADR-0033 决策1：``pp_path`` 多态 + 边界派生 species 元数据）::

    "pp_path": "tests/data/Si.pz-n-nc.UPF"          # str     ⇒ 单物种（既有语义）
    "pp_path": [".../H.LDA.UPF", ".../Si.pz-n-nc.UPF"]  # list[str] ⇒ 多物种，位置对应
    "pp_path": {"H": ".../H.LDA.UPF", "Si": ".../Si.pz-n-nc.UPF"}  # dict ⇒ 多物种，显式映射

物种序约定：``species_symbols`` 是 ``atoms.symbols`` 的**唯一符号保序**（``dict.fromkeys``，
与 :func:`abk.scf.symmetry.calc_symmetry_ops` 同一做法）；``list[str]`` 按**位置**对应此序
（``pp_paths[i]`` 是 ``species_symbols[i]`` 的赝势，长度必须相等），``dict`` 按键取。**禁止**
在输入里手写原子→物种索引（易与 ``symbols`` 自相矛盾）：``species_index`` 一律由此处边界派生
（ADR-0027 禁则 4「校验在边界」）。元素符号只做 ``strip`` + 规范形校验，大小写变体（``SI``）
与价态后缀（``Si4``）明确报错，**不改物理**。
"""

from __future__ import annotations

import json
import os
import re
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

#: 规范元素符号：首字母大写 + 可选一个小写字母（周期表符号最长两字母）。``SI``（大小写变体）与
#: ``Si4``（价态后缀）都不匹配 ⇒ 边界明确报错（ADR-0033 决策1：归一化不改物理）。
_RE_ELEMENT_SYMBOL = re.compile(r"[A-Z][a-z]?")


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


def _normalize_symbol(symbol):
    """元素符号边界归一化：``strip`` + 规范形校验（大小写/价态后缀给明确 ValueError，不改物理）。"""
    if not isinstance(symbol, str):
        raise ValueError(f"element symbols must be strings, got {symbol!r}")
    stripped = symbol.strip()
    if not stripped:
        raise ValueError("element symbol must be a non-empty string")
    if _RE_ELEMENT_SYMBOL.fullmatch(stripped) is None:
        raise ValueError(
            f"element symbol {symbol!r} is not canonical (e.g. 'Si', 'H'); "
            "case variants ('SI', 'si') and valence suffixes ('Si4') are rejected at the "
            "input boundary instead of being silently normalized"
        )
    return stripped


def _normalize_pp_path(path, where):
    """单个赝势路径归一化：``str`` / :class:`os.PathLike` ⇒ 非空 ``str``，其余类型拒绝。"""
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str):
        raise ValueError(f"{where} must be a path string, got {path!r}")
    if not path.strip():
        raise ValueError(f"{where} must be a non-empty path string")
    return path


def _parse_species(pp_path, symbols):
    """``pp_path`` 多态归一化 + species 元数据**边界派生**（ADR-0033 决策1；禁用户手写索引）。

    Args
        pp_path: ``str``/``os.PathLike`` ⇒ 单物种；``list[str]`` ⇒ 多物种（**按位置**对应
            ``species_symbols``，即 ``pp_paths[i]`` 是 ``species_symbols[i]`` 的赝势，长度须相等）；
            ``{symbol: path}`` ⇒ 多物种（显式映射，键须恰为 ``species_symbols`` 集合）。
        symbols: 已归一化的逐原子元素符号（长度 = natom）。

    Returns
        ``(species_index, species_symbols, pp_paths, pp_path)``：``species_index`` 是 ``(natom,)``
        ``int64``（每个原子在 ``species_symbols`` 中的下标）；``species_symbols`` 为唯一符号保序；
        ``pp_paths`` 逐物种路径（``species_symbols`` 序）；``pp_path`` 为写回既有 ``"pp_path"``
        键的值——单物种 = 原路径 ``str``（既有语义，逐位不变），多物种 = 归一化后的原容器（溯源；
        多物种消费者用 ``pp_paths``/``species_index``，不用 ``pp_path``）。

    Raises
        ValueError: ``pp_path`` 类型非法/为空/含空路径；``str`` 但符号非单一物种；``list`` 长度
            与物种数不符；``dict`` 缺物种键/有多余键/归一化后键重复。
    """
    species_symbols = list(dict.fromkeys(symbols))
    nspecies = len(species_symbols)

    if isinstance(pp_path, (str, os.PathLike)):
        if nspecies != 1:
            raise ValueError(
                f"pp_path is a single path but atoms.symbols has {nspecies} species "
                f"{species_symbols}: a str pp_path requires exactly one species; pass a "
                "list[str] (positional to species order) or a {symbol: path} dict for "
                "multi-species input"
            )
        pp_paths = [_normalize_pp_path(pp_path, "pp_path")]
        species_key = pp_paths[0]
    elif isinstance(pp_path, (list, tuple)):
        if not pp_path:
            raise ValueError("pp_path list must not be empty (one path per species)")
        pp_paths = [
            _normalize_pp_path(path, f"pp_path[{index}]")
            for index, path in enumerate(pp_path)
        ]
        if len(pp_paths) != nspecies:
            raise ValueError(
                f"pp_path has {len(pp_paths)} paths but atoms.symbols has {nspecies} "
                f"species {species_symbols}: a list pp_path maps positionally, so entry i "
                "is the pseudopotential of species_symbols[i] (first-appearance order in "
                "atoms.symbols)"
            )
        species_key = list(pp_paths)
    elif isinstance(pp_path, dict):
        if not pp_path:
            raise ValueError("pp_path dict must not be empty (one entry per species)")
        mapping = {}
        for symbol, path in pp_path.items():
            key = _normalize_symbol(symbol)
            if key in mapping:
                raise ValueError(f"pp_path dict has duplicate species {key!r} after normalization")
            mapping[key] = _normalize_pp_path(path, f"pp_path[{key!r}]")
        missing = [symbol for symbol in species_symbols if symbol not in mapping]
        if missing:
            raise ValueError(
                f"pp_path dict is missing pseudopotentials for species {missing}: every "
                f"species in atoms.symbols ({species_symbols}) needs an entry"
            )
        extra = [symbol for symbol in mapping if symbol not in species_symbols]
        if extra:
            raise ValueError(
                f"pp_path dict has entries {extra} that do not appear in atoms.symbols "
                f"({species_symbols}): species <-> pseudopotential mapping is inconsistent"
            )
        pp_paths = [mapping[symbol] for symbol in species_symbols]
        species_key = mapping
    else:
        raise ValueError(
            f"pp_path must be a str (single species), a list[str] or a {{symbol: path}} "
            f"dict (multi-species), got {type(pp_path).__name__}"
        )

    index_of = {symbol: index for index, symbol in enumerate(species_symbols)}
    species_index = np.array([index_of[symbol] for symbol in symbols], dtype=np.int64)
    return species_index, species_symbols, pp_paths, species_key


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
        dict，键：``cell``（(3,3) Bohr）、``atom_positions``（(natom,3) Bohr）、``symbols``
        （边界归一化后的逐原子元素符号）、``kmesh``（完整 MP 网格尺寸，不约化）、
        ``cutoff_hartree``、``xc``、``pp_path``，外加上溯源的 ``cell_angstrom``、
        ``positions_angstrom``；自旋键 ``nspin``（int∈{1,2}）、``uks``（bool，``nspin==2``
        派生）、``npol``（int，共线恒 1）、``initial_magnetization``（(natom,) float64，单位
        μ_B；未给出为 ``None``）；species 键 ``species_index``（(natom,) int64，每原子的物种
        下标）、``species_symbols``（唯一符号保序）、``pp_paths``（逐物种赝势路径，
        ``species_symbols`` 序）。单物种 ``str`` 输入时既有 13 键**逐位不变**（``pp_path``
        仍为 ``str``），species 三键为 ``zeros(natom, int64)`` / ``[唯一符号]`` / ``[pp_path]``
        ——``nspecies==1`` 逐位退化由构造（ADR-0033 决策3）。多物种输入的 ``pp_path`` 键保留
        归一化后的原容器（``list[str]`` / ``{symbol: path}``）仅供溯源，消费者用 ``pp_paths``
        与 ``species_index``（ADR-0033 决策1）。

    Raises
        ValueError: 缺字段 / 形状不对 / 体积为零 / ``kmesh`` 不是三个正整数 / 自旋键非法
            （``nspin``∉{0..}白名单、``uks`` 非 bool 或与 ``nspin`` 矛盾、初始磁矩形状/有限性不符、
            ``nspin=1`` 却给非零初始磁矩）/ 「``pp_path`` 多态与 species 元数据」非法
            （类型非 str/list/dict、空路径、``str`` 但符号非单一物种、``list`` 长度≠物种数、
            ``dict`` 缺物种键或多多余键、元素符号非规范形）。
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
    symbols = [_normalize_symbol(symbol) for symbol in atoms.get("symbols", [])]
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

    species_index, species_symbols, pp_paths, pp_path = _parse_species(data["pp_path"], symbols)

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
        "pp_path": pp_path,
        "cell_angstrom": cell,
        "positions_angstrom": np.asarray(atoms.get("positions", []), dtype=np.float64).reshape(-1, 3),
        "nspin": nspin,
        "uks": uks,
        "npol": npol,
        "initial_magnetization": initial_magnetization,
        "species_index": species_index,
        "species_symbols": species_symbols,
        "pp_paths": pp_paths,
    }
