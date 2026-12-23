"""session 备料原语：setup 之前的一次性准备工作（ADR-0042 D1/D2，MCP tool 面「setup 备料」）。

为什么单独成层：``Session.setup`` 只吃**已定好的**几何三件（``lattice`` / ``cutoff`` / ``k_cart``），
UPF 赝势、k 网格、G 基组、带数策略、Ewald 离子静电能都是**它上游**的纯数据准备，且每步都可能被
agent 单独调用（分步编排，F-ORCH）或重复调用（如离子步重算 ``calc_vnn``）。故这五步各自成
**独立 session 级原语**，setup 仍保留为组合便捷入口（D2：内部可调它们，签名与行为不变）。

本模块的五个原语都是**薄包装**（只读 import 既有核，禁复制公式，ADR-0019）：

===========================  ===========================================================
原语                          包装的既有能力
===========================  ===========================================================
:func:`read_upf`             :func:`adm.io.upf.read_upf`（UPF v2 → plain dict + numpy）
:func:`make_mp_kmesh`        :func:`adm.scf.kpoints.enumerate_kpoints`（完整 MP，无对称约化）
:func:`generate_gbas_k`      :func:`adm.scf.planewave.enumerate_planewaves[_at_k]`（G 球）
:func:`estimate_nbands`      ``driver._setup`` 的三个私有带数函数（只读 import，run 零改）
:func:`calc_vnn`             :func:`adm.scf.ewald.calc_ewald_energy`（**核名不改**，D3）
===========================  ===========================================================

单位与空间约定（RULES §5，全模块一致）：能量 **Hartree**、长度 **Bohr**、倒格矢 **Bohr⁻¹**；
k 网格的 ``k_fractional`` 是分数坐标（无量纲，``k_cart = k_fractional @ reciprocal``）、
``k_cart`` 是笛卡尔波矢 Bohr⁻¹；G 基组的成员判据是 ``0.5·|G+k|² ≤ cutoff``（Hartree）。

返回形态：**纯值直返 + 简表 metadata**（``(value, metadata)`` 二元组）。metadata 键集对齐
``docs/design/mcp-metadata-schema.md`` §2 五要素（物理语义 / 格式单位 / 溯源 / affordances /
句柄），但**不含 session 句柄**：备料发生在 setup 之前，本模块全部是纯函数、不持 session。
16c-3（MCP 接线）统一接 metadata builder 时只替换 :func:`_describe` 的实现，不改本模块签名。

纯函数纪律：不读写任何跨调用状态，产物一律返回值（ADR-0027 禁则 1.5：禁半初始化态）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from adm.io import read_upf as _read_upf_file
from adm.mcp import describe_quantity
from adm.scf.ewald import _select_alpha, calc_ewald_energy
from adm.scf.kpoints import enumerate_kpoints
from adm.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k
from adm.scf.symmetry import calc_ir_kpoints
from adm.scf.driver._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _calc_number_of_bands,
    _check_number_of_bands,
    _check_occupied_bands,
)

#: metadata schema 版本（与 ``docs/design/mcp-metadata-schema.md`` §2 的 ``schema_version`` 对齐）。
SCHEMA_VERSION = "1"

#: ir-k 9 键 dict 的逐键语义（D9 自描述唯一来源；``calc_ir_kpoints`` 与 ``make_mp_kmesh`` 两处
#: 元数据共用）。与完整 MP 网格 5 键（kmesh/nk/k_fractional/k_cart/weights）的差异见
#: nk_full / orbit_sizes / mapping / n_ops_used 四键。
IR_K_FMT: dict[str, str] = {
    "kmesh": "tuple[int] (3,) 网格尺寸回显",
    "nk": "int 不可约 k 点数（实际要算的 k 点数）",
    "nk_full": "int 完整 MP 网格点数 n1·n2·n3（降幅 = nk_full/nk）",
    "k_fractional": "float64 (nk, 3) 分数坐标（无量纲）",
    "k_cart": "float64 (nk, 3) bohr^-1（= k_fractional @ reciprocal；喂 setup 的 k_cart）",
    "weights": (
        "float64 (nk,) 无量纲、Σw=1、= orbit_sizes/nk_full"
        "（喂 accumulate_rho/calc_energy 的 kweights）"
    ),
    "orbit_sizes": "int64 (nk,) 各代表点轨道大小（含时间反演 Θ 携 −k 成员）",
    "mapping": "int64 (nk_full,) 完整网格第 i 个 k → ir-k 下标（展开/回映射唯一契约）",
    "n_ops_used": "int 实际参与折叠的操作行数（偶数网格 < 全群正常；纯记账，非折叠输入）",
}

#: ir-k 9 键 dict 的单位口径。
IR_K_UNITS = "k_fractional: dimensionless; k_cart: bohr^-1; weights: dimensionless (Σ w = 1)"

#: 「ir-k 轨迹非逐位」口径（D9：防 agent 把 ir-k 轨迹当逐位基线）。
IR_K_TRAJECTORY_NOTE = (
    "ir-k 轨迹与全网格非逐位（容差内数学等价）：同一离散泛函的两种求和口径，自洽点能量差量级 "
    "~1e-10 Ha（nspin=1 3×3×3 实测 ~2.11e-10 Ha）；逐位回归用全网格（use_symmetry=False）"
)


def _describe(
    quantity: str,
    symbol: str,
    description: str,
    units: str,
    *,
    fmt: dict | None = None,
    diagnostics: dict | None = None,
    affordances: Sequence[dict] | None = None,
    provenance: dict | None = None,
) -> dict:
    """组装一条自包含 metadata（16c-3 起委托统一 builder :func:`adm.mcp.describe_quantity`）。

    Args
        quantity / symbol: 物理量身份与符号（如 ``"ewald_ion_ion_energy"`` / ``"E_vnn"``）。
        description: 物理描述（参考系、空间、归一化、与哪些量配对）。
        units: 单位（RULES §5：Hartree / Bohr / Bohr⁻¹）。
        fmt: 格式段（dtype / shape / layout / 归一化 / 索引序）。
        diagnostics: 决策理由与上下文标量（**不是**大数组：大数组只回格式描述）。
        affordances: 拿到这份数据的合法下一步（``action`` = 原语名 + ``rationale`` 物理理由）。
        provenance: 产出工具与输入出处。

    Returns
        dict，键 ``schema_version`` / ``quantity`` / ``symbol`` / ``physical_description`` /
        ``units`` / ``format`` / ``provenance`` / ``diagnostics`` / ``affordances``
        （五要素简表；备料发生在 setup 之前，故无 ``context`` / ``handles`` 段）。
    """
    return describe_quantity(
        quantity,
        symbol,
        description,
        units,
        fmt=fmt,
        provenance=provenance,
        diagnostics=diagnostics,
        affordances=affordances,
    )


def _reciprocal_from_cell(cell) -> np.ndarray:
    """晶胞 → 倒格基矢 ``b_i·a_j = 2π δ_ij``（行是 ``b_i``，Bohr⁻¹）。

    几何约定（不是数值核）：与 :func:`adm.scf.planewave.enumerate_planewaves` 同一条
    ``2π·inv(cell)ᵀ``，同一输入逐位同值；单独给出是因为 MP 网格与 G 基组都可能先于任何
    「平面波球对象」被请求（不为此分配 padded 网格）。

    Raises
        ValueError: ``cell`` 形状不是 (3, 3)，或体积为零（退化晶胞）。
    """
    rows = np.asarray(cell, dtype=np.float64)
    if rows.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got shape {rows.shape}")
    if float(abs(np.linalg.det(rows))) <= 0.0:
        raise ValueError("cell is degenerate (zero volume)")
    return 2.0 * np.pi * np.linalg.inv(rows).T


def _species_atom_charges(species: Sequence[dict], species_index) -> np.ndarray:
    """逐原子价电荷 ``Z_κ(a) = z_valence_κ``（``κ = species_index[a]``，无量纲）。

    边界派生（ADR-0033 决策8）：袋序即 ``species_index`` 的取值域，故只做一次查表。与
    ``driver._setup._setup_ewald`` 里同一派生逐位同值（``nspecies == 1`` 时退化为
    ``np.full(natom, z)``）；放在备料层是为了让 :func:`calc_vnn` 的 ``charges`` 输入在
    setup 之前就能拿到。

    Args
        species: ``list[dict]`` UPF 数据袋（:func:`read_upf` 的产物）。
        species_index: (natom,) 原子 → 物种下标。

    Returns
        (natom,) float64 逐原子价电荷。
    """
    z_per_species = np.array(
        [float(pseudopotential["header"]["z_valence"]) for pseudopotential in species],
        dtype=np.float64,
    )
    return z_per_species[np.asarray(species_index)]


def read_upf(path) -> tuple[dict, dict]:
    """读 UPF v2 赝势，返回**物种数据袋** + metadata（IO 边界的单位换算已由 ``adm.io`` 完成）。

    薄包装 :func:`adm.io.upf.read_upf`：只把「文件 → plain dict」这一步暴露成 session 级备料原语，
    不改任何字段、不做任何换算（Ry → Hartree 已在 IO 边界完成，RULES §5）。

    Args
        path: UPF 文件路径（``str`` 或 ``os.PathLike``）。

    Returns
        ``(species, metadata)``：

        - ``species``：``adm.io.read_upf`` 的原样 dict（``header`` / ``mesh`` / ``local`` /
          ``nlcc`` / ``nonlocal``（``beta`` 表 + ``dij``）/ ``pswfc`` / ``rhoatom`` / ``units``）。
          单位：``mesh`` Bohr/Bohr；``local`` 与 ``nonlocal.dij`` **Hartree**（文件 Ry /2）；
          ``nlcc`` 芯修正**体密度** Bohr⁻³；``rhoatom`` 是 **4πr²ρ 径向密度** Bohr⁻¹；
          ``nonlocal.beta[].radial`` = r·β(r)、``pswfc[].radial`` = r·R(r)（r× 长度约定，不换算）。
        - ``metadata``：五要素简表；``diagnostics`` 带元素 / 价电子数 / 网格点数 / 投影子数 /
          赝势类型 / 泛函 / 是否有局域段与 NLCC 段（agent 据此决定能否走 KB 路径）。

    Raises
        ValueError: 文件不是 UPF v2、必需段缺失或数组长度不符（``adm.io`` 的同一批校验）。
    """
    species = _read_upf_file(path)
    header = species["header"]
    has_nlcc = species["nlcc"] is not None
    metadata = _describe(
        "upf_species_data",
        f"PP data κ({header['element']})",
        (
            "单个物种的赝势数据袋：径向网格 (r, rab)、局域势 V_loc(r)、KB 非局域投影子 "
            "β_l(r·β(r)) 与 D_ij、可选 NLCC 芯密度 ρ_c(r)、原子赝密度 4πr²ρ、PSWFC 与头段元数据。"
            " 能量量已换到 Hartree、长度量在 Bohr；β/χ 径向表保持文件 r× 约定（FT 测度归内核层）"
        ),
        "mixed: bohr / hartree / bohr^-3 / bohr^-1（逐键见 species['units']）",
        fmt={
            "mesh.r": "float64 (mesh_size,) bohr（对数网格）",
            "local": "float64 (mesh_size,) hartree",
            "nlcc": "float64 (mesh_size,) bohr^-3（体密度，缺段为 None）",
            "rhoatom": "float64 (mesh_size,) bohr^-1（4πr²ρ）",
            "nonlocal.beta[].radial": "float64 (mesh_size,) r·β(r)",
            "nonlocal.dij": "float64 (nproj, nproj) hartree",
        },
        provenance={"tool": "read_upf", "file": species["path"]},
        diagnostics={
            "element": header["element"],
            "z_valence": float(header["z_valence"]),
            "pseudo_type": header["pseudo_type"],
            "functional": header["functional"],
            "mesh_size": int(header["mesh_size"]),
            "number_of_proj": int(header["number_of_proj"]),
            "has_local": species["local"] is not None,
            "has_nlcc": has_nlcc,
            "has_rhoatom": species["rhoatom"] is not None,
            "upf_version": species["upf_version"],
        },
        affordances=[
            {"action": "init_kbproj_vloc_core_tables", "rationale": "β/D_ij/r 网格与 V_loc/芯密度来源于此袋"},
            {"action": "init_rho_from_atomic", "rationale": "PP_RHOATOM 是原子赝密度初始猜测的径向形状因子"},
            {"action": "calc_vnn", "rationale": "z_valence 是逐原子电荷 Z_κ(a)，离子静电能输入"},
        ],
    )
    return species, metadata


def make_mp_kmesh(
    cell: Any,
    divisions: Any,
    shift: Any = None,
    symmetry_reduction: bool = False,
    symmetry_ops: dict | None = None,
) -> tuple[dict, dict]:
    """展开**完整** Monkhorst-Pack k 网格（缺省无对称约化，ADR-0008）或 ir-k 约化网格 + metadata。

    ``symmetry_reduction=False``（**缺省**，保产品面现状）：薄包装
    :func:`adm.scf.kpoints.enumerate_kpoints`：``divisions`` 是各方向 k 点数，网格取
    ``k_i = (2m + 1 − n_i + s_i)/(2n_i)``（``m = 0 … n_i − 1``；``s_i = 0`` 时奇数 n 含 Γ、偶数 n
    不含 Γ），每点**等权重** ``1/(n1·n2·n3)``，``Σ_k w_k = 1``。晶胞只在需要 ``reciprocal`` 时用到
    （几何约定见 :func:`_reciprocal_from_cell`）。

    ``symmetry_reduction=True``：薄包装 :func:`adm.scf.symmetry.calc_ir_kpoints`（与
    :func:`adm.scf.symmetry.calc_symmetry_ops` 产物配套），输出不可约 k 9 键 dict
    （``kmesh``/``nk``/``nk_full``/``k_fractional``/``k_cart``/``weights``/``orbit_sizes``/
    ``mapping``/``n_ops_used``）；``symmetry_ops`` 必填（agent 先调 ``calc_symmetry_ops``）。
    只支持标准 MP 移位（``shift=None`` 或 ``(0,0,0)``，折叠按标准 MP 网格推导）。

    一般移位（ADR-0042 增补 A1）：``shift = (s1, s2, s3)`` 为无量纲分数坐标偏移，进公式的
    ``s_i/(2n_i)``——``None``（缺省）与 ``(0, 0, 0)`` 逐位等于标准 MP，``s_i = 1`` 让该轴网格整体
    平移 ``1/(2n_i)``（偶数 ``n_i`` 也含 Γ）。

    Args
        cell: (3, 3) 晶格矢量（行是 ``a_i``，**Bohr**）。
        divisions: (3,) 正整数网格尺寸 ``(n1, n2, n3)``。
        shift: 可选 (3,) 一般移位（无量纲；``None`` = 标准 MP）。``symmetry_reduction=True`` 时只
            接受零移位（非零即 ``ValueError``，不静默忽略）。
        symmetry_reduction: 是否把完整 MP 网格折叠成不可约 k（**缺省 False** 保现状）。
        symmetry_ops: :func:`adm.scf.symmetry.calc_symmetry_ops` 的产物 dict（``rotations`` /
            ``translations`` / 逐 op ``time_reversal``）；``symmetry_reduction=True`` 时必填，
            ``False`` 时给了即 ``ValueError``（两个分支各自闭合，不静默丢弃）。

    Returns
        ``(kmesh, metadata)``：

        - ``symmetry_reduction=False``：``kmesh`` 是 ``enumerate_kpoints`` 的原样 5 键 dict——
          ``kmesh`` / ``nk`` / ``k_fractional`` (nk, 3) 分数坐标 / ``k_cart`` (nk, 3) 笛卡尔波矢
          **Bohr⁻¹** / ``weights`` (nk,) 等权重（``Σ w_k = 1``）。
        - ``symmetry_reduction=True``：``kmesh`` 是 ``calc_ir_kpoints`` 的原样 9 键 dict（多出
          ``nk_full`` / ``orbit_sizes`` / ``mapping`` / ``n_ops_used``）；``weights`` (nk,) 不等权重
          ``Σ w = 1``（= ``orbit_sizes/nk_full``），``mapping`` 是全网格→ir-k 的回映契约。
        - ``metadata``：五要素简表；``diagnostics`` 带 ``kmesh`` / ``nk`` / 实际 ``shift``（缺省回显
          ``[0, 0, 0]``）/ ``symmetry_reduction``（分支），ir-k 分支另带 ``nk_full`` / ``n_ops_used`` /
          ``reduction_factor`` / ``weights_sum`` / ``trajectory_note``。

    Raises
        ValueError: ``divisions`` 不是三个正整数，``shift`` 不是三个实数或非零（ir-k 分支），
            ``cell`` 形状/体积非法，或 ``symmetry_reduction``/``symmetry_ops`` 组合不合法。
    """
    reciprocal = _reciprocal_from_cell(cell)
    if symmetry_reduction:
        if symmetry_ops is None:
            raise ValueError(
                "symmetry_reduction=True 需要 symmetry_ops（先调 calc_symmetry_ops，把产物 dict 传入）"
            )
        if shift is not None:
            offsets = np.asarray(shift, dtype=np.float64).reshape(-1)
            if offsets.size != 3:
                raise ValueError(f"shift must have three entries, got {shift!r}")
            if bool(np.any(offsets != 0.0)):
                raise ValueError(
                    "symmetry_reduction=True 只支持标准 MP 移位（shift=None 或 (0,0,0)）："
                    "ir-k 折叠按标准 MP 网格推导"
                )
        kmesh = calc_ir_kpoints(divisions, reciprocal, symmetry_ops)
        metadata = _describe(
            "ir_kmesh",
            "K_ir = {k_i}",
            (
                "不可约 k（ir-k）集合（对称约化，ADR-0018）：完整 MP 网格按对称操作折叠，代表点按"
                "完整网格下标升序排列，权重 = 轨道大小/网格点数（Σw=1）；与完整网格 5 键 dict 的差异"
                "在多出 nk_full/orbit_sizes/mapping/n_ops_used 四键。ir-k 轨迹与全网格非逐位"
                "（容差内数学等价）"
            ),
            IR_K_UNITS,
            fmt=dict(IR_K_FMT),
            diagnostics={
                "kmesh": list(kmesh["kmesh"]),
                "nk": int(kmesh["nk"]),
                "nk_full": int(kmesh["nk_full"]),
                "shift": [0.0, 0.0, 0.0],
                "symmetry_reduction": True,
                "n_ops_used": int(kmesh["n_ops_used"]),
                "reduction_factor": int(kmesh["nk_full"] // kmesh["nk"]),
                "weights_sum": float(np.sum(kmesh["weights"])),
                "trajectory_note": IR_K_TRAJECTORY_NOTE,
            },
            affordances=[
                {
                    "action": "setup",
                    "rationale": "k_cart (nk,3) Bohr⁻¹ 正是 session.setup 的第三个参数（ir-k 代表点）",
                },
                {
                    "action": "accumulate_rho",
                    "rationale": "weights (nk,) Σw=1 是 accumulate_rho 的 kweights（逐装配显式传入）",
                },
                {
                    "action": "calc_energy",
                    "rationale": "同一 weights (nk,) 是 calc_energy 的 kweights（ir-k 权重求和）",
                },
                {
                    "action": "generate_gbas_k",
                    "rationale": "每个 ir-k 的平面波球由该 k 笛卡尔波矢展开",
                },
                {
                    "action": "estimate_nbands",
                    "rationale": "带数与容量守卫需要 k 点标识（k_cart）",
                },
            ],
        )
        return kmesh, metadata
    if symmetry_ops is not None:
        raise ValueError(
            "symmetry_ops 只在 symmetry_reduction=True 时使用：缺省（False）是完整 MP 网格，不做折叠"
        )
    kmesh = enumerate_kpoints(divisions, reciprocal, shift)
    shift_echo = (
        [0.0, 0.0, 0.0]
        if shift is None
        else [float(value) for value in np.asarray(shift, dtype=np.float64).reshape(-1)]
    )
    metadata = _describe(
        "monkhorst_pack_kmesh",
        "K_MP = {k_i}",
        (
            "完整 Monkhorst-Pack k 网格（**不做对称约化**，ADR-0008）：每个 k 点等权重，"
            "分数坐标取移位 (2m+1−n+s)/(2n)（s = 0 即标准 MP；s_i = 1 时该轴含 Γ），"
            "笛卡尔波矢 k = k_frac·b（b_i·a_j = 2πδ_ij）"
        ),
        "k_fractional: dimensionless（分数坐标）; k_cart: bohr^-1; weights: dimensionless（Σ w_k = 1）",
        fmt={
            "kmesh": "tuple[int] (3,)",
            "k_fractional": "float64 (nk, 3)",
            "k_cart": "float64 (nk, 3) bohr^-1",
            "weights": "float64 (nk,) 全等 1/(n1·n2·n3)",
        },
        diagnostics={
            "kmesh": list(kmesh["kmesh"]),
            "nk": int(kmesh["nk"]),
            "shift": shift_echo,
            "symmetry_reduction": False,
        },
        affordances=[
            {"action": "generate_gbas_k", "rationale": "每个 k 的平面波球由该 k 笛卡尔波矢展开"},
            {"action": "setup", "rationale": "k_cart (nk,3) Bohr⁻¹ 正是 session.setup 的第三个参数"},
            {"action": "estimate_nbands", "rationale": "带数与容量守卫需要 k 点标识（k_cart）"},
        ],
    )
    return kmesh, metadata


def generate_gbas_k(cell, cutoff_hartree, k_cart) -> tuple[dict, dict]:
    """逐 k 建平面波 **G 基组**（``0.5·|G+k|² ≤ cutoff``）+ metadata。

    薄包装 :func:`adm.scf.planewave.enumerate_planewaves`（Γ 球 + padded FFT 网格）与
    :func:`adm.scf.planewave.enumerate_planewaves_at_k`（各 k 在同一网格上重选球）。**网格与 k
    无关**（由 ``cutoff`` 与晶胞定），只有球长 ``ng`` 随 k 变。

    Args
        cell: (3, 3) 晶格矢量（行是 ``a_i``，**Bohr**）。
        cutoff_hartree: 动能截断 ``E_cut``（**Hartree**，判据 ``0.5·|G+k|² ≤ E_cut``）。
        k_cart: (nk, 3) 笛卡尔波矢（**Bohr⁻¹**），如 :func:`make_mp_kmesh` 的 ``k_cart``。

    Returns
        ``(gbas, metadata)``：

        - ``gbas``：``{"pws", "k_bases", "k_cart", "ng"}``。
          ``pws`` 是 ``enumerate_planewaves`` 的原样 dict（``cell`` / ``volume`` Bohr³ /
          ``reciprocal`` Bohr⁻¹ / ``grid_shape`` / ``npt`` / ``ng`` / ``integer_triples`` /
          ``g_cart`` Bohr⁻¹ / ``g2`` / ``kinetic`` Hartree / ``inside`` / ``sphere_index`` /
          ``sphere_triples``，Γ 球）；``k_bases`` 是逐 k 的 ``enumerate_planewaves_at_k`` 原样
          dict 列表（``ng`` / ``sphere_index``（展平网格下标，即**索引映射**）/ ``sphere_triples`` /
          ``gk_cart`` (ng,3) Bohr⁻¹ / ``gk2`` / ``kinetic`` Hartree）；``ng`` 是 (nk,) int 球长。
        - ``metadata``：五要素简表；``diagnostics`` 带 ``grid_shape`` / ``npt`` / ``ng`` 列表 /
          ``ngmax`` / ``cutoff``（agent 据此做内存预算）。

    Raises
        ValueError: ``k_cart`` 形状非法、没有 k 点、晶胞退化；某 k 的球为空或触到 FFT 网格边界
            （``enumerate_planewaves_at_k`` 的同一批护栏：宁可报错也不静默裁剪基组）。
    """
    points = np.asarray(k_cart, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] < 1:
        raise ValueError("k_cart 至少需要一个 k 点（(nk, 3) 笛卡尔波矢，Bohr^-1）")
    pws = enumerate_planewaves(cell, cutoff_hartree)
    k_bases = [
        enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], cutoff_hartree, point
        )
        for point in points
    ]
    ng = np.array([int(basis["ng"]) for basis in k_bases], dtype=np.int64)
    gbas = {"pws": pws, "k_bases": k_bases, "k_cart": points, "ng": ng}
    metadata = _describe(
        "planewave_basis_at_k",
        "{|G+k>}_k, 0.5·|G+k|² ≤ E_cut",
        (
            "各 k 点的平面波基组（G 球）：成员判据 0.5·|G+k|² ≤ E_cut，在**完整 padded FFT 网格**"
            "（与 k 无关）上选取，故 sphere_index 就是展平网格下标（映射到波函数/动能数组的行序）；"
            "g2/kinetic 是 0.5|G+k|² 的动能对角（Hartree，ħ²/2m = 1）"
        ),
        "gk_cart: bohr^-1; g2: bohr^-2; kinetic: hartree; volume: bohr^3",
        fmt={
            "pws.g_cart": f"float64 ({int(pws['npt'])}, 3) bohr^-1（FFT 频率序）",
            "pws.sphere_index": f"int64 ({int(pws['ng'])},) Γ 球在展平网格里的下标",
            "k_bases[ik].sphere_index": f"int64 (ng_k,) 展平网格下标（nk={points.shape[0]}）",
            "k_bases[ik].gk_cart": "float64 (ng_k, 3) bohr^-1（KB 投影子自变量）",
            "k_bases[ik].kinetic": "float64 (ng_k,) hartree",
            "grid_shape": [int(axis) for axis in pws["grid_shape"]],
        },
        diagnostics={
            "cutoff_hartree": float(cutoff_hartree),
            "npt": int(pws["npt"]),
            "ng_gamma": int(pws["ng"]),
            "ng": [int(value) for value in ng],
            "ngmax": int(ng.max()),
            "nk": int(points.shape[0]),
            "volume": float(pws["volume"]),
        },
        affordances=[
            {"action": "setup", "rationale": "同一 cell/cutoff/k_cart 的几何进 setup 建驻留布局"},
            {"action": "init_gplusk_ekin_kb", "rationale": "G+k 矢量与 0.5|G+k|² 是该原语的填表内容"},
            {"action": "estimate_nbands", "rationale": "各 k 球长 ng 是带数容量守卫的上界"},
        ],
    )
    return gbas, metadata


def estimate_nbands(
    number_of_electrons,
    *,
    nspin: int = 1,
    smearing_sigma: float = 0.0,
    nband: int | None = None,
    smearing_factor: float = DEFAULT_NBAND_SMEARING_FACTOR,
    k_bases: Sequence[dict] | None = None,
    k_cart=None,
) -> tuple[dict, dict]:
    """带数策略：电子数/占据带/余量 → 每 k 请求的带数 ``n_band`` + 决策理由。

    薄包装 ``driver._setup`` 的三个私有函数（**只读 import，run 零改**，ADR-0042 D3；
    先例 ``_reference.py``）：:func:`._check_occupied_bands`（占据带数 + 球容量）、
    :func:`._calc_number_of_bands`（显式覆盖 > 展宽余量 > 固定占据带数）、
    :func:`._check_number_of_bands`（``n_band`` 的上下界护栏）。

    三方优先级（ADR-0025 决策 4）：显式 ``nband`` 原样生效；``smearing_sigma > 0`` 时
    ``ceil(smearing_factor·n_occupied)``；``smearing_sigma = 0`` 时取占据带数。

    Args
        number_of_electrons: 总价电子数 ``N_e``（无量纲计数）。
        nspin: 自旋通道数（1 = 闭壳层：每带 2 电子、``N_e`` 必须偶数；2 = 每通道每带 1 电子、
            每通道占据 ``ceil(N_e/2)``）。
        smearing_sigma: 展宽宽度（**Hartree**；0 = 固定整数占据）。
        nband: 显式覆盖的带数（``None`` = 走策略）。
        smearing_factor: 展宽余量倍数（缺省 ``driver._setup.DEFAULT_NBAND_SMEARING_FACTOR``）。
        k_bases: 可选，逐 k 的 G 基组 dict 列表（只要 ``ng``，如 :func:`generate_gbas_k` 的
            ``k_bases``）。给出即做容量守卫（``n_band ≤ ng(ik)``、``ng(ik) ≥ n_occupied``）。
        k_cart: 可选，(nk, 3) 笛卡尔波矢 Bohr⁻¹——只在容量守卫**报错信息**里回指 k 点。
            ``k_bases`` 给出时必填（否则报错无法定位是哪个 k 点数不够）。

    Returns
        ``(plan, metadata)``：

        - ``plan``：``{"nband": int, "number_of_occupied": int}``——每 k 请求的带数与**每通道**
          占据带数（``nspin=1`` 是 ``N_e/2``，``nspin=2`` 是 ``ceil(N_e/2)``）。
        - ``metadata``：五要素简表；``diagnostics`` 带决策分支（``explicit_nband`` /
          ``smearing_margin`` / ``occupied_only``）、公式字面量、容量守卫是否执行（``capacity_checked``；
          ``n_band ≥ 占据带数`` 的下界护栏**恒**执行，逐 k 球容量只在给了 ``k_bases`` 时检查）。

    Raises
        ValueError: ``nspin=1`` 的 ``N_e`` 非偶数；``nspin=2`` 的奇数 ``N_e`` 且 ``σ = 0``；
            ``nband`` 少于占据带数或超过最小球长；``k_bases`` 给定但 ``k_cart`` 缺失。
    """
    electrons = float(number_of_electrons)
    bases = [] if k_bases is None else list(k_bases)
    kpoints_like = None
    if k_bases is not None:
        if k_cart is None:
            raise ValueError(
                "estimate_nbands: k_bases 已给出时必须同时给 k_cart（容量守卫的报错需回指 k 点）"
            )
        kpoints_like = {"k_cart": np.asarray(k_cart, dtype=np.float64).reshape(-1, 3)}
    number_of_occupied = _check_occupied_bands(
        electrons, bases, kpoints_like, nspin, smearing_sigma
    )
    band_count = _calc_number_of_bands(
        electrons, smearing_sigma, nband, smearing_factor, nspin
    )
    # 下界（``n_band ≥ 占据带数``）与球容量守卫同一函数：无 ``k_bases`` 时球循环为空，
    # 只剩下界这一条纯算术护栏。
    _check_number_of_bands(band_count, bases, number_of_occupied, kpoints_like)
    if nband is not None:
        decision = "explicit_nband"
        rule = "n_band = nband（显式覆盖）"
    elif float(smearing_sigma) > 0.0:
        decision = "smearing_margin"
        rule = "n_band = ceil(smearing_factor · n_occupied)"
    else:
        decision = "occupied_only"
        rule = "n_band = n_occupied（固定整数占据只需占据带）"
    min_ng = int(min(int(basis["ng"]) for basis in bases)) if bases else None
    metadata = _describe(
        "number_of_bands",
        "N_band",
        (
            "每 k 请求的本征态数（不含 k 权重）；占据带数按 nspin 决定每带电子数，展宽时留余量。"
            " 与占据 kernel 解耦：这里只决定向本征求解器请求多少带，电荷精确性由占据求解保证"
        ),
        "dimensionless count",
        fmt={"nband": "int（每 k 相同）", "number_of_occupied": "int（每通道）"},
        diagnostics={
            "decision": decision,
            "rule": rule,
            "number_of_electrons": electrons,
            "nspin": int(nspin),
            "smearing_sigma": float(smearing_sigma),
            "smearing_factor": float(smearing_factor),
            "n_occupied": int(number_of_occupied),
            "capacity_checked": kpoints_like is not None,
            "min_ng": min_ng,
        },
        provenance={"tool": "estimate_nbands", "inputs": ["number_of_electrons", "k_bases[].ng"]},
        affordances=[
            {"action": "allocate_eigensolve", "rationale": "nband 是 eigensolve 组预分配的带数"},
            {"action": "solve_warm", "rationale": "每代的带数须与预分配一致（0.5|G+k|² 前 nband 个）"},
        ],
    )
    return {"nband": int(band_count), "number_of_occupied": int(number_of_occupied)}, metadata


def calc_vnn(
    cell,
    atom_positions,
    charges,
    cutoff_rho_hartree,
    alpha=None,
) -> tuple[float, dict]:
    """离子-离子（Ewald）静电能 ``E_vnn``（Hartree）+ metadata。

    薄包装 :func:`adm.scf.ewald.calc_ewald_energy`（**核名不改**，ADR-0042 D3：tool/wrapper 名
    ``calc_vnn``，核仍是 ``calc_ewald_energy`` 守 F-SEAM）。四项配对
    ``E = ½(Σ_R + Σ_G − Σ_{G=0} − Σ_self)``，与局域势 ``G = 0`` 项（``V_loc(0)·N_e``）成对出现。

    Args
        cell: (3, 3) 晶格矢量（行是 ``a_i``，**Bohr**）。
        atom_positions: (natom, 3) 离子笛卡尔坐标（**Bohr**），可随离子步变化（每次重调即可）。
        charges: (natom,) 逐原子价电荷 ``Z_a``（**无量纲**，= 该原子物种的 ``z_valence``）。
        cutoff_rho_hartree: 电荷密度截断（**Hartree**）：倒空间求和到 ``|G|²/2 ≤ cutoff_rho``
            （模守恒赝势取 ``4×cutoff_wfc``）。
        alpha: Ewald 分裂参数（**Bohr⁻²**）；``None`` = 核内按报告 §3.4 规则自动选取。

    Returns
        ``(energy, metadata)``：``energy`` 是标量 float（**Hartree**）；``metadata`` 五要素简表，
        ``diagnostics`` 带原子数 / 总电荷 / 截断 / ``alpha``（``kernel_auto`` 时回显按统一规则
        ``_select_alpha(ΣZ, √(2·cutoff_rho))`` 复算的**解析实值**，与核内 ``ewald.py`` 同式；
        ``alpha_source`` 标来源 ``"kernel_auto"`` / ``"explicit"``）。

    Raises
        ValueError: 形状非法、体积为零、``alpha`` 非正，或自动选 ``alpha`` 时 ``G_max`` 太小。
    """
    energy = calc_ewald_energy(cell, atom_positions, charges, cutoff_rho_hartree, alpha)
    charges_array = np.asarray(charges, dtype=np.float64).reshape(-1)
    if alpha is None:
        # 核内只回能量不回解析值（``calc_ewald_energy`` 返回契约不动）；此处按核内实参逐字同式复算
        # 回显——消费统一规则纯函数 ``adm.scf.ewald._select_alpha``，禁第二套解析规则。
        resolved_alpha = float(
            _select_alpha(
                float(np.sum(charges_array)), math.sqrt(2.0 * float(cutoff_rho_hartree))
            )
        )
    else:
        resolved_alpha = float(alpha)
    metadata = _describe(
        "ewald_ion_ion_energy",
        "E_vnn = ½(Σ_R + Σ_G − Σ_{G=0} − Σ_self)",
        (
            "离子-离子（核-核）Ewald 静电能的标量值：实空间 erfc 屏蔽求和 + 倒空间高斯阻尼求和 − "
            "G=0 均匀背景 − 自能；与局域势的 G=0 平均项成对，缺任一项会让总能含仅依赖几何的常数"
        ),
        "hartree",
        fmt={"dtype": "float64", "shape": "scalar（0-d）"},
        diagnostics={
            "natom": int(charges_array.size),
            "charge_total": float(np.sum(charges_array)),
            "cutoff_rho_hartree": float(cutoff_rho_hartree),
            "alpha": resolved_alpha,
            "alpha_source": "kernel_auto" if alpha is None else "explicit",
        },
        provenance={"tool": "calc_vnn", "kernel": "adm.scf.ewald.calc_ewald_energy"},
        affordances=[
            {"action": "calc_energy", "rationale": "E_vnn 是总能装配的离子-离子分量（Hartree）"},
            {"action": "forces", "rationale": "同一几何的 Ewald 项进入 Hellmann-Feynman 力"},
        ],
    )
    return float(energy), metadata
