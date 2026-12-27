"""单一权威驻留场 registry —— "有哪些驻留场、各是什么物理量"的唯一来源（ADR-0042 D9）。

权威 schema：``docs/design/mcp-metadata-schema.md`` §4。本表合并三处既有字段表
（``session/_gpu/fields.py`` 设备组、``session/_mpi/fields.py`` 39 项、``rpc/ops.py`` 的
``FIELD_*`` 常量），并**消除已知不一致**：

- ``potential_g``（GPU 独有内部势槽）：登记为 **gpu-only**，threads/mpi 轨 ``inspect_field``
  报「不可达」错误 metadata + 替代字段提示（``hint``）；
- ``hpsi_rotated``（有驻留场、无公开访问器）：登记为 **internal-only**，不经 ``inspect_field`` 暴露。

**stress 组**（14 项 E 组 staging）是第四类：三轨都有同名读写访问器，但 GPU 轨的载体是 host
staging（``_gpu/workspace.StressStaging``）而非 device prepare 组 ⇒ 这 14 个名字**不在**
``_gpu/fields.py`` 的设备组表里（一致性测试按 group 豁免，全名集比较排除本组）。

三处既有表**保留**为传输映射（gpu 的 prepare 组 / mpi 的 field_id 与归并口径 / rpc 的 op 码），
本表不接管它们；两边的一致性（名字集 / dtype / 索引槽语义 / 组归属）由
``tests/python/test_mcp/test_mcp_fields.py`` 机械对照。

每项登记的是**格式与语义**（schema §2 五要素里"格式"与"物理语义"两项的数据源）：
name / dtype / shape 规则 / 索引槽语义 / 空间（ADR-0042 D4：实空间裸名、倒空间 ``_g``）/
单位 / 归一化 / 布局行序 / 所属 allocate 组 / 三轨可达性 / 可供性（action 名，理由表在
:mod:`adm.mcp._metadata`）。

**不含数值、不含 IO、不 import mcp/pydantic**（16c-1 卡：本层是原语基础设施）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: 索引槽语义：无索引 / 逐 k / 逐物种（与 gpu/mpi 两侧的 kind 逐项一致）。
NONE = "none"
KPOINT = "kpoint"
SPECIES = "species"

#: 空间（ADR-0042 D4）：实空间裸名 / 倒空间 ``_g`` / 非网格表格（逐原子、逐物种、逐带）。
SPACE_REAL = "r"
SPACE_RECIPROCAL = "g"
SPACE_TABLE = "table"

#: shape 规则 token（元素数的求值规则，见 :func:`element_count`）。
NPT = "npt"
NPT3 = "npt3"
NPT_SPECIES = "npt_species"
NGW = "ngw"
NGW3 = "ngw3"
NGW_KBRANK = "ngw_kb_rank"
NBAND_NGW = "nband_ngw"
NBAND = "nband"
NATOM3 = "natom3"
NATOM = "natom"
SPECIES_NMESH = "species_nmesh"
#: 应力组专用（E 组 staging）：单张径向表 / Ewald G 球表 / Ewald 对表（三者本地不可知 ⇒ 元素数 0）。
NMESH = "nmesh"
EWALD_G = "ewald_g"
EWALD_G3 = "ewald_g3"
PAIR = "pair"
PAIR3 = "pair3"
#: 逐物种结构表（18d 多物种应力）：物种原子子集坐标 / KB 对角块（本地不可知 ⇒ 0）+ 标量槽（= 1）。
SPECIES_ATOM3 = "species_atom3"
SPECIES_KBRANK2 = "species_kb_rank_sq"
UNIT = "unit"
#: pwproj 组（wave-14/25c-2 F 组）：逐物种通道数 / r·f 串联长 / per-k 投影列数（本地不可知 ⇒ 0）。
PWPROJ_CHANNEL = "pwproj_channel"
PWPROJ_RADIAL = "pwproj_radial"
PWPROJ_P = "pwproj_p"
#: 小盒几何组（wave-21/E3）：四张盒几何大数组（长度随盒数/点数；本地不可知 ⇒ 墙内不入 sizing）。
BOX_GEOMETRY = "box_geometry"

#: 三轨（与 ``Session(backend=...)`` 取值逐字相同）。
THREADS = "threads"
MPI = "mpi"
GPU = "gpu"
ALL_TRACKS = frozenset({THREADS, MPI, GPU})

#: allocate 组（与 ``allocate_*`` 名字一一对应；``setup`` 组由 ``setup`` 分配）。
GROUPS = ("setup", "eigensolve", "kb", "rho", "potential", "forces", "stress", "pwproj", "boxes")


@dataclass(frozen=True)
class FieldSpec:
    """一项驻留场的登记行（纯数据；零行为）。

    ``dtype`` 是该场的**唯一**数值类型口径（写入路径按它收敛，读侧按它自描述）；
    ``shape`` 是元素数求值规则 token（不是具体 shape——具体 shape 随体系/k 点变）；
    ``affordances`` 只存 action 名，理由（rationale）在 :data:`adm.mcp._metadata.AFFORDANCES`。
    """

    name: str
    dtype: object
    shape: str
    index: str
    space: str
    units: str
    group: str
    symbol: str
    description: str
    affordances: tuple[str, ...]
    normalization: str = ""
    layout: str = ""
    backends: frozenset[str] = ALL_TRACKS
    pushable: bool = False
    internal: bool = False
    hint: str = ""


def _f(
    name: str,
    dtype: object,
    shape: str,
    index: str,
    space: str,
    units: str,
    group: str,
    symbol: str,
    description: str,
    affordances: tuple[str, ...],
    *,
    normalization: str = "",
    layout: str = "",
    backends: frozenset[str] = ALL_TRACKS,
    pushable: bool = False,
    internal: bool = False,
    hint: str = "",
) -> FieldSpec:
    """登记行构造器（只为让 42 行的表读起来是一张表，不含逻辑）。"""
    return FieldSpec(
        name=name,
        dtype=dtype,
        shape=shape,
        index=index,
        space=space,
        units=units,
        group=group,
        symbol=symbol,
        description=description,
        affordances=affordances,
        normalization=normalization,
        layout=layout,
        backends=backends,
        pushable=pushable,
        internal=internal,
        hint=hint,
    )


_SLAB_R = "density 实空间行序（C++ slab 布局；非 C-order 网格，须经布局桥）"
_SLAB_G = "density 倒空间行序（含 padding 全网格，FFT 频率序）"
_STICK_G = "wave 布局球内行序（行号 ↔ global G 下标见 map_wave(ik)）"

#: 权威驻留场表（名 → 登记行）。43 项（25e-3b 删全矩阵 KB 耦合观测 + D 径向四槽 + E 组耦合槽）
#: = device 组公共（含 internal-only ``hpsi_rotated``）+ gpu-only ``potential_g`` + 14 项
#: **stress 组**（E 组 staging；GPU 轨载体是 host staging 而非 device prepare 组，故不在
#: ``_gpu/fields.py`` 的设备表里）+ 6 项 **pwproj 组**（F 组 staging/输出）+ 逐物种
#: **``kb_c_block``**（25e-3a 公开块观测面）。
FIELDS: dict[str, FieldSpec] = {
    spec.name: spec
    for spec in (
        # ---- setup 组 ------------------------------------------------------------
        _f("rho_grid", np.float64, NPT, NONE, SPACE_REAL, "Bohr^-3", "setup", "ρ_val(r)",
           "实空间价密度（自旋简并占据已含；NLCC 芯密度不进价密度）",
           ("grid_to_g", "calc_vh_vloc_vxc", "forces", "calc_energy"), pushable=True,
           normalization="ρ(r)=Σ_nk w_k f_nk|ψ_nk(r)|²（单 k 覆盖写；跨 k 由 accumulate_rho）",
           layout=_SLAB_R),
        _f("rho_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Bohr^-3", "setup", "ρ_val(G)",
           "倒空间价密度系数（Hartree 势的源；G=0 分量即 N_e/Ω）",
           ("calc_vh_vloc_vxc", "accumulate_rho", "calc_energy", "symmetrize_rho_g"),
           pushable=True,
           normalization="ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr，与 grid_to_g 的 1/npt 约定配对",
           layout=_SLAB_G),
        _f("potential_grid_field", np.complex128, NPT, NONE, SPACE_REAL, "Hartree", "setup", "V(r)",
           "实空间总势 V_H+V_loc+V_xc（物理为实，虚部是 FFT 舍入）",
           ("hpsi", "calc_stress", "grid_to_g"), layout=_SLAB_R),
        _f("potential_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Hartree", "setup", "V(G)",
           "倒空间总势（hpsi 的实际操作数）",
           ("hpsi", "rayleigh_ritz"), layout=_SLAB_G, backends=frozenset({GPU}),
           hint="potential_g 是 gpu 轨内部势槽（workspace 驻留、无公开访问器）：threads/mpi 轨不"
                "驻留该场，任何轨都不经数据平面取它——要取势请用 potential_grid_field（V(r)）"
                "或三个分量 vh_g / vloc_g / vxc_g"),
        # ---- eigensolve 组 -------------------------------------------------------
        _f("wfc", np.complex128, NBAND_NGW, KPOINT, SPACE_RECIPROCAL, "dimensionless",
           "eigensolve", "ψ_nk(G)",
           "球内波函数 front 系数（eigensolve/accept_wfc 会奇偶换 front ⇄ back）",
           ("hpsi", "rho_from_wfc", "rayleigh_ritz"), pushable=True,
           normalization="Σ_G|ψ_nk(G)|²=1；ψ(r)=(1/√Ω)Σ_Gψ_G e^{iG·r}", layout=_STICK_G),
        _f("wfc_back", np.complex128, NBAND_NGW, KPOINT, SPACE_RECIPROCAL, "dimensionless",
           "eigensolve", "ψ_back(G)",
           "ping-pong 的另一半（Davidson/RR 写 Ritz 矢量；accept_wfc 才提升为 front）",
           ("accept_wfc", "rayleigh_ritz"), normalization="同 wfc", layout=_STICK_G),
        _f("hpsi_apply", np.complex128, NBAND_NGW, KPOINT, SPACE_RECIPROCAL, "Hartree", "eigensolve",
           "(Hψ)_nk(G)", "矩阵自由 H·ψ 的驻留结果槽（hpsi 的 result=None 目标）",
           ("rayleigh_ritz", "hpsi"), layout=_STICK_G),
        _f("hpsi_rotated", np.complex128, NBAND_NGW, KPOINT, SPACE_RECIPROCAL, "Hartree",
           "eigensolve", "(Hψ')_nk(G)",
           "子空间旋转后的 Hψ（rayleigh_ritz 内部 scratch）",
           (), layout=_STICK_G, internal=True),
        _f("evals", np.float64, NBAND, KPOINT, SPACE_TABLE, "Hartree", "eigensolve", "ε_nk",
           "本征值（升序，最低带在前）", ("calc_occupation", "calc_energy", "solve_warm"),
           pushable=True, normalization="按带升序排列；非 OK 时三轨占位值不同（见 status 口径）",
           layout="逐 k 一维 (nband,)"),
        # wave-22/B2b（ADR-0064 D6.4）：会话驻留惰性块 psinkr（S3 唯一随 SCF 变化的驻留对象）。
        # owner = 驻留侧（threads context / mpi server 同 context / GPU device 惰性块
        # `_gpu/psinkr.py`，wave-26/N2）。〔superseded by wave-26/N2，2026-12-23：旧
        # 「GPU declare-unsupported」已随 N2 device 惰性块与三轨读取面实装作废。〕
        # 〔wave-26/M1b，2026-12-23：backends 加 GPU 兑现 N2 余项①，读取面三轨已实装。〕
        _f("psinkr", np.complex128, NPT, NONE, SPACE_REAL, "dimensionless", "eigensolve", "ψ_nk(r)",
           "psinkr 惰性块：当前 (ik, iband) 的实空间波函数（从驻留 ψ_G 惰性 iFFT，逐 (n,k,"
           "wfc_version) 刷新；缺省 ρ-padded 网格，与势组 V·ψ 乘积共格）",
           ("ensure_psinkr", "invalidate_psinkr", "inspect_field"), pushable=True,
           normalization="fft_g_to_grid 口径：Σ_G ψ_G·e^{iG·r}（**不除 √volume**；物理 ψ(r)=块/√Ω）",
           layout="density 实空间 slab 布局（[iz][iy][ix]，x 最快；与 potential_grid_field 共格）",
           backends=frozenset({THREADS, MPI, GPU})),
        # ---- kb 组 ---------------------------------------------------------------
        _f("kinetic", np.float64, NGW, KPOINT, SPACE_RECIPROCAL, "Hartree", "kb", "|G+k|²/2",
           "动能对角（同时是 Davidson/Teter 预条件器输入）", ("hpsi", "eigensolve"),
           pushable=True, normalization="ħ²/2m=1（原子单位）", layout="球内一维，行序同 wfc"),
        _f("g_shifted", np.float64, NGW3, KPOINT, SPACE_RECIPROCAL, "Bohr^-1", "kb", "G+k",
           "球内平移波矢（动能与 KB 投影子自变量的来源；非 Γ 点下 ≠ G）",
           ("init_kbproj_vloc_core_tables", "forces"), pushable=True,
           normalization="笛卡尔分量，逐行 (gx, gy, gz)", layout="球内 (ng_w(ik), 3) C 连续"),
        _f("kb_p", np.complex128, NGW_KBRANK, KPOINT, SPACE_RECIPROCAL, "dimensionless", "kb", "P",
           "KB 投影子矩阵 P[G,(a,i)]=β̃_i(G+k)e^{-i(G+k)·R_a}",
           ("hpsi", "eigensolve", "forces"),
           normalization="H_KB=(1/Ω)·P·C·P†（矩阵自由，不物化 ng×ng）；P 由驻留侧就地算、"
                         "无生产 push 通道（25e-3b 删）",
           layout="球内 (ng_w(ik), kb_rank) C 连续"),
        _f("kb_c_block", np.float64, SPECIES_KBRANK2, SPECIES, SPACE_TABLE, "Hartree", "kb",
           "D_κ", "物种 KB 耦合块（25f-4 起单一权威驻留存储；只读观测）",
           ("hpsi", "eigensolve", "forces"),
           normalization="块内容 = UPF dij 按 KB 列序的物种对角块（跨物种块外恒 0 不物化）",
           layout="(rank_κ²,) 一维行主序（read 访问器按 (rank_κ, rank_κ) 只读给出；无公开 push 面）"),
        # ---- rho 组 --------------------------------------------------------------
        _f("rho_complex", np.complex128, NPT, NONE, SPACE_REAL, "Bohr^-3", "rho", "ρ(r) (complex)",
           "ρ(r) 的复数加宽 FFT 缓冲（grid_to_g 的缺省实空间操作数；虚部应 0）",
           ("grid_to_g", "g_to_grid"), pushable=True, layout=_SLAB_R),
        # ---- potential 组 --------------------------------------------------------
        _f("vh_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Hartree", "potential", "V_H(G)",
           "Hartree 势（只由价密度产生；NLCC 芯不进 Hartree）",
           ("potential_grid", "calc_stress"), pushable=True,
           normalization="V_H(G)=4πρ_val(G)/G²，G=0 置 0（背景中性化吸收）", layout=_SLAB_G),
        _f("vloc_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Hartree", "potential", "V_loc(G)",
           "局域赝势（含有限 G=0 分量 α_Z，必须留在 H 里）",
           ("potential_grid", "forces"), pushable=True,
           normalization="V_loc(G)=Σ_κ Ṽ_κ(G)·S_κ(G)（结构因子随离子位置变）", layout=_SLAB_G),
        _f("vxc_grid", np.float64, NPT, NONE, SPACE_REAL, "Hartree", "potential", "v_xc(r)",
           "XC 势（输入密度是 ρ_val+ρ_core；NLCC 芯只进 XC）", ("potential_grid", "forces"),
           pushable=True, normalization="局域 LDA/GGA 泛函在 ρ_val+ρ_core 上的求值", layout=_SLAB_R),
        _f("vxc_complex", np.complex128, NPT, NONE, SPACE_REAL, "Hartree", "potential", "v_xc(r)",
           "v_xc(r) 的复数加宽 scratch（potential_grid assembly 的中间量）", ("potential_grid",),
           layout=_SLAB_R),
        _f("vxc_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Hartree", "potential", "V_xc(G)",
           "倒空间 XC 势；assembly 内部中间量与结果共用槽（读前确认最近一次 assembly 意图）",
           ("potential_grid", "calc_stress"), layout=_SLAB_G),
        # wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：长程局域势 G 空间表（setup 一次驻留；
        # V_lr(G) = vloc_g(G) − Σ_a e^{−iG·τ_a}·v̂_sr,κ(a)(G)；指纹 = positions/s1_key/vloc_g）。
        # 〔wave-25/G6a：GPU 轨 device 建表（_gpu/box_vloc_act.py）＋act 直读 device 槽 ⇒ 三轨可达。〕
        _f("vloc_lr_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Hartree", "potential", "V_lr(G)",
           "长程局域势 G 空间表（范围分离：短程盒、长程倒空间；setup 一次构建驻留，指纹失效）",
           ("init_vloc_lr_g", "inspect_field"), pushable=True,
           normalization="V_lr(G)=vloc_g(G)−(1/Ω)Σ_a e^{−iG·τ_a}·v̂_sr,κ(a)(|G|)（Hartree；与 vloc_g 同口径）",
           layout=_SLAB_G, backends=frozenset({THREADS, MPI, GPU})),
        # ---- forces 组 -----------------------------------------------------------
        _f("positions", np.float64, NATOM3, NONE, SPACE_REAL, "Bohr", "forces", "R_a",
           "离子笛卡尔位置（每离子步可重调）", ("forces", "set_positions_charges"), pushable=True,
           layout="(natom, 3) 行主序"),
        _f("charges", np.float64, NATOM, NONE, SPACE_TABLE, "dimensionless", "forces", "Z_κ(a)",
           "逐原子价电荷（N_e=Σ_a Z_κ(a) 是 SCF 守恒量；Ewald 与力共用口径）",
           ("forces", "set_positions_charges"), pushable=True, layout="(natom,) 一维"),
        # D 组径向四槽（25d-3b / 25e-1b / 25e-2b）25e-3b 已删：径向表统一走 pwproj F 组。
        _f("vloc_form_factor", np.complex128, NPT, SPECIES, SPACE_RECIPROCAL, "Hartree", "forces",
           "Ṽ_κ(G)", "物种局域赝势形状因子（**单位**结构因子求值 S_κ≡1）",
           ("potential_grid", "forces", "init_kbproj_vloc_core_tables"), pushable=True,
           layout=_SLAB_G),
        _f("core_form_factor", np.complex128, NPT, SPECIES, SPACE_RECIPROCAL, "Bohr^-3",
           "forces", "ρ_core,κ(G)",
           "NLCC 芯密度形状因子；presence=0 的物种槽长为 0（空表即无芯，读侧以 .size 判分支）",
           ("potential_grid", "forces", "init_kbproj_vloc_core_tables"), pushable=True,
           normalization="同 rho_g 的系数口径（ρ_core 的 G 空间系数）", layout=_SLAB_G),
        # ---- pwproj 组（wave-14/25c-2；F 组 staging + 驻留投影系数；25e-1b 扩 mpi，25e-2b 扩 gpu）----
        # 通道 (l,ζ) 由 Python 备料按升序保证，绑定备料期再校验；P 不在 Python 算/不 push
        # （ADR-0053 D3），故输出场 pwproj_p 只读，且 tool 只回句柄不内联数组本体。
        # 25e-1b：mpi 轨经 RPC 新场/新 op/客户端入参缓存消费同一组接口面；
        # 25e-2b：gpu 轨 F 组径向三场走 workspace device 槽、驻留 P 写 kb_p（pwproj_p 单物种逆列序）。
        _f("pwproj_radial", np.float64, PWPROJ_RADIAL, SPECIES, SPACE_TABLE, "UPF table", "pwproj",
           "r·f(r)", "逐通道 r·f(r) 串联的 pwproj 径向小表（P 在 C++ 驻留侧算）",
           ("pwproj",), pushable=True,
           normalization="UPF PP_BETA 原样 r·β（默认 A 路线）或 25a-i 重采样 (r_nodes, w·f)",
           layout="逐物种 (nchan_κ·nmesh_κ,) 一维；按 (l,ζ) 升序通道串联",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("pwproj_grid_radius", np.float64, SPECIES_NMESH, SPECIES, SPACE_TABLE, "Bohr", "pwproj",
           "r_κ", "pwproj 径向网格（UPF 原样 Bohr 网格或重采样节点）", ("pwproj",),
           pushable=True, layout="逐物种 (nmesh_κ,) 一维", backends=frozenset({THREADS, MPI, GPU})),
        _f("pwproj_grid_weights", np.float64, SPECIES_NMESH, SPECIES, SPACE_TABLE, "Bohr^2", "pwproj",
           "w_κ", "pwproj 径向求积权重（UPF rab 或重采样几何权重）", ("pwproj",),
           pushable=True, layout="逐物种 (nmesh_κ,) 一维", backends=frozenset({THREADS, MPI, GPU})),
        _f("pwproj_angular_momenta", np.int32, PWPROJ_CHANNEL, SPECIES, SPACE_TABLE,
           "dimensionless", "pwproj", "l_κ", "逐通道角量子数（备料期定、只读；按 (l,ζ) 升序）",
           ("pwproj",), layout="逐物种 (nchan_κ,) 一维", backends=frozenset({THREADS, MPI, GPU})),
        _f("pwproj_radial_indices", np.int32, PWPROJ_CHANNEL, SPECIES, SPACE_TABLE,
           "dimensionless", "pwproj", "ζ_κ", "逐通道同 l 内径向函数编号（备料期定、只读）",
           ("pwproj",), layout="逐物种 (nchan_κ,) 一维", backends=frozenset({THREADS, MPI, GPU})),
        _f("pwproj_p", np.complex128, PWPROJ_P, KPOINT, SPACE_RECIPROCAL, "dimensionless", "pwproj",
           "P", "⟨G+k|f⟩ 投影系数 P[G,(κ,l,ζ,m,a)]（C++ 驻留侧就地算、覆盖写）",
           ("pwproj",),
           normalization="4π(−i)^l·y_lm(Ĝ+k)·F_lζ(|G+k|)·e^{−i(G+k)·τ_a}；G+k=0 的 l≥1 列置零",
           layout="球内 (ng_w(ik), Σ_κ ncol_κ) C 连续；列块物种升序相接，块内 (l,ζ)→m→atom",
           backends=frozenset({THREADS, MPI, GPU})),
        # ---- boxes 组（wave-21/E3 + wave-22/B1：盒几何驻留；五场三轨可达，余项 threads/mpi）----
        # 大数组由 allocate_boxes 一次性下推调度器驻留槽（threads C++ context / mpi server）；
        # 本表只做显式数据面登记（agent 用 inspect_field/push_field 读写盒数组，禁新造数据面）。
        # 〔wave-22/B5-del：旧全局子集几何四场（全局展平下标 / 均匀求积权重 / 周期镜像偏移 /
        # 盒格点 mask 采样）随其退役删去；盒自有格点五场见下。〕
        # wave-22/B1（ADR-0064 D2）：盒自有格点五场（每盒独立原点/格距/尺寸；点坐标隐式，盒内
        # C-order z 最快；盒点可越胞界）。
        _f("box_grid_origin", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Bohr",
           "boxes", "o_a", "盒自有格点原点（每盒 (3,)：o_a = c_a − (n_a//2)·h_a，吸附到加密格点）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           normalization="c_a = floor(τ_a/h_a + 0.5)·h_a（half-up 吸附，确定性）",
           layout="(nbox, 3) 行主序，盒升序（盒 = positions 行序）"),
        _f("box_grid_spacing", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Bohr",
           "boxes", "h_a", "盒自有格点格距（每盒 (3,)；h_a = 全局 dx/s，s = 公度加密倍数缺省 1）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           normalization="s 是盒 ecutrho 相对全局的倍数（ADR-0064 D6.3 单一物理旋钮）",
           layout="(nbox, 3) 行主序，盒升序"),
        _f("box_grid_shape", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "dimensionless",
           "boxes", "n_a", "盒自有格点尺寸（(nbox, 3)；每轴 ≥ 4 且 5-smooth，f64 精确保存整数语义）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           normalization="5-smooth（2·3·5）数是 setup 声明职责（核不猜尺寸）",
           layout="(nbox, 3) 行主序，盒升序；点序盒内 C-order（z 最快）"),
        _f("box_grid_weights", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Bohr^3",
           "boxes", "w_grid", "盒自有格点逐点求积权重（ΔV = hx·hy·hz，每盒常数；盒升序串联）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           normalization="逐点形态兼容 W1 求积核（Σnb = prod(n_a) 之和见 boxes_descriptor）",
           layout="(Σnb,) 盒升序串联"),
        _f("box_grid_mask", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "dimensionless",
           "boxes", "m(r_grid)", "盒自有格点上的 Wang mask 采样（同一径向表/样条，setup 一次）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           normalization="build_mask 归一化 ∫m d³r = 1；r > rc 严格为 0",
           layout="(Σnb,) 盒升序串联（盒内 C-order z 最快）"),
        # wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划两场（f64 精确保存整数语义；只读驻留，
        # 由 init_box_rank_plan 一次性下推；C++ 只消费，禁第二套计划推导/几何解码）。
        _f("box_rank_ranges", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "dimensionless",
           "boxes", "range_r", "盒→rank owned 区间表（每 rank [begin, stop)，无重叠无遗漏）",
           ("init_box_rank_plan", "inspect_field"),
           normalization="f64 精确保存整数语义（< 2^53）；连续均衡切段同 owned_range 语义",
           layout="(nrank, 2) 行主序（首列 begin、次列 stop；rank 升序）",
           backends=frozenset({THREADS, MPI})),
        _f("box_rank_route", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "dimensionless",
           "boxes", "route_b", "盒→rank 路由表（每盒 owner rank；与 owned 区间一致）",
           ("init_box_rank_plan", "inspect_field"),
           normalization="f64 精确保存整数语义（< 2^53）；route[b] = 含盒 b 的 rank",
           layout="(nbox,) 盒升序（盒 = positions 行序）",
           backends=frozenset({THREADS, MPI})),
        # wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表五场（驻留侧 setup 一次构建；
        # S1 物种径向样条 + S2 盒几何派生表；S3 act 场 ψ 永不缓存）。根号/行切分见 descriptor。
        _f("box_beta_y_uniform", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "bohr^-3/2",
           "boxes", "β·Y", "kb β·Y 盒表（uniform：S1 β 样条 × 实球谐于盒点；setup 一次驻留）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="**不折权重 w**（W1 integrate_boxes 自带权重，禁双乘）；行序 = 通道序 "
                         "l 升序、ζ 升序 → m = −l..+l 升序",
           layout="逐盒 (nrow_κ, npoint_b) 行主序相接（盒内点 C-order z 最快；偏移见 descriptor）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_beta_y_uniform_gradient", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE,
           "bohr^-3/2/Bohr", "boxes", "∇β·Y",
           "kb β·Y uniform Cartesian 梯度表（∂/∂r 于盒点；S1 β 样条解析导数 × 梯度球谐）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="**不折权重 w**；行序 = 3·table_row + component（table_row 同 uniform 值表）",
           layout="逐盒 (3·nrow_κ, npoint_b) 行主序相接（与 box_beta_y_uniform 同盒切分）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_beta_y_spherical", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "bohr^-3/2",
           "boxes", "β·Y_sph", "kb β·Y 球格点表（同式，格点换既有球格点两表；物种升序）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="**不折权重 w**；球格点权重 (r²·w_r)⊗w_ang 在既有 box_spherical_weights",
           layout="逐物种 (nrow_κ, npoint_sph_κ) 行主序相接；未 setup 球格点 ⇒ 空",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_short_values", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Hartree",
           "boxes", "v_sr(r_grid)", "v_sr 盒表（S1 v_sr = V_loc·m 样条在盒点半径求值；r > rc 为 0）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="v_sr,κ(r) = V_loc,κ(r)·m_κ(r)（Wang mask 乘积，非 erf 分离）",
           layout="(Σnb,) 盒升序串联（盒内 C-order z 最快）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_short_gradient", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Hartree/Bohr",
           "boxes", "∇v_sr(r_grid)",
           "v_sr 盒点空间梯度表（S1 样条解析导数 × unit；r > rc 或零半径点严格 0）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="∇_r v_sr(r_p − R_a) = (dv_sr/dr)(r_p)·unit_p（D4 固定锚相对位移）",
           layout="(Σnb, 3) 点主序 flat[3·p + component]（component 0/1/2 = x/y/z）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_points", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Bohr",
           "boxes", "r_box", "固定盒点绝对坐标（ADR-0085 D4：分配代际内逐位不动；只读）",
           ("init_box_cache", "inspect_field"),
           normalization="Python 唯一生成（box_local_grid.grid_points）并驻留下推；禁 act 期重建",
           layout="(Σnb, 3) 点主序（盒升序、盒内 C-order i3 最快；非正交平行六面体点集）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_upload_weights", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "dimensionless",
           "boxes", "W_stencil", "上盒 stencil 权（每盒自有格点在 s 倍过采样网格上的 64 Hermite 权）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="与 W2 evaluate 共享 Hermite 基；列序 k = node_slot·8 + table_index",
           layout="(Σnb·64,) 逐点 64 项（点序 = box_grid_* 同序）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_upload_offsets", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "dimensionless",
           "boxes", "node_off", "上盒 stencil 节点偏移（W2 pad+wrap 表 C-order 偏移，含周期 wrap）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="f64 精确保存整数语义（< 2^53）；pad+wrap 表每轴 ngrid+1 节点",
           layout="(Σnb·64,) 逐点 64 项（与 box_upload_weights 同列序）",
           backends=frozenset({THREADS, MPI, GPU})),
        # wave-22/B5a-sph（ADR-0064 D6.5）+ wave-39/W3I：球格点紧凑张量积 stencil 两场
        # （kb box_spherical 的 ψ 上盒；球格点绝对坐标 center+r·dir；同一 stencil 网格）。
        _f("spherical_upload_weights", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE,
           "dimensionless", "boxes", "W_sph_stencil",
           "球格点紧凑 stencil 权（每点 24 个一维 7 次 Lagrange 权，现场展开 8×8×8=512 项；"
           "逐盒取该盒物种球格点切片）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="每点 [Lx(0..7), Ly(0..7), Lz(0..7)]，节点位移 −3..+4，内核乘序 (Lx·Ly)·Lz",
           layout="(S·24,) 逐点 24 项（S = Σ_b npoint_sph_{κ(b)}；点序 = 球格点物种表原序）",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("spherical_upload_offsets", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE,
           "dimensionless", "boxes", "node_off_sph",
           "球格点紧凑基格点下标（每点 [b0_x, b0_y, b0_z]，内核展开 8 邻点周期下标）",
           ("init_box_cache", "inspect_field"), pushable=True,
           normalization="f64 精确保存整数语义（< 2^53）；每轴 mod ngrid_axis 折回 [0, ngrid_axis)",
           layout="(S·3,) 逐点 3 项（与 spherical_upload_weights 同点序）",
           backends=frozenset({THREADS, MPI, GPU})),
        # wave-21/E4（ADR-0062 K2）：球格点求积两表（box_spherical 策略；setup 期 W3
        # build_spherical_grid 一次构造并下推驻留，r² 体积元在权重里）。
        _f("box_spherical_points", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Bohr",
           "boxes", "r_sph", "球格点相对偏移表（相对原子中心，物种升序串联；r² 已在权重里）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           layout="(npoint_sph, 3) 物种升序串联；每物种点数见 boxes_descriptor.spherical_grid",
           backends=frozenset({THREADS, MPI, GPU})),
        _f("box_spherical_weights", np.float64, BOX_GEOMETRY, NONE, SPACE_TABLE, "Bohr^3",
           "boxes", "w_sph", "球格点求积权重（含 Jacobian 与 r² 体积元；1D 权重和 ~5e-7 系统偏差）",
           ("allocate_boxes", "edit_operator_expression"), pushable=True,
           normalization="Treutler-M4 简化变体 + Fejér-1 + Lebedev（Σw = 4π）组合层乘 r²",
           layout="(npoint_sph,) 物种升序串联", backends=frozenset({THREADS, MPI, GPU})),
        # ---- stress 组 -----------------------------------------------------------
        # 应力七项核（kinetic / nonlocal / hartree / xc / local / nlcc / ewald）的 E 组 staging：内容
        # 全由 Python 备料（init_stress_staging）填，核只读。GPU 轨的载体是 host staging
        # （``_gpu/workspace.StressStaging``）而**不是** device prepare 组，故这 15 个名字不在
        # ``_gpu/fields.py`` 的设备组表里（一致性测试按组豁免，见 test_mcp_fields）。
        _f("stress_g_cart", np.float64, NPT3, NONE, SPACE_RECIPROCAL, "Bohr^-1", "stress", "G",
           "密度行序的倒格矢（应力核的求和序，与 stress_g_squared 同源同序）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           layout="倒空间 density 行序 (n_rows, 3) 行主序（MPI 轨带尾随宽度归并）"),
        _f("stress_g_squared", np.float64, NPT, NONE, SPACE_RECIPROCAL, "Bohr^-2", "stress", "|G|²",
           "倒格矢模方（动能/XC 对角项的求和权重）",
           ("init_stress_staging", "calc_stress"), pushable=True, layout=_SLAB_G),
        _f("stress_structure_factor", np.complex128, NPT, SPECIES, SPACE_RECIPROCAL,
           "dimensionless", "stress", "S_κ(G)",
           "物种单位电荷结构因子（局域/无规应力项的几何因子；逐物种一张表）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="S_κ(G)=Σ_{a∈κ} e^{-iG·R_a}（不含 vloc 形状因子；权重 ≡1）", layout=_SLAB_G),
        _f("stress_vxc_g", np.complex128, NPT, NONE, SPACE_RECIPROCAL, "Hartree", "stress",
           "v_xc(G)", "应力 XC 项用的**纯** v_xc(G)（不是 potential 组组装后的总 V(G)）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="输入密度是 ρ_val+ρ_core；只在 NLCC 分支需要", layout=_SLAB_G),
        _f("stress_local_radial", np.float64, NMESH, SPECIES, SPACE_TABLE, "Hartree", "stress",
           "V_loc,κ(r)", "物种 UPF 局域赝势径向表（局域/无规应力项的积分来源；逐物种一张表）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="UPF PP_LOCAL 原样表（**体**势；积分测度另带 r²，见 pwproj_grid_weights）",
           layout="(nmesh_κ,) 一维（三轨 replicated：各 rank 同值）"),
        _f("stress_core_radial", np.float64, NMESH, SPECIES, SPACE_TABLE, "Bohr^-3", "stress",
           "ρ_c,κ(r)", "物种 UPF NLCC 芯密度径向表（NLCC 应力项专用；**体**密度；无芯物种留全 0）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="UPF PP_NLCC 原样表；r²ρ_c·w 与 r³ρ_c·w 两条测度在消费侧现算",
           layout="(nmesh_κ,) 一维（三轨 replicated：各 rank 同值）"),
        _f("stress_positions", np.float64, SPECIES_ATOM3, SPECIES, SPACE_REAL, "Bohr", "stress",
           "R_a,κ", "物种原子子集坐标（逐物种结构因子与 KB 相位的几何来源）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="笛卡尔坐标（Bohr），序 = species_index 的物种内原子序",
           layout="(natom_κ·3,) 一维（C 连续展平；三轨 replicated：各 rank 同值）"),
        _f("stress_valence_charge", np.float64, UNIT, SPECIES, SPACE_TABLE, "dimensionless",
           "stress", "Z_κ", "物种价电荷标量槽（局域项的有限 G=0 分量 α_Z,κ 由它定）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="UPF PP_HEADER 的 z_valence（同物种各原子同值）", layout="(1,) 标量槽"),
        _f("stress_ewald_g_cart", np.float64, EWALD_G3, NONE, SPACE_RECIPROCAL, "Bohr^-1", "stress",
           "G_ew", "Ewald G 球矢量表（全局表按 block 切给各 rank，禁 replicated——否则池归约按 P 倍计）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           layout="(n_g, 3) 块序 = 全局行序；各 rank 只填本块前缀"),
        _f("stress_ewald_g_squared", np.float64, EWALD_G, NONE, SPACE_RECIPROCAL, "Bohr^-2",
           "stress", "|G|²_ew", "Ewald G 球模方（e^{-|G|²/4α}/|G|² 核的求和权重）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           layout="(n_g,) 块序 = 全局行序"),
        _f("stress_ewald_structure_factor", np.complex128, EWALD_G, NONE, SPACE_RECIPROCAL,
           "dimensionless", "stress", "S_ew(G)", "Ewald 结构因子 |Σ_a Z_a e^{iG·R_a}|² 的复系数来源",
           ("init_stress_staging", "calc_stress"), pushable=True,
           normalization="含电荷权重 Z_a（与 pair_charge_products 同一电荷口径）",
           layout="(n_g,) 块序 = 全局行序"),
        _f("stress_pair_vectors", np.float64, PAIR3, NONE, SPACE_TABLE, "Bohr", "stress", "r_ab",
           "Ewald 对表位移矢量（i<j 无序对，全局表按 block 切给各 rank）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           layout="(n_pair, 3) 块序 = 全局行序"),
        _f("stress_pair_distances", np.float64, PAIR, NONE, SPACE_TABLE, "Bohr", "stress", "|r_ab|",
           "Ewald 对表距离（erfc/erf 分段的实空间核自变量）",
           ("init_stress_staging", "calc_stress"), pushable=True, layout="(n_pair,) 块序 = 全局行序"),
        _f("stress_pair_charge_products", np.float64, PAIR, NONE, SPACE_TABLE, "dimensionless",
           "stress", "Z_a Z_b", "Ewald 对的电荷积（实空间段求和权重）",
           ("init_stress_staging", "calc_stress"), pushable=True,
           layout="(n_pair,) 块序 = 全局行序"),
    )
}


@dataclass(frozen=True)
class Sizing:
    """registry 形状规则的求值上下文（纯数据；估算用，不需要真实驻留缓冲）。"""

    npt: int
    nband: int
    kb_rank: int
    natom: int
    nspecies: int
    ng_w: tuple[int, ...]


def spec_of_field(name: str) -> FieldSpec:
    """场名 → 登记行；未登记名是``LookupError``（不静默造默认）。"""
    try:
        return FIELDS[name]
    except KeyError as error:
        raise LookupError(f"未登记的驻留场 {name!r}：权威表是 adm.mcp._fields.FIELDS") from error


def exposed_fields() -> tuple[FieldSpec, ...]:
    """数据平面可暴露的场（按登记序；internal-only 项被滤掉）。"""
    return tuple(spec for spec in FIELDS.values() if not spec.internal)


def internal_names() -> tuple[str, ...]:
    """internal-only 场名（有驻留缓冲、无数据平面入口）。"""
    return tuple(spec.name for spec in FIELDS.values() if spec.internal)


def reachable(spec: FieldSpec, backend: str) -> bool:
    """该场在此 backend 上是否有可用驻留缓冲（三轨可达性）。"""
    return backend in spec.backends


def element_count(spec: FieldSpec, sizing: Sizing, index: int | None = None) -> int:
    """按 shape 规则给元素数；**逐物种 ragged 表**的尺寸本地不可知 ⇒ 0（调用方须文档化下界）。"""
    shape = spec.shape
    if shape == NPT:
        return int(sizing.npt)
    if shape == NPT3:
        return 3 * int(sizing.npt)
    if shape == NPT_SPECIES:
        return int(sizing.npt) * int(sizing.nspecies)
    if shape == NBAND:
        return int(sizing.nband)
    if shape == NATOM:
        return int(sizing.natom)
    if shape == NATOM3:
        return 3 * int(sizing.natom)
    if shape == UNIT:
        return 1
    ngw = int(sizing.ng_w[int(index or 0)]) if sizing.ng_w else 0
    if shape == NGW:
        return ngw
    if shape == NGW3:
        return 3 * ngw
    if shape == NGW_KBRANK:
        return ngw * int(sizing.kb_rank)
    if shape == NBAND_NGW:
        return int(sizing.nband) * ngw
    # pwproj 组的三项规则都依赖 nchan/ncol（驻留侧事实，客户端不可知）⇒ 下界 0，与 ragged 表同口径。
    if shape in (PWPROJ_CHANNEL, PWPROJ_RADIAL, PWPROJ_P):
        return 0
    return 0


def itemsize_of(spec: FieldSpec) -> int:
    """该场单元素字节数（dtype 口径的机械换算）。"""
    return int(np.dtype(spec.dtype).itemsize)


def describe_shape(spec: FieldSpec) -> str:
    """shape 规则的自描述文本（进 metadata 的 ``format`` 段；不是具体 shape）。"""
    return {
        NPT: "(npt,) 全 padded 网格点数",
        NPT3: "(npt, 3)",
        NPT_SPECIES: "(npt,) 逐物种一份（nspecies 份）",
        NGW: "(ng_w(ik),) 该 k 球内平面波数",
        NGW3: "(ng_w(ik), 3)",
        NGW_KBRANK: "(ng_w(ik), kb_rank)",
        NBAND_NGW: "(nband, ng_w(ik))",
        NBAND: "(nband,)",
        NATOM3: "(natom, 3)",
        NATOM: "(natom,)",
        SPECIES_NMESH: "(nmesh,) 逐物种",
        NMESH: "(nmesh_κ,) 逐物种一张径向表（UPF 自带网格）",
        SPECIES_ATOM3: "(natom_κ, 3) 逐物种原子子集（本地不可知）",
        SPECIES_KBRANK2: (
            "(rank_κ, rank_κ) 逐物种块（存储一维 rank_κ² 行主序；"
            "rank_κ = natom_κ·每原子列数；本地不可知）"
        ),
        UNIT: "(1,) 标量槽",
        EWALD_G: "(n_g,) Ewald G 球内矢量数（随 α 与晶胞；本地不可知）",
        EWALD_G3: "(n_g, 3)",
        PAIR: "(n_pair,) Ewald 无序对数（随 α 与晶胞；本地不可知）",
        PAIR3: "(n_pair, 3)",
        PWPROJ_CHANNEL: "(nchan_κ,) 逐物种通道元数据（本地不可知）",
        PWPROJ_RADIAL: "(nchan_κ·nmesh_κ,) 逐物种 r·f 串联（本地不可知）",
        PWPROJ_P: "(ng_w(ik), Σ_κ ncol_κ)（列数驻留侧可知，本地不可知）",
        BOX_GEOMETRY: "(n,) 盒几何大数组（长度随盒数/点数；本地不可知，见 boxes_descriptor）",
    }[spec.shape]


def array_of(values: NDArray[np.generic], spec: FieldSpec) -> NDArray[np.generic]:
    """把写入值收敛到该场 dtype（不做静默 reshape：形状契约由各轨实现校验）。"""
    return np.asarray(values, dtype=spec.dtype)
