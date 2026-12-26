"""五要素 metadata builder + status 枚举映射 + affordances 静态表（schema §2/§5 的实现）。

产出的是**自描述 JSON 字典**（``json.dumps`` 直接可用）：物理语义（quantity/symbol/
physical_description）、格式（dtype/shape/layout/space/单位/归一化）、上下文与溯源
（session/backend/scf_step/kpoint/spin + 产出 tool 与输入句柄）、可供性（affordances）、
句柄（``buf://``）。数据平面本体不在这里（见 :mod:`adm.mcp._data`）。

三条硬口径：

1. **小数组内联阈值 = :data:`INLINE_ELEMENT_LIMIT`（4096 元素）**。≤ 阈值内联进 ``data``，
   超阈值 ``data=None`` 只回句柄 + shape/dtype——阈值是**传输预算护栏**，不是物理约定
   （schema §1）。复数数组内联为 ``{"real": …, "imag": …}``（JSON 无复数类型）。
2. **status 枚举 → 字符串**：pybind11 枚举不可 JSON 化，本模块给出三张映射表（含「非 OK 时
   占位返回值」口径的说明），供 agent 判定"是算错还是没算"。
3. **affordances 只从物理数据流推导**（ADR-0013：密度→势→对角化→占据→混合→收敛；
   力/应力→AIMD/结构优化）。每项 ``action``（tool 名）+ ``rationale``（物理理由），
   范式样板是 ``adm.validation._result``（全仓首个 §2b 实例化）。
"""

from __future__ import annotations

import numpy as np

from ._fields import FieldSpec, describe_shape
from ._registry import make_handle

#: schema 版本（ADR-0042 D9；结构变更时递增并在此注记迁移口径）。
SCHEMA_VERSION = "1"

#: 小数组内联阈值（**元素数**，schema §1 的传输预算护栏）。
INLINE_ELEMENT_LIMIT = 4096

#: 三轨视图语义差异（schema §3 要求**文档化进 metadata**：agent 据此决定何时重取视图）。
VIEW_SEMANTICS: dict[str, str] = {
    "threads": (
        "零拷贝驻留视图：写入即被核看见；setup/allocate_*/clean/accept_wfc 后缓冲重建或换指针，"
        "旧视图须重取"
    ),
    "mpi": (
        "数据平面归并快照：每次取数是新快照（server 驻留段按规范全序归并），"
        "存活的旧快照在核写入后就地刷新"
    ),
    "gpu": (
        "device 副本：取数即 cupy.asnumpy 拷回主机（与驻留缓冲脱钩）；存活快照靠 _refresh "
        "就地刷新以复现 threads 的别名可见性"
    ),
}

#: status 枚举 → JSON 字符串（table-driven：C++ 侧新增状态而本表未登记即报错，不静默透传）。
STATUS_STRINGS: dict[str, dict[str, str]] = {
    "DavidsonStatus": {
        "OK": "ok",
        "BAD_SHAPE": "bad_shape",
        "BAD_PARAM": "bad_param",
        "RANK_DEFICIENT": "rank_deficient",
        "NOT_IMPLEMENTED": "not_implemented",
        "NOT_POSITIVE_DEFINITE": "not_positive_definite",
        "SOLVER_FAILED": "solver_failed",
        "NOT_CONVERGED": "not_converged",
    },
    "RayleighRitzStatus": {
        "OK": "ok",
        "BAD_SHAPE": "bad_shape",
        "NOT_IMPLEMENTED": "not_implemented",
        "NOT_POSITIVE_DEFINITE": "not_positive_definite",
        "SOLVER_FAILED": "solver_failed",
    },
    "ForcesStatus": {
        "OK": "ok",
        "BAD_SHAPE": "bad_shape",
        "BAD_VALUE": "bad_value",
        "MISSING_SPECIES_INDEX": "missing_species_index",
        "MISSING_VXC": "missing_vxc",
        "KERNEL_FAILED": "kernel_failed",
    },
}

#: 非 OK 时的**占位返回值**口径（三轨不同，见 ``Session`` 类 docstring）：先判 status 再看数据。
STATUS_PLACEHOLDERS: dict[str, str] = {
    "DavidsonStatus": (
        "OK 与 NOT_CONVERGED 都是有效结果态（NOT_CONVERGED = 达 max_iterations 仍有带未收敛，"
        "如实暴露、末轮 Ritz 矢量已 accept，带 converged/residual_norms 诊断，ADR-0083 D3）；"
        "其余非 OK 时的返回不可信：threads/gpu 是内核写下的残留值（gpu 的秩亏护栏映射 "
        "RANK_DEFICIENT + converged 全 False）；mpi 是形状正确的占位值（converged 全 False、"
        "niter=0、residual_norms 全 0）"
    ),
    "RayleighRitzStatus": (
        "非 OK 时 evals/evecs_all 不可信：mpi 给占位（evals 全 0、evecs_all 单位阵）；"
        "threads/gpu 是残留值。且 RR 结果落在 wfc_back，须显式 accept_wfc 才成为 front"
    ),
    "ForcesStatus": (
        "非 OK 时不返回可信力：mpi 给全 0 占位；threads/gpu 是残留值。"
        "常见成因见状态名（BAD_VALUE 数值入参非法 / MISSING_VXC 缺 v_xc / KERNEL_FAILED 子核失败）"
    ),
}

#: 可供性理由表：action（= tool 名）→ rationale（物理理由）。**唯一权威**；
#: 场登记行只写 action 名（:data:`adm.mcp._fields.FIELDS`），两边由测试机械对照。
AFFORDANCES: dict[str, str] = {
    # ---- session 生命周期 ----
    "open_session": "开一个计算轨会话（threads 进程内 / mpi 计算服务器 / gpu 设备驻留）",
    "init_session": "开一个计算轨会话（MCP tool 名；threads 进程内 / mpi 计算服务器 / gpu 设备驻留）",
    "list_sessions": "看当前存活的会话（句柄里的 session id 是否还有效）",
    "session_status": "取 21 标量 + 就绪位 + 内存/并行诊断，判断下一步原语是否合法",
    "close": "结束会话并交还系统资源（mpi 轨连 server 子进程一起收；之后不可复用）",
    "setup": "备料几何（晶格/截断/k 点）：划分、映射、FFT 计划、场存储；重 setup 会让全部视图失效",
    "allocate_eigensolve": "按带数与子空间倍数分配波函数/本征值驻留缓冲（纯内存，无数值）",
    "allocate_kb": "分配动能/G+k/KB 投影子与耦合矩阵驻留缓冲（纯内存，无数值）",
    "allocate_rho": "分配 ρ(r) 的复数加宽 FFT 缓冲（grid_to_g 的实空间操作数）",
    "allocate_potential": "分配三势分量驻留槽（vh_g / vloc_g / vxc_grid + scratch）",
    "allocate_forces": "分配力所需的逐物种 ragged 表与位置/电荷槽",
    "allocate_stress": "按 α 预分配应力 E 组 staging（Ewald 表按 α 定容量；须在力之后调用）",
    "allocate_boxes": (
        "构建小盒几何并一次性下推驻留槽（setup 期一次；set_positions_charges 后须重建）；"
        "box_refine 的 s 是精度旋钮（代数收敛、永远到不了 1e-14、不是速度旋钮；缺省 s=1）"
    ),
    "init_box_cache": "setup 期一次构建并驻留 S1/S2 盒缓存表（物种径向样条 + 盒几何派生表；act 期纯 C++ 消费）",
    "init_box_rank_plan": (
        "setup 期一次构建并驻留盒→rank 划分计划（owned_range 划分 + 路由表；C++ 只消费，同值不重建）"
    ),
    "init_vloc_lr_g": (
        "setup 链一次构建并驻留长程局域势 G 表 V_lr(G)（S1 v_sr 样条求积 + 结构因子；"
        "positions/s1_key/vloc_g 指纹失效、同值不重算）"
    ),
    "quadratic_form_contract": (
        "通用可分离算子 Q†DQ 二次型导数收缩（去算符语义；ncomp 支持 1/3/6，normalization 显式透传）"
    ),
    "quadratic_form_value": (
        "通用可分离算子 Q†DQ 二次型能量（与导数收缩共享块/权重/normalization 契约）"
    ),
    "field_form_factor_force": (
        "通用 G 空间形式因子力与能量（多子集 atom_indices 回写；normalization 显式透传）"
    ),
    "build_point_stencil": (
        "G-A 任意点集紧凑 Lagrange 8 节点表构建与驻留（去算符语义：点集由笛卡尔坐标给出，"
        "只驻留 (24·N,) 权 + (3·N,) 基下标，回 token + 精确 resident_bytes）"
    ),
    "point_stencil_tables": (
        "显式读回驻留紧凑 stencil 表本体（weights (N,24) + base_index (N,3)；ADR-0056 数据面）"
    ),
    "stencil_gather_points": (
        "G-A 点采样 W：波函数系数（经既有 G→网格 FFT）或网格场 → (nband, npoints) 点值"
    ),
    "stencil_scatter_points": (
        "G-A 回散 Wᵀ：点值 → 网格增量或（scale 显式）精确伴随回 G 系数（可选点值/网格/系数）"
    ),
    "radial_basis_table": (
        "G-B 通用径向/基函数值与 ∇_r 梯度表（径向数据 + 可选通道 l 列表；超截断严格 0）"
    ),
    "ensure_psinkr": (
        "惰性触发当前 (ik, iband) 的实空间 ψ iFFT（同标签零 iFFT；wfc 变/换带/换 k 才重算）"
    ),
    "invalidate_psinkr": (
        "显式作废 psinkr 块（threads 零拷视图就地改 wfc 后须调用；GPU 写点 "
        "push_wfc/accept_wfc 自动脏事件已递增 wfc_version，显式作废仍可用；禁静默陈旧）"
    ),
    "clean": "释放驻留缓冲与 FFT 计划（mpi 轨 server 仍活着，可重 setup）",
    # ---- 算符表达式（会话状态；ADR-0046 D2） ----
    "edit_operator_expression": (
        "编辑算符表达式 H = K + Vloc + Vh + Vxc + KB（只加号、惰性：下一次 hpsi 才求值；"
        "reset 回默认快路径才逐位）"
    ),
    # ---- admmod 持久化（ADR-0048 D5/D8；RSI persist/reload 环） ----
    "save_mod": (
        "把当前表达式声明 + 结构表存成个人 mod 包（跨会话/换进程后可 load；"
        "code 复制进包，server 不执行）"
    ),
    "load_mod": (
        "从 mod 包重建表达式与结构表（mode 缺省 replace=整体替换；append=按名去重并进当前表达式），"
        "并回 code 引用给 client 自己重挂（server 不执行代码）"
    ),
    "list_mods": "枚举 ~/.adm/mods 下可用的 mod 包（name/version/provenance/项数；不加载不执行）",
    # ---- 数据平面 ----
    "inspect_field": "取本场数据快照 + 元信息（大数组只回句柄，不复制；超过内联阈值时 data 为 null）",
    "push_field": "把 caller-owned 数值写回驻留槽（混合推进/暖启动/坐标与表格更新）",
    # ---- staging / 内容初始化 ----
    "init_gplusk_ekin_kb": "按该 k 球行序填 G+k、动能 |G+k|²/2、KB 投影子 P 与耦合矩阵 D_ij",
    "init_kbproj_vloc_core_tables": "填逐物种 vloc 与 NLCC 芯形状因子（三轨径向表均走 pwproj F 组 init_pwproj_tables；D 径向四槽 25e-3b 已删）",
    "init_rho_from_atomic": "把原子赝密度叠加成初始 ρ(r)（G 空间求和后 iFFT 写实空间）",
    "init_wfc": "写最低动能平面波初猜进 wfc（首代起点；之后用上一代 front）",
    "set_positions_charges": "纯赋值离子位置/价电荷（每离子步可重调；换几何后须重填几何相关表）",
    "init_stress_staging": "填应力 E 组 12 张表（G/|G|²/结构因子/径向表/Ewald 参考；无新公式）",
    "init_pwproj_tables": "填 pwproj F 组逐物种 r·f / 径向网格 / 权重小表（默认 UPF rab 路线 pin A 消费；重采样 opt-in 仅供投影，力/应力/KB 拒绝须回 A 重建）",
    "pwproj": "逐 k 算 ⟨G+k|f⟩ 投影并覆盖写驻留 P（返回句柄+列块元数据，不回传 P 数组本体）",
    # ---- 每代原语 ----
    "calc_vh_vloc_vxc": "由 ρ_val(G) 重算三势分量（每迭代一次；**不**合并成总势）",
    "potential_grid": "把三势 assemble 成总势 V(r)/V(G)（hpsi 的操作数；与上一项不可合并）",
    "hpsi": "矩阵自由 H·ψ 作用（不物化 ng×ng；Davidson/RR 的外层步）",
    "rayleigh_ritz": "子空间 Rayleigh-Ritz 对角化（读 hpsi_apply，Ritz 矢量写 wfc_back）",
    "eigensolve": "一次 block Davidson 本征求解（自洽内层最贵的一步；OK 时内部 accept）",
    "accept_wfc": "把 wfc_back 提升为 front（奇偶换指针，无数值运算）",
    "solve_warm": "暖启动：RR 旁路（残差足够小）否则回退 Davidson；返回 evals 副本",
    "rho_from_wfc": "单 k 由占据加权波函数算 ρ(r)（**覆盖写** rho_grid，故不能当累加器）",
    "accumulate_rho": "跨 k 按 k 权加权益密度（覆盖写驻留 rho_grid，返回 caller-owned 数组）",
    "calc_occupation": "由 ε_nk 与 k 权算占据（Fermi-Dirac/展宽；决定电荷是否守恒）",
    "calc_energy": "装配总能/自由能分量表（收敛判据与报告都消费它）",
    "calc_drho": "本次与上次密度的差范数（收敛判据之一）",
    "calc_density_residual_energy": (
        "Δρ 的库仑能量型自洽误差 dr2（Hartree，未÷电子数；G=0 排除、不覆写驻留场）"
        "——喂 get_davidson_conv_thr 的自适应阈值调度"
    ),
    "get_davidson_conv_thr": (
        "自适应 Davidson 收敛阈（QE ethr 律，纯函数）：每代喂 dr2 得下一轮 eigensolve/solve_warm 的 "
        "energy_tolerance（只收紧、floor 截断；复位用 anchor 显式表达；ethr_prev 由调用方跨轮持有）"
    ),
    "check_rho_e_conv": "双判据收敛（drho < tol_drho 且 |ΔF| < tol_energy）",
    "mix_rho": "Pulay/线性混合出下一代密度（历史元素是引用，每代须用新数组）",
    # ---- 收敛后 ----
    "forces": (
        "解析 Hellmann-Feynman 力（AIMD/结构优化的驱动量；status 非 OK 不可信；"
        "ir-k 路力产出后须再调 symmetrize_forces——力投影必需，否则理想位假力；kernel 不自动投影）"
    ),
    "calc_stress": "解析应力七分项（变胞优化/AIMD 的驱动量；与力共享驻留中间量）",
    "validate_forces_fd": "力 vs 全 SCF 能量导数中心差分比对（验证实现而非用于动力学）",
    "validate_stress_fd": "应力 vs 应变中心差分比对（验证实现而非用于变胞优化驱动）",
    "run_to_convergence": "一键跑收敛环（参考 oracle 路径；agent 自己想控每轮粒度时改逐原语编排）",
    # ---- 性能理智面（ADR-0046 D5；wave-9/20d） ----
    "performance_report": (
        "读逐原语/逐算符项的调用数与耗时、transport 字节/通道、两轮拆分与矫正建议"
        "（性能真值 oracle：先测再改）"
    ),
    # ---- 备料（setup 之前的纯数据准备，无会话） ----
    "read_upf": "读赝势文件成赝势袋（径向表/投影子/NLCC/局域势；后续 setup 与填表的唯一来源）",
    "make_mp_kmesh": "由晶格与 k 网格尺寸枚举 MP k 点与权重（k_cart Bohr⁻¹）",
    "calc_symmetry_ops": (
        "空间群/磁群操作表探测的唯一入口（rotations/translations/逐 op time_reversal）；"
        "nspin=2 磁群约化须在这里喂共线种子 magnetization（(natom,) μ_B）；"
        "喂种子后的 ops 句柄喂 calc_ir_kpoints / symmetrize_rho_g / symmetrize_forces"
    ),
    "calc_ir_kpoints": (
        "把完整 MP 网格按对称操作折叠成不可约 k（9 键 dict：kmesh/nk/nk_full/k_fractional/"
        "k_cart/weights/orbit_sizes/mapping/n_ops_used）；weights Σw=1 喂各装配原语的 kweights，"
        "nspin=2 磁群约化须先在 calc_symmetry_ops 喂共线种子 magnetization"
    ),
    "generate_gbas_k": "按截断枚举每个 k 的 G 球（平面波基；决定 nband 容量与内存预算）",
    "estimate_nbands": "按电子数与展宽策略定带数（含容量守卫；setup 前必算）",
    "calc_vnn": "离子-离子 Ewald 静电能（总能的一个加项；备料期算一次）",
    "symmetrize_rho_g": (
        "统一密度对称化（A (ρ_total,m) 对角基、逐通道 Θ character：total +1 / m (−1)^θ；"
        "灰群容器 ⇒ m→0；修偶数网格对称破缺，nspin=1 可写回驻留 rho_g，nspin=2 total 写驻留、"
        "m 回 caller-owned 槽；ir-k 轨迹非逐位）"
    ),
    "symmetrize_forces": (
        "力投影必需（ir-k 路力产出后不投影会留理想位假力）；F_a←(1/N)Σ_g M_g^T F_{g(a)}；"
        "nspin=2 公式不变仅 op 集换磁群（θ 不进 (★★)）；手动 tool 调用，kernel 不自动投影"
    ),
    "grid_to_g": "实空间 → 倒空间正 FFT（1/npt 归一；密度进 Hartree 前的必经一步）",
    "g_to_grid": "倒空间 → 实空间逆 FFT（×npt；建势/取密度网格值）",
    # ---- 通用网格原语（wave-21/W3；kernel 组） ----
    "integrate_boxes": "格点无关的批量加权内积 ⟨f|g⟩ = Σ conj(f)·g·w（逐盒标量；归一化因子属算符层，本工具不含）",
    "interpolate_grid": (
        "周期均匀 3D 网格批量插值到目标点（值周期；复场可达；句柄可先建后复用，"
        "不每次重建样条表）"
    ),
    "spectral_sum": (
        "任意点集波函数取值 ψ_b(r_p)=Σ_G c_{b,G}·exp(+iG·r_p)（相位和热点核；无 1/√Ω，"
        "G+k 行序由调用方给定）"
    ),
    "build_spherical_grid": (
        "整球求积格点构造（Treutler-M4 简化变体 + Fejér-1 + Lebedev；r² 在组合层乘入；"
        "setup 期一次构造、表可复用）"
    ),
    # ---- 盒原语（wave-22；kernel 组） ----
    "upload_wave_to_boxes": (
        "ψ_G (nband, ng) 上到盒自有格点 (nband, Σnb)（route 枚举单维分派；"
        "spectral 仅 oracle/小例验证、禁生产；消费 setup 驻留 S2/stencil/NUFFT 表）"
    ),
    "accumulate_boxes_to_grid": (
        "C3 返回耦合（W 的真离散伴随 Wᵀ）：盒值原地 += 累加进全局 C-order 网格并返回同一缓冲"
        "（禁第二套 FFT，返回 G 由调用方消费既有 FFT 原语）"
    ),
    "box_fft_to_g": (
        "盒局域 FFT 正变换：values (nbands, Σnb) → complex128 系数（消费 init_box_fft 驻留 plan，"
        "重复 act 零重建）"
    ),
    "box_fft_g_to_boxes": (
        "盒局域 FFT 逆变换：complex128 系数 (nbands, Σnb) → 盒格点值（与 box_fft_to_g 互逆）"
    ),
    "spread_g_to_boxes": (
        "type-2 KB 窗 NUFFT：G 系数 (nbands, ng) → 盒点值 (nbands, Σnb)（kernel_width 在 setup 期"
        "由 init_box_spectral 声明；容差档 w=8 ≤1e-8、w=12 ≤1e-12）"
    ),
    "gather_boxes_to_g": (
        "type-1 KB 窗 NUFFT（spread 离散伴随，C2 返回耦合备选）：盒点值 → G 系数 (nbands, ng)"
        "（kernel_width 由 init_box_spectral 声明）"
    ),
}

#: 数据平面通用可供性（每条 metadata 都附，agent 无需记工具名即可继续探索）。
_GENERIC_ACTIONS = ("inspect_field", "session_status")

#: ``describe_quantity`` 的"未给"哨兵（``data=None`` 是**合法**取值，不能拿 None 当缺省）。
_ABSENT = object()


def describe_quantity(
    quantity: str,
    symbol: str,
    description: str,
    units: str,
    *,
    fmt: dict | None = None,
    provenance: dict | None = None,
    diagnostics: dict | None = None,
    affordances: Sequence[dict] | None = None,
    context: dict | None = None,
    handles: dict | None = None,
    data: object = _ABSENT,
) -> dict:
    """五要素骨架（**不绑定驻留场**）：备料纯值、tool 级结果、验证记录共用这唯一实现。

    ``_prep._describe``（16c-2 预留缝："16c-3 统一接 metadata builder 时只替换实现"）与 MCP server
    的 tool 级 metadata 都调这里，故 schema 版本 / 键名 / 五要素口径只有一处可漂移。

    ``context`` / ``handles`` / ``data`` 只在**给定**时出现：备料原语发生在 ``setup`` 之前，既无
    session 上下文也无句柄，键缺席比"空对象"更诚实（agent 读 ``"handles" in metadata`` 即可分支）。
    """
    record = {
        "schema_version": SCHEMA_VERSION,
        "quantity": quantity,
        "symbol": symbol,
        "physical_description": description,
        "units": units,
        "format": dict(fmt or {}),
        "provenance": dict(provenance or {"tool": quantity}),
        "diagnostics": dict(diagnostics or {}),
        "affordances": [dict(item) for item in (affordances or [])],
    }
    if context is not None:
        record["context"] = dict(context)
    if handles is not None:
        record["handles"] = dict(handles)
    if data is not _ABSENT:
        record["data"] = data
    return record


def status_string(status: object) -> str:
    """pybind11 status 枚举 → JSON 字符串（未登记的枚举/成员即 ``LookupError``）。"""
    enum_name = type(status).__name__
    table = STATUS_STRINGS.get(enum_name)
    member = str(getattr(status, "name", ""))
    if table is None or member not in table:
        raise LookupError(
            f"未登记的 status 枚举 {enum_name}.{member}：先加到 adm.mcp._metadata.STATUS_STRINGS"
        )
    return table[member]


def status_diagnostics(status: object) -> dict:
    """status → 可直接进 metadata ``diagnostics`` 的字典（含非 OK 占位值口径）。"""
    enum_name = type(status).__name__
    text = status_string(status)
    return {
        "status": text,
        "status_enum": f"{enum_name}.{getattr(status, 'name', '')}",
        "status_ok": text == "ok",
        "status_placeholder_note": STATUS_PLACEHOLDERS.get(enum_name, ""),
    }


def inline_payload(values: object) -> object:
    """小数组内联（≤ :data:`INLINE_ELEMENT_LIMIT` 元素）→ JSON 可序列化载荷；超阈值 → ``None``。"""
    array = np.asarray(values)
    if int(array.size) > INLINE_ELEMENT_LIMIT:
        return None
    if np.iscomplexobj(array):
        return {"real": array.real.tolist(), "imag": array.imag.tolist()}
    return array.tolist()


def affordance_entries(spec: FieldSpec) -> list[dict]:
    """该场的可供性列表（字段专属 + 通用数据平面 + 可写时才有的 ``push_field``）。"""
    actions = list(spec.affordances) + list(_GENERIC_ACTIONS)
    if spec.pushable:
        actions.append("push_field")
    seen: list[str] = []
    for action in actions:
        if action not in seen:
            seen.append(action)
    return [{"action": action, "rationale": AFFORDANCES[action]} for action in seen]


def hint_entries(actions: tuple[str, ...]) -> list[dict]:
    """错误 metadata / 诊断用的提示条目（action 取 :data:`AFFORDANCES` 的理由）。"""
    return [{"action": action, "rationale": AFFORDANCES[action]} for action in actions]


def build_metadata(
    spec: FieldSpec,
    values: object,
    *,
    session_id: str,
    backend: str,
    tool: str,
    inputs: tuple[str, ...] = (),
    scf_step: int | None = None,
    kpoint: int | None = None,
    kappa: int | None = None,
    spin: int = 0,
    diagnostics: dict | None = None,
    shape: object = _ABSENT,
    inline: bool = True,
) -> dict:
    """五要素自描述 metadata（``values`` 是该场当前值，只用于 shape/dtype 与内联判断）。

    ``shape`` 缺省（:data:`_ABSENT`）取 ``values`` 的实际形状；显式 ``None`` 表示"形状尚未
    可知"（socket import 方向：形状由 agent 的连接头部给出）。``inline=False`` 时不内联
    ``data``（bulk transport 模式：载荷在段/连接里，不重复进 JSON）。
    """
    array = np.asarray(values)
    if shape is _ABSENT:
        resolved_shape: list[int] | None = list(array.shape)
    elif shape is None:
        resolved_shape = None
    else:
        resolved_shape = [int(value) for value in shape]
    return {
        "schema_version": SCHEMA_VERSION,
        "quantity": spec.name,
        "symbol": spec.symbol,
        "physical_description": spec.description,
        "units": spec.units,
        "format": {
            "dtype": np.dtype(spec.dtype).name,
            "shape": resolved_shape,
            "layout": spec.layout,
            "space": spec.space,
            "shape_rule": describe_shape(spec),
            "normalization": spec.normalization,
        },
        "context": {
            "session_id": session_id,
            "backend": backend,
            "scf_step": scf_step,
            "kpoint": kpoint,
            "kappa": kappa,
            "spin": spin,
            "view_semantics": VIEW_SEMANTICS.get(backend, ""),
        },
        "provenance": {"tool": tool, "inputs": list(inputs)},
        "diagnostics": dict(diagnostics or {}),
        "affordances": affordance_entries(spec),
        "handles": {spec.name: make_handle(session_id, spec.name)},
        "data": inline_payload(array) if inline else None,
    }


def error_metadata(
    *,
    quantity: str,
    code: str,
    message: str,
    tool: str,
    session_id: str | None = None,
    backend: str = "",
    spec: FieldSpec | None = None,
    affordances: tuple[str, ...] = ("list_sessions", "inspect_field"),
) -> dict:
    """解析失败的 metadata（形状与成功路径同构，agent 不必分支解析；错误在 ``error`` 段）。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "quantity": quantity,
        "symbol": spec.symbol if spec is not None else "",
        "physical_description": spec.description if spec is not None else "",
        "units": spec.units if spec is not None else "",
        "format": {},
        "context": {
            "session_id": session_id,
            "backend": backend,
            "scf_step": None,
            "kpoint": None,
            "kappa": None,
            "spin": 0,
            "view_semantics": VIEW_SEMANTICS.get(backend, ""),
        },
        "provenance": {"tool": tool, "inputs": []},
        "diagnostics": {},
        "error": {"code": code, "message": message},
        "affordances": hint_entries(affordances),
        "handles": {},
        "data": None,
    }
