"""RPC codec 的协议常量与 per-op 字段 schema（ADR-0041 D1/D2/D3 + 增补 A1）。

与 C++ `include/adm/rpc/{ops.h,codec.h}` **逐字节镜像**：op 码、dtype_code、字段种类与 per-op
字段序两边必须一致（golden 帧语料 `tests/data/rpc_frames/` 是机械证据）。本模块不含 IO。
"""

from __future__ import annotations

# ---- 帧与协议（ADR-0041 D1） ------------------------------------------------------
REPLY_BIT = 0x80000000
MAGIC = 0x314B4241
#: 协议版本（v2 = 25e-1a pwproj/Dij 块/mapping 上 wire；v3 = 25e-3b 删 KB_C/D 四/E 组场，
#: HELLO 严等无协商）。
VERSION = 3
ENDIAN_MARKER = 0x0102
#: HELLO_ACK 的 `server_flags` 预留位 BF0 =「对端已校验 endian_marker」，其余位必须为 0。
SERVER_FLAG_ENDIAN_MARKER = 1 << 0

DEFAULT_MAX_FRAME_BYTES = 1 << 30
FRAME_HEAD_BYTES = 12
FRAME_LENGTH_BYTES = 8
MIN_FRAME_LENGTH = 4

# ---- 控制帧（0x00xx） ------------------------------------------------------------
OP_HELLO = 0x0001
OP_HELLO_ACK = 0x0002
OP_PING = 0x0003
OP_PONG = 0x0004
OP_SHUTDOWN = 0x0005
OP_ERROR = 0x0006
OP_ABORT = 0x0007

# ---- 生命周期（0x01xx） ----------------------------------------------------------
OP_INIT = 0x0100
OP_SETUP = 0x0101
OP_PREPARE_EIGENSOLVE = 0x0102
OP_PREPARE_KB = 0x0103
OP_PREPARE_RHO = 0x0104
OP_PREPARE_POTENTIAL = 0x0105
OP_PREPARE_FORCES = 0x0106
OP_CLEAN = 0x0107
#: 应力 staging 预分配（4b 的 ``prepare_stress``；16c-4c 补的 MPI 轨生命周期帧）。
#: 18d（多物种）：payload 追加 ``nspecies``（逐物种槽数；须等于 ``PREPARE_FORCES`` 的物种数）。
OP_PREPARE_STRESS = 0x0108
#: 25e-1a：pwproj F 组备料（``prepare_pwproj``）；payload = natom + 逐物种 (l, ζ) ragged + radial_sizes。
OP_PREPARE_PWPROJ = 0x0109
#: 25e-1a：KB 列 → pwproj 列置换表备料（``prepare_kb_from_pwproj``）；payload = int32 一维置换表
#: （Python ``AtomicRadialFlattenedMapping.pwproj_column_indices()`` 下行）。标识符省 ``_FROM_``
#: 以守 RULES §3 下划线 ≤3。
OP_PREPARE_KB_PWPROJ = 0x010A
#: wave-18/B1（ADR-0058 D1 Layer 1）：mask 径向表驻留槽备料（``prepare_mask_radial``）。
#: payload = ``nspecies`` u32 + ``mask_sizes`` ragged（每项 1 元素 int32）。守卫 = SETUP；内容由
#: ``PUSH_FIELD(FIELD_MASK_RADIAL, kappa)`` 下行（无独立 push op）。
OP_PREPARE_MASK_RADIAL = 0x0130
#: wave-21/E3（ADR-0062 K3）：小盒几何驻留槽备料（``prepare_boxes``）。
#: 守卫 = SETUP；内容由 ``PUSH_FIELD(FIELD_BOX_*, ik=-1)`` 五张盒自有格点场下行（无独立 push op）。
#: 〔wave-22/B5-del（ADR-0064 D6.5）：payload 缩为 ``nbox`` u32 + ``box_grid_offsets`` int64 一维
#: （长 nbox+1，盒自有格点 ``prod(n_a)`` 前缀和）——旧全局子集几何的 offsets/nimage 两槽随四场
#: 退役删去；不 bump ``VERSION``（本地分支无外部消费方）。〕
OP_PREPARE_BOXES = 0x0131
#: wave-21/E4（ADR-0062 K2）：球格点求积表驻留槽备料（``prepare_box_spherical``）。
#: payload = ``points`` f64 一维（(npoint,3) 展平）+ ``weights`` f64 一维（(npoint,)）。
#: 守卫 = SETUP；两表随请求整块下行（setup 期一次），无独立 push op / 回复字段。
OP_PREPARE_BOX_SPHERICAL = 0x0132
#: wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表驻留侧构建（``prepare_box_cache``；
#: 纯 C++ 构建、无 host 大数组下行）。payload = ``box_species`` int32 一维（长 nbox）+
#: ``rc_by_species`` f64 一维（长 nspecies）+ ``spherical_offsets`` int64 一维（长 nspecies+1；
#: 空 = 球格点未 setup）+ ``mask_nodes`` ragged + ``mask_values`` ragged（逐物种 Wang mask 径向
#: 表）+ ``s1_key`` u64 + ``s2_key`` u64 + ``eta`` f64（wave-38/RS-C1：Wang mask 参数
#: η = q_c·r_c，由 q_max = 2η/r_c 推带限半径）。回复 = (S1 构造计数, S2 重建计数) u64 两字段。
#: 守卫 = SETUP + PREPARE_FORCES + PREPARE_BOXES + PREPARE_PWPROJ；wire 纯追加、不 bump VERSION。
OP_PREPARE_BOX_CACHE = 0x0133
#: wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：长程局域势 G 表 ``vloc_lr_g`` setup 驻留构建
#: （``prepare_vloc_lr``；驻留侧就地构建、无 host 大数组下行）。payload = ``key`` u64；回复 =
#: ``build_count`` u64（同 key 跳过重算）。守卫 = SETUP + PREPARE_POTENTIAL + PREPARE_FORCES +
#: PREPARE_BOX_CACHE；wire 纯追加、不 bump VERSION。
OP_PREPARE_VLOC_LR = 0x0134
#: wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 核驻留句柄备料（``prepare_box_fft`` /
#: ``prepare_box_spectral``；驻留侧就地构建、无 host 大数组下行）。``OP_PREPARE_BOX_FFT``
#: payload = ``key`` u64 → 回复 ``(plan_build_count, plan_bytes)`` u64 两字段；
#: ``OP_PREPARE_BOX_SPECTRAL`` payload = ``(kernel_width u32, key u64)`` → 回复
#: ``(window_build_count, window_bytes, plan_bytes)`` u64 + ``padded_shapes`` int64 数组
#: (nbox,3)。守卫 = SETUP + PREPARE_BOXES；wire 纯追加、不 bump VERSION。
OP_PREPARE_BOX_FFT = 0x0135
OP_PREPARE_BOX_SPECTRAL = 0x0136
#: wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划驻留槽（新语义 + 新 id；Python 单一实现构建
#: owned_range 划分与盒→rank 路由表，setup 一次下推；C++ 只消费）。payload = ``nrank`` u32 +
#: ``nbox`` u32 + ``positions_key`` u64 + ``declaration_key`` u64 + ``owned_ranges`` int64 一维
#: （长 2·nrank）+ ``route`` int64 一维（长 nbox）；回复 = ``build_count`` u64（同值不重建）。
#: 守卫 = SETUP + PREPARE_BOXES；wire 纯追加、不 bump ``VERSION``。
OP_PREPARE_BOX_RANK = 0x0137
#: U1 收尾：v_sr 逐物种径向小表显式读回（ADR-0056 数据面；每物种 KB 级 setup 小表）。
#: payload = ``kappa`` u32；回复 = ``[nodes f64 数组, values f64 数组, cutoff_radius f64]``。
#: 守卫 = PREPARE_VLOC_LR；wire 纯追加、不 bump ``VERSION``。
OP_VLOC_SR_TABLES = 0x0138

# ---- 服务端原语（0x02xx）：数值热点 + 序列打包 + 纯通信交换 -------------------------
# 段语义与 C++ `include/adm/rpc/ops.h` 镜像：0x02xx 为不经 FETCH/PUSH 场数据平面、直读驻留
# context 的服务端原语（数值热点、批量序列打包、slab ↔ 小盒纯通信交换）；数据平面 0x03xx 专指
# 驻留场 FETCH/PUSH。
# 〔wave-21/W5 澄清（ADR-0063 D1）：原措辞「不访问驻留场」应为「不经场数据平面」——数值热点
# （OP_HPSI 0x0201 先例与 W5 小盒 act 核）显然读驻留 context；这是措辞澄清非段语义变更。〕
OP_EIGENSOLVE = 0x0200
OP_HPSI = 0x0201
OP_RAYLEIGH_RITZ = 0x0202
OP_ACCEPT_WFC = 0x0203
OP_RHO_FROM_WFC = 0x0204
OP_POTENTIAL_GRID = 0x0205
OP_GRID_TO_G = 0x0206
OP_G_TO_GRID = 0x0207
OP_FORCES = 0x0208
#: 应力七分项（16c-4c）：逐 k 两项 + 全局五项；都调 4b 的 ``context_stress_*`` 绑定。
#: 18d（多物种）：④局域/⑤非局域/⑦NLCC 三个逐物种项的 payload 追加 ``kappa``（物种序号）。
OP_STRESS_KINETIC = 0x0209
OP_STRESS_NONLOCAL = 0x020A
OP_STRESS_HARTREE = 0x020B
OP_STRESS_XC = 0x020C
OP_STRESS_LOCAL = 0x020D
OP_STRESS_NLCC = 0x020E
OP_STRESS_EWALD = 0x020F
#: 18f：自旋 / GGA 的 XC 应力三项（纯追加 op 码；既有帧字节零改）。
#: per-channel 场走**显式输入操作数**（P>1 = rank 序分段整块，服务端 scatterv，同 HPSI）。
OP_STRESS_XC_SPIN = 0x0210
OP_STRESS_GGA_FLUX = 0x0211
OP_STRESS_FLUX_SPIN = 0x0212
#: 25e-1a：KB 序 P 驻留就地算（逐 k，``context_kb_from_pwproj(ik)``）；payload = ik。
OP_KB_FROM_PWPROJ = 0x0213
#: wave-21/W5（ADR-0063 D1/D2）：小盒策略 act 的 server 侧核（一 kind 一 op；请求只带 batch 系数
#: 与 O(natom) ``species_index``，几何/球格点/kb 组/pwproj 径向表/vloc_g/通信计划消费驻留
#: context；回复 = 叶子结果 complex128 数组）。wire 纯追加（不 bump ``VERSION``）：
#:   VLOC_SR ``[ik, coefficients]`` → ``(nband, ng_w)``；VLOC_LR ``[ik]`` → ``(npt,)``；
#:   KB_UNIFORM / KB_SPHERICAL ``[ik, coefficients, species_index]`` → ``(nband, ng_w)``。
OP_BOX_VLOC_SR = 0x0214
OP_BOX_VLOC_LR = 0x0215
OP_BOX_KB_UNIFORM = 0x0216
OP_BOX_KB_SPHERICAL = 0x0217
#: wave-22/B2b（ADR-0064 D6.4）：会话驻留惰性块 ``psinkr`` 的驻留侧 ensure（当前 (ik, iband)
#: 的实空间 ψ iFFT；服务端直读驻留 ``wfc(ik)`` 写驻留 psinkr 槽）。payload = ``[ik u32, iband
#: u32, wfc_version u64]``；回复 = ``ifft_count`` u64（累计 iFFT 计数 = psinkr ensure iFFT +
#: wave-22/B6b-2 盒路径自行 iFFT；标签相同且就绪 ⇒ 零 iFFT、计数不变）。
#: 守卫 = SETUP + PREPARE_EIGENSOLVE；wire 纯追加、不 bump VERSION。
OP_PSINKR = 0x0218
#: wave-39/W2-B（ADR-0085 D7）：盒 Hψ（写驻留 hpsi_apply，空回复）与盒 eigensolve。
#: wire 纯追加、不 bump VERSION；码值 >0x0213 不进 EXEC_SEQUENCE 白名单。
OP_BOX_HPSI = 0x0219
OP_BOX_EIGENSOLVE = 0x021A
#: wave-39/W3-B1（ADR-0085 D6）：H_box 属主空间分治 10 槽通信结构统计。
#: 请求 ``[reset_flag u32]``（非零时先取快照再清零）；回复 = 10 元素 int64 ARRAY。
OP_BOX_DOMAIN_STATS = 0x021B
#: wave-39/W3-C（ADR-0085 D3）：盒能量 server 标量归约（8 个 float64 标量）。
OP_BOX_ENERGY = 0x021C
#: wave-39/W4-2（ADR-0085 D4）：盒自洽力 server 计算（请求全小数组/标量；
#: 回复 = ``(3·natom,)`` float64 ARRAY）。
OP_BOX_FORCES = 0x021D
#: wave-39/W5（ADR-0085 D5）：盒自洽应力三成分（S_sr_box/S_kb_box/S_lr）server 计算
#: （请求全小数组/标量；回复 = 18 元素 float64 ARRAY：``[S_sr(6), S_kb(6), S_lr(6)]``）。
OP_BOX_STRESS = 0x021E
#: wave-39/W6-3a（ADR-0085 A3.3 G-C）：通用二次型能量/导数收缩（replicated 全量显式输入）。
OP_QUADRATIC_CONTRACT = 0x021F
#: wave-39/W6-3a（ADR-0085 A3.3 G-D）：通用 G 空间形式因子力与能量（本地 G 块分段输入）。
OP_FIELD_FORM_FACTOR = 0x0221
#: wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集紧凑 stencil 登记/驻留（回复 token u64）。
OP_POINT_STENCIL_STORE = 0x0222
#: wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集 W（gather）与 Wᵀ（scatter）。
OP_POINT_STENCIL_GATHER = 0x0223
OP_POINT_STENCIL_SCATTER = 0x0224
#: wave-39/W6-3b（ADR-0085 A3.3 G-B）：通用径向/基函数值表与 ∇_r 梯度表（server C++ 核）。
OP_RADIAL_BASIS_TABLE = 0x0225
#: wave-17：批量序列执行——N 个热点原语请求打包成 1 帧，server 侧循环分派后一次回全部子回复。
#: 子 op 只允许已登记热点原语（``OP_EIGENSOLVE``..``OP_KB_FROM_PWPROJ``；禁嵌套序列/生命周期/
#: 数据平面）；子调用遇服务端语义拒绝（status ≥ 0x0100）即停手（后续子调用不执行），失败子回复
#: 留在 RESULTS 尾。内核枚举非 OK（status ≤ 6）是**结果**不是失败，继续执行。
OP_EXEC_SEQUENCE = 0x0220
#: wave-18/B1（ADR-0058 D4 阶段 B；ADR-0060 D6 还原 B1 卡契约名）：slab ↔ 原子小盒的跨 rank
#: 数据交换（C++ free function ``adm.parallel.exchange_slab_to_box`` / ``exchange_box_to_slab``
#: 的 RPC 面；内部只用 comm_ops 的 alltoallv）。请求 = ``[box_offsets i64, point_owner i32,
#: point_offset i64, 操作数]``：``OP_EXCHANGE_SLAB_TO_BOX`` 操作数是全局 slab（explicit
#: complex128 输入），回复逐盒 ragged；``OP_EXCHANGE_BOX_TO_SLAB`` 操作数是逐盒 ragged 场值，
#: 回复单个全局 slab 数组（density 布局，累加语义）。
OP_EXCHANGE_SLAB_TO_BOX = 0x0230
OP_EXCHANGE_BOX_TO_SLAB = 0x0231

# ---- 数据平面（0x03xx） ----------------------------------------------------------
OP_FETCH_METADATA = 0x0300
OP_FETCH_FIELD = 0x0301
OP_PUSH_FIELD = 0x0302

# ---- FETCH_METADATA ready 位 -----------------------------------------------------
READY_SETUP = 1 << 0
READY_EIGENSOLVE = 1 << 1
READY_KB = 1 << 2
READY_RHO = 1 << 3
READY_POTENTIAL = 1 << 4
READY_FORCES = 1 << 5
#: 应力 staging（``prepare_stress``）就绪位（16c-4c 纯追加：位宽不变、schema 不变）。
READY_STRESS = 1 << 6
#: pwproj F 组（``prepare_pwproj``）就绪位（25e-1a 纯追加：位宽不变、schema 不变）。
READY_PWPROJ = 1 << 7
#: 小盒几何槽（``prepare_boxes``）就绪位（wave-21/E3 纯追加：位宽不变、schema 不变）。
READY_BOXES = 1 << 8
#: 球格点求积表槽（``prepare_box_spherical``）就绪位（wave-21/E4 纯追加：位宽不变、schema 不变）。
READY_BOX_SPHERICAL = 1 << 9
#: 〔wave-22/B5-del 退休，位不复用〕1 << 10 = 旧全局子集盒通信计划两张场都 PUSH 后的就绪位
#: （wave-21/W5；计划随 legacy 全局下标退役）。
#: S1/S2 盒缓存表都就绪（``OP_PREPARE_BOX_CACHE`` 之后；wave-22/B2a 纯追加）。
READY_BOX_CACHE = 1 << 11
#: 长程局域势 G 表就绪（``OP_PREPARE_VLOC_LR`` 之后；wave-22/B2b 纯追加）。
READY_VLOC_LR = 1 << 12
#: psinkr 惰性块就绪（已 ensure 且标签未失效；wave-22/B2b 纯追加）。
READY_PSINKR = 1 << 13
#: 盒局域 FFT plan 缓存 / NUFFT 窗表就绪（wave-22/B3 纯追加：位宽不变、schema 不变）。
READY_BOX_FFT = 1 << 14
READY_BOX_SPECTRAL = 1 << 15
#: 盒→rank 划分计划就绪（``OP_PREPARE_BOX_RANK`` 之后；wave-22/B6a-1a 纯追加；旧计划位 1 << 10
#: 退休不复用）。
READY_BOX_RANK = 1 << 16

# ---- 驻留场 id（FETCH_FIELD/PUSH_FIELD） ----------------------------------------
FIELD_EVALS = 0x0001
FIELD_KINETIC = 0x0002
FIELD_G_SHIFTED = 0x0003
FIELD_KB_P = 0x0004
#: 〔25e-3b 退休，id 不复用〕0x0005 = 全矩阵 KB 耦合场（观测/适配器随块化删除）。
FIELD_RHO_GRID = 0x0006
FIELD_RHO_COMPLEX = 0x0007
FIELD_RHO_G = 0x0008
FIELD_VH_G = 0x0009
FIELD_VLOC_G = 0x000A
FIELD_VXC_GRID = 0x000B
FIELD_VXC_COMPLEX = 0x000C
FIELD_VXC_G = 0x000D
FIELD_POTENTIAL_GRID_FIELD = 0x000E
FIELD_WFC = 0x000F
FIELD_WFC_BACK = 0x0010
FIELD_HPSI_APPLY = 0x0011
FIELD_HPSI_ROTATED = 0x0012
FIELD_POSITIONS = 0x0013
FIELD_CHARGES = 0x0014
#: 〔25e-3b 退休，id 不复用〕0x0015-0x0018 = D 径向四槽（径向表统一走 pwproj F 组）。
FIELD_VLOC_FORM_FACTOR = 0x0019
FIELD_CORE_FORM_FACTOR = 0x001A
# ---- 应力 staging（16c-4c；T3c-4b 的 12 张表，单物种 ⇒ 全部无索引槽）---------------
FIELD_STRESS_G_CART = 0x001B
FIELD_STRESS_G_SQUARED = 0x001C
FIELD_STRESS_STRUCTURE_FACTOR = 0x001D
FIELD_STRESS_VXC_G = 0x001E
#: Ewald 六表按**块分段**承载（容量尺寸驻留，本 rank 只填前缀，见 ``_mpi/fields.BLOCKS``）。
FIELD_STRESS_EWG_CART = 0x001F
FIELD_STRESS_EWG_SQUARED = 0x0020
FIELD_STRESS_EWG_SFAC = 0x0021
FIELD_STRESS_PAIR_VECTORS = 0x0022
FIELD_STRESS_PAIR_DISTANCES = 0x0023
FIELD_STRESS_PAIR_QPROD = 0x0024
FIELD_STRESS_LOCAL_RADIAL = 0x0025
FIELD_STRESS_CORE_RADIAL = 0x0026
#: 18d（多物种）：逐物种结构槽位（wire 索引槽 = 物种序号）。
#: ``positions_κ`` = 该物种原子子集 ``(natom_κ, 3)``；``Z_κ`` = 标量槽长 1。
FIELD_STRESS_POSITIONS = 0x0027
FIELD_STRESS_VALENCE_CHARGE = 0x0028
#: 〔25e-3b 退休，id 不复用〕0x0029 = E 组耦合槽（应力核消费驻留 kb_c_block）。
#: 25e-1a：KB 驻留链 f64 数据场（逐物种索引槽；0x002A..0x002D 段，禁复用/改既有 id）。
FIELD_PWPROJ_RADIAL = 0x002A
FIELD_PWPROJ_GRID_RADIUS = 0x002B
FIELD_PWPROJ_GRID_WEIGHTS = 0x002C
FIELD_KB_C_BLOCK = 0x002D
#: wave-18/B1（ADR-0058 D1 Layer 1）：Wang mask 径向表（**逐物种**索引槽 ``kappa``，f64，
#: 长 ``mask_sizes[kappa]``；各 rank 同值）。下行/读回都走通用数据平面的 ``PUSH_FIELD`` /
#: ``FETCH_FIELD``（无独立 push op）。
FIELD_MASK_RADIAL = 0x0030
#: 〔wave-22/B5-del 退休，id 不复用〕0x0031..0x0034 = wave-21/E3 的旧全局子集盒几何四场
#: （全局展平下标 / 均匀求积权重 / 周期镜像偏移 / 盒格点 mask 采样，f64、无索引槽）。场本体与
#: 消费方随 B5-del 退役；盒自有格点五场见下（0x0039..0x003D）。
#: wave-21/E4（ADR-0062 K2）：球格点求积两表（f64；无索引槽 ``ik = -1``；各 rank 同值）。
#: ``FIELD_BOX_SPHERICAL_POINTS`` = (npoint_sph, 3) 展平（相对原子中心，Bohr）/
#: ``FIELD_BOX_SPHERICAL_WEIGHTS`` = (npoint_sph,) 含 r² 体积元与 Jacobian（Bohr³）。
FIELD_BOX_SPHERICAL_POINTS = 0x0035
FIELD_BOX_SPHERICAL_WEIGHTS = 0x0036
#: 〔wave-22/B5-del 退休，id 不复用〕0x0037 / 0x0038 = wave-21/W5 的旧全局子集盒通信计划两张
#: 全局表（逐盒点 slab owner rank / owner slab 内局部偏移，f64 精确保存整数语义）。计划随
#: legacy 全局下标退役；B6 重建新计划语义（盒→rank 分派 + 上盒路由表）。
#: wave-22/B1（ADR-0064 D2/D6.3）：盒自有格点五场（f64；无索引槽 ``ik = -1``；各 rank 同值）。
#: ``FIELD_BOX_GRID_ORIGIN`` / ``FIELD_BOX_GRID_SPACING`` = (nbox, 3) 展平（Bohr）；
#: ``FIELD_BOX_GRID_SHAPE`` = (nbox, 3) 展平（f64 精确保存整数语义 n_a，E3 口径）；
#: ``FIELD_BOX_GRID_WEIGHTS`` = (Σnb,) 逐点 ΔV = hx·hy·hz（盒升序串联，Bohr³，兼容 W1 逐点形态）；
#: ``FIELD_BOX_GRID_MASK`` = (Σnb,) Wang mask 在自有格点上的采样（setup 一次）。
#: 定尺：``OP_PREPARE_BOXES`` 的盒自有格点 ``box_grid_offsets``（末项 = Σnb）；就绪：``READY_BOXES``。
FIELD_BOX_GRID_ORIGIN = 0x0039
FIELD_BOX_GRID_SPACING = 0x003A
FIELD_BOX_GRID_SHAPE = 0x003B
FIELD_BOX_GRID_WEIGHTS = 0x003C
FIELD_BOX_GRID_MASK = 0x003D
#: wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表五场（f64；无索引槽 ``ik = -1``；
#: 各 rank 同值 replicated；由 ``OP_PREPARE_BOX_CACHE`` 在驻留侧构建，只读驻留）。
#: ``FIELD_BOX_BETAY_UNIFORM`` = kb β·Y 盒表（逐盒 ``(nrow_κ, npoint_b)`` 行主序相接；不折 w）；
#: ``FIELD_BOX_BETAY_SPHERICAL`` = kb β·Y 球格点表（逐物种 ``(nrow_κ, npoint_sph_κ)``）；
#: ``FIELD_BOX_SHORT_VALUES`` = v_sr 盒表 ``(Σnb,)``；
#: ``FIELD_BOX_UPLOAD_WEIGHTS`` / ``FIELD_BOX_UPLOAD_OFFSETS`` = 上盒 stencil ``(Σnb·64,)``
#: （偏移 f64 精确保存整数语义 = W2 pad+wrap 表 C-order 偏移）。就绪：``READY_BOX_CACHE``。
FIELD_BOX_BETAY_UNIFORM = 0x003E
FIELD_BOX_BETAY_SPHERICAL = 0x003F
FIELD_BOX_SHORT_VALUES = 0x0040
FIELD_BOX_UPLOAD_WEIGHTS = 0x0041
FIELD_BOX_UPLOAD_OFFSETS = 0x0042
#: wave-22/B2b（ADR-0064 D6.4/D6.5）：新驻留场两场（complex128；无索引槽 ``ik = -1``）。
#: ``FIELD_VLOC_LR_G`` = 长程局域势 G 表（ng_density，density 倒空间行序；``OP_PREPARE_VLOC_LR``
#: 驻留侧构建；就绪 = ``READY_VLOC_LR``）。``FIELD_PSINKR`` = psinkr 惰性块（当前 (ik, iband)
#: 的实空间 ψ，density 实空间 slab 布局；就绪 = 已 ensure；SLAB 归并口径）。
FIELD_VLOC_LR_G = 0x0043
FIELD_PSINKR = 0x0044
#: wave-22/B5a-sph（ADR-0064 D6.5）：球格点 stencil S2 表两场（f64；无索引槽 ``ik = -1``；各
#: rank 同值 replicated；由既有 ``OP_PREPARE_BOX_CACHE`` 在驻留侧同批构建，就绪 =
#: ``READY_BOX_CACHE``；纯追加、不 bump ``VERSION``）。
#: ``FIELD_SPHERICAL_UPLOAD_WEIGHTS`` / ``FIELD_SPHERICAL_UPLOAD_OFFSETS`` = kb 球格点
#: ψ 上盒 stencil ``(S·64,)``（S = Σ_b npoint_sph_{κ(b)}；偏移 f64 精确保存整数语义 = W2
#: pad+wrap 表 C-order 偏移；同一 free function ``build_interpolation_stencil``）。
FIELD_SPHERICAL_UPLOAD_WEIGHTS = 0x0045
FIELD_SPHERICAL_UPLOAD_OFFSETS = 0x0046
#: wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划两场（f64；无索引槽 ``ik = -1``；各 rank
#: 同值 replicated；f64 精确保存整数语义；由 ``OP_PREPARE_BOX_RANK`` 一次性下推，就绪 =
#: ``READY_BOX_RANK``）。``FIELD_BOX_RANK_RANGES`` = (nrank, 2) 展平（每 rank owned 区间
#: ``[begin, stop)``，无重叠无遗漏）；``FIELD_BOX_RANK_ROUTE`` = (nbox,) 每盒 owner rank。
FIELD_BOX_RANK_RANGES = 0x0047
FIELD_BOX_RANK_ROUTE = 0x0048
#: ADR-0085 D4/D8 纯追加：v_sr 盒点空间梯度表（(Σnb,3) 点主序展平 `flat[3p+comp]`；与
#: `FIELD_BOX_SHORT_VALUES` 同批构建/就绪）与固定盒点绝对坐标（(Σnb,3) 展平）。
FIELD_BOX_SHORT_GRADIENT = 0x0049
FIELD_BOX_POINTS = 0x004A
#: ADR-0085 D4 纯追加：uniform β·Y Cartesian 梯度表（逐盒 ``(3·nrow_κ, npoint_b)`` 行主序相接，
#: 行序 = ``3·table_row + component``；与 ``FIELD_BOX_BETAY_UNIFORM`` 同批构建/同就绪位）。
FIELD_BOX_UNIFORM_GRADIENT = 0x004B

# ---- 字段种类 token（不上 wire，只决定编解码动作） --------------------------------
U16 = "u16"
U32 = "u32"
U64 = "u64"
I32 = "i32"
F64 = "f64"
STRING = "str"
ARRAY = "array"
OPTIONAL_ARRAY = "optional_array"
RAGGED = "ragged"
#: 批量序列字段（wave-17）：SEQUENCE = ``[[op: u32, bin sub_payload], ...]``（逐项子请求的
#: 完整 payload 字节）；RESULTS = ``[bin sub_reply, ...]``（逐项子回复的完整 payload 字节）。
SEQUENCE = "sequence"
RESULTS = "results"

#: 请求/控制帧 payload 的 per-op 固定序（与 codec C++ SCHEMAS 表逐项对应）。
#: `OP_ABORT` 刻意不在表内（卡 §B2）：rank0→workers 内部广播，不上 socket、无 codec schema。
REQUEST_SCHEMA: dict[int, tuple[str, ...]] = {
    OP_HELLO: (U32, U32, U16),
    OP_HELLO_ACK: (U32, U32, U32, STRING),
    OP_PING: (U64,),
    OP_PONG: (U64,),
    OP_SHUTDOWN: (),
    OP_INIT: (U32,),
    OP_SETUP: (ARRAY, F64, ARRAY),
    OP_PREPARE_EIGENSOLVE: (U32, U32),
    OP_PREPARE_KB: (ARRAY, U32),
    OP_PREPARE_RHO: (),
    OP_PREPARE_POTENTIAL: (),
    OP_PREPARE_FORCES: (U32, RAGGED, RAGGED, ARRAY, ARRAY, F64),
    OP_PREPARE_STRESS: (F64, U32),
    # 25e-1a：natom + 逐物种 (l, ζ) ragged + radial_sizes ragged（每项 1 元素 int32）。
    OP_PREPARE_PWPROJ: (U32, RAGGED, RAGGED, RAGGED),
    # 25e-1a：mapping 置换表（int32 一维，rank 长）。
    OP_PREPARE_KB_PWPROJ: (ARRAY,),
    # wave-18/B1：mask 径向表槽备料（nspecies + 逐物种 1 元素 int32 ragged）。
    OP_PREPARE_MASK_RADIAL: (U32, RAGGED),
    # wave-21/E3 小盒几何槽备料；wave-22/B5-del 缩 schema：nbox + 盒自有格点 box_grid_offsets
    # int64 前缀和（旧全局子集几何的 offsets/nimage 两槽随四场退役；不 bump VERSION）。
    OP_PREPARE_BOXES: (U32, ARRAY),
    # wave-21/E4：球格点求积表备料（points (npoint,3) 展平 + weights (npoint,)）。
    OP_PREPARE_BOX_SPHERICAL: (ARRAY, ARRAY),
    # wave-22/B2a：S1/S2 盒缓存表驻留侧构建（box_species + rc + spherical_offsets +
    # mask_nodes/mask_values ragged + 两个 key + eta + beta_support_radii）+ ADR-0085 D4/D8
    # 尾部追加（box_points + box_refine + box_anchor_centers）；wire 纯追加不 bump VERSION。
    OP_PREPARE_BOX_CACHE: (
        ARRAY, ARRAY, ARRAY, RAGGED, RAGGED, U64, U64, F64, ARRAY, ARRAY, U64, ARRAY,
    ),
    # wave-22/B2b：长程局域势 G 表构建（key u64；驻留侧就地构建）；psinkr 惰性 ensure
    # （[ik, iband, wfc_version]；标签相同 ⇒ 零 iFFT）。wire 纯追加不 bump VERSION。
    # U1（ADR-0087 A2）：尾部纯追加方法分派 —— method 码 u32（0=mask/1=erf，"erfc" 客户端
    # 归一为 "erf"）+ 5 个方法参数 f64（beta_er/rmax_sr/tol_sr_boundary/tol_mask_boundary/
    # sr_dr）+ reuse_box_short u32 + 逐物种 z_valence f64 数组（erf 用）。
    # U1 收尾：尾部纯追加逐物种 V_loc 径向表（local_nodes/local_values ragged；非盒独立模式）。
    OP_PREPARE_VLOC_LR: (U64, U32, F64, F64, F64, F64, F64, U32, ARRAY, RAGGED, RAGGED,
                         ARRAY, RAGGED, RAGGED),
    OP_VLOC_SR_TABLES: (U32,),
    # wave-22/B3：盒局域 FFT / NUFFT 句柄备料（key / width+key）。
    OP_PREPARE_BOX_FFT: (U64,),
    OP_PREPARE_BOX_SPECTRAL: (U32, U64),
    # wave-22/B6a-1a：盒→rank 划分计划（nrank + nbox + 两指纹 key + ranges/route int64 数组）。
    OP_PREPARE_BOX_RANK: (U32, U32, U64, U64, ARRAY, ARRAY),
    OP_PSINKR: (U32, U32, U64),
    OP_CLEAN: (),
    # wave-37/DB-C1：尾部追加 residual_tolerance（F64；wire 纯追加、不 bump VERSION）。
    OP_EIGENSOLVE: (U32, U32, F64, U32, U32, U32, F64),
    OP_HPSI: (U32, OPTIONAL_ARRAY, OPTIONAL_ARRAY),
    OP_BOX_HPSI: (U32, OPTIONAL_ARRAY, U32, ARRAY, ARRAY, ARRAY),
    OP_BOX_EIGENSOLVE: (U32, U32, F64, U32, U32, U32, F64, U32, ARRAY, ARRAY, ARRAY),
    OP_BOX_DOMAIN_STATS: (U32,),
    # ADR-0085 A5.1（W6-1 验收整改）：尾部纯追加 (n_rows u32, temp_wfc_rows OPTIONAL_ARRAY)
    # 供 nspin=2 显式传临时拼接带，server 本地 RAII 恢复驻留 wfc；n_rows=0 时无临时行。
    OP_BOX_ENERGY: (U32, U32, ARRAY, ARRAY, ARRAY, ARRAY, U32, OPTIONAL_ARRAY),
    OP_BOX_FORCES: (U32, U32, ARRAY, ARRAY, ARRAY, ARRAY, F64, U32, OPTIONAL_ARRAY),
    OP_BOX_STRESS: (U32, U32, ARRAY, ARRAY, ARRAY, ARRAY, U32, OPTIONAL_ARRAY),
    OP_QUADRATIC_CONTRACT: (U32, U32, U32, F64, ARRAY, ARRAY, ARRAY, ARRAY, ARRAY, ARRAY),
    OP_FIELD_FORM_FACTOR: (U32, F64, F64, ARRAY, ARRAY, ARRAY, OPTIONAL_ARRAY),
    OP_POINT_STENCIL_STORE: (U32, ARRAY, ARRAY),
    OP_POINT_STENCIL_GATHER: (U64, U32, U32, ARRAY),
    OP_POINT_STENCIL_SCATTER: (U64, U32, U32, F64, ARRAY),
    OP_RADIAL_BASIS_TABLE: (U32, U32, U32, ARRAY, ARRAY, ARRAY, F64, ARRAY, ARRAY),
    OP_RAYLEIGH_RITZ: (U32, U32),
    OP_ACCEPT_WFC: (U32,),
    OP_RHO_FROM_WFC: (U32, OPTIONAL_ARRAY, ARRAY),
    OP_POTENTIAL_GRID: (),
    OP_GRID_TO_G: (OPTIONAL_ARRAY, OPTIONAL_ARRAY),
    OP_G_TO_GRID: (OPTIONAL_ARRAY, OPTIONAL_ARRAY),
    OP_FORCES: (ARRAY, RAGGED, ARRAY, RAGGED, ARRAY, F64),
    OP_STRESS_KINETIC: (U32, ARRAY),
    OP_STRESS_NONLOCAL: (U32, ARRAY, ARRAY, ARRAY, U32),
    OP_STRESS_HARTREE: (F64,),
    OP_STRESS_XC: (F64,),
    OP_STRESS_LOCAL: (F64, U32),
    OP_STRESS_NLCC: (F64, U32),
    OP_STRESS_EWALD: (F64, F64, U64, U64),
    OP_STRESS_XC_SPIN: (F64, ARRAY, ARRAY),
    OP_STRESS_GGA_FLUX: (ARRAY, ARRAY),
    OP_STRESS_FLUX_SPIN: (ARRAY, ARRAY),
    # 25e-1a：KB 序 P 驻留就地算（逐 k）。
    OP_KB_FROM_PWPROJ: (U32,),
    # wave-21/W5：小盒策略 act 的 server 侧核（batch 系数 + species_index；VLOC_LR 只带 ik）。
    OP_BOX_VLOC_SR: (U32, ARRAY),
    OP_BOX_VLOC_LR: (U32,),
    OP_BOX_KB_UNIFORM: (U32, ARRAY, ARRAY),
    OP_BOX_KB_SPHERICAL: (U32, ARRAY, ARRAY),
    # wave-17：批量序列（1 个 SEQUENCE 字段承载全部子请求）。
    OP_EXEC_SEQUENCE: (SEQUENCE,),
    # wave-18/B1：slab ↔ 小盒交换（前 3 字段 = 全局计划表；第 4 字段按方向不同）。
    OP_EXCHANGE_SLAB_TO_BOX: (ARRAY, ARRAY, ARRAY, ARRAY),
    OP_EXCHANGE_BOX_TO_SLAB: (ARRAY, ARRAY, ARRAY, RAGGED),
    OP_FETCH_METADATA: (),
    OP_FETCH_FIELD: (U16, I32),
    OP_PUSH_FIELD: (U16, I32, RAGGED),
}

#: 回复 payload 的 per-op 字段序（**不含** [u32 status] 前缀；status != 0 时无结果字段）。
REPLY_SCHEMA: dict[int, tuple[str, ...]] = {
    OP_INIT: (),
    OP_SETUP: (),
    OP_PREPARE_EIGENSOLVE: (),
    OP_PREPARE_KB: (),
    OP_PREPARE_RHO: (),
    OP_PREPARE_POTENTIAL: (),
    OP_PREPARE_FORCES: (),
    OP_PREPARE_STRESS: (),
    OP_PREPARE_PWPROJ: (),
    OP_PREPARE_KB_PWPROJ: (),
    OP_PREPARE_MASK_RADIAL: (),
    OP_PREPARE_BOXES: (),
    OP_PREPARE_BOX_SPHERICAL: (),
    # wave-22/B2a：回复 = (S1 构造计数, S2 重建计数) u64 两字段（计量硬门）。
    OP_PREPARE_BOX_CACHE: (U64, U64),
    # wave-22/B2b：vloc_lr_g 累计构建计数；psinkr 累计 iFFT 计数（度量硬门）。
    OP_PREPARE_VLOC_LR: (U64,),
    OP_VLOC_SR_TABLES: (ARRAY, ARRAY, F64),
    # wave-22/B3：盒局域 FFT = (计米 count, plan_bytes)；NUFFT = (count, window_bytes,
    # plan_bytes, padded_shapes int64 (nbox,3) 数组)。
    OP_PREPARE_BOX_FFT: (U64, U64),
    OP_PREPARE_BOX_SPECTRAL: (U64, U64, U64, ARRAY),
    OP_PREPARE_BOX_RANK: (U64,),
    OP_PSINKR: (U64,),
    OP_CLEAN: (),
    # wave-37/DB-C1：第三个字段 = 逐带真残差范数（float64 ARRAY）。
    OP_EIGENSOLVE: (ARRAY, U64, ARRAY),
    OP_BOX_EIGENSOLVE: (ARRAY, U64, ARRAY),
    OP_BOX_DOMAIN_STATS: (ARRAY,),
    OP_BOX_ENERGY: (ARRAY,),
    OP_BOX_FORCES: (ARRAY,),
    OP_BOX_STRESS: (ARRAY,),
    OP_QUADRATIC_CONTRACT: (ARRAY,),
    OP_FIELD_FORM_FACTOR: (ARRAY,),
    OP_POINT_STENCIL_STORE: (U64,),
    OP_POINT_STENCIL_GATHER: (ARRAY,),
    OP_POINT_STENCIL_SCATTER: (ARRAY,),
    OP_RADIAL_BASIS_TABLE: (ARRAY,),
    OP_HPSI: (),
    OP_BOX_HPSI: (),
    OP_RAYLEIGH_RITZ: (ARRAY, ARRAY, ARRAY),
    OP_ACCEPT_WFC: (),
    OP_RHO_FROM_WFC: (),
    OP_POTENTIAL_GRID: (),
    OP_GRID_TO_G: (),
    OP_G_TO_GRID: (),
    OP_FORCES: (ARRAY,),
    OP_STRESS_KINETIC: (ARRAY,),
    OP_STRESS_NONLOCAL: (ARRAY,),
    OP_STRESS_HARTREE: (ARRAY,),
    OP_STRESS_XC: (ARRAY,),
    OP_STRESS_LOCAL: (ARRAY,),
    OP_STRESS_NLCC: (ARRAY,),
    OP_STRESS_EWALD: (ARRAY,),
    OP_STRESS_XC_SPIN: (ARRAY,),
    OP_STRESS_GGA_FLUX: (ARRAY,),
    OP_STRESS_FLUX_SPIN: (ARRAY,),
    OP_KB_FROM_PWPROJ: (),
    # wave-21/W5：小盒策略 act 叶子结果（complex128 数组）。
    OP_BOX_VLOC_SR: (ARRAY,),
    OP_BOX_VLOC_LR: (ARRAY,),
    OP_BOX_KB_UNIFORM: (ARRAY,),
    OP_BOX_KB_SPHERICAL: (ARRAY,),
    # wave-17：批量序列回复（子回复 payload 列表；失败子回复在尾，其后子调用未执行）。
    OP_EXEC_SEQUENCE: (RESULTS,),
    OP_FETCH_METADATA: (U32, U32, U32, F64, U32, U32, U32, U32, U32, U64, U32, U32, U32, ARRAY, ARRAY),
    OP_FETCH_FIELD: (RAGGED,),
    OP_PUSH_FIELD: (),
    # wave-18/B1：slab→box 回复逐盒 ragged；box→slab 回复单个全局 slab 数组。
    OP_EXCHANGE_SLAB_TO_BOX: (RAGGED,),
    OP_EXCHANGE_BOX_TO_SLAB: (ARRAY,),
}


def reply_op(op: int) -> int:
    """回复帧 op：请求 op | REPLY_BIT。"""
    return op | REPLY_BIT


def is_reply_op(op: int) -> bool:
    """该 op 是否为回复帧。"""
    return bool(op & REPLY_BIT)
