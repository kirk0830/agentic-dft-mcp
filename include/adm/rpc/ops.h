#pragma once

#include <cstdint>

// ADR-0041 D1/D3（Stage M 双层 compute-server 的 RPC 契约）：wire 常量、op 码与驻留场 id。
// 控制 0x00xx / 生命周期 0x01xx / 热点 0x02xx / 数据 0x03xx 四组**冻结**；回复帧的
// `op = 请求 op | RPC_REPLY_BIT`。本头只放常量与纯函数——codec 是**纯字节层**，不建 socket、
// 不依赖 MPI（主库 ON/OFF 均编译）。socket/进程生命周期归 M2/M3。
namespace adm {

//: 回复位：回复帧 op = 请求 op | RPC_REPLY_BIT（ADR-0041 D1）。
inline constexpr std::uint32_t RPC_REPLY_BIT = 0x80000000u;
//: HELLO 的 magic：wire 上 LE 字节为 'A' 'B' 'K' '1'。
inline constexpr std::uint32_t RPC_MAGIC = 0x314B4241u;
//: 协议版本；HELLO 与 HELLO_ACK 的值不相等即协议故障。
//: 〔25e-1a：v2 = pwproj/Dij 块/mapping 置换表上 wire（新 op/场/READY 位纯加法；HELLO 严等
//: 无协商 ⇒ 两侧 + 帧 golden 同 commit，旧 v1 连接被 check_hello 拒绝）。〕
//: 〔25e-3b：v3 = 删全矩阵 KB 耦合场 / D 径向四场 / E 组耦合场（破坏性 wire 变更；
//: id 不复用 ⇒ 保留 id 成洞；旧 v2 连接被 check_hello 拒绝）。〕
inline constexpr std::uint32_t RPC_VERSION = 3u;
//: 端序标记：按 LE 解 u16 得 0x0102 才认对端编码一致。
inline constexpr std::uint16_t RPC_ENDIAN_MARKER = 0x0102u;
//: HELLO_ACK 的 `server_flags` 预留位 BF0 = 「对端已校验 endian_marker」，其余位必须为 0
//: （M1 卡 §B2 冻结；server 侧置位，client 侧校验）。
inline constexpr std::uint32_t SERVER_FLAG_ENDIAN_MARKER = 1u << 0;

// ---- 控制帧（0x00xx） ------------------------------------------------------------
inline constexpr std::uint32_t OP_HELLO = 0x0001u;
inline constexpr std::uint32_t OP_HELLO_ACK = 0x0002u;
inline constexpr std::uint32_t OP_PING = 0x0003u;
inline constexpr std::uint32_t OP_PONG = 0x0004u;
inline constexpr std::uint32_t OP_SHUTDOWN = 0x0005u;
//: 协议级故障帧（随后关连接）：payload = [status][u64 len][utf8 msg]，**不是**回复信封。
inline constexpr std::uint32_t OP_ERROR = 0x0006u;
//: rank0 → workers 的内部广播 op（M2）；不上 socket，此处仅登记冻结码值。
inline constexpr std::uint32_t OP_ABORT = 0x0007u;

// ---- 生命周期（0x01xx） ----------------------------------------------------------
inline constexpr std::uint32_t OP_INIT = 0x0100u;
inline constexpr std::uint32_t OP_SETUP = 0x0101u;
inline constexpr std::uint32_t OP_PREPARE_EIGENSOLVE = 0x0102u;
inline constexpr std::uint32_t OP_PREPARE_KB = 0x0103u;
inline constexpr std::uint32_t OP_PREPARE_RHO = 0x0104u;
inline constexpr std::uint32_t OP_PREPARE_POTENTIAL = 0x0105u;
inline constexpr std::uint32_t OP_PREPARE_FORCES = 0x0106u;
inline constexpr std::uint32_t OP_CLEAN = 0x0107u;
//: 应力 staging 预分配（4b 的 `prepare_stress`；16c-4c 补的 MPI 轨生命周期帧）。
//: 18d（多物种）：payload 追加 `nspecies`（逐物种槽数；须等于 PREPARE_FORCES 的物种数）。
inline constexpr std::uint32_t OP_PREPARE_STRESS = 0x0108u;
//: 25e-1a：pwproj F 组备料（调 `prepare_pwproj`）。payload = `natom` + 逐物种 (l, ζ) int32
//: 元数据（ragged，ζ 首次上 wire）+ `radial_sizes`（ragged，每项 1 元素 int32，沿 PREPARE_FORCES）。
//: 守卫 = SETUP + PREPARE_KB + PREPARE_FORCES（对齐 C++ assert 链）。
inline constexpr std::uint32_t OP_PREPARE_PWPROJ = 0x0109u;
//: 25e-1a：KB 列 → pwproj 列的置换表备料（调 `prepare_kb_from_pwproj`）。payload = int32 一维
//: （= Python `AtomicRadialFlattenedMapping.pwproj_column_indices()` 小表下行；C++ 侧不建
//: mapping 生成器）。守卫 = SETUP + PREPARE_KB + PREPARE_PWPROJ。
//: 注：标识符段数受 RULES §3 下划线 ≤3 硬限约束，故省 `_FROM_`（函数名仍 `prepare_kb_from_pwproj`）。
inline constexpr std::uint32_t OP_PREPARE_KB_PWPROJ = 0x010Au;
//: wave-18/B1（ADR-0058 D1 Layer 1）：mask 径向表驻留槽备料（调 `prepare_mask_radial`）。
//: payload = `nspecies` u32 + `mask_sizes` ragged（每项 1 元素 int32，沿 PREPARE_FORCES /
//: PREPARE_PWPROJ 的径向尺寸形态）。守卫 = SETUP（槽位只按物种定尺，不依赖其它备料）。
//: 内容由 `PUSH_FIELD(FIELD_MASK_RADIAL, kappa)` 下行（无独立 push op）。
inline constexpr std::uint32_t OP_PREPARE_MASK_RADIAL = 0x0130u;
//: wave-21/E3（ADR-0062 K3）：小盒几何驻留槽备料（调 `prepare_boxes`）。
//: 守卫 = SETUP。内容由 `PUSH_FIELD(FIELD_BOX_*, ik=-1)` 五张盒自有格点场下行（无独立 push op）。
//: 〔wave-22/B5-del（ADR-0064 D6.5）：payload 缩为 `nbox` u32 + `box_grid_offsets` int64 一维
//: （长 nbox+1，盒自有格点 `prod(n_a)` 前缀和）——旧全局子集几何的 `box_offsets`/`nimage`
//: 两槽随四场退役删去；不 bump `RPC_VERSION`（本地分支无外部消费方；B6 重建新语义时再定）。〕
inline constexpr std::uint32_t OP_PREPARE_BOXES = 0x0131u;
//: wave-21/E4（ADR-0062 K2）：球格点求积表驻留槽备料（调 `prepare_box_spherical`）。
//: payload = `points` f64 一维（(npoint,3) 展平）+ `weights` f64 一维（(npoint,)）。守卫 = SETUP。
//: 两表整块随请求下行（setup 期一次），无独立 push op / 回复字段。
inline constexpr std::uint32_t OP_PREPARE_BOX_SPHERICAL = 0x0132u;
//: wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表驻留槽备料（调
//: `prepare_box_cache`；纯 C++ 构建、无 host 大数组下行）。payload = `box_species` int32 一维
//: （逐盒物种号，长 nbox）+ `rc_by_species` f64 一维（长 nspecies）+ `spherical_offsets` int64
//: 一维（长 nspecies+1；空 = 球格点未 setup）+ `mask_nodes` ragged（逐物种 Wang mask 径向网格）
//: + `mask_values` ragged（逐物种 mask 表）+ `s1_key` u64 + `s2_key` u64 + `eta` f64（wave-38/
//: RS-C1：Wang mask 参数 η = q_c·r_c，由 q_max = 2η/r_c 推导带限半径）+ `beta_support_radii`
//: f64 一维（wave-38/RS-C1a：逐通道支撑半径 r_0 = UPF `PP_BETA` 原生 `cutoff_radius`，长 =
//: Σ_κ 通道数，物种升序、物种内通道序）+ `box_points` f64 一维（(Σnb,3) 展平固定盒点）+
//: `box_refine` u64（显式公度加密整数 s）+ `box_anchor_centers` f64 一维（(nbox,3) 展平球固定
//: 锚中心 = 分配时 positions 快照）。回复 = `(s1 构造计数, s2 重建计数)` u64 两字段
//: （计量硬门）。守卫 = SETUP + PREPARE_FORCES + PREPARE_BOXES +
//: PREPARE_PWPROJ；wire 纯追加、不 bump `RPC_VERSION`（沿 25e-1a / wave-21 / B1 先例）。
inline constexpr std::uint32_t OP_PREPARE_BOX_CACHE = 0x0133u;
//: wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：长程局域势 G 表 vloc_lr_g setup 驻留构建（调
//: `prepare_vloc_lr`；驻留侧就地构建、无 host 大数组下行）。payload = `key` u64（= sha256(
//: positions 指纹 ‖ s1_key ‖ vloc_g 内容指纹) 截 63 位）；回复 = `build_count` u64 一字段
//: （累计构建计数，同 key 跳过重算）。守卫 = SETUP + PREPARE_POTENTIAL + PREPARE_FORCES +
//: PREPARE_BOX_CACHE；wire 纯追加、不 bump `RPC_VERSION`。
inline constexpr std::uint32_t OP_PREPARE_VLOC_LR = 0x0134u;
//: wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 核驻留句柄备料（调 `prepare_box_fft` /
//: `prepare_box_spectral`；驻留侧就地构建、纯标量载荷 + 小元数据回复，无 host 大数组下行）。
//: `OP_PREPARE_BOX_FFT`：payload = `key` u64；回复 = `(plan_build_count, plan_bytes)` u64 两
//: 字段（同 key 跳过重建）。`OP_PREPARE_BOX_SPECTRAL`：payload = `(kernel_width u32, key u64)`；
//: 回复 = `(window_build_count, window_bytes, plan_bytes)` u64 + `padded_shapes` int64 ARRAY
//: `(nbox, 3)`。守卫 = SETUP + PREPARE_BOXES；plan/窗表是不透明 C++ 对象不进 Field 数据面；
//: wire 纯追加、不 bump `RPC_VERSION`。
inline constexpr std::uint32_t OP_PREPARE_BOX_FFT = 0x0135u;
inline constexpr std::uint32_t OP_PREPARE_BOX_SPECTRAL = 0x0136u;
//: wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划驻留槽（新语义 + 新 id，不复用旧计划 id）。
//: Python 单一实现构建 owned_range 划分（(nrank,2)）与盒→rank 路由表（(nbox,)），setup 一次下推；
//: C++ 只消费（禁第二套计划推导/几何解码）。payload = `nrank` u32 + `nbox` u32 +
//: `positions_key` u64 + `declaration_key` u64 + `owned_ranges` int64 一维（长 2·nrank）+
//: `route` int64 一维（长 nbox）；回复 = `build_count` u64（同值不重建，计数不变）。
//: 守卫 = SETUP + PREPARE_BOXES；wire 纯追加、不 bump `RPC_VERSION`。
inline constexpr std::uint32_t OP_PREPARE_BOX_RANK = 0x0137u;
//: U1 收尾：v_sr 逐物种径向小表显式读回（ADR-0056 数据面；每物种 KB 级 setup 小表）。
//: payload = `kappa` u32；回复 = `[nodes f64 数组, values f64 数组, cutoff_radius f64]`。
//: 守卫 = PREPARE_VLOC_LR；wire 纯追加、不 bump `RPC_VERSION`。
inline constexpr std::uint32_t OP_VLOC_SR_TABLES = 0x0138u;

// ---- 服务端原语（0x02xx）：数值热点 + 序列打包 + 纯通信交换 -------------------------
// 段语义裁定（ADR-0060 D7，wave-21/R1）：0x02xx 是**不经 FETCH/PUSH 场数据平面、直读驻留
// context 的服务端原语**段——数值热点（0x0200..0x0217）、批量序列打包（OP_EXEC_SEQUENCE
// 0x0220）与 slab↔小盒纯通信交换（0x0230/0x0231）同属服务层；数据平面 0x03xx 专指驻留场
// FETCH/PUSH（经 field_io 场表）。
// 〔wave-21/W5 澄清（ADR-0063 D1）：原措辞「不访问驻留场的服务端原语」应为「不经 FETCH/PUSH
// 场数据平面、直读驻留 context」——数值热点（含 OP_HPSI 0x0201 先例与 W5 小盒 act 核）显然读
// 驻留 context；这是措辞澄清非段语义变更，R1 裁定意图（0x02xx 同属服务层、数据平面专指
// 0x03xx）不变，禁开新段。〕
// 故 exchange op 虽由 `server/field_io.cpp` 承载实现（需 context 密度划分），语义仍归本段；
// wire 码 0x0230/0x0231 为 B1 冻结合同，不搬迁（迁段会破坏双端 wire 契约）。
inline constexpr std::uint32_t OP_EIGENSOLVE = 0x0200u;
inline constexpr std::uint32_t OP_HPSI = 0x0201u;
inline constexpr std::uint32_t OP_RAYLEIGH_RITZ = 0x0202u;
inline constexpr std::uint32_t OP_ACCEPT_WFC = 0x0203u;
inline constexpr std::uint32_t OP_RHO_FROM_WFC = 0x0204u;
inline constexpr std::uint32_t OP_POTENTIAL_GRID = 0x0205u;
inline constexpr std::uint32_t OP_GRID_TO_G = 0x0206u;
inline constexpr std::uint32_t OP_G_TO_GRID = 0x0207u;
inline constexpr std::uint32_t OP_FORCES = 0x0208u;
//: 应力七分项（16c-4c）：逐 k 两项 + 全局五项；都调 4b 的 `context_stress_*` 绑定（数值核零改）。
//: 18d（多物种）：④局域/⑤非局域/⑦NLCC 三个逐物种项追加 `kappa`（物种序号）字段。
inline constexpr std::uint32_t OP_STRESS_KINETIC = 0x0209u;
inline constexpr std::uint32_t OP_STRESS_NONLOCAL = 0x020Au;
inline constexpr std::uint32_t OP_STRESS_HARTREE = 0x020Bu;
inline constexpr std::uint32_t OP_STRESS_XC = 0x020Cu;
inline constexpr std::uint32_t OP_STRESS_LOCAL = 0x020Du;
inline constexpr std::uint32_t OP_STRESS_NLCC = 0x020Eu;
inline constexpr std::uint32_t OP_STRESS_EWALD = 0x020Fu;
//: 18f：自旋 / GGA 的 XC 应力三项（纯追加 op 码；既有帧字节零改）。
//: per-channel 场是**显式输入操作数**（P>1 走 rank 序分段整块的 scatterv 通用路径，同 HPSI）。
inline constexpr std::uint32_t OP_STRESS_XC_SPIN = 0x0210u;
inline constexpr std::uint32_t OP_STRESS_GGA_FLUX = 0x0211u;
inline constexpr std::uint32_t OP_STRESS_FLUX_SPIN = 0x0212u;
//: 25e-1a：KB 序 P 驻留就地算（逐 k，调 `context_kb_from_pwproj(ik)`：先 pwproj 投影覆盖写
//: `pwproj_p(ik)` 再按置换表重排覆盖写 `kb_p(ik)`）。payload = `ik`。守卫 = SETUP + PREPARE_KB
//: + PREPARE_FORCES + PREPARE_PWPROJ + PREPARE_KB_PWPROJ（对齐 C++ assert 链）。
inline constexpr std::uint32_t OP_KB_FROM_PWPROJ = 0x0213u;
//: wave-21/W5（ADR-0063 D1/D2）：小盒策略 act 的 server 侧核（ops.h 段语义澄清见上：0x02xx =
//: 不经 FETCH/PUSH 场数据平面、直读驻留 context）。四个 op 一 kind 一 op，请求只带 batch 系数
//: （ψ 规模合法小搬运）与 O(natom) species_index；盒几何/球格点/kb 组/pwproj 径向表/vloc_g/通信
//: 计划全部消费驻留 context；回复 = 叶子结果（complex128 数组）。wire 纯追加（不 bump VERSION）。
//:   VLOC_SR      = `[ik u32, coefficients complex128 数组]` → `(nband, ng_w(全局规范序))`
//:   VLOC_LR      = `[ik u32]`（不消费 batch） → `(npt,)`（C-order 全网格 G 系数）
//:   KB_UNIFORM   = `[ik u32, coefficients complex128 数组, species_index i32 数组]` → `(nband, ng_w)`
//:   KB_SPHERICAL = 同 KB_UNIFORM → `(nband, ng_w)`
inline constexpr std::uint32_t OP_BOX_VLOC_SR = 0x0214u;
inline constexpr std::uint32_t OP_BOX_VLOC_LR = 0x0215u;
inline constexpr std::uint32_t OP_BOX_KB_UNIFORM = 0x0216u;
inline constexpr std::uint32_t OP_BOX_KB_SPHERICAL = 0x0217u;
//: wave-22/B2b（ADR-0064 D6.4）：会话驻留惰性块 psinkr 的驻留侧 ensure（当前 (ik, iband) 的
//: 实空间 ψ iFFT；服务端直读驻留 `wfc(ik)` 并写驻留 psinkr 槽，不经场数据平面）。payload =
//: `[ik u32, iband u32, wfc_version u64]`；回复 = `ifft_count u64`（累计 iFFT 计数 = psinkr
//: ensure iFFT + wave-22/B6b-2 盒路径自行 iFFT；标签相同且就绪 ⇒ **零 iFFT**、计数不变）。
//: 守卫 = SETUP + PREPARE_EIGENSOLVE；wire 纯追加、不 bump `RPC_VERSION`。字段 `FIELD_PSINKR`
//: 0x0044 供 FETCH/PUSH 显式数据面读写（SLAB 归并）。
inline constexpr std::uint32_t OP_PSINKR = 0x0218u;
//: wave-39/W2-B（ADR-0085 D7）：盒 Hψ 与盒 Davidson 的 server 驻留执行体（与 threads 共用
//: `make_box_hpsi_applier`）。请求：
//:   BOX_HPSI       = `[ik u32, psi complex128 OPTIONAL_ARRAY, kb_spherical u32,
//:                     flat_index i64 ARRAY, row_offsets i64 ARRAY, row_counts i64 ARRAY]` → 空回复
//:                    （结果写 server 驻留 `hpsi_apply`；守卫 = eigensolve/kb/box_cache/vloc_lr 就绪）。
//:   BOX_EIGENSOLVE = `[EIGENSOLVE 原 7 字段..., kb_spherical u32, flat_index, row_offsets, row_counts]`
//:                    → 同 `EIGENSOLVE_REPLY`（`[converged bool ARRAY, niter u64, residual_norms f64 ARRAY]`）。
//: wire 纯追加、不 bump `RPC_VERSION`；op 码 >0x0213 不进 `EXEC_SEQUENCE` 白名单。
inline constexpr std::uint32_t OP_BOX_HPSI = 0x0219u;
inline constexpr std::uint32_t OP_BOX_EIGENSOLVE = 0x021Au;
//: wave-39/W3-B1（ADR-0085 D6）：H_box 属主空间分治 10 槽通信结构统计（只读/可选清零）。
//: 请求 `[reset_flag u32]`（`reset_flag != 0` 时先取快照再清零）；回复 = 10 元素 int64 ARRAY。
//: wire 纯追加、不 bump `RPC_VERSION`；码值 >0x0213 不进 `EXEC_SEQUENCE` 白名单。
inline constexpr std::uint32_t OP_BOX_DOMAIN_STATS = 0x021Bu;
//: wave-39/W3-C（ADR-0085 D3）：盒能量 server 标量归约 RPC。
//: 请求 `[ik u32, kb_spherical u32, weights_f64 ARRAY[nband], flat_index ARRAY,
//: row_offsets ARRAY, row_counts ARRAY, n_rows u32, temp_wfc_rows OPTIONAL_ARRAY]`（尾部两项
//: 为 ADR-0085 A5.1 W6-1 验收整改纯追加；n_rows=0 表示不临时替换驻留 wfc）；
//: 回复 = 8 元素 float64 ARRAY，顺序
//: `(kinetic, e_sr_box, e_lr, e_kb_box, hartree, xc, band, rho_vxc)`。
//: wire 纯追加、不 bump `RPC_VERSION`；码值 >0x0213 不进 `EXEC_SEQUENCE` 白名单。
inline constexpr std::uint32_t OP_BOX_ENERGY = 0x021Cu;
//: wave-39/W4-2（ADR-0085 D4）：盒自洽力 server 计算 RPC。
//: 请求 `[ik u32, kb_spherical u32, weights_f64 ARRAY[nband_eff], flat_index ARRAY,
//: row_offsets ARRAY, row_counts ARRAY, alpha F64, n_rows u32,
//: temp_wfc_rows OPTIONAL_ARRAY]`（尾部两项为 ADR-0085 A5.1 W6-1 验收整改纯追加）；
//: 回复 = `(3·natom,)` float64 ARRAY（行主序 (natom,3) Ha/Bohr）。
//: wire 纯追加、不 bump `RPC_VERSION`；码值 >0x0213 不进 `EXEC_SEQUENCE` 白名单。
inline constexpr std::uint32_t OP_BOX_FORCES = 0x021Du;
//: wave-39/W5（ADR-0085 D5）：盒自洽应力三成分（S_sr_box/S_kb_box/S_lr）server 计算 RPC。
//: 请求 `[ik u32, kb_spherical u32, weights_f64 ARRAY[nband_eff], flat_index ARRAY,
//: row_offsets ARRAY, row_counts ARRAY, n_rows u32, temp_wfc_rows OPTIONAL_ARRAY]`
//: （尾部两项为 ADR-0085 A5.1 W6-1 验收整改纯追加）；回复 = 18 元素 float64 ARRAY（`[S_sr(6), S_kb(6), S_lr(6)]` Voigt 序 xx,yy,zz,yz,xz,xy，
//: Hartree/Bohr³、拉伸正）。wire 纯追加、不 bump `RPC_VERSION`；码值 >0x0213 不进
//: `EXEC_SEQUENCE` 白名单。
inline constexpr std::uint32_t OP_BOX_STRESS = 0x021Eu;
//: wave-39/W6-3a（ADR-0085 A3.3 G-C）：通用二次型能量/导数收缩（请求内 projection /
//: projection_gradient / blocks 为 replicated 全量显式输入，server 各 rank 本地结果相同、
//: 不额外 allreduce）；回复 = `(natom*ncomp,)` float64（ncomp>0）或 1 元素能量 float64（ncomp=0）。
inline constexpr std::uint32_t OP_QUADRATIC_CONTRACT = 0x021Fu;
//: wave-39/W6-3a（ADR-0085 A3.3 G-D）：通用 G 空间形式因子力与能量（field_g / form_factor
//: 经 explicit_input_operand 按 rank 本地 G 块拼接输入，g_cart 由 server 驻留 map_density_ 生成）；
//: 回复 = `[force(3*natom), energy]` float64。
inline constexpr std::uint32_t OP_FIELD_FORM_FACTOR = 0x0221u;
//: wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集紧凑 Lagrange stencil 登记/驻留。
//: 请求 `[npoints u32, weights ARRAY f64 (24·N), base_index ARRAY i64 (3·N)]`；回复 = `[token u64]`。
//: 表存进本会话 context 的通用紧凑表 token 槽（容量上限 `POINT_STENCIL_SLOT_LIMIT`，与内置
//: 盒/球格点槽完全独立）。wire 纯追加、不 bump `RPC_VERSION`；码值 >0x0221 不进
//: `EXEC_SEQUENCE` 白名单。
inline constexpr std::uint32_t OP_POINT_STENCIL_STORE = 0x0222u;
//: wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集 W（gather，`ψ_G → 点值`）。请求
//: `[token u64, ik u32, nband u32, batch ARRAY complex128]`（batch 为 rank 序分段的局部波
//: 系数，经 `explicit_input_operand` 拼回本 rank 段）；回复 = `[point_values ARRAY complex128]`
//: 展平 `(nband, npoints)` 全局点序（各 rank 同值，经 nband·npoints 规模小 allreduce，零全网格
//: 集合通信）。守卫 = SETUP + token 已登记。
inline constexpr std::uint32_t OP_POINT_STENCIL_GATHER = 0x0223u;
//: wave-39/W6-3b（ADR-0085 A3.3 G-A）：通用点集 Wᵀ（scatter，`点值 → G 系数`）。请求
//: `[token u64, ik u32, nband u32, scale f64, point_values ARRAY complex128 (nband·npoints
//: 全局点序)]`；回复 = `[applied ARRAY complex128]` 展平 `(nband, ng_w(ik))` 规范行序
//: （各 rank 局部 G 行经既有 `assemble_wave_reply` 同法归并）。`scale` 显式透传（精确互伴取
//: `prod(网格)`；FFT 归一约定见 session docstring）。
inline constexpr std::uint32_t OP_POINT_STENCIL_SCATTER = 0x0224u;
//: wave-39/W6-3b（ADR-0085 A3.3 G-B）：通用径向/基函数值表与 ∇_r 梯度表（replicated 输入，
//: server 端既有 C++ 核计算）。请求 `[quantity u32, nchannel u32, nnodes u32, nodes ARRAY f64,
//: values ARRAY f64 (nchannel·nnodes), angular ARRAY i64 (长 0 ⇒ 纯径向；否则 = 通道 l),
//: cutoff f64, radii ARRAY f64, unit ARRAY f64]`（quantity 0 = 值表、1 = 梯度表）；回复 =
//: `[table ARRAY f64]`（值表 `(nrows, npoint)` 或梯度表 `(3·nrows, npoint)` 展平）。
inline constexpr std::uint32_t OP_RADIAL_BASIS_TABLE = 0x0225u;
//: wave-17：批量序列执行（N 个热点原语请求打包成 1 帧，server 侧循环分派后一次回全部子回复）。
//: 子 op 只允许已登记热点原语（`OP_EIGENSOLVE`..`OP_KB_FROM_PWPROJ`；禁嵌套序列/生命周期/
//: 数据平面）；子调用遇服务端语义拒绝（status >= 0x0100）即停手（后续子调用不执行），失败子
//: 回复留在 RESULTS 尾。内核枚举非 OK（status <= 6）是结果不是失败，继续执行。
inline constexpr std::uint32_t OP_EXEC_SEQUENCE = 0x0220u;
//: wave-18/B1（ADR-0058 D4 阶段 B；ADR-0060 D6 还原 B1 卡契约名）：slab ↔ 原子小盒的跨 rank
//: 数据交换原语（调 `adm/parallel/box_exchange.h` 的 `exchange_slab_to_box` /
//: `exchange_box_to_slab`；内部只用 comm_ops 的 `alltoallv` + T005 密度划分 + 计划表；纯通信
//: 零数值，实现位于 `server/field_io.*`）。请求 = `[box_offsets i64, point_owner i32,
//: point_offset i64, 操作数]`：`OP_EXCHANGE_SLAB_TO_BOX` 的操作数是全局 slab（explicit
//: complex128 输入操作数，P>1 走 rank 序分段整块），回复 = 逐盒 ragged（全盒拼接，值 = 每盒
//: 格点上的实空间场）；`OP_EXCHANGE_BOX_TO_SLAB` 的操作数是逐盒 ragged 场值，回复 = 单个
//: complex128 数组（全局 slab，density 布局，累加语义）。
// NOLINT(naming-underscore-count): wire 协议契约常量名不改（双端稳定性优先；ADR-0060 D6 重审，用户 2026-12-18 批准豁免）
inline constexpr std::uint32_t OP_EXCHANGE_SLAB_TO_BOX = 0x0230u;
// NOLINT(naming-underscore-count): wire 协议契约常量名不改（双端稳定性优先；ADR-0060 D6 重审，用户 2026-12-18 批准豁免）
inline constexpr std::uint32_t OP_EXCHANGE_BOX_TO_SLAB = 0x0231u;

// ---- 数据平面（0x03xx） ----------------------------------------------------------
inline constexpr std::uint32_t OP_FETCH_METADATA = 0x0300u;
inline constexpr std::uint32_t OP_FETCH_FIELD = 0x0301u;
inline constexpr std::uint32_t OP_PUSH_FIELD = 0x0302u;

//: FETCH_METADATA 的 ready 位（与 Session 的 *_ready 访问器一一对应）。
inline constexpr std::uint32_t READY_SETUP = 1u << 0;
inline constexpr std::uint32_t READY_EIGENSOLVE = 1u << 1;
inline constexpr std::uint32_t READY_KB = 1u << 2;
inline constexpr std::uint32_t READY_RHO = 1u << 3;
inline constexpr std::uint32_t READY_POTENTIAL = 1u << 4;
inline constexpr std::uint32_t READY_FORCES = 1u << 5;
//: stress staging（`prepare_stress`）就绪位（16c-4c 纯追加：位宽不变，无 schema 变更）。
inline constexpr std::uint32_t READY_STRESS = 1u << 6;
//: pwproj F 组（`prepare_pwproj`）就绪位（25e-1a 纯追加：位宽不变，无 schema 变更）。
inline constexpr std::uint32_t READY_PWPROJ = 1u << 7;
//: 小盒几何槽（`prepare_boxes`）就绪位（wave-21/E3 纯追加：位宽不变、schema 不变）。
inline constexpr std::uint32_t READY_BOXES = 1u << 8;
//: 球格点求积表槽（`prepare_box_spherical`）就绪位（wave-21/E4 纯追加：位宽不变、schema 不变）。
inline constexpr std::uint32_t READY_BOX_SPHERICAL = 1u << 9;
//: 〔wave-22/B5-del 退休，位不复用〕1u << 10 = 旧全局子集盒通信计划「两张场都 PUSH 后的就绪位」
//: （计划随 legacy 全局下标退役；B6 重建新计划语义时另立位）。
//: S1/S2 盒缓存表都就绪（`OP_PREPARE_BOX_CACHE` 之后；wave-22/B2a 纯追加：位宽不变、schema 不变）。
inline constexpr std::uint32_t READY_BOX_CACHE = 1u << 11;
//: 长程局域势 G 表就绪（`OP_PREPARE_VLOC_LR` 之后；wave-22/B2b 纯追加：位宽不变、schema 不变）。
inline constexpr std::uint32_t READY_VLOC_LR = 1u << 12;
//: psinkr 惰性块就绪（已 ensure 且标签未失效；wave-22/B2b 纯追加：位宽不变、schema 不变）。
inline constexpr std::uint32_t READY_PSINKR = 1u << 13;
//: 盒局域 FFT plan 缓存 / NUFFT 窗表就绪（`OP_PREPARE_BOX_FFT` / `OP_PREPARE_BOX_SPECTRAL`
//: 之后；wave-22/B3 纯追加：位宽不变、schema 不变）。
inline constexpr std::uint32_t READY_BOX_FFT = 1u << 14;
inline constexpr std::uint32_t READY_BOX_SPECTRAL = 1u << 15;
//: 盒→rank 划分计划就绪（`OP_PREPARE_BOX_RANK` 之后；wave-22/B6a-1a 纯追加：位宽不变、不 bump
//: `RPC_VERSION`；旧计划位 1u<<10 退休不复用）。
inline constexpr std::uint32_t READY_BOX_RANK = 1u << 16;

// ---- 驻留场 id（FETCH_FIELD/PUSH_FIELD 指称，数据本身不跨界；ADR-0041 D3） --------
inline constexpr std::uint16_t FIELD_EVALS = 0x0001u;
inline constexpr std::uint16_t FIELD_KINETIC = 0x0002u;
inline constexpr std::uint16_t FIELD_G_SHIFTED = 0x0003u;
inline constexpr std::uint16_t FIELD_KB_P = 0x0004u;
//: 〔25e-3b 退休，id 不复用〕0x0005 = 全矩阵 KB 耦合场（观测/适配器随块化删除）。
inline constexpr std::uint16_t FIELD_RHO_GRID = 0x0006u;
inline constexpr std::uint16_t FIELD_RHO_COMPLEX = 0x0007u;
inline constexpr std::uint16_t FIELD_RHO_G = 0x0008u;
inline constexpr std::uint16_t FIELD_VH_G = 0x0009u;
inline constexpr std::uint16_t FIELD_VLOC_G = 0x000Au;
inline constexpr std::uint16_t FIELD_VXC_GRID = 0x000Bu;
inline constexpr std::uint16_t FIELD_VXC_COMPLEX = 0x000Cu;
inline constexpr std::uint16_t FIELD_VXC_G = 0x000Du;
inline constexpr std::uint16_t FIELD_POTENTIAL_GRID_FIELD = 0x000Eu;
inline constexpr std::uint16_t FIELD_WFC = 0x000Fu;
inline constexpr std::uint16_t FIELD_WFC_BACK = 0x0010u;
inline constexpr std::uint16_t FIELD_HPSI_APPLY = 0x0011u;
inline constexpr std::uint16_t FIELD_HPSI_ROTATED = 0x0012u;
inline constexpr std::uint16_t FIELD_POSITIONS = 0x0013u;
inline constexpr std::uint16_t FIELD_CHARGES = 0x0014u;
//: 〔25e-3b 退休，id 不复用〕0x0015-0x0018 = D 径向四槽（beta_radial/projector_coupling/
//: grid_radius/grid_weights；径向表统一走 pwproj F 组）。
inline constexpr std::uint16_t FIELD_VLOC_FORM_FACTOR = 0x0019u;
inline constexpr std::uint16_t FIELD_CORE_FORM_FACTOR = 0x001Au;
// ---- 应力 staging（16c-4c；T3c-4b 的 12 张表：基础场无索引槽；18d 逐物种索引槽见下）----
//: 球内 G（`3·ng_density`，密度行序展平：每行 3 个分量）。
inline constexpr std::uint16_t FIELD_STRESS_G_CART = 0x001Bu;
inline constexpr std::uint16_t FIELD_STRESS_G_SQUARED = 0x001Cu;
inline constexpr std::uint16_t FIELD_STRESS_STRUCTURE_FACTOR = 0x001Du;
inline constexpr std::uint16_t FIELD_STRESS_VXC_G = 0x001Eu;
//: Ewald 六表（容量尺寸；本 rank 只填前缀，见 `server/field_io.h` 的 block 段约定）。
//: 段缩写（RULES §3 长度/下划线硬上限 + `docs/design/abbreviations.md` 批23）：`EWG` = Ewald
//: 求和球内的 G（矢量/模方/结构因子三表共用），`SFAC` = structure factor，`QPROD` = pair 电荷积
//: Z_i·Z_j。**wire 整数值不变**，只改标识符。
inline constexpr std::uint16_t FIELD_STRESS_EWG_CART = 0x001Fu;
inline constexpr std::uint16_t FIELD_STRESS_EWG_SQUARED = 0x0020u;
inline constexpr std::uint16_t FIELD_STRESS_EWG_SFAC = 0x0021u;
inline constexpr std::uint16_t FIELD_STRESS_PAIR_VECTORS = 0x0022u;
inline constexpr std::uint16_t FIELD_STRESS_PAIR_DISTANCES = 0x0023u;
inline constexpr std::uint16_t FIELD_STRESS_PAIR_QPROD = 0x0024u;
//: UPF 径向表（**逐物种** kappa 索引槽）：V_loc,κ(r) 与 NLCC 芯体密度 ρ_c,κ(r)，各 nmesh_κ。
inline constexpr std::uint16_t FIELD_STRESS_LOCAL_RADIAL = 0x0025u;
inline constexpr std::uint16_t FIELD_STRESS_CORE_RADIAL = 0x0026u;
//: 18d（多物种）：逐物种结构槽位（wire 索引槽 = 物种序号）。
//: `positions_κ` = 该物种原子子集 `(natom_κ, 3)`；`Z_κ` = 标量槽长 1；
//: `D_κ` = 逐物种耦合块 `kb_c_block(kappa)`（`(rank_κ²,)` 行主序）。
inline constexpr std::uint16_t FIELD_STRESS_POSITIONS = 0x0027u;
inline constexpr std::uint16_t FIELD_STRESS_VALENCE_CHARGE = 0x0028u;
//: 〔25e-3b 退休，id 不复用〕0x0029 = E 组耦合槽（应力核消费驻留 kb_c_block）。
//: 25e-1a：KB 驻留链的 f64 数据场（逐物种 kappa 索引槽；0x002A..0x002D 段，不复用/不改既有 id）。
//: `FIELD_PWPROJ_RADIAL` = `pwproj_radial`（nchan_κ·nmesh_κ）；`FIELD_PWPROJ_GRID_RADIUS` /
//: `FIELD_PWPROJ_GRID_WEIGHTS` = nmesh_κ；`FIELD_KB_C_BLOCK` = 物种 κ 的 Dij 块（rank_κ²，
//: 25f-4 块存储的 wire 载体）。就绪：三个 pwproj 场 → `pwproj_ready`；KB 块 → `kb_ready`。
inline constexpr std::uint16_t FIELD_PWPROJ_RADIAL = 0x002Au;
inline constexpr std::uint16_t FIELD_PWPROJ_GRID_RADIUS = 0x002Bu;
inline constexpr std::uint16_t FIELD_PWPROJ_GRID_WEIGHTS = 0x002Cu;
inline constexpr std::uint16_t FIELD_KB_C_BLOCK = 0x002Du;
//: wave-18/B1（ADR-0058 D1 Layer 1）：Wang mask 径向表（**逐物种** kappa 索引槽，f64，
//: 长 `mask_sizes[kappa]`；各 rank 同值）。就绪：`OP_PREPARE_MASK_RADIAL` 之后。下行/读回都走
//: 通用数据平面 `PUSH_FIELD` / `FETCH_FIELD`（**无独立 push op**）。
inline constexpr std::uint16_t FIELD_MASK_RADIAL = 0x0030u;
//: 〔wave-22/B5-del 退休，id 不复用〕0x0031..0x0034 = wave-21/E3 的旧全局子集盒几何四场
//: （全局展平下标 / 均匀求积权重 / 周期镜像偏移 / 盒格点 mask 采样，f64、无索引槽）。消费方与
//: 场本体随 B5-del 退役；盒自有格点五场见下（0x0039..0x003D）。
//: wave-21/E4（ADR-0062 K2）：球格点求积两表（f64；无索引槽 `ik = -1`；各 rank 同值）。
//: `FIELD_BOX_SPHERICAL_POINTS` = (npoint_sph, 3) 展平（相对原子中心，Bohr）；
//: `FIELD_BOX_SPHERICAL_WEIGHTS` = (npoint_sph,) 含 r^2 体积元与 Jacobian（Bohr^3）。
//: 就绪：`OP_PREPARE_BOX_SPHERICAL` 之后。
inline constexpr std::uint16_t FIELD_BOX_SPHERICAL_POINTS = 0x0035u;
inline constexpr std::uint16_t FIELD_BOX_SPHERICAL_WEIGHTS = 0x0036u;
//: 〔wave-22/B5-del 退休，id 不复用〕0x0037 / 0x0038 = wave-21/W5 的旧全局子集盒通信计划两张
//: 全局表（逐盒点 slab owner rank / owner slab 内局部偏移，f64 精确保存整数语义）。计划随
//: legacy 全局下标退役；B6 重建新计划语义（盒→rank 分派 + 上盒路由表）。
//: wave-22/B1（ADR-0064 D2/D6.3）：盒自有格点五场（f64；无索引槽 `ik = -1`；各 rank 同值）。
//: `FIELD_BOX_GRID_ORIGIN` / `FIELD_BOX_GRID_SPACING` = (nbox, 3) 展平（Bohr）；
//: `FIELD_BOX_GRID_SHAPE` = (nbox, 3) 展平（f64 精确保存整数语义 n_a）；`FIELD_BOX_GRID_WEIGHTS`
//: = (Σnb,) 逐点 ΔV = hx·hy·hz（盒升序串联，Bohr^3）；`FIELD_BOX_GRID_MASK` = (Σnb,) Wang mask
//: 在自有格点上的采样（setup 一次）。定尺 = `OP_PREPARE_BOXES` 的 `box_grid_offsets`
//: （末项 = Σnb）；就绪 = `READY_BOXES`（盒几何槽生命周期）。
inline constexpr std::uint16_t FIELD_BOX_GRID_ORIGIN = 0x0039u;
inline constexpr std::uint16_t FIELD_BOX_GRID_SPACING = 0x003Au;
inline constexpr std::uint16_t FIELD_BOX_GRID_SHAPE = 0x003Bu;
inline constexpr std::uint16_t FIELD_BOX_GRID_WEIGHTS = 0x003Cu;
inline constexpr std::uint16_t FIELD_BOX_GRID_MASK = 0x003Du;
//: wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表五场（f64；无索引槽 `ik = -1`；
//: 各 rank 同值 replicated；只读驻留——由 `OP_PREPARE_BOX_CACHE` 在驻留侧构建，无独立 push）。
//: `FIELD_BOX_BETAY_UNIFORM` = kb β·Y 盒表（逐盒 (nrow_κ, npoint_b) 行主序相接；**不折权重 w**）；
//: `FIELD_BOX_BETAY_SPHERICAL` = kb β·Y 球格点表（逐物种 (nrow_κ, npoint_sph_κ) 行主序相接）；
//: `FIELD_BOX_SHORT_VALUES` = v_sr 盒表 (Σnb,)；`FIELD_BOX_UPLOAD_WEIGHTS` / `FIELD_BOX_UPLOAD_OFFSETS`
//: = 上盒 stencil (Σnb·64,)（偏移 f64 精确保存整数语义 = W2 pad+wrap 表 C-order 偏移）。
//: 就绪：`READY_BOX_CACHE`（与盒几何同槽生命周期：prepare_boxes / setup / clean 作废 S2）。
inline constexpr std::uint16_t FIELD_BOX_BETAY_UNIFORM = 0x003Eu;
inline constexpr std::uint16_t FIELD_BOX_BETAY_SPHERICAL = 0x003Fu;
inline constexpr std::uint16_t FIELD_BOX_SHORT_VALUES = 0x0040u;
inline constexpr std::uint16_t FIELD_BOX_UPLOAD_WEIGHTS = 0x0041u;
inline constexpr std::uint16_t FIELD_BOX_UPLOAD_OFFSETS = 0x0042u;
//: wave-22/B2b（ADR-0064 D6.4/D6.5）：新驻留场两场（complex128；无索引槽 `ik = -1`）。
//: `FIELD_VLOC_LR_G` = 长程局域势 G 表（ng_density，density 倒空间行序；`OP_PREPARE_VLOC_LR`
//: 驻留侧构建，就绪 = `READY_VLOC_LR`；DENSITY 归并口径）。
//: `FIELD_PSINKR` = psinkr 惰性块（当前 (ik, iband) 的实空间 ψ，density 实空间 slab 布局；
//: 就绪 = `context.psinkr_ready()`；SLAB 归并口径；PUSH 写回须先 ensure）。
inline constexpr std::uint16_t FIELD_VLOC_LR_G = 0x0043u;
inline constexpr std::uint16_t FIELD_PSINKR = 0x0044u;
//: wave-22/B5a-sph（ADR-0064 D6.5）：球格点 stencil S2 表两场（f64；无索引槽 `ik = -1`；
//: 各 rank 同值 replicated；由既有 `OP_PREPARE_BOX_CACHE` 在驻留侧同批构建，就绪 =
//: `READY_BOX_CACHE`；**纯追加，不 bump `RPC_VERSION`**）。
//: `FIELD_SPHERICAL_UPLOAD_WEIGHTS` / `FIELD_SPHERICAL_UPLOAD_OFFSETS` = kb 球格点
//: ψ 上盒 stencil (S·64,)（S = Σ_b npoint_sph_{κ(b)}；球格点绝对坐标 center+r·dir；偏移 f64
//: 精确保存整数语义 = W2 pad+wrap 表 C-order 偏移；同函数 `build_interpolation_stencil`）。
inline constexpr std::uint16_t FIELD_SPHERICAL_UPLOAD_WEIGHTS = 0x0045u;
inline constexpr std::uint16_t FIELD_SPHERICAL_UPLOAD_OFFSETS = 0x0046u;
//: wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划两场（f64；无索引槽 `ik = -1`；各 rank 同值
//: replicated；f64 精确保存整数语义；由 `OP_PREPARE_BOX_RANK` 一次性下推，就绪 = `READY_BOX_RANK`）。
//: `FIELD_BOX_RANK_RANGES` = (nrank, 2) 展平（每 rank owned 区间 `[begin, stop)`，无重叠无遗漏）；
//: `FIELD_BOX_RANK_ROUTE` = (nbox,) 每盒 owner rank（与划分一致）。
inline constexpr std::uint16_t FIELD_BOX_RANK_RANGES = 0x0047u;
inline constexpr std::uint16_t FIELD_BOX_RANK_ROUTE = 0x0048u;
//: ADR-0085 D4/D8 纯追加：`FIELD_BOX_SHORT_GRADIENT` = v_sr 盒点空间梯度表（(Σnb,3) 点主序
//: 展平 `flat[3·p+component]`；与 FIELD_BOX_SHORT_VALUES 同批构建/同就绪位）；`FIELD_BOX_POINTS`
//: = 固定盒点绝对坐标（(Σnb,3) 展平；与 S2 表同批提交）。只读驻留，无独立 push。
inline constexpr std::uint16_t FIELD_BOX_SHORT_GRADIENT = 0x0049u;
inline constexpr std::uint16_t FIELD_BOX_POINTS = 0x004Au;
//: ADR-0085 D4 纯追加：`FIELD_BOX_UNIFORM_GRADIENT` = uniform β·Y Cartesian 梯度表（逐盒
//: (3·nrow_κ, npoint_b) 行主序相接，行序 = 3·table_row + component；与 FIELD_BOX_BETAY_UNIFORM
//: 同批构建/同就绪位 `READY_BOX_CACHE`）。
inline constexpr std::uint16_t FIELD_BOX_UNIFORM_GRADIENT = 0x004Bu;

//: 回复 op：请求 op | REPLY_BIT。
constexpr std::uint32_t reply_op(std::uint32_t op) noexcept {
    return op | RPC_REPLY_BIT;
}

//: 该 op 是否为回复帧（顶层回复位为 1）。
constexpr bool is_reply_op(std::uint32_t op) noexcept {
    return (op & RPC_REPLY_BIT) != 0;
}

} // namespace adm
