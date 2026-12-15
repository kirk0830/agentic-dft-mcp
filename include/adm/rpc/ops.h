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
inline constexpr std::uint32_t RPC_VERSION = 2u;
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

// ---- 热点原语（0x02xx） ----------------------------------------------------------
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

// ---- 驻留场 id（FETCH_FIELD/PUSH_FIELD 指称，数据本身不跨界；ADR-0041 D3） --------
inline constexpr std::uint16_t FIELD_EVALS = 0x0001u;
inline constexpr std::uint16_t FIELD_KINETIC = 0x0002u;
inline constexpr std::uint16_t FIELD_G_SHIFTED = 0x0003u;
inline constexpr std::uint16_t FIELD_KB_P = 0x0004u;
inline constexpr std::uint16_t FIELD_KB_C = 0x0005u;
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
inline constexpr std::uint16_t FIELD_BETA_RADIAL = 0x0015u;
inline constexpr std::uint16_t FIELD_PROJECTOR_COUPLING = 0x0016u;
inline constexpr std::uint16_t FIELD_GRID_RADIUS = 0x0017u;
inline constexpr std::uint16_t FIELD_GRID_WEIGHTS = 0x0018u;
inline constexpr std::uint16_t FIELD_VLOC_FORM_FACTOR = 0x0019u;
inline constexpr std::uint16_t FIELD_CORE_FORM_FACTOR = 0x001Au;
// ---- 应力 staging（16c-4c；T3c-4b 的 12 张表，单物种 ⇒ 全部无索引槽）----------------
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
//: `D_κ` = `kb_c()` 的物种对角块 `(rank_κ²,)` 行主序。
inline constexpr std::uint16_t FIELD_STRESS_POSITIONS = 0x0027u;
inline constexpr std::uint16_t FIELD_STRESS_VALENCE_CHARGE = 0x0028u;
inline constexpr std::uint16_t FIELD_STRESS_KB_COUPLING = 0x0029u;
//: 25e-1a：KB 驻留链的 f64 数据场（逐物种 kappa 索引槽；续接现有最大 id 0x0029，不复用/不改既有 id）。
//: `FIELD_PWPROJ_RADIAL` = `pwproj_radial`（nchan_κ·nmesh_κ）；`FIELD_PWPROJ_GRID_RADIUS` /
//: `FIELD_PWPROJ_GRID_WEIGHTS` = nmesh_κ；`FIELD_KB_C_BLOCK` = 物种 κ 的 Dij 块（rank_κ²，
//: 25f-4 块存储的 wire 载体）。就绪：三个 pwproj 场 → `pwproj_ready`；KB 块 → `kb_ready`。
inline constexpr std::uint16_t FIELD_PWPROJ_RADIAL = 0x002Au;
inline constexpr std::uint16_t FIELD_PWPROJ_GRID_RADIUS = 0x002Bu;
inline constexpr std::uint16_t FIELD_PWPROJ_GRID_WEIGHTS = 0x002Cu;
inline constexpr std::uint16_t FIELD_KB_C_BLOCK = 0x002Du;

//: 回复 op：请求 op | REPLY_BIT。
constexpr std::uint32_t reply_op(std::uint32_t op) noexcept {
    return op | RPC_REPLY_BIT;
}

//: 该 op 是否为回复帧（顶层回复位为 1）。
constexpr bool is_reply_op(std::uint32_t op) noexcept {
    return (op & RPC_REPLY_BIT) != 0;
}

} // namespace adm
