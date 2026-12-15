#include "server/field_io.h"

#include <algorithm>
#include <complex>
#include <cstring>

#include "adm/parallel/comm_ops.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"

#include "server/dispatch_hot.h"

// M2d：数据平面（FETCH_FIELD / PUSH_FIELD）。契约、场表、分段约定与状态码分带见
// `server/field_io.h` 头注释。
//
// 铁律（ADR-0041 D4/D7 + M2d 反目标）：**纯通信 + 驻留视图读写**——本文件不得出现任何数值
// 运算/fusion/归约；唯一的集合通信是 allgather（逐 rank 段长表）、gatherv（FETCH 收段）与
// scatterv（PUSH 散段），全部经 `comm_ops` 既有原语。
namespace adm {
namespace {

constexpr int FIELD_INDEX_NONE = 0;    //: `ik` 必须为 -1（M1 §B 冻结）。
constexpr int FIELD_INDEX_KPOINT = 1;  //: `ik` = k 序号。
constexpr int FIELD_INDEX_SPECIES = 2; //: `ik` = 物种序号（wire 上无独立索引槽）。

using Complex = std::complex<double>;

// 结构不符（未知 field_id / 分段项数 / dtype）→ 协议错误（fail-fast，与 M2b/M2c 同口径）。
[[noreturn]] void reject(const std::string& reason) {
    throw RpcProtocolError(reason);
}

void require_field_count(std::span<const FieldValue> fields, std::size_t expected,
                         std::string_view what) {
    if (fields.size() != expected) {
        reject(std::string(what) + " 字段数不符（期望 " + std::to_string(expected) + "，收到 " +
               std::to_string(fields.size()) + "）");
    }
}

std::uint64_t unsigned_of(const FieldValue& value, std::string_view what) {
    if (value.integer < 0) {
        reject(std::string(what) + " 不能为负");
    }
    return static_cast<std::uint64_t>(value.integer);
}

void require_kind(const FieldValue& value, FieldKind kind, std::string_view what) {
    if (value.kind != kind) {
        reject(std::string(what) + " 字段种类与 op 契约不符");
    }
}

// ---- 回复信封 ------------------------------------------------------------------------

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, std::string(message));
}

void answer_success(std::uint32_t request_op, std::uint32_t& reply_op,
                    std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, 0, {}, "");
}

// ---- 字节视图 ------------------------------------------------------------------------

std::span<std::byte> as_writable(double* data, std::size_t count) noexcept {
    return std::as_writable_bytes(std::span<double>(data, count));
}

std::span<std::byte> as_writable(Complex* data, std::size_t count) noexcept {
    return std::as_writable_bytes(std::span<Complex>(data, count));
}

// ---- 场表 ----------------------------------------------------------------------------

//: 元素 dtype（数据平面只承载 f64 / c128；其余 dtype 属结构不符）。
std::uint8_t field_dtype(std::uint16_t field_id) {
    switch (field_id) {
    case FIELD_EVALS:
    case FIELD_KINETIC:
    case FIELD_G_SHIFTED:
    case FIELD_KB_C:
    case FIELD_RHO_GRID:
    case FIELD_VXC_GRID:
    case FIELD_POSITIONS:
    case FIELD_CHARGES:
    case FIELD_BETA_RADIAL:
    case FIELD_PROJECTOR_COUPLING:
    case FIELD_GRID_RADIUS:
    case FIELD_GRID_WEIGHTS:
    case FIELD_STRESS_G_CART:
    case FIELD_STRESS_G_SQUARED:
    case FIELD_STRESS_EWG_CART:
    case FIELD_STRESS_EWG_SQUARED:
    case FIELD_STRESS_PAIR_VECTORS:
    case FIELD_STRESS_PAIR_DISTANCES:
    case FIELD_STRESS_PAIR_QPROD:
    case FIELD_STRESS_LOCAL_RADIAL:
    case FIELD_STRESS_CORE_RADIAL:
    case FIELD_STRESS_POSITIONS:
    case FIELD_STRESS_VALENCE_CHARGE:
    case FIELD_STRESS_KB_COUPLING:
    // 25e-1a：pwproj 径向三场 + 逐物种 Dij 块（f64，物种索引槽）。
    case FIELD_PWPROJ_RADIAL:
    case FIELD_PWPROJ_GRID_RADIUS:
    case FIELD_PWPROJ_GRID_WEIGHTS:
    case FIELD_KB_C_BLOCK:
        return DTYPE_FLOAT64;
    case FIELD_KB_P:
    case FIELD_RHO_COMPLEX:
    case FIELD_RHO_G:
    case FIELD_VH_G:
    case FIELD_VLOC_G:
    case FIELD_VXC_COMPLEX:
    case FIELD_VXC_G:
    case FIELD_POTENTIAL_GRID_FIELD:
    case FIELD_WFC:
    case FIELD_WFC_BACK:
    case FIELD_HPSI_APPLY:
    case FIELD_HPSI_ROTATED:
    case FIELD_VLOC_FORM_FACTOR:
    case FIELD_CORE_FORM_FACTOR:
    case FIELD_STRESS_STRUCTURE_FACTOR:
    case FIELD_STRESS_VXC_G:
    case FIELD_STRESS_EWG_SFAC:
        return DTYPE_COMPLEX128;
    default:
        reject("未知 field_id 0x" + std::to_string(field_id));
    }
}

//: 索引槽语义（M1 §B 的 `ik = -1 = 非 per-k`；物种索引场复用 `ik` 作物种序号）。
int field_index_kind(std::uint16_t field_id) {
    switch (field_id) {
    case FIELD_EVALS:
    case FIELD_KINETIC:
    case FIELD_G_SHIFTED:
    case FIELD_KB_P:
    case FIELD_WFC:
    case FIELD_WFC_BACK:
    case FIELD_HPSI_APPLY:
    case FIELD_HPSI_ROTATED:
        return FIELD_INDEX_KPOINT;
    case FIELD_BETA_RADIAL:
    case FIELD_PROJECTOR_COUPLING:
    case FIELD_GRID_RADIUS:
    case FIELD_GRID_WEIGHTS:
    case FIELD_VLOC_FORM_FACTOR:
    case FIELD_CORE_FORM_FACTOR:
    // 18d（多物种）：六张逐物种应力表都以物种序号为索引槽（`ik` 槽复用为 `kappa`）。
    case FIELD_STRESS_STRUCTURE_FACTOR:
    case FIELD_STRESS_LOCAL_RADIAL:
    case FIELD_STRESS_CORE_RADIAL:
    case FIELD_STRESS_POSITIONS:
    case FIELD_STRESS_VALENCE_CHARGE:
    case FIELD_STRESS_KB_COUPLING:
    // 25e-1a：pwproj 径向三场 + 逐物种 Dij 块同样复用 ik 槽作物种序号。
    case FIELD_PWPROJ_RADIAL:
    case FIELD_PWPROJ_GRID_RADIUS:
    case FIELD_PWPROJ_GRID_WEIGHTS:
    case FIELD_KB_C_BLOCK:
        return FIELD_INDEX_SPECIES;
    default:
        field_dtype(field_id); // 未知 id 在此抛出
        return FIELD_INDEX_NONE;
    }
}

//: 驻留缓冲是否存在（缺 `prepare_*` ⇒ 可恢复 `0x0100`；各 rank 该布尔逐 rank 一致）。
bool field_ready(const CpuCalculationContext& context, std::uint16_t field_id) noexcept {
    switch (field_id) {
    case FIELD_EVALS:
    case FIELD_WFC:
    case FIELD_WFC_BACK:
    case FIELD_HPSI_APPLY:
    case FIELD_HPSI_ROTATED:
        return context.eigensolve_ready();
    case FIELD_KINETIC:
    case FIELD_G_SHIFTED:
    case FIELD_KB_P:
    case FIELD_KB_C:
        return context.kb_ready();
    case FIELD_RHO_GRID:
    case FIELD_RHO_G:
    case FIELD_POTENTIAL_GRID_FIELD:
        return context.setup_done();
    case FIELD_RHO_COMPLEX:
        return context.rho_ready();
    case FIELD_VH_G:
    case FIELD_VLOC_G:
    case FIELD_VXC_GRID:
    case FIELD_VXC_COMPLEX:
    case FIELD_VXC_G:
        return context.potential_ready();
    case FIELD_POSITIONS:
    case FIELD_CHARGES:
    case FIELD_BETA_RADIAL:
    case FIELD_PROJECTOR_COUPLING:
    case FIELD_GRID_RADIUS:
    case FIELD_GRID_WEIGHTS:
    case FIELD_VLOC_FORM_FACTOR:
    case FIELD_CORE_FORM_FACTOR:
        return context.forces_ready();
    // 应力 staging（T3c-4b 的 12 张表；`prepare_stress` 之后才可读写）。
    case FIELD_STRESS_G_CART:
    case FIELD_STRESS_G_SQUARED:
    case FIELD_STRESS_STRUCTURE_FACTOR:
    case FIELD_STRESS_VXC_G:
    case FIELD_STRESS_EWG_CART:
    case FIELD_STRESS_EWG_SQUARED:
    case FIELD_STRESS_EWG_SFAC:
    case FIELD_STRESS_PAIR_VECTORS:
    case FIELD_STRESS_PAIR_DISTANCES:
    case FIELD_STRESS_PAIR_QPROD:
    case FIELD_STRESS_LOCAL_RADIAL:
    case FIELD_STRESS_CORE_RADIAL:
    case FIELD_STRESS_POSITIONS:
    case FIELD_STRESS_VALENCE_CHARGE:
    case FIELD_STRESS_KB_COUPLING:
        return context.stress_ready();
    // 25e-1a：pwproj 径向三场 → `pwproj_ready`；逐物种 Dij 块 → `kb_ready`（与 FIELD_KB_C 同门）。
    case FIELD_PWPROJ_RADIAL:
    case FIELD_PWPROJ_GRID_RADIUS:
    case FIELD_PWPROJ_GRID_WEIGHTS:
        return context.pwproj_ready();
    case FIELD_KB_C_BLOCK:
        return context.kb_ready();
    default:
        return false;
    }
}

//: 第 ik 个 k 的本 rank 球内行数（per-k 场的前缀长度）。
std::size_t wave_count(const CpuCalculationContext& context, std::size_t ik) noexcept {
    return context.map_wave(ik).ngmax;
}

//: 驻留场视图（元素数**取缓冲真实长度**，不在 server 侧重算形状）。
//: `hpsi_apply` / `hpsi_rotated` 的缓冲按 `ng_w_max` 分配，而逻辑内容是 (nband, ng_w(ik))
//: 前缀（与 binding 的 `hpsi_apply(ik)` 同形）⇒ 这两项按前缀给。
std::span<std::byte> field_view(CpuCalculationContext& context, std::uint16_t field_id,
                                std::size_t index) {
    switch (field_id) {
    case FIELD_EVALS:
        return as_writable(context.evals(index).data(), context.evals(index).size());
    case FIELD_KINETIC:
        return as_writable(context.kinetic(index).data(), context.kinetic(index).size());
    case FIELD_G_SHIFTED:
        return as_writable(context.g_shifted(index).data(), context.g_shifted(index).size());
    case FIELD_KB_P:
        return as_writable(context.kb_p(index).data(), context.kb_p(index).size());
    case FIELD_KB_C:
        // 25f-4（ADR-0055 D2）：KB 耦合驻留为逐物种块（无全矩阵驻留）⇒ 全矩阵只在观测/适配器
        // 边界临时物化，走 fetch/push 的专用分支（见 dispatch_fetch_field/dispatch_push_field）。
        reject("FIELD_KB_C 走全矩阵观测/适配器专用路径（25f-4 块存储）");
        return {};
    case FIELD_RHO_GRID:
        return as_writable(context.rho_grid().data(), context.rho_grid().size());
    case FIELD_RHO_COMPLEX:
        return as_writable(context.rho_complex().data(), context.rho_complex().size());
    case FIELD_RHO_G:
        return as_writable(context.rho_g().data(), context.rho_g().size());
    case FIELD_VH_G:
        return as_writable(context.vh_g().data(), context.vh_g().size());
    case FIELD_VLOC_G:
        return as_writable(context.vloc_g().data(), context.vloc_g().size());
    case FIELD_VXC_GRID:
        return as_writable(context.vxc_grid().data(), context.vxc_grid().size());
    case FIELD_VXC_COMPLEX:
        return as_writable(context.vxc_complex().data(), context.vxc_complex().size());
    case FIELD_VXC_G:
        return as_writable(context.vxc_g().data(), context.vxc_g().size());
    case FIELD_POTENTIAL_GRID_FIELD:
        return as_writable(context.potential_grid().data(), context.potential_grid().size());
    case FIELD_WFC:
        return as_writable(context.wfc(index).data(), context.wfc(index).size());
    case FIELD_WFC_BACK:
        return as_writable(context.wfc_back(index).data(), context.wfc_back(index).size());
    case FIELD_HPSI_APPLY:
        return as_writable(context.hpsi_apply().data(),
                           context.nband() * wave_count(context, index));
    case FIELD_HPSI_ROTATED:
        return as_writable(context.hpsi_rotated().data(),
                           context.nband() * wave_count(context, index));
    case FIELD_POSITIONS:
        return as_writable(context.positions().data(), context.positions().size());
    case FIELD_CHARGES:
        return as_writable(context.charges().data(), context.charges().size());
    case FIELD_BETA_RADIAL:
        return as_writable(context.beta_radial(index).data(), context.beta_radial(index).size());
    case FIELD_PROJECTOR_COUPLING:
        return as_writable(context.projector_coupling(index).data(),
                           context.projector_coupling(index).size());
    case FIELD_GRID_RADIUS:
        return as_writable(context.grid_radius(index).data(), context.grid_radius(index).size());
    case FIELD_GRID_WEIGHTS:
        return as_writable(context.grid_weights(index).data(), context.grid_weights(index).size());
    case FIELD_VLOC_FORM_FACTOR:
        return as_writable(context.vloc_form_factor(index).data(),
                           context.vloc_form_factor(index).size());
    case FIELD_CORE_FORM_FACTOR:
        return as_writable(context.core_form_factor(index).data(),
                           context.core_form_factor(index).size());
    // 应力 staging：一律取驻留缓冲的**真实长度**（Ewald 六表是容量尺寸，本 rank 只填前缀）。
    case FIELD_STRESS_G_CART:
        return as_writable(context.stress_g_cart().data(), context.stress_g_cart().size());
    case FIELD_STRESS_G_SQUARED:
        return as_writable(context.stress_g_squared().data(), context.stress_g_squared().size());
    case FIELD_STRESS_STRUCTURE_FACTOR:
        return as_writable(context.stress_structure_factor(index).data(),
                           context.stress_structure_factor(index).size());
    case FIELD_STRESS_VXC_G:
        return as_writable(context.stress_vxc_g().data(), context.stress_vxc_g().size());
    case FIELD_STRESS_EWG_CART:
        return as_writable(context.stress_ewald_g_cart().data(),
                           context.stress_ewald_g_cart().size());
    case FIELD_STRESS_EWG_SQUARED:
        return as_writable(context.stress_ewald_g_squared().data(),
                           context.stress_ewald_g_squared().size());
    case FIELD_STRESS_EWG_SFAC:
        return as_writable(context.stress_ewald_structure_factor().data(),
                           context.stress_ewald_structure_factor().size());
    case FIELD_STRESS_PAIR_VECTORS:
        return as_writable(context.stress_pair_vectors().data(),
                           context.stress_pair_vectors().size());
    case FIELD_STRESS_PAIR_DISTANCES:
        return as_writable(context.stress_pair_distances().data(),
                           context.stress_pair_distances().size());
    case FIELD_STRESS_PAIR_QPROD:
        return as_writable(context.stress_pair_charge_products().data(),
                           context.stress_pair_charge_products().size());
    case FIELD_STRESS_LOCAL_RADIAL:
        return as_writable(context.stress_local_radial(index).data(),
                           context.stress_local_radial(index).size());
    case FIELD_STRESS_CORE_RADIAL:
        return as_writable(context.stress_core_radial(index).data(),
                           context.stress_core_radial(index).size());
    case FIELD_STRESS_POSITIONS:
        return as_writable(context.stress_positions(index).data(),
                           context.stress_positions(index).size());
    case FIELD_STRESS_VALENCE_CHARGE:
        return as_writable(context.stress_valence_charge(index).data(),
                           context.stress_valence_charge(index).size());
    case FIELD_STRESS_KB_COUPLING:
        return as_writable(context.stress_kb_coupling(index).data(),
                           context.stress_kb_coupling(index).size());
    // 25e-1a：pwproj 径向三场 + 逐物种 Dij 块（缓冲真实长度；物种索引槽已解析）。
    case FIELD_PWPROJ_RADIAL:
        return as_writable(context.pwproj_radial(index).data(),
                           context.pwproj_radial(index).size());
    case FIELD_PWPROJ_GRID_RADIUS:
        return as_writable(context.pwproj_grid_radius(index).data(),
                           context.pwproj_grid_radius(index).size());
    case FIELD_PWPROJ_GRID_WEIGHTS:
        return as_writable(context.pwproj_grid_weights(index).data(),
                           context.pwproj_grid_weights(index).size());
    case FIELD_KB_C_BLOCK:
        return as_writable(context.kb_c_block(index).data(), context.kb_c_block(index).size());
    default:
        reject("未知 field_id 0x" + std::to_string(field_id));
    }
}

//: 序列化口径 = **按块分段**的应力场（Ewald 六表）：驻留缓冲按容量定价，本 rank 只填
//: `[0, 本 rank 条目数)` 前缀（全局条目表按 `total·r/nrank` 块切分，见 `stress.h` 的
//: `calc_stress_ewald` 归约域）。故 PUSH 允许段短于驻留容量（前缀 memcpy），FETCH 仍回
//: 整段容量（客户端按本 rank 条目数截取后归并）。
bool field_blocked(std::uint16_t field_id) noexcept {
    switch (field_id) {
    case FIELD_STRESS_EWG_CART:
    case FIELD_STRESS_EWG_SQUARED:
    case FIELD_STRESS_EWG_SFAC:
    case FIELD_STRESS_PAIR_VECTORS:
    case FIELD_STRESS_PAIR_DISTANCES:
    case FIELD_STRESS_PAIR_QPROD:
        return true;
    default:
        return false;
    }
}

//: 索引槽解析（可恢复语义失败 ⇒ `false` + `reason`；协议层 dtype/未知 id 已在 `field_dtype`
//: 挡过）。调用前提：`field_ready` 已为真（物种数/nk 才有意义）。
bool resolve_field_index(const CpuCalculationContext& context, std::uint16_t field_id,
                         std::int64_t ik, std::size_t& index, std::string& reason) {
    const int kind = field_index_kind(field_id);
    if (kind == FIELD_INDEX_NONE) {
        if (ik != -1) {
            reason = "该场非 per-k：ik 必须为 -1（收到 " + std::to_string(ik) + "）";
            return false;
        }
        index = 0;
        return true;
    }
    if (ik < 0) {
        reason = kind == FIELD_INDEX_KPOINT ? "per-k 场需要 ik ≥ 0"
                                            : "物种索引场需要 ik = 物种序号（≥ 0）";
        return false;
    }
    const std::size_t slot = static_cast<std::size_t>(ik);
    if (kind == FIELD_INDEX_KPOINT) {
        if (slot >= context.nk()) {
            reason = "ik 越界（nk = " + std::to_string(context.nk()) + "）";
            return false;
        }
        index = slot;
        return true;
    }
    if (slot >= context.forces_nspecies()) {
        reason = "物种序号越界（nspecies = " + std::to_string(context.forces_nspecies()) + "）";
        return false;
    }
    index = slot;
    return true;
}

// ---- FETCH_FIELD：gatherv 到 rank0，按 rank 序切 ragged ArrayBlock -------------------------

void fetch_segments(const CommunicationDomain& comm, std::span<const std::uint8_t> local,
                    std::uint8_t dtype_code, std::uint32_t& reply_op,
                    std::vector<std::uint8_t>& reply_payload) {
    const std::size_t element_bytes = element_bytes_of(dtype_code);
    if (local.size() % element_bytes != 0) {
        reject("驻留场字节数与 dtype 不符");
    }
    const std::int64_t local_count = static_cast<std::int64_t>(local.size() / element_bytes);
    const std::vector<std::int64_t> counts = gather_rank_element_counts(comm, local_count);
    const int nrank = comm.size();
    std::vector<std::size_t> byte_count(static_cast<std::size_t>(nrank), 0);
    std::vector<std::size_t> byte_start(static_cast<std::size_t>(nrank), 0);
    std::size_t total = 0;
    for (int rank = 0; rank < nrank; ++rank) {
        if (counts[static_cast<std::size_t>(rank)] < 0) {
            reject("段元素数不能为负");
        }
        const std::size_t bytes =
            static_cast<std::size_t>(counts[static_cast<std::size_t>(rank)]) * element_bytes;
        byte_count[static_cast<std::size_t>(rank)] = bytes;
        byte_start[static_cast<std::size_t>(rank)] = total;
        total += bytes;
    }
    // 非 root 不持全量副本（MPI 契约：Gatherv 的 recvbuf 只在 root 有效）。
    std::vector<std::uint8_t> gathered;
    std::uint8_t* target = nullptr;
    if (comm.rank() == 0) {
        gathered.assign(total, 0);
        target = gathered.data();
    }
    gatherv<std::uint8_t>(comm, local.data(), local.size(), target, byte_count.data(),
                          byte_start.data());
    if (comm.rank() != 0) { // 只有 rank0 回帧
        reply_op = 0;
        reply_payload.clear();
        return;
    }
    std::vector<ArrayBlock> items(static_cast<std::size_t>(nrank));
    for (int rank = 0; rank < nrank; ++rank) {
        const std::size_t position = static_cast<std::size_t>(rank);
        ArrayBlock& item = items[position];
        item.dtype_code = dtype_code;
        item.flags = ARRAY_FLAG_CONTIGUOUS;
        item.shape.assign(1, static_cast<std::uint64_t>(counts[position]));
        item.data.assign(gathered.begin() + static_cast<std::ptrdiff_t>(byte_start[position]),
                         gathered.begin() + static_cast<std::ptrdiff_t>(byte_start[position] +
                                                                        byte_count[position]));
    }
    FieldValue value;
    value.kind = FieldKind::RAGGED;
    value.present = true;
    value.items = std::move(items);
    reply_op = adm::reply_op(OP_FETCH_FIELD);
    reply_payload = encode_reply(OP_FETCH_FIELD, 0, std::span<const FieldValue>(&value, 1), "");
}

void dispatch_fetch_field(CpuCalculationContext& context, std::span<const FieldValue> fields,
                          std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_kind(fields[0], FieldKind::U16, "FETCH_FIELD field_id");
    require_kind(fields[1], FieldKind::I32, "FETCH_FIELD ik");
    const auto field_id =
        static_cast<std::uint16_t>(unsigned_of(fields[0], "FETCH_FIELD field_id"));
    const std::int64_t ik = fields[1].integer;
    const std::uint8_t dtype_code = field_dtype(field_id); // 未知 id → 协议错误（先于集合调用）
    if (!field_ready(context, field_id)) {
        answer_status(OP_FETCH_FIELD, HOT_STATUS_NOT_READY, "该场尚未备料（缺对应 PREPARE_*）",
                      reply_op, reply_payload);
        return;
    }
    std::size_t index = 0;
    std::string reason;
    if (!resolve_field_index(context, field_id, ik, index, reason)) {
        answer_status(OP_FETCH_FIELD, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    if (field_id == FIELD_KB_C) {
        // 25f-4：块存储 → 观测重建（临时全矩阵缓冲；FETCH 是观测面，非热路径）。
        const std::size_t rank = context.kb_rank();
        std::vector<double> full(rank * rank, 0.0);
        context.write_kb_c(std::span<double>(full.data(), full.size()));
        const std::span<const std::uint8_t> local(
            reinterpret_cast<const std::uint8_t*>(full.data()), full.size() * sizeof(double));
        fetch_segments(context.comm(), local, dtype_code, reply_op, reply_payload);
        return;
    }
    const std::span<std::byte> view = field_view(context, field_id, index);
    const std::span<const std::uint8_t> local(reinterpret_cast<const std::uint8_t*>(view.data()),
                                              view.size());
    fetch_segments(context.comm(), local, dtype_code, reply_op, reply_payload);
}

// ---- PUSH_FIELD：bcast 头部（field_id/ik/逐 rank 段长）+ scatterv 分段体 --------------------

void dispatch_push_field(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_kind(fields[0], FieldKind::U16, "PUSH_FIELD field_id");
    require_kind(fields[1], FieldKind::I32, "PUSH_FIELD ik");
    require_kind(fields[2], FieldKind::RAGGED, "PUSH_FIELD segments");
    const auto field_id = static_cast<std::uint16_t>(unsigned_of(fields[0], "PUSH_FIELD field_id"));
    const std::int64_t ik = fields[1].integer;
    const std::uint8_t dtype_code = field_dtype(field_id);
    const std::size_t element_bytes = element_bytes_of(dtype_code);
    const CommunicationDomain& comm = context.comm();
    const int nrank = comm.size();
    const std::vector<ArrayBlock>& segments = fields[2].items;
    // 结构不符（逐 rank 同字节 ⇒ 决策一致）：分段项数、逐项 dtype/字节对齐。
    if (segments.size() != static_cast<std::size_t>(nrank)) {
        reject("PUSH_FIELD 分段项数须等于 rank 数（期望 " + std::to_string(nrank) + "，收到 " +
               std::to_string(segments.size()) + "）");
    }
    for (const ArrayBlock& segment : segments) {
        if (segment.dtype_code != dtype_code) {
            reject("PUSH_FIELD 分段 dtype 与该场不符");
        }
        if (segment.data.size() % element_bytes != 0) {
            reject("PUSH_FIELD 分段字节数与 dtype 不符");
        }
    }
    if (!field_ready(context, field_id)) {
        answer_status(OP_PUSH_FIELD, HOT_STATUS_NOT_READY, "该场尚未备料（缺对应 PREPARE_*）",
                      reply_op, reply_payload);
        return;
    }
    std::size_t index = 0;
    std::string reason;
    if (!resolve_field_index(context, field_id, ik, index, reason)) {
        answer_status(OP_PUSH_FIELD, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    // 25f-4：FIELD_KB_C 是块存储的全矩阵适配器入口——驻留全矩阵不物化，期望元素数 = rank²，
    // 收到后经 context.push_kb_c_full 切成逐物种块（一次性 O(rank²)，非热路径）。
    const bool kb_c_full = field_id == FIELD_KB_C;
    const std::size_t kb_rank = kb_c_full ? context.kb_rank() : 0U;
    std::span<std::byte> view;
    if (!kb_c_full) {
        view = field_view(context, field_id, index);
        if (view.size() % element_bytes != 0) {
            reject("驻留场字节数与 dtype 不符");
        }
    }
    const std::int64_t local_count = kb_c_full
                                         ? static_cast<std::int64_t>(kb_rank * kb_rank)
                                         : static_cast<std::int64_t>(view.size() / element_bytes);
    // ① 头部：`[field_id, ik, 逐 rank 段元素数]`（只有 rank0 的取值是真的；其余 rank 由 bcast
    // 收下）。
    std::vector<std::int64_t> head(static_cast<std::size_t>(2 + nrank), 0);
    if (comm.rank() == 0) {
        head[0] = field_id;
        head[1] = ik;
        for (int rank = 0; rank < nrank; ++rank) {
            head[static_cast<std::size_t>(2 + rank)] = static_cast<std::int64_t>(
                segments[static_cast<std::size_t>(rank)].data.size() / element_bytes);
        }
    }
    bcast(comm, head.data(), head.size());
    // ② 逐 rank 期望段长（allgather）⇒ 段长校验的决策**逐 rank 一致**（可恢复 0x0101）。
    const std::vector<std::int64_t> resident = gather_rank_element_counts(comm, local_count);
    const bool blocked = field_blocked(field_id);
    std::vector<std::int64_t> expected = resident;
    for (int rank = 0; rank < nrank; ++rank) {
        // head 是 `[field_id, ik, 逐 rank 段长]`（位置 = 2 + rank），resident/expected 是
        // **逐 rank 表**（下标 = rank）——两套下标不可混用。
        const std::size_t slot = static_cast<std::size_t>(rank);
        const std::size_t position = static_cast<std::size_t>(2 + rank);
        if (blocked) {
            // 按块分段场：段长是本 rank 的**条目数**，只要求不超过驻留容量（容量 = 上界）。
            if (head[position] < 0 || head[position] > resident[slot]) {
                answer_status(OP_PUSH_FIELD, HOT_STATUS_BAD_REQUEST,
                              "PUSH_FIELD 第 " + std::to_string(rank) + " 段元素数 " +
                                  std::to_string(head[position]) + " 超出该 rank 的驻留容量（" +
                                  std::to_string(resident[slot]) + "）",
                              reply_op, reply_payload);
                return;
            }
            expected[slot] = head[position];
            continue;
        }
        if (head[position] != resident[slot]) {
            answer_status(OP_PUSH_FIELD, HOT_STATUS_BAD_REQUEST,
                          "PUSH_FIELD 第 " + std::to_string(rank) + " 段元素数 " +
                              std::to_string(head[position]) + " 与该 rank 的驻留场（" +
                              std::to_string(resident[slot]) + "）不符",
                          reply_op, reply_payload);
            return;
        }
    }
    // ③ rank0 把各段拼成整块；分段体只经 scatterv 下发（不 bcast 全 payload）。
    std::vector<std::uint8_t> block;
    if (comm.rank() == 0) {
        block.reserve(static_cast<std::size_t>(local_count * element_bytes));
        for (const ArrayBlock& segment : segments) {
            block.insert(block.end(), segment.data.begin(), segment.data.end());
        }
    }
    // 块分段场：段长即本 rank 的条目数（前三参数校验在 `scatter_rank_block` 内逐 rank 一致）。
    const std::int64_t receive = blocked ? expected[static_cast<std::size_t>(comm.rank())]
                                         : local_count;
    const std::vector<std::uint8_t> local_bytes =
        scatter_rank_block(comm, dtype_code, block, expected, receive);
    // ④ 写驻留视图（纯 memcpy，零数值）。块分段场只写前缀（容量尾部保持原内容）。
    if (kb_c_full) {
        const std::size_t expected_bytes = kb_rank * kb_rank * sizeof(double);
        if (local_bytes.size() != expected_bytes) {
            reject("PUSH_FIELD 本地段字节数与驻留场不符");
        }
        std::vector<double> full(kb_rank * kb_rank, 0.0);
        if (!local_bytes.empty()) {
            std::memcpy(full.data(), local_bytes.data(), local_bytes.size());
        }
        context.push_kb_c_full(std::span<const double>(full.data(), full.size()));
        answer_success(OP_PUSH_FIELD, reply_op, reply_payload);
        return;
    }
    if (blocked) {
        if (local_bytes.size() > view.size()) {
            reject("PUSH_FIELD 本地段字节数超出驻留容量");
        }
        if (!local_bytes.empty()) {
            std::memcpy(view.data(), local_bytes.data(), local_bytes.size());
        }
        answer_success(OP_PUSH_FIELD, reply_op, reply_payload);
        return;
    }
    if (local_bytes.size() != view.size()) {
        reject("PUSH_FIELD 本地段字节数与驻留场不符");
    }
    if (!view.empty()) {
        std::memcpy(view.data(), local_bytes.data(), view.size());
    }
    answer_success(OP_PUSH_FIELD, reply_op, reply_payload);
}

} // namespace

// ---- 公开接口 ------------------------------------------------------------------------

std::size_t element_bytes_of(std::uint8_t dtype_code) {
    switch (dtype_code) {
    case DTYPE_FLOAT64:
        return sizeof(double);
    case DTYPE_COMPLEX128:
        return sizeof(Complex);
    default:
        reject("数据平面只承载 float64 / complex128 驻留场（dtype_code = " +
               std::to_string(dtype_code) + "）");
    }
}

std::vector<std::int64_t> gather_rank_element_counts(const CommunicationDomain& comm,
                                                     std::int64_t local_count) {
    std::vector<std::int64_t> counts(static_cast<std::size_t>(comm.size()), 0);
    allgather(comm, &local_count, 1, counts.data());
    return counts;
}

std::vector<std::uint8_t> scatter_rank_block(const CommunicationDomain& comm,
                                             std::uint8_t dtype_code,
                                             std::span<const std::uint8_t> block,
                                             std::span<const std::int64_t> counts,
                                             std::int64_t local_count) {
    const std::size_t element_bytes = element_bytes_of(dtype_code);
    const int nrank = comm.size();
    if (counts.size() != static_cast<std::size_t>(nrank)) {
        reject("分段计数表长度须等于 rank 数");
    }
    const int rank = comm.rank();
    if (counts[static_cast<std::size_t>(rank)] != local_count) {
        reject("分段计数与本地期望元素数不符（内部不变式）");
    }
    std::vector<std::size_t> byte_count(static_cast<std::size_t>(nrank), 0);
    std::vector<std::size_t> byte_start(static_cast<std::size_t>(nrank), 0);
    std::size_t total = 0;
    for (int slot = 0; slot < nrank; ++slot) {
        const std::size_t position = static_cast<std::size_t>(slot);
        if (counts[position] < 0) {
            reject("分段元素数不能为负");
        }
        byte_count[position] = static_cast<std::size_t>(counts[position]) * element_bytes;
        byte_start[position] = total;
        total += byte_count[position];
    }
    if (rank == 0 && block.size() != total) {
        reject("整块字节数与分段计数之和不符");
    }
    std::vector<std::uint8_t> local(static_cast<std::size_t>(local_count) * element_bytes, 0);
    scatterv<std::uint8_t>(comm, block.data(), byte_count.data(), byte_start.data(), local.data(),
                           local.size());
    return local;
}

std::optional<std::vector<std::uint8_t>>
explicit_input_operand(const CpuCalculationContext& context, const ArrayBlock& block,
                       std::uint8_t dtype_code, std::span<const std::uint64_t> local_shape,
                       std::size_t local_elements, std::string_view what, std::string& reason) {
    if (block.dtype_code != dtype_code) {
        reject(std::string(what) + " 的数组 dtype 与 op 契约不符");
    }
    const std::size_t element_bytes = element_bytes_of(dtype_code);
    if (block.data.size() % element_bytes != 0) {
        reject(std::string(what) + " 的数组字节数与 dtype 不符");
    }
    const std::size_t declared = block.data.size() / element_bytes;
    const CommunicationDomain& comm = context.comm();
    if (comm.size() == 1) { // P=1：形状严格镜像（M2c 冻结语义）
        if (block.shape.size() != local_shape.size() ||
            !std::equal(local_shape.begin(), local_shape.end(), block.shape.begin())) {
            reason = std::string(what) + " 的形状与驻留态推导值不符";
            return std::nullopt;
        }
        if (declared != local_elements) {
            reason = std::string(what) + " 的元素数与驻留态推导值不符";
            return std::nullopt;
        }
        return std::vector<std::uint8_t>(block.data.begin(), block.data.end());
    }
    // P>1：rank 序分段的整块（1-D），逐 rank 本地形状可不同 ⇒ 只校验总元素数。
    const std::vector<std::int64_t> counts =
        gather_rank_element_counts(comm, static_cast<std::int64_t>(local_elements));
    std::int64_t total = 0;
    for (const std::int64_t count : counts) {
        if (count < 0) {
            reject("分段元素数不能为负");
        }
        total += count;
    }
    if (block.shape.size() != 1) {
        reason = std::string(what) + " 在 P>1 时须为 1-D rank 序分段整块";
        return std::nullopt;
    }
    if (declared != static_cast<std::size_t>(total)) {
        reason = std::string(what) + " 的元素总数 " + std::to_string(declared) +
                 " 与逐 rank 期望之和 " + std::to_string(total) + " 不符";
        return std::nullopt;
    }
    return scatter_rank_block(comm, dtype_code, block.data, counts,
                              static_cast<std::int64_t>(local_elements));
}

void dispatch_field_request(CpuCalculationContext& context, std::uint32_t request_op,
                            std::span<const FieldValue> fields, std::uint32_t& reply_op,
                            std::vector<std::uint8_t>& reply_payload) {
    reply_op = 0;
    reply_payload.clear();
    switch (request_op) {
    case OP_FETCH_FIELD:
        require_field_count(fields, 2, "FETCH_FIELD");
        dispatch_fetch_field(context, fields, reply_op, reply_payload);
        return;
    case OP_PUSH_FIELD:
        require_field_count(fields, 3, "PUSH_FIELD");
        dispatch_push_field(context, fields, reply_op, reply_payload);
        return;
    default:
        reject("dispatch_field_request 未登记 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
