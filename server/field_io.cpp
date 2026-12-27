#include "server/field_io.h"

#include <algorithm>
#include <complex>
#include <cstring>

#include "adm/parallel/box_exchange.h"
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
    case FIELD_RHO_GRID:
    case FIELD_VXC_GRID:
    case FIELD_POSITIONS:
    case FIELD_CHARGES:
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
    // 25e-1a：pwproj 径向三场 + 逐物种 Dij 块（f64，物种索引槽）。
    case FIELD_PWPROJ_RADIAL:
    case FIELD_PWPROJ_GRID_RADIUS:
    case FIELD_PWPROJ_GRID_WEIGHTS:
    case FIELD_KB_C_BLOCK:
        return DTYPE_FLOAT64;
    // wave-18/B1：Wang mask 径向表（f64，逐物种索引槽）。
    case FIELD_MASK_RADIAL:
    // wave-21/E4：球格点求积两表（f64；无索引槽）。
    case FIELD_BOX_SPHERICAL_POINTS:
    case FIELD_BOX_SPHERICAL_WEIGHTS:
    // wave-22/B1：盒自有格点五场（f64；无索引槽）。
    case FIELD_BOX_GRID_ORIGIN:
    case FIELD_BOX_GRID_SPACING:
    case FIELD_BOX_GRID_SHAPE:
    case FIELD_BOX_GRID_WEIGHTS:
    case FIELD_BOX_GRID_MASK:
    // wave-22/B2a：S1/S2 盒缓存表五场（f64；无索引槽；只读驻留，由 OP_PREPARE_BOX_CACHE 构建）。
    case FIELD_BOX_BETAY_UNIFORM:
    case FIELD_BOX_BETAY_SPHERICAL:
    case FIELD_BOX_SHORT_VALUES:
    case FIELD_BOX_UPLOAD_WEIGHTS:
    case FIELD_BOX_UPLOAD_OFFSETS:
    // wave-22/B5a-sph：球格点 stencil S2 表两场（f64；无索引槽；同批驻留构建）。
    case FIELD_SPHERICAL_UPLOAD_WEIGHTS:
    case FIELD_SPHERICAL_UPLOAD_OFFSETS:
    // wave-22/B6a-1a：盒→rank 划分计划两场（f64 精确整数语义；无索引槽）。
    case FIELD_BOX_RANK_RANGES:
    case FIELD_BOX_RANK_ROUTE:
    // ADR-0085 D4/D8：v_sr 盒点梯度表 + 固定盒点绝对坐标（f64；无索引槽）。
    case FIELD_BOX_SHORT_GRADIENT:
    case FIELD_BOX_POINTS:
    // ADR-0085 D4：uniform β·Y Cartesian 梯度表（f64；无索引槽）。
    case FIELD_BOX_UNIFORM_GRADIENT:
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
    // wave-22/B2b：长程局域势 G 表 + psinkr 惰性块（complex128；无索引槽）。
    case FIELD_VLOC_LR_G:
    case FIELD_PSINKR:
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
    case FIELD_VLOC_FORM_FACTOR:
    case FIELD_CORE_FORM_FACTOR:
    // 18d（多物种）：六张逐物种应力表都以物种序号为索引槽（`ik` 槽复用为 `kappa`）。
    case FIELD_STRESS_STRUCTURE_FACTOR:
    case FIELD_STRESS_LOCAL_RADIAL:
    case FIELD_STRESS_CORE_RADIAL:
    case FIELD_STRESS_POSITIONS:
    case FIELD_STRESS_VALENCE_CHARGE:
    // 25e-1a：pwproj 径向三场 + 逐物种 Dij 块同样复用 ik 槽作物种序号。
    case FIELD_PWPROJ_RADIAL:
    case FIELD_PWPROJ_GRID_RADIUS:
    case FIELD_PWPROJ_GRID_WEIGHTS:
    case FIELD_KB_C_BLOCK:
    // wave-18/B1：mask 径向表逐物种分槽（`ik` 槽 = `kappa`）。
    case FIELD_MASK_RADIAL:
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
    case FIELD_STRESS_CORE_RADIAL:
    case FIELD_STRESS_POSITIONS:
    case FIELD_STRESS_VALENCE_CHARGE:
        return context.stress_ready();
    // wave-22/B2a：`stress_local_radial` 槽随 `prepare_pwproj` 按 pwproj 网格定尺（与应力门
    // 解耦：S1 v_sr 构建在应力未备时也可读写；禁第二张 V_loc r 表）。
    case FIELD_STRESS_LOCAL_RADIAL:
        return context.pwproj_ready();
    // 25e-1a：pwproj 径向三场 → `pwproj_ready`；逐物种 Dij 块 → `kb_ready`。
    case FIELD_PWPROJ_RADIAL:
    case FIELD_PWPROJ_GRID_RADIUS:
    case FIELD_PWPROJ_GRID_WEIGHTS:
        return context.pwproj_ready();
    case FIELD_KB_C_BLOCK:
        return context.kb_ready();
    // wave-18/B1：mask 径向表槽位由 `prepare_mask_radial` 定尺。
    case FIELD_MASK_RADIAL:
        return context.mask_radial_ready();
    // wave-21/E3 + wave-22/B1：盒自有格点五场由 `prepare_boxes`（OP_PREPARE_BOXES / binding）定尺。
    case FIELD_BOX_GRID_ORIGIN:
    case FIELD_BOX_GRID_SPACING:
    case FIELD_BOX_GRID_SHAPE:
    case FIELD_BOX_GRID_WEIGHTS:
    case FIELD_BOX_GRID_MASK:
        return context.boxes_ready();
    // wave-21/E4：球格点求积表槽位由 `prepare_box_spherical` 定尺。
    case FIELD_BOX_SPHERICAL_POINTS:
    case FIELD_BOX_SPHERICAL_WEIGHTS:
        return context.box_spherical_ready();
    // wave-22/B2a：S1/S2 盒缓存表由 `prepare_box_cache` 构建（READY_BOX_CACHE）。
    case FIELD_BOX_BETAY_UNIFORM:
    case FIELD_BOX_BETAY_SPHERICAL:
    case FIELD_BOX_SHORT_VALUES:
    case FIELD_BOX_UPLOAD_WEIGHTS:
    case FIELD_BOX_UPLOAD_OFFSETS:
    // wave-22/B5a-sph：球格点 stencil S2 表同批构建（同就绪位）。
    case FIELD_SPHERICAL_UPLOAD_WEIGHTS:
    case FIELD_SPHERICAL_UPLOAD_OFFSETS:
    // ADR-0085 D4/D8：盒点梯度表与固定盒点同批构建（同就绪位）。
    case FIELD_BOX_SHORT_GRADIENT:
    case FIELD_BOX_POINTS:
    // ADR-0085 D4：uniform β·Y Cartesian 梯度表（与 box_beta_y_uniform 同批构建）。
    case FIELD_BOX_UNIFORM_GRADIENT:
        return context.box_cache_ready();
    // wave-22/B2b：vloc_lr_g 由 `prepare_vloc_lr` 构建（READY_VLOC_LR）；psinkr 须先 ensure。
    case FIELD_VLOC_LR_G:
        return context.vloc_lr_ready();
    case FIELD_PSINKR:
        return context.psinkr_ready();
    // wave-22/B6a-1a：盒→rank 划分计划两场由 `prepare_box_rank_plan` 下推（READY_BOX_RANK）。
    case FIELD_BOX_RANK_RANGES:
    case FIELD_BOX_RANK_ROUTE:
        return context.box_rank_ready();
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
    // wave-18/B1：mask 径向表（逐物种槽位；长度 = 该物种既有 mask 表长度）。
    case FIELD_MASK_RADIAL:
        return as_writable(context.mask_radial(index).data(), context.mask_radial(index).size());
    // wave-21/E4：球格点求积两表（无索引槽；长度取驻留缓冲真实长度）。
    case FIELD_BOX_SPHERICAL_POINTS:
        return as_writable(context.box_spherical_points().data(),
                           context.box_spherical_points().size());
    case FIELD_BOX_SPHERICAL_WEIGHTS:
        return as_writable(context.box_spherical_weights().data(),
                           context.box_spherical_weights().size());
    // wave-22/B1：盒自有格点五场（无索引槽；长度取驻留缓冲真实长度）。
    case FIELD_BOX_GRID_ORIGIN:
        return as_writable(context.box_grid_origin().data(), context.box_grid_origin().size());
    case FIELD_BOX_GRID_SPACING:
        return as_writable(context.box_grid_spacing().data(), context.box_grid_spacing().size());
    case FIELD_BOX_GRID_SHAPE:
        return as_writable(context.box_grid_shape().data(), context.box_grid_shape().size());
    case FIELD_BOX_GRID_WEIGHTS:
        return as_writable(context.box_grid_weights().data(), context.box_grid_weights().size());
    case FIELD_BOX_GRID_MASK:
        return as_writable(context.box_grid_mask().data(), context.box_grid_mask().size());
    // wave-22/B2a：S1/S2 盒缓存表五场（无索引槽；只读驻留——数据平面经 FETCH/视图读取）。
    case FIELD_BOX_BETAY_UNIFORM:
        return as_writable(context.box_beta_y_uniform().data(),
                           context.box_beta_y_uniform().size());
    case FIELD_BOX_UNIFORM_GRADIENT:
        return as_writable(context.beta_y_uniform_gradient().data(),
                           context.beta_y_uniform_gradient().size());
    case FIELD_BOX_BETAY_SPHERICAL:
        return as_writable(context.box_beta_y_spherical().data(),
                           context.box_beta_y_spherical().size());
    case FIELD_BOX_SHORT_VALUES:
        return as_writable(context.box_short_values().data(), context.box_short_values().size());
    case FIELD_BOX_SHORT_GRADIENT:
        return as_writable(context.box_short_gradient().data(),
                           context.box_short_gradient().size());
    case FIELD_BOX_POINTS:
        return as_writable(context.box_points().data(), context.box_points().size());
    case FIELD_BOX_UPLOAD_WEIGHTS:
        return as_writable(context.box_upload_weights().data(),
                           context.box_upload_weights().size());
    case FIELD_BOX_UPLOAD_OFFSETS:
        return as_writable(context.box_upload_offsets().data(),
                           context.box_upload_offsets().size());
    // wave-22/B5a-sph：球格点 stencil S2 表两场（无索引槽；长度取驻留缓冲真实长度）。
    case FIELD_SPHERICAL_UPLOAD_WEIGHTS:
        return as_writable(context.spherical_upload_weights().data(),
                           context.spherical_upload_weights().size());
    case FIELD_SPHERICAL_UPLOAD_OFFSETS:
        return as_writable(context.spherical_upload_offsets().data(),
                           context.spherical_upload_offsets().size());
    // wave-22/B2b：vloc_lr_g（density G 行）+ psinkr（density 实空间 slab）——长度取驻留缓冲。
    case FIELD_VLOC_LR_G:
        return as_writable(context.vloc_lr_g().data(), context.vloc_lr_g().size());
    case FIELD_PSINKR:
        return as_writable(context.psinkr().data(), context.psinkr().size());
    // wave-22/B6a-1a：盒→rank 划分计划两场（无索引槽；长度取驻留缓冲真实长度）。
    case FIELD_BOX_RANK_RANGES:
        return as_writable(context.box_rank_ranges().data(), context.box_rank_ranges().size());
    case FIELD_BOX_RANK_ROUTE:
        return as_writable(context.box_rank_route().data(), context.box_rank_route().size());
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

//: 物种索引场的槽数上界（`kappa` 值域）：mask 径向表按自己的 `prepare_mask_radial` 定尺
//: （不依赖 `prepare_forces`），其余逐物种场沿 forces 的物种数（18d/25e-1a 既有契约）。
std::size_t species_slot_count(const CpuCalculationContext& context,
                               std::uint16_t field_id) noexcept {
    if (field_id == FIELD_MASK_RADIAL) {
        return context.mask_radial_nspecies();
    }
    return context.forces_nspecies();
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
    const std::size_t slots = species_slot_count(context, field_id);
    if (slot >= slots) {
        reason = "物种序号越界（nspecies = " + std::to_string(slots) + "）";
        return false;
    }
    index = slot;
    return true;
}

// ---- FETCH_FIELD：gatherv 到 rank0，按 rank 序切 ragged ArrayBlock -------------------------

void fetch_segments(const CommunicationDomain& comm, std::span<const std::uint8_t> local,
                    std::uint8_t dtype_code, std::span<std::int32_t> count_scratch,
                    std::span<std::int32_t> start_scratch, std::uint32_t& reply_op,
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
    // ADR-0079 P3：计数/位移就地转进 caller-owned int scratch（gatherv 零分配）。
    detail::to_int_in_place(count_scratch, byte_count);
    detail::to_int_in_place(start_scratch, byte_start);
    // 非 root 不持全量副本（MPI 契约：Gatherv 的 recvbuf 只在 root 有效）。
    std::vector<std::uint8_t> gathered;
    std::uint8_t* target = nullptr;
    if (comm.rank() == 0) {
        gathered.assign(total, 0);
        target = gathered.data();
    }
    gatherv<std::uint8_t>(comm, local.data(), local.size(), target, count_scratch.data(),
                          start_scratch.data());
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
    const std::span<std::byte> view = field_view(context, field_id, index);
    const std::span<const std::uint8_t> local(reinterpret_cast<const std::uint8_t*>(view.data()),
                                              view.size());
    fetch_segments(context.comm(), local, dtype_code, context.comm_count_int(),
                   context.comm_start_int(), reply_op, reply_payload);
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
    const std::span<std::byte> view = field_view(context, field_id, index);
    if (view.size() % element_bytes != 0) {
        reject("驻留场字节数与 dtype 不符");
    }
    const std::int64_t local_count = static_cast<std::int64_t>(view.size() / element_bytes);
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
        scatter_rank_block(comm, dtype_code, block, expected, receive, context.comm_count_int(),
                           context.comm_start_int());
    // ④ 写驻留视图（纯 memcpy，零数值）。块分段场只写前缀（容量尾部保持原内容）。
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
    // wave-22/B6b-2：wfc 写回（push_wfc/init_wfc）⇒ wfc 版本镜像递增（与 client `push_wfc`
    // 的 `wfc_version` 自动脏事件同拍；盒路径共享标签据此失效重算）。
    if (field_id == FIELD_WFC) {
        context.note_wfc_write(index);
    }
    answer_success(OP_PUSH_FIELD, reply_op, reply_payload);
}

// ---- wave-18/B1：slab ↔ 原子小盒交换（OP_EXCHANGE_SLAB_TO_BOX 0x0230 / OP_EXCHANGE_BOX_TO_SLAB 0x0231）----
// 纯通信 + 计划表校验（零数值）：搬运本体是 `adm/parallel/box_exchange.h` 的 free function
// （内部只用 comm_ops 的 alltoallv）。计划（box_offsets / point_owner / point_offset）是
// **全局表**（逐 rank 同字节）——逐 rank 的发送/接收计数由 C++ 按自己 rank 从全局表导出，
// 故一帧即可驱动全 rank（帧在全 rank 同字节）。

//: 计划三张全局表（wire 字段 0..2）+ C++ 侧计划对象。
struct ExchangePlanTables {
    std::vector<std::size_t> box_offsets; // [nbox + 1]
    BoxCommunicationPlan plan;
};

std::vector<std::int64_t> int64_block(const FieldValue& value, std::string_view what) {
    require_kind(value, FieldKind::ARRAY, what);
    const ArrayBlock& block = value.array;
    if (block.dtype_code != DTYPE_INT64) {
        reject(std::string(what) + " 的数组 dtype 须为 int64");
    }
    if (block.data.size() % sizeof(std::int64_t) != 0) {
        reject(std::string(what) + " 的数组字节数与 int64 不符");
    }
    std::vector<std::int64_t> values(block.data.size() / sizeof(std::int64_t));
    if (!values.empty()) {
        std::memcpy(values.data(), block.data.data(), block.data.size());
    }
    return values;
}

std::vector<std::int32_t> int32_block(const FieldValue& value, std::string_view what) {
    require_kind(value, FieldKind::ARRAY, what);
    const ArrayBlock& block = value.array;
    if (block.dtype_code != DTYPE_INT32) {
        reject(std::string(what) + " 的数组 dtype 须为 int32");
    }
    if (block.data.size() % sizeof(std::int32_t) != 0) {
        reject(std::string(what) + " 的数组字节数与 int32 不符");
    }
    std::vector<std::int32_t> values(block.data.size() / sizeof(std::int32_t));
    if (!values.empty()) {
        std::memcpy(values.data(), block.data.data(), block.data.size());
    }
    return values;
}

//: int64 表 → 非负元素下标。错误口径（field_io.h 状态码分带，两个 exchange dispatcher 从一而终）：
//:   · 字段种类 / 数组 dtype / 字节对齐不符 = **结构不符** → reject（RpcProtocolError；payload
//:     逐 rank 同字节，决策一致，无半集合死锁）；
//:   · 负长度/偏移、前缀和/越界等取值不符 = **语义错误** → false + reason（可恢复
//:     HOT_STATUS_BAD_REQUEST；全局计划表逐 rank 同字节，同样决策一致）。
//: 即 dtype → reject，长度/取值 → BAD_REQUEST（与 `field_io.h` 既有分带一致）。
bool nonnegative_sizes(const std::vector<std::int64_t>& values, std::string_view what,
                       std::vector<std::size_t>& result, std::string& reason) {
    result.clear();
    result.reserve(values.size());
    for (const std::int64_t item : values) {
        if (item < 0) {
            reason = std::string(what) + " 不能含负值（长度/偏移表取值不符）";
            return false;
        }
        result.push_back(static_cast<std::size_t>(item));
    }
    return true;
}

bool parse_exchange_plan(std::span<const FieldValue> fields, std::string_view what,
                         ExchangePlanTables& tables, std::string& reason) {
    const std::vector<std::int64_t> offsets_input = int64_block(fields[0], what);
    const std::vector<std::int32_t> owners = int32_block(fields[1], what);
    const std::vector<std::int64_t> point_offsets_input = int64_block(fields[2], what);
    if (!nonnegative_sizes(offsets_input, what, tables.box_offsets, reason)) {
        return false;
    }
    tables.plan.point_owner.assign(owners.begin(), owners.end());
    return nonnegative_sizes(point_offsets_input, what, tables.plan.point_offset, reason);
}

//: 计划 ↔ 密度划分的语义校验（失败可恢复 0x0101；判定只依赖 payload + 各 rank 同值的划分表）。
//: ADR-0079 D2：alltoallv 的 int 计数/位移表在此（一次 setup）从全局两表派生并校验——
//: 失败即 BAD_REQUEST（不 assert 打死服务器；payload 逐 rank 同字节 ⇒ 决策一致）。
bool plan_matches_partition(const CpuCalculationContext& context, ExchangePlanTables& tables,
                            std::string& reason) {
    const FftGridRankPartition& slab_part = context.partition_density();
    if (!derive_box_int_tables(tables.plan, slab_part.nrank, slab_part.irank)) {
        reason = "小盒通信计划与密度划分不自洽（point_owner 越界或全局表不等长）";
        return false;
    }
    if (!is_box_plan_valid(tables.plan, slab_part, tables.box_offsets)) {
        reason =
            "小盒通信计划与密度划分不自洽（box_offsets / point_owner / point_offset 校验失败）";
        return false;
    }
    return true;
}

void dispatch_slab_to_box(CpuCalculationContext& context, std::span<const FieldValue> fields,
                          std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    // 就绪检查先于字段/载荷解码（与 dispatch_control 的 PREPARE_MASK_RADIAL 对齐：未就绪先回
    // NOT_READY，不因错误载荷先抛协议错）。
    if (!context.setup_done()) {
        answer_status(OP_EXCHANGE_SLAB_TO_BOX, HOT_STATUS_NOT_READY,
                      "OP_EXCHANGE_SLAB_TO_BOX 须先 SETUP（密度划分与 slab 尺寸的权威来源）",
                      reply_op, reply_payload);
        return;
    }
    require_kind(fields[0], FieldKind::ARRAY, "OP_EXCHANGE_SLAB_TO_BOX box_offsets");
    require_kind(fields[1], FieldKind::ARRAY, "OP_EXCHANGE_SLAB_TO_BOX point_owner");
    require_kind(fields[2], FieldKind::ARRAY, "OP_EXCHANGE_SLAB_TO_BOX point_offset");
    require_kind(fields[3], FieldKind::ARRAY, "OP_EXCHANGE_SLAB_TO_BOX slab");
    ExchangePlanTables tables;
    std::string reason;
    if (!parse_exchange_plan(fields, "OP_EXCHANGE_SLAB_TO_BOX", tables, reason)) {
        answer_status(OP_EXCHANGE_SLAB_TO_BOX, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    if (!plan_matches_partition(context, tables, reason)) {
        answer_status(OP_EXCHANGE_SLAB_TO_BOX, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    const std::size_t local_elements = context.potential_grid().size();
    const std::uint64_t local_shape[] = {static_cast<std::uint64_t>(local_elements)};
    const std::optional<std::vector<std::uint8_t>> local_bytes = explicit_input_operand(
        context, fields[3].array, DTYPE_COMPLEX128, std::span<const std::uint64_t>(local_shape, 1),
        local_elements, "OP_EXCHANGE_SLAB_TO_BOX slab", reason);
    if (!local_bytes.has_value()) {
        answer_status(OP_EXCHANGE_SLAB_TO_BOX, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    std::vector<Complex> slab(local_elements);
    if (!local_bytes->empty()) {
        std::memcpy(slab.data(), local_bytes->data(), local_bytes->size());
    }
    const std::size_t npoint = tables.plan.point_owner.size();
    std::vector<Complex> box_buffer(npoint, Complex(0.0, 0.0));
    exchange_slab_to_box(context.comm(), context.partition_density(), tables.plan,
                         std::span<const Complex>(slab.data(), slab.size()),
                         std::span<Complex>(box_buffer.data(), box_buffer.size()),
                         tables.box_offsets, context.exchange_cursor());
    if (context.comm().rank() != 0) { // 只有 rank0 回帧
        reply_op = 0;
        reply_payload.clear();
        return;
    }
    const std::size_t box_count = tables.box_offsets.empty() ? 0U : tables.box_offsets.size() - 1U;
    std::vector<ArrayBlock> items(box_count);
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::size_t start = tables.box_offsets[box];
        const std::size_t stop = tables.box_offsets[box + 1U];
        ArrayBlock& item = items[box];
        item.dtype_code = DTYPE_COMPLEX128;
        item.flags = ARRAY_FLAG_CONTIGUOUS;
        item.shape.assign(1, static_cast<std::uint64_t>(stop - start));
        item.data.resize((stop - start) * sizeof(Complex));
        if (stop > start) {
            std::memcpy(item.data.data(), box_buffer.data() + start, item.data.size());
        }
    }
    FieldValue value;
    value.kind = FieldKind::RAGGED;
    value.present = true;
    value.items = std::move(items);
    reply_op = adm::reply_op(OP_EXCHANGE_SLAB_TO_BOX);
    reply_payload = encode_reply(OP_EXCHANGE_SLAB_TO_BOX, 0,
                                 std::span<const FieldValue>(&value, 1), "");
}

void dispatch_box_to_slab(CpuCalculationContext& context, std::span<const FieldValue> fields,
                          std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done()) {
        answer_status(OP_EXCHANGE_BOX_TO_SLAB, HOT_STATUS_NOT_READY,
                      "OP_EXCHANGE_BOX_TO_SLAB 须先 SETUP（密度划分与 slab 尺寸的权威来源）",
                      reply_op, reply_payload);
        return;
    }
    require_kind(fields[0], FieldKind::ARRAY, "OP_EXCHANGE_BOX_TO_SLAB box_offsets");
    require_kind(fields[1], FieldKind::ARRAY, "OP_EXCHANGE_BOX_TO_SLAB point_owner");
    require_kind(fields[2], FieldKind::ARRAY, "OP_EXCHANGE_BOX_TO_SLAB point_offset");
    require_kind(fields[3], FieldKind::RAGGED, "OP_EXCHANGE_BOX_TO_SLAB box_fields");
    ExchangePlanTables tables;
    std::string reason;
    if (!parse_exchange_plan(fields, "OP_EXCHANGE_BOX_TO_SLAB", tables, reason)) {
        answer_status(OP_EXCHANGE_BOX_TO_SLAB, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    if (!plan_matches_partition(context, tables, reason)) {
        answer_status(OP_EXCHANGE_BOX_TO_SLAB, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    const std::vector<ArrayBlock>& box_fields = fields[3].items;
    const std::size_t box_count = tables.box_offsets.empty() ? 0U : tables.box_offsets.size() - 1U;
    if (box_fields.size() != box_count) {
        answer_status(OP_EXCHANGE_BOX_TO_SLAB, HOT_STATUS_BAD_REQUEST,
                      "OP_EXCHANGE_BOX_TO_SLAB 的逐盒场项数须等于盒子数（期望 " +
                          std::to_string(box_count) + "，收到 " +
                          std::to_string(box_fields.size()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::size_t npoint = tables.plan.point_owner.size();
    std::vector<Complex> box_buffer(npoint, Complex(0.0, 0.0));
    for (std::size_t box = 0; box < box_count; ++box) {
        const ArrayBlock& segment = box_fields[box];
        if (segment.dtype_code != DTYPE_COMPLEX128) {
            reject("OP_EXCHANGE_BOX_TO_SLAB 的逐盒场 dtype 须为 complex128");
        }
        const std::size_t start = tables.box_offsets[box];
        const std::size_t stop = tables.box_offsets[box + 1U];
        if (segment.data.size() != (stop - start) * sizeof(Complex)) {
            answer_status(OP_EXCHANGE_BOX_TO_SLAB, HOT_STATUS_BAD_REQUEST,
                          "OP_EXCHANGE_BOX_TO_SLAB 第 " + std::to_string(box) +
                              " 个盒的场长度与计划不符",
                          reply_op, reply_payload);
            return;
        }
        if (stop > start) {
            std::memcpy(box_buffer.data() + start, segment.data.data(), segment.data.size());
        }
    }
    const std::size_t local_elements = context.potential_grid().size();
    std::vector<Complex> slab(local_elements, Complex(0.0, 0.0));
    exchange_box_to_slab(context.comm(), context.partition_density(), tables.plan,
                         std::span<const Complex>(box_buffer.data(), box_buffer.size()),
                         tables.box_offsets, std::span<Complex>(slab.data(), slab.size()),
                         context.exchange_cursor());
    // 全局 slab（rank 序拼接 = density 布局）gatherv 到 rank0 回单个 ARRAY。
    const CommunicationDomain& comm = context.comm();
    const std::size_t element_bytes = sizeof(Complex);
    const std::int64_t local_count = static_cast<std::int64_t>(slab.size());
    const std::vector<std::int64_t> counts = gather_rank_element_counts(comm, local_count);
    const int nrank = comm.size();
    std::vector<std::size_t> byte_count(static_cast<std::size_t>(nrank), 0U);
    std::vector<std::size_t> byte_start(static_cast<std::size_t>(nrank), 0U);
    std::size_t total = 0U;
    for (int rank = 0; rank < nrank; ++rank) {
        const std::size_t position = static_cast<std::size_t>(rank);
        if (counts[position] < 0) {
            reject("slab 元素数不能为负");
        }
        byte_count[position] = static_cast<std::size_t>(counts[position]) * element_bytes;
        byte_start[position] = total;
        total += byte_count[position];
    }
    const auto* local = reinterpret_cast<const std::uint8_t*>(slab.data());
    std::vector<std::uint8_t> gathered;
    std::uint8_t* target = nullptr;
    if (comm.rank() == 0) {
        gathered.assign(total, 0U);
        target = gathered.data();
    }
    // ADR-0079 P3：计数/位移就地转进 caller-owned int scratch（gatherv 零分配）。
    detail::to_int_in_place(context.comm_count_int(), byte_count);
    detail::to_int_in_place(context.comm_start_int(), byte_start);
    gatherv<std::uint8_t>(comm, local, slab.size() * element_bytes, target,
                          context.comm_count_int().data(), context.comm_start_int().data());
    if (comm.rank() != 0) { // 只有 rank0 回帧
        reply_op = 0;
        reply_payload.clear();
        return;
    }
    ArrayBlock block;
    block.dtype_code = DTYPE_COMPLEX128;
    block.flags = ARRAY_FLAG_CONTIGUOUS;
    block.shape.assign(1, static_cast<std::uint64_t>(total / element_bytes));
    block.data = std::move(gathered);
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array = std::move(block);
    reply_op = adm::reply_op(OP_EXCHANGE_BOX_TO_SLAB);
    reply_payload = encode_reply(OP_EXCHANGE_BOX_TO_SLAB, 0,
                                 std::span<const FieldValue>(&value, 1), "");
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

std::vector<std::uint8_t>
scatter_rank_block(const CommunicationDomain& comm, std::uint8_t dtype_code,
                   std::span<const std::uint8_t> block, std::span<const std::int64_t> counts,
                   std::int64_t local_count, std::span<std::int32_t> count_scratch,
                   std::span<std::int32_t> start_scratch) {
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
    // ADR-0079 P3：计数/位移就地转进 caller-owned int scratch（scatterv 零分配）。
    detail::to_int_in_place(count_scratch, byte_count);
    detail::to_int_in_place(start_scratch, byte_start);
    std::vector<std::uint8_t> local(static_cast<std::size_t>(local_count) * element_bytes, 0);
    scatterv<std::uint8_t>(comm, block.data(), count_scratch.data(), start_scratch.data(),
                           local.data(), local.size());
    return local;
}

std::optional<std::vector<std::uint8_t>>
explicit_input_operand(CpuCalculationContext& context, const ArrayBlock& block,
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
                              static_cast<std::int64_t>(local_elements), context.comm_count_int(),
                              context.comm_start_int());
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
    // wave-18/B1：slab ↔ 原子小盒交换（计划表 + 操作数；逻辑同上：纯通信零数值）。
    case OP_EXCHANGE_SLAB_TO_BOX:
        require_field_count(fields, 4, "OP_EXCHANGE_SLAB_TO_BOX");
        dispatch_slab_to_box(context, fields, reply_op, reply_payload);
        return;
    case OP_EXCHANGE_BOX_TO_SLAB:
        require_field_count(fields, 4, "OP_EXCHANGE_BOX_TO_SLAB");
        dispatch_box_to_slab(context, fields, reply_op, reply_payload);
        return;
    default:
        reject("dispatch_field_request 未登记 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
