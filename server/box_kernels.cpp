#include "server/box_kernels.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/core/buffer.h"
#include "adm/fft/fft_kernel.h"
#include "adm/math/cubic_spline.h"
#include "adm/parallel/box_exchange.h"
#include "adm/parallel/comm_ops.h"
#include "adm/pw/box_quadrature.h"
#include "adm/pw/hpsi.h"
#include "adm/pw/spectral_sum.h"
#include "adm/rpc/codec.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"
#include "adm/scf/spherical_harmonic.h"

#include "server/dispatch_hot.h"
#include "server/field_io.h"

// wave-21/W5：小盒策略 act 的 server 侧 RPC 核（契约、驻留消费面与数值口径见 `box_kernels.h`）。
// 本文件的每一段数值都只调既有核或做共享算术（相位/样条/求和/散射）；**零新 fusion**：
// 势项 FFT 往返、KB 收缩、球格点谱求和、盒求积均逐项复用各自既有实现。
namespace adm {
namespace {

using Complex = std::complex<double>;

//: 阶段 A 正交胞判据（镜像 `_require_stage_a` 的 `np.allclose(..., atol=1e-10)`）。
constexpr double ORTHOGONAL_TOL = 1e-10;
//: 最小镜像取整的并列判据（同 Python `_periodic_images` 的最近镜像语义）。
constexpr double SHIFT_ROUND_HALF = 0.5;
//: 小盒通信计划两表的 f64 精确整数上界（2^53；E3 契约「整数语义以 f64 精确保存」）。
//: 越界/非整数值在 `llround` 之前显式拒绝（release 下禁 UB/静默截断）。
constexpr double PLAN_INTEGER_LIMIT = 9007199254740992.0;

// ---- 拒绝/回复助手（与 dispatch_hot.cpp 同口径；各 server 翻译单元局部） ----------------

[[noreturn]] void reject(const std::string& reason) {
    throw RpcProtocolError(reason);
}

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, std::string(message));
}

void require_field_count(std::span<const FieldValue> fields, std::size_t expected,
                         std::string_view what) {
    if (fields.size() != expected) {
        reject(std::string(what) + " 字段数不符（期望 " + std::to_string(expected) + "，收到 " +
               std::to_string(fields.size()) + "）");
    }
}

const FieldValue& typed_field(std::span<const FieldValue> fields, std::size_t index, FieldKind kind,
                              std::string_view what) {
    if (index >= fields.size()) {
        reject(std::string(what) + " 字段缺失");
    }
    if (fields[index].kind != kind) {
        reject(std::string(what) + " 字段种类与 op 契约不符");
    }
    return fields[index];
}

std::uint64_t unsigned_of(const FieldValue& value, std::string_view what) {
    if (value.integer < 0) {
        reject(std::string(what) + " 不能为负");
    }
    return static_cast<std::uint64_t>(value.integer);
}

const ArrayBlock& array_of(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::ARRAY) {
        reject(std::string(what) + " 需要显式数组");
    }
    return value.array;
}

// ---- 通用小工具 ----------------------------------------------------------------------

std::size_t local_wave_count(const CpuCalculationContext& context, std::size_t ik) noexcept {
    return context.map_wave(ik).ngmax;
}

//: 阶段 A 正交胞判据：非对角元须在容差内为 0（镜像客户端 `_require_stage_a`）。
bool orthogonal_lattice(const CpuCalculationContext& context) noexcept {
    const std::span<const double> cell = context.lattice();
    if (cell.size() != 9U) {
        return false;
    }
    const double nondiag[6] = {cell[1], cell[2], cell[3], cell[5], cell[6], cell[7]};
    for (const double value : nondiag) {
        if (!(std::fabs(value) <= ORTHOGONAL_TOL)) {
            return false;
        }
    }
    return true;
}

//: W1 的连续均衡盒分派式（`integrate_boxes` 的 `owned_range` 同式：确定性、rank 数无关）。
void owned_range(std::size_t count, std::size_t rank, std::size_t nrank, std::size_t& start,
                 std::size_t& stop) noexcept {
    const std::size_t base = count / nrank;
    const std::size_t remainder = count % nrank;
    start = rank * base + std::min(rank, remainder);
    stop = start + base + (rank < remainder ? 1U : 0U);
}

//: 变长表收集到 root（`counts` = 逐 rank 元素数，全 rank 已知）：返回 rank 序拼接的整块
//: （非 root 返回空表）。纯通信（`comm_ops::gatherv`），零数值。
template <typename Value>
std::vector<Value> gather_to_root(const CommunicationDomain& comm, std::span<const Value> local,
                                  const std::vector<std::int64_t>& counts) {
    const int nrank = comm.size();
    std::vector<std::size_t> recv_count(static_cast<std::size_t>(nrank), 0U);
    std::vector<std::size_t> recv_start(static_cast<std::size_t>(nrank), 0U);
    std::size_t total = 0U;
    for (int slot = 0; slot < nrank; ++slot) {
        const std::size_t position = static_cast<std::size_t>(slot);
        if (counts[position] < 0) {
            reject("box act 收集表的分段元素数不能为负");
        }
        recv_count[position] = static_cast<std::size_t>(counts[position]);
        recv_start[position] = total;
        total += recv_count[position];
    }
    if (comm.rank() != 0) {
        gatherv<Value>(comm, local.data(), local.size(), nullptr, recv_count.data(),
                       recv_start.data());
        return {};
    }
    std::vector<Value> gathered(total);
    gatherv<Value>(comm, local.data(), local.size(), gathered.data(), recv_count.data(),
                   recv_start.data());
    return gathered;
}

// ---- 小盒通信计划（W5 驻留槽：两张 f64 表 → 计划对象 + 自洽校验）--------------------

bool load_box_plan(CpuCalculationContext& context, BoxCommunicationPlan& plan,
                   std::string& reason) {
    const std::span<const double> owner_values = context.box_plan_owner();
    const std::span<const double> offset_values = context.box_plan_offset();
    const std::span<const std::size_t> box_offsets = context.box_offsets();
    if (owner_values.size() != offset_values.size() || box_offsets.empty() ||
        owner_values.size() != box_offsets.back()) {
        reason = "小盒通信计划两表长度须等于盒格点总数（缺 setup 期下推？）";
        return false;
    }
    const std::size_t npoint = owner_values.size();
    plan.point_owner.assign(npoint, 0);
    plan.point_offset.assign(npoint, 0U);
    for (std::size_t point = 0; point < npoint; ++point) {
        const double owner = owner_values[point];
        const double offset = offset_values[point];
        if (!std::isfinite(owner) || !std::isfinite(offset) || owner < 0.0 || offset < 0.0 ||
            owner >= PLAN_INTEGER_LIMIT || offset >= PLAN_INTEGER_LIMIT ||
            std::trunc(owner) != owner || std::trunc(offset) != offset) {
            reason = "小盒通信计划含非有限/负/非整数或越界的表项（计划内容不自洽）";
            return false;
        }
        plan.point_owner[point] = static_cast<std::int32_t>(std::llround(owner));
        plan.point_offset[point] = static_cast<std::size_t>(std::llround(offset));
    }
    if (!is_box_plan_valid(plan, context.partition_density(), box_offsets)) {
        reason = "小盒通信计划与密度划分不自洽（plan 表与 box_offsets/划分失配）";
        return false;
    }
    return true;
}

// ---- 波动量行布局（规范全局 G 序重建：`g_index_glb` 升序 = 串行 `g_shifted` 行序）-------

struct WaveRowLayout {
    std::vector<std::int64_t> counts; // 逐 rank 本地球内行数
    std::size_t global_ng = 0U;
    std::vector<std::int32_t> local_glb;  // 本 rank 行序（本地升序）
    // root 侧（rank==0）的全局规范序重建；非 root 为空。
    std::vector<std::int32_t> global_glb;
    std::vector<std::size_t> global_rank;
    std::vector<std::size_t> global_local;
};

void gather_wave_rows(const CpuCalculationContext& context, std::size_t ik,
                      WaveRowLayout& layout) {
    const CommunicationDomain& comm = context.comm();
    const PlanewaveParallelMapping& map = context.map_wave(ik);
    const std::size_t ng_local = map.ngmax;
    layout.counts = gather_rank_element_counts(comm, static_cast<std::int64_t>(ng_local));
    layout.global_ng = 0U;
    for (const std::int64_t count : layout.counts) {
        if (count < 0) {
            reject("box act 的逐 rank 球内行数不能为负");
        }
        layout.global_ng += static_cast<std::size_t>(count);
    }
    layout.local_glb.assign(map.g_index_glb.begin(),
                            map.g_index_glb.begin() + static_cast<std::ptrdiff_t>(ng_local));
    const std::vector<std::int32_t> gathered =
        gather_to_root(comm, std::span<const std::int32_t>(layout.local_glb), layout.counts);
    if (comm.rank() != 0) {
        return;
    }
    struct RowEntry {
        std::int32_t glb;
        std::size_t rank;
        std::size_t local;
    };
    std::vector<RowEntry> entries;
    entries.reserve(layout.global_ng);
    std::size_t offset = 0U;
    for (std::size_t rank = 0; rank < layout.counts.size(); ++rank) {
        const std::size_t width = static_cast<std::size_t>(layout.counts[rank]);
        for (std::size_t local = 0; local < width; ++local) {
            entries.push_back(RowEntry{gathered[offset + local], rank, local});
        }
        offset += width;
    }
    std::sort(entries.begin(), entries.end(),
              [](const RowEntry& left, const RowEntry& right) { return left.glb < right.glb; });
    layout.global_glb.resize(entries.size());
    layout.global_rank.resize(entries.size());
    layout.global_local.resize(entries.size());
    for (std::size_t position = 0; position < entries.size(); ++position) {
        layout.global_glb[position] = entries[position].glb;
        layout.global_rank[position] = entries[position].rank;
        layout.global_local[position] = entries[position].local;
    }
}

// ---- batch 系数解码（`explicit_input_operand` 通用路径：P=1 二维 / P>1 rank 序分段整块）--

bool decode_batch(CpuCalculationContext& context, std::size_t ik, const FieldValue& value,
                  std::vector<std::int64_t>& counts, std::size_t& global_ng, std::size_t& nband,
                  std::vector<Complex>& local_coefficients, std::string& reason) {
    const CommunicationDomain& comm = context.comm();
    const std::size_t ng_local = local_wave_count(context, ik);
    counts = gather_rank_element_counts(comm, static_cast<std::int64_t>(ng_local));
    global_ng = 0U;
    for (const std::int64_t count : counts) {
        if (count < 0) {
            reject("box act 的逐 rank 球内行数不能为负");
        }
        global_ng += static_cast<std::size_t>(count);
    }
    const ArrayBlock& block = array_of(value, "box act coefficients");
    if (block.dtype_code != DTYPE_COMPLEX128) {
        reject("box act coefficients 的数组 dtype 须为 complex128");
    }
    if (block.data.size() % sizeof(Complex) != 0U) {
        reject("box act coefficients 的数组字节数与 complex128 不符");
    }
    const std::size_t declared = block.data.size() / sizeof(Complex);
    if (global_ng == 0U) {
        reason = "box act 的全局球内平面波数总和为 0（空球不支持）";
        return false;
    }
    if (declared % global_ng != 0U) {
        reason = "box act 的 coefficients 元素总数 " + std::to_string(declared) +
                 " 不是全局球长 " + std::to_string(global_ng) + " 的整数倍";
        return false;
    }
    nband = declared / global_ng;
    if (nband < 1U) {
        reason = "box act 的 coefficients 至少需要 1 条能带（nband >= 1）";
        return false;
    }
    const std::size_t local_elements = nband * ng_local;
    const std::uint64_t local_shape[2] = {static_cast<std::uint64_t>(nband),
                                          static_cast<std::uint64_t>(ng_local)};
    const std::optional<std::vector<std::uint8_t>> bytes = explicit_input_operand(
        context, block, DTYPE_COMPLEX128, std::span<const std::uint64_t>(local_shape, 2U),
        local_elements, "box act coefficients", reason);
    if (!bytes.has_value()) {
        return false;
    }
    local_coefficients.assign(local_elements, Complex{});
    if (local_elements != 0U) {
        std::memcpy(local_coefficients.data(), bytes->data(), local_elements * sizeof(Complex));
    }
    return true;
}

// ---- 回复编码（只有 rank0 编码 ARRAY；其余 rank 清空 reply）-----------------------------

FieldValue complex_array_field(std::initializer_list<std::uint64_t> shape,
                               std::span<const Complex> values) {
    ArrayBlock block;
    block.dtype_code = DTYPE_COMPLEX128;
    block.flags = ARRAY_FLAG_CONTIGUOUS;
    block.shape.assign(shape.begin(), shape.end());
    block.data.resize(values.size() * sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(block.data.data(), values.data(), block.data.size());
    }
    FieldValue field;
    field.kind = FieldKind::ARRAY;
    field.present = true;
    field.array = std::move(block);
    return field;
}

void send_array_reply(std::uint32_t request_op, std::uint64_t rows, std::uint64_t columns,
                      std::span<const Complex> values, std::uint32_t& reply_op,
                      std::vector<std::uint8_t>& reply_payload) {
    const FieldValue field = complex_array_field({rows, columns}, values);
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, 0, std::span<const FieldValue>(&field, 1), "");
}

void send_vector_reply(std::uint32_t request_op, std::span<const Complex> values,
                       std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const FieldValue field = complex_array_field({static_cast<std::uint64_t>(values.size())},
                                                 values);
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, 0, std::span<const FieldValue>(&field, 1), "");
}

//: 波动量行结果（本地 `(nband, ng_local)` 带主序，本地行序）→ 全局规范序 `(nband, ng_global)`
//: 的回复（gatherv 到 rank0 + 按 `g_index_glb` 升序归位；纯搬运/置换，零数值）。
void assemble_wave_reply(const CommunicationDomain& comm, std::uint32_t request_op,
                         std::size_t nband, std::span<const Complex> local_rows,
                         const WaveRowLayout& layout, std::uint32_t& reply_op,
                         std::vector<std::uint8_t>& reply_payload) {
    std::vector<std::int64_t> row_counts(layout.counts.size(), 0);
    std::vector<std::size_t> rank_start(layout.counts.size(), 0U);
    std::size_t prefix = 0U;
    for (std::size_t rank = 0; rank < layout.counts.size(); ++rank) {
        row_counts[rank] = static_cast<std::int64_t>(nband) * layout.counts[rank];
        rank_start[rank] = prefix;
        prefix += static_cast<std::size_t>(row_counts[rank]);
    }
    const std::vector<Complex> gathered = gather_to_root(comm, local_rows, row_counts);
    if (comm.rank() != 0) {
        reply_op = 0;
        reply_payload.clear();
        return;
    }
    const std::size_t global_ng = layout.global_ng;
    std::vector<Complex> global(nband * global_ng, Complex{});
    for (std::size_t position = 0; position < global_ng; ++position) {
        const std::size_t rank = layout.global_rank[position];
        const std::size_t local = layout.global_local[position];
        const std::size_t width = static_cast<std::size_t>(layout.counts[rank]);
        for (std::size_t band = 0; band < nband; ++band) {
            global[band * global_ng + position] =
                gathered[rank_start[rank] + band * width + local];
        }
    }
    send_array_reply(request_op, nband, global_ng, std::span<const Complex>(global), reply_op,
                     reply_payload);
}

// ---- 物种通道/KB 列映射（从驻留 pwproj 元数据 + species_index 推导；禁第二套 mapping 权威）--

struct SpeciesChannel {
    int angular = 0;
    std::size_t nrdl = 0U;
    std::size_t base = 0U;      // 该 l 组在物种列块内的起始列（= nat_κ·前缀通道列数）
    std::size_t first = 0U;     // 该 l 组首个 pwproj 通道号
};

struct SpeciesSlot {
    std::size_t column_begin = 0U;
    std::size_t column_rank = 0U;
    std::size_t atom_count = 0U;
    std::vector<SpeciesChannel> channels;
    std::vector<std::size_t> atoms;
};

struct SpeciesLayout {
    std::vector<SpeciesSlot> slots;
    std::vector<int> nonzero_channels; // 所有 l > 0（升序去重）
    std::size_t kb_rank = 0U;
};

std::size_t channel_nrdl(const SpeciesSlot& slot, int angular) noexcept {
    for (const SpeciesChannel& channel : slot.channels) {
        if (channel.angular == angular) {
            return channel.nrdl;
        }
    }
    return 0U;
}

//: 推导规则（镜像 KB 规范列序 = 物种 κ 块升序 → l 升序 → m=−l..+l → 原子全局升序 → ζ 升序；
//: 单一权威仍是 Python `AtomicRadialFlattenedMapping`，这里只从驻留表复算同一列序用于寻址）。
bool derive_species_layout(const CpuCalculationContext& context,
                           std::span<const std::int32_t> species_index, SpeciesLayout& layout,
                           std::string& reason) {
    const std::size_t natom = context.forces_natom();
    const std::size_t nspecies = context.forces_nspecies();
    if (species_index.size() != natom) {
        reason = "box act 的 species_index 长度须等于 natom（" + std::to_string(natom) + "）";
        return false;
    }
    for (std::size_t atom = 0; atom < natom; ++atom) {
        if (species_index[atom] < 0 || static_cast<std::size_t>(species_index[atom]) >= nspecies) {
            reason = "box act 的 species_index 取值越界（须落在 [0, nspecies)）";
            return false;
        }
        if (atom > 0U && species_index[atom] < species_index[atom - 1U]) {
            reason = "box act 的 species_index 须按物种号升序聚簇（allocate_forces 契约）";
            return false;
        }
    }
    if (context.kb_c_block_count() != nspecies) {
        reason = "KB 耦合块数须等于物种数（allocate_forces 之后）";
        return false;
    }
    const std::span<const std::size_t> offsets = context.species_column_offsets();
    const std::span<const std::size_t> block_offsets = context.kb_c_block_offsets();
    if (offsets.size() != nspecies + 1U || block_offsets.size() != nspecies + 1U) {
        reason = "KB 物种列偏移表长度须为 nspecies + 1";
        return false;
    }
    for (std::size_t kappa = 0; kappa <= nspecies; ++kappa) {
        if (offsets[kappa] != block_offsets[kappa]) {
            reason = "KB 耦合块列偏移与物种列偏移不一致（KB 块布局未按物种划定）";
            return false;
        }
    }
    if (offsets.back() != context.kb_rank()) {
        reason = "KB 物种列偏移末项须等于 kb_rank";
        return false;
    }
    layout.slots.assign(nspecies, SpeciesSlot{});
    layout.nonzero_channels.clear();
    layout.kb_rank = context.kb_rank();
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        SpeciesSlot& slot = layout.slots[kappa];
        slot.column_begin = offsets[kappa];
        slot.column_rank = offsets[kappa + 1U] - offsets[kappa];
        for (std::size_t atom = 0; atom < natom; ++atom) {
            if (static_cast<std::size_t>(species_index[atom]) == kappa) {
                slot.atoms.push_back(atom);
            }
        }
        const std::span<const int> momenta = context.pwproj_angular_momenta(kappa);
        const std::span<const int> radial_indices = context.pwproj_radial_indices(kappa);
        if (momenta.empty() || momenta.size() != radial_indices.size()) {
            reason = "物种 " + std::to_string(kappa) +
                     " 的 pwproj 通道元数据为空/长度不符（先 init_pwproj_tables）";
            return false;
        }
        std::size_t per_atom = 0U;
        std::size_t index = 0U;
        std::size_t first = 0U;
        std::vector<SpeciesChannel> groups;
        while (index < momenta.size()) {
            const int angular = momenta[index];
            if (angular < 0) {
                reason = "物种 " + std::to_string(kappa) + " 的 pwproj 通道 l 为负";
                return false;
            }
            if (!groups.empty() && angular <= groups.back().angular) {
                reason = "物种 " + std::to_string(kappa) + " 的 pwproj 通道 l 须严格升序";
                return false;
            }
            std::size_t width = 0U;
            while (index + width < momenta.size() && momenta[index + width] == angular) {
                if (radial_indices[index + width] != static_cast<int>(width)) {
                    reason = "物种 " + std::to_string(kappa) +
                             " 的 pwproj 通道 ζ 须按 l 组升序 0..nrdl-1";
                    return false;
                }
                ++width;
            }
            const std::size_t span_columns =
                width * (2U * static_cast<std::size_t>(angular) + 1U);
            groups.push_back(SpeciesChannel{angular, width, per_atom, first});
            per_atom += span_columns;
            first += width;
            index += width;
        }
        if (per_atom == 0U || slot.column_rank % per_atom != 0U) {
            reason = "物种 " + std::to_string(kappa) + " 的 KB 列块长 " +
                     std::to_string(slot.column_rank) + " 不是每原子列数 " +
                     std::to_string(per_atom) + " 的整数倍";
            return false;
        }
        slot.atom_count = slot.column_rank / per_atom;
        if (slot.atom_count != slot.atoms.size()) {
            reason = "物种 " + std::to_string(kappa) + " 的 KB 列块原子数 " +
                     std::to_string(slot.atom_count) + " 与 species_index 计数 " +
                     std::to_string(slot.atoms.size()) + " 不符";
            return false;
        }
        for (SpeciesChannel& group : groups) {
            group.base *= slot.atom_count; // 每原子列数 → 该组列块起点
            if (group.angular > 0) {
                layout.nonzero_channels.push_back(group.angular);
            }
        }
        slot.channels = std::move(groups);
    }
    std::sort(layout.nonzero_channels.begin(), layout.nonzero_channels.end());
    layout.nonzero_channels.erase(
        std::unique(layout.nonzero_channels.begin(), layout.nonzero_channels.end()),
        layout.nonzero_channels.end());
    return true;
}

// ---- 盒点求积（`integrate_boxes` 盒划分并行；W4 样条/球谐/既有核复用）-------------------

struct BoxPointData {
    std::vector<double> points;  // 3·npoint（全局点序 = 盒升序 → 盒内点序）
    std::vector<double> radii;   // npoint（到最近镜像原子中心距离）
    std::vector<double> unit;    // 3·npoint（单位方向；零向量 → 0）
};

struct BoxWeights {
    std::vector<std::span<const double>> by_box; // 每盒权重切片（驻留表子视图）
};

struct SplineFamily {
    std::vector<std::optional<CubicSpline1D>> by_species;
};

struct ProjectionTable {
    int angular = 0;
    std::size_t columns = 0U;
    std::vector<std::size_t> box_prefix; // 长 box_count + 1（每盒投影行数前缀和）
    std::vector<Complex> values;         // (nband, columns) 带主序
};

//: 物种 κ 的向量值径向样条（`r·f(r)` 表按节点 r 除回 `f(r)` 后 NOT_A_KNOT 插值；镜像
//: Python `atom_box._species_splines`，禁第二套样条）。
CubicSpline1D build_species_spline(CpuCalculationContext& context, std::size_t kappa) {
    const std::span<double> nodes_span = context.pwproj_grid_radius(kappa);
    const std::span<const double> radial = context.pwproj_radial(kappa);
    const std::size_t channels = context.pwproj_channel_count(kappa);
    const std::size_t node_count = nodes_span.size();
    if (channels == 0U || node_count < 4U || radial.size() != channels * node_count) {
        reject("物种 " + std::to_string(kappa) +
               " 的 pwproj 径向表不可用（径向节点数 < 4 或通道/长度不符）");
    }
    std::vector<std::vector<double>> channel_values(channels,
                                                     std::vector<double>(node_count));
    const bool zero_first_node = nodes_span.front() == 0.0;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        if (!zero_first_node) {
            for (std::size_t node = 0; node < node_count; ++node) {
                channel_values[channel][node] =
                    radial[channel * node_count + node] / nodes_span[node];
            }
            continue;
        }
        // 首点 r[0]=0（ONCV/PseudoDojo UPF 合法网格）：表存 f(r)=r·β(r)、f(0)=0，直接 f/r 是
        // 0/0 → NaN 并污染整条样条。l'Hôpital：β(0)=lim f(r)/r=lim (f(r)−f(0))/r=f'(0)
        // （l≥1 时 f~r^{l+1} ⇒ f'(0)=0）。首点取 f 表三次样条（同节点/同 NOT_A_KNOT）的导数；
        // 复用 CubicSpline1D 端点线性外推语义（x<首节点：f(x)=f(0)+f'(0)·x），x=−1 得
        // f'(0)=f(0)−f(−1)。双轨同口径，Python 镜像见
        // python/adm/scf/atom_box.py::_species_splines（禁第二套极限逻辑）。
        const std::span<const double> table_channel(radial.data() + channel * node_count,
                                                    node_count);
        const CubicSpline1D table_spline(nodes_span, table_channel, SplineBoundary::NOT_A_KNOT);
        channel_values[channel][0] = table_channel[0] - table_spline.evaluate(-1.0);
        for (std::size_t node = 1; node < node_count; ++node) {
            channel_values[channel][node] =
                radial[channel * node_count + node] / nodes_span[node];
        }
    }
    std::vector<std::span<const double>> spans;
    spans.reserve(channels);
    for (const std::vector<double>& values : channel_values) {
        spans.emplace_back(values);
    }
    return CubicSpline1D::vector_valued(nodes_span, spans, SplineBoundary::NOT_A_KNOT);
}

//: 每盒 β·Y 行 + `integrate_boxes`（W1 核）→ 逐 l 投影表（列序 = 盒升序 → 盒内 (ζ, m) 升序）。
bool compute_projections(CpuCalculationContext& context, const SpeciesLayout& layout,
                         std::span<const std::int32_t> species_index, std::size_t nband,
                         std::span<const std::size_t> box_point_start,
                         std::span<const std::size_t> box_point_count,
                         const BoxPointData& point_data, const BoxWeights& weights,
                         std::span<const Complex> psi_box, std::vector<ProjectionTable>& tables,
                         std::string& reason) {
    const CommunicationDomain& comm = context.comm();
    const std::size_t box_count = context.boxes_count();
    const std::size_t npoint = point_data.points.size() / 3U;
    (void)reason;
    SplineFamily splines;
    splines.by_species.resize(layout.slots.size());
    for (std::size_t kappa = 0; kappa < layout.slots.size(); ++kappa) {
        if (!layout.slots[kappa].atoms.empty()) {
            splines.by_species[kappa] = build_species_spline(context, kappa);
        }
    }
    tables.clear();
    tables.reserve(layout.nonzero_channels.size());
    for (const int angular : layout.nonzero_channels) {
        ProjectionTable table;
        table.angular = angular;
        table.box_prefix.assign(box_count + 1U, 0U);
        const std::size_t width = 2U * static_cast<std::size_t>(angular) + 1U;
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(species_index[box]);
            const std::size_t nrdl = channel_nrdl(layout.slots[kappa], angular);
            table.box_prefix[box + 1U] = table.box_prefix[box] + nrdl * width;
        }
        table.columns = table.box_prefix[box_count];
        // 逐盒求值 β·Y 行（`calc_spherical_harmonic` 既有核 + 既有样条）。
        std::vector<std::size_t> row_start(table.columns, 0U);
        std::size_t total_values = 0U;
        std::vector<std::size_t> box_rows(box_count, 0U);
        for (std::size_t box = 0; box < box_count; ++box) {
            box_rows[box] = table.box_prefix[box + 1U] - table.box_prefix[box];
            const std::size_t point_count = box_point_count[box];
            for (std::size_t entry = 0; entry < box_rows[box]; ++entry) {
                row_start[table.box_prefix[box] + entry] = total_values;
                total_values += point_count;
            }
        }
        std::vector<Complex> f_values(total_values, Complex{});
        std::vector<double> harmonic(0);
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t rows = box_rows[box];
            const std::size_t point_count = box_point_count[box];
            if (rows == 0U || point_count == 0U) {
                continue;
            }
            const std::size_t kappa = static_cast<std::size_t>(species_index[box]);
            const SpeciesSlot& slot = layout.slots[kappa];
            const std::size_t channels = context.pwproj_channel_count(kappa);
            const std::size_t first_point = box_point_start[box];
            const std::span<const double> radii(
                point_data.radii.data() + first_point, point_count);
            std::vector<std::vector<double>> beta(channels, std::vector<double>(point_count));
            std::vector<std::span<double>> beta_spans;
            beta_spans.reserve(channels);
            for (std::vector<double>& values : beta) {
                beta_spans.emplace_back(values);
            }
            splines.by_species[kappa]->evaluate_vector_batch(radii, beta_spans);
            const std::span<const double> unit(point_data.unit.data() + 3U * first_point,
                                               3U * point_count);
            harmonic.assign(point_count, 0.0);
            std::size_t local_row = 0U;
            for (const SpeciesChannel& group : slot.channels) {
                if (group.angular != angular) {
                    continue;
                }
                for (std::size_t radial = 0; radial < group.nrdl; ++radial) {
                    const std::vector<double>& channel = beta[group.first + radial];
                    for (int magnetic = -angular; magnetic <= angular; ++magnetic) {
                        calc_spherical_harmonic(angular, magnetic, unit,
                                                std::span<double>(harmonic));
                        const std::size_t row = table.box_prefix[box] + local_row;
                        Complex* target = f_values.data() + row_start[row];
                        for (std::size_t point = 0; point < point_count; ++point) {
                            target[point] = Complex(channel[point] * harmonic[point], 0.0);
                        }
                        ++local_row;
                    }
                }
            }
        }
        // 逐能带调用 W1 `integrate_boxes`（伪盒 = 每 (盒, 通道行) 一项；共轭第一参数）。
        const BoxQuadrature quadrature(comm);
        table.values.assign(nband * table.columns, Complex{});
        std::vector<Complex> results(table.columns, Complex{});
        for (std::size_t band = 0; band < nband; ++band) {
            std::vector<BoxQuadratureView<Complex>> views;
            views.reserve(table.columns);
            for (std::size_t box = 0; box < box_count; ++box) {
                const std::size_t point_count = box_point_count[box];
                const std::size_t first_point = box_point_start[box];
                const std::span<const double> points(
                    point_data.points.data() + 3U * first_point, 3U * point_count);
                const std::span<const Complex> psi(
                    psi_box.data() + band * npoint + first_point, point_count);
                for (std::size_t entry = 0; entry < box_rows[box]; ++entry) {
                    const std::size_t row = table.box_prefix[box] + entry;
                    const std::span<const Complex> values(f_values.data() + row_start[row],
                                                          point_count);
                    views.push_back(BoxQuadratureView<Complex>{points, weights.by_box[box],
                                                               values, psi});
                }
            }
            std::fill(results.begin(), results.end(), Complex{});
            integrate_boxes(quadrature, std::span<const BoxQuadratureView<Complex>>(views),
                            std::span<Complex>(results));
            for (std::size_t entry = 0; entry < table.columns; ++entry) {
                table.values[band * table.columns + entry] = results[entry];
            }
        }
        tables.push_back(std::move(table));
    }
    return true;
}

// ---- KB 列解码 + becp 组装 + `hpsi_kb` 直调（注入缝）-----------------------------------

struct KbColumn {
    std::size_t kappa = 0U;
    std::size_t atom = 0U;
    std::size_t radial = 0U;
    int angular = 0;
    int magnetic = 0;
};

struct ColumnSlot {
    bool zero_angular = false; // 该列 l == 0（倒空间 P†ψ 通道）
    std::size_t slot = 0U;     // l == 0 列在零角动量列表里的序号
    std::size_t table = 0U;    // l > 0 列对应的投影表下标
    std::size_t offset = 0U;   // 该列在投影表里的列号
};

std::vector<KbColumn> decode_kb_columns(const SpeciesLayout& layout) {
    std::vector<KbColumn> columns(layout.kb_rank);
    for (std::size_t entry = 0; entry < layout.kb_rank; ++entry) {
        std::size_t kappa = 0U;
        while (kappa < layout.slots.size() &&
               !(entry >= layout.slots[kappa].column_begin &&
                 entry < layout.slots[kappa].column_begin + layout.slots[kappa].column_rank)) {
            ++kappa;
        }
        if (kappa >= layout.slots.size()) {
            reject("KB 列号落在物种列块之外（内部不变式）");
        }
        const SpeciesSlot& slot = layout.slots[kappa];
        std::size_t index = entry - slot.column_begin;
        const SpeciesChannel* group = nullptr;
        for (const SpeciesChannel& channel : slot.channels) {
            const std::size_t span_columns =
                slot.atom_count * channel.nrdl *
                (2U * static_cast<std::size_t>(channel.angular) + 1U);
            if (index < channel.base + span_columns) {
                group = &channel;
                break;
            }
        }
        if (group == nullptr || slot.atom_count == 0U || group->nrdl == 0U) {
            reject("KB 列号未落在任何非空 l 通道块（内部不变式）");
        }
        index -= group->base;
        KbColumn& column = columns[entry];
        column.kappa = kappa;
        column.radial = index % group->nrdl;
        const std::size_t rest = index / group->nrdl;
        const std::size_t atom_local = rest % slot.atom_count;
        const std::size_t magnetic_offset = rest / slot.atom_count;
        column.angular = group->angular;
        column.magnetic = static_cast<int>(magnetic_offset) - group->angular;
        column.atom = slot.atoms[atom_local];
    }
    return columns;
}

//: 无 l>0 通道（或无投影子）：`hpsi_kb` 默认路径（内部算 `becp = P†ψ`，与客户端参考
//: `becp_input=None` 分支逐式同口径；零秩/零带退化 = 全 0 输出）。
void run_kb_default(CpuCalculationContext& context, std::size_t ik, std::size_t nband,
                         std::span<const Complex> local_coefficients,
                         std::span<Complex> result_local) {
    std::fill(result_local.begin(), result_local.end(), Complex{});
    if (nband == 0U || context.kb_rank() == 0U) {
        return;
    }
    std::span<Complex> overlap(context.kb_overlap().data(), context.kb_overlap().size());
    std::span<Complex> projected(context.kb_projected().data(), context.kb_projected().size());
    const std::span<const Complex> projectors = context.kb_p(ik);
    const std::span<const std::span<const double>> blocks = context.kb_c_block_views();
    const std::span<const std::size_t> block_offsets = context.kb_c_block_offsets();
    hpsi_kb(context.comm(), local_coefficients, nband, projectors, context.kb_rank(), blocks,
            block_offsets, context.volume(), result_local, overlap, projected);
}

//: 小盒投影 + l=0 倒空间列 → 完整 becp（nband, kb_rank）后经 `hpsi_kb` 的 `becp_input` 注入缝
//: 消费（`C·becp` 与 `P·x/Ω` 一字不改；`1/Ω` 只在那里乘一次）。
void run_kb_mixed(CpuCalculationContext& context, std::size_t ik, std::size_t nband,
                 std::span<const Complex> local_coefficients, const SpeciesLayout& layout,
                 const std::vector<KbColumn>& columns,
                 const std::vector<ProjectionTable>& tables, std::span<Complex> result_local) {
    const CommunicationDomain& comm = context.comm();
    const std::size_t kb_rank = context.kb_rank();
    if (kb_rank == 0U) {
        std::fill(result_local.begin(), result_local.end(), Complex{});
        return;
    }
    std::vector<std::size_t> zero_columns;
    for (std::size_t entry = 0; entry < kb_rank; ++entry) {
        if (columns[entry].angular == 0) {
            zero_columns.push_back(entry);
        }
    }
    const std::size_t zero_count = zero_columns.size();
    std::vector<Complex> global_folds(nband * zero_count, Complex{});
    if (zero_count != 0U) {
        const std::size_t ng_local = local_wave_count(context, ik);
        const std::span<const Complex> projectors = context.kb_p(ik);
        std::vector<Complex> local_folds(nband * zero_count, Complex{});
        for (std::size_t band = 0; band < nband; ++band) {
            const Complex* coefficient = local_coefficients.data() + band * ng_local;
            Complex* target = local_folds.data() + band * zero_count;
            for (std::size_t ig = 0; ig < ng_local; ++ig) {
                const Complex value = coefficient[ig];
                const Complex* row = projectors.data() + ig * kb_rank;
                for (std::size_t slot = 0; slot < zero_count; ++slot) {
                    target[slot] += std::conj(row[zero_columns[slot]]) * value;
                }
            }
        }
        allreduce(comm, local_folds.data(), global_folds.data(), nband * zero_count);
    }
    std::vector<ColumnSlot> slots(kb_rank);
    std::size_t zero_slot = 0U;
    for (std::size_t entry = 0; entry < kb_rank; ++entry) {
        const KbColumn& column = columns[entry];
        ColumnSlot& slot = slots[entry];
        if (column.angular == 0) {
            slot.zero_angular = true;
            slot.slot = zero_slot;
            ++zero_slot;
            continue;
        }
        std::size_t table_index = 0U;
        while (table_index < tables.size() && tables[table_index].angular != column.angular) {
            ++table_index;
        }
        if (table_index >= tables.size()) {
            reject("KB 列指向缺失的 l 投影表（内部不变式）");
        }
        const ProjectionTable& table = tables[table_index];
        if (column.atom >= table.box_prefix.size() - 1U) {
            reject("KB 列原子号超出盒子数（内部不变式）");
        }
        const std::size_t column_offset =
            table.box_prefix[column.atom] +
            column.radial * (2U * static_cast<std::size_t>(column.angular) + 1U) +
            static_cast<std::size_t>(column.magnetic + column.angular);
        if (column_offset >= table.columns) {
            reject("KB 列在投影表中的列号越界（内部不变式）");
        }
        slot.zero_angular = false;
        slot.table = table_index;
        slot.offset = column_offset;
        (void)layout;
    }
    std::vector<Complex> becp(nband * kb_rank, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        for (std::size_t entry = 0; entry < kb_rank; ++entry) {
            const ColumnSlot& slot = slots[entry];
            becp[band * kb_rank + entry] =
                slot.zero_angular
                    ? global_folds[band * zero_count + slot.slot]
                    : tables[slot.table].values[band * tables[slot.table].columns + slot.offset];
        }
    }
    std::span<Complex> overlap(context.kb_overlap().data(), context.kb_overlap().size());
    std::span<Complex> projected(context.kb_projected().data(), context.kb_projected().size());
    const std::span<const Complex> projectors = context.kb_p(ik);
    const std::span<const std::span<const double>> blocks = context.kb_c_block_views();
    const std::span<const std::size_t> block_offsets = context.kb_c_block_offsets();
    hpsi_kb(comm, local_coefficients, nband, projectors, kb_rank, blocks, block_offsets,
            context.volume(), result_local, overlap, projected,
            std::span<const Complex>(becp));
}

// ---- 阶段 A 公共守卫/字段解码 -----------------------------------------------------------

bool stage_a_rejected(const CpuCalculationContext& context, std::uint64_t ik,
                      std::uint32_t request_op, std::uint32_t& reply_op,
                      std::vector<std::uint8_t>& reply_payload) {
    const char* const name = request_op == OP_BOX_VLOC_SR
                                 ? "BOX_VLOC_SR"
                                 : (request_op == OP_BOX_VLOC_LR
                                        ? "BOX_VLOC_LR"
                                        : (request_op == OP_BOX_KB_UNIFORM ? "BOX_KB_UNIFORM"
                                                                           : "BOX_KB_SPHERICAL"));
    if (context.nk() != 1U || ik != 0U) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      std::string(name) + " 限 Γ 点（nk=1, ik=0；阶段 A 小盒边界）", reply_op,
                      reply_payload);
        return true;
    }
    if (!orthogonal_lattice(context)) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      std::string(name) + " 限正交胞（阶段 A 小盒边界）", reply_op, reply_payload);
        return true;
    }
    return false;
}

bool decode_species_index(const FieldValue& value, std::size_t natom,
                          std::vector<std::int32_t>& species_index, std::string& reason) {
    const ArrayBlock& block = array_of(value, "box act species_index");
    if (block.dtype_code != DTYPE_INT32) {
        reject("box act species_index 的数组 dtype 须为 int32");
    }
    if (block.data.size() % sizeof(std::int32_t) != 0U) {
        reject("box act species_index 的数组字节数与 int32 不符");
    }
    const std::size_t count = block.data.size() / sizeof(std::int32_t);
    if (count != natom) {
        reason = "box act 的 species_index 长度须等于 natom（" + std::to_string(natom) + "）";
        return false;
    }
    species_index.assign(count, 0);
    if (count != 0U) {
        std::memcpy(species_index.data(), block.data.data(), count * sizeof(std::int32_t));
    }
    return true;
}

std::size_t box_point_count(const CpuCalculationContext& context) noexcept {
    const std::span<const std::size_t> box_offsets = context.box_offsets();
    return box_offsets.empty() ? 0U : box_offsets.back();
}

//: 单箱立方几何的格距（正交胞）：`lengths / ngrid`（镜像 `atom_box._session_grid`）。
void grid_spacing(const CpuCalculationContext& context, double spacing[3], double lengths[3],
                  std::size_t shape[3]) noexcept {
    const std::span<const double> cell = context.lattice();
    lengths[0] = cell[0];
    lengths[1] = cell[4];
    lengths[2] = cell[8];
    shape[0] = context.ngrid_x();
    shape[1] = context.ngrid_y();
    shape[2] = context.ngrid_z();
    for (std::size_t component = 0; component < 3U; ++component) {
        spacing[component] =
            lengths[component] / static_cast<double>(shape[component]);
    }
}

//: 最小镜像位移：`shift = floor((coord − center)/L + 0.5)`（与 Python `_box_displacements`
//: 的「最近周期镜像」逐式同口径；半格并列按该取整确定性取舍）。
bool uniform_box_points(CpuCalculationContext& context, BoxPointData& points,
                        std::string& reason) {
    const CommunicationDomain& comm = context.comm();
    const std::size_t box_count = context.boxes_count();
    const std::size_t natom = context.forces_natom();
    if (box_count != natom) {
        reason = "盒数须等于原子数（每原子一盒的几何契约）";
        return false;
    }
    const std::span<const std::size_t> box_offsets = context.box_offsets();
    const std::span<const double> grid_indices = context.box_grid_indices();
    const std::span<const double> positions = context.positions();
    double spacing[3] = {0.0, 0.0, 0.0};
    double lengths[3] = {0.0, 0.0, 0.0};
    std::size_t shape[3] = {0U, 0U, 0U};
    grid_spacing(context, spacing, lengths, shape);
    const std::size_t npoint = box_offsets.back();
    points.points.assign(3U * npoint, 0.0);
    points.radii.assign(npoint, 0.0);
    points.unit.assign(3U * npoint, 0.0);
    for (std::size_t box = 0; box < box_count; ++box) {
        const double center[3] = {positions[3U * box], positions[3U * box + 1U],
                                  positions[3U * box + 2U]};
        for (std::size_t point = box_offsets[box]; point < box_offsets[box + 1U]; ++point) {
            const std::int64_t flat = static_cast<std::int64_t>(std::llround(grid_indices[point]));
            if (flat < 0) {
                reason = "盒格点下标为负（几何非法）";
                return false;
            }
            const std::size_t index = static_cast<std::size_t>(flat);
            const std::size_t index_x = index / (shape[1] * shape[2]);
            const std::size_t index_y = (index / shape[2]) % shape[1];
            const std::size_t index_z = index % shape[2];
            const double coord[3] = {static_cast<double>(index_x) * spacing[0],
                                     static_cast<double>(index_y) * spacing[1],
                                     static_cast<double>(index_z) * spacing[2]};
            double delta[3] = {0.0, 0.0, 0.0};
            for (std::size_t component = 0; component < 3U; ++component) {
                const double ratio = (coord[component] - center[component]) / lengths[component];
                const double shift = std::floor(ratio + SHIFT_ROUND_HALF);
                delta[component] = coord[component] - (center[component] + shift * lengths[component]);
                points.points[3U * point + component] = coord[component];
            }
            const double radius = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] +
                                            delta[2] * delta[2]);
            points.radii[point] = radius;
            if (radius > 0.0) {
                for (std::size_t component = 0; component < 3U; ++component) {
                    points.unit[3U * point + component] = delta[component] / radius;
                }
            }
        }
    }
    (void)comm;
    return true;
}

//: 球格点逐盒权重/点数据（需要物种映射：species_index 已在调用方解出）。点 = 相对偏移 + 原子
//: 中心；半径/方向取**相对偏移**（镜像 `hpsi_kb_spherical` 的 `atom_offsets` / `atom_points` /
//: `_unit_vectors`）。
void fill_spherical_points(CpuCalculationContext& context,
                           std::span<const std::int32_t> species_index,
                           std::size_t points_per_species, BoxPointData& points,
                           BoxWeights& weights) {
    const std::size_t box_count = context.boxes_count();
    const std::span<double> spherical_points = context.box_spherical_points();
    const std::span<double> spherical_weights = context.box_spherical_weights();
    const std::span<const double> positions = context.positions();
    const std::size_t npoint = box_count * points_per_species;
    points.points.assign(3U * npoint, 0.0);
    points.radii.assign(npoint, 0.0);
    points.unit.assign(3U * npoint, 0.0);
    weights.by_box.assign(box_count, std::span<const double>());
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::size_t kappa = static_cast<std::size_t>(species_index[box]);
        const double center[3] = {positions[3U * box], positions[3U * box + 1U],
                                  positions[3U * box + 2U]};
        const std::size_t base_point = box * points_per_species;
        const std::size_t sphere_base = kappa * points_per_species;
        weights.by_box[box] = std::span<const double>(spherical_weights.data() + sphere_base,
                                                       points_per_species);
        for (std::size_t local = 0; local < points_per_species; ++local) {
            const double offset[3] = {spherical_points[3U * (sphere_base + local)],
                                      spherical_points[3U * (sphere_base + local) + 1U],
                                      spherical_points[3U * (sphere_base + local) + 2U]};
            const double radius =
                std::sqrt(offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]);
            const std::size_t point = base_point + local;
            points.radii[point] = radius;
            for (std::size_t component = 0; component < 3U; ++component) {
                points.points[3U * point + component] = offset[component] + center[component];
                if (radius > 0.0) {
                    points.unit[3U * point + component] = offset[component] / radius;
                }
            }
        }
    }
}

// ---- 0x0214 BOX_VLOC_SR ---------------------------------------------------------------

void dispatch_box_vloc_sr(CpuCalculationContext& context, std::span<const FieldValue> fields,
                          std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_VLOC_SR"), "BOX_VLOC_SR ik");
    if (!context.setup_done() || !context.potential_ready() || !context.boxes_ready() ||
        !context.box_plan_ready()) {
        answer_status(OP_BOX_VLOC_SR, HOT_STATUS_NOT_READY,
                      "BOX_VLOC_SR 须在 SETUP + PREPARE_POTENTIAL + PREPARE_BOXES（含小盒通信"
                      "计划两场 PUSH）之后",
                      reply_op, reply_payload);
        return;
    }
    if (stage_a_rejected(context, ik, OP_BOX_VLOC_SR, reply_op, reply_payload)) {
        return;
    }
    BoxCommunicationPlan plan;
    std::string reason;
    if (!load_box_plan(context, plan, reason)) {
        answer_status(OP_BOX_VLOC_SR, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const CommunicationDomain& comm = context.comm();
    const std::size_t index_k = static_cast<std::size_t>(ik);
    const std::size_t ng_local = local_wave_count(context, index_k);
    std::vector<std::int64_t> counts;
    std::size_t global_ng = 0U;
    std::size_t nband = 0U;
    std::vector<Complex> local_coefficients;
    if (!decode_batch(context, index_k, fields[1], counts, global_ng, nband, local_coefficients,
                      reason)) {
        answer_status(OP_BOX_VLOC_SR, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    WaveRowLayout layout;
    gather_wave_rows(context, index_k, layout);
    const std::size_t grid_x = context.ngrid_x();
    const std::size_t grid_y = context.ngrid_y();
    const std::size_t grid_z = context.ngrid_z();
    const std::size_t slab_len = context.nplane_local() * grid_x * grid_y;
    const std::span<const std::size_t> box_offsets = context.box_offsets();
    const std::size_t box_count = context.boxes_count();
    const std::size_t npoint = box_point_count(context);
    // ① 局域势 V_loc(G) → 实空间 slab（既有 density 布局 g→grid）→ 交换到全部盒点。
    std::vector<Complex> slab_vloc(slab_len, Complex{});
    const std::span<const Complex> vloc_local = context.vloc_g();
    context_g_to_grid(context, vloc_local, std::span<Complex>(slab_vloc));
    std::vector<Complex> box_vloc(npoint, Complex{});
    exchange_slab_to_box(comm, context.partition_density(), plan,
                         std::span<const Complex>(slab_vloc), std::span<Complex>(box_vloc),
                         box_offsets);
    // ② ψ 在盒格点：逐带既有 wave 布局 g→grid → 交换到全部盒点。
    std::vector<Complex> psi_box(nband * npoint, Complex{});
    std::vector<Complex> u_slab(slab_len, Complex{});
    std::vector<Complex> box_band(npoint, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        const std::span<const Complex> coefficient(local_coefficients.data() + band * ng_local,
                                                   ng_local);
        fft_g_to_grid(comm, context.partition_wave(), context.map_wave(index_k), grid_x, grid_y, grid_z,
                      context.stick_columns_wave(), coefficient, std::span<Complex>(u_slab),
                      context.slab_work(), context.stick_work_wave(), context.send_buf(),
                      context.recv_buf(), context.plans_wave());
        exchange_slab_to_box(comm, context.partition_density(), plan,
                             std::span<const Complex>(u_slab), std::span<Complex>(box_band),
                             box_offsets);
        std::copy(box_band.begin(), box_band.end(), psi_box.begin() + band * npoint);
    }
    // ③ 盒划分并行（W1 模式）：盒按 rank 连续均衡分派 → 逐盒算 `(V_loc·mask)·ψ` → allreduce
    //    结果（每点恰由唯一 owner 盒贡献，其余 rank 加 0 ⇒ 逐位与 rank 数无关）。
    std::vector<Complex> contribution(nband * npoint, Complex{});
    std::size_t box_start = 0U;
    std::size_t box_stop = 0U;
    owned_range(box_count, static_cast<std::size_t>(comm.rank()),
                static_cast<std::size_t>(comm.size()), box_start, box_stop);
    const std::span<const double> mask = context.box_mask();
    for (std::size_t box = box_start; box < box_stop; ++box) {
        for (std::size_t point = box_offsets[box]; point < box_offsets[box + 1U]; ++point) {
            const double weight = box_vloc[point].real() * mask[point];
            const Complex scaled(weight, 0.0);
            for (std::size_t band = 0; band < nband; ++band) {
                contribution[band * npoint + point] = scaled * psi_box[band * npoint + point];
            }
        }
    }
    std::vector<Complex> reduced(nband * npoint, Complex{});
    allreduce(comm, contribution.data(), reduced.data(), nband * npoint);
    // ④ 逐带：盒点贡献 → density slab（既有 exchange 累加语义）→ 既有 wave 布局 grid→g
    //    （直接给本 rank 球内行；盒外为 0）。
    std::vector<Complex> local_rows(nband * ng_local, Complex{});
    std::vector<Complex> slab_field(slab_len, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        std::fill(slab_field.begin(), slab_field.end(), Complex{});
        exchange_box_to_slab(comm, context.partition_density(), plan,
                             std::span<const Complex>(reduced.data() + band * npoint, npoint),
                             box_offsets, std::span<Complex>(slab_field));
        fft_grid_to_g(comm, context.partition_wave(), context.map_wave(index_k), grid_x, grid_y, grid_z,
                      context.stick_columns_wave(), std::span<const Complex>(slab_field),
                      std::span<Complex>(local_rows.data() + band * ng_local, ng_local),
                      context.slab_work(), context.stick_work_wave(), context.send_buf(),
                      context.recv_buf(), context.plans_wave());
    }
    assemble_wave_reply(comm, OP_BOX_VLOC_SR, nband, std::span<const Complex>(local_rows), layout,
                        reply_op, reply_payload);
    (void)global_ng;
}

// ---- 0x0215 BOX_VLOC_LR ---------------------------------------------------------------

void dispatch_box_vloc_lr(CpuCalculationContext& context, std::span<const FieldValue> fields,
                          std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_VLOC_LR"), "BOX_VLOC_LR ik");
    if (!context.setup_done() || !context.potential_ready() || !context.boxes_ready() ||
        !context.box_plan_ready()) {
        answer_status(OP_BOX_VLOC_LR, HOT_STATUS_NOT_READY,
                      "BOX_VLOC_LR 须在 SETUP + PREPARE_POTENTIAL + PREPARE_BOXES（含小盒通信"
                      "计划两场 PUSH）之后",
                      reply_op, reply_payload);
        return;
    }
    if (stage_a_rejected(context, ik, OP_BOX_VLOC_LR, reply_op, reply_payload)) {
        return;
    }
    BoxCommunicationPlan plan;
    std::string reason;
    if (!load_box_plan(context, plan, reason)) {
        answer_status(OP_BOX_VLOC_LR, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const CommunicationDomain& comm = context.comm();
    const std::size_t grid_x = context.ngrid_x();
    const std::size_t grid_y = context.ngrid_y();
    const std::size_t grid_z = context.ngrid_z();
    const std::size_t slab_len = context.nplane_local() * grid_x * grid_y;
    const std::span<const std::size_t> box_offsets = context.box_offsets();
    const std::size_t npoint = box_point_count(context);
    // ① V_loc(G) → 实空间 slab → 盒点（取实部）。
    std::vector<Complex> slab_vloc(slab_len, Complex{});
    const std::span<const Complex> vloc_local = context.vloc_g();
    context_g_to_grid(context, vloc_local, std::span<Complex>(slab_vloc));
    std::vector<Complex> box_vloc(npoint, Complex{});
    exchange_slab_to_box(comm, context.partition_density(), plan,
                         std::span<const Complex>(slab_vloc), std::span<Complex>(box_vloc),
                         box_offsets);
    // ② 短程部分盒点值 `V_loc(r)·m(r)`（盒子顺序累加语义由 exchange_box_to_slab 的全局点序
    //    累加给出，与 Python `short_grid[indices] += vloc_real*mask` 同序）。
    const std::span<const double> mask = context.box_mask();
    std::vector<Complex> short_box(npoint, Complex{});
    for (std::size_t point = 0; point < npoint; ++point) {
        short_box[point] = Complex(box_vloc[point].real() * mask[point], 0.0);
    }
    std::vector<Complex> slab_short(slab_len, Complex{});
    exchange_box_to_slab(comm, context.partition_density(), plan,
                         std::span<const Complex>(short_box), box_offsets,
                         std::span<Complex>(slab_short));
    // ③ 短程回倒空间（density 布局）→ `V_lr(G) = V_loc(G) − FFT[V_loc·m]`。
    const std::size_t ng_density = context.ng_local_density();
    std::vector<Complex> short_g(ng_density, Complex{});
    context_grid_to_g(context, std::span<const Complex>(slab_short),
                      std::span<Complex>(short_g));
    std::vector<Complex> local_result(ng_density, Complex{});
    for (std::size_t row = 0; row < ng_density; ++row) {
        local_result[row] = vloc_local[row] - short_g[row];
    }
    // ④ 密度行收集到 rank0：按 density `g_index_glb`（= C-order 展平网格下标）归位成 npt 向量。
    const PlanewaveParallelMapping& map = context.map_density();
    if (map.ngmax != ng_density ||
        map.g_index_glb.size() != ng_density) {
        reject("BOX_VLOC_LR 的密度映射行数与驻留密度行数不符（内部不变式）");
    }
    const std::size_t npt = grid_x * grid_y * grid_z;
    for (std::size_t row = 0; row < ng_density; ++row) {
        const std::int32_t glb = map.g_index_glb[row];
        if (glb < 0 || static_cast<std::size_t>(glb) >= npt) {
            reject("BOX_VLOC_LR 的 density 行全局下标越界（内部不变式）");
        }
    }
    const std::vector<std::int64_t> counts =
        gather_rank_element_counts(comm, static_cast<std::int64_t>(ng_density));
    const std::vector<std::int32_t> local_glb(
        map.g_index_glb.begin(), map.g_index_glb.begin() + static_cast<std::ptrdiff_t>(ng_density));
    const std::vector<std::int32_t> gathered_glb =
        gather_to_root(comm, std::span<const std::int32_t>(local_glb), counts);
    const std::vector<Complex> gathered =
        gather_to_root(comm, std::span<const Complex>(local_result), counts);
    if (comm.rank() != 0) {
        reply_op = 0;
        reply_payload.clear();
        return;
    }
    std::vector<Complex> full(npt, Complex{});
    std::size_t offset = 0U;
    for (std::size_t rank = 0; rank < counts.size(); ++rank) {
        const std::size_t width = static_cast<std::size_t>(counts[rank]);
        for (std::size_t local = 0; local < width; ++local) {
            full[static_cast<std::size_t>(gathered_glb[offset + local])] = gathered[offset + local];
        }
        offset += width;
    }
    send_vector_reply(OP_BOX_VLOC_LR, std::span<const Complex>(full), reply_op, reply_payload);
}

// ---- 0x0216 / 0x0217 BOX_KB_UNIFORM / BOX_KB_SPHERICAL ---------------------------------

void dispatch_box_kb_uniform(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_KB_UNIFORM"), "BOX_KB_UNIFORM ik");
    if (!context.setup_done() || !context.kb_ready() || !context.forces_ready() ||
        !context.pwproj_ready() || !context.boxes_ready() || !context.box_plan_ready()) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_NOT_READY,
                      "BOX_KB_UNIFORM 须在 SETUP + PREPARE_KB + PREPARE_FORCES + PREPARE_PWPROJ "
                      "+ PREPARE_BOXES（含小盒通信计划两场 PUSH）+ init_gplusk_ekin_kb 之后",
                      reply_op, reply_payload);
        return;
    }
    if (stage_a_rejected(context, ik, OP_BOX_KB_UNIFORM, reply_op, reply_payload)) {
        return;
    }
    BoxCommunicationPlan plan;
    std::string reason;
    if (!load_box_plan(context, plan, reason)) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const CommunicationDomain& comm = context.comm();
    const std::size_t index_k = static_cast<std::size_t>(ik);
    const std::size_t ng_local = local_wave_count(context, index_k);
    std::vector<std::int64_t> counts;
    std::size_t global_ng = 0U;
    std::size_t nband = 0U;
    std::vector<Complex> local_coefficients;
    if (!decode_batch(context, index_k, fields[1], counts, global_ng, nband, local_coefficients,
                      reason)) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    std::vector<std::int32_t> species_index;
    if (!decode_species_index(fields[2], context.forces_natom(), species_index, reason)) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    SpeciesLayout layout;
    if (!derive_species_layout(context, std::span<const std::int32_t>(species_index), layout,
                               reason)) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    WaveRowLayout wave_layout;
    gather_wave_rows(context, index_k, wave_layout);
    std::vector<Complex> local_rows(nband * ng_local, Complex{});
    if (layout.nonzero_channels.empty()) {
        // 无 l>0 通道 ⇒ 全部 KB 列走倒空间 P†ψ（hpsi_kb 默认路径，与 Python becp_input=None 同）。
        run_kb_default(context, index_k, nband,
                            std::span<const Complex>(local_coefficients),
                            std::span<Complex>(local_rows));
        assemble_wave_reply(comm, OP_BOX_KB_UNIFORM, nband, std::span<const Complex>(local_rows),
                            wave_layout, reply_op, reply_payload);
        return;
    }
    // 盒点 ψ：逐带既有 wave 布局 g→grid → 交换到全部盒点（盒格点为全局 FFT 格点）。
    const std::size_t grid_x = context.ngrid_x();
    const std::size_t grid_y = context.ngrid_y();
    const std::size_t grid_z = context.ngrid_z();
    const std::size_t slab_len = context.nplane_local() * grid_x * grid_y;
    const std::span<const std::size_t> box_offsets = context.box_offsets();
    const std::size_t npoint = box_point_count(context);
    std::vector<Complex> psi_box(nband * npoint, Complex{});
    std::vector<Complex> u_slab(slab_len, Complex{});
    std::vector<Complex> box_band(npoint, Complex{});
    for (std::size_t band = 0; band < nband; ++band) {
        const std::span<const Complex> coefficient(local_coefficients.data() + band * ng_local,
                                                   ng_local);
        fft_g_to_grid(comm, context.partition_wave(), context.map_wave(index_k), grid_x, grid_y, grid_z,
                      context.stick_columns_wave(), coefficient, std::span<Complex>(u_slab),
                      context.slab_work(), context.stick_work_wave(), context.send_buf(),
                      context.recv_buf(), context.plans_wave());
        exchange_slab_to_box(comm, context.partition_density(), plan,
                             std::span<const Complex>(u_slab), std::span<Complex>(box_band),
                             box_offsets);
        std::copy(box_band.begin(), box_band.end(), psi_box.begin() + band * npoint);
    }
    BoxPointData point_data;
    if (!uniform_box_points(context, point_data, reason)) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    BoxWeights weights;
    const std::size_t box_count = context.boxes_count();
    const std::span<double> weight_table = context.box_quadrature_weights();
    weights.by_box.assign(box_count, std::span<const double>());
    std::vector<std::size_t> box_counts(box_count, 0U);
    for (std::size_t box = 0; box < box_count; ++box) {
        weights.by_box[box] = std::span<const double>(weight_table.data() + box_offsets[box],
                                                      box_offsets[box + 1U] - box_offsets[box]);
        box_counts[box] = box_offsets[box + 1U] - box_offsets[box];
    }
    const std::span<const std::size_t> box_starts(box_offsets.data(), box_count);
    std::vector<ProjectionTable> tables;
    if (!compute_projections(context, layout, std::span<const std::int32_t>(species_index), nband,
                             box_starts, std::span<const std::size_t>(box_counts), point_data,
                             weights, std::span<const Complex>(psi_box), tables, reason)) {
        answer_status(OP_BOX_KB_UNIFORM, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const std::vector<KbColumn> columns = decode_kb_columns(layout);
    run_kb_mixed(context, index_k, nband, std::span<const Complex>(local_coefficients), layout,
                columns, tables, std::span<Complex>(local_rows));
    assemble_wave_reply(comm, OP_BOX_KB_UNIFORM, nband, std::span<const Complex>(local_rows),
                        wave_layout, reply_op, reply_payload);
}

void dispatch_box_kb_spherical(CpuCalculationContext& context, std::span<const FieldValue> fields,
                               std::uint32_t& reply_op,
                               std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(
        typed_field(fields, 0, FieldKind::U32, "BOX_KB_SPHERICAL"), "BOX_KB_SPHERICAL ik");
    if (!context.setup_done() || !context.kb_ready() || !context.forces_ready() ||
        !context.pwproj_ready() || !context.boxes_ready()) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_NOT_READY,
                      "BOX_KB_SPHERICAL 须在 SETUP + PREPARE_KB + PREPARE_FORCES + PREPARE_PWPROJ "
                      "+ PREPARE_BOXES + init_gplusk_ekin_kb 之后",
                      reply_op, reply_payload);
        return;
    }
    if (!context.box_spherical_ready()) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_NOT_READY,
                      "球格点未 setup（box_spherical 策略需要）：请调 allocate_boxes 并给 "
                      "spherical_radial_order / spherical_angular_order",
                      reply_op, reply_payload);
        return;
    }
    if (stage_a_rejected(context, ik, OP_BOX_KB_SPHERICAL, reply_op, reply_payload)) {
        return;
    }
    const CommunicationDomain& comm = context.comm();
    const std::size_t index_k = static_cast<std::size_t>(ik);
    const std::size_t ng_local = local_wave_count(context, index_k);
    std::vector<std::int64_t> counts;
    std::size_t global_ng = 0U;
    std::size_t nband = 0U;
    std::vector<Complex> local_coefficients;
    std::string reason;
    if (!decode_batch(context, index_k, fields[1], counts, global_ng, nband, local_coefficients,
                      reason)) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    std::vector<std::int32_t> species_index;
    if (!decode_species_index(fields[2], context.forces_natom(), species_index, reason)) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    SpeciesLayout layout;
    if (!derive_species_layout(context, std::span<const std::int32_t>(species_index), layout,
                               reason)) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    WaveRowLayout wave_layout;
    gather_wave_rows(context, index_k, wave_layout);
    std::vector<Complex> local_rows(nband * ng_local, Complex{});
    if (layout.nonzero_channels.empty()) {
        run_kb_default(context, index_k, nband,
                            std::span<const Complex>(local_coefficients),
                            std::span<Complex>(local_rows));
        assemble_wave_reply(comm, OP_BOX_KB_SPHERICAL, nband,
                            std::span<const Complex>(local_rows), wave_layout, reply_op,
                            reply_payload);
        return;
    }
    // 球格点盒点数据（需要物种 → 逐物种球格点块；块长 = total/nspecies）。
    const std::size_t nspecies = context.forces_nspecies();
    const std::size_t box_count = context.boxes_count();
    if (box_count != context.forces_natom()) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_BAD_REQUEST,
                      "盒数须等于原子数（每原子一盒的几何契约）", reply_op, reply_payload);
        return;
    }
    const std::span<double> spherical_weights = context.box_spherical_weights();
    if (spherical_weights.empty() || spherical_weights.size() % nspecies != 0U) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_BAD_REQUEST,
                      "球格点总数不能被物种数整除（球格点两表/setup 不匹配）", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t points_per_species = spherical_weights.size() / nspecies;
    const std::size_t npoint = box_count * points_per_species;
    BoxPointData point_data;
    BoxWeights weights;
    fill_spherical_points(context, std::span<const std::int32_t>(species_index),
                          points_per_species, point_data, weights);
    // 全局系数 + 全局 g_shifted（按 g_index_glb 升序 = 串行 g_shifted 行序重建；W4 谱求和消费）。
    std::vector<std::int64_t> coeff_counts(counts.size(), 0);
    std::vector<std::int64_t> vector_counts(counts.size(), 0);
    for (std::size_t rank = 0; rank < counts.size(); ++rank) {
        coeff_counts[rank] = static_cast<std::int64_t>(nband) * counts[rank];
        vector_counts[rank] = 3 * counts[rank];
    }
    const std::vector<Complex> gathered_coeff =
        gather_to_root(comm, std::span<const Complex>(local_coefficients), coeff_counts);
    const std::span<const double> local_vector = context.g_shifted(index_k);
    const std::vector<double> gathered_vector =
        gather_to_root(comm, std::span<const double>(local_vector), vector_counts);
    std::vector<Complex> global_coeff(nband * global_ng, Complex{});
    std::vector<double> global_vector(3U * global_ng, 0.0);
    if (comm.rank() == 0) {
        std::vector<std::size_t> coeff_start(counts.size(), 0U);
        std::vector<std::size_t> vector_start(counts.size(), 0U);
        std::size_t prefix_coeff = 0U;
        std::size_t prefix_vector = 0U;
        for (std::size_t rank = 0; rank < counts.size(); ++rank) {
            coeff_start[rank] = prefix_coeff;
            vector_start[rank] = prefix_vector;
            prefix_coeff += static_cast<std::size_t>(coeff_counts[rank]);
            prefix_vector += static_cast<std::size_t>(vector_counts[rank]);
        }
        for (std::size_t position = 0; position < global_ng; ++position) {
            const std::size_t rank = wave_layout.global_rank[position];
            const std::size_t local = wave_layout.global_local[position];
            const std::size_t width = static_cast<std::size_t>(counts[rank]);
            for (std::size_t band = 0; band < nband; ++band) {
                global_coeff[band * global_ng + position] =
                    gathered_coeff[coeff_start[rank] + band * width + local];
            }
            for (std::size_t component = 0; component < 3U; ++component) {
                global_vector[3U * position + component] =
                    gathered_vector[vector_start[rank] + 3U * local + component];
            }
        }
    }
    bcast(comm, global_coeff.data(), global_coeff.size());
    bcast(comm, global_vector.data(), global_vector.size());
    // 球格点 ψ 取值（W4 谱求和核；盒划分并行：本 rank 只算自己分派的盒点 → gatherv 重组全局）。
    std::size_t box_start = 0U;
    std::size_t box_stop = 0U;
    owned_range(box_count, static_cast<std::size_t>(comm.rank()),
                static_cast<std::size_t>(comm.size()), box_start, box_stop);
    const std::size_t owned_points = (box_stop - box_start) * points_per_species;
    const std::span<const double> owned_coords(
        point_data.points.data() + 3U * box_start * points_per_species, 3U * owned_points);
    std::vector<Complex> owned_results(nband * owned_points, Complex{});
    if (owned_points != 0U) {
        spectral_sum(std::span<const Complex>(global_coeff), nband, global_ng,
                     std::span<const double>(global_vector), owned_coords, owned_points,
                     std::span<Complex>(owned_results));
    }
    std::vector<std::int64_t> owned_counts(counts.size(), 0);
    std::vector<std::size_t> owned_points_by_rank(counts.size(), 0U);
    std::vector<std::size_t> owned_start(counts.size(), 0U);
    for (std::size_t rank = 0; rank < counts.size(); ++rank) {
        std::size_t start = 0U;
        std::size_t stop = 0U;
        owned_range(box_count, rank, static_cast<std::size_t>(comm.size()), start, stop);
        owned_points_by_rank[rank] = (stop - start) * points_per_species;
        owned_counts[rank] = static_cast<std::int64_t>(nband) * owned_points_by_rank[rank];
    }
    std::size_t prefix = 0U;
    for (std::size_t rank = 0; rank < counts.size(); ++rank) {
        owned_start[rank] = prefix;
        prefix += static_cast<std::size_t>(owned_counts[rank]);
    }
    const std::vector<Complex> gathered_psi =
        gather_to_root(comm, std::span<const Complex>(owned_results), owned_counts);
    std::vector<Complex> psi_box(nband * npoint, Complex{});
    if (comm.rank() == 0) {
        for (std::size_t rank = 0; rank < counts.size(); ++rank) {
            std::size_t start = 0U;
            std::size_t stop = 0U;
            owned_range(box_count, rank, static_cast<std::size_t>(comm.size()), start, stop);
            const std::size_t owned_width = owned_points_by_rank[rank];
            for (std::size_t band = 0; band < nband; ++band) {
                for (std::size_t point = 0; point < owned_width; ++point) {
                    psi_box[band * npoint + start * points_per_species + point] =
                        gathered_psi[owned_start[rank] + band * owned_width + point];
                }
            }
        }
    }
    bcast(comm, psi_box.data(), psi_box.size());
    std::vector<std::size_t> box_counts(box_count, points_per_species);
    std::vector<std::size_t> box_starts(box_count, 0U);
    for (std::size_t box = 0; box < box_count; ++box) {
        box_starts[box] = box * points_per_species;
    }
    std::vector<ProjectionTable> tables;
    if (!compute_projections(context, layout, std::span<const std::int32_t>(species_index), nband,
                             std::span<const std::size_t>(box_starts),
                             std::span<const std::size_t>(box_counts), point_data, weights,
                             std::span<const Complex>(psi_box), tables, reason)) {
        answer_status(OP_BOX_KB_SPHERICAL, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    const std::vector<KbColumn> columns = decode_kb_columns(layout);
    run_kb_mixed(context, index_k, nband, std::span<const Complex>(local_coefficients), layout,
                columns, tables, std::span<Complex>(local_rows));
    assemble_wave_reply(comm, OP_BOX_KB_SPHERICAL, nband, std::span<const Complex>(local_rows),
                        wave_layout, reply_op, reply_payload);
}

} // namespace

void dispatch_box_request(CpuCalculationContext& context, std::uint32_t request_op,
                          std::span<const FieldValue> fields, std::uint32_t& reply_op,
                          std::vector<std::uint8_t>& reply_payload) {
    reply_op = 0;
    reply_payload.clear();
    switch (request_op) {
    case OP_BOX_VLOC_SR:
        require_field_count(fields, 2, "BOX_VLOC_SR");
        dispatch_box_vloc_sr(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_VLOC_LR:
        require_field_count(fields, 1, "BOX_VLOC_LR");
        dispatch_box_vloc_lr(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_KB_UNIFORM:
        require_field_count(fields, 3, "BOX_KB_UNIFORM");
        dispatch_box_kb_uniform(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_KB_SPHERICAL:
        require_field_count(fields, 3, "BOX_KB_SPHERICAL");
        dispatch_box_kb_spherical(context, fields, reply_op, reply_payload);
        return;
    default:
        reject("dispatch_box_request 未登记 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
