#include "server/box_kernels.h"

#include <complex>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/parallel/comm_ops.h"
#include "adm/rpc/codec.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"

#include "server/dispatch_hot.h"

// wave-22/B6a-1b：小盒策略 act 的 server 侧协议骨架（详见 `server/box_kernels.h` 头注释）。
// 骨架期无任何数值段、无任何几何/计划推导：只读驻留 context，校验通过后显式落
// `BOX_STATUS_NOT_IMPLEMENTED`（数值归 B6a-2 / B6b）。
namespace adm {
namespace {

using Complex = std::complex<double>;

// 结构不符 = 协议错误（fail-fast，与 dispatch_hot.cpp / dispatch_control.cpp 同口径）。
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

void require_dtype(const ArrayBlock& block, std::uint8_t dtype_code, std::string_view what) {
    if (block.dtype_code != dtype_code) {
        reject(std::string(what) + " 的数组 dtype 与 op 契约不符");
    }
}

void require_aligned_bytes(const ArrayBlock& block, std::size_t element_bytes,
                           std::string_view what) {
    if (element_bytes == 0 || block.data.size() % element_bytes != 0) {
        reject(std::string(what) + " 的数组字节数与 dtype 不符");
    }
}

std::size_t element_count(const ArrayBlock& block, std::size_t element_bytes,
                          std::string_view what) {
    require_aligned_bytes(block, element_bytes, what);
    return block.data.size() / element_bytes;
}

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, message);
}

void answer_unimplemented(std::uint32_t request_op, std::string_view name,
                            std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    answer_status(request_op, BOX_STATUS_NOT_IMPLEMENTED,
                  std::string(name) + " 请求校验通过；数值核未实装（骨架期，归 B6a-2/B6b）",
                  reply_op, reply_payload);
}

// ---- 语义校验结果（无 rank 分叉：请求帧逐 rank 同字节；集合调用逐 rank 同分支） ------------

struct Check {
    std::uint32_t status = 0;
    std::string message;
};

void record_failure(Check& check, std::uint32_t status, std::string text) {
    if (check.status == 0) {
        check.status = status;
        check.message = std::move(text);
    }
}

bool passed(const Check& check) noexcept {
    return check.status == 0;
}

// ---- 公共守卫：SETUP + PREPARE_BOXES + PREPARE_BOX_RANK 与盒→rank 计划集体守卫 -----------
//
// 计划/几何全部**驻留直读**（ADR-0063 D2）：不 fetch 几何、不推导第二套计划，只用 B6a-1a 槽的
// 只读消费入口枚举本 rank owned 盒（`owned_box_range` / `box_owner_rank`）。

void plan_guard(const CpuCalculationContext& context, std::string_view name, Check& check) {
    if (!context.setup_done() || !context.boxes_ready() || !context.box_rank_ready()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             std::string(name) +
                 " 须在 SETUP + PREPARE_BOXES + PREPARE_BOX_RANK（init_box_rank_plan）之后");
        return;
    }
    const std::size_t nrank = context.box_rank_count();
    const int comm_size = context.comm().size();
    if (nrank != static_cast<std::size_t>(comm_size)) {
        record_failure(check, HOT_STATUS_BAD_REQUEST,
             std::string(name) + " 的盒→rank 计划 nrank=" + std::to_string(nrank) +
                 " 与当前 communicator size=" + std::to_string(comm_size) +
                 " 不符（集体守卫：计划须按当前 rank 数构建）");
        return;
    }
    const std::size_t box_count = context.boxes_count();
    if (box_count == 0 || context.box_grid_offsets().size() != box_count + 1U ||
        context.box_rank_route().size() != box_count ||
        context.box_rank_ranges().size() != 2U * nrank) {
        record_failure(check, HOT_STATUS_NOT_READY,
             std::string(name) + " 的驻留盒几何/盒→rank 计划表长不一致（须重跑 setup 链）");
        return;
    }
    const auto range = context.owned_box_range(static_cast<std::size_t>(context.comm().rank()));
    if (range.first > range.second || range.second > box_count) {
        record_failure(check, HOT_STATUS_NOT_READY,
             std::string(name) + " 的本 rank owned 盒区间越界（须重跑 init_box_rank_plan）");
        return;
    }
    for (std::size_t box = range.first; box < range.second; ++box) {
        if (context.box_owner_rank(box) != static_cast<std::size_t>(context.comm().rank())) {
            record_failure(check, HOT_STATUS_NOT_READY,
                 std::string(name) + " 的盒→rank 路由与 owned 区间不一致（须重跑 "
                 "init_box_rank_plan）");
            return;
        }
    }
}

// ---- 单带 batch 校验（B5b 按带组合口径；多带显式拒绝；尺寸经 allgather 全 rank 一致） -------

//: 逐 rank 本地行数 → rank 序表（allgather；纯数据搬运，零数值；P=1 时即 `{local}`）。
std::vector<std::int64_t> gather_local_counts(const CommunicationDomain& comm,
                                              std::int64_t local_rows) {
    std::vector<std::int64_t> counts(static_cast<std::size_t>(comm.size()), 0);
    allgather(comm, &local_rows, 1, counts.data());
    return counts;
}

void single_band_batch_guard(const CpuCalculationContext& context, std::size_t ik,
                             const ArrayBlock& block, std::string_view what, Check& check) {
    const std::size_t declared = element_count(block, sizeof(Complex), what);
    const std::size_t local_rows = context.map_wave(ik).ngmax;
    const std::vector<std::int64_t> counts =
        gather_local_counts(context.comm(), static_cast<std::int64_t>(local_rows));
    std::size_t total = 0;
    for (const std::int64_t count : counts) {
        if (count < 0) {
            record_failure(check, HOT_STATUS_BAD_REQUEST, std::string(what) + " 的逐 rank 行数异常");
            return;
        }
        total += static_cast<std::size_t>(count);
    }
    const int nrank = context.comm().size();
    if (nrank == 1) {
        if (block.shape.size() == 2) {
            if (block.shape[0] != 1) {
                record_failure(check, HOT_STATUS_BAD_REQUEST,
                     std::string(what) + " 只接受单带 batch（(1, ng_w)）；收到多带 " +
                         std::to_string(block.shape[0]) + " 带（禁多带 RPC，B5b 按带组合口径）");
                return;
            }
            if (block.shape[1] != local_rows || declared != local_rows) {
                record_failure(check, HOT_STATUS_BAD_REQUEST,
                     std::string(what) + " 的 batch 尺寸与第 " + std::to_string(ik) +
                         " 个 k 的波函数行数 " + std::to_string(local_rows) + " 不符（收到 " +
                         std::to_string(block.shape[1]) + " 列）");
            }
            return;
        }
        if (block.shape.size() == 1) {
            if (declared == local_rows) {
                return;
            }
            if (local_rows > 0 && declared > local_rows && declared % local_rows == 0) {
                record_failure(check, HOT_STATUS_BAD_REQUEST,
                     std::string(what) + " 只接受单带 batch；收到多带（" +
                         std::to_string(declared / local_rows) + " 带，禁多带 RPC）");
                return;
            }
        }
        record_failure(check, HOT_STATUS_BAD_REQUEST,
             std::string(what) + " 的 batch 须为单带 (1, ng_w(ik)) 或 (ng_w(ik),)；收到形状/长度 "
                 "不符（元素数 " + std::to_string(declared) + "，期望 " +
                 std::to_string(local_rows) + "）");
        return;
    }
    if (block.shape.size() != 1) {
        record_failure(check, HOT_STATUS_BAD_REQUEST,
             std::string(what) + " 在 P>1 时须为 1-D rank 序分段整块（单带）");
        return;
    }
    if (declared == total) {
        return;
    }
    if (total > 0 && declared > total && declared % total == 0) {
        record_failure(check, HOT_STATUS_BAD_REQUEST,
             std::string(what) + " 只接受单带 batch；P>1 收到多带（" +
                 std::to_string(declared / total) + " 带，禁多带 RPC）");
        return;
    }
    record_failure(check, HOT_STATUS_BAD_REQUEST,
         std::string(what) + " 的 batch 元素数 " + std::to_string(declared) +
             " 与逐 rank 波函数行数之和 " + std::to_string(total) + " 不符");
}

// ---- species_index 解码（KB_*：int32 一维、长度 natom 或单物种空退化、标签值域） -----------

std::vector<int> decode_species_index(const CpuCalculationContext& context,
                                      const ArrayBlock& block, std::string_view what, Check& check) {
    const std::size_t declared = element_count(block, sizeof(std::int32_t), what);
    if (block.shape.size() != 1 || block.shape[0] != declared) {
        record_failure(check, HOT_STATUS_BAD_REQUEST,
             std::string(what) + " 须为一维 int32 数组（长度 = natom）");
        return {};
    }
    const std::size_t natom = context.forces_natom();
    const std::size_t nspecies = context.forces_nspecies();
    if (natom == 0 || nspecies == 0) {
        record_failure(check, HOT_STATUS_NOT_READY, std::string(what) + " 需要 PREPARE_FORCES（natom/nspecies）");
        return {};
    }
    if (declared == 0) {
        if (nspecies != 1) {
            record_failure(check, HOT_STATUS_BAD_REQUEST,
                 std::string(what) + " 在多物种（nspecies=" + std::to_string(nspecies) +
                     "）下不得为空，须长度 natom=" + std::to_string(natom));
            return {};
        }
        return std::vector<int>(natom, 0);
    }
    if (declared != natom) {
        record_failure(check, HOT_STATUS_BAD_REQUEST,
             std::string(what) + " 长度 " + std::to_string(declared) + " != natom " +
                 std::to_string(natom));
        return {};
    }
    std::vector<int> species(natom, 0);
    if (!block.data.empty()) {
        std::memcpy(species.data(), block.data.data(), block.data.size());
    }
    for (std::size_t atom = 0; atom < species.size(); ++atom) {
        if (species[atom] < 0 || static_cast<std::size_t>(species[atom]) >= nspecies) {
            record_failure(check, HOT_STATUS_BAD_REQUEST,
                 std::string(what) + " 第 " + std::to_string(atom) + " 项物种号 " +
                     std::to_string(species[atom]) + " 越界（nspecies=" +
                     std::to_string(nspecies) + "）");
            return {};
        }
    }
    return species;
}

// ---- KB 列解码（只解码驻留置换表，不建第二套列序 walk） ------------------------------------

struct KbColumn {
    std::size_t species = 0;
    std::size_t atom = 0;
    int angular = 0;
    int magnetic = 0;
    int radial_index = 0;
};

std::vector<KbColumn> decode_kb_columns(const CpuCalculationContext& context,
                                        const std::vector<int>& species_of_atom, Check& check) {
    const std::size_t natom = context.forces_natom();
    const std::size_t nspecies = context.forces_nspecies();
    if (context.pwproj_nspecies() != nspecies || context.pwproj_natom() != natom) {
        record_failure(check, HOT_STATUS_NOT_READY, "KB 列解码：pwproj 物种/原子数与 forces 组不符");
        return {};
    }
    const std::span<const std::size_t> offsets = context.species_column_offsets();
    if (offsets.size() != nspecies + 1U) {
        record_failure(check, HOT_STATUS_NOT_READY, "KB 列解码：species_column_offsets 长度不符");
        return {};
    }
    const std::size_t kb_rank = context.kb_rank();
    const std::span<const std::size_t> columns = context.kb_from_pwproj_columns();
    if (offsets.back() != kb_rank || columns.size() != kb_rank) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "KB 列解码：KB 列秩 / 物种列偏移 / 列序置换表不一致（须重跑 setup 链）");
        return {};
    }
    std::vector<KbColumn> decoded;
    decoded.reserve(kb_rank);
    std::vector<std::size_t> atom_columns(natom, 0U);
    std::size_t pwproj_start = 0U;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::span<const int> angular = context.pwproj_angular_momenta(kappa);
        const std::span<const int> radial_indices = context.pwproj_radial_indices(kappa);
        const std::size_t channel_count = angular.size();
        const std::size_t pw_columns = context.pwproj_columns(kappa);
        std::size_t width_sum = 0U;
        for (const int l : angular) {
            if (l < 0) {
                record_failure(check, HOT_STATUS_NOT_READY,
                     "KB 列解码：物种 " + std::to_string(kappa) + " 的角动量元数据为负");
                return {};
            }
            width_sum += static_cast<std::size_t>(2 * l + 1);
        }
        if (channel_count != radial_indices.size() || width_sum == 0U ||
            pw_columns != width_sum * natom) {
            record_failure(check, HOT_STATUS_NOT_READY,
                 "KB 列解码：物种 " + std::to_string(kappa) + " 的 pwproj 列块布局不一致");
            return {};
        }
        const std::size_t kb_start = offsets[kappa];
        const std::size_t kb_stop = offsets[kappa + 1U];
        if (kb_stop < kb_start || (kb_stop - kb_start) % width_sum != 0U) {
            record_failure(check, HOT_STATUS_NOT_READY,
                 "KB 列解码：物种 " + std::to_string(kappa) + " 的 KB 列块长度不整除通道宽度");
            return {};
        }
        const std::size_t atoms_in_species = (kb_stop - kb_start) / width_sum;
        std::size_t expected_atoms = 0U;
        for (const int label : species_of_atom) {
            expected_atoms += static_cast<std::size_t>(label) == kappa ? 1U : 0U;
        }
        if (expected_atoms != atoms_in_species) {
            record_failure(check, HOT_STATUS_BAD_REQUEST,
                 "species_index 的物种 " + std::to_string(kappa) + " 原子数 " +
                     std::to_string(expected_atoms) + " 与驻留 KB 列块派生 " +
                     std::to_string(atoms_in_species) + " 不符");
            return {};
        }
        for (std::size_t column = kb_start; column < kb_stop; ++column) {
            const std::size_t source = columns[column];
            if (source < pwproj_start || source >= pwproj_start + pw_columns) {
                record_failure(check, HOT_STATUS_NOT_READY,
                     "KB 列 " + std::to_string(column) + " 的 pwproj 源列 " +
                         std::to_string(source) + " 不在物种 " + std::to_string(kappa) +
                         " 的列块内");
                return {};
            }
            const std::size_t local = source - pwproj_start;
            std::size_t channel_offset = 0U;
            std::size_t remainder = 0U;
            int l_found = -1;
            int radial_index = 0;
            for (std::size_t channel = 0; channel < channel_count; ++channel) {
                const int l = angular[channel];
                const std::size_t span = static_cast<std::size_t>(2 * l + 1) * natom;
                if (local < channel_offset + span) {
                    l_found = l;
                    radial_index = radial_indices[channel];
                    remainder = local - channel_offset;
                    break;
                }
                channel_offset += span;
            }
            if (l_found < 0) {
                record_failure(check, HOT_STATUS_NOT_READY,
                     "KB 列 " + std::to_string(column) + " 的源列分解失败");
                return {};
            }
            const std::size_t width = static_cast<std::size_t>(2 * l_found + 1);
            const std::size_t m_index = remainder / natom;
            const std::size_t atom = remainder % natom;
            if (m_index >= width) {
                record_failure(check, HOT_STATUS_NOT_READY,
                     "KB 列 " + std::to_string(column) + " 的磁量子数下标越界");
                return {};
            }
            const int magnetic = static_cast<int>(m_index) - l_found;
            if (species_of_atom[atom] != static_cast<int>(kappa)) {
                record_failure(check, HOT_STATUS_BAD_REQUEST,
                     "KB 列 " + std::to_string(column) + " 指向原子 " + std::to_string(atom) +
                         "（species_index 物种 " + std::to_string(species_of_atom[atom]) +
                         "）与列块物种 " + std::to_string(kappa) + " 不符");
                return {};
            }
            decoded.push_back(KbColumn{kappa, atom, l_found, magnetic, radial_index});
            atom_columns[atom] += 1U;
        }
        pwproj_start += pw_columns;
    }
    if (pwproj_start != context.pwproj_column_total()) {
        record_failure(check, HOT_STATUS_NOT_READY, "KB 列解码：pwproj 物种列块前缀和与总列数不符");
        return {};
    }
    for (std::size_t atom = 0; atom < natom; ++atom) {
        const std::size_t kappa = static_cast<std::size_t>(species_of_atom[atom]);
        const std::span<const int> angular = context.pwproj_angular_momenta(kappa);
        std::size_t width_sum = 0U;
        for (const int l : angular) {
            width_sum += static_cast<std::size_t>(2 * l + 1);
        }
        if (atom_columns[atom] != width_sum) {
            record_failure(check, HOT_STATUS_BAD_REQUEST,
                 "原子 " + std::to_string(atom) + " 的 KB 列数 " +
                     std::to_string(atom_columns[atom]) + " != Σ(2l+1)=" +
                     std::to_string(width_sum) + "（KB 列解码与 species_index 不一致）");
            return {};
        }
    }
    if (decoded.size() != kb_rank) {
        record_failure(check, HOT_STATUS_NOT_READY, "KB 列解码：解码列数与 kb_rank 不符");
        return {};
    }
    return decoded;
}

// ---- 四 op 分派（校验全部通过后统一落 `BOX_STATUS_NOT_IMPLEMENTED`） -----------------------

void dispatch_vloc_sr(CpuCalculationContext& context, std::span<const FieldValue> fields,
                      std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_VLOC_SR ik"),
                                         "BOX_VLOC_SR ik");
    const ArrayBlock& block =
        array_of(typed_field(fields, 1, FieldKind::ARRAY, "BOX_VLOC_SR batch"), "BOX_VLOC_SR batch");
    require_dtype(block, DTYPE_COMPLEX128, "BOX_VLOC_SR batch");
    require_aligned_bytes(block, sizeof(Complex), "BOX_VLOC_SR batch");
    Check check;
    plan_guard(context, "BOX_VLOC_SR", check);
    if (passed(check) && !context.box_cache_ready()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "BOX_VLOC_SR 须在 SETUP + PREPARE_BOXES + PREPARE_BOX_RANK + PREPARE_BOX_CACHE 之后");
    }
    if (passed(check) && ik >= context.nk()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "BOX_VLOC_SR 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
    }
    if (passed(check)) {
        single_band_batch_guard(context, static_cast<std::size_t>(ik), block, "BOX_VLOC_SR batch",
                                check);
    }
    if (!passed(check)) {
        answer_status(OP_BOX_VLOC_SR, check.status, check.message, reply_op, reply_payload);
        return;
    }
    answer_unimplemented(OP_BOX_VLOC_SR, "BOX_VLOC_SR", reply_op, reply_payload);
}

void dispatch_vloc_lr(CpuCalculationContext& context, std::span<const FieldValue> fields,
                      std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_VLOC_LR ik"),
                                         "BOX_VLOC_LR ik");
    Check check;
    plan_guard(context, "BOX_VLOC_LR", check);
    if (passed(check) && (!context.box_cache_ready() || !context.potential_ready() ||
                      !context.vloc_lr_ready())) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "BOX_VLOC_LR 须在 SETUP + PREPARE_BOXES + PREPARE_BOX_RANK + PREPARE_BOX_CACHE + "
             "PREPARE_POTENTIAL + PREPARE_VLOC_LR 之后");
    }
    if (passed(check) && ik >= context.nk()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "BOX_VLOC_LR 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
    }
    if (passed(check) && context.vloc_lr_g().size() != context.ng_local_density()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "BOX_VLOC_LR 的驻留 vloc_lr_g 长度与 ng_local_density 不符（须重跑 setup 链）");
    }
    if (!passed(check)) {
        answer_status(OP_BOX_VLOC_LR, check.status, check.message, reply_op, reply_payload);
        return;
    }
    answer_unimplemented(OP_BOX_VLOC_LR, "BOX_VLOC_LR", reply_op, reply_payload);
}

void dispatch_kb(CpuCalculationContext& context, std::uint32_t request_op,
                 std::span<const FieldValue> fields, std::uint32_t& reply_op,
                 std::vector<std::uint8_t>& reply_payload) {
    const bool spherical = request_op == OP_BOX_KB_SPHERICAL;
    const std::string_view name = spherical ? "BOX_KB_SPHERICAL" : "BOX_KB_UNIFORM";
    const std::string ik_what = std::string(name) + " ik";
    const std::string batch_what = std::string(name) + " batch";
    const std::string species_what = std::string(name) + " species_index";
    const std::uint64_t ik =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, ik_what), ik_what);
    const ArrayBlock& block =
        array_of(typed_field(fields, 1, FieldKind::ARRAY, batch_what), batch_what);
    require_dtype(block, DTYPE_COMPLEX128, batch_what);
    require_aligned_bytes(block, sizeof(Complex), batch_what);
    const ArrayBlock& species_block =
        array_of(typed_field(fields, 2, FieldKind::ARRAY, species_what), species_what);
    require_dtype(species_block, DTYPE_INT32, species_what);
    require_aligned_bytes(species_block, sizeof(std::int32_t), species_what);

    Check check;
    plan_guard(context, name, check);
    if (passed(check) &&
        (!context.forces_ready() || !context.kb_ready() || !context.pwproj_ready() ||
         !context.kb_from_pwproj_ready() || !context.box_cache_ready())) {
        record_failure(check, HOT_STATUS_NOT_READY,
             std::string(name) + " 须在 SETUP + PREPARE_BOXES + PREPARE_BOX_RANK + PREPARE_FORCES + "
             "PREPARE_KB + PREPARE_PWPROJ + PREPARE_KB_PWPROJ + PREPARE_BOX_CACHE 之后");
    }
    if (passed(check) && spherical && !context.box_spherical_ready()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             "BOX_KB_SPHERICAL 须在球格点 setup（PREPARE_BOX_SPHERICAL / allocate_boxes 球格点阶数）"
             "之后");
    }
    if (passed(check) && ik >= context.nk()) {
        record_failure(check, HOT_STATUS_NOT_READY,
             std::string(name) + " 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
    }
    if (passed(check)) {
        single_band_batch_guard(context, static_cast<std::size_t>(ik), block, batch_what, check);
    }
    std::vector<int> species_of_atom;
    if (passed(check)) {
        species_of_atom = decode_species_index(context, species_block, species_what, check);
    }
    if (passed(check)) {
        const std::vector<KbColumn> columns = decode_kb_columns(context, species_of_atom, check);
        if (passed(check) && columns.size() != context.kb_rank()) {
            record_failure(check, HOT_STATUS_NOT_READY,
                 std::string(name) + " 的 KB 列解码数与 kb_rank 不符");
        }
    }
    if (!passed(check)) {
        answer_status(request_op, check.status, check.message, reply_op, reply_payload);
        return;
    }
    answer_unimplemented(request_op, name, reply_op, reply_payload);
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
        dispatch_vloc_sr(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_VLOC_LR:
        require_field_count(fields, 1, "BOX_VLOC_LR");
        dispatch_vloc_lr(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_KB_UNIFORM:
    case OP_BOX_KB_SPHERICAL:
        require_field_count(fields, 3, request_op == OP_BOX_KB_SPHERICAL ? "BOX_KB_SPHERICAL"
                                                                        : "BOX_KB_UNIFORM");
        dispatch_kb(context, request_op, fields, reply_op, reply_payload);
        return;
    default:
        reject("dispatch_box_request 未登记 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
