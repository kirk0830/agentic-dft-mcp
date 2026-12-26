#include "server/box_kernels.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/fft/fft_kernel.h"
#include "adm/parallel/comm_ops.h"
#include "adm/pw/box_cache.h"
#include "adm/pw/box_quadrature.h"
#include "adm/pw/hpsi.h"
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

void answer_result(std::uint32_t request_op, std::span<const FieldValue> fields,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, 0, fields, "");
}

FieldValue complex_array_field(const std::vector<Complex>& values) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array.dtype_code = DTYPE_COMPLEX128;
    value.array.flags = ARRAY_FLAG_CONTIGUOUS;
    value.array.shape = {1U, static_cast<std::uint64_t>(values.size())};
    value.array.data.resize(values.size() * sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(value.array.data.data(), values.data(), value.array.data.size());
    }
    return value;
}

// 一维复向量数组（wave-22/B6b-1：vloc_lr 回复 `(npt,)`，形状是一维而非 `(1, npt)`）。
FieldValue complex_vector_field(const std::vector<Complex>& values) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array.dtype_code = DTYPE_COMPLEX128;
    value.array.flags = ARRAY_FLAG_CONTIGUOUS;
    value.array.shape = {static_cast<std::uint64_t>(values.size())};
    value.array.data.resize(values.size() * sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(value.array.data.data(), values.data(), value.array.data.size());
    }
    return value;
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

// ---- kb 两 op 数值段（wave-22/B6a-2；threads 参考数据流 = B5a/B5a-sph） -------------------
//
// 请求单带 ψ_G（本 rank 段）+ O(natom) species_index → 驻留直读（零几何 fetch）→ 分布式 wave
// FFT（既有 `fft_g_to_grid`）→ B4 上盒/上球格点原语 → W1 `integrate_boxes` 多行档（f = B2a
// S2 β·Y 表行、权重 = 驻留权重表）→ becp（KB 列序 = `decode_kb_columns` 解码序）→ `hpsi_kb`
// （`becp_input` 注入缝）→ 全秩归并叶子结果 `(1, ng_w)`。盒划分由 W1 内建 `owned_range`
// 承担（与 B6a-1a 计划槽 Python 构建器逐式相同：连续均衡切段）；全秩结果按盒序归并。

std::vector<Complex> decode_local_wave(const CpuCalculationContext& context, std::size_t ik,
                                       const ArrayBlock& block, std::string_view what) {
    const std::size_t local_rows = context.map_wave(ik).ngmax;
    std::vector<Complex> local(local_rows, Complex{});
    if (local_rows == 0U || block.data.empty()) {
        return local;
    }
    std::size_t start_row = 0U;
    if (context.comm().size() > 1) {
        const std::vector<std::int64_t> counts =
            gather_local_counts(context.comm(), static_cast<std::int64_t>(local_rows));
        for (int rank = 0; rank < context.comm().rank(); ++rank) {
            start_row += static_cast<std::size_t>(counts[static_cast<std::size_t>(rank)]);
        }
    }
    const std::size_t available = block.data.size() / sizeof(Complex);
    if (start_row + local_rows > available) {
        reject(std::string(what) + " 的 rank 段越界（前置尺寸校验未通过？）");
    }
    std::memcpy(local.data(), block.data.data() + start_row * sizeof(Complex),
                local_rows * sizeof(Complex));
    return local;
}

// wave-22/B6a-3：加密网格（s≥2）ψ_G → 实空间 C-order 场（refine×global）。消费驻留加密网格
// 槽（`partition_refined` / `map_refined` / `stick_columns_refined` / 专有工作缓冲与 plan）——
// 同一 `fft_g_to_grid` 核在不同网格上的第二套 plan/划分/映射（非第二套 FFT 实现）。映射构造
// 保证本地行序与粗网格 `map_wave(ik)` 逐行同序 ⇒ 本地 ψ 系数直接喂核（零重分布）。全加密
// 网格归并（gatherv+bcast，O(s³·npt)）沿用 s=1 既有模式并如实计入成本观测（ADR-0064 B6
// 登记项）。
std::vector<Complex> assemble_refined_stencil_grid(CpuCalculationContext& context, std::size_t ik,
                                                   const std::vector<Complex>& local_wave,
                                                   std::size_t refine) {
    const std::size_t ngrid_x = refine * context.ngrid_x();
    const std::size_t ngrid_y = refine * context.ngrid_y();
    const std::size_t ngrid_z = refine * context.ngrid_z();
    const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
    const FftGridRankPartition& part = context.partition_refined();
    const PlanewaveParallelMapping& map = context.map_refined(ik);
    if (local_wave.size() != map.ngmax || map.ngmax != context.map_wave(ik).ngmax) {
        reject("小盒 act 的加密网格映射本地行数与粗网格波函数行数不符（须重跑 setup 链）");
    }
    std::vector<Complex> slab(part.nplane_local * ngrid_x * ngrid_y, Complex{});
    fft_g_to_grid(context.comm(), part, map, ngrid_x, ngrid_y, ngrid_z,
                  context.stick_columns_refined(), local_wave, slab, context.slab_work_refined(),
                  context.stick_work_refined(), context.send_buf_refined(),
                  context.recv_buf_refined(), context.plans_refined(),
                  context.validate_taken_refined(), context.validate_locals_refined(),
                  context.validate_counts_refined());
    // wave-22/B6b-2：s≥2 加密网格不适用 psinkr 共享（psinkr 是粗网格 slab），仍属盒路径自行 iFFT。
    context.note_box_fft();
    std::vector<Complex> flat_grid(npt, Complex{});
    const int nrank = context.comm().size();
    if (nrank == 1) {
        flat_grid = std::move(slab);
    } else {
        std::vector<std::size_t> counts(static_cast<std::size_t>(nrank), 0U);
        std::vector<std::size_t> starts(static_cast<std::size_t>(nrank), 0U);
        for (int rank = 0; rank < nrank; ++rank) {
            counts[static_cast<std::size_t>(rank)] =
                part.nplane_per_rank[static_cast<std::size_t>(rank)] * ngrid_x * ngrid_y;
        }
        for (int rank = 1; rank < nrank; ++rank) {
            starts[static_cast<std::size_t>(rank)] =
                starts[static_cast<std::size_t>(rank - 1)] +
                counts[static_cast<std::size_t>(rank - 1)];
        }
        // ADR-0079 P3：T005 不持平面维度（ns_total 是 k 球并集棒数 ≠ ngrid_x·ngrid_y），
        // 表不能由 T005 静态派生 ⇒ 用 context per-session int scratch ＋就地转换（gatherv
        // 零分配）。
        detail::to_int_in_place(context.comm_count_int(), counts);
        detail::to_int_in_place(context.comm_start_int(), starts);
        gatherv(context.comm(), slab.data(), slab.size(), flat_grid.data(),
                context.comm_count_int().data(), context.comm_start_int().data(), 0);
        bcast(context.comm(), flat_grid.data(), flat_grid.size(), 0);
    }
    std::vector<Complex> grid(npt, Complex{});
    for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
                grid[(index_x * ngrid_y + index_y) * ngrid_z + index_z] =
                    flat_grid[(index_z * ngrid_y + index_y) * ngrid_x + index_x];
            }
        }
    }
    return grid;
}

// wave-22/B6b-2：请求单带 operand ψ 与驻留 `wfc(ik)` 逐位同一性判定（正确性优先；失败即
// 显式回退既有自行 iFFT 路径）。返回唯一匹配的带号；以下情形一律返回空（回退）：
//   - eigensolve 未就绪 / ik 越界 / nband==0 / 尺寸不符（`ensure_psinkr` 前置必须由这里挡）；
//   - 任一 rank 不具备 ds 段匹配（空本地行 rank 无意见，投票中性）；
//   - 多带同时全 rank 匹配（iband 无法唯一确定）。
// 代价：每 rank 逐带 memcmp O(nband·ng_w_local) + P>1 时一次 O(nband) int64 allreduce。
std::optional<std::size_t> resident_wave_band(const CpuCalculationContext& context,
                                              std::size_t ik,
                                              const std::vector<Complex>& local_wave) {
    if (!context.eigensolve_ready() || ik >= context.nk() || context.nband() == 0U) {
        return std::nullopt;
    }
    const std::size_t nband = context.nband();
    const std::size_t ng_w = context.map_wave(ik).ngmax;
    if (local_wave.size() != ng_w) {
        return std::nullopt;
    }
    const std::span<const Complex> front = context.wfc(ik);
    if (front.size() != nband * ng_w) {
        return std::nullopt;
    }
    const int nrank = context.comm().size();
    std::vector<std::int64_t> votes(nband, 0);
    const std::size_t band_bytes = ng_w * sizeof(Complex);
    for (std::size_t band = 0; band < nband; ++band) {
        const bool match = ng_w == 0U ||
                           std::memcmp(local_wave.data(), front.data() + band * ng_w, band_bytes) ==
                               0;
        votes[band] = match ? 1 : 0;
    }
    if (nrank > 1) {
        std::vector<std::int64_t> summed(nband, 0);
        allreduce(context.comm(), votes.data(), summed.data(), nband);
        votes = std::move(summed);
    }
    std::optional<std::size_t> found;
    for (std::size_t band = 0; band < nband; ++band) {
        if (votes[band] != static_cast<std::int64_t>(nrank)) {
            continue;
        }
        if (found.has_value()) {
            return std::nullopt; // 多带同匹配 ⇒ 歧义（禁静默选带）
        }
        found = band;
    }
    return found;
}

std::vector<Complex> assemble_stencil_grid(CpuCalculationContext& context, std::size_t ik,
                                           const std::vector<Complex>& local_wave) {
    const std::size_t refine = context.box_grid_refine();
    if (refine > 1U) {
        return assemble_refined_stencil_grid(context, ik, local_wave, refine);
    }
    const std::size_t ngrid_x = context.ngrid_x();
    const std::size_t ngrid_y = context.ngrid_y();
    const std::size_t ngrid_z = context.ngrid_z();
    const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
    const FftGridRankPartition& part = context.partition_wave();
    // s=1 同带共享（B6b-2）：operand ψ 与驻留 wfc(ik)[band] 逐位相同 ⇒ 消费 psinkr 惰性块
    // （`ensure_psinkr` 与这里的自行路径是同一 `fft_g_to_grid` + 同一 partition/map/stick/
    // work/plan ⇒ 本地 slab 逐位同）；否则回退既有自行 iFFT 路径。
    const std::optional<std::size_t> shared_band = resident_wave_band(context, ik, local_wave);
    std::vector<Complex> own_slab;
    std::span<const Complex> slab;
    if (shared_band.has_value()) {
        context.ensure_psinkr(ik, *shared_band, context.wfc_version(ik));
        slab = context.psinkr();
    } else {
        own_slab.assign(context.nplane_local() * ngrid_x * ngrid_y, Complex{});
        fft_g_to_grid(context.comm(), part, context.map_wave(ik), ngrid_x, ngrid_y, ngrid_z,
                      context.stick_columns_wave(), local_wave, own_slab, context.slab_work(),
                      context.stick_work_wave(), context.send_buf(), context.recv_buf(),
                      context.plans_wave(), context.validate_taken_wave(),
                      context.validate_locals_wave(), context.validate_counts_wave());
        context.note_box_fft();
        slab = own_slab;
    }
    std::vector<Complex> flat_grid(npt, Complex{});
    const int nrank = context.comm().size();
    std::span<const Complex> flat_source = slab;
    if (nrank > 1) {
        std::vector<std::size_t> counts(static_cast<std::size_t>(nrank), 0U);
        std::vector<std::size_t> starts(static_cast<std::size_t>(nrank), 0U);
        for (int rank = 0; rank < nrank; ++rank) {
            counts[static_cast<std::size_t>(rank)] =
                part.nplane_per_rank[static_cast<std::size_t>(rank)] * ngrid_x * ngrid_y;
        }
        for (int rank = 1; rank < nrank; ++rank) {
            starts[static_cast<std::size_t>(rank)] =
                starts[static_cast<std::size_t>(rank - 1)] +
                counts[static_cast<std::size_t>(rank - 1)];
        }
        // ADR-0079 P3：同 assemble_refined_stencil_grid——T005 无平面维度 ⇒ context scratch
        // ＋就地转换。
        detail::to_int_in_place(context.comm_count_int(), counts);
        detail::to_int_in_place(context.comm_start_int(), starts);
        gatherv(context.comm(), slab.data(), slab.size(), flat_grid.data(),
                context.comm_count_int().data(), context.comm_start_int().data(), 0);
        bcast(context.comm(), flat_grid.data(), flat_grid.size(), 0);
        flat_source = flat_grid;
    }
    // FFTW slab 全序（z 外层、x 最快）→ 盒缓存表 C-order（x 外层、z 最快；与线程轨
    // `grid[slab_rows] = slab` 同口径的纯置换）。
    std::vector<Complex> grid(npt, Complex{});
    for (std::size_t index_z = 0; index_z < ngrid_z; ++index_z) {
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
                grid[(index_x * ngrid_y + index_y) * ngrid_z + index_z] =
                    flat_source[(index_z * ngrid_y + index_y) * ngrid_x + index_x];
            }
        }
    }
    return grid;
}

// 叶子结果全秩归并 → 全局规范行序（g_index_glb 升序 = 串行枚举序 = client batch 列序）。
std::vector<Complex> assemble_wave_reply(CpuCalculationContext& context, std::size_t ik,
                                         const std::vector<Complex>& local_result) {
    const std::size_t local_rows = context.map_wave(ik).ngmax;
    std::vector<Complex> local(local_rows, Complex{});
    if (local_result.size() == local_rows) {
        local = local_result;
    }
    const int nrank = context.comm().size();
    if (nrank == 1) {
        return local;
    }
    const std::vector<std::int64_t> gathered_counts =
        gather_local_counts(context.comm(), static_cast<std::int64_t>(local_rows));
    std::vector<std::size_t> counts(gathered_counts.size(), 0U);
    std::vector<std::size_t> starts(gathered_counts.size(), 0U);
    std::size_t total = 0U;
    for (std::size_t rank = 0; rank < gathered_counts.size(); ++rank) {
        counts[rank] = static_cast<std::size_t>(gathered_counts[rank]);
        starts[rank] = total;
        total += counts[rank];
    }
    // ADR-0079 P3：逐调用 allgather 现算的段表 → context per-session int scratch（两 gatherv
    // 共用）。
    detail::to_int_in_place(context.comm_count_int(), counts);
    detail::to_int_in_place(context.comm_start_int(), starts);
    const std::span<std::int32_t> count_int = context.comm_count_int();
    const std::span<std::int32_t> start_int = context.comm_start_int();
    std::vector<std::int32_t> local_glb(local_rows, 0);
    const PlanewaveParallelMapping& map = context.map_wave(ik);
    for (std::size_t row = 0; row < local_rows; ++row) {
        local_glb[row] = map.g_index_glb[row];
    }
    std::vector<Complex> gathered;
    std::vector<std::int32_t> glb_gathered;
    const int rank = context.comm().rank();
    if (rank == 0) {
        gathered.assign(total, Complex{});
        glb_gathered.assign(total, 0);
    }
    gatherv(context.comm(), local.data(), local_rows, gathered.data(), count_int.data(),
            start_int.data(), 0);
    gatherv(context.comm(), local_glb.data(), local_rows, glb_gathered.data(), count_int.data(),
            start_int.data(), 0);
    std::vector<Complex> reply(total, Complex{});
    if (rank == 0) {
        std::vector<std::size_t> order(total, 0U);
        for (std::size_t position = 0; position < total; ++position) {
            order[position] = position;
        }
        std::sort(order.begin(), order.end(), [&glb_gathered](std::size_t left, std::size_t right) {
            return glb_gathered[left] < glb_gathered[right];
        });
        for (std::size_t position = 0; position < total; ++position) {
            reply[position] = gathered[order[position]];
        }
    }
    return reply;
}

// ---- vloc_sr / vloc_lr 两 op 数值段（wave-22/B6b-1；threads 参考数据流 = B5b） -----------
//
// vloc_sr（C3 返回耦合）：单带 ψ_G 本地行 → 既有 `fft_g_to_grid`（s=1 wave 槽 / s≥2 加密网格槽）
// → 既有 B4 上盒原语（节点对齐 gather / 非节点 U3）→ × B2a v_sr 盒表（`box_short_values`）→
// 仅计划槽 owned 盒的乘值经 B4 `accumulate_boxes_to_grid`（s=1 选择阵快路径）累加进本 rank
// 零 C-order 网格 → 全 rank `allreduce` 求和得全局 C-order 场（O(npt)，s≥2 为 s³·npt）→
// 既有分布式 `fft_grid_to_g` 取本 rank 球内行 → `assemble_wave_reply` 全秩归并为规范行序。
// vloc_lr：驻留 `vloc_lr_g`（B2b，已含 1/Ω 归一化）本地 density 行 → 按 `map_density` 的 Miller
// 三元组重算 C-order 下标（与线程轨 `density_g_rows` 同式）→ 全 rank `allreduce`（各下标唯一
// 贡献者 ⇒ 逐位不因 rank 数变）→ 回复 `(npt,)` 复数组。零 FFT、零 ψ 依赖。

// C-order 全网格（x 外层、z 最快）→ 本 rank FFTW slab（[iz][iy][ix]，iz 为本 rank z 层）。
std::vector<Complex> local_slab_from_grid(const FftGridRankPartition& part, std::size_t ngrid_x,
                                          std::size_t ngrid_y, std::size_t ngrid_z,
                                          const std::vector<Complex>& grid) {
    const std::size_t plane_base = part.plane_start[part.irank];
    std::vector<Complex> slab(part.nplane_local * ngrid_x * ngrid_y, Complex{});
    for (std::size_t local_z = 0; local_z < part.nplane_local; ++local_z) {
        const std::size_t global_z = plane_base + local_z;
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
                slab[(local_z * ngrid_y + index_y) * ngrid_x + index_x] =
                    grid[(index_x * ngrid_y + index_y) * ngrid_z + global_z];
            }
        }
    }
    return slab;
}

// 公共尾链：本 rank C-order 网格（已含 owned 盒贡献）→ 全 rank allreduce → slab → fft_grid_to_g。
// uniform 与 spherical 两路共用同一份 partition/map/sticks/plans/scratch 选择与前向 FFT 核。
std::vector<Complex> grid_to_field_g(CpuCalculationContext& context, std::size_t ik,
                                             std::vector<Complex>& local_grid, Check& check) {
    const std::size_t refine = context.box_grid_refine();
    const std::size_t ngrid_x = refine * context.ngrid_x();
    const std::size_t ngrid_y = refine * context.ngrid_y();
    const std::size_t ngrid_z = refine * context.ngrid_z();
    const std::size_t stencil_npt = ngrid_x * ngrid_y * ngrid_z;
    if (local_grid.size() != stencil_npt) {
        record_failure(check, HOT_STATUS_NOT_READY,
                       "盒伴随网格长与 stencil 网格点数不符（须重跑 init_box_cache）");
        return {};
    }
    std::vector<Complex> full_grid(stencil_npt, Complex{});
    if (context.comm().size() == 1) {
        full_grid = std::move(local_grid);
    } else {
        allreduce(context.comm(), local_grid.data(), full_grid.data(), stencil_npt);
    }
    const FftGridRankPartition& part =
        refine > 1U ? context.partition_refined() : context.partition_wave();
    const PlanewaveParallelMapping& map =
        refine > 1U ? context.map_refined(ik) : context.map_wave(ik);
    const std::span<const std::int32_t> sticks =
        refine > 1U ? context.stick_columns_refined() : context.stick_columns_wave();
    Buffer<Complex>& slab_work =
        refine > 1U ? context.slab_work_refined() : context.slab_work();
    Buffer<Complex>& stick_work =
        refine > 1U ? context.stick_work_refined() : context.stick_work_wave();
    Buffer<Complex>& send_buf = refine > 1U ? context.send_buf_refined() : context.send_buf();
    Buffer<Complex>& recv_buf = refine > 1U ? context.recv_buf_refined() : context.recv_buf();
    const Buffer<fftw_plan>& plans = refine > 1U ? context.plans_refined() : context.plans_wave();
    // 校验工作区随划分槽走：加密网格用 refined 槽，否则 wave 槽（ADR-0079 D3）。
    const std::span<char> taken_scratch =
        refine > 1U ? context.validate_taken_refined() : context.validate_taken_wave();
    const std::span<std::size_t> locals_scratch =
        refine > 1U ? context.validate_locals_refined() : context.validate_locals_wave();
    const std::span<std::size_t> counts_scratch =
        refine > 1U ? context.validate_counts_refined() : context.validate_counts_wave();
    std::vector<Complex> slab = local_slab_from_grid(part, ngrid_x, ngrid_y, ngrid_z, full_grid);
    std::vector<Complex> field_g(map.ngmax, Complex{});
    fft_grid_to_g(context.comm(), part, map, ngrid_x, ngrid_y, ngrid_z, sticks, slab, field_g,
                  slab_work, stick_work, send_buf, recv_buf, plans, taken_scratch, locals_scratch,
                  counts_scratch);
    return field_g;
}

// 共享 server Wᵀ（vloc_sr 与 kb_box 单带 Q†DQ 共用；机制 G 单一实现）：
// box_values 全长（uniform = Σnb；spherical = spherical_stencil_points），内部按 owned 盒掩零
// → C++ 伴随累加（uniform accumulate_boxes_to_grid / spherical accumulate_spherical_to_grid，
// 后者与 threads 同一 C++ 核）→ allreduce → 分布式前向 FFT。全 rank 同序 collective。
std::vector<Complex> adjoint_to_field_g(CpuCalculationContext& context, std::size_t ik,
                                                const std::vector<Complex>& box_values,
                                                Check& check, bool spherical) {
    const std::size_t refine = context.box_grid_refine();
    const std::size_t stencil_npt =
        (refine * context.ngrid_x()) * (refine * context.ngrid_y()) * (refine * context.ngrid_z());
    const auto range = context.owned_box_range(static_cast<std::size_t>(context.comm().rank()));
    std::vector<Complex> masked = box_values;
    const std::size_t box_count = context.boxes_count();
    if (spherical) {
        const std::span<const std::size_t> species_offsets = context.box_spherical_offsets();
        const std::span<const std::uint32_t> box_species = context.box_species();
        const std::size_t nspecies = context.forces_nspecies();
        if (species_offsets.size() != nspecies + 1U || box_species.size() != box_count ||
            nspecies == 0U) {
            record_failure(check, HOT_STATUS_NOT_READY,
                           "盒球伴随的物种偏移表与盒数不符（须重跑 init_box_cache）");
            return {};
        }
        std::size_t cursor = 0U;
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            if (kappa >= nspecies || species_offsets[kappa + 1U] < species_offsets[kappa]) {
                record_failure(check, HOT_STATUS_NOT_READY, "盒球伴随的物种标签越界");
                return {};
            }
            const std::size_t count = species_offsets[kappa + 1U] - species_offsets[kappa];
            if (cursor + count > masked.size()) {
                record_failure(check, HOT_STATUS_NOT_READY, "盒球伴随的球点长度与驻留表不符");
                return {};
            }
            if (box < range.first || box >= range.second) {
                std::fill_n(masked.data() + cursor, count, Complex{});
            }
            cursor += count;
        }
        if (cursor != masked.size()) {
            record_failure(check, HOT_STATUS_NOT_READY, "盒球伴随的球点总数与驻留表不符");
            return {};
        }
    } else {
        const std::span<const std::size_t> offsets = context.box_grid_offsets();
        if (offsets.size() != box_count + 1U || offsets.back() != masked.size()) {
            record_failure(check, HOT_STATUS_NOT_READY, "盒伴随的盒点偏移与输入长度不符");
            return {};
        }
        for (std::size_t box = 0; box < box_count; ++box) {
            if (box < range.first || box >= range.second) {
                std::fill_n(masked.data() + offsets[box], offsets[box + 1U] - offsets[box],
                            Complex{});
            }
        }
    }
    std::vector<Complex> grid(stencil_npt, Complex{});
    if (spherical) {
        context.accumulate_spherical_to_grid(masked, 1U, grid);
    } else {
        context.accumulate_boxes_to_grid(masked, 1U, grid);
    }
    return grid_to_field_g(context, ik, grid, check);
}

std::vector<Complex> vloc_sr_apply(CpuCalculationContext& context, std::size_t ik,
                                   const std::vector<Complex>& local_wave, Check& check) {
    std::vector<Complex> grid = assemble_stencil_grid(context, ik, local_wave);
    const std::span<const std::size_t> offsets = context.box_grid_offsets();
    const std::size_t total_points = offsets.back();
    const std::span<const double> short_table = context.box_short_values();
    if (short_table.size() != total_points) {
        record_failure(check, HOT_STATUS_NOT_READY,
                       "BOX_VLOC_SR 的 v_sr 盒表长与盒点偏移不符（须重跑 init_box_cache）");
        return {};
    }
    std::vector<Complex> psi_boxes(total_points, Complex{});
    if (context.box_grid_node_aligned()) {
        context.gather_boxes_from_grid(grid, 1U, psi_boxes);
    } else {
        context.upload_boxes_from_grid(grid, 1U, psi_boxes);
    }
    std::fill(grid.begin(), grid.end(), Complex{});
    for (std::size_t point = 0; point < total_points; ++point) {
        psi_boxes[point] = psi_boxes[point] * short_table[point];
    }
    return adjoint_to_field_g(context, ik, psi_boxes, check, false);
}

std::vector<Complex> vloc_lr_extract(CpuCalculationContext& context, Check& check) {
    const std::span<const Complex> table = context.vloc_lr_g();
    const PlanewaveParallelMapping& map = context.map_density();
    const std::size_t ng = table.size();
    if (map.nk != 1U || map.ng_per_k.size() != 1U || map.ng_per_k[0] != ng ||
        map.g_miller_index.size() != 3U * ng) {
        record_failure(check, HOT_STATUS_NOT_READY,
                       "BOX_VLOC_LR 的密度映射与驻留 vloc_lr_g 不一致（须重跑 setup 链）");
        return {};
    }
    const std::size_t ngrid_x = context.ngrid_x();
    const std::size_t ngrid_y = context.ngrid_y();
    const std::size_t ngrid_z = context.ngrid_z();
    const std::size_t npt = ngrid_x * ngrid_y * ngrid_z;
    const auto mod = [](std::int32_t value, std::size_t modulus) {
        const auto base = static_cast<long long>(modulus);
        const long long reduced = static_cast<long long>(value) % base;
        return static_cast<std::size_t>(reduced < 0 ? reduced + base : reduced);
    };
    std::vector<Complex> local(npt, Complex{});
    for (std::size_t row = 0; row < ng; ++row) {
        const std::size_t index_x = mod(map.g_miller_index[3U * row], ngrid_x);
        const std::size_t index_y = mod(map.g_miller_index[3U * row + 1U], ngrid_y);
        const std::size_t index_z = mod(map.g_miller_index[3U * row + 2U], ngrid_z);
        local[(index_x * ngrid_y + index_y) * ngrid_z + index_z] = table[row];
    }
    std::vector<Complex> full(npt, Complex{});
    if (context.comm().size() == 1) {
        full = std::move(local);
    } else {
        allreduce(context.comm(), local.data(), full.data(), npt);
    }
    return full;
}

// ---- 四 op 分派（校验全部通过后按 op 实装数值段） ------------------------------------------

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
    if (context.box_grid_refine() > 1U && !context.refined_fft_ready()) {
        answer_status(OP_BOX_VLOC_SR, HOT_STATUS_NOT_READY,
                      "BOX_VLOC_SR 的加密网格 FFT 槽未建立（s=" +
                          std::to_string(context.box_grid_refine()) +
                          "；须重跑 init_box_cache 建立 refine×global 网格 plan/划分/映射）",
                      reply_op, reply_payload);
        return;
    }
    try {
        const std::size_t wave_ik = static_cast<std::size_t>(ik);
        const std::vector<Complex> local_wave =
            decode_local_wave(context, wave_ik, block, "BOX_VLOC_SR batch");
        const std::vector<Complex> field_g = vloc_sr_apply(context, wave_ik, local_wave, check);
        if (!passed(check)) {
            answer_status(OP_BOX_VLOC_SR, check.status, check.message, reply_op, reply_payload);
            return;
        }
        const std::vector<Complex> reply_values = assemble_wave_reply(context, wave_ik, field_g);
        const std::array<FieldValue, 1> reply_fields{complex_array_field(reply_values)};
        answer_result(OP_BOX_VLOC_SR, reply_fields, reply_op, reply_payload);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_BOX_VLOC_SR, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_VLOC_SR 数值段拒绝：") + error.what(), reply_op,
                      reply_payload);
    }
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
    try {
        const std::vector<Complex> full_grid = vloc_lr_extract(context, check);
        if (!passed(check)) {
            answer_status(OP_BOX_VLOC_LR, check.status, check.message, reply_op, reply_payload);
            return;
        }
        const std::array<FieldValue, 1> reply_fields{complex_vector_field(full_grid)};
        answer_result(OP_BOX_VLOC_LR, reply_fields, reply_op, reply_payload);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_BOX_VLOC_LR, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_VLOC_LR 数值段拒绝：") + error.what(), reply_op,
                      reply_payload);
    }
}

// ---- kb 单带配对 Q†DQ（ADR-0085 D11；与 threads/GPU 同一算符，禁 hpsi_kb / kb_p） ----------
//
// bra `flat[r] = Σ_p T_{r,p} ψ_box[p]`（T = B·w 实表）由 `integrate_boxes` 多行档求得，
// 逐盒结果按盒序相接；`A[c] = flat[col_to_flatrow[c]]` 按 KB 规范列序 gather；
// `dA = D·A` 逐物种块施加（`D_view[j*width+i]` 对应 `A_row @ block.T`）；
// 精确伴随散射 `flat_sum[col_to_flatrow[c]] += dA[c]`；
// 逐盒 `f_p = Σ_r B[r,p] · w_p · flat_sum[row_base_b + r]`；
// 最后经共享 `adjoint_to_field_g`（Wᵀ）乘 `C_kb = stencil_npt/volume` 回包。

struct KbOverlapLayout {
    std::vector<std::size_t> point_counts;
    std::vector<std::size_t> box_rows;
    std::vector<std::size_t> weight_basesets;
    std::vector<std::size_t> table_basesets;
    std::vector<std::size_t> psi_offsets;
    std::vector<std::size_t> box_row_basesets;
    std::vector<std::size_t> col_to_flatrow;
    std::span<const double> table;
    std::span<const double> weight_table;
    std::vector<Complex> results;
};

std::size_t beta_y_row_count(const std::span<const int> angular) noexcept {
    std::size_t rows = 0U;
    for (const int l : angular) {
        rows += static_cast<std::size_t>(2 * l + 1);
    }
    return rows;
}

bool kb_overlap_flat(CpuCalculationContext& context, bool spherical,
                 const std::vector<Complex>& psi_points, const std::vector<KbColumn>& columns,
                 Check& check, KbOverlapLayout& layout) {
    const std::size_t box_count = context.boxes_count();
    const std::size_t nspecies = context.forces_nspecies();
    const std::span<const std::uint32_t> box_species = context.box_species();
    if (box_species.size() != box_count || nspecies == 0U) {
        record_failure(check, HOT_STATUS_NOT_READY,
                       "kb 盒表物种元数据与几何不符（须重跑 init_box_cache）");
        return false;
    }
    std::vector<std::size_t> rows(nspecies, 0U);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        rows[kappa] = beta_y_row_count(context.pwproj_angular_momenta(kappa));
    }
    layout.point_counts.assign(box_count, 0U);
    layout.box_rows.assign(box_count, 0U);
    layout.weight_basesets.assign(box_count, 0U);
    layout.table_basesets.assign(box_count, 0U);
    layout.psi_offsets.assign(box_count, 0U);
    std::size_t table_cursor = 0U;
    std::size_t total_points = 0U;
    if (!spherical) {
        const std::span<const std::size_t> grid_offsets = context.box_grid_offsets();
        if (grid_offsets.size() != box_count + 1U) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb 盒点偏移表与盒数不符（须重跑 allocate_boxes）");
            return false;
        }
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            if (kappa >= nspecies) {
                record_failure(check, HOT_STATUS_NOT_READY, "kb 盒物种标签越界（须重跑 init_box_cache）");
                return false;
            }
            layout.box_rows[box] = rows[kappa];
            layout.point_counts[box] = grid_offsets[box + 1U] - grid_offsets[box];
            layout.weight_basesets[box] = grid_offsets[box];
            layout.psi_offsets[box] = grid_offsets[box];
            layout.table_basesets[box] = table_cursor;
            table_cursor += layout.box_rows[box] * layout.point_counts[box];
            total_points += layout.point_counts[box];
        }
        layout.table = context.box_beta_y_uniform();
        layout.weight_table = context.box_grid_weights();
        if (layout.table.size() != table_cursor || layout.weight_table.size() != total_points) {
            record_failure(check, HOT_STATUS_NOT_READY,
                           "kb uniform 驻留表长与盒几何描述不符（须重跑 init_box_cache）");
            return false;
        }
    } else {
        const std::span<const std::size_t> species_offsets = context.box_spherical_offsets();
        if (species_offsets.size() != nspecies + 1U) {
            record_failure(check, HOT_STATUS_NOT_READY,
                           "kb spherical 缺球格点逐物种偏移表（须重跑 init_box_cache）");
            return false;
        }
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            if (species_offsets[kappa + 1U] < species_offsets[kappa]) {
                record_failure(check, HOT_STATUS_NOT_READY, "kb spherical 球点偏移表非单调递增");
                return false;
            }
        }
        std::vector<std::size_t> species_points(nspecies, 0U);
        for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
            species_points[kappa] = species_offsets[kappa + 1U] - species_offsets[kappa];
        }
        layout.table = context.box_beta_y_spherical();
        layout.weight_table = context.box_spherical_weights();
        if (layout.weight_table.size() != species_offsets.back() ||
            context.spherical_stencil_points() == 0U) {
            record_failure(check, HOT_STATUS_NOT_READY,
                           "kb spherical 驻留球权重表长与球格点描述不符（须重跑 init_box_cache）");
            return false;
        }
        std::size_t point_cursor = 0U;
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            if (kappa >= nspecies) {
                record_failure(check, HOT_STATUS_NOT_READY, "kb 盒物种标签越界（须重跑 init_box_cache）");
                return false;
            }
            layout.box_rows[box] = rows[kappa];
            layout.point_counts[box] = species_points[kappa];
            layout.weight_basesets[box] = species_offsets[kappa];
            layout.psi_offsets[box] = point_cursor;
            layout.table_basesets[box] = table_cursor;
            table_cursor += layout.box_rows[box] * layout.point_counts[box];
            point_cursor += layout.point_counts[box];
            total_points += layout.point_counts[box];
        }
        // W1-A 后 box_beta_y_spherical 按盒堆叠（非物种级共享），总长 = Σ_b rows_b·point_counts[b]。
        if (layout.table.size() != table_cursor ||
            total_points != context.spherical_stencil_points()) {
            record_failure(check, HOT_STATUS_NOT_READY,
                           "kb spherical 驻留球 β·Y 表长与按盒堆叠布局不符（须重跑 init_box_cache）");
            return false;
        }
    }
    if (psi_points.size() != total_points) {
        record_failure(check, HOT_STATUS_NOT_READY, "kb ψ 盒点值长度与驻留盒表点数不符");
        return false;
    }
    std::size_t total_rows = 0U;
    layout.box_row_basesets.assign(box_count + 1U, 0U);
    std::size_t max_points = 0U;
    for (std::size_t box = 0; box < box_count; ++box) {
        total_rows += layout.box_rows[box];
        layout.box_row_basesets[box + 1U] = total_rows;
        max_points = std::max(max_points, layout.point_counts[box]);
    }
    const std::vector<double> zero_points(3U * max_points, 0.0);
    std::vector<BoxQuadratureView<double, Complex>> views(box_count);
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::size_t points = layout.point_counts[box];
        const std::size_t width = layout.box_rows[box] * points;
        views[box].points = std::span<const double>(zero_points.data(), 3U * points);
        views[box].weights = std::span<const double>(layout.weight_table.data() +
                                                         layout.weight_basesets[box],
                                                     points);
        views[box].f_values = layout.table.subspan(layout.table_basesets[box], width);
        views[box].g_values = std::span<const Complex>(psi_points.data() +
                                                           layout.psi_offsets[box],
                                                       points);
    }
    layout.results.assign(total_rows, Complex{});
    try {
        BoxQuadrature quadrature(context.comm());
        integrate_boxes(quadrature,
                        std::span<const BoxQuadratureView<double, Complex>>(views.data(),
                                                                             views.size()),
                        std::span<Complex>(layout.results.data(), layout.results.size()));
    } catch (const std::invalid_argument& error) {
        record_failure(check, HOT_STATUS_BAD_REQUEST,
                       std::string("kb W1 多行求积拒绝：") + error.what());
        return false;
    }
    // KB 列 (l, ζ, m, atom) → flat 行下标（与旧 assemble_becp 同一通道基址映射）。
    struct ChannelBase {
        int angular;
        int radial;
        std::size_t base;
    };
    std::vector<std::vector<ChannelBase>> bases(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const std::span<const int> angular = context.pwproj_angular_momenta(kappa);
        const std::span<const int> radial = context.pwproj_radial_indices(kappa);
        if (angular.size() != radial.size()) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb 列解码：pwproj 通道元数据长度不符");
            return false;
        }
        std::size_t cursor = 0U;
        for (std::size_t channel = 0; channel < angular.size(); ++channel) {
            if (angular[channel] < 0) {
                record_failure(check, HOT_STATUS_NOT_READY, "kb 列解码：通道角动量为负");
                return false;
            }
            bases[kappa].push_back(ChannelBase{angular[channel], radial[channel], cursor});
            cursor += static_cast<std::size_t>(2 * angular[channel] + 1);
        }
    }
    layout.col_to_flatrow.assign(columns.size(), 0U);
    for (std::size_t column = 0; column < columns.size(); ++column) {
        const KbColumn& entry = columns[column];
        if (entry.species >= nspecies || entry.atom >= box_count) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb 列解码元组越界");
            return false;
        }
        std::size_t row_base = 0U;
        bool found = false;
        for (const ChannelBase& channel : bases[entry.species]) {
            if (channel.angular == entry.angular && channel.radial == entry.radial_index) {
                row_base = channel.base;
                found = true;
                break;
            }
        }
        const int magnetic_offset = entry.magnetic + entry.angular;
        if (!found || magnetic_offset < 0 || 2 * entry.angular < magnetic_offset) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb 列通道/磁量子数越界");
            return false;
        }
        const std::size_t row_in_atom = row_base + static_cast<std::size_t>(magnetic_offset);
        if (row_in_atom >= layout.box_rows[entry.atom]) {
            record_failure(check, HOT_STATUS_BAD_REQUEST, "kb 列行号超出盒 β·Y 行数");
            return false;
        }
        const std::size_t flat = layout.box_row_basesets[entry.atom] + row_in_atom;
        if (flat >= layout.results.size()) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb 列盒求积结果下标越界");
            return false;
        }
        layout.col_to_flatrow[column] = flat;
    }
    return true;
}

std::vector<Complex> kb_paired_apply(CpuCalculationContext& context, bool spherical,
                                     std::size_t ik, const std::vector<Complex>& local_wave,
                                     const std::vector<KbColumn>& columns, Check& check) {
    const std::size_t kb_rank = columns.size();
    const std::vector<Complex> grid = assemble_stencil_grid(context, ik, local_wave);
    std::vector<Complex> psi_points;
    if (!spherical) {
        psi_points.assign(context.box_grid_offsets().back(), Complex{});
        if (context.box_grid_node_aligned()) {
            context.gather_boxes_from_grid(grid, 1U, psi_points);
        } else {
            context.upload_boxes_from_grid(grid, 1U, psi_points);
        }
    } else {
        if (context.spherical_stencil_points() == 0U) {
            record_failure(check, HOT_STATUS_NOT_READY,
                           "BOX_KB_SPHERICAL 的球格点 stencil 表未构建（须重跑 init_box_cache）");
            return {};
        }
        psi_points.assign(context.spherical_stencil_points(), Complex{});
        context.upload_grid_to_spherical(grid, 1U, psi_points);
    }
    KbOverlapLayout layout;
    if (!kb_overlap_flat(context, spherical, psi_points, columns, check, layout)) {
        return {};
    }
    std::vector<Complex> overlap(kb_rank, Complex{});
    for (std::size_t column = 0; column < kb_rank; ++column) {
        overlap[column] = layout.results[layout.col_to_flatrow[column]];
    }
    const std::span<const std::span<const double>> d_blocks = context.kb_c_block_views();
    const std::span<const std::size_t> d_offsets = context.kb_c_block_offsets();
    if (d_offsets.empty() || d_offsets.front() != 0U || d_offsets.back() != kb_rank ||
        d_blocks.size() + 1U != d_offsets.size()) {
        record_failure(check, HOT_STATUS_NOT_READY, "kb 耦合块偏移与 kb_rank 不符");
        return {};
    }
    std::vector<Complex> d_a(kb_rank, Complex{});
    for (std::size_t block = 0; block < d_blocks.size(); ++block) {
        const std::size_t begin = d_offsets[block];
        const std::size_t width = d_offsets[block + 1U] - begin;
        const std::span<const double> d_view = d_blocks[block];
        if (d_view.size() != width * width) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb 耦合块尺寸与偏移不符");
            return {};
        }
        for (std::size_t j = 0; j < width; ++j) {
            Complex sum{};
            const double* const row = d_view.data() + j * width;
            for (std::size_t i = 0; i < width; ++i) {
                sum += overlap[begin + i] * row[i];
            }
            d_a[begin + j] = sum;
        }
    }
    std::vector<Complex> flat_sum(layout.results.size(), Complex{});
    for (std::size_t column = 0; column < kb_rank; ++column) {
        flat_sum[layout.col_to_flatrow[column]] += d_a[column];
    }
    std::vector<Complex> box_field(psi_points.size(), Complex{});
    const std::span<const std::size_t> grid_offsets = context.box_grid_offsets();
    for (std::size_t box = 0; box < layout.point_counts.size(); ++box) {
        const std::size_t points = layout.point_counts[box];
        const std::size_t rows_b = layout.box_rows[box];
        const std::size_t row_base = layout.box_row_basesets[box];
        const std::size_t table_base = layout.table_basesets[box];
        const std::size_t weight_base = layout.weight_basesets[box];
        const std::size_t point_base = layout.psi_offsets[box];
        if (!spherical && point_base != grid_offsets[box]) {
            record_failure(check, HOT_STATUS_NOT_READY, "kb uniform 球/盒点拼接偏移不一致");
            return {};
        }
        for (std::size_t point = 0; point < points; ++point) {
            Complex sum{};
            for (std::size_t row = 0; row < rows_b; ++row) {
                sum += flat_sum[row_base + row] * layout.table[table_base + row * points + point];
            }
            box_field[point_base + point] = sum * layout.weight_table[weight_base + point];
        }
    }
    std::vector<Complex> field_g =
        adjoint_to_field_g(context, ik, box_field, check, spherical);
    if (!passed(check)) {
        return {};
    }
    const std::size_t refine = context.box_grid_refine();
    const double stencil_npt = static_cast<double>((refine * context.ngrid_x()) *
                                                   (refine * context.ngrid_y()) *
                                                   (refine * context.ngrid_z()));
    const double c_kb = stencil_npt / context.volume();
    for (Complex& value : field_g) {
        value *= c_kb;
    }
    return field_g;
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
    std::vector<KbColumn> columns;
    if (passed(check)) {
        columns = decode_kb_columns(context, species_of_atom, check);
        if (passed(check) && columns.size() != context.kb_rank()) {
            record_failure(check, HOT_STATUS_NOT_READY,
                 std::string(name) + " 的 KB 列解码数与 kb_rank 不符");
        }
    }
    if (passed(check)) {
        const std::span<const std::uint32_t> box_species = context.box_species();
        if (box_species.size() != species_of_atom.size()) {
            record_failure(check, HOT_STATUS_NOT_READY,
                 std::string(name) + " 的驻留盒物种表长度与 species_index 不符（须重跑 init_box_cache）");
        } else {
            for (std::size_t atom = 0; atom < species_of_atom.size(); ++atom) {
                if (static_cast<int>(box_species[atom]) != species_of_atom[atom]) {
                    record_failure(check, HOT_STATUS_NOT_READY,
                         std::string(name) + " 的 species_index 与驻留盒物种表不符（原子 " +
                             std::to_string(atom) + "；须重跑 allocate_boxes + init_box_cache）");
                    break;
                }
            }
        }
    }
    if (!passed(check)) {
        answer_status(request_op, check.status, check.message, reply_op, reply_payload);
        return;
    }
    if (context.box_grid_refine() > 1U && !context.refined_fft_ready()) {
        answer_status(request_op, HOT_STATUS_NOT_READY,
                      std::string(name) + " 的加密网格 FFT 槽未建立（s=" +
                          std::to_string(context.box_grid_refine()) +
                          "；须重跑 init_box_cache 建立 refine×global 网格 plan/划分/映射）",
                      reply_op, reply_payload);
        return;
    }
    try {
        const std::size_t wave_ik = static_cast<std::size_t>(ik);
        const std::vector<Complex> local_wave =
            decode_local_wave(context, wave_ik, block, batch_what);
        const std::vector<Complex> field_g =
            kb_paired_apply(context, spherical, wave_ik, local_wave, columns, check);
        if (!passed(check)) {
            answer_status(request_op, check.status, check.message, reply_op, reply_payload);
            return;
        }
        const std::vector<Complex> reply_values = assemble_wave_reply(context, wave_ik, field_g);
        const std::array<FieldValue, 1> reply_fields{complex_array_field(reply_values)};
        answer_result(request_op, reply_fields, reply_op, reply_payload);
    } catch (const std::invalid_argument& error) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      std::string(name) + " 数值段拒绝：" + error.what(), reply_op, reply_payload);
    }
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
