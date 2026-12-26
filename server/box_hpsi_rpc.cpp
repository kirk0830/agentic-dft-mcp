#include "server/box_hpsi_rpc.h"

#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/box_hamiltonian.h"

#include "server/dispatch_hot.h"
#include "server/field_io.h"

namespace adm {
namespace {

using Complex = std::complex<double>;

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
    if (index >= fields.size() || fields[index].kind != kind) {
        reject(std::string(what) + " 字段缺失或种类与 op 契约不符");
    }
    return fields[index];
}

std::uint64_t unsigned_of(const FieldValue& value, std::string_view what) {
    if (value.integer < 0) {
        reject(std::string(what) + " 不能为负");
    }
    return static_cast<std::uint64_t>(value.integer);
}

double real_of(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::F64) {
        reject(std::string(what) + " 字段种类与 op 契约不符");
    }
    return value.real;
}

std::vector<std::int64_t> int64_values(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::ARRAY || value.array.dtype_code != DTYPE_INT64 ||
        value.array.data.size() % sizeof(std::int64_t) != 0) {
        reject(std::string(what) + " 须为 int64 ARRAY");
    }
    std::vector<std::int64_t> values(value.array.data.size() / sizeof(std::int64_t));
    if (!values.empty()) {
        std::memcpy(values.data(), value.array.data.data(), value.array.data.size());
    }
    return values;
}

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, message);
}

bool check_ready(CpuCalculationContext& context, std::size_t ik, std::uint32_t op,
                 std::string_view label, std::uint32_t& reply_op,
                 std::vector<std::uint8_t>& reply_payload) {
    if (!context.eigensolve_ready() || !context.kb_ready()) {
        answer_status(op, HOT_STATUS_NOT_READY,
                      std::string(label) + " 须在 PREPARE_EIGENSOLVE + PREPARE_KB 之后", reply_op,
                      reply_payload);
        return false;
    }
    if (ik >= context.nk()) {
        answer_status(op, HOT_STATUS_NOT_READY,
                      std::string(label) + " 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return false;
    }
    if (!context.box_cache_ready()) {
        answer_status(op, HOT_STATUS_NOT_READY,
                      std::string(label) + " 缺少盒缓存：须先 setup 并调 init_box_cache", reply_op,
                      reply_payload);
        return false;
    }
    if (!context.vloc_lr_ready()) {
        answer_status(op, HOT_STATUS_NOT_READY,
                      std::string(label) + " 缺少 vloc_lr：须先调 init_vloc_lr_g 构建 vloc_lr_g",
                      reply_op, reply_payload);
        return false;
    }
    return true;
}

BoxHpsiLayout decode_layout(std::span<const FieldValue> fields, std::size_t first,
                            std::string_view label) {
    return BoxHpsiLayout{int64_values(typed_field(fields, first, FieldKind::ARRAY, label),
                                      "flat_index"),
                         int64_values(typed_field(fields, first + 1U, FieldKind::ARRAY, label),
                                      "row_offsets"),
                         int64_values(typed_field(fields, first + 2U, FieldKind::ARRAY, label),
                                      "row_counts")};
}

bool layout_sizes_valid(const BoxHpsiLayout& layout, const CpuCalculationContext& context) {
    return layout.row_offsets.size() == context.boxes_count() + 1U &&
           layout.row_counts.size() == context.boxes_count() &&
           layout.flat_index.size() == context.kb_rank();
}

bool overlaps(const void* left, std::size_t left_count, const void* right,
              std::size_t right_count) noexcept {
    const std::uintptr_t left_begin = reinterpret_cast<std::uintptr_t>(left);
    const std::uintptr_t right_begin = reinterpret_cast<std::uintptr_t>(right);
    return left_begin < right_begin + right_count * sizeof(Complex) &&
           right_begin < left_begin + left_count * sizeof(Complex);
}

FieldValue array_field(std::uint8_t dtype_code, std::uint64_t length, const void* data,
                       std::size_t bytes) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array.dtype_code = dtype_code;
    value.array.flags = ARRAY_FLAG_CONTIGUOUS;
    value.array.shape = {length};
    value.array.data.resize(bytes);
    if (bytes != 0) {
        std::memcpy(value.array.data.data(), data, bytes);
    }
    return value;
}

FieldValue uint64_field(std::uint64_t number) {
    FieldValue value;
    value.kind = FieldKind::U64;
    value.integer = static_cast<std::int64_t>(number);
    return value;
}

} // namespace

void dispatch_box_hpsi(CpuCalculationContext& context, std::span<const FieldValue> fields,
                       std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 6, "BOX_HPSI");
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_HPSI"),
                                         "BOX_HPSI ik");
    const FieldValue& psi_field =
        typed_field(fields, 1, FieldKind::OPTIONAL_ARRAY, "BOX_HPSI");
    const bool kb_spherical = unsigned_of(typed_field(fields, 2, FieldKind::U32, "BOX_HPSI"),
                                          "BOX_HPSI kb_spherical") != 0;
    if (!check_ready(context, static_cast<std::size_t>(ik), OP_BOX_HPSI, "BOX_HPSI", reply_op,
                     reply_payload)) {
        return;
    }
    const std::size_t rows = static_cast<std::size_t>(ik);
    const std::size_t band = context.nband();
    const std::size_t ng_w = context.map_wave(rows).ngmax;
    if (band < 1 || context.hpsi_apply().size() < band * ng_w) {
        answer_status(OP_BOX_HPSI, HOT_STATUS_NOT_READY, "BOX_HPSI 驻留 hpsi_apply 缓冲未就绪",
                      reply_op, reply_payload);
        return;
    }
    BoxHpsiLayout layout = decode_layout(fields, 3, "BOX_HPSI");
    if (!layout_sizes_valid(layout, context)) {
        answer_status(OP_BOX_HPSI, HOT_STATUS_BAD_REQUEST,
                      "BOX_HPSI 布局三表长度与驻留盒表不符（须重跑 init_box_cache）", reply_op,
                      reply_payload);
        return;
    }
    std::vector<Complex> psi_owned;
    std::span<Complex> psi;
    if (psi_field.present) {
        const std::array<std::uint64_t, 2> local_shape{band, ng_w};
        std::string reason;
        const std::optional<std::vector<std::uint8_t>> bytes = explicit_input_operand(
            context, psi_field.array, DTYPE_COMPLEX128, local_shape, band * ng_w, "BOX_HPSI psi",
            reason);
        if (!bytes) {
            answer_status(OP_BOX_HPSI, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
            return;
        }
        psi_owned.resize(band * ng_w);
        if (!bytes->empty()) {
            std::memcpy(psi_owned.data(), bytes->data(), bytes->size());
        }
        psi = psi_owned;
    } else {
        psi = std::span<Complex>(context.wfc(rows)).first(band * ng_w);
    }
    Buffer<Complex>& hpsi_buffer = context.hpsi_apply();
    std::span<Complex> result(hpsi_buffer.data(), band * ng_w);
    if (overlaps(psi.data(), psi.size(), result.data(), result.size())) {
        answer_status(OP_BOX_HPSI, HOT_STATUS_BAD_REQUEST, "BOX_HPSI 的 psi 与 result 不得别名",
                      reply_op, reply_payload);
        return;
    }
    DenseMatrix psi_view(band, ng_w, ng_w, psi);
    DenseMatrix result_view(band, ng_w, ng_w, result);
    try {
        context_hpsi(context, rows, psi_view, result_view, "box", kb_spherical, std::move(layout));
    } catch (const std::exception& exc) {
        answer_status(OP_BOX_HPSI, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_HPSI 盒算子拒绝：") + exc.what(), reply_op, reply_payload);
        return;
    }
    reply_op = adm::reply_op(OP_BOX_HPSI);
    reply_payload = encode_reply(OP_BOX_HPSI, 0, {}, "");
}

void dispatch_box_eigensolve(CpuCalculationContext& context,
                             std::span<const FieldValue> fields, std::uint32_t& reply_op,
                             std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 11, "BOX_EIGENSOLVE");
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_EIGENSOLVE"),
                                         "ik");
    const std::uint64_t nband =
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "BOX_EIGENSOLVE"), "nband");
    const double tolerance =
        real_of(typed_field(fields, 2, FieldKind::F64, "BOX_EIGENSOLVE"), "tol");
    const std::uint64_t max_iterations =
        unsigned_of(typed_field(fields, 3, FieldKind::U32, "BOX_EIGENSOLVE"), "max_iterations");
    const std::uint64_t expansion =
        unsigned_of(typed_field(fields, 4, FieldKind::U32, "BOX_EIGENSOLVE"), "expansion");
    const std::uint64_t max_subspace =
        unsigned_of(typed_field(fields, 5, FieldKind::U32, "BOX_EIGENSOLVE"), "max_subspace");
    const double residual_tolerance =
        real_of(typed_field(fields, 6, FieldKind::F64, "BOX_EIGENSOLVE"), "residual_tolerance");
    const bool kb_spherical =
        unsigned_of(typed_field(fields, 7, FieldKind::U32, "BOX_EIGENSOLVE"), "kb_spherical") != 0;
    if (!check_ready(context, static_cast<std::size_t>(ik), OP_BOX_EIGENSOLVE, "BOX_EIGENSOLVE",
                     reply_op, reply_payload)) {
        return;
    }
    BoxHpsiLayout layout = decode_layout(fields, 8, "BOX_EIGENSOLVE");
    if (!layout_sizes_valid(layout, context) || nband != context.nband() ||
        expansion != context.expansion_factor() || !(tolerance > 0.0) ||
        !(residual_tolerance > 0.0) || max_iterations < 1) {
        answer_status(OP_BOX_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      "BOX_EIGENSOLVE 参数域或布局长度与 prepare/驻留盒表不符", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t band = static_cast<std::size_t>(nband);
    std::unique_ptr<bool[]> converged(new bool[band]());
    std::unique_ptr<double[]> residual_norms(new double[band]());
    std::size_t niter = 0;
    DavidsonStatus status;
    try {
        status = context_eigensolve(
            context, static_cast<std::size_t>(ik), band, tolerance, residual_tolerance,
            static_cast<std::size_t>(max_iterations), static_cast<std::size_t>(expansion),
            static_cast<std::size_t>(max_subspace), std::span<bool>(converged.get(), band),
            std::span<double>(residual_norms.get(), band), niter, "box", kb_spherical,
            std::move(layout));
    } catch (const std::exception& exc) {
        answer_status(OP_BOX_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_EIGENSOLVE 盒算子拒绝：") + exc.what(), reply_op,
                      reply_payload);
        return;
    }
    if (status != DavidsonStatus::OK && status != DavidsonStatus::NOT_CONVERGED) {
        const int code = static_cast<int>(status);
        answer_status(OP_BOX_EIGENSOLVE, static_cast<std::uint32_t>(code),
                      "BOX_EIGENSOLVE 内核返回状态 " + std::to_string(code), reply_op, reply_payload);
        return;
    }
    const std::array<FieldValue, 3> reply{
        array_field(DTYPE_BOOL, band, converged.get(), band),
        uint64_field(static_cast<std::uint64_t>(niter)),
        array_field(DTYPE_FLOAT64, band, residual_norms.get(), band * sizeof(double))};
    reply_op = adm::reply_op(OP_BOX_EIGENSOLVE);
    reply_payload =
        encode_reply(OP_BOX_EIGENSOLVE, static_cast<std::uint32_t>(status), reply, "");
}

void dispatch_box_domain_stats(CpuCalculationContext& context, std::span<const FieldValue> fields,
                               std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 1, "BOX_DOMAIN_STATS");
    const std::uint64_t reset_flag = unsigned_of(typed_field(fields, 0, FieldKind::U32,
                                                              "BOX_DOMAIN_STATS"),
                                                 "BOX_DOMAIN_STATS reset_flag");
    const std::array<std::uint64_t, 10> stats = context.box_domain_stats();
    if (reset_flag != 0U) {
        context.reset_box_domain_stats();
    }
    std::array<std::int64_t, 10> values{};
    for (std::size_t i = 0; i < 10U; ++i) {
        values[i] = static_cast<std::int64_t>(stats[i]);
    }
    const std::array<FieldValue, 1> reply{
        array_field(DTYPE_INT64, 10U, values.data(), values.size() * sizeof(std::int64_t))};
    reply_op = adm::reply_op(OP_BOX_DOMAIN_STATS);
    reply_payload = encode_reply(OP_BOX_DOMAIN_STATS, 0, reply, "");
}

} // namespace adm
