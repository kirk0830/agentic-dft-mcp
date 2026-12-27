#include "server/point_stencil_rpc.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adm/math/cubic_spline.h"
#include "adm/pw/box_cache.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"
#include "adm/scf/box_hamiltonian.h"
#include "server/box_kernels.h"
#include "server/dispatch_hot.h"
#include "server/field_io.h"

// wave-39/W6-3b（ADR-0085 A3.3 G-A / G-B）：通用点集紧凑 stencil 与径向基表的 server 分发。
// 薄封装：解码 → 校验 → 调既有 C++ 核（`store_point_stencil` / `point_domain_gather` /
// `point_domain_scatter` / `calc_short_box_table` 族）。零新数值公式。
namespace adm {
namespace {

using Complex = std::complex<double>;

[[noreturn]] void reject(const std::string& reason) {
    throw RpcProtocolError(reason);
}

void require_field_count(std::span<const FieldValue> fields, std::size_t expected,
                         std::string_view what) {
    if (fields.size() != expected) {
        reject(std::string(what) + " 字段数不符");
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
        reject(std::string(what) + " 须为 F64");
    }
    return value.real;
}

template <typename T>
std::vector<T> decode_values(const FieldValue& value, std::uint8_t dtype, std::string_view what) {
    if (value.kind != FieldKind::ARRAY || value.array.dtype_code != dtype ||
        value.array.data.size() % sizeof(T) != 0) {
        reject(std::string(what) + " 数组 dtype 与 op 契约不符");
    }
    std::vector<T> values(value.array.data.size() / sizeof(T));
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

FieldValue complex_field(const std::vector<Complex>& values, bool two_dim) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array.dtype_code = DTYPE_COMPLEX128;
    value.array.flags = ARRAY_FLAG_CONTIGUOUS;
    value.array.shape = two_dim
                            ? std::vector<std::uint64_t>{static_cast<std::uint64_t>(values.size())}
                            : std::vector<std::uint64_t>{1U,
                                                         static_cast<std::uint64_t>(values.size())};
    value.array.data.resize(values.size() * sizeof(Complex));
    if (!values.empty()) {
        std::memcpy(value.array.data.data(), values.data(), value.array.data.size());
    }
    return value;
}

FieldValue real_field(const std::vector<double>& values) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array.dtype_code = DTYPE_FLOAT64;
    value.array.flags = ARRAY_FLAG_CONTIGUOUS;
    value.array.shape = {static_cast<std::uint64_t>(values.size())};
    value.array.data.resize(values.size() * sizeof(double));
    if (!values.empty()) {
        std::memcpy(value.array.data.data(), values.data(), value.array.data.size());
    }
    return value;
}

FieldValue integer_field(std::uint64_t number) {
    FieldValue value;
    value.kind = FieldKind::U64;
    value.integer = static_cast<std::int64_t>(number);
    return value;
}

// 点表 token 取回（未知 token / token 槽为空 ⇒ 可恢复 BAD_REQUEST，不抛协议错）。
std::optional<std::shared_ptr<BoxDomainPlan>> token_plan(CpuCalculationContext& context,
                                                         std::uint64_t token, std::string& reason) {
    try {
        const std::shared_ptr<BoxDomainPlan>& plan = point_stencil_plan(context, token);
        if (!plan) {
            reason = "通用点集 stencil token 槽为空";
            return std::nullopt;
        }
        return plan;
    } catch (const std::invalid_argument& error) {
        reason = error.what();
        return std::nullopt;
    }
}

} // namespace

void dispatch_stencil_store(CpuCalculationContext& context, std::span<const FieldValue> fields,
                            std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 3U, "POINT_STENCIL_STORE");
    const std::size_t point_count = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "POINT_STENCIL_STORE"), "npoints"));
    const std::vector<double> weights =
        decode_values<double>(typed_field(fields, 1, FieldKind::ARRAY, "POINT_STENCIL_STORE"),
                              DTYPE_FLOAT64, "weights");
    const std::vector<std::int64_t> base =
        decode_values<std::int64_t>(typed_field(fields, 2, FieldKind::ARRAY, "POINT_STENCIL_STORE"),
                                    DTYPE_INT64, "base_index");
    if (!context.setup_done()) {
        answer_status(OP_POINT_STENCIL_STORE, HOT_STATUS_NOT_READY,
                      "POINT_STENCIL_STORE 须在 SETUP 之后（网格形状/划分未知）", reply_op,
                      reply_payload);
        return;
    }
    if (weights.size() != 24U * point_count || base.size() != 3U * point_count) {
        answer_status(OP_POINT_STENCIL_STORE, HOT_STATUS_BAD_REQUEST,
                      "紧凑表长须为 24·npoints / 3·npoints", reply_op, reply_payload);
        return;
    }
    try {
        const std::uint64_t token = store_point_stencil(context, weights, base, point_count);
        const std::array<FieldValue, 1> reply{integer_field(token)};
        reply_op = adm::reply_op(OP_POINT_STENCIL_STORE);
        reply_payload = encode_reply(OP_POINT_STENCIL_STORE, 0, reply, "");
    } catch (const std::invalid_argument& error) {
        answer_status(OP_POINT_STENCIL_STORE, HOT_STATUS_BAD_REQUEST,
                      std::string("POINT_STENCIL_STORE 拒绝：") + error.what(), reply_op,
                      reply_payload);
    }
}

void dispatch_stencil_gather(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 4U, "POINT_STENCIL_GATHER");
    const std::uint64_t token = unsigned_of(
        typed_field(fields, 0, FieldKind::U64, "POINT_STENCIL_GATHER"), "token");
    const std::size_t ik = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "POINT_STENCIL_GATHER"), "ik"));
    const std::size_t band_count = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 2, FieldKind::U32, "POINT_STENCIL_GATHER"), "nband"));
    const FieldValue& batch_block =
        typed_field(fields, 3, FieldKind::ARRAY, "POINT_STENCIL_GATHER");
    if (!context.setup_done() || ik >= context.nk()) {
        answer_status(OP_POINT_STENCIL_GATHER, HOT_STATUS_NOT_READY,
                      "POINT_STENCIL_GATHER 须在 SETUP 之后且 ik < nk", reply_op, reply_payload);
        return;
    }
    std::string reason;
    const std::optional<std::shared_ptr<BoxDomainPlan>> plan = token_plan(context, token, reason);
    if (!plan) {
        answer_status(OP_POINT_STENCIL_GATHER, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    const std::size_t local_rows = context.map_wave(ik).ngmax;
    const std::array<std::uint64_t, 2> local_shape{band_count, local_rows};
    const std::optional<std::vector<std::uint8_t>> bytes = explicit_input_operand(
        context, batch_block.array, DTYPE_COMPLEX128, local_shape, band_count * local_rows,
        "POINT_STENCIL_GATHER batch", reason);
    if (!bytes) {
        answer_status(OP_POINT_STENCIL_GATHER, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    std::vector<Complex> local_coefficients(band_count * local_rows, Complex{});
    if (!bytes->empty()) {
        std::memcpy(local_coefficients.data(), bytes->data(), bytes->size());
    }
    DenseMatrix coefficients(band_count, local_rows);
    std::copy(local_coefficients.begin(), local_coefficients.end(), coefficients.data());
    const std::size_t point_count = point_plan_count(*plan);
    std::vector<Complex> point_values(band_count * point_count, Complex{});
    try {
        point_domain_gather(context, ik, *plan, coefficients, point_values);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_POINT_STENCIL_GATHER, HOT_STATUS_BAD_REQUEST,
                      std::string("POINT_STENCIL_GATHER 拒绝：") + error.what(), reply_op,
                      reply_payload);
        return;
    }
    const std::array<FieldValue, 1> reply{complex_field(point_values, false)};
    reply_op = adm::reply_op(OP_POINT_STENCIL_GATHER);
    reply_payload = encode_reply(OP_POINT_STENCIL_GATHER, 0, reply, "");
}

void dispatch_stencil_scatter(CpuCalculationContext& context, std::span<const FieldValue> fields,
                              std::uint32_t& reply_op,
                              std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 5U, "POINT_STENCIL_SCATTER");
    const std::uint64_t token = unsigned_of(
        typed_field(fields, 0, FieldKind::U64, "POINT_STENCIL_SCATTER"), "token");
    const std::size_t ik = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "POINT_STENCIL_SCATTER"), "ik"));
    const std::size_t band_count = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 2, FieldKind::U32, "POINT_STENCIL_SCATTER"), "nband"));
    const double scale =
        real_of(typed_field(fields, 3, FieldKind::F64, "POINT_STENCIL_SCATTER"), "scale");
    const std::vector<Complex> point_values =
        decode_values<Complex>(typed_field(fields, 4, FieldKind::ARRAY, "POINT_STENCIL_SCATTER"),
                               DTYPE_COMPLEX128, "point_values");
    if (!context.setup_done() || ik >= context.nk()) {
        answer_status(OP_POINT_STENCIL_SCATTER, HOT_STATUS_NOT_READY,
                      "POINT_STENCIL_SCATTER 须在 SETUP 之后且 ik < nk", reply_op, reply_payload);
        return;
    }
    std::string reason;
    const std::optional<std::shared_ptr<BoxDomainPlan>> plan = token_plan(context, token, reason);
    if (!plan) {
        answer_status(OP_POINT_STENCIL_SCATTER, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                      reply_payload);
        return;
    }
    const std::size_t point_count = point_plan_count(*plan);
    if (point_values.size() != band_count * point_count) {
        answer_status(OP_POINT_STENCIL_SCATTER, HOT_STATUS_BAD_REQUEST,
                      "point_values 长须为 nband·npoints", reply_op, reply_payload);
        return;
    }
    const std::size_t local_rows = context.map_wave(ik).ngmax;
    DenseMatrix applied(band_count, local_rows);
    std::fill(applied.data(), applied.data() + band_count * local_rows, Complex{});
    try {
        point_domain_scatter(context, ik, *plan, point_values, band_count, scale, applied);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_POINT_STENCIL_SCATTER, HOT_STATUS_BAD_REQUEST,
                      std::string("POINT_STENCIL_SCATTER 拒绝：") + error.what(), reply_op,
                      reply_payload);
        return;
    }
    // 逐带按 `assemble_wave_reply`（唯一归并实现）回到全局规范行序，再按带主序拼接。
    std::vector<Complex> reply_values;
    std::size_t rows_total = 0U;
    for (std::size_t band = 0; band < band_count; ++band) {
        const std::vector<Complex> band_local(
            applied.data() + band * local_rows,
            applied.data() + (band + 1U) * local_rows);
        const std::vector<Complex> band_reply = assemble_wave_reply(context, ik, band_local);
        if (band == 0U) {
            rows_total = band_reply.size();
            reply_values.assign(band_count * rows_total, Complex{});
        }
        if (band_reply.size() != rows_total) {
            answer_status(OP_POINT_STENCIL_SCATTER, HOT_STATUS_BAD_REQUEST,
                          "局部 G 行归并尺寸不一致", reply_op, reply_payload);
            return;
        }
        std::copy(band_reply.begin(), band_reply.end(), reply_values.begin() + band * rows_total);
    }
    const std::array<FieldValue, 1> reply{complex_field(reply_values, false)};
    reply_op = adm::reply_op(OP_POINT_STENCIL_SCATTER);
    reply_payload = encode_reply(OP_POINT_STENCIL_SCATTER, 0, reply, "");
}

void dispatch_radial_basis([[maybe_unused]] CpuCalculationContext& context,
                           std::span<const FieldValue> fields, std::uint32_t& reply_op,
                           std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 9U, "RADIAL_BASIS_TABLE");
    const std::size_t quantity = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "RADIAL_BASIS_TABLE"), "quantity"));
    const std::size_t channel_count = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "RADIAL_BASIS_TABLE"), "nchannel"));
    const std::size_t node_count = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 2, FieldKind::U32, "RADIAL_BASIS_TABLE"), "nnodes"));
    const std::vector<double> nodes =
        decode_values<double>(typed_field(fields, 3, FieldKind::ARRAY, "RADIAL_BASIS_TABLE"),
                              DTYPE_FLOAT64, "nodes");
    const std::vector<double> values =
        decode_values<double>(typed_field(fields, 4, FieldKind::ARRAY, "RADIAL_BASIS_TABLE"),
                              DTYPE_FLOAT64, "values");
    const std::vector<std::int64_t> signed_angular =
        decode_values<std::int64_t>(typed_field(fields, 5, FieldKind::ARRAY, "RADIAL_BASIS_TABLE"),
                                    DTYPE_INT64, "angular");
    const double cutoff_radius =
        real_of(typed_field(fields, 6, FieldKind::F64, "RADIAL_BASIS_TABLE"), "cutoff");
    const std::vector<double> radii =
        decode_values<double>(typed_field(fields, 7, FieldKind::ARRAY, "RADIAL_BASIS_TABLE"),
                              DTYPE_FLOAT64, "radii");
    const std::vector<double> unit =
        decode_values<double>(typed_field(fields, 8, FieldKind::ARRAY, "RADIAL_BASIS_TABLE"),
                              DTYPE_FLOAT64, "unit");
    if (quantity > 1U || channel_count == 0U || nodes.size() != node_count ||
        values.size() != channel_count * node_count || unit.size() != 3U * radii.size() ||
        (!signed_angular.empty() && signed_angular.size() != channel_count)) {
        answer_status(OP_RADIAL_BASIS_TABLE, HOT_STATUS_BAD_REQUEST,
                      "RADIAL_BASIS_TABLE 尺寸/通道数/shape 与契约不符", reply_op, reply_payload);
        return;
    }
    std::vector<int> angular;
    angular.reserve(signed_angular.size());
    for (const std::int64_t level : signed_angular) {
        if (level < 0) {
            answer_status(OP_RADIAL_BASIS_TABLE, HOT_STATUS_BAD_REQUEST, "channel_angular 含负数",
                          reply_op, reply_payload);
            return;
        }
        angular.push_back(static_cast<int>(level));
    }
    if (angular.empty() && channel_count != 1U) {
        answer_status(OP_RADIAL_BASIS_TABLE, HOT_STATUS_BAD_REQUEST,
                      "纯径向档（channel_angular 空）须 nchannel == 1", reply_op, reply_payload);
        return;
    }
    try {
        std::vector<std::span<const double>> channel_spans;
        channel_spans.reserve(channel_count);
        for (std::size_t channel = 0; channel < channel_count; ++channel) {
            channel_spans.emplace_back(values.data() + channel * node_count, node_count);
        }
        const CubicSpline1D spline = CubicSpline1D::vector_valued(nodes, channel_spans,
                                                                  SplineBoundary::NOT_A_KNOT);
        const std::size_t rows =
            angular.empty() ? 1U : beta_y_row_count(std::span<const int>(angular));
        std::vector<double> table(rows * radii.size() * (quantity == 0U ? 1U : 3U), 0.0);
        if (quantity == 0U) {
            if (angular.empty()) {
                calc_short_box_table(spline, cutoff_radius, radii, table);
            } else {
                calc_beta_y_table(spline, std::span<const int>(angular), cutoff_radius, radii, unit,
                                  table);
            }
        } else if (angular.empty()) {
            calc_short_gradient_table(spline, cutoff_radius, radii, unit, table);
            if (rows == 1U) {
                // 纯径向核输出 (npoint, 3) 点主序 → 统一 (3·nrows, npoint) 行主序（纯重排）。
                std::vector<double> remapped(table.size(), 0.0);
                for (std::size_t point = 0; point < radii.size(); ++point) {
                    for (std::size_t component = 0; component < 3U; ++component) {
                        remapped[component * radii.size() + point] = table[3U * point + component];
                    }
                }
                table = std::move(remapped);
            }
        } else {
            calc_beta_y_gradient(spline, std::span<const int>(angular), cutoff_radius, radii, unit,
                                 table);
        }
        const std::array<FieldValue, 1> reply{real_field(table)};
        reply_op = adm::reply_op(OP_RADIAL_BASIS_TABLE);
        reply_payload = encode_reply(OP_RADIAL_BASIS_TABLE, 0, reply, "");
    } catch (const std::invalid_argument& error) {
        answer_status(OP_RADIAL_BASIS_TABLE, HOT_STATUS_BAD_REQUEST,
                      std::string("RADIAL_BASIS_TABLE 拒绝：") + error.what(), reply_op,
                      reply_payload);
    }
}

} // namespace adm
