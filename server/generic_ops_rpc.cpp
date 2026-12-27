#include "server/generic_ops_rpc.h"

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

#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"
#include "adm/scf/box_force.h"
#include "adm/scf/potential.h"
#include "adm/scf/quadratic_contract.h"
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
    const bool array_present = value.kind == FieldKind::ARRAY ||
                               (value.kind == FieldKind::OPTIONAL_ARRAY && value.present);
    if (!array_present || value.array.dtype_code != dtype ||
        value.array.data.size() % sizeof(T) != 0) {
        reject(std::string(what) + " 数组 dtype 与 op 契约不符");
    }
    std::vector<T> values(value.array.data.size() / sizeof(T));
    if (!values.empty()) {
        std::memcpy(values.data(), value.array.data.data(), value.array.data.size());
    }
    return values;
}

FieldValue array_field(const std::vector<double>& values) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array.dtype_code = DTYPE_FLOAT64;
    value.array.flags = ARRAY_FLAG_CONTIGUOUS;
    value.array.shape = {values.size()};
    value.array.data.resize(values.size() * sizeof(double));
    if (!values.empty()) {
        std::memcpy(value.array.data.data(), values.data(), value.array.data.size());
    }
    return value;
}

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, message);
}

} // namespace

// 全量 replicated 显式输入：各 rank 本地收缩结果相同，不额外 allreduce（ADR-0085 A3.3 G-C）。
void dispatch_quadratic_contract([[maybe_unused]] CpuCalculationContext& context,
                                 std::span<const FieldValue> fields,
                                 std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 10U, "QUADRATIC_CONTRACT");
    const std::size_t nband = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "QUADRATIC_CONTRACT"), "nband"));
    const std::size_t natom = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "QUADRATIC_CONTRACT"), "natom"));
    const std::size_t ncomp = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 2, FieldKind::U32, "QUADRATIC_CONTRACT"), "ncomp"));
    const double normalization =
        real_of(typed_field(fields, 3, FieldKind::F64, "QUADRATIC_CONTRACT"), "normalization");
    const std::vector<double> block_data =
        decode_values<double>(typed_field(fields, 4, FieldKind::ARRAY, "QUADRATIC_CONTRACT"),
                              DTYPE_FLOAT64, "block_data");
    const std::vector<std::int64_t> signed_offsets =
        decode_values<std::int64_t>(typed_field(fields, 5, FieldKind::ARRAY, "QUADRATIC_CONTRACT"),
                                    DTYPE_INT64, "block_offsets");
    const std::vector<std::int64_t> signed_columns = decode_values<std::int64_t>(
        typed_field(fields, 6, FieldKind::ARRAY, "QUADRATIC_CONTRACT"), DTYPE_INT64,
        "atom_of_column");
    const std::vector<double> band_weights =
        decode_values<double>(typed_field(fields, 7, FieldKind::ARRAY, "QUADRATIC_CONTRACT"),
                              DTYPE_FLOAT64, "band_weights");
    const std::vector<Complex> projection =
        decode_values<Complex>(typed_field(fields, 8, FieldKind::ARRAY, "QUADRATIC_CONTRACT"),
                               DTYPE_COMPLEX128, "projection");
    const std::vector<Complex> projection_gradient =
        decode_values<Complex>(typed_field(fields, 9, FieldKind::ARRAY, "QUADRATIC_CONTRACT"),
                               DTYPE_COMPLEX128, "projection_gradient");

    if (signed_offsets.empty() || signed_offsets[0] != 0 ||
        (ncomp > 0U &&
         (signed_columns.empty() ||
          signed_offsets.back() != static_cast<std::int64_t>(signed_columns.size())))) {
        answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "块偏移或列归属表不合法",
                      reply_op, reply_payload);
        return;
    }
    if (ncomp == 0U && !signed_columns.empty() &&
        signed_offsets.back() != static_cast<std::int64_t>(signed_columns.size())) {
        answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "块偏移或列归属表不合法",
                      reply_op, reply_payload);
        return;
    }
    std::vector<std::size_t> block_offsets;
    std::vector<std::int32_t> atom_of_column;
    std::vector<std::span<const double>> blocks;
    block_offsets.reserve(signed_offsets.size());
    atom_of_column.reserve(signed_columns.size());
    blocks.reserve(signed_offsets.size() - 1U);
    std::size_t cursor = 0U;
    for (std::size_t block = 0; block + 1U < signed_offsets.size(); ++block) {
        if (signed_offsets[block + 1U] < signed_offsets[block]) {
            answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "block_offsets 非降序被破坏",
                          reply_op, reply_payload);
            return;
        }
        const std::size_t width =
            static_cast<std::size_t>(signed_offsets[block + 1U] - signed_offsets[block]);
        if (cursor + width * width > block_data.size()) {
            answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "block_data 长度不足",
                          reply_op, reply_payload);
            return;
        }
        blocks.push_back({block_data.data() + cursor, width * width});
        cursor += width * width;
        block_offsets.push_back(static_cast<std::size_t>(signed_offsets[block]));
    }
    if (cursor != block_data.size()) {
        answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "block_data 长度与块宽不符",
                      reply_op, reply_payload);
        return;
    }
    block_offsets.push_back(static_cast<std::size_t>(signed_offsets.back()));
    for (const std::int64_t column : signed_columns) {
        if (column < 0 || column >= static_cast<std::int64_t>(natom)) {
            answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "atom_of_column 越界",
                          reply_op, reply_payload);
            return;
        }
        atom_of_column.push_back(static_cast<std::int32_t>(column));
    }
    const std::size_t rank = static_cast<std::size_t>(signed_offsets.back());
    if (band_weights.size() != nband || projection.size() != nband * rank ||
        (ncomp > 0U &&
         (signed_columns.size() != rank ||
          projection_gradient.size() != ncomp * nband * rank))) {
        answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "操作数形状与 nband/ncomp 不符",
                      reply_op, reply_payload);
        return;
    }

    std::vector<double> result;
    if (ncomp == 0U) {
        result.resize(1U, 0.0);
        const BoxForceStatus status = calc_quadratic_form_value(
            projection, blocks, block_offsets, band_weights, normalization, result);
        if (status != BoxForceStatus::OK) {
            answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "二次型能量核拒绝输入",
                          reply_op, reply_payload);
            return;
        }
    } else {
        result.resize(natom * ncomp, 0.0);
        const BoxForceStatus status = calc_quadratic_force_contraction(
            projection, projection_gradient, blocks, block_offsets, atom_of_column, band_weights,
            normalization, natom, result, ncomp);
        if (status != BoxForceStatus::OK) {
            answer_status(OP_QUADRATIC_CONTRACT, HOT_STATUS_BAD_REQUEST, "二次型导数核拒绝输入",
                          reply_op, reply_payload);
            return;
        }
    }
    const std::array<FieldValue, 1> reply{array_field(result)};
    reply_op = adm::reply_op(OP_QUADRATIC_CONTRACT);
    reply_payload = encode_reply(OP_QUADRATIC_CONTRACT, 0, reply, "");
}

// P>1：field_g / form_factor 经 explicit_input_operand 按 rank 本地 G 块拼接；g_cart 驻留侧生成。
void dispatch_field_form_factor(CpuCalculationContext& context, std::span<const FieldValue> fields,
                                std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 7U, "FIELD_FORM_FACTOR");
    const std::size_t natom = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "FIELD_FORM_FACTOR"), "natom"));
    const double volume =
        real_of(typed_field(fields, 1, FieldKind::F64, "FIELD_FORM_FACTOR"), "volume");
    const double normalization =
        real_of(typed_field(fields, 2, FieldKind::F64, "FIELD_FORM_FACTOR"), "normalization");
    const std::vector<std::int64_t> atom_indices = decode_values<std::int64_t>(
        typed_field(fields, 3, FieldKind::ARRAY, "FIELD_FORM_FACTOR"), DTYPE_INT64, "atom_indices");
    const FieldValue& field_block = typed_field(fields, 4, FieldKind::ARRAY, "FIELD_FORM_FACTOR");
    const FieldValue& form_block = typed_field(fields, 5, FieldKind::ARRAY, "FIELD_FORM_FACTOR");
    const FieldValue& positions_block =
        typed_field(fields, 6, FieldKind::OPTIONAL_ARRAY, "FIELD_FORM_FACTOR");

    const std::size_t nsubset = atom_indices.size();
    std::vector<double> subset_positions;
    if (positions_block.present) {
        subset_positions = decode_values<double>(positions_block, DTYPE_FLOAT64, "subset_positions");
        if (subset_positions.size() != 3U * nsubset) {
            answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_BAD_REQUEST,
                          "subset_positions 长度与 atom_indices 不符", reply_op, reply_payload);
            return;
        }
    } else {
        if (!context.forces_ready()) {
            answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_NOT_READY,
                          "server 驻留 positions 未就绪且未提供 subset_positions", reply_op,
                          reply_payload);
            return;
        }
        const std::span<const double> resident_positions = context.positions();
        if (resident_positions.size() != 3U * natom) {
            answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_NOT_READY,
                          "server 驻留 positions 未就绪且未提供 subset_positions", reply_op,
                          reply_payload);
            return;
        }
        subset_positions.reserve(3U * nsubset);
        for (const std::int64_t atom : atom_indices) {
            if (atom < 0 || atom >= static_cast<std::int64_t>(natom)) {
                answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_BAD_REQUEST, "atom_indices 越界",
                              reply_op, reply_payload);
                return;
            }
            const std::size_t row = static_cast<std::size_t>(atom) * 3U;
            subset_positions.push_back(resident_positions[row]);
            subset_positions.push_back(resident_positions[row + 1U]);
            subset_positions.push_back(resident_positions[row + 2U]);
        }
    }

    const std::size_t ng_local = context.ng_local_density();
    const std::array<std::uint64_t, 1> local_shape{ng_local};
    std::string reason;
    const std::optional<std::vector<std::uint8_t>> field_bytes = explicit_input_operand(
        context, field_block.array, DTYPE_COMPLEX128, local_shape, ng_local, "FIELD_FORM_FACTOR field_g",
        reason);
    if (!field_bytes) {
        answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const std::optional<std::vector<std::uint8_t>> form_bytes = explicit_input_operand(
        context, form_block.array, DTYPE_COMPLEX128, local_shape, ng_local,
        "FIELD_FORM_FACTOR form_factor", reason);
    if (!form_bytes) {
        answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    std::vector<double> g_cart(3U * ng_local, 0.0);
    std::vector<double> g_squared(ng_local, 0.0);
    std::vector<double> kinetic(ng_local, 0.0);
    calc_g_squared_kinetic(context.map_density(),
                           std::span<const double, 9U>(context.reciprocal().data(), 9U), g_cart,
                           g_squared, kinetic);

    std::vector<double> work(3U * nsubset, 0.0);
    std::vector<double> part(3U * nsubset, 0.0);
    std::vector<double> energy(1U, 0.0);
    const FormFactorForceStatus status = calc_field_form_factor(
        context.comm(), subset_positions, g_cart,
        {reinterpret_cast<const Complex*>(field_bytes->data()), field_bytes->size() / sizeof(Complex)},
        {reinterpret_cast<const Complex*>(form_bytes->data()), form_bytes->size() / sizeof(Complex)},
        volume, normalization, work, part, energy);
    if (status != FormFactorForceStatus::OK) {
        answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_BAD_REQUEST, "形式因子核拒绝输入", reply_op,
                      reply_payload);
        return;
    }
    std::vector<double> result(3 * natom + 1, 0.0);
    for (std::size_t row = 0; row < nsubset; ++row) {
        const std::int64_t atom = atom_indices[row];
        if (atom < 0 || atom >= static_cast<std::int64_t>(natom)) {
            answer_status(OP_FIELD_FORM_FACTOR, HOT_STATUS_BAD_REQUEST, "atom_indices 越界",
                          reply_op, reply_payload);
            return;
        }
        for (std::size_t component = 0; component < 3U; ++component) {
            result[3U * static_cast<std::size_t>(atom) + component] += part[3U * row + component];
        }
    }
    result[3U * natom] = energy[0];
    const std::array<FieldValue, 1> reply{array_field(result)};
    reply_op = adm::reply_op(OP_FIELD_FORM_FACTOR);
    reply_payload = encode_reply(OP_FIELD_FORM_FACTOR, 0, reply, "");
}

} // namespace adm
