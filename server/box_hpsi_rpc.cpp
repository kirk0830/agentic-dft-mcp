#include "server/box_hpsi_rpc.h"

#include <algorithm>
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
#include "adm/parallel/comm_ops.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/box_force.h"
#include "adm/scf/box_hamiltonian.h"
#include "adm/scf/potential.h"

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

std::vector<double> float64_values(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::ARRAY || value.array.dtype_code != DTYPE_FLOAT64 ||
        value.array.data.size() % sizeof(double) != 0) {
        reject(std::string(what) + " 须为 float64 ARRAY");
    }
    std::vector<double> values(value.array.data.size() / sizeof(double));
    if (!values.empty()) {
        std::memcpy(values.data(), value.array.data.data(), value.array.data.size());
    }
    return values;
}

// ADR-0085 A5.1（W6-1 验收整改）：nspin=2 客户端显式拼接带临时替换驻留 `wfc(ik)` 前缀，
// 析构逐位恢复；防提前 return / 异常路径遗漏恢复。
class WfcPrefixGuard {
public:
    WfcPrefixGuard(std::span<Complex> wfc, std::size_t count,
                   const std::vector<std::uint8_t>& bytes)
        : wfc_(wfc), backup_(wfc.first(count).begin(), wfc.first(count).end()) {
        if (!bytes.empty()) {
            std::memcpy(wfc_.data(), bytes.data(), bytes.size());
        }
    }

    ~WfcPrefixGuard() {
        if (!backup_.empty()) {
            std::memcpy(wfc_.data(), backup_.data(), backup_.size() * sizeof(Complex));
        }
    }

    WfcPrefixGuard(const WfcPrefixGuard&) = delete;
    WfcPrefixGuard& operator=(const WfcPrefixGuard&) = delete;

private:
    std::span<Complex> wfc_;
    std::vector<Complex> backup_;
};

// 解析尾部纯追加的 `(n_rows u32, temp_wfc_rows OPTIONAL_ARRAY)`；`n_rows=0` 时零备份零拷贝。
bool decode_box_wfc_prefix(CpuCalculationContext& context, std::uint32_t request_op,
                           std::span<const FieldValue> fields, std::size_t base, std::size_t ik,
                           std::string_view what, std::size_t& rows,
                           std::vector<std::uint8_t>& local_bytes, std::uint32_t& reply_op,
                           std::vector<std::uint8_t>& reply_payload) {
    const std::string label(what);
    rows = static_cast<std::size_t>(
        unsigned_of(typed_field(fields, base, FieldKind::U32, what), label + " n_rows"));
    const FieldValue& tail = typed_field(fields, base + 1U, FieldKind::OPTIONAL_ARRAY, what);
    if (rows == 0U) {
        if (tail.present) {
            answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                          label + " n_rows=0 时 temp_wfc_rows 须为 None", reply_op,
                          reply_payload);
            return false;
        }
        local_bytes.clear();
        return true;
    }
    if (!tail.present) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      label + " n_rows>0 时 temp_wfc_rows 不得为 None", reply_op,
                      reply_payload);
        return false;
    }
    const std::size_t band = context.nband();
    const std::size_t ng = context.map_wave(ik).ngmax;
    if (ng == 0U || rows > band || context.wfc(ik).size() < rows * ng) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      label + " temp_wfc_rows 行数超过驻留 wfc 容量", reply_op, reply_payload);
        return false;
    }
    const std::array<std::uint64_t, 2> local_shape{rows, ng};
    std::string reason;
    const std::optional<std::vector<std::uint8_t>> bytes = explicit_input_operand(
        context, tail.array, DTYPE_COMPLEX128, local_shape, rows * ng,
        label + " temp_wfc_rows", reason);
    if (!bytes) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return false;
    }
    local_bytes = std::move(*bytes);
    return true;
}

// wave-39/W3-C（ADR-0085 D3）：server 驻留场本地部分和 → 一次 8 double Allreduce → 64 B 标量回复。
// 回复固定顺序：(kinetic, e_sr_box, e_lr, e_kb_box, hartree, xc, band, rho_vxc)。
void dispatch_box_energy(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 8, "BOX_ENERGY");
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_ENERGY"),
                                         "BOX_ENERGY ik");
    const bool kb_spherical =
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "BOX_ENERGY"),
                    "BOX_ENERGY kb_spherical") != 0;
    if (!check_ready(context, static_cast<std::size_t>(ik), OP_BOX_ENERGY, "BOX_ENERGY", reply_op,
                     reply_payload)) {
        return;
    }
    if (!context.potential_ready() || !context.rho_ready()) {
        answer_status(OP_BOX_ENERGY, HOT_STATUS_NOT_READY,
                      "BOX_ENERGY 须在势场与密度就绪（calc_vh_vloc_vxc / rho）之后", reply_op,
                      reply_payload);
        return;
    }
    const std::vector<double> weights =
        float64_values(typed_field(fields, 2, FieldKind::ARRAY, "BOX_ENERGY"),
                       "BOX_ENERGY weights_f64");
    const BoxHpsiLayout layout = decode_layout(fields, 3, "BOX_ENERGY");
    const std::size_t band = context.nband();
    const std::size_t ng = context.map_wave(static_cast<std::size_t>(ik)).ngmax;
    const std::size_t n_density = context.ng_local_density();
    const std::size_t npt_total =
        context.ngrid_x() * context.ngrid_y() * context.ngrid_z();
    const std::span<const double> kinetic = context.kinetic(static_cast<std::size_t>(ik));
    const std::span<const double> evals = context.evals(static_cast<std::size_t>(ik));
    const std::span<const Complex> rho_g = context.rho_g();
    const std::span<const Complex> vloc_lr_g = context.vloc_lr_g();
    const std::span<const Complex> vh_g = context.vh_g();
    const std::span<const double> rho_grid = context.rho_grid();
    const std::span<const double> vxc_grid = context.vxc_grid();
    if (weights.size() != band || !layout_sizes_valid(layout, context) || band < 1 || ng < 1 ||
        context.wfc(static_cast<std::size_t>(ik)).size() < band * ng || kinetic.size() != ng ||
        evals.size() < band || rho_g.size() != n_density || vloc_lr_g.size() != n_density ||
        vh_g.size() != n_density || rho_grid.size() != vxc_grid.size() || npt_total == 0) {
        answer_status(OP_BOX_ENERGY, HOT_STATUS_BAD_REQUEST,
                      "BOX_ENERGY 权重/布局或驻留场尺寸与当前 context 不符", reply_op, reply_payload);
        return;
    }
    std::size_t wfc_rows = 0U;
    std::vector<std::uint8_t> wfc_bytes;
    if (!decode_box_wfc_prefix(context, OP_BOX_ENERGY, fields, 6U, static_cast<std::size_t>(ik),
                             "BOX_ENERGY", wfc_rows, wfc_bytes, reply_op, reply_payload)) {
        return;
    }
    std::array<double, 8> local{};
    try {
        std::optional<WfcPrefixGuard> wfc_guard;
        if (wfc_rows != 0U) {
            wfc_guard.emplace(context.wfc(static_cast<std::size_t>(ik)), wfc_rows * ng,
                               wfc_bytes);
        }
        const std::shared_ptr<BoxDomainPlan> plan = ensure_box_domain_plan(context);
        const std::span<Complex> wfc = context.wfc(static_cast<std::size_t>(ik));
        DenseMatrix coeff_view(band, ng, ng,
                               std::span<Complex>(wfc.data(), band * ng));
        DenseMatrix applied_sr(band, ng);
        DenseMatrix applied_kb(band, ng);
        std::fill(applied_sr.data(), applied_sr.data() + band * ng, Complex{});
        box_domain_sr_apply(context, static_cast<std::size_t>(ik), plan, coeff_view, applied_sr);
        std::fill(applied_kb.data(), applied_kb.data() + band * ng, Complex{});
        box_domain_kb_apply(context, static_cast<std::size_t>(ik), kb_spherical, layout, plan,
                            coeff_view, applied_kb);
        for (std::size_t band_idx = 0; band_idx < band; ++band_idx) {
            const double weight = weights[band_idx];
            if (weight == 0.0) {
                continue;
            }
            double kinetic_band = 0.0;
            double sr_rayleigh = 0.0;
            double kb_rayleigh = 0.0;
            for (std::size_t j = 0; j < ng; ++j) {
                const Complex psi = wfc[band_idx * ng + j];
                kinetic_band += kinetic[j] * std::norm(psi);
                sr_rayleigh += std::real(std::conj(psi) * applied_sr.data()[band_idx * ng + j]);
                kb_rayleigh += std::real(std::conj(psi) * applied_kb.data()[band_idx * ng + j]);
            }
            local[0] += weight * kinetic_band;
            local[1] += weight * sr_rayleigh;
            local[3] += weight * kb_rayleigh;
            local[6] += weight * evals[band_idx];
        }
        const double volume = context.volume();
        double lr_partial = 0.0;
        double h_partial = 0.0;
        for (std::size_t i = 0; i < n_density; ++i) {
            lr_partial += std::real(std::conj(rho_g[i]) * vloc_lr_g[i]);
            h_partial += std::real(std::conj(rho_g[i]) * vh_g[i]);
        }
        local[2] = volume * lr_partial;
        local[4] = 0.5 * volume * h_partial;
        std::vector<double> exc(rho_grid.size());
        std::vector<double> vxc_tmp(rho_grid.size());
        calc_exc_vxc_pz(rho_grid, exc, vxc_tmp);
        const double per_point = volume / static_cast<double>(npt_total);
        double xc_partial = 0.0;
        double rho_vxc_partial = 0.0;
        for (std::size_t point = 0; point < rho_grid.size(); ++point) {
            xc_partial += rho_grid[point] * exc[point];
            rho_vxc_partial += rho_grid[point] * vxc_grid[point];
        }
        local[5] = per_point * xc_partial;
        local[7] = per_point * rho_vxc_partial;
    } catch (const std::exception& exc) {
        answer_status(OP_BOX_ENERGY, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_ENERGY 盒能量核拒绝：") + exc.what(), reply_op,
                      reply_payload);
        return;
    }
    std::array<double, 8> global{};
    allreduce(context.comm(), local.data(), global.data(), global.size());
    const std::array<FieldValue, 1> reply{
        array_field(DTYPE_FLOAT64, global.size(), global.data(), global.size() * sizeof(double))};
    reply_op = adm::reply_op(OP_BOX_ENERGY);
    reply_payload = encode_reply(OP_BOX_ENERGY, 0, reply, "");
}

// wave-39/W4-2（ADR-0085 D4）：盒自洽力 server 计算（与 threads 绑定同一 C++ 核
// `calc_box_hamiltonian_forces`：属主空间分治 SR/KB 单次小向量 allreduce + LR/Ewald 各自归约）。
// 请求不携带任何大场（只 ik/kb_spherical/带权小数组/布局三表/alpha）；回复仅 (3·natom,) f64。
void dispatch_box_forces(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 9, "BOX_FORCES");
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_FORCES"),
                                         "BOX_FORCES ik");
    const bool kb_spherical =
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "BOX_FORCES"),
                    "BOX_FORCES kb_spherical") != 0;
    if (!check_ready(context, static_cast<std::size_t>(ik), OP_BOX_FORCES, "BOX_FORCES", reply_op,
                     reply_payload)) {
        return;
    }
    if (!context.potential_ready() || !context.rho_ready()) {
        answer_status(OP_BOX_FORCES, HOT_STATUS_NOT_READY,
                      "BOX_FORCES 须在势场与密度就绪（calc_vh_vloc_vxc / rho）之后", reply_op,
                      reply_payload);
        return;
    }
    const std::vector<double> weights =
        float64_values(typed_field(fields, 2, FieldKind::ARRAY, "BOX_FORCES"),
                       "BOX_FORCES weights_f64");
    const BoxHpsiLayout layout = decode_layout(fields, 3, "BOX_FORCES");
    const double alpha = real_of(typed_field(fields, 6, FieldKind::F64, "BOX_FORCES"),
                                 "BOX_FORCES alpha");
    const std::size_t natom = context.forces_natom();
    if (!layout_sizes_valid(layout, context) || weights.size() > context.nband() ||
        natom == 0U) {
        answer_status(OP_BOX_FORCES, HOT_STATUS_BAD_REQUEST,
                      "BOX_FORCES 权重/布局或驻留 meta 与当前 context 不符", reply_op,
                      reply_payload);
        return;
    }
    std::size_t wfc_rows = 0U;
    std::vector<std::uint8_t> wfc_bytes;
    if (!decode_box_wfc_prefix(context, OP_BOX_FORCES, fields, 7U, static_cast<std::size_t>(ik),
                             "BOX_FORCES", wfc_rows, wfc_bytes, reply_op, reply_payload)) {
        return;
    }
    std::vector<double> force(3U * natom, 0.0);
    try {
        std::optional<WfcPrefixGuard> wfc_guard;
        if (wfc_rows != 0U) {
            wfc_guard.emplace(context.wfc(static_cast<std::size_t>(ik)),
                               wfc_rows * context.map_wave(static_cast<std::size_t>(ik)).ngmax,
                               wfc_bytes);
        }
        const BoxForceStatus status = calc_box_hamiltonian_forces(
            context, static_cast<std::size_t>(ik), kb_spherical, layout, weights, alpha,
            std::span<double>(force.data(), force.size()));
        if (status != BoxForceStatus::OK) {
            answer_status(OP_BOX_FORCES, HOT_STATUS_BAD_REQUEST,
                          "BOX_FORCES 盒力核拒绝输入（status=" +
                              std::to_string(static_cast<int>(status)) + "）",
                          reply_op, reply_payload);
            return;
        }
    } catch (const std::exception& exc) {
        answer_status(OP_BOX_FORCES, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_FORCES 盒力核拒绝：") + exc.what(), reply_op,
                      reply_payload);
        return;
    }
    const std::array<FieldValue, 1> reply{
        array_field(DTYPE_FLOAT64, force.size(), force.data(), force.size() * sizeof(double))};
    reply_op = adm::reply_op(OP_BOX_FORCES);
    reply_payload = encode_reply(OP_BOX_FORCES, 0, reply, "");
}

// wave-39/W5（ADR-0085 D5）：盒自洽应力三成分 server 计算（与 threads 绑定同一 C++ 核
// `calc_box_stress_parts`：SR/KB 单次 12 元小向量 allreduce + S_lr 逐物种 canonical 归约）。
// 请求只带 ik/kb_spherical/带权小数组/布局三表；回复仅 18 个 float64（[S_sr, S_kb, S_lr]）。
void dispatch_box_stress(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    require_field_count(fields, 8, "BOX_STRESS");
    const std::uint64_t ik = unsigned_of(typed_field(fields, 0, FieldKind::U32, "BOX_STRESS"),
                                         "BOX_STRESS ik");
    const bool kb_spherical =
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "BOX_STRESS"),
                    "BOX_STRESS kb_spherical") != 0;
    if (!check_ready(context, static_cast<std::size_t>(ik), OP_BOX_STRESS, "BOX_STRESS", reply_op,
                     reply_payload)) {
        return;
    }
    if (!context.potential_ready() || !context.rho_ready() || !context.stress_ready() ||
        !context.pwproj_ready()) {
        answer_status(OP_BOX_STRESS, HOT_STATUS_NOT_READY,
                      "BOX_STRESS 须在势场/密度/应力 staging（allocate_stress + "
                      "init_stress_staging）与 pwproj 就绪之后",
                      reply_op, reply_payload);
        return;
    }
    const std::vector<double> weights =
        float64_values(typed_field(fields, 2, FieldKind::ARRAY, "BOX_STRESS"),
                       "BOX_STRESS weights_f64");
    const BoxHpsiLayout layout = decode_layout(fields, 3, "BOX_STRESS");
    if (!layout_sizes_valid(layout, context) || weights.size() > context.nband()) {
        answer_status(OP_BOX_STRESS, HOT_STATUS_BAD_REQUEST,
                      "BOX_STRESS 权重/布局或驻留 meta 与当前 context 不符", reply_op,
                      reply_payload);
        return;
    }
    std::size_t wfc_rows = 0U;
    std::vector<std::uint8_t> wfc_bytes;
    if (!decode_box_wfc_prefix(context, OP_BOX_STRESS, fields, 6U, static_cast<std::size_t>(ik),
                             "BOX_STRESS", wfc_rows, wfc_bytes, reply_op, reply_payload)) {
        return;
    }
    std::vector<double> total(6, 0.0);
    std::vector<double> short_part(6, 0.0);
    std::vector<double> kb_part(6, 0.0);
    std::vector<double> long_part(6, 0.0);
    try {
        std::optional<WfcPrefixGuard> wfc_guard;
        if (wfc_rows != 0U) {
            wfc_guard.emplace(context.wfc(static_cast<std::size_t>(ik)),
                               wfc_rows * context.map_wave(static_cast<std::size_t>(ik)).ngmax,
                               wfc_bytes);
        }
        const BoxForceStatus status = calc_box_stress_parts(
            context, static_cast<std::size_t>(ik), kb_spherical, layout, weights,
            std::span<double>(total.data(), total.size()),
            std::span<double>(short_part.data(), short_part.size()),
            std::span<double>(kb_part.data(), kb_part.size()),
            std::span<double>(long_part.data(), long_part.size()));
        if (status != BoxForceStatus::OK) {
            answer_status(OP_BOX_STRESS, HOT_STATUS_BAD_REQUEST,
                          "BOX_STRESS 盒应力核拒绝输入（status=" +
                              std::to_string(static_cast<int>(status)) + "）",
                          reply_op, reply_payload);
            return;
        }
    } catch (const std::exception& exc) {
        answer_status(OP_BOX_STRESS, HOT_STATUS_BAD_REQUEST,
                      std::string("BOX_STRESS 盒应力核拒绝：") + exc.what(), reply_op,
                      reply_payload);
        return;
    }
    std::array<double, 18> packed{};
    for (std::size_t component = 0; component < 6U; ++component) {
        packed[component] = short_part[component];
        packed[6U + component] = kb_part[component];
        packed[12U + component] = long_part[component];
    }
    const std::array<FieldValue, 1> reply{
        array_field(DTYPE_FLOAT64, packed.size(), packed.data(), packed.size() * sizeof(double))};
    reply_op = adm::reply_op(OP_BOX_STRESS);
    reply_payload = encode_reply(OP_BOX_STRESS, 0, reply, "");
}

} // namespace adm
