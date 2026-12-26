#include "server/dispatch_hot.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fftw3.h>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"
#include "adm/scf/davidson.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/forces.h"
#include "adm/scf/linear_algebra.h"
#include "adm/scf/rayleigh_ritz.h"

#include "server/box_hpsi_rpc.h"
#include "server/generic_ops_rpc.h"
#include "server/point_stencil_rpc.h"
#include "server/box_kernels.h"
#include "server/field_io.h"

// M2c：热点 op dispatch。契约、None 哨兵语义、状态码分带与**逐项校验镜像清单**见
// `server/dispatch_hot.h` 头注释（本文件逐条实现清单里的 K1–K4 / E1–E5 / H1–H3 / R1–R2 /
// A1 / P1–P5 / V1 / G1–G8 / F1–F7）。
//
// 铁律（ADR-0041 D4 + M2c 反目标）：**零新增数值/fusion/归约**——本文件只做「解码字段 →
// 校验 → 借用/临时视图 → 调既有 `context_*` 包装 → 编码回复」。核（hpsi/Davidson/RR/forces/
// FFT）内部归约已建全，此处不得出现任何**数值**集合通信（FETCH_METADATA 的 allgather 与
// M2d 显式操作数的 scatterv 都是纯数据搬运/布局，不是归约）。
//
// M2d（本卡）：M2c interim 对 P>1 显式 per-rank 操作数的**一刀切拒绝已解锁**——输入操作数改走
// `server/field_io.h` 的通用路径（client 发 rank 序分段的 1-D 整块 → `scatterv` 分发到各 rank
// 本地缓冲，总元素数由 allgather 校验）；输出操作数在 P>1 仍可恢复拒绝（reply 是 void，没有
// 回传通道，导流 None 驻留视图 + FETCH_FIELD）。None 哨兵路径与 P=1 语义**逐字不变**。
namespace adm {
namespace {

using Complex = std::complex<double>;

//: bool 数组块按 1 字节/元素编码（codec dtype_code=5）；`std::span<bool>` 是包装的形参契约。
static_assert(sizeof(bool) == 1, "bool 数组块按 1 字节/元素编码");
//: `prepare_*` / `context_forces` 的 `std::span<const int>` 形参要求 int 是 32 位。
static_assert(sizeof(int) == sizeof(std::int32_t), "int 必须是 32 位（forces/prepare 形参契约）");

// 结构不符（字段数/字段种类/数组 dtype）→ 协议错误（fail-fast，与 M2b 同口径）。
[[noreturn]] void reject(const std::string& reason) {
    throw RpcProtocolError(reason);
}

// ---- 字段读取（与 `dispatch_control.cpp` 的同类助手同形；两文件各自 server 局部） --------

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

double real_of(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::F64) {
        reject(std::string(what) + " 字段种类与 op 契约不符");
    }
    return value.real;
}

//: 显式数组字段（ARRAY 种类；None 哨兵走 `optional_array` 分支，不在本助手）。
const ArrayBlock& array_of(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::ARRAY) {
        reject(std::string(what) + " 需要显式数组（None 哨兵不适用于本字段）");
    }
    return value.array;
}

void require_dtype(const ArrayBlock& block, std::uint8_t dtype_code, std::string_view what) {
    if (block.dtype_code != dtype_code) {
        reject(std::string(what) + " 的数组 dtype 与 op 契约不符");
    }
}

std::size_t element_count(const ArrayBlock& block) noexcept {
    switch (block.dtype_code) {
    case DTYPE_COMPLEX128:
        return block.data.size() / 16;
    case DTYPE_INT32:
        return block.data.size() / 4;
    case DTYPE_UINT8:
    case DTYPE_BOOL:
        return block.data.size();
    default: // float64 / int64：8 字节
        return block.data.size() / 8;
    }
}

template <typename Value>
std::vector<Value> block_values(const ArrayBlock& block, std::uint8_t dtype_code,
                                std::string_view what) {
    require_dtype(block, dtype_code, what);
    std::vector<Value> values(element_count(block));
    if (!values.empty()) {
        std::memcpy(values.data(), block.data.data(), values.size() * sizeof(Value));
    }
    return values;
}

template <typename Value>
std::vector<Value> values_of(const FieldValue& value, std::uint8_t dtype_code,
                             std::string_view what) {
    return block_values<Value>(array_of(value, what), dtype_code, what);
}

//: 形状是否是给定的定长形状（元素数/维度与驻留态推导值比对）。
bool shape_is(const ArrayBlock& block, std::initializer_list<std::uint64_t> shape) noexcept {
    return block.shape.size() == shape.size() &&
           std::equal(shape.begin(), shape.end(), block.shape.begin());
}

// ---- 回复信封 ------------------------------------------------------------------------

void answer_result(std::uint32_t request_op, std::span<const FieldValue> fields,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, 0, fields, "");
}

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, message);
}

//: 核状态原样透传（值域 0..6，与 `HOT_STATUS_*` 的 0x0100 起不相交）。
template <typename Status>
void answer_kernel_status(std::uint32_t request_op, std::string_view kernel, Status status,
                          std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const int code = static_cast<int>(status);
    answer_status(request_op, static_cast<std::uint32_t>(code),
                  std::string(kernel) + " 内核返回状态 " + std::to_string(code), reply_op,
                  reply_payload);
}

void answer_success(std::uint32_t request_op, std::uint32_t& reply_op,
                    std::vector<std::uint8_t>& reply_payload) {
    answer_result(request_op, {}, reply_op, reply_payload);
}

// ---- 出站数组块 ------------------------------------------------------------------------

template <typename Value>
ArrayBlock block_of(std::uint8_t dtype_code, std::initializer_list<std::uint64_t> shape,
                    const Value* data, std::size_t count) {
    ArrayBlock block;
    block.dtype_code = dtype_code;
    block.flags = ARRAY_FLAG_CONTIGUOUS;
    block.shape.assign(shape.begin(), shape.end());
    block.data.resize(count * sizeof(Value));
    if (count != 0) {
        std::memcpy(block.data.data(), data, block.data.size());
    }
    return block;
}

FieldValue array_field(ArrayBlock block) {
    FieldValue value;
    value.kind = FieldKind::ARRAY;
    value.present = true;
    value.array = std::move(block);
    return value;
}

FieldValue uint32_field(std::size_t value) {
    FieldValue field;
    field.kind = FieldKind::U32;
    field.integer = static_cast<std::int64_t>(value);
    return field;
}

FieldValue uint64_field(std::uint64_t value) {
    FieldValue field;
    field.kind = FieldKind::U64;
    field.integer = static_cast<std::int64_t>(value);
    return field;
}

FieldValue float64_field(double value) {
    FieldValue field;
    field.kind = FieldKind::F64;
    field.real = value;
    return field;
}

// ---- 驻留态查询 ------------------------------------------------------------------------

//: K2：第 ik 个 k 的本 rank 球内行数（= 包装里 `map_wave(ik).ngmax`）。
std::size_t wave_count(const CpuCalculationContext& context, std::size_t ik) {
    return context.map_wave(ik).ngmax;
}

//: K3：density 布局的本 rank slab 元素数（`nplane_local·nx·ny`）。
std::size_t slab_count(const CpuCalculationContext& context) {
    return context.nplane_local() * context.ngrid_x() * context.ngrid_y();
}

//: K4：输入/输出不得别名（别名会让核读到已写坏的数据，属静默错）。
bool overlaps(const Complex* left, std::size_t left_count, const Complex* right,
              std::size_t right_count) noexcept {
    const std::uintptr_t left_begin = reinterpret_cast<std::uintptr_t>(left);
    const std::uintptr_t right_begin = reinterpret_cast<std::uintptr_t>(right);
    return left_begin < right_begin + right_count * sizeof(Complex) &&
           right_begin < left_begin + left_count * sizeof(Complex);
}

//: 驻留缓冲前缀借用视图（count 由 op 契约给出；调用点已校验就绪态）。
std::span<Complex> resident_prefix(std::span<Complex> buffer, std::size_t count) {
    assert(buffer.size() >= count && "借用视图超出驻留缓冲");
    return buffer.first(count);
}

std::span<Complex> resident_prefix(Buffer<Complex>& buffer, std::size_t count) {
    return resident_prefix(std::span<Complex>(buffer.data(), buffer.size()), count);
}

std::size_t per_rank_wave_max(const CpuCalculationContext& context) {
    std::size_t largest = 0;
    for (std::size_t ik = 0; ik < context.nk(); ++ik) {
        largest = std::max(largest, wave_count(context, ik));
    }
    return largest;
}

//: 显式 per-rank 操作数的形状 = (…, 本 rank 的 ng_w / slab / 球长)，**逐 rank 不同**，而单个
//: client 只能发一份 ⇒ P=1 时可严格镜像形状，P>1 时改由 `server/field_io.h` 的通用路径表达：
//: client 把各 rank 段按 rank 序首尾拼接成 1-D 整块，服务端 allgather 校验总元素数后用
//: `scatterv` 分发到各 rank 本地缓冲（ADR-0041 D3/D7）。
//: **输出**操作数在 P>1 没有回传通道（这些 op 的 reply 是 void，数据只能走 FETCH_FIELD），
//: 故仍做确定性拒绝 —— 判定只依赖 `comm().size()` 与字段是否存在，各 rank 必然一致，不会
//: 出现 rank0/worker 判定分叉的半边更新。
bool parallel_operands(const CpuCalculationContext& context) noexcept {
    return context.comm().size() > 1;
}

//: P>1 显式**输入**操作数：通用路径取回本 rank 段（失败时 reason 为可恢复拒绝文案）。
std::optional<std::vector<std::uint8_t>>
parallel_input_operand(CpuCalculationContext& context, const ArrayBlock& block,
                       std::uint8_t dtype_code, std::span<const std::uint64_t> local_shape,
                       std::size_t local_elements, std::string_view what, std::string& reason) {
    return explicit_input_operand(context, block, dtype_code, local_shape, local_elements, what,
                                  reason);
}

//: P>1 段字节 → 本地 `Complex` 缓冲（`scatterv` 后段长必等于 local_elements）。
void copy_parallel_segment(const std::vector<std::uint8_t>& bytes, std::span<Complex> target) {
    assert(bytes.size() == target.size() * sizeof(Complex) && "scatterv 段长与本地期望不符");
    std::memcpy(target.data(), bytes.data(), bytes.size());
}

// ---- 0x0200 EIGENSOLVE -----------------------------------------------------------------

void dispatch_eigensolve(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "EIGENSOLVE ik");
    const std::uint64_t nband = unsigned_of(fields[1], "EIGENSOLVE nband");
    const double tolerance = real_of(fields[2], "EIGENSOLVE tol");
    const std::uint64_t max_iterations = unsigned_of(fields[3], "EIGENSOLVE max_iterations");
    const std::uint64_t expansion = unsigned_of(fields[4], "EIGENSOLVE expansion");
    const std::uint64_t max_subspace = unsigned_of(fields[5], "EIGENSOLVE max_subspace");
    const double residual_tolerance = real_of(fields[6], "EIGENSOLVE residual_tolerance");
    // K1：驻留就绪态 + ik 范围（包装内 assert 在 Release 失效 ⇒ 必须先挡住）。
    if (!context.eigensolve_ready() || !context.kb_ready()) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_NOT_READY,
                      "EIGENSOLVE 须在 PREPARE_EIGENSOLVE + PREPARE_KB 之后", reply_op,
                      reply_payload);
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_NOT_READY,
                      "EIGENSOLVE 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    // E1/E2/E3/E4（镜像 binding_kernels.cpp:72-86；这些是 caller 与 prepare 的不一致或非法参数）。
    if (nband != context.nband()) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      "EIGENSOLVE 的 nband 须等于 PREPARE_EIGENSOLVE 的值（" +
                          std::to_string(context.nband()) + "）",
                      reply_op, reply_payload);
        return;
    }
    if (expansion != context.expansion_factor()) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      "EIGENSOLVE 的 expansion 须等于 PREPARE_EIGENSOLVE 的值（" +
                          std::to_string(context.expansion_factor()) + "）",
                      reply_op, reply_payload);
        return;
    }
    if (!(tolerance > 0.0)) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      "EIGENSOLVE 的 tol 必须为正（Hartree）", reply_op, reply_payload);
        return;
    }
    if (!(residual_tolerance > 0.0)) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      "EIGENSOLVE 的 residual_tolerance 必须为正（Hartree）", reply_op,
                      reply_payload);
        return;
    }
    if (max_iterations < 1) {
        answer_status(OP_EIGENSOLVE, HOT_STATUS_BAD_REQUEST,
                      "EIGENSOLVE 的 max_iterations 至少为 1", reply_op, reply_payload);
        return;
    }
    // E5：converged/residual_norms 是 caller out（不驻留，Buffer<bool> 不可用）。
    const std::size_t band = static_cast<std::size_t>(nband);
    std::unique_ptr<bool[]> converged(new bool[band]());
    std::unique_ptr<double[]> residual_norms(new double[band]());
    std::size_t niter = 0;
    const DavidsonStatus status = context_eigensolve(
        context, static_cast<std::size_t>(ik), band, tolerance, residual_tolerance,
        static_cast<std::size_t>(max_iterations), static_cast<std::size_t>(expansion),
        static_cast<std::size_t>(max_subspace), std::span<bool>(converged.get(), band),
        std::span<double>(residual_norms.get(), band), niter);
    if (status != DavidsonStatus::OK && status != DavidsonStatus::NOT_CONVERGED) {
        answer_kernel_status(OP_EIGENSOLVE, "EIGENSOLVE", status, reply_op, reply_payload);
        return;
    }
    // OK 与 NOT_CONVERGED 都带回结果（核结果态：envelope status = 枚举值，带 reply 字段）。
    const std::array<FieldValue, 3> reply{
        array_field(block_of<bool>(DTYPE_BOOL, {band}, converged.get(), band)),
        uint64_field(static_cast<std::uint64_t>(niter)),
        array_field(block_of<double>(DTYPE_FLOAT64, {band}, residual_norms.get(), band))};
    reply_op = adm::reply_op(OP_EIGENSOLVE);
    reply_payload = encode_reply(OP_EIGENSOLVE, static_cast<std::uint32_t>(status), reply, "");
}

// ---- 0x0201 HPSI -----------------------------------------------------------------------

void dispatch_hpsi(CpuCalculationContext& context, std::span<const FieldValue> fields,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "HPSI ik");
    const FieldValue& psi_field = typed_field(fields, 1, FieldKind::OPTIONAL_ARRAY, "HPSI");
    const FieldValue& result_field = typed_field(fields, 2, FieldKind::OPTIONAL_ARRAY, "HPSI");
    if (!context.eigensolve_ready() || !context.kb_ready()) {
        answer_status(OP_HPSI, HOT_STATUS_NOT_READY,
                      "HPSI 须在 PREPARE_EIGENSOLVE + PREPARE_KB 之后", reply_op, reply_payload);
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_HPSI, HOT_STATUS_NOT_READY,
                      "HPSI 的 ik 越界（nk = " + std::to_string(context.nk()) + "）", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t band = context.nband();
    const std::size_t rows = static_cast<std::size_t>(ik);
    const std::size_t ng_w = wave_count(context, rows);
    // H1：nband ≥ 1（等价于"先 prepare_eigensolve"；prepare 已拒绝 nband=0）。
    if (band < 1) {
        answer_status(OP_HPSI, HOT_STATUS_NOT_READY, "HPSI 需要先 PREPARE_EIGENSOLVE", reply_op,
                      reply_payload);
        return;
    }
    // H2：显式操作数的形状须为 (nband, ng_w(ik))；None ⇒ 驻留默认视图。
    //      P>1：psi（输入）走 rank 序分段整块的 scatterv 通用路径；result（输出）无回传通道。
    const bool parallel = parallel_operands(context);
    if (parallel && result_field.present) {
        answer_status(OP_HPSI, HOT_STATUS_BAD_REQUEST,
                      "HPSI 的显式 result 是输出操作数，P>1 时无回传通道（reply 为 void）；"
                      "请传 None 走驻留 hpsi_apply 默认视图，再用 FETCH_FIELD 取回",
                      reply_op, reply_payload);
        return;
    }
    std::vector<Complex> psi_owned;
    std::span<const Complex> psi;
    if (psi_field.present) {
        if (parallel) {
            std::string reason;
            const std::optional<std::vector<std::uint8_t>> bytes = parallel_input_operand(
                context, psi_field.array, DTYPE_COMPLEX128,
                std::array<std::uint64_t, 2>{band, ng_w}, band * ng_w, "HPSI psi", reason);
            if (!bytes) {
                answer_status(OP_HPSI, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
                return;
            }
            psi_owned.resize(band * ng_w);
            copy_parallel_segment(*bytes, psi_owned);
            psi = psi_owned;
        } else {
            if (!shape_is(psi_field.array, {band, ng_w})) {
                answer_status(OP_HPSI, HOT_STATUS_BAD_REQUEST,
                              "HPSI 的 psi 须为 (nband, ng_w(ik)) 二维数组", reply_op,
                              reply_payload);
                return;
            }
            psi_owned = block_values<Complex>(psi_field.array, DTYPE_COMPLEX128, "HPSI psi");
            psi = psi_owned;
        }
    } else {
        psi = resident_prefix(context.wfc(rows), band * ng_w);
    }
    std::vector<Complex> result_owned;
    std::span<Complex> result;
    if (result_field.present) {
        if (!shape_is(result_field.array, {band, ng_w})) {
            answer_status(OP_HPSI, HOT_STATUS_BAD_REQUEST,
                          "HPSI 的 result 须为 (nband, ng_w(ik)) 二维数组", reply_op,
                          reply_payload);
            return;
        }
        // 显式输出操作数：临时缓冲承载（reply 是 void，数据跨界读取归 M2d FETCH_FIELD）。
        require_dtype(result_field.array, DTYPE_COMPLEX128, "HPSI result");
        result_owned.assign(band * ng_w, Complex{});
        result = result_owned;
    } else {
        result = resident_prefix(context.hpsi_apply(), band * ng_w);
    }
    // H3：disjoint（典型暖启动用法 wfc(ik) → hpsi_apply 天然不相交）。
    if (overlaps(psi.data(), psi.size(), result.data(), result.size())) {
        answer_status(OP_HPSI, HOT_STATUS_BAD_REQUEST,
                      "HPSI 的 psi 与 result 不得别名（须为不同缓冲）", reply_op, reply_payload);
        return;
    }
    const DenseMatrix psi_view(band, ng_w, ng_w,
                               std::span<Complex>(const_cast<Complex*>(psi.data()), band * ng_w));
    DenseMatrix result_view(band, ng_w, ng_w, result);
    context_hpsi(context, rows, psi_view, result_view);
    answer_success(OP_HPSI, reply_op, reply_payload);
}

// ---- 0x0202 RAYLEIGH_RITZ --------------------------------------------------------------

void dispatch_rayleigh_ritz(CpuCalculationContext& context, std::span<const FieldValue> fields,
                            std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "RAYLEIGH_RITZ ik");
    const std::uint64_t nband = unsigned_of(fields[1], "RAYLEIGH_RITZ nband");
    if (!context.eigensolve_ready() || !context.kb_ready()) {
        answer_status(OP_RAYLEIGH_RITZ, HOT_STATUS_NOT_READY,
                      "RAYLEIGH_RITZ 须在 PREPARE_EIGENSOLVE + PREPARE_KB 之后", reply_op,
                      reply_payload);
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_RAYLEIGH_RITZ, HOT_STATUS_NOT_READY,
                      "RAYLEIGH_RITZ 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    if (nband != context.nband()) { // R2
        answer_status(OP_RAYLEIGH_RITZ, HOT_STATUS_BAD_REQUEST,
                      "RAYLEIGH_RITZ 的 nband 须等于 PREPARE_EIGENSOLVE 的值（" +
                          std::to_string(context.nband()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::size_t band = static_cast<std::size_t>(nband);
    const std::size_t square = band * band;
    std::vector<double> evals(band, 0.0);
    std::vector<double> evals_all(band, 0.0);
    std::vector<Complex> vcc(square, Complex{});
    std::vector<Complex> hcc(square, Complex{});
    std::vector<Complex> scc(square, Complex{});
    std::vector<Complex> subspace_product(square, Complex{});
    std::vector<Complex> evecs_all(square, Complex{});
    std::vector<Complex> work(diagonalize_work_size(band), Complex{});
    std::vector<double> real_work(diagonalize_real_work_size(band), 0.0);
    DenseMatrix vcc_view(band, band, band, vcc);
    DenseMatrix hcc_view(band, band, band, hcc);
    DenseMatrix scc_view(band, band, band, scc);
    DenseMatrix product_view(band, band, band, subspace_product);
    DenseMatrix evecs_view(band, band, band, evecs_all);
    const RayleighRitzStatus status = context_rayleigh_ritz(
        context, static_cast<std::size_t>(ik), band, evals, vcc_view, hcc_view, scc_view,
        product_view, evals_all, evecs_view, work, real_work);
    if (status != RayleighRitzStatus::OK) {
        answer_kernel_status(OP_RAYLEIGH_RITZ, "RAYLEIGH_RITZ", status, reply_op, reply_payload);
        return;
    }
    const std::array<FieldValue, 3> reply{
        array_field(block_of<double>(DTYPE_FLOAT64, {band}, evals.data(), band)),
        array_field(block_of<double>(DTYPE_FLOAT64, {band}, evals_all.data(), band)),
        array_field(block_of<Complex>(DTYPE_COMPLEX128, {band, band}, evecs_all.data(), square))};
    answer_result(OP_RAYLEIGH_RITZ, reply, reply_op, reply_payload);
}

// ---- 0x0203 ACCEPT_WFC ----------------------------------------------------------------

void dispatch_accept_wfc(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "ACCEPT_WFC ik");
    if (!context.eigensolve_ready() || !context.kb_ready()) { // A1：require_k_point
        answer_status(OP_ACCEPT_WFC, HOT_STATUS_NOT_READY,
                      "ACCEPT_WFC 须在 PREPARE_EIGENSOLVE + PREPARE_KB 之后", reply_op,
                      reply_payload);
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_ACCEPT_WFC, HOT_STATUS_NOT_READY,
                      "ACCEPT_WFC 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    context_accept_wfc(context, static_cast<std::size_t>(ik));
    answer_success(OP_ACCEPT_WFC, reply_op, reply_payload);
}

// ---- 0x0204 RHO_FROM_WFC --------------------------------------------------------------

void dispatch_rho_from_wfc(CpuCalculationContext& context, std::span<const FieldValue> fields,
                           std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "RHO_FROM_WFC ik");
    const FieldValue& wfc_field = typed_field(fields, 1, FieldKind::OPTIONAL_ARRAY, "RHO_FROM_WFC");
    // P1：只要求 eigensolve_ready（ρ 不消费 KB）。
    if (!context.eigensolve_ready()) {
        answer_status(OP_RHO_FROM_WFC, HOT_STATUS_NOT_READY,
                      "RHO_FROM_WFC 须在 PREPARE_EIGENSOLVE 之后", reply_op, reply_payload);
        return;
    }
    if (ik >= context.nk()) { // P2
        answer_status(OP_RHO_FROM_WFC, HOT_STATUS_NOT_READY,
                      "RHO_FROM_WFC 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const ArrayBlock& occupation_block = array_of(fields[2], "RHO_FROM_WFC occupation");
    require_dtype(occupation_block, DTYPE_FLOAT64, "RHO_FROM_WFC occupation");
    // P3：occupation 一维且长度 ≥ 1。
    if (occupation_block.shape.size() != 1 || element_count(occupation_block) < 1) {
        answer_status(OP_RHO_FROM_WFC, HOT_STATUS_BAD_REQUEST,
                      "RHO_FROM_WFC 的 occupation 须为长度 ≥1 的一维 float64 数组", reply_op,
                      reply_payload);
        return;
    }
    const std::vector<double> occupation =
        block_values<double>(occupation_block, DTYPE_FLOAT64, "RHO_FROM_WFC occupation");
    const std::size_t nb_occ = occupation.size();
    // P4：占据带数不得超过 nband（evals 升序 ⇒ 占据带是 wfc 行的前缀）。
    if (nb_occ > context.nband()) {
        answer_status(OP_RHO_FROM_WFC, HOT_STATUS_BAD_REQUEST,
                      "RHO_FROM_WFC 的 occupation 长度（占据带数）不得超过 nband（" +
                          std::to_string(context.nband()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::size_t rows = static_cast<std::size_t>(ik);
    const std::size_t ng_w = wave_count(context, rows);
    std::vector<Complex> wfc_owned;
    std::span<const Complex> wfc;
    if (wfc_field.present) {
        if (parallel_operands(context)) {
            // P>1：wfc 是**输入**，走 rank 序分段整块的 scatterv 通用路径（各 rank 的 ng_w(ik)
            // 可不同，故只校验总元素数）。
            std::string reason;
            const std::optional<std::vector<std::uint8_t>> bytes =
                parallel_input_operand(context, wfc_field.array, DTYPE_COMPLEX128,
                                       std::array<std::uint64_t, 2>{nb_occ, ng_w}, nb_occ * ng_w,
                                       "RHO_FROM_WFC wfc", reason);
            if (!bytes) {
                answer_status(OP_RHO_FROM_WFC, HOT_STATUS_BAD_REQUEST, reason, reply_op,
                              reply_payload);
                return;
            }
            wfc_owned.resize(nb_occ * ng_w);
            copy_parallel_segment(*bytes, wfc_owned);
            wfc = wfc_owned;
        } else {
            if (!shape_is(wfc_field.array, {nb_occ, ng_w})) { // P5
                answer_status(OP_RHO_FROM_WFC, HOT_STATUS_BAD_REQUEST,
                              "RHO_FROM_WFC 的 wfc 须为 (nb_occ, ng_w(ik)) 二维数组", reply_op,
                              reply_payload);
                return;
            }
            wfc_owned =
                block_values<Complex>(wfc_field.array, DTYPE_COMPLEX128, "RHO_FROM_WFC wfc");
            wfc = wfc_owned;
        }
    } else {
        // 驻留默认：wfc(ik) front 的**前 nb_occ 行**（零拷子 span）。
        wfc = resident_prefix(context.wfc(rows), nb_occ * ng_w);
    }
    context_rho_from_wfc(context, rows, wfc, occupation);
    answer_success(OP_RHO_FROM_WFC, reply_op, reply_payload);
}

// ---- 0x0205 POTENTIAL_GRID ------------------------------------------------------------

void dispatch_potential_grid(CpuCalculationContext& context, std::uint32_t& reply_op,
                             std::vector<std::uint8_t>& reply_payload) {
    if (!context.potential_ready()) { // V1
        answer_status(OP_POTENTIAL_GRID, HOT_STATUS_NOT_READY,
                      "POTENTIAL_GRID 须在 PREPARE_POTENTIAL 之后", reply_op, reply_payload);
        return;
    }
    context_potential_grid(context);
    answer_success(OP_POTENTIAL_GRID, reply_op, reply_payload);
}

// ---- 0x0206 GRID_TO_G / 0x0207 G_TO_GRID ----------------------------------------------

void dispatch_grid_transform(CpuCalculationContext& context, std::uint32_t request_op,
                             std::span<const FieldValue> fields, std::uint32_t& reply_op,
                             std::vector<std::uint8_t>& reply_payload) {
    const bool to_g = request_op == OP_GRID_TO_G;
    const FieldValue& grid_field = typed_field(fields, 0, FieldKind::OPTIONAL_ARRAY, "FFT op");
    const FieldValue& g_field = typed_field(fields, 1, FieldKind::OPTIONAL_ARRAY, "FFT op");
    // G_TO_GRID 的字段序是 (g, grid)；为让下面的通用体读同一对变量，交换两个引用。
    const FieldValue& grid_operand = to_g ? grid_field : g_field;
    const FieldValue& g_operand = to_g ? g_field : grid_field;
    const char* const what = to_g ? "GRID_TO_G" : "G_TO_GRID";
    if (!context.setup_done()) { // G1/G5
        answer_status(request_op, HOT_STATUS_NOT_READY, std::string(what) + " 须先 SETUP", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t slab = slab_count(context);
    const std::size_t ng_density = context.ng_local_density();
    const bool parallel = parallel_operands(context);
    // P>1 的**输出**操作数（GRID_TO_G 的 g / G_TO_GRID 的 grid）无回传通道：可恢复拒绝，
    // 导流 None 驻留视图 + FETCH_FIELD。判定只依赖 comm().size() 与字段存在性 ⇒ 各 rank 一致。
    const FieldValue& output_operand = to_g ? g_operand : grid_operand;
    const char* const output_name = to_g ? "g" : "grid";
    if (parallel && output_operand.present) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      std::string(what) + " 的显式 " + output_name +
                          " 是输出操作数，P>1 时无回传通道（reply 为 void）；请传 None 走驻留默认"
                          "视图，再用 FETCH_FIELD 取回",
                      reply_op, reply_payload);
        return;
    }
    std::vector<Complex> grid_owned;
    std::span<Complex> grid;
    if (grid_operand.present) {
        // G2/G7：显式实空间操作数的元素数须为本 rank density slab。
        //      P>1 时 grid 是**输入**（G_TO_GRID 的输出分支已在上面拒绝）⇒ 通用 scatterv 路径。
        if (to_g && parallel) {
            std::string reason;
            const std::optional<std::vector<std::uint8_t>> bytes =
                parallel_input_operand(context, grid_operand.array, DTYPE_COMPLEX128,
                                       std::array<std::uint64_t, 1>{slab}, slab, what, reason);
            if (!bytes) {
                answer_status(request_op, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
                return;
            }
            grid_owned.resize(slab);
            copy_parallel_segment(*bytes, grid_owned);
            grid = grid_owned;
        } else {
            if (element_count(grid_operand.array) != slab) {
                answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                              std::string(what) +
                                  " 的实空间操作数须为 nplane_local·nx·ny 个元素（" +
                                  std::to_string(slab) + "）",
                              reply_op, reply_payload);
                return;
            }
            require_dtype(grid_operand.array, DTYPE_COMPLEX128, what);
            grid_owned = block_values<Complex>(grid_operand.array, DTYPE_COMPLEX128, what);
            grid = grid_owned;
        }
    } else {
        // 驻留默认 rho_complex()：T3b staging 缓冲，须先 prepare_rho（该访问器带 debug assert）。
        if (!context.rho_ready()) {
            answer_status(request_op, HOT_STATUS_NOT_READY,
                          std::string(what) + " 的默认实空间操作数是 rho_complex()，须先 "
                                              "PREPARE_RHO",
                          reply_op, reply_payload);
            return;
        }
        grid = context.rho_complex();
    }
    std::vector<Complex> g_owned;
    std::span<Complex> g_values;
    if (g_operand.present) {
        // G3/G6：显式倒空间操作数的元素数须为本 rank density 球长。
        //      P>1：g 是**输入**（G_TO_GRID）⇒ 通用 scatterv 路径；GRID_TO_G 的 g 输出分支已在
        //      上面拒绝。
        if (parallel) {
            std::string reason;
            const std::optional<std::vector<std::uint8_t>> bytes = parallel_input_operand(
                context, g_operand.array, DTYPE_COMPLEX128,
                std::array<std::uint64_t, 1>{ng_density}, ng_density, what, reason);
            if (!bytes) {
                answer_status(request_op, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
                return;
            }
            g_owned.resize(ng_density);
            copy_parallel_segment(*bytes, g_owned);
            g_values = g_owned;
        } else {
            if (element_count(g_operand.array) != ng_density) {
                answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                              std::string(what) + " 的倒空间操作数须为 ng_local_density 个元素（" +
                                  std::to_string(ng_density) + "）",
                              reply_op, reply_payload);
                return;
            }
            require_dtype(g_operand.array, DTYPE_COMPLEX128, what);
            // 输出侧显式数组：临时缓冲承载（reply 是 void；读取归 M2d FETCH_FIELD）。
            g_owned.assign(ng_density, Complex{});
            g_values = g_owned;
        }
    } else {
        g_values = resident_prefix(context.rho_g(), ng_density); // 驻留默认 rho_g()
    }
    if (overlaps(grid.data(), grid.size(), g_values.data(), g_values.size())) { // G4/G8
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      std::string(what) + " 的输入与输出不得别名", reply_op, reply_payload);
        return;
    }
    if (to_g) {
        context_grid_to_g(context, grid, g_values);
    } else {
        context_g_to_grid(context, g_values, grid);
    }
    answer_success(request_op, reply_op, reply_payload);
}

// ---- 0x0208 FORCES --------------------------------------------------------------------

void dispatch_forces(CpuCalculationContext& context, std::span<const FieldValue> fields,
                     std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::vector<std::int32_t> species_index =
        values_of<std::int32_t>(fields[0], DTYPE_INT32, "FORCES species_index");
    const FieldValue& angular_field = typed_field(fields, 1, FieldKind::RAGGED, "FORCES");
    const std::vector<std::uint8_t> presence =
        values_of<std::uint8_t>(fields[2], DTYPE_UINT8, "FORCES presence");
    const FieldValue& occupations_field = typed_field(fields, 3, FieldKind::RAGGED, "FORCES");
    const std::vector<double> kweights =
        values_of<double>(fields[4], DTYPE_FLOAT64, "FORCES kweights");
    const double alpha = real_of(fields[5], "FORCES alpha");
    // F1
    if (!context.setup_done() || !context.eigensolve_ready() || !context.kb_ready() ||
        !context.forces_ready()) {
        answer_status(OP_FORCES, HOT_STATUS_NOT_READY,
                      "FORCES 须在 SETUP + PREPARE_EIGENSOLVE + PREPARE_KB + PREPARE_FORCES 之后",
                      reply_op, reply_payload);
        return;
    }
    const std::size_t nk = context.nk();
    const std::size_t natom = context.forces_natom();
    const std::size_t nspecies = context.forces_nspecies();
    std::vector<std::vector<int>> angular_by_species; // F2
    angular_by_species.reserve(angular_field.items.size());
    for (const ArrayBlock& item : angular_field.items) {
        angular_by_species.push_back(block_values<int>(item, DTYPE_INT32, "FORCES angular"));
    }
    if (angular_by_species.size() != nspecies) {
        answer_status(OP_FORCES, HOT_STATUS_BAD_REQUEST,
                      "FORCES 的 angular_by_species 物种数须等于 PREPARE_FORCES 的（" +
                          std::to_string(nspecies) + "）",
                      reply_op, reply_payload);
        return;
    }
    if (presence.size() != nspecies) { // F3
        answer_status(OP_FORCES, HOT_STATUS_BAD_REQUEST,
                      "FORCES 的 presence 长度须等于物种数（" + std::to_string(nspecies) + "）",
                      reply_op, reply_payload);
        return;
    }
    // F4：species_index 一维，长度 0（单物种）或 natom。
    if (fields[0].kind != FieldKind::ARRAY || fields[0].array.shape.size() != 1 ||
        (!species_index.empty() && species_index.size() != natom)) {
        answer_status(OP_FORCES, HOT_STATUS_BAD_REQUEST,
                      "FORCES 的 species_index 须为一维 int32 且长度为 0（单物种）或 natom（" +
                          std::to_string(natom) + "）",
                      reply_op, reply_payload);
        return;
    }
    std::vector<std::vector<double>> occupations_by_k; // F5
    occupations_by_k.reserve(occupations_field.items.size());
    for (const ArrayBlock& item : occupations_field.items) {
        occupations_by_k.push_back(block_values<double>(item, DTYPE_FLOAT64, "FORCES occupations"));
    }
    if (occupations_by_k.size() != nk) {
        answer_status(OP_FORCES, HOT_STATUS_BAD_REQUEST,
                      "FORCES 的 occupations_by_k 外长须等于 nk（" + std::to_string(nk) + "）",
                      reply_op, reply_payload);
        return;
    }
    for (const std::vector<double>& occupied : occupations_by_k) {
        if (occupied.size() > context.nband()) {
            answer_status(OP_FORCES, HOT_STATUS_BAD_REQUEST,
                          "FORCES 的 occupations_by_k 每 k 占据带数不得超过 nband（" +
                              std::to_string(context.nband()) + "）",
                          reply_op, reply_payload);
            return;
        }
    }
    if (kweights.size() != nk) { // F6
        answer_status(OP_FORCES, HOT_STATUS_BAD_REQUEST,
                      "FORCES 的 kweights 长度须等于 nk（" + std::to_string(nk) + "）", reply_op,
                      reply_payload);
        return;
    }
    std::vector<std::span<const int>> angular_views;
    angular_views.reserve(angular_by_species.size());
    for (const std::vector<int>& per_species : angular_by_species) {
        angular_views.emplace_back(per_species);
    }
    std::vector<std::span<const double>> occupation_views;
    occupation_views.reserve(occupations_by_k.size());
    for (const std::vector<double>& per_k : occupations_by_k) {
        occupation_views.emplace_back(per_k);
    }
    std::vector<double> force_result(3 * natom, 0.0); // F7：force_result 是 caller out
    const ForcesStatus status = context_forces(context, species_index, angular_views, presence,
                                               occupation_views, kweights, alpha, force_result);
    if (status != ForcesStatus::OK) {
        answer_kernel_status(OP_FORCES, "FORCES", status, reply_op, reply_payload);
        return;
    }
    const std::array<FieldValue, 1> reply{array_field(
        block_of<double>(DTYPE_FLOAT64, {natom, 3}, force_result.data(), force_result.size()))};
    answer_result(OP_FORCES, reply, reply_op, reply_payload);
}

// ---- 0x0209..0x020F STRESS（T3c-4b 的七个 `context_stress_*` 绑定；数值核零改） -------------
//
// 归一化口径：**k 循环、k 权重、七项求和、Ewald 参考表构造全在 Python**（BL-stress-analytic-06
// 的 thin accumulator 裁决）——本层逐 op 只算一项的 6 分量并原样回传，不含任何编排或 fusion。

//: 6 分量应力的回复（信封已带 status；OK 时才带结果数组）。
void answer_stress(std::uint32_t request_op, const std::array<double, 6>& stress_6,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::array<FieldValue, 1> reply{array_field(
        block_of<double>(DTYPE_FLOAT64, {6}, stress_6.data(), stress_6.size()))};
    answer_result(request_op, reply, reply_op, reply_payload);
}

//: 应力原语的共同就绪守卫（缺 `prepare_stress` 即 NOT_READY；不去撞绑定的 assert）。
bool stress_ready_or_answer(std::uint32_t request_op, std::string_view kernel,
                            const CpuCalculationContext& context, std::uint32_t& reply_op,
                            std::vector<std::uint8_t>& reply_payload) {
    if (context.stress_ready() && context.pwproj_ready()) {
        return true;
    }
    answer_status(request_op, HOT_STATUS_NOT_READY,
                  std::string(kernel) +
                      " 须在 SETUP + 各 PREPARE_* + PREPARE_PWPROJ + PREPARE_STRESS 之后",
                  reply_op, reply_payload);
    return false;
}

//: 全局条目数 → 本 rank 的块条目数（`total·r/nrank` 块切分，与 `stress.h` 归约域同式）。
std::size_t block_count(std::size_t total, int rank, int nrank) noexcept {
    const std::size_t slot = static_cast<std::size_t>(rank);
    const std::size_t slots = static_cast<std::size_t>(nrank);
    return total * (slot + 1) / slots - total * slot / slots;
}

void dispatch_stress_kinetic(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "STRESS_KINETIC ik");
    const std::vector<double> occupation =
        values_of<double>(fields[1], DTYPE_FLOAT64, "STRESS_KINETIC occupation");
    if (!stress_ready_or_answer(OP_STRESS_KINETIC, "STRESS_KINETIC", context, reply_op,
                                reply_payload)) {
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_STRESS_KINETIC, HOT_STATUS_BAD_REQUEST,
                      "STRESS_KINETIC 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    if (occupation.empty() || occupation.size() > context.nband()) {
        answer_status(OP_STRESS_KINETIC, HOT_STATUS_BAD_REQUEST,
                      "STRESS_KINETIC 的 occupation 长度须为 1..nband（" +
                          std::to_string(context.nband()) + "）",
                      reply_op, reply_payload);
        return;
    }
    std::array<double, 6> stress{};
    const StressStatus status =
        context_stress_kinetic(context, static_cast<std::size_t>(ik), occupation, stress);
    if (status != StressStatus::OK) {
        answer_kernel_status(OP_STRESS_KINETIC, "STRESS_KINETIC", status, reply_op, reply_payload);
        return;
    }
    answer_stress(OP_STRESS_KINETIC, stress, reply_op, reply_payload);
}

void dispatch_stress_nonlocal(CpuCalculationContext& context, std::span<const FieldValue> fields,
                              std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "STRESS_NONLOCAL ik");
    const std::vector<double> occupation =
        values_of<double>(fields[1], DTYPE_FLOAT64, "STRESS_NONLOCAL occupation");
    const std::vector<int> angular =
        block_values<int>(array_of(fields[2], "STRESS_NONLOCAL angular"), DTYPE_INT32,
                          "STRESS_NONLOCAL angular");
    const std::vector<Complex> kb_overlap =
        values_of<Complex>(fields[3], DTYPE_COMPLEX128, "STRESS_NONLOCAL kb_overlap");
    const std::uint64_t kappa = unsigned_of(fields[4], "STRESS_NONLOCAL kappa");
    if (!stress_ready_or_answer(OP_STRESS_NONLOCAL, "STRESS_NONLOCAL", context, reply_op,
                                reply_payload)) {
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_STRESS_NONLOCAL, HOT_STATUS_BAD_REQUEST,
                      "STRESS_NONLOCAL 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    if (kappa >= context.stress_nspecies()) {
        answer_status(OP_STRESS_NONLOCAL, HOT_STATUS_BAD_REQUEST,
                      "STRESS_NONLOCAL 的物种序号越界（nspecies = " +
                          std::to_string(context.stress_nspecies()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::size_t slot = static_cast<std::size_t>(kappa);
    if (occupation.empty() || occupation.size() > context.nband()) {
        answer_status(OP_STRESS_NONLOCAL, HOT_STATUS_BAD_REQUEST,
                      "STRESS_NONLOCAL 的 occupation 长度须为 1..nband（" +
                          std::to_string(context.nband()) + "）",
                      reply_op, reply_payload);
        return;
    }
    // 逐物种面：投影子数与列秩都按**该物种**的槽位校验（becp 只取该物种的列块）。
    if (angular.size() != context.stress_projector_count(slot)) {
        answer_status(OP_STRESS_NONLOCAL, HOT_STATUS_BAD_REQUEST,
                      "STRESS_NONLOCAL 的 angular 长度须等于物种 " + std::to_string(kappa) +
                          " 的投影子数（" + std::to_string(context.stress_projector_count(slot)) +
                          "）",
                      reply_op, reply_payload);
        return;
    }
    if (kb_overlap.size() != occupation.size() * context.stress_kb_rank(slot)) {
        answer_status(OP_STRESS_NONLOCAL, HOT_STATUS_BAD_REQUEST,
                      "STRESS_NONLOCAL 的 kb_overlap 元素数须为 nb_occ·rank_κ（" +
                          std::to_string(occupation.size() * context.stress_kb_rank(slot)) + "）",
                      reply_op, reply_payload);
        return;
    }
    std::array<double, 6> stress{};
    // 25e-1b：径向表消费 pwproj F 组（与 threads 同源）；耦合消费驻留逐物种块 kb_c_block(kappa)
    // （单核双源收敛为同驻留源；E 组耦合槽 25e-3b 已删）。
    const StressStatus status = context_stress_nonlocal(
        context, static_cast<std::size_t>(ik), occupation, angular, kb_overlap,
        context.kb_c_block(slot), context.pwproj_radial(slot), context.pwproj_grid_radius(slot),
        context.pwproj_grid_weights(slot), stress, slot);
    if (status != StressStatus::OK) {
        answer_kernel_status(OP_STRESS_NONLOCAL, "STRESS_NONLOCAL", status, reply_op,
                             reply_payload);
        return;
    }
    answer_stress(OP_STRESS_NONLOCAL, stress, reply_op, reply_payload);
}

//: 五个全局能量项共用一条路径（差在「喂哪个能量标量、调哪个绑定、是否逐物种」）。
//: ④局域与⑦NLCC 是**逐物种**项（payload 带 `kappa`：对角 ``−δ·E_κ/Ω`` 必须用该物种自己的
//: 能量）；①②③ 只依赖总密度，payload 仍是一个能量标量。
void dispatch_stress_energy(CpuCalculationContext& context, std::uint32_t request_op,
                            std::span<const FieldValue> fields, std::uint32_t& reply_op,
                            std::vector<std::uint8_t>& reply_payload) {
    const double energy = real_of(fields[0], "STRESS 能量标量");
    const bool per_species = request_op == OP_STRESS_LOCAL || request_op == OP_STRESS_NLCC;
    std::uint64_t kappa = 0;
    if (per_species) {
        kappa = unsigned_of(fields[1], "STRESS kappa");
    }
    if (!stress_ready_or_answer(request_op, "STRESS", context, reply_op, reply_payload)) {
        return;
    }
    if (per_species && kappa >= context.stress_nspecies()) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST,
                      "STRESS 的物种序号越界（nspecies = " +
                          std::to_string(context.stress_nspecies()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::size_t slot = static_cast<std::size_t>(kappa);
    std::array<double, 6> stress{};
    StressStatus status = StressStatus::OK;
    switch (request_op) {
    case OP_STRESS_HARTREE:
        status = context_stress_hartree(context, energy, stress);
        break;
    case OP_STRESS_XC:
        status = context_stress_xc(context, energy, stress);
        break;
    case OP_STRESS_LOCAL:
        status = context_stress_local(context, energy, context.pwproj_grid_radius(slot),
                                      context.pwproj_grid_weights(slot), stress, slot);
        break;
    default: // OP_STRESS_NLCC
        status = context_stress_nlcc(context, energy, context.pwproj_grid_radius(slot),
                                     context.pwproj_grid_weights(slot), stress, slot);
        break;
    }
    if (status != StressStatus::OK) {
        answer_kernel_status(request_op, "STRESS", status, reply_op, reply_payload);
        return;
    }
    answer_stress(request_op, stress, reply_op, reply_payload);
}

void dispatch_stress_ewald(CpuCalculationContext& context, std::span<const FieldValue> fields,
                           std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const double reciprocal_energy = real_of(fields[0], "STRESS_EWALD E_rec");
    const double total_charge = real_of(fields[1], "STRESS_EWALD total_charge");
    const std::uint64_t g_count = unsigned_of(fields[2], "STRESS_EWALD g_count");
    const std::uint64_t pair_count = unsigned_of(fields[3], "STRESS_EWALD pair_count");
    if (!stress_ready_or_answer(OP_STRESS_EWALD, "STRESS_EWALD", context, reply_op,
                                reply_payload)) {
        return;
    }
    // 客户端给**全局**条目数，本 rank 的条目数由块切分推出（与本 rank staging 前缀一致）。
    const std::size_t local_g = block_count(static_cast<std::size_t>(g_count),
                                            context.comm().rank(), context.comm().size());
    const std::size_t local_pair = block_count(static_cast<std::size_t>(pair_count),
                                               context.comm().rank(), context.comm().size());
    if (local_g > context.stress_ewald_g_capacity() ||
        local_pair > context.stress_ewald_pair_capacity()) {
        answer_status(OP_STRESS_EWALD, HOT_STATUS_BAD_REQUEST,
                      "STRESS_EWALD 的本 rank 条目数（G " + std::to_string(local_g) + " / pair " +
                          std::to_string(local_pair) + "）超出 allocate_stress 的容量（G " +
                          std::to_string(context.stress_ewald_g_capacity()) + " / pair " +
                          std::to_string(context.stress_ewald_pair_capacity()) + "）",
                      reply_op, reply_payload);
        return;
    }
    std::array<double, 6> stress{};
    const StressStatus status = context_stress_ewald(context, reciprocal_energy, total_charge,
                                                     local_g, local_pair, stress);
    if (status != StressStatus::OK) {
        answer_kernel_status(OP_STRESS_EWALD, "STRESS_EWALD", status, reply_op, reply_payload);
        return;
    }
    answer_stress(OP_STRESS_EWALD, stress, reply_op, reply_payload);
}

// ---- 0x0210..0x0212 STRESS 自旋 / GGA 的 XC 三项（18f）-------------------------------------
//
// 与七分项同一条 thin-accumulator 裁决：本层只解码 per-channel 场 → 调既有 `context_stress_*`
// → 回 6 分量，不含编排。per-channel 场是**显式输入操作数**：P=1 时形状严格镜像
// `(width·slab)`；P>1 时客户端发 rank 序分段整块，走 `parallel_input_operand` 的 scatterv
// 通用路径（同 HPSI/GRID_TO_G 的输入方向）。

//: per-channel 实空间场的**本 rank slab**（元素数 = width·slab_local；失败时 reason 可恢复文案）。
std::optional<std::vector<double>> stress_slab_field(CpuCalculationContext& context,
                                                     const FieldValue& value, std::size_t width,
                                                     std::string_view what, std::string& reason) {
    const std::size_t elements = width * slab_count(context);
    const ArrayBlock& block = array_of(value, what);
    if (parallel_operands(context)) {
        const std::optional<std::vector<std::uint8_t>> bytes = parallel_input_operand(
            context, block, DTYPE_FLOAT64, std::array<std::uint64_t, 1>{elements}, elements, what,
            reason);
        if (!bytes) {
            return std::nullopt;
        }
        std::vector<double> local(elements);
        if (elements != 0) {
            std::memcpy(local.data(), bytes->data(), elements * sizeof(double));
        }
        return local;
    }
    if (!shape_is(block, {elements})) {
        reason = std::string(what) + " 的元素数须为 " + std::to_string(elements) + "（= " +
                 std::to_string(width) + "·slab）";
        return std::nullopt;
    }
    return values_of<double>(value, DTYPE_FLOAT64, what);
}

void dispatch_stress_xc_spin(CpuCalculationContext& context,
                             std::span<const FieldValue> fields, std::uint32_t& reply_op,
                             std::vector<std::uint8_t>& reply_payload) {
    const double exchange_correlation_energy = real_of(fields[0], "STRESS_XC_SPIN E_xc_total");
    if (!stress_ready_or_answer(OP_STRESS_XC_SPIN, "STRESS_XC_SPIN", context, reply_op,
                                reply_payload)) {
        return;
    }
    std::string reason;
    const std::optional<std::vector<double>> vxc =
        stress_slab_field(context, fields[1], 2U, "STRESS_XC_SPIN vxc_spin", reason);
    if (!vxc) {
        answer_status(OP_STRESS_XC_SPIN, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const std::optional<std::vector<double>> rho =
        stress_slab_field(context, fields[2], 2U, "STRESS_XC_SPIN rho_spin", reason);
    if (!rho) {
        answer_status(OP_STRESS_XC_SPIN, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    std::array<double, 6> stress{};
    const StressStatus status = context_stress_xc_spin(context, exchange_correlation_energy, *vxc,
                                                       *rho, stress);
    if (status != StressStatus::OK) {
        answer_kernel_status(OP_STRESS_XC_SPIN, "STRESS_XC_SPIN", status, reply_op, reply_payload);
        return;
    }
    answer_stress(OP_STRESS_XC_SPIN, stress, reply_op, reply_payload);
}

//: 通量型两项（gga_flux / flux_spin）：`[flux, gradient]` 同宽，调同一个 `context_stress_*`。
void dispatch_stress_flux_pair(std::uint32_t request_op, std::size_t width, std::string_view name,
                               CpuCalculationContext& context,
                               std::span<const FieldValue> fields, std::uint32_t& reply_op,
                               std::vector<std::uint8_t>& reply_payload) {
    if (!stress_ready_or_answer(request_op, name, context, reply_op, reply_payload)) {
        return;
    }
    std::string reason;
    const std::optional<std::vector<double>> flux =
        stress_slab_field(context, fields[0], width, std::string(name) + " flux", reason);
    if (!flux) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    const std::optional<std::vector<double>> gradient =
        stress_slab_field(context, fields[1], width, std::string(name) + " gradient", reason);
    if (!gradient) {
        answer_status(request_op, HOT_STATUS_BAD_REQUEST, reason, reply_op, reply_payload);
        return;
    }
    std::array<double, 6> stress{};
    StressStatus status = StressStatus::BAD_SHAPE;
    if (request_op == OP_STRESS_GGA_FLUX) {
        status = context_stress_gga_flux(context, *flux, *gradient, stress);
    } else {
        status = context_stress_flux_spin(context, *flux, *gradient, stress);
    }
    if (status != StressStatus::OK) {
        answer_kernel_status(request_op, name, status, reply_op, reply_payload);
        return;
    }
    answer_stress(request_op, stress, reply_op, reply_payload);
}

// ---- 0x0213 KB_FROM_PWPROJ（25e-1a：KB 序 P 驻留就地算，逐 k）--------------------------

void dispatch_kb_from_pwproj(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "KB_FROM_PWPROJ ik");
    // 守卫对齐 `context_kb_from_pwproj` 的 assert 链（Release 下 assert 失效 ⇒ 必须先挡）。
    if (!context.setup_done() || !context.kb_ready() || !context.forces_ready() ||
        !context.pwproj_ready() || !context.kb_from_pwproj_ready()) {
        answer_status(OP_KB_FROM_PWPROJ, HOT_STATUS_NOT_READY,
                      "KB_FROM_PWPROJ 须在 SETUP + PREPARE_KB + PREPARE_FORCES + PREPARE_PWPROJ + "
                      "PREPARE_KB_PWPROJ 之后",
                      reply_op, reply_payload);
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_KB_FROM_PWPROJ, HOT_STATUS_NOT_READY,
                      "KB_FROM_PWPROJ 的 ik 越界（nk = " + std::to_string(context.nk()) + "）",
                      reply_op, reply_payload);
        return;
    }
    context_kb_from_pwproj(context, static_cast<std::size_t>(ik));
    answer_success(OP_KB_FROM_PWPROJ, reply_op, reply_payload);
}

// ---- 0x0218 PSINKR（wave-22/B2b：会话驻留惰性块 ensure，驻留侧 iFFT）----------------------

void dispatch_psinkr(CpuCalculationContext& context, std::span<const FieldValue> fields,
                     std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t ik = unsigned_of(fields[0], "PSINKR ik");
    const std::uint64_t iband = unsigned_of(fields[1], "PSINKR iband");
    const std::uint64_t wfc_version = unsigned_of(fields[2], "PSINKR wfc_version");
    if (!context.setup_done() || !context.eigensolve_ready()) {
        answer_status(OP_PSINKR, HOT_STATUS_NOT_READY,
                      "PSINKR 须在 SETUP + PREPARE_EIGENSOLVE 之后", reply_op, reply_payload);
        return;
    }
    if (ik >= context.nk()) {
        answer_status(OP_PSINKR, HOT_STATUS_BAD_REQUEST,
                      "PSINKR 的 ik 越界（nk = " + std::to_string(context.nk()) + "）", reply_op,
                      reply_payload);
        return;
    }
    if (iband >= context.nband()) {
        answer_status(OP_PSINKR, HOT_STATUS_BAD_REQUEST,
                      "PSINKR 的 iband 越界（nband = " + std::to_string(context.nband()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::uint64_t count = context.ensure_psinkr(static_cast<std::size_t>(ik),
                                                      static_cast<std::size_t>(iband),
                                                      wfc_version);
    // wave-22/B6b-2：回复 = 累计 iFFT 计数 = ensure_psinkr/commit_psinkr iFFT（`count`）+
    // 盒路径自行 iFFT（`box_fft_count`）。同 schema/同 U64 字段（不改 wire、不 bump VERSION）；
    // 无盒 act 的会话 `box_fft_count` 恒 0 ⇒ 回复与 B2b 语义逐值不变。
    std::array<FieldValue, 1> reply_fields{};
    reply_fields[0].kind = FieldKind::U64;
    reply_fields[0].integer = static_cast<std::int64_t>(count + context.box_fft_count());
    reply_op = adm::reply_op(OP_PSINKR);
    reply_payload = encode_reply(OP_PSINKR, 0, reply_fields, "");
}

// ---- 0x0300 FETCH_METADATA ------------------------------------------------------------

void dispatch_fetch_metadata(CpuCalculationContext& context, std::uint32_t& reply_op,
                             std::vector<std::uint8_t>& reply_payload) {
    // 每 rank 贡献 2 个 int32（本 rank 的 density z-slab 层数、本 rank 的 max_k ng_w(ik)），
    // 既有 allgather 按 rank 序拼成全局表（ADR-0041 D7 布局表；P=1 即本地量）。
    const CommunicationDomain& comm = context.comm();
    const int nrank = comm.size();
    std::array<std::int32_t, 2> local{static_cast<std::int32_t>(context.nplane_local()),
                                      static_cast<std::int32_t>(per_rank_wave_max(context))};
    std::vector<std::int32_t> gathered(static_cast<std::size_t>(2 * nrank), 0);
    allgather(comm, local.data(), local.size(), gathered.data());
    std::vector<std::int32_t> rank_nplane(static_cast<std::size_t>(nrank), 0);
    std::vector<std::int32_t> wave_ngmax(static_cast<std::size_t>(nrank), 0);
    for (int rank = 0; rank < nrank; ++rank) {
        rank_nplane[static_cast<std::size_t>(rank)] = gathered[static_cast<std::size_t>(2 * rank)];
        wave_ngmax[static_cast<std::size_t>(rank)] =
            gathered[static_cast<std::size_t>(2 * rank + 1)];
    }
    std::uint32_t ready_mask = 0;
    ready_mask |= context.setup_done() ? READY_SETUP : 0u;
    ready_mask |= context.eigensolve_ready() ? READY_EIGENSOLVE : 0u;
    ready_mask |= context.kb_ready() ? READY_KB : 0u;
    ready_mask |= context.rho_ready() ? READY_RHO : 0u;
    ready_mask |= context.potential_ready() ? READY_POTENTIAL : 0u;
    ready_mask |= context.forces_ready() ? READY_FORCES : 0u;
    ready_mask |= context.stress_ready() ? READY_STRESS : 0u;
    ready_mask |= context.pwproj_ready() ? READY_PWPROJ : 0u;
    ready_mask |= context.boxes_ready() ? READY_BOXES : 0u;
    // wave-21/W5：球格点表的就绪位（纯追加位，schema 不变）。
    ready_mask |= context.box_spherical_ready() ? READY_BOX_SPHERICAL : 0u;
    // wave-22/B2a：S1/S2 盒缓存表就绪位（纯追加位，schema 不变）。
    ready_mask |= context.box_cache_ready() ? READY_BOX_CACHE : 0u;
    // wave-22/B2b：长程局域势 G 表 + psinkr 惰性块就绪位（纯追加位，schema 不变）。
    ready_mask |= context.vloc_lr_ready() ? READY_VLOC_LR : 0u;
    ready_mask |= context.psinkr_ready() ? READY_PSINKR : 0u;
    // wave-22/B3：盒局域 FFT plan 缓存 / NUFFT 窗表就绪位（纯追加位，schema 不变）。
    ready_mask |= context.box_fft_ready() ? READY_BOX_FFT : 0u;
    ready_mask |= context.box_spectral_ready() ? READY_BOX_SPECTRAL : 0u;
    ready_mask |= context.box_rank_ready() ? READY_BOX_RANK : 0u;
    const std::array<FieldValue, 15> reply{
        uint32_field(context.ngrid_x()), uint32_field(context.ngrid_y()),
        uint32_field(context.ngrid_z()), float64_field(context.volume()),
        uint32_field(context.nk()), uint32_field(context.nband()),
        uint32_field(context.expansion_factor()),
        // FFTW 全局 planner 的线程数（`init` 经 init_fft_threads 设定；未 INIT 时为 1）。
        uint32_field(static_cast<std::size_t>(fftw_planner_nthreads())),
        uint32_field(context.nplane_local()),
        uint64_field(static_cast<std::uint64_t>(context.ng_local_density())),
        uint32_field(context.forces_natom()), uint32_field(context.forces_nspecies()),
        uint32_field(ready_mask),
        array_field(block_of<std::int32_t>(DTYPE_INT32, {static_cast<std::uint64_t>(nrank)},
                                           rank_nplane.data(), rank_nplane.size())),
        array_field(block_of<std::int32_t>(DTYPE_INT32, {static_cast<std::uint64_t>(nrank)},
                                           wave_ngmax.data(), wave_ngmax.size()))};
    answer_result(OP_FETCH_METADATA, reply, reply_op, reply_payload);
}

} // namespace

void dispatch_primitive_request(CpuCalculationContext& context, std::uint32_t request_op,
                                std::span<const FieldValue> fields, std::uint32_t& reply_op,
                                std::vector<std::uint8_t>& reply_payload) {
    reply_op = 0;
    reply_payload.clear();
    switch (request_op) {
    case OP_EIGENSOLVE:
        require_field_count(fields, 7, "EIGENSOLVE"); // 7 = + residual_tolerance（ADR-0083 D10）
        dispatch_eigensolve(context, fields, reply_op, reply_payload);
        return;
    case OP_HPSI:
        require_field_count(fields, 3, "HPSI");
        dispatch_hpsi(context, fields, reply_op, reply_payload);
        return;
    case OP_RAYLEIGH_RITZ:
        require_field_count(fields, 2, "RAYLEIGH_RITZ");
        dispatch_rayleigh_ritz(context, fields, reply_op, reply_payload);
        return;
    case OP_ACCEPT_WFC:
        require_field_count(fields, 1, "ACCEPT_WFC");
        dispatch_accept_wfc(context, fields, reply_op, reply_payload);
        return;
    case OP_RHO_FROM_WFC:
        require_field_count(fields, 3, "RHO_FROM_WFC");
        dispatch_rho_from_wfc(context, fields, reply_op, reply_payload);
        return;
    case OP_POTENTIAL_GRID:
        require_field_count(fields, 0, "POTENTIAL_GRID");
        dispatch_potential_grid(context, reply_op, reply_payload);
        return;
    case OP_GRID_TO_G:
    case OP_G_TO_GRID:
        require_field_count(fields, 2, request_op == OP_GRID_TO_G ? "GRID_TO_G" : "G_TO_GRID");
        dispatch_grid_transform(context, request_op, fields, reply_op, reply_payload);
        return;
    case OP_FORCES:
        require_field_count(fields, 6, "FORCES");
        dispatch_forces(context, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_KINETIC:
        require_field_count(fields, 2, "STRESS_KINETIC");
        dispatch_stress_kinetic(context, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_NONLOCAL:
        require_field_count(fields, 5, "STRESS_NONLOCAL"); // 18d：+ kappa
        dispatch_stress_nonlocal(context, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_HARTREE:
    case OP_STRESS_XC:
        require_field_count(fields, 1, "STRESS 能量标量");
        dispatch_stress_energy(context, request_op, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_LOCAL:
    case OP_STRESS_NLCC:
        require_field_count(fields, 2, "STRESS 能量标量"); // 18d：能量 + kappa（逐物种项）
        dispatch_stress_energy(context, request_op, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_EWALD:
        require_field_count(fields, 4, "STRESS_EWALD");
        dispatch_stress_ewald(context, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_XC_SPIN:
        require_field_count(fields, 3, "STRESS_XC_SPIN");
        dispatch_stress_xc_spin(context, fields, reply_op, reply_payload);
        return;
    case OP_STRESS_GGA_FLUX:
        require_field_count(fields, 2, "STRESS_GGA_FLUX");
        dispatch_stress_flux_pair(OP_STRESS_GGA_FLUX, 3U, "STRESS_GGA_FLUX", context, fields,
                                  reply_op, reply_payload);
        return;
    case OP_STRESS_FLUX_SPIN:
        require_field_count(fields, 2, "STRESS_FLUX_SPIN");
        dispatch_stress_flux_pair(OP_STRESS_FLUX_SPIN, 6U, "STRESS_FLUX_SPIN", context, fields,
                                  reply_op, reply_payload);
        return;
    case OP_FETCH_METADATA:
        require_field_count(fields, 0, "FETCH_METADATA");
        dispatch_fetch_metadata(context, reply_op, reply_payload);
        return;
    case OP_KB_FROM_PWPROJ:
        require_field_count(fields, 1, "KB_FROM_PWPROJ");
        dispatch_kb_from_pwproj(context, fields, reply_op, reply_payload);
        return;
    // wave-22/B2b：psinkr 惰性 ensure（驻留侧 iFFT；等价于 `ensure_psinkr`）。
    case OP_PSINKR:
        require_field_count(fields, 3, "PSINKR");
        dispatch_psinkr(context, fields, reply_op, reply_payload);
        return;
    // wave-22/B6a-1b：小盒策略 act 四 op（0x0214–0x0217）路由接回 `server/box_kernels.*`
    // 协议骨架（字段数/请求校验/状态码在其内统一处理；集体守卫 case 见 `dispatch_control.cpp`）。
    case OP_BOX_VLOC_SR:
    case OP_BOX_VLOC_LR:
    case OP_BOX_KB_UNIFORM:
    case OP_BOX_KB_SPHERICAL:
        dispatch_box_request(context, request_op, fields, reply_op, reply_payload);
        return;
    case OP_BOX_HPSI:
        dispatch_box_hpsi(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_EIGENSOLVE:
        dispatch_box_eigensolve(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_DOMAIN_STATS:
        dispatch_box_domain_stats(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_ENERGY:
        dispatch_box_energy(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_FORCES:
        dispatch_box_forces(context, fields, reply_op, reply_payload);
        return;
    case OP_BOX_STRESS:
        dispatch_box_stress(context, fields, reply_op, reply_payload);
        return;
    case OP_QUADRATIC_CONTRACT:
        dispatch_quadratic_contract(context, fields, reply_op, reply_payload);
        return;
    case OP_FIELD_FORM_FACTOR:
        dispatch_field_form_factor(context, fields, reply_op, reply_payload);
        return;
    case OP_POINT_STENCIL_STORE:
        dispatch_stencil_store(context, fields, reply_op, reply_payload);
        return;
    case OP_POINT_STENCIL_GATHER:
        dispatch_stencil_gather(context, fields, reply_op, reply_payload);
        return;
    case OP_POINT_STENCIL_SCATTER:
        dispatch_stencil_scatter(context, fields, reply_op, reply_payload);
        return;
    case OP_RADIAL_BASIS_TABLE:
        dispatch_radial_basis(context, fields, reply_op, reply_payload);
        return;
    default:
        reject("dispatch_primitive_request 未登记 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
