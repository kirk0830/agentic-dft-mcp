#include "server/dispatch_control.h"

#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"

#include "server/dispatch_graph.h"
#include "server/dispatch_hot.h"
#include "server/field_io.h"

namespace adm {
namespace {

//: HELLO_ACK 的 `server_version`（§B2 第 4 字段：server 构建版本串）。
constexpr std::string_view SERVER_VERSION = "adm_compute_server/0.1.0";
//: FFTW 线程数防御上限（客户端逻辑错误，不是物理约束；context.init 只要求 >= 1）。
constexpr std::uint64_t MAX_THREADS = 1024;
//: 能带数防御上限（防病态请求触发巨量分配；物理上远小于此）。
constexpr std::uint64_t MAX_BAND = 1u << 16;
//: 数组元素数防御上限之外的形状检查都交给 codec（先校验后分配）。

// ---- 出站数组块（与 dispatch_hot.cpp 的同类 server 局部助手同形） -------------------------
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

// 结构不符 = 协议错误（fail-fast，与 M1 codec「元素个数/类型不符」同口径）。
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

//: 无符号整数域取值（U16/U32/U64 的 `integer` 恒非负；负值即协议错）。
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

void require_dtype(const ArrayBlock& block, std::uint8_t dtype_code, std::string_view what) {
    if (block.dtype_code != dtype_code) {
        reject(std::string(what) + " 的数组 dtype 与 op 契约不符");
    }
}

//: 数组块 → 主机序值向量。`ArrayBlock.data` 已是主机序原始字节（wire 逐元素 LE；LE 主机相同）。
template <typename Value>
std::vector<Value> values_of(const ArrayBlock& block, std::uint8_t dtype_code,
                             std::string_view what) {
    require_dtype(block, dtype_code, what);
    if (block.data.size() % sizeof(Value) != 0) {
        reject(std::string(what) + " 的数组字节数与 dtype 不符");
    }
    std::vector<Value> values(block.data.size() / sizeof(Value));
    if (!block.data.empty()) {
        std::memcpy(values.data(), block.data.data(), block.data.size());
    }
    return values;
}

//: 字段 → 数组块（ARRAY 种类，不是 None 哨兵）。
const ArrayBlock& array_of(const FieldValue& value, std::string_view what) {
    if (value.kind != FieldKind::ARRAY) {
        reject(std::string(what) + " 需要显式数组（本卡不接受 None 哨兵）");
    }
    return value.array;
}

std::vector<double> doubles_of(const FieldValue& value, std::string_view what) {
    return values_of<double>(array_of(value, what), DTYPE_FLOAT64, what);
}

//: int32 数组 → `std::vector<int>`（prepare_* 形参是 `std::span<const int>`）。
std::vector<int> int32_of(const FieldValue& value, std::string_view what) {
    static_assert(sizeof(int) == sizeof(std::int32_t), "int 必须是 32 位（prepare_* 形参契约）");
    return values_of<int>(array_of(value, what), DTYPE_INT32, what);
}

std::vector<std::uint8_t> bytes_of(const FieldValue& value, std::string_view what) {
    return values_of<std::uint8_t>(array_of(value, what), DTYPE_UINT8, what);
}

//: 语义失败 → 可恢复的 `[status][message]` 回复（context 保持完好）。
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

//: HELLO 回复：4 字段 `version / nrank / server_flags / server_version`（§B2 冻结）。
std::vector<std::uint8_t> hello_ack_payload(const CpuCalculationContext& context) {
    std::array<FieldValue, 4> fields{};
    fields[0].kind = FieldKind::U32;
    fields[0].integer = static_cast<std::int64_t>(RPC_VERSION);
    fields[1].kind = FieldKind::U32;
    fields[1].integer = static_cast<std::int64_t>(context.comm().size());
    fields[2].kind = FieldKind::U32;
    fields[2].integer = static_cast<std::int64_t>(SERVER_FLAG_ENDIAN_MARKER);
    fields[3].kind = FieldKind::STRING;
    fields[3].text = std::string(SERVER_VERSION);
    return encode_payload(OP_HELLO_ACK, fields);
}

// ---- 生命周期组 ---------------------------------------------------------------------

void dispatch_init(CpuCalculationContext& context, std::span<const FieldValue> fields,
                   bool& init_done, std::uint32_t& reply_op,
                   std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t n_threads =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "INIT"), "INIT n_threads");
    if (init_done) {
        answer_status(OP_INIT, SERVER_STATUS_CONFLICT,
                      "INIT 只能一次（FFTW planner 是进程级全局态）", reply_op, reply_payload);
        return;
    }
    if (n_threads < 1 || n_threads > MAX_THREADS) {
        answer_status(OP_INIT, SERVER_STATUS_BAD_REQUEST, "INIT n_threads 须在 1..1024", reply_op,
                      reply_payload);
        return;
    }
    context.init(static_cast<int>(n_threads));
    init_done = true;
    answer_success(OP_INIT, reply_op, reply_payload);
}

void dispatch_setup(CpuCalculationContext& context, std::span<const FieldValue> fields,
                    std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::vector<double> lattice = doubles_of(fields[0], "SETUP lattice");
    const double cutoff = real_of(fields[1], "SETUP cutoff");
    const std::vector<double> k_cart = doubles_of(fields[2], "SETUP k_cart");
    // 以下三项是 setup 的 debug 断言，必须在**调 context 之前**以语义失败挡住
    // （断言在客户端输入上触发就成了进程死亡，而契约要求可恢复）。
    if (lattice.size() != 9) {
        answer_status(OP_SETUP, SERVER_STATUS_BAD_REQUEST,
                      "SETUP lattice 必须恰 9 项（行主序，Bohr）", reply_op, reply_payload);
        return;
    }
    if (!(cutoff > 0.0)) {
        answer_status(OP_SETUP, SERVER_STATUS_BAD_REQUEST, "SETUP cutoff 必须为正（Hartree）",
                      reply_op, reply_payload);
        return;
    }
    if (k_cart.empty() || k_cart.size() % 3 != 0) {
        answer_status(OP_SETUP, SERVER_STATUS_BAD_REQUEST,
                      "SETUP k_cart 须为空以外的 3·nk 项（Bohr^-1）", reply_op, reply_payload);
        return;
    }
    context.setup(lattice, cutoff, k_cart);
    answer_success(OP_SETUP, reply_op, reply_payload);
}

void dispatch_prepare_eigensolve(CpuCalculationContext& context, std::span<const FieldValue> fields,
                                 std::uint32_t& reply_op,
                                 std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t nband = unsigned_of(
        typed_field(fields, 0, FieldKind::U32, "PREPARE_EIGENSOLVE"), "PREPARE_EIGENSOLVE nband");
    const std::uint64_t expansion = unsigned_of(fields[1], "PREPARE_EIGENSOLVE expansion_factor");
    if (!context.setup_done()) {
        answer_status(OP_PREPARE_EIGENSOLVE, SERVER_STATUS_CONFLICT,
                      "PREPARE_EIGENSOLVE 须在 SETUP 之后", reply_op, reply_payload);
        return;
    }
    if (nband < 1 || nband > MAX_BAND) {
        answer_status(OP_PREPARE_EIGENSOLVE, SERVER_STATUS_BAD_REQUEST, "nband 须在 1..65536",
                      reply_op, reply_payload);
        return;
    }
    if (expansion < 2) {
        answer_status(OP_PREPARE_EIGENSOLVE, SERVER_STATUS_BAD_REQUEST,
                      "expansion_factor 至少为 2（Davidson ndim=2 契约）", reply_op, reply_payload);
        return;
    }
    context.prepare_eigensolve(static_cast<std::size_t>(nband),
                               static_cast<std::size_t>(expansion));
    answer_success(OP_PREPARE_EIGENSOLVE, reply_op, reply_payload);
}

void dispatch_prepare_kb(CpuCalculationContext& context, std::span<const FieldValue> fields,
                         std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::vector<int> angular = int32_of(fields[0], "PREPARE_KB angular_momenta");
    const std::uint64_t natom =
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "PREPARE_KB"), "PREPARE_KB natom");
    if (!context.setup_done()) {
        answer_status(OP_PREPARE_KB, SERVER_STATUS_CONFLICT, "PREPARE_KB 须在 SETUP 之后", reply_op,
                      reply_payload);
        return;
    }
    if (natom < 1) {
        answer_status(OP_PREPARE_KB, SERVER_STATUS_BAD_REQUEST, "natom 至少为 1", reply_op,
                      reply_payload);
        return;
    }
    if (angular.empty()) {
        answer_status(OP_PREPARE_KB, SERVER_STATUS_BAD_REQUEST, "angular_momenta 不能为空",
                      reply_op, reply_payload);
        return;
    }
    for (const int angular_momentum : angular) {
        if (angular_momentum < 0) {
            answer_status(OP_PREPARE_KB, SERVER_STATUS_BAD_REQUEST, "angular_momenta 不能为负",
                          reply_op, reply_payload);
            return;
        }
    }
    // MS-C1：forces 已备料且物种列偏移总秩 != kb rank 时 C++ 显式抛 std::invalid_argument；
    // 转可恢复 BAD_REQUEST（禁异常逃出 dispatch，否则服务端进程死亡）。全 rank 同输入同判定。
    try {
        context.prepare_kb(angular, static_cast<std::size_t>(natom));
    } catch (const std::invalid_argument& error) {
        answer_status(OP_PREPARE_KB, SERVER_STATUS_BAD_REQUEST, error.what(), reply_op,
                      reply_payload);
        return;
    }
    answer_success(OP_PREPARE_KB, reply_op, reply_payload);
}

void dispatch_prepare_staging(CpuCalculationContext& context, std::uint32_t request_op,
                              std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done()) {
        answer_status(request_op, SERVER_STATUS_CONFLICT, "该 PREPARE 须在 SETUP 之后", reply_op,
                      reply_payload);
        return;
    }
    if (request_op == OP_PREPARE_RHO) {
        context.prepare_rho();
    } else {
        context.prepare_potential();
    }
    answer_success(request_op, reply_op, reply_payload);
}

void dispatch_prepare_forces(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t natom = unsigned_of(
        typed_field(fields, 0, FieldKind::U32, "PREPARE_FORCES"), "PREPARE_FORCES natom");
    const FieldValue& angular_field = typed_field(fields, 1, FieldKind::RAGGED, "PREPARE_FORCES");
    const FieldValue& radial_field = typed_field(fields, 2, FieldKind::RAGGED, "PREPARE_FORCES");
    const std::vector<std::uint8_t> presence = bytes_of(fields[3], "PREPARE_FORCES presence");
    const std::vector<int> species_index = int32_of(fields[4], "PREPARE_FORCES species_index");
    const double cutoff_rho = real_of(fields[5], "PREPARE_FORCES cutoff_rho");
    if (!context.setup_done() || !context.eigensolve_ready()) {
        answer_status(OP_PREPARE_FORCES, SERVER_STATUS_CONFLICT,
                      "PREPARE_FORCES 须在 SETUP + PREPARE_EIGENSOLVE 之后", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t nspecies = angular_field.items.size();
    if (natom < 1 || nspecies < 1) {
        answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST,
                      "natom 与物种数（ragged angular 项数）至少为 1", reply_op, reply_payload);
        return;
    }
    if (radial_field.items.size() != nspecies || presence.size() != nspecies) {
        answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST,
                      "radial_sizes / presence 长度须等于物种数", reply_op, reply_payload);
        return;
    }
    if (species_index.size() != natom && (!species_index.empty() || nspecies > 1)) {
        answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST,
                      "species_index 须为长度 natom（多物种必需）", reply_op, reply_payload);
        return;
    }
    if (!(cutoff_rho > 0.0)) {
        answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST,
                      "cutoff_rho 必须为正（Hartree）", reply_op, reply_payload);
        return;
    }
    // ragged radial_sizes：逐物种 1 元素数组承载 nmesh 计数（M3 侧同形）。
    std::vector<std::size_t> radial_sizes;
    radial_sizes.reserve(nspecies);
    for (const ArrayBlock& item : radial_field.items) {
        if (item.data.size() != sizeof(std::int32_t)) {
            answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST,
                          "radial_sizes 每项须为 1 元素 int32（nmesh）", reply_op, reply_payload);
            return;
        }
        std::int32_t nmesh = 0;
        std::memcpy(&nmesh, item.data.data(), sizeof(nmesh));
        if (nmesh <= 0) {
            answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST, "radial_sizes 每项须为正",
                          reply_op, reply_payload);
            return;
        }
        radial_sizes.push_back(static_cast<std::size_t>(nmesh));
    }
    std::vector<std::vector<int>> angular_by_species;
    angular_by_species.reserve(nspecies);
    for (const ArrayBlock& item : angular_field.items) {
        angular_by_species.push_back(values_of<int>(item, DTYPE_INT32, "PREPARE_FORCES angular"));
    }
    std::vector<std::span<const int>> angular_views;
    angular_views.reserve(nspecies);
    for (const std::vector<int>& per_species : angular_by_species) {
        angular_views.emplace_back(per_species);
    }
    for (const int angular_momentum : species_index) {
        if (angular_momentum < 0 || static_cast<std::size_t>(angular_momentum) >= nspecies) {
            answer_status(OP_PREPARE_FORCES, SERVER_STATUS_BAD_REQUEST, "species_index 标签越界",
                          reply_op, reply_payload);
            return;
        }
    }
    context.prepare_forces(static_cast<std::size_t>(natom), angular_views, radial_sizes, presence,
                           species_index, cutoff_rho);
    answer_success(OP_PREPARE_FORCES, reply_op, reply_payload);
}

void dispatch_prepare_stress(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const double alpha =
        real_of(typed_field(fields, 0, FieldKind::F64, "PREPARE_STRESS"), "PREPARE_STRESS alpha");
    // 18d：逐物种槽数由客户端显式给出（wire 上没有别的来源——`prepare_forces` 的物种数在
    // server 侧只体现为 `forces_nspecies()`，而槽位定尺必须由请求与既有备料**同时**确认）。
    const std::uint64_t nspecies = unsigned_of(
        typed_field(fields, 1, FieldKind::U32, "PREPARE_STRESS nspecies"), "PREPARE_STRESS nspecies");
    if (!context.setup_done() || !context.eigensolve_ready() || !context.kb_ready() ||
        !context.forces_ready() || !context.pwproj_ready()) {
        answer_status(OP_PREPARE_STRESS, SERVER_STATUS_CONFLICT,
                      "PREPARE_STRESS 须在 SETUP + PREPARE_EIGENSOLVE + PREPARE_KB + "
                      "PREPARE_FORCES + PREPARE_PWPROJ 之后（应力径向表消费 pwproj F 组、"
                      "耦合块消费驻留 kb_c_block；25e-1b wire 时序门）",
                      reply_op, reply_payload);
        return;
    }
    if (nspecies < 1) {
        answer_status(OP_PREPARE_STRESS, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_STRESS 的 nspecies 至少为 1（逐物种槽位逐物种定尺）", reply_op,
                      reply_payload);
        return;
    }
    if (nspecies != context.forces_nspecies()) {
        answer_status(OP_PREPARE_STRESS, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_STRESS 的 nspecies（" + std::to_string(nspecies) +
                          "）须等于 PREPARE_FORCES 的物种数（" +
                          std::to_string(context.forces_nspecies()) +
                          "）：逐物种槽位与 forces 的 UPF 表同域",
                      reply_op, reply_payload);
        return;
    }
    if (!(alpha > 0.0) || !std::isfinite(alpha)) {
        answer_status(OP_PREPARE_STRESS, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_STRESS 的 alpha 必须为正的有限值（Bohr^-2）", reply_op,
                      reply_payload);
        return;
    }
    context.prepare_stress(alpha, static_cast<std::size_t>(nspecies));
    answer_success(OP_PREPARE_STRESS, reply_op, reply_payload);
}

// ---- 25e-1a：pwproj 备料 + KB 列序置换表备料 -----------------------------------------
// 守卫对齐 C++ assert 链（`cpu_calculation_context.cpp` 的 prepare_pwproj /
// prepare_kb_from_pwproj）；所有 `std::invalid_argument` 触发条件在调用前以可恢复语义拒绝挡住
// （dispatch 不允许让异常逃出成为协议/进程死亡）。

//: ragged 字段 → 逐物种 int32 列表（dtype 不符属结构不符 → RpcProtocolError）。
std::vector<std::vector<int>> ragged_int32_by_species(const FieldValue& field, std::string_view what) {
    std::vector<std::vector<int>> per_species;
    per_species.reserve(field.items.size());
    for (const ArrayBlock& item : field.items) {
        per_species.push_back(values_of<int>(item, DTYPE_INT32, what));
    }
    return per_species;
}

//: 通道元数据校验（镜像 `require_pwproj_channels`：同长、非负、同物种内 (l, ζ) 升序）。
bool channels_ascending(const std::vector<int>& angular, const std::vector<int>& indices,
                        std::size_t kappa, std::string& reason) {
    if (angular.size() != indices.size()) {
        reason = "PREPARE_PWPROJ 物种 " + std::to_string(kappa) +
                 " 的 angular_momenta 与 radial_indices 须同长";
        return false;
    }
    for (std::size_t channel = 0; channel < angular.size(); ++channel) {
        if (angular[channel] < 0 || indices[channel] < 0) {
            reason = "PREPARE_PWPROJ 物种 " + std::to_string(kappa) +
                     " 的 angular_momenta/radial_indices 须非负";
            return false;
        }
        if (channel == 0U) {
            continue;
        }
        const bool ascending = angular[channel] > angular[channel - 1U] ||
                               (angular[channel] == angular[channel - 1U] &&
                                indices[channel] >= indices[channel - 1U]);
        if (!ascending) {
            reason = "PREPARE_PWPROJ 物种 " + std::to_string(kappa) + " 的通道须按 (l, ζ) 升序";
            return false;
        }
    }
    return true;
}

void dispatch_prepare_pwproj(CpuCalculationContext& context, std::span<const FieldValue> fields,
                             std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    const std::uint64_t natom = unsigned_of(
        typed_field(fields, 0, FieldKind::U32, "PREPARE_PWPROJ"), "PREPARE_PWPROJ natom");
    const FieldValue& angular_field = typed_field(fields, 1, FieldKind::RAGGED, "PREPARE_PWPROJ");
    const FieldValue& index_field = typed_field(fields, 2, FieldKind::RAGGED, "PREPARE_PWPROJ");
    const FieldValue& radial_field = typed_field(fields, 3, FieldKind::RAGGED, "PREPARE_PWPROJ");
    if (!context.setup_done() || !context.kb_ready() || !context.forces_ready()) {
        answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_CONFLICT,
                      "PREPARE_PWPROJ 须在 SETUP + PREPARE_KB + PREPARE_FORCES 之后", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t nspecies = angular_field.items.size();
    if (natom < 1 || nspecies < 1) {
        answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_PWPROJ 的 natom 与物种数（ragged angular 项数）至少为 1", reply_op,
                      reply_payload);
        return;
    }
    if (index_field.items.size() != nspecies || radial_field.items.size() != nspecies) {
        answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_PWPROJ 的 radial_indices / radial_sizes 项数须等于物种数", reply_op,
                      reply_payload);
        return;
    }
    if (natom != context.forces_natom()) {
        answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_PWPROJ 的 natom（" + std::to_string(natom) +
                          "）须等于 PREPARE_FORCES 的原子数（" +
                          std::to_string(context.forces_natom()) + "）",
                      reply_op, reply_payload);
        return;
    }
    // 结构不符（数组 dtype/字节数）先由 values_of 以 RpcProtocolError 挡掉。
    const std::vector<std::vector<int>> angular_by_species =
        ragged_int32_by_species(angular_field, "PREPARE_PWPROJ angular");
    const std::vector<std::vector<int>> index_by_species =
        ragged_int32_by_species(index_field, "PREPARE_PWPROJ radial_indices");
    std::vector<std::size_t> radial_sizes;
    radial_sizes.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        const ArrayBlock& item = radial_field.items[kappa];
        if (item.data.size() != sizeof(std::int32_t)) {
            answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                          "radial_sizes 每项须为 1 元素 int32（nmesh）", reply_op, reply_payload);
            return;
        }
        std::int32_t nmesh = 0;
        std::memcpy(&nmesh, item.data.data(), sizeof(nmesh));
        if (nmesh < 1) {
            answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                          "radial_sizes 每项须为正", reply_op, reply_payload);
            return;
        }
        radial_sizes.push_back(static_cast<std::size_t>(nmesh));
    }
    std::vector<std::span<const int>> angular_views;
    std::vector<std::span<const int>> index_views;
    angular_views.reserve(nspecies);
    index_views.reserve(nspecies);
    std::string reason;
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        if (!channels_ascending(angular_by_species[kappa], index_by_species[kappa], kappa,
                                reason)) {
            answer_status(OP_PREPARE_PWPROJ, SERVER_STATUS_BAD_REQUEST, reason, reply_op,
                          reply_payload);
            return;
        }
        angular_views.emplace_back(angular_by_species[kappa]);
        index_views.emplace_back(index_by_species[kappa]);
    }
    context.prepare_pwproj(static_cast<std::size_t>(natom), angular_views, index_views,
                           radial_sizes);
    answer_success(OP_PREPARE_PWPROJ, reply_op, reply_payload);
}

void dispatch_prepare_kb_pwproj(CpuCalculationContext& context,
                                std::span<const FieldValue> fields, std::uint32_t& reply_op,
                                std::vector<std::uint8_t>& reply_payload) {
    const std::vector<int> columns_input = int32_of(fields[0], "PREPARE_KB_PWPROJ columns");
    if (!context.setup_done() || !context.kb_ready() || !context.pwproj_ready()) {
        answer_status(OP_PREPARE_KB_PWPROJ, SERVER_STATUS_CONFLICT,
                      "PREPARE_KB_PWPROJ 须在 SETUP + PREPARE_KB + PREPARE_PWPROJ 之后", reply_op,
                      reply_payload);
        return;
    }
    const std::size_t kb_rank = context.kb_rank();
    const std::size_t column_total = context.pwproj_column_total();
    if (columns_input.size() != kb_rank) {
        answer_status(OP_PREPARE_KB_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_KB_PWPROJ 的置换表长度 " + std::to_string(columns_input.size()) +
                          " != PREPARE_KB 的 kb_rank " + std::to_string(kb_rank) +
                          "（须由 mapping.pwproj_column_indices() 提供）",
                      reply_op, reply_payload);
        return;
    }
    std::vector<std::uint8_t> taken(column_total, 0U);
    std::vector<std::size_t> columns;
    columns.reserve(columns_input.size());
    for (std::size_t kb_column = 0; kb_column < columns_input.size(); ++kb_column) {
        const int value = columns_input[kb_column];
        if (value < 0 || static_cast<std::size_t>(value) >= column_total) {
            answer_status(OP_PREPARE_KB_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_KB_PWPROJ 的置换表第 " + std::to_string(kb_column) + " 项 " +
                              std::to_string(value) + " 越界：值域 [0, " +
                              std::to_string(column_total) + ")",
                          reply_op, reply_payload);
            return;
        }
        const std::size_t source = static_cast<std::size_t>(value);
        if (taken[source] != 0U) {
            answer_status(OP_PREPARE_KB_PWPROJ, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_KB_PWPROJ 的置换表非单射（pwproj 列 " + std::to_string(source) +
                              " 被重复引用）",
                          reply_op, reply_payload);
            return;
        }
        taken[source] = 1U;
        columns.push_back(source);
    }
    context.prepare_kb_from_pwproj(columns);
    answer_success(OP_PREPARE_KB_PWPROJ, reply_op, reply_payload);
}

// ---- wave-18/B1：mask 径向表槽位备料（逐物种定尺；内容由 PUSH_FIELD 下行） ------------------

void dispatch_prepare_mask_radial(CpuCalculationContext& context,
                                  std::span<const FieldValue> fields, std::uint32_t& reply_op,
                                  std::vector<std::uint8_t>& reply_payload) {
    // 就绪检查先于字段解码（与 field_io 两个 exchange dispatcher 对齐：未就绪先回 NOT_READY，
    // 不因错误载荷先抛协议错）。
    if (!context.setup_done()) {
        answer_status(OP_PREPARE_MASK_RADIAL, SERVER_STATUS_CONFLICT,
                      "PREPARE_MASK_RADIAL 须在 SETUP 之后", reply_op, reply_payload);
        return;
    }
    const std::uint64_t nspecies =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "PREPARE_MASK_RADIAL"),
                    "PREPARE_MASK_RADIAL nspecies");
    const FieldValue& sizes_field =
        typed_field(fields, 1, FieldKind::RAGGED, "PREPARE_MASK_RADIAL");
    if (nspecies < 1) {
        answer_status(OP_PREPARE_MASK_RADIAL, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_MASK_RADIAL 的 nspecies 至少为 1", reply_op, reply_payload);
        return;
    }
    if (sizes_field.items.size() != nspecies) {
        answer_status(OP_PREPARE_MASK_RADIAL, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_MASK_RADIAL 的 mask_sizes 项数须等于 nspecies", reply_op,
                      reply_payload);
        return;
    }
    std::vector<std::size_t> mask_sizes;
    mask_sizes.reserve(nspecies);
    for (const ArrayBlock& item : sizes_field.items) {
        if (item.dtype_code != DTYPE_INT32 || item.data.size() != sizeof(std::int32_t)) {
            answer_status(OP_PREPARE_MASK_RADIAL, SERVER_STATUS_BAD_REQUEST,
                          "mask_sizes 每项须为 1 元素 int32（nmesh 形态）", reply_op,
                          reply_payload);
            return;
        }
        std::int32_t size = 0;
        std::memcpy(&size, item.data.data(), sizeof(size));
        if (size < 1) {
            answer_status(OP_PREPARE_MASK_RADIAL, SERVER_STATUS_BAD_REQUEST,
                          "mask_sizes 每项须为正", reply_op, reply_payload);
            return;
        }
        if (static_cast<std::size_t>(size) > MASK_RADIAL_LIMIT) {
            answer_status(OP_PREPARE_MASK_RADIAL, SERVER_STATUS_BAD_REQUEST,
                          "mask_sizes 每项超出上界 " + std::to_string(MASK_RADIAL_LIMIT) +
                              "（防失误/恶意帧触发巨量驻留分配）",
                          reply_op, reply_payload);
            return;
        }
        mask_sizes.push_back(static_cast<std::size_t>(size));
    }
    context.prepare_mask_radial(static_cast<std::size_t>(nspecies), mask_sizes);
    answer_success(OP_PREPARE_MASK_RADIAL, reply_op, reply_payload);
}

// ---- wave-21/E3（ADR-0062 K3）：小盒几何槽位备料（盒自有格点五场由 PUSH_FIELD 下行） ----------
// wave-22/B5-del（ADR-0064 D6.5）：旧全局子集几何的 offsets/nimage 两槽退役，payload 缩为
// `[nbox u32, box_grid_offsets int64 array]`（盒自有格点 prod(n_a) 前缀和）。

void dispatch_prepare_boxes(CpuCalculationContext& context, std::span<const FieldValue> fields,
                            std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done()) {
        answer_status(OP_PREPARE_BOXES, SERVER_STATUS_CONFLICT, "PREPARE_BOXES 须在 SETUP 之后",
                      reply_op, reply_payload);
        return;
    }
    const std::uint64_t box_count = unsigned_of(
        typed_field(fields, 0, FieldKind::U32, "PREPARE_BOXES"), "PREPARE_BOXES nbox");
    const FieldValue& grid_offsets_field =
        typed_field(fields, 1, FieldKind::ARRAY, "PREPARE_BOXES");
    const std::vector<std::int64_t> raw_grid_offsets =
        values_of<std::int64_t>(array_of(grid_offsets_field, "PREPARE_BOXES box_grid_offsets"),
                                DTYPE_INT64, "PREPARE_BOXES box_grid_offsets");
    if (box_count < 1 || raw_grid_offsets.size() != box_count + 1) {
        answer_status(OP_PREPARE_BOXES, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOXES 的 box_grid_offsets 长度须为 nbox + 1（nbox >= 1）", reply_op,
                      reply_payload);
        return;
    }
    std::vector<std::size_t> grid_offsets;
    grid_offsets.reserve(raw_grid_offsets.size());
    for (const std::int64_t value : raw_grid_offsets) {
        if (value < 0) {
            answer_status(OP_PREPARE_BOXES, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_BOXES 的 box_grid_offsets 不得含负值（前缀和）", reply_op,
                          reply_payload);
            return;
        }
        grid_offsets.push_back(static_cast<std::size_t>(value));
    }
    if (grid_offsets[0] != 0U) {
        answer_status(OP_PREPARE_BOXES, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOXES 的 box_grid_offsets[0] 须为 0", reply_op, reply_payload);
        return;
    }
    for (std::size_t box = 1U; box < grid_offsets.size(); ++box) {
        if (grid_offsets[box] < grid_offsets[box - 1U]) {
            answer_status(OP_PREPARE_BOXES, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_BOXES 的 box_grid_offsets 须非递减（前缀和）", reply_op,
                          reply_payload);
            return;
        }
    }
    if (grid_offsets.back() > BOX_GEOMETRY_LIMIT || box_count > BOX_GEOMETRY_LIMIT / 3U) {
        answer_status(OP_PREPARE_BOXES, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOXES 的盒自有格点总数或盒数超出上界 " +
                          std::to_string(BOX_GEOMETRY_LIMIT),
                      reply_op, reply_payload);
        return;
    }
    context.prepare_boxes(grid_offsets);
    answer_success(OP_PREPARE_BOXES, reply_op, reply_payload);
}

// ---- wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划驻留槽（Python 构建 + 一次下推） ----
// payload = `[nrank u32, nbox u32, positions_key u64, declaration_key u64,
//             owned_ranges int64 array (2·nrank), route int64 array (nbox)]`；
// 回复 = `build_count` u64（同值不重建，计数不变；C++ 只消费，不推导计划）。
void dispatch_prepare_box_rank(CpuCalculationContext& context, std::span<const FieldValue> fields,
                               std::uint32_t& reply_op,
                               std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done() || !context.boxes_ready()) {
        answer_status(OP_PREPARE_BOX_RANK, SERVER_STATUS_CONFLICT,
                      "PREPARE_BOX_RANK 须在 SETUP + PREPARE_BOXES 之后", reply_op,
                      reply_payload);
        return;
    }
    const std::uint64_t nrank =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "PREPARE_BOX_RANK"),
                    "PREPARE_BOX_RANK nrank");
    const std::uint64_t box_count =
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "PREPARE_BOX_RANK"),
                    "PREPARE_BOX_RANK nbox");
    const std::uint64_t positions_key =
        unsigned_of(typed_field(fields, 2, FieldKind::U64, "PREPARE_BOX_RANK"),
                    "PREPARE_BOX_RANK positions_key");
    const std::uint64_t declaration_key =
        unsigned_of(typed_field(fields, 3, FieldKind::U64, "PREPARE_BOX_RANK"),
                    "PREPARE_BOX_RANK declaration_key");
    const std::vector<std::int64_t> raw_ranges =
        values_of<std::int64_t>(array_of(fields[4], "PREPARE_BOX_RANK owned_ranges"), DTYPE_INT64,
                                "PREPARE_BOX_RANK owned_ranges");
    const std::vector<std::int64_t> raw_route =
        values_of<std::int64_t>(array_of(fields[5], "PREPARE_BOX_RANK route"), DTYPE_INT64,
                                "PREPARE_BOX_RANK route");
    if (nrank < 1U || raw_ranges.size() != nrank * 2U || raw_route.size() != box_count ||
        box_count != context.boxes_count()) {
        answer_status(OP_PREPARE_BOX_RANK, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOX_RANK 的 nrank/nbox 或 owned_ranges(2·nrank)/route(nbox) 长度不符",
                      reply_op, reply_payload);
        return;
    }
    std::vector<std::size_t> owned_ranges;
    owned_ranges.reserve(raw_ranges.size());
    for (const std::int64_t value : raw_ranges) {
        if (value < 0) {
            answer_status(OP_PREPARE_BOX_RANK, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_BOX_RANK 的 owned_ranges 不得含负值", reply_op, reply_payload);
            return;
        }
        owned_ranges.push_back(static_cast<std::size_t>(value));
    }
    std::vector<std::size_t> route;
    route.reserve(raw_route.size());
    for (const std::int64_t value : raw_route) {
        if (value < 0) {
            answer_status(OP_PREPARE_BOX_RANK, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_BOX_RANK 的 route 不得含负值", reply_op, reply_payload);
            return;
        }
        route.push_back(static_cast<std::size_t>(value));
    }
    std::uint64_t build_count = 0U;
    try {
        build_count = context.prepare_box_rank_plan(
            static_cast<std::size_t>(nrank), owned_ranges, route, positions_key, declaration_key);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_PREPARE_BOX_RANK, SERVER_STATUS_BAD_REQUEST, error.what(), reply_op,
                      reply_payload);
        return;
    }
    FieldValue count_field;
    count_field.kind = FieldKind::U64;
    count_field.present = true;
    count_field.integer = static_cast<std::int64_t>(build_count);
    reply_op = adm::reply_op(OP_PREPARE_BOX_RANK);
    reply_payload = encode_reply(OP_PREPARE_BOX_RANK, 0, std::span<const FieldValue>(&count_field, 1), "");
}

// ---- wave-21/E4（ADR-0062 K2）：球格点求积表槽位备料（两表随请求下行） ------------------------

void dispatch_prepare_box_spherical(CpuCalculationContext& context,
                                    std::span<const FieldValue> fields, std::uint32_t& reply_op,
                                    std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done()) {
        answer_status(OP_PREPARE_BOX_SPHERICAL, SERVER_STATUS_CONFLICT,
                      "PREPARE_BOX_SPHERICAL 须在 SETUP 之后", reply_op, reply_payload);
        return;
    }
    const std::vector<double> points =
        values_of<double>(array_of(fields[0], "PREPARE_BOX_SPHERICAL box_spherical_points"),
                          DTYPE_FLOAT64, "PREPARE_BOX_SPHERICAL box_spherical_points");
    const std::vector<double> weights =
        values_of<double>(array_of(fields[1], "PREPARE_BOX_SPHERICAL box_spherical_weights"),
                          DTYPE_FLOAT64, "PREPARE_BOX_SPHERICAL box_spherical_weights");
    if (points.size() % 3U != 0U || weights.size() * 3U != points.size() || points.empty()) {
        answer_status(OP_PREPARE_BOX_SPHERICAL, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOX_SPHERICAL 的 points 须为 (npoint,3) 展平且 weights 长 npoint"
                      "（npoint >= 1）",
                      reply_op, reply_payload);
        return;
    }
    if (points.size() / 3U > BOX_GEOMETRY_LIMIT) {
        answer_status(OP_PREPARE_BOX_SPHERICAL, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOX_SPHERICAL 的球格点总数超出上界 " +
                          std::to_string(BOX_GEOMETRY_LIMIT),
                      reply_op, reply_payload);
        return;
    }
    context.prepare_box_spherical(points, weights);
    answer_success(OP_PREPARE_BOX_SPHERICAL, reply_op, reply_payload);
}

// ---- wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表驻留侧构建 ---------------
// 纯 C++ 构建（无 host 大数组下行）：payload 只有标量元数据 + mask 径向小表 + 两个 key；
// 回复 = (S1 构造计数, S2 重建计数) u64 两字段（计量硬门）。全部 `std::invalid_argument`
// 触发条件在此以可恢复语义拒绝（含末端 catch，逐 rank 同帧 ⇒ 同状态回复）。
void dispatch_prepare_box_cache(CpuCalculationContext& context, std::span<const FieldValue> fields,
                                std::uint32_t& reply_op,
                                std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done() || !context.forces_ready() || !context.pwproj_ready() ||
        !context.boxes_ready()) {
        answer_status(OP_PREPARE_BOX_CACHE, SERVER_STATUS_CONFLICT,
                      "PREPARE_BOX_CACHE 须在 SETUP + PREPARE_FORCES + PREPARE_PWPROJ + "
                      "PREPARE_BOXES 之后",
                      reply_op, reply_payload);
        return;
    }
    const std::vector<std::int32_t> species_input =
        values_of<std::int32_t>(array_of(fields[0], "PREPARE_BOX_CACHE box_species"), DTYPE_INT32,
                                  "PREPARE_BOX_CACHE box_species");
    const std::vector<double> cutoff_by_species =
        values_of<double>(array_of(fields[1], "PREPARE_BOX_CACHE rc_by_species"), DTYPE_FLOAT64,
                          "PREPARE_BOX_CACHE rc_by_species");
    const std::vector<std::int64_t> spherical_input =
        values_of<std::int64_t>(array_of(fields[2], "PREPARE_BOX_CACHE spherical_offsets"),
                                DTYPE_INT64, "PREPARE_BOX_CACHE spherical_offsets");
    const FieldValue& nodes_field = typed_field(fields, 3, FieldKind::RAGGED, "PREPARE_BOX_CACHE");
    const FieldValue& values_field = typed_field(fields, 4, FieldKind::RAGGED, "PREPARE_BOX_CACHE");
    const std::uint64_t species_key =
        unsigned_of(typed_field(fields, 5, FieldKind::U64, "PREPARE_BOX_CACHE"),
                    "PREPARE_BOX_CACHE species_key");
    const std::uint64_t box_key =
        unsigned_of(typed_field(fields, 6, FieldKind::U64, "PREPARE_BOX_CACHE"),
                    "PREPARE_BOX_CACHE box_key");
    const double mask_parameter =
        real_of(typed_field(fields, 7, FieldKind::F64, "PREPARE_BOX_CACHE"),
                "PREPARE_BOX_CACHE eta");
    const std::vector<double> beta_support_radii =
        values_of<double>(array_of(fields[8], "PREPARE_BOX_CACHE beta_support_radii"),
                          DTYPE_FLOAT64, "PREPARE_BOX_CACHE beta_support_radii");
    const std::vector<double> box_points =
        values_of<double>(array_of(fields[9], "PREPARE_BOX_CACHE box_points"), DTYPE_FLOAT64,
                          "PREPARE_BOX_CACHE box_points");
    const std::uint64_t box_refine =
        unsigned_of(typed_field(fields, 10, FieldKind::U64, "PREPARE_BOX_CACHE"),
                    "PREPARE_BOX_CACHE box_refine");
    const std::vector<double> box_anchor_centers =
        values_of<double>(array_of(fields[11], "PREPARE_BOX_CACHE box_anchor_centers"),
                          DTYPE_FLOAT64, "PREPARE_BOX_CACHE box_anchor_centers");
    const std::size_t nspecies = cutoff_by_species.size();
    if (species_input.size() != context.boxes_count()) {
        answer_status(OP_PREPARE_BOX_CACHE, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOX_CACHE 的 box_species 长度须等于盒数（" +
                          std::to_string(context.boxes_count()) + "）",
                      reply_op, reply_payload);
        return;
    }
    std::vector<std::uint32_t> box_species;
    box_species.reserve(species_input.size());
    for (const std::int32_t label : species_input) {
        if (label < 0) {
            answer_status(OP_PREPARE_BOX_CACHE, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_BOX_CACHE 的 box_species 不得含负值", reply_op, reply_payload);
            return;
        }
        box_species.push_back(static_cast<std::uint32_t>(label));
    }
    if (nodes_field.items.size() != nspecies || values_field.items.size() != nspecies) {
        answer_status(OP_PREPARE_BOX_CACHE, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_BOX_CACHE 的 mask_nodes / mask_values 项数须等于物种数",
                      reply_op, reply_payload);
        return;
    }
    std::vector<std::vector<double>> mask_nodes_storage;
    std::vector<std::vector<double>> mask_values_storage;
    mask_nodes_storage.reserve(nspecies);
    mask_values_storage.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        mask_nodes_storage.push_back(values_of<double>(nodes_field.items[kappa], DTYPE_FLOAT64,
                                                       "PREPARE_BOX_CACHE mask_nodes"));
        mask_values_storage.push_back(values_of<double>(values_field.items[kappa], DTYPE_FLOAT64,
                                                        "PREPARE_BOX_CACHE mask_values"));
    }
    std::vector<std::span<const double>> mask_nodes;
    std::vector<std::span<const double>> mask_values;
    mask_nodes.reserve(nspecies);
    mask_values.reserve(nspecies);
    for (std::size_t kappa = 0; kappa < nspecies; ++kappa) {
        mask_nodes.emplace_back(mask_nodes_storage[kappa]);
        mask_values.emplace_back(mask_values_storage[kappa]);
    }
    std::vector<std::size_t> spherical_offsets;
    spherical_offsets.reserve(spherical_input.size());
    for (const std::int64_t value : spherical_input) {
        if (value < 0) {
            answer_status(OP_PREPARE_BOX_CACHE, SERVER_STATUS_BAD_REQUEST,
                          "PREPARE_BOX_CACHE 的 spherical_offsets 不得含负值（前缀和）", reply_op,
                          reply_payload);
            return;
        }
        spherical_offsets.push_back(static_cast<std::size_t>(value));
    }
    std::pair<std::uint64_t, std::uint64_t> counts{0U, 0U};
    try {
        counts = context.prepare_box_cache(cutoff_by_species, box_species, spherical_offsets,
                                           mask_nodes, mask_values, species_key, box_key,
                                           mask_parameter, beta_support_radii, box_points,
                                           box_refine, box_anchor_centers);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_PREPARE_BOX_CACHE, SERVER_STATUS_BAD_REQUEST, error.what(), reply_op,
                      reply_payload);
        return;
    }
    std::array<FieldValue, 2> reply_fields{};
    reply_fields[0].kind = FieldKind::U64;
    reply_fields[0].integer = static_cast<std::int64_t>(counts.first);
    reply_fields[1].kind = FieldKind::U64;
    reply_fields[1].integer = static_cast<std::int64_t>(counts.second);
    reply_op = adm::reply_op(OP_PREPARE_BOX_CACHE);
    reply_payload = encode_reply(OP_PREPARE_BOX_CACHE, 0, reply_fields, "");
}

// ---- wave-22/B2b（ADR-0064 D6.5 / 设计问 5.1）：长程局域势 G 表 vloc_lr_g 驻留侧构建 ------
// payload 只带 `key`（u64 指纹）；大表在驻留侧就地构建（无 host 下行）。回复 = 累计构建计数。
void dispatch_prepare_vloc_lr(CpuCalculationContext& context, std::span<const FieldValue> fields,
                              std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done() || !context.potential_ready() || !context.forces_ready()) {
        answer_status(OP_PREPARE_VLOC_LR, SERVER_STATUS_CONFLICT,
                      "PREPARE_VLOC_LR 须在 SETUP + PREPARE_POTENTIAL + PREPARE_FORCES 之后",
                      reply_op, reply_payload);
        return;
    }
    const std::uint64_t key =
        unsigned_of(typed_field(fields, 0, FieldKind::U64, "PREPARE_VLOC_LR"),
                    "PREPARE_VLOC_LR key");
    // U1（ADR-0087 A2）：method 用 u32 码（0 = "mask"，1 = "erf"；"erfc" 由客户端归一为 "erf"）
    // + 方法参数标量 + 逐物种 z_valence 数组。`reuse_box_short`：mask 且参数 == 盒 S1 时复用
    // 盒 S1 v_sr 样条（MPI 轨 mask 统一走复用；自定义 mask_rc/eta 属 threads/gpu 面）。
    const std::uint32_t method_code = static_cast<std::uint32_t>(
        unsigned_of(typed_field(fields, 1, FieldKind::U32, "PREPARE_VLOC_LR"),
                    "PREPARE_VLOC_LR method"));
    const double beta_er =
        real_of(typed_field(fields, 2, FieldKind::F64, "PREPARE_VLOC_LR"),
                "PREPARE_VLOC_LR beta_er");
    const double rmax_sr =
        real_of(typed_field(fields, 3, FieldKind::F64, "PREPARE_VLOC_LR"),
                "PREPARE_VLOC_LR rmax_sr");
    const double tol_sr_boundary =
        real_of(typed_field(fields, 4, FieldKind::F64, "PREPARE_VLOC_LR"),
                "PREPARE_VLOC_LR tol_sr_boundary");
    const double tol_mask_boundary =
        real_of(typed_field(fields, 5, FieldKind::F64, "PREPARE_VLOC_LR"),
                "PREPARE_VLOC_LR tol_mask_boundary");
    const double sr_dr =
        real_of(typed_field(fields, 6, FieldKind::F64, "PREPARE_VLOC_LR"),
                "PREPARE_VLOC_LR sr_dr");
    const bool reuse_box_short =
        unsigned_of(typed_field(fields, 7, FieldKind::U32, "PREPARE_VLOC_LR"),
                    "PREPARE_VLOC_LR reuse_box_short") != 0U;
    const std::vector<double> z_valence =
        values_of<double>(array_of(fields[8], "PREPARE_VLOC_LR z_valence_by_species"),
                          DTYPE_FLOAT64, "PREPARE_VLOC_LR z_valence_by_species");
    const FieldValue& local_nodes_field =
        typed_field(fields, 9, FieldKind::RAGGED, "PREPARE_VLOC_LR");
    const FieldValue& local_values_field =
        typed_field(fields, 10, FieldKind::RAGGED, "PREPARE_VLOC_LR");
    const std::vector<double> mask_rc_by_species =
        values_of<double>(array_of(fields[11], "PREPARE_VLOC_LR mask_rc_by_species"),
                          DTYPE_FLOAT64, "PREPARE_VLOC_LR mask_rc_by_species");
    const FieldValue& mask_nodes_field =
        typed_field(fields, 12, FieldKind::RAGGED, "PREPARE_VLOC_LR");
    const FieldValue& mask_values_field =
        typed_field(fields, 13, FieldKind::RAGGED, "PREPARE_VLOC_LR");
    if (method_code > 1U) {
        answer_status(OP_PREPARE_VLOC_LR, SERVER_STATUS_BAD_REQUEST,
                      "PREPARE_VLOC_LR 的 method 码非法（合法：0 = mask，1 = erf）", reply_op,
                      reply_payload);
        return;
    }
    std::vector<std::vector<double>> local_nodes_storage;
    std::vector<std::vector<double>> local_values_storage;
    local_nodes_storage.reserve(local_nodes_field.items.size());
    local_values_storage.reserve(local_values_field.items.size());
    for (const auto& item : local_nodes_field.items) {
        local_nodes_storage.push_back(values_of<double>(item, DTYPE_FLOAT64,
                                                        "PREPARE_VLOC_LR local_nodes"));
    }
    for (const auto& item : local_values_field.items) {
        local_values_storage.push_back(values_of<double>(item, DTYPE_FLOAT64,
                                                         "PREPARE_VLOC_LR local_values"));
    }
    std::vector<std::span<const double>> local_nodes;
    std::vector<std::span<const double>> local_values;
    local_nodes.reserve(local_nodes_storage.size());
    local_values.reserve(local_values_storage.size());
    for (std::size_t kappa = 0U; kappa < local_nodes_storage.size(); ++kappa) {
        local_nodes.emplace_back(local_nodes_storage[kappa]);
    }
    for (std::size_t kappa = 0U; kappa < local_values_storage.size(); ++kappa) {
        local_values.emplace_back(local_values_storage[kappa]);
    }
    std::vector<std::vector<double>> mask_nodes_storage;
    std::vector<std::vector<double>> mask_values_storage;
    mask_nodes_storage.reserve(mask_nodes_field.items.size());
    mask_values_storage.reserve(mask_values_field.items.size());
    for (const auto& item : mask_nodes_field.items) {
        mask_nodes_storage.push_back(values_of<double>(item, DTYPE_FLOAT64,
                                                       "PREPARE_VLOC_LR mask_nodes"));
    }
    for (const auto& item : mask_values_field.items) {
        mask_values_storage.push_back(values_of<double>(item, DTYPE_FLOAT64,
                                                        "PREPARE_VLOC_LR mask_values"));
    }
    std::vector<std::span<const double>> mask_nodes;
    std::vector<std::span<const double>> mask_values;
    mask_nodes.reserve(mask_nodes_storage.size());
    mask_values.reserve(mask_values_storage.size());
    for (std::size_t kappa = 0U; kappa < mask_nodes_storage.size(); ++kappa) {
        mask_nodes.emplace_back(mask_nodes_storage[kappa]);
    }
    for (std::size_t kappa = 0U; kappa < mask_values_storage.size(); ++kappa) {
        mask_values.emplace_back(mask_values_storage[kappa]);
    }
    CpuCalculationContext::VlocLrSpec spec;
    spec.method = method_code == 0U ? "mask" : "erf";
    spec.beta_er = beta_er;
    spec.rmax_sr = rmax_sr;
    spec.tol_sr_boundary = tol_sr_boundary;
    spec.tol_mask_boundary = tol_mask_boundary;
    spec.sr_dr = sr_dr;
    spec.reuse_box_short = reuse_box_short;
    std::uint64_t count = 0U;
    try {
        count = context.prepare_vloc_lr(key, spec, z_valence, mask_rc_by_species, mask_nodes,
                                        mask_values, local_nodes, local_values);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_PREPARE_VLOC_LR, SERVER_STATUS_BAD_REQUEST, error.what(), reply_op,
                      reply_payload);
        return;
    }
    std::array<FieldValue, 1> reply_fields{};
    reply_fields[0].kind = FieldKind::U64;
    reply_fields[0].integer = static_cast<std::int64_t>(count);
    reply_op = adm::reply_op(OP_PREPARE_VLOC_LR);
    reply_payload = encode_reply(OP_PREPARE_VLOC_LR, 0, reply_fields, "");
}

// U1 收尾（ADR-0056 数据面）：显式读回逐物种 v_sr 径向小表（KB 级，一次 setup 读回）。
void dispatch_vloc_sr_tables(CpuCalculationContext& context,
                                    std::span<const FieldValue> fields,
                                    std::uint32_t& reply_op,
                                    std::vector<std::uint8_t>& reply_payload) {
    if (!context.vloc_lr_ready()) {
        answer_status(OP_VLOC_SR_TABLES, SERVER_STATUS_CONFLICT,
                      "VLOC_SR_RADIAL_TABLES 须在 PREPARE_VLOC_LR 之后", reply_op, reply_payload);
        return;
    }
    const std::uint64_t kappa =
        unsigned_of(typed_field(fields, 0, FieldKind::U32, "VLOC_SR_RADIAL_TABLES"),
                    "VLOC_SR_RADIAL_TABLES kappa");
    if (kappa >= context.vloc_sr_nspecies()) {
        answer_status(OP_VLOC_SR_TABLES, SERVER_STATUS_BAD_REQUEST,
                      "VLOC_SR_RADIAL_TABLES 的 kappa 越界（nspecies = " +
                          std::to_string(context.vloc_sr_nspecies()) + "）",
                      reply_op, reply_payload);
        return;
    }
    const std::span<double> nodes = context.vloc_sr_radial_nodes(static_cast<std::size_t>(kappa));
    const std::span<double> values = context.vloc_sr_radial_values(static_cast<std::size_t>(kappa));
    const std::span<double> cutoffs = context.vloc_sr_cutoffs();
    const std::vector<double> nodes_copy(nodes.begin(), nodes.end());
    const std::vector<double> values_copy(values.begin(), values.end());
    std::array<FieldValue, 3> reply_fields{};
    reply_fields[0] = array_field(block_of<double>(DTYPE_FLOAT64, {nodes_copy.size()},
                                                   nodes_copy.data(), nodes_copy.size()));
    reply_fields[1] = array_field(block_of<double>(DTYPE_FLOAT64, {values_copy.size()},
                                                   values_copy.data(), values_copy.size()));
    reply_fields[2].kind = FieldKind::F64;
    reply_fields[2].real = cutoffs[static_cast<std::size_t>(kappa)];
    reply_op = adm::reply_op(OP_VLOC_SR_TABLES);
    reply_payload = encode_reply(OP_VLOC_SR_TABLES, 0, reply_fields, "");
}

// ---- wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 核驻留句柄备料 --------------------
// 纯驻留侧构建（payload 只带 key/kernel_width；无 host 大数组下行）；plan/窗表是不透明 C++
// 对象不进 Field 数据面，回复只带标量元数据（计数/字节/padded shapes）。
void dispatch_prepare_box_fft(CpuCalculationContext& context, std::span<const FieldValue> fields,
                              std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done() || !context.boxes_ready()) {
        answer_status(OP_PREPARE_BOX_FFT, SERVER_STATUS_CONFLICT,
                      "PREPARE_BOX_FFT 须在 SETUP + PREPARE_BOXES 之后", reply_op, reply_payload);
        return;
    }
    const std::uint64_t key =
        unsigned_of(typed_field(fields, 0, FieldKind::U64, "PREPARE_BOX_FFT"), "PREPARE_BOX_FFT key");
    std::pair<std::uint64_t, std::uint64_t> result{0U, 0U};
    try {
        result = context.prepare_box_fft(key);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_PREPARE_BOX_FFT, SERVER_STATUS_BAD_REQUEST, error.what(), reply_op,
                      reply_payload);
        return;
    }
    std::array<FieldValue, 2> reply_fields{};
    reply_fields[0].kind = FieldKind::U64;
    reply_fields[0].integer = static_cast<std::int64_t>(result.first);
    reply_fields[1].kind = FieldKind::U64;
    reply_fields[1].integer = static_cast<std::int64_t>(result.second);
    reply_op = adm::reply_op(OP_PREPARE_BOX_FFT);
    reply_payload = encode_reply(OP_PREPARE_BOX_FFT, 0, reply_fields, "");
}

void dispatch_prepare_box_spectral(CpuCalculationContext& context,
                                   std::span<const FieldValue> fields, std::uint32_t& reply_op,
                                   std::vector<std::uint8_t>& reply_payload) {
    if (!context.setup_done() || !context.boxes_ready()) {
        answer_status(OP_PREPARE_BOX_SPECTRAL, SERVER_STATUS_CONFLICT,
                      "PREPARE_BOX_SPECTRAL 须在 SETUP + PREPARE_BOXES 之后", reply_op,
                      reply_payload);
        return;
    }
    const std::uint64_t kernel_width = unsigned_of(
        typed_field(fields, 0, FieldKind::U32, "PREPARE_BOX_SPECTRAL"),
        "PREPARE_BOX_SPECTRAL kernel_width");
    const std::uint64_t key = unsigned_of(
        typed_field(fields, 1, FieldKind::U64, "PREPARE_BOX_SPECTRAL"),
        "PREPARE_BOX_SPECTRAL key");
    std::pair<std::uint64_t, std::uint64_t> result{0U, 0U};
    try {
        result = context.prepare_box_spectral(static_cast<std::size_t>(kernel_width), key);
    } catch (const std::invalid_argument& error) {
        answer_status(OP_PREPARE_BOX_SPECTRAL, SERVER_STATUS_BAD_REQUEST, error.what(), reply_op,
                      reply_payload);
        return;
    }
    const std::size_t box_count = context.boxes_count();
    const std::span<const std::size_t> shapes = context.box_spectral_padded_shapes();
    std::vector<std::int64_t> padded_shapes(shapes.size(), 0);
    for (std::size_t index = 0; index < shapes.size(); ++index) {
        padded_shapes[index] = static_cast<std::int64_t>(shapes[index]);
    }
    std::array<FieldValue, 4> reply_fields{};
    reply_fields[0].kind = FieldKind::U64;
    reply_fields[0].integer = static_cast<std::int64_t>(result.first);
    reply_fields[1].kind = FieldKind::U64;
    reply_fields[1].integer = static_cast<std::int64_t>(result.second);
    reply_fields[2].kind = FieldKind::U64;
    reply_fields[2].integer = static_cast<std::int64_t>(context.box_spectral_plan_bytes());
    reply_fields[3] = array_field(block_of<std::int64_t>(
        DTYPE_INT64, {static_cast<std::uint64_t>(box_count), 3U}, padded_shapes.data(),
        padded_shapes.size()));
    reply_op = adm::reply_op(OP_PREPARE_BOX_SPECTRAL);
    reply_payload = encode_reply(OP_PREPARE_BOX_SPECTRAL, 0, reply_fields, "");
}

} // namespace

void dispatch_request(CpuCalculationContext& context, std::uint32_t request_op,
                      std::span<const FieldValue> fields, bool& init_done, std::uint32_t& reply_op,
                      std::vector<std::uint8_t>& reply_payload, bool& shutdown) {
    reply_op = 0;
    reply_payload.clear();
    shutdown = false;
    switch (request_op) {
    // ---- 控制组 -------------------------------------------------------------------
    case OP_HELLO: {
        check_hello(fields); // magic / version / endian_marker 不符 → RpcProtocolError
        reply_op = OP_HELLO_ACK;
        reply_payload = hello_ack_payload(context);
        return;
    }
    case OP_PING: {
        require_field_count(fields, 1, "PING");
        const FieldValue& token = typed_field(fields, 0, FieldKind::U64, "PING");
        reply_op = OP_PONG;
        const std::array<FieldValue, 1> pong{token}; // token 原样回带（§B2）
        reply_payload = encode_payload(OP_PONG, pong);
        return;
    }
    case OP_SHUTDOWN:
        require_field_count(fields, 0, "SHUTDOWN");
        // 控制帧没有回复位：确认帧 = 同 op 空 payload，随后全 rank 干净退出 0。
        reply_op = OP_SHUTDOWN;
        reply_payload = encode_payload(OP_SHUTDOWN, {});
        shutdown = true;
        return;
    case OP_HELLO_ACK:
    case OP_PONG:
    case OP_ERROR:
        reject("server 侧不接受该控制帧（方向违规）");
    // ---- 生命周期组 ---------------------------------------------------------------
    case OP_INIT:
        require_field_count(fields, 1, "INIT");
        dispatch_init(context, fields, init_done, reply_op, reply_payload);
        return;
    case OP_SETUP:
        require_field_count(fields, 3, "SETUP");
        dispatch_setup(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_EIGENSOLVE:
        require_field_count(fields, 2, "PREPARE_EIGENSOLVE");
        dispatch_prepare_eigensolve(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_KB:
        require_field_count(fields, 2, "PREPARE_KB");
        dispatch_prepare_kb(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_RHO:
    case OP_PREPARE_POTENTIAL:
        require_field_count(fields, 0, "PREPARE staging");
        dispatch_prepare_staging(context, request_op, reply_op, reply_payload);
        return;
    case OP_PREPARE_FORCES:
        require_field_count(fields, 6, "PREPARE_FORCES");
        dispatch_prepare_forces(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_STRESS:
        require_field_count(fields, 2, "PREPARE_STRESS"); // 18d：α + nspecies
        dispatch_prepare_stress(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_PWPROJ:
        require_field_count(fields, 4, "PREPARE_PWPROJ");
        dispatch_prepare_pwproj(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_KB_PWPROJ:
        require_field_count(fields, 1, "PREPARE_KB_PWPROJ");
        dispatch_prepare_kb_pwproj(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_MASK_RADIAL:
        require_field_count(fields, 2, "PREPARE_MASK_RADIAL");
        dispatch_prepare_mask_radial(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_BOXES:
        // wave-22/B5-del：payload = 2 字段（box_count + 盒自有格点 box_grid_offsets）。
        require_field_count(fields, 2, "PREPARE_BOXES");
        dispatch_prepare_boxes(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_BOX_SPHERICAL:
        require_field_count(fields, 2, "PREPARE_BOX_SPHERICAL");
        dispatch_prepare_box_spherical(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_BOX_CACHE:
        // wave-22/B2a：payload = 7 字段（box_species + rc + spherical_offsets + mask ragged×2 +
        // species_key + box_key）。
        // wave-38/RS-C1：+ eta f64；wave-38/RS-C1a：+ beta_support_radii f64 array。
        require_field_count(fields, 12, "PREPARE_BOX_CACHE");
        dispatch_prepare_box_cache(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_VLOC_LR:
        // wave-22/B2b：payload = 1 字段（key u64）；U1（ADR-0087 A2）：wire 纯追加 method/参数/
        // z_valence 共 9 字段；U1 收尾：+ local_nodes / local_values ragged 共 11 字段。
        // 回复 = 累计构建计数 u64。
        require_field_count(fields, 14, "PREPARE_VLOC_LR");
        dispatch_prepare_vloc_lr(context, fields, reply_op, reply_payload);
        return;
    case OP_VLOC_SR_TABLES:
        require_field_count(fields, 1, "VLOC_SR_RADIAL_TABLES");
        dispatch_vloc_sr_tables(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_BOX_FFT:
        // wave-22/B3：payload = 1 字段（key u64）；回复 = (plan_build_count, plan_bytes)。
        require_field_count(fields, 1, "PREPARE_BOX_FFT");
        dispatch_prepare_box_fft(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_BOX_SPECTRAL:
        // wave-22/B3：payload = 2 字段（kernel_width u32, key u64）；回复 = 计数/字节 + padded shapes。
        require_field_count(fields, 2, "PREPARE_BOX_SPECTRAL");
        dispatch_prepare_box_spectral(context, fields, reply_op, reply_payload);
        return;
    case OP_PREPARE_BOX_RANK:
        // wave-22/B6a-1a：payload = 6 字段（nrank/nbox/两 key + ranges/route int64 数组）。
        require_field_count(fields, 6, "PREPARE_BOX_RANK");
        dispatch_prepare_box_rank(context, fields, reply_op, reply_payload);
        return;
    case OP_CLEAN:
        require_field_count(fields, 0, "CLEAN");
        context.clean();
        answer_success(OP_CLEAN, reply_op, reply_payload);
        return;
    // ---- 批量序列（wave-17）：N 个热点原语请求一帧执行，归 server/dispatch_graph.* -----------
    case OP_EXEC_SEQUENCE:
        dispatch_sequence_request(context, fields, reply_op, reply_payload);
        return;
    // ---- 热点组（M2c）：九个原语 + FETCH_METADATA 归 server/dispatch_hot.* --------------
    case OP_EIGENSOLVE:
    case OP_HPSI:
    case OP_RAYLEIGH_RITZ:
    case OP_ACCEPT_WFC:
    case OP_RHO_FROM_WFC:
    case OP_POTENTIAL_GRID:
    case OP_GRID_TO_G:
    case OP_G_TO_GRID:
    case OP_FORCES:
    // 七个应力分项原语（T3c-4b 绑定面 RPC 化）：与热点组同一路由（`dispatch_hot.cpp` 的内层
    // switch 分派；未登记在此即落到 default 的「未知 op」）。
    case OP_STRESS_KINETIC:
    case OP_STRESS_NONLOCAL:
    case OP_STRESS_HARTREE:
    case OP_STRESS_XC:
    case OP_STRESS_LOCAL:
    case OP_STRESS_NLCC:
    case OP_STRESS_EWALD:
    // 18f：自旋 / GGA 的三项（同样归 `dispatch_hot.cpp` 的内层 switch）。
    case OP_STRESS_XC_SPIN:
    case OP_STRESS_GGA_FLUX:
    case OP_STRESS_FLUX_SPIN:
    // 25e-1a：KB 序 P 驻留就地算（逐 k 热点原语）。
    case OP_KB_FROM_PWPROJ:
    // wave-21/W5：小盒策略 act 的 server 侧核（四个 op 同归 `dispatch_hot` 内层 switch 分流
    // 到 `server/box_kernels.*`）。
    case OP_BOX_VLOC_SR:
    case OP_BOX_VLOC_LR:
    case OP_BOX_KB_UNIFORM:
    case OP_BOX_KB_SPHERICAL:
    // wave-22/B2b：psinkr 惰性 ensure（驻留侧 iFFT；服务端直读 wfc 写 psinkr 槽）。
    case OP_PSINKR:
    // wave-39/W2-B：盒 Hψ / 盒 eigensolve 同归 `dispatch_hot` 内层 switch 转发。
    case OP_BOX_HPSI:
    case OP_BOX_EIGENSOLVE:
    case OP_BOX_DOMAIN_STATS:
    case OP_BOX_ENERGY:
    case OP_BOX_FORCES:
    case OP_BOX_STRESS:
    case OP_QUADRATIC_CONTRACT:
    case OP_FIELD_FORM_FACTOR:
    case OP_POINT_STENCIL_STORE:
    case OP_POINT_STENCIL_GATHER:
    case OP_POINT_STENCIL_SCATTER:
    case OP_RADIAL_BASIS_TABLE:
    case OP_FETCH_METADATA:
        dispatch_primitive_request(context, request_op, fields, reply_op, reply_payload);
        return;
    // ---- 数据平面（M2d）：FETCH_FIELD / PUSH_FIELD 归 server/field_io.* -------------------
    // wave-18/B1：slab ↔ 小盒交换由 field_io 承载（纯通信 + 计划校验，零数值；语义归 0x02xx
    // 服务端原语段，见 ops.h 段注释裁定）。
    case OP_FETCH_FIELD:
    case OP_PUSH_FIELD:
    case OP_EXCHANGE_SLAB_TO_BOX:
    case OP_EXCHANGE_BOX_TO_SLAB:
        dispatch_field_request(context, request_op, fields, reply_op, reply_payload);
        return;
    default:
        // 未登记 op：fail-fast（D1「未知 op → ERROR」）。
        reject("未知 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
