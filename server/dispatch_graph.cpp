#include "server/dispatch_graph.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"

#include "server/dispatch_hot.h"

namespace adm {
namespace {

//: 内核状态枚举上限（DavidsonStatus / RayleighRitzStatus / ForcesStatus / StressStatus 值域 0..6；
//: 与 Python `adm.session._mpi.transport.KERNEL_STATUS_MAX` 同一 wire 契约，ADR-0041 F9）：
//: 0..6 是**结果**而不是失败，只有 >= 0x0100 的服务端语义拒绝才让序列提前停手。
constexpr std::uint32_t KERNEL_STATUS_MAX = 6u;

//: 子 op 白名单：已登记热点原语 `OP_EIGENSOLVE`(0x0200) .. `OP_KB_FROM_PWPROJ`(0x0213)。
//: 新热点 op 加入时须同步扩展此处；嵌套序列（OP_EXEC_SEQUENCE 自身）与其它组一律拒绝。
bool allowed_child_op(std::uint32_t child_op) {
    return child_op >= OP_EIGENSOLVE && child_op <= OP_KB_FROM_PWPROJ;
}

//: 子回复的 status（回复信封首元素；子回复刚由 encode_reply 产出，结构必然合法）。
std::uint32_t reply_status(std::uint32_t child_op, std::span<const std::uint8_t> reply) {
    std::uint32_t status = 0;
    std::string message;
    decode_reply(child_op, reply, status, message);
    return status;
}

} // namespace

void dispatch_sequence_request(CpuCalculationContext& context, std::span<const FieldValue> fields,
                               std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(OP_EXEC_SEQUENCE);
    if (fields.size() != 1 || fields[0].kind != FieldKind::SEQUENCE) {
        throw RpcProtocolError("OP_EXEC_SEQUENCE 需要 1 个 SEQUENCE 字段");
    }
    const FieldValue& sequence = fields[0];
    if (sequence.codes.size() != sequence.blobs.size()) {
        throw RpcProtocolError("SEQUENCE 字段的 op 码与 payload 数量不符");
    }
    FieldValue results;
    results.kind = FieldKind::RESULTS;
    results.blobs.reserve(sequence.codes.size());
    for (std::size_t index = 0; index < sequence.codes.size(); ++index) {
        const std::uint32_t child_op = sequence.codes[index];
        if (!allowed_child_op(child_op)) {
            reply_payload = encode_reply(
                OP_EXEC_SEQUENCE, HOT_STATUS_BAD_REQUEST, {},
                "OP_EXEC_SEQUENCE 只接受已登记热点原语子 op（0x0200..0x0213）");
            return;
        }
        const std::vector<FieldValue> child_fields =
            decode_payload(child_op, sequence.blobs[index]);
        std::uint32_t child_reply_op = 0;
        std::vector<std::uint8_t> child_reply;
        dispatch_primitive_request(context, child_op, child_fields, child_reply_op, child_reply);
        if (child_reply_op != adm::reply_op(child_op)) {
            throw RpcProtocolError("OP_EXEC_SEQUENCE 的子分派 reply_op 与子 op 不符");
        }
        const std::uint32_t child_status = reply_status(child_op, child_reply);
        results.blobs.push_back(std::move(child_reply));
        if (child_status > KERNEL_STATUS_MAX) {
            break; // 服务端语义拒绝（>= 0x0100）：立即停手，后续子调用不执行
        }
    }
    const std::array<FieldValue, 1> reply_fields{results};
    reply_payload = encode_reply(OP_EXEC_SEQUENCE, 0u, reply_fields, "");
}

} // namespace adm
