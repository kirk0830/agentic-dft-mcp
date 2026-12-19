#include "server/box_kernels.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"
#include "adm/rpc/errors.h"
#include "adm/rpc/ops.h"

#include "server/dispatch_hot.h"

// wave-22/B6a-1b：小盒策略 act 的 server 侧协议骨架（详见 `server/box_kernels.h` 头注释）。
// 骨架期无任何数值段、无任何几何/计划推导：只读驻留 context，校验通过后显式落
// `BOX_STATUS_NOT_IMPLEMENTED`（数值归 B6a-2 / B6b）。
namespace adm {
namespace {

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

void answer_status(std::uint32_t request_op, std::uint32_t status, std::string_view message,
                   std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    reply_op = adm::reply_op(request_op);
    reply_payload = encode_reply(request_op, status, {}, message);
}

void answer_not_implemented(std::uint32_t request_op, std::string_view name,
                            std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload) {
    answer_status(request_op, BOX_STATUS_NOT_IMPLEMENTED,
                  std::string(name) + " 请求校验通过；数值核未实装（骨架期，归 B6a-2/B6b）",
                  reply_op, reply_payload);
}

} // namespace

void dispatch_box_request(CpuCalculationContext& context, std::uint32_t request_op,
                          std::span<const FieldValue> fields, std::uint32_t& reply_op,
                          std::vector<std::uint8_t>& reply_payload) {
    (void)context; // 骨架入口：请求校验在下一步增量落地
    reply_op = 0;
    reply_payload.clear();
    switch (request_op) {
    case OP_BOX_VLOC_SR:
        require_field_count(fields, 2, "BOX_VLOC_SR");
        answer_not_implemented(request_op, "BOX_VLOC_SR", reply_op, reply_payload);
        return;
    case OP_BOX_VLOC_LR:
        require_field_count(fields, 1, "BOX_VLOC_LR");
        answer_not_implemented(request_op, "BOX_VLOC_LR", reply_op, reply_payload);
        return;
    case OP_BOX_KB_UNIFORM:
        require_field_count(fields, 3, "BOX_KB_UNIFORM");
        answer_not_implemented(request_op, "BOX_KB_UNIFORM", reply_op, reply_payload);
        return;
    case OP_BOX_KB_SPHERICAL:
        require_field_count(fields, 3, "BOX_KB_SPHERICAL");
        answer_not_implemented(request_op, "BOX_KB_SPHERICAL", reply_op, reply_payload);
        return;
    default:
        reject("dispatch_box_request 未登记 op 0x" + std::to_string(request_op));
    }
}

} // namespace adm
