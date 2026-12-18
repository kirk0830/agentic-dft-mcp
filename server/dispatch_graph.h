#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/rpc/codec.h"

// wave-17 批量 RPC（OP_EXEC_SEQUENCE）：把 N 个热点原语请求打包成 1 帧，在 server 侧循环执行，
// 一次回全部子回复，减少 MPI 轨的 RPC 往返开销（N 次往返 → 1 次）。
//
// ── wire 契约（与 Python `adm.rpc.codec` 逐字节镜像）────────────────────────────
//   请求：1 个 SEQUENCE 字段 = `[[u32 child_op, bin child_payload], ...]`；child_payload 是
//         单发该子 op 时 `encode_payload(child_op, fields)` 的**完整请求 payload 字节**。
//   回复：status == 0 时 1 个 RESULTS 字段 = `[bin child_reply, ...]`；child_reply 是单发该子
//         op 时会得到的**完整回复 payload 字节**（含子回复自己的 `[status, …]` 信封）。
//   外层语义拒绝（如子 op 不在白名单）→ `[status, message]`，status 取 `HOT_STATUS_BAD_REQUEST`
//   （0x0101；OP_EXEC_SEQUENCE 落在 0x02xx 带内，故拒绝码必须 >= 0x0100 才能被 client 判成拒绝）。
//
// ── 子 op 白名单 ──────────────────────────────────────────────────────────────
//   只接受已登记热点原语（`OP_EIGENSOLVE` 0x0200 .. `OP_KB_FROM_PWPROJ` 0x0213）：禁嵌套
//   OP_EXEC_SEQUENCE、禁控制/生命周期/数据平面（避免序列内切会话态或二次集合分派）。
//
// ── 执行序与错误语义（卡「子调用失败 → 立即返回错误（不继续后续子调用）」）─────────
//   逐项 decode_payload → `dispatch_primitive_request` → 子回复字节入 RESULTS。
//   **只有服务端语义拒绝（child_status >= 0x0100，即 > KERNEL_STATUS_MAX）才提前停手**：失败子
//   回复留在 RESULTS 尾，其后子调用不再执行。内核枚举非 OK（child_status ∈ 1..6，如 Davidson
//   未收敛）是**结果**而不是失败（ADR-0041 F9），继续执行——与逐个 RPC 的客户端语义
//   （`transport.require_status_ok` 透传核状态）一致。子 payload 结构不符由 codec 抛
//   `RpcProtocolError`（fail-fast，与既有结构错误同口径）。
//
// ── SPMD 铁律 ────────────────────────────────────────────────────────────────
//   全 rank 收到逐字节同帧 ⇒ 逐项 decode/校验/分派与「是否停手」判定完全一致（停手判据只依赖
//   服务端 status：由请求字节与 rank 一致的驻留态唯一决定，不依赖任何浮点核结果），无 rank 分叉。
namespace adm {

//: 批量序列执行（OP_EXEC_SEQUENCE）；`reply_op` = `reply_op(OP_EXEC_SEQUENCE)`。
void dispatch_sequence_request(CpuCalculationContext& context, std::span<const FieldValue> fields,
                               std::uint32_t& reply_op, std::vector<std::uint8_t>& reply_payload);

} // namespace adm
