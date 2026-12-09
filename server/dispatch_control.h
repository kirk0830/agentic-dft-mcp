#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "abk/binding/cpu_calculation_context.h"
#include "abk/rpc/codec.h"

// ADR-0041 D3/D4（Stage M SPMD server 的 dispatch 面）。本函数只落**控制组**
// （HELLO / PING / SHUTDOWN）与**生命周期组**（INIT / SETUP / PREPARE_* / CLEAN），
// 直调 `CpuCalculationContext` 的既有生命周期方法（**不触任何热点核**）：
//   热点 0x02xx + 数据 0x0300 FETCH_METADATA 转交 `server/dispatch_hot.h`（M2c）；
//   数据平面 0x0301 FETCH_FIELD / 0x0302 PUSH_FIELD 归 M2d，这里回
//   `SERVER_STATUS_UNSUPPORTED` 的可恢复回复（不静默、不断连）。
//
// 出口三分：
//   `reply_op` / `reply_payload` = 待回帧的 op 与已编码 payload。控制帧（PONG/HELLO_ACK/
//   SHUTDOWN 确认）走 `encode_payload`，生命周期帧走 `encode_reply`（`op = 请求 op | 回复位`）。
//   `shutdown` = OP_SHUTDOWN 的终止信号，loop 回帧后全 rank 干净退出 0。
//   `init_done` = 会话级记账（v1 拒绝二次 INIT：FFTW planner 是进程级全局态）。
//
// 错误分级（契约 §B2 + 本卡）：
//   **语义失败**（二次 INIT、未 setup 就 prepare、nband/expansion 越界、非法几何标量等）
//   → `status != 0` 的可恢复回复，context 保持完好，连接继续可用。
//   **结构不符**（数组 dtype/形状与 op 契约不符、字段种类错）→ `RpcProtocolError`
//   （与 M1「接收侧校验元素个数与类型 → 协议错误 fail-fast」同口径），由 loop 转
//   ERROR 帧 + ABORT 广播。
//
// 本函数在**所有 rank** 上跑同一份判断（payload 逐 rank 同字节 ⇒ 决策确定性一致）；
// 任何集合调用（context.setup/prepare_*）之前必须完成该校验，否则半集合死锁。
namespace abk {

//: 语义失败状态码（回复信封 `[status][message]`；M3 client 只判 `status != 0`）。
inline constexpr std::uint32_t SERVER_STATUS_BAD_REQUEST = 1u;
//: 生命周期次序/重复调用（如二次 INIT、未 SETUP 就 PREPARE_*）。
inline constexpr std::uint32_t SERVER_STATUS_CONFLICT = 2u;
//: 本构建未实现该 op（热点/数据平面留 M2c/M2d）。
inline constexpr std::uint32_t SERVER_STATUS_UNSUPPORTED = 3u;

void dispatch_request(CpuCalculationContext& context, std::uint32_t request_op,
                      std::span<const FieldValue> fields, bool& init_done, std::uint32_t& reply_op,
                      std::vector<std::uint8_t>& reply_payload, bool& shutdown);

} // namespace abk
