#pragma once

#include <cstdint>

#include "abk/binding/cpu_calculation_context.h"

// ADR-0041 D4（SPMD service loop）：free function，无新 class。
//
//   每帧：rank0 单线程收帧（只它碰 socket）→ O(1) 帧级校验 → bcast(长度)+bcast(帧体)
//        → **全 rank 同 decode / 同校验 / 同 dispatch**（集合调用前的校验逐 rank 一致）
//        → rank0 回帧。
//   comm 取 `context.comm()`：MPI 构建下是借来的 world（F1，不触 adopt_comm）；MPI OFF 构建
//   下是 serial 单 rank 平凡分支（rank0 == 唯一 rank），故 serial server 无需 mpirun。
//
// 出口：
//   - OP_SHUTDOWN：回确认帧后**正常返回**（调用方退出码 0）。
//   - EOF / 半帧 / 帧或协议错误：rank0 发 ERROR 帧 + 关连接，随后 bcast ABORT（op+code），
//     **全 rank 抛 RpcFrameError/RpcProtocolError**（调用方退出码非 0）。ABORT 广播是本卡
//     防「rank0 独死、worker 卡在下一个 bcast」的唯一保险。
//
// `max_frame_bytes` 须 ≤ INT_MAX（单条 MPI 消息上限）；rank0 accept 单连接锁步，v1 一个
// server 只服务一个 session。
namespace abk {

void serve_rpc(CpuCalculationContext& context, int listen_socket, std::uint64_t max_frame_bytes);

} // namespace abk
