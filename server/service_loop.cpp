#include "server/service_loop.h"

#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "abk/parallel/communication_domain.h"
#include "abk/rpc/codec.h"
#include "abk/rpc/errors.h"
#include "abk/rpc/frame.h"
#include "abk/rpc/ops.h"

#include "server/dispatch_control.h"
#include "server/socket.h"

#ifdef ABK_HAS_MPI
#include <mpi.h>
#endif

#include <array>
#include <cstdio>

namespace abk {
namespace {

//: 收帧阶段的控制字 tag：这一轮有帧（value = 帧 length）／rank0 判定终止。
constexpr std::uint64_t FRAME_TAG = 1;
constexpr std::uint64_t ABORT_TAG = 2;
//: 终止码：写进 ERROR 帧的 status，并随 ABORT 广播（1=传输，2=帧/协议）。
constexpr std::uint32_t STATUS_TRANSPORT = 1;
constexpr std::uint32_t STATUS_PROTOCOL = 2;
//: 回帧之后的终止决定（rank0 的说法，广播给全 rank）：继续 / 干净退出 / ABORT。
constexpr std::uint64_t OUTCOME_CONTINUE = 0;
constexpr std::uint64_t OUTCOME_STOP = 1;
constexpr std::uint64_t OUTCOME_ABORT = 2;

//: ABORT 广播值的形态：`(OP_ABORT << 32) | code`（卡 §B2：op 与 code 同在一词上）。
std::uint64_t abort_word(std::uint32_t code) {
    return (static_cast<std::uint64_t>(OP_ABORT) << 32) | static_cast<std::uint64_t>(code);
}

// 按字节广播（root=0）。用 MPI_BYTE 而非 comm_ops 的标量模板：wire 缓冲是无类型字节流，
// 且 M2b 不改 comm_ops（scatterv 归 M2a）。单节点同构（ADR-0041 D6 client-owned mpirun）。
void broadcast_bytes(const CommunicationDomain& comm, void* data, std::size_t count) {
#ifdef ABK_HAS_MPI
    if (comm.size() <= 1 || count == 0) {
        return;
    }
    MPI_Bcast(data, static_cast<int>(count), MPI_BYTE, 0, comm.handle());
#else
    (void)comm;
    (void)data;
    (void)count;
#endif
}

// rank0：读一整帧 `[u64 length][u32 op][payload]`。帧级 O(1) 校验（4 ≤ length ≤ cap）由
// `read_frame_length` 完成，**先校验后分配**；首字节前 EOF 与半帧都是 RpcFrameError。
std::vector<std::uint8_t> read_client_frame(int connection, std::uint64_t max_frame_bytes) {
    std::array<std::uint8_t, FRAME_LENGTH_BYTES> prefix{};
    if (!read_exact(connection, prefix)) {
        throw RpcFrameError("客户端关闭连接（首字节前 EOF）");
    }
    const std::uint64_t length = read_frame_length(prefix, max_frame_bytes);
    std::vector<std::uint8_t> frame;
    write_uint64(frame, length);
    frame.resize(FRAME_LENGTH_BYTES + static_cast<std::size_t>(length), 0);
    read_exact(connection, std::span<std::uint8_t>(frame).subspan(FRAME_LENGTH_BYTES));
    return frame;
}

// rank0 尽力发 ERROR 帧（对端可能已死：写失败只记 stderr，不改变退出路径）。
void send_error_frame(int connection, std::uint32_t status, std::string_view message,
                      std::uint64_t max_frame_bytes) {
    try {
        const std::vector<std::uint8_t> payload = encode_error(status, message);
        const std::vector<std::uint8_t> frame = write_frame(OP_ERROR, payload, max_frame_bytes);
        write_all(connection, frame);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[rank 0] ERROR 帧发送失败：%s\n", error.what());
    }
}

} // namespace

void serve_rpc(CpuCalculationContext& context, int listen_socket, std::uint64_t max_frame_bytes) {
    const CommunicationDomain& comm = context.comm();
    const int rank = comm.rank();
    // 单条 MPI 消息按字节广播 ⇒ 上限 INT_MAX；帧 cap 默认 1 GiB，可配但不得越界。
    if (max_frame_bytes > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw RpcFrameError("max_frame_bytes 超过单条 MPI 消息上限（INT_MAX 字节）");
    }
    int connection = -1;
    if (rank == 0) {
        connection = accept_server_socket(listen_socket); // 其余 rank 在首个广播处等
    }
    bool init_done = false; // 会话级记账：INIT 一次（loop 持有，dispatch 只读改写）
    while (true) {
        // ---- ① rank0 收帧；一次控制字广播把「有帧 / 终止」同步给全 rank ----------------
        std::uint64_t words[2] = {FRAME_TAG, 0};
        std::vector<std::uint8_t> frame;
        std::string transport_failure;
        if (rank == 0) {
            try {
                frame = read_client_frame(connection, max_frame_bytes);
                words[1] = static_cast<std::uint64_t>(frame.size() - FRAME_LENGTH_BYTES);
            } catch (const RpcFrameError& error) {
                words[0] = ABORT_TAG;
                words[1] = abort_word(STATUS_TRANSPORT);
                transport_failure = error.what();
            }
        }
        broadcast_bytes(comm, words, sizeof(words));
        if (words[0] == ABORT_TAG) {
            // rank0 独有信息（EOF/半帧）已被广播 ⇒ 全 rank 同点退出，无 worker 卡在集合里。
            if (rank == 0) {
                send_error_frame(connection, STATUS_TRANSPORT,
                                 transport_failure.empty() ? "传输中断" : transport_failure,
                                 max_frame_bytes);
                close_socket(connection);
            }
            throw RpcFrameError("服务终止：客户端传输中断（EOF/半帧），已广播 OP_ABORT");
        }
        // ---- ② 帧体广播：全 rank 持逐字节相同的整帧（前缀按 length 自行重建，确定性一致）--
        const std::uint64_t length = words[1];
        if (rank != 0) {
            write_uint64(frame, length);
            frame.resize(FRAME_LENGTH_BYTES + static_cast<std::size_t>(length), 0);
        }
        broadcast_bytes(comm, frame.data() + FRAME_LENGTH_BYTES, static_cast<std::size_t>(length));

        // ---- ③ 全 rank 同 decode / 同校验 / 同 dispatch；rank0 独占 socket 回帧 ----------
        std::uint64_t outcome[2] = {OUTCOME_CONTINUE, 0};
        std::string failure;
        std::exception_ptr refusal;
        try {
            const FrameHead head = read_frame_head(frame, max_frame_bytes);
            const std::span<const std::uint8_t> payload = frame_payload(frame, head);
            const std::vector<FieldValue> fields = decode_payload(head.op, payload);
            std::uint32_t reply_op = 0;
            std::vector<std::uint8_t> reply_payload;
            bool shutdown = false;
            dispatch_request(context, head.op, fields, init_done, reply_op, reply_payload,
                             shutdown);
            if (rank == 0) { // 只有 rank0 有 socket；其余 rank 不参与 IO
                const std::vector<std::uint8_t> reply_frame =
                    write_frame(reply_op, reply_payload, max_frame_bytes);
                write_all(connection, reply_frame);
            }
            if (shutdown) {
                outcome[0] = OUTCOME_STOP;
            }
        } catch (const RpcProtocolError& error) {
            failure = error.what();
            refusal = std::current_exception();
            outcome[0] = OUTCOME_ABORT;
            outcome[1] = STATUS_PROTOCOL;
        } catch (const RpcFrameError& error) { // 含 rank0 回帧写失败（对端已死）
            failure = error.what();
            refusal = std::current_exception();
            outcome[0] = OUTCOME_ABORT;
            outcome[1] = STATUS_TRANSPORT;
        } catch (const std::runtime_error& error) {
            failure = error.what();
            refusal = std::current_exception();
            outcome[0] = OUTCOME_ABORT;
            outcome[1] = STATUS_PROTOCOL;
        }

        // ---- ④ 终止决定广播（rank0 的说法为准）→ 继续 / 干净退出 / ABORT --------------
        // 这一步必须无条件执行：即便只有 rank0 进了 catch（回帧写失败），worker 也在这里
        // 对齐后按 rank0 的决定退出，不会各自散场导致死锁。
        broadcast_bytes(comm, outcome, sizeof(outcome));
        if (outcome[0] == OUTCOME_CONTINUE) {
            continue;
        }
        if (rank == 0) {
            if (outcome[0] == OUTCOME_ABORT) {
                send_error_frame(connection, static_cast<std::uint32_t>(outcome[1]),
                                 failure.empty() ? "服务终止" : failure, max_frame_bytes);
            }
            close_socket(connection);
        }
        if (outcome[0] == OUTCOME_STOP) {
            return; // SHUTDOWN：全 rank 干净退出 0
        }
        if (refusal) {
            std::rethrow_exception(refusal); // 保留 RpcFrameError/RpcProtocolError 类型
        }
        throw RpcFrameError("服务终止：对端断连或协议错误，已广播 OP_ABORT");
    }
}

} // namespace abk
