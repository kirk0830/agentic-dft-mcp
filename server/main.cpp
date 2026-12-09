#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>

#include "abk/binding/cpu_calculation_context.h"
#include "abk/parallel/comm_ops.h"
#include "abk/parallel/communication_domain.h"
#include "abk/rpc/frame.h"

#include "server/service_loop.h"
#include "server/socket.h"

#ifdef ABK_HAS_MPI
#include <mpi.h>
#endif

// ADR-0041 D4/D6（Stage M SPMD compute server 入口，`abk_compute_server`）：
//   MPI_Init → 构造 CpuCalculationContext（**borrowed world**，F1，不触 adopt_comm）
//   → rank0 listen/accept（READY 握手行）→ barrier → serve_rpc → MPI_Finalize。
// MPI OFF 构建同样是合法 server：CommunicationDomain 退化为 serial 单 rank（P=1 平凡分支），
// 供廉价集成测试（无需 mpirun）。bindings 的 MPI-ON FATAL_ERROR 与本 exe 无关（F6）。
//
// 退出码：0 = SHUTDOWN 干净退出；1 = 传输/协议中断（已广播 OP_ABORT）；2 = 用法错误。
// 进程管理升级（terminate/kill/zombie reap）属 M3 client，本 exe 只保证「死得体面」。
namespace {

constexpr int EXIT_ABORT = 1;
constexpr int EXIT_USAGE = 2;

//: 唯一必填参数 `--socket-path <path>`（Unix domain socket 路径，WSL2 sun_path ≤ 108）。
bool parse_arguments(int argc, char** argv, std::string& socket_path) {
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--socket-path" && index + 1 < argc) {
            socket_path = argv[index + 1];
            ++index;
            continue;
        }
        return false;
    }
    return !socket_path.empty();
}

int execute_server(int argc, char** argv) {
    std::string socket_path;
    if (!parse_arguments(argc, argv, socket_path)) {
        std::fprintf(stderr, "用法: abk_compute_server --socket-path <路径>\n"
                             "  mpirun -n <P> abk_compute_server --socket-path /tmp/<短名>.sock\n");
        return EXIT_USAGE;
    }
    int status = 0;
    {
        // context 必须在 MPI_Finalize 之前析构（CommunicationDomain 借 world）。
        abk::CpuCalculationContext context;
        const abk::CommunicationDomain& comm = context.comm();
        int listen_socket = -1;
        std::int32_t ready = comm.rank() == 0 ? 1 : 0;
        if (comm.rank() == 0) {
            try {
                listen_socket = abk::listen_server_socket(socket_path);
                // READY 握手（D6）：**listen 成功之后**才打印，client 读到即可 connect（无需
                // sleep）。
                std::fprintf(stdout, "READY %s\n", socket_path.c_str());
                std::fflush(stdout);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "[rank 0] %s\n", error.what());
                ready = 0;
            }
        }
        // rank0 的 listen 成败必须让 worker 一起决定，否则 worker 卡在本次服务的首个集合调用。
        abk::bcast<std::int32_t>(comm, &ready, 1);
        if (ready == 0) {
            abk::close_socket(listen_socket);
            std::remove(socket_path.c_str());
            return EXIT_ABORT;
        }
        try {
            abk::serve_rpc(context, listen_socket, abk::DEFAULT_MAX_FRAME_BYTES);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[rank %d] abk_compute_server: %s\n", comm.rank(), error.what());
            status = EXIT_ABORT;
        }
        abk::close_socket(listen_socket);
        std::remove(socket_path.c_str());
    }
    return status;
}

} // namespace

int main(int argc, char** argv) {
#ifdef ABK_HAS_MPI
    MPI_Init(&argc, &argv);
#endif
    // 对端已关连接时写 socket 会触发 SIGPIPE（默认动作是杀进程）：忽略之，让写返回 EPIPE，
    // ERROR 帧与 ABORT 广播路径才能走完（kill-client 用例的成败关键）。
    std::signal(SIGPIPE, SIG_IGN);
    const int status = execute_server(argc, argv);
#ifdef ABK_HAS_MPI
    MPI_Finalize();
#endif
    return status;
}
