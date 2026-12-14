#include <cblas.h>

#include <charconv>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

#include "adm/binding/cpu_calculation_context.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/rpc/frame.h"

#include "server/service_loop.h"
#include "server/socket.h"

#ifdef ADM_HAS_MPI
#include <mpi.h>
#endif

// ADR-0041 D4/D6（Stage M SPMD compute server 入口，`adm_compute_server`）：
//   MPI_Init → 构造 CpuCalculationContext（**borrowed world**，F1，不触 adopt_comm）
//   → 启动期线程预算自检 → rank0 listen/accept（READY 握手行）→ barrier → serve_rpc → MPI_Finalize。
// MPI OFF 构建同样是合法 server：CommunicationDomain 退化为 serial 单 rank（P=1 平凡分支），
// 供廉价集成测试（无需 mpirun）。bindings 的 MPI-ON FATAL_ERROR 与本 exe 无关（F6）。
//
// 退出码：0 = SHUTDOWN 干净退出；1 = 传输/协议中断（已广播 OP_ABORT）；2 = 用法错误
// （含启动期线程预算非法/超订，未进入 serve/READY）。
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

// ---- 启动期线程预算自检（ADR-0041 D5/D8） -----------------------------------------------
// 线程策略的唯一实现在 Python `adm.thread_policy`；server 只做启动自检（不设置线程数），
// 防止裸 `mpirun -n P adm_compute_server` 绕过 client 配额造成 P × OpenBLAS 超订。

std::string_view strip_ascii_space(std::string_view text) {
    const auto is_space = [](char symbol) {
        return symbol == ' ' || symbol == '\t' || symbol == '\n' || symbol == '\r' ||
               symbol == '\f' || symbol == '\v';
    };
    while (!text.empty() && is_space(text.front())) {
        text.remove_prefix(1);
    }
    while (!text.empty() && is_space(text.back())) {
        text.remove_suffix(1);
    }
    return text;
}

long long default_thread_budget() {
    const unsigned hardware = std::thread::hardware_concurrency();
    return hardware == 0 ? 1 : static_cast<long long>(hardware);
}

// 解析 ADM_THREAD_BUDGET：未设/空白 → 硬件并发数（0 回落 1）；显式非正整数 → 报错返回 false。
bool resolve_thread_budget(int rank, long long& budget) {
    const char* budget_text = std::getenv("ADM_THREAD_BUDGET");
    if (budget_text == nullptr) {
        budget = default_thread_budget();
        return true;
    }
    const std::string_view text = strip_ascii_space(budget_text);
    if (text.empty()) {
        budget = default_thread_budget();
        return true;
    }
    long long value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < 1) {
        std::fprintf(stderr,
                     "[rank %d] adm_compute_server: 无效的 ADM_THREAD_BUDGET=%s（必须是正整数）\n",
                     rank, budget_text);
        return false;
    }
    budget = value;
    return true;
}

// 自检 `comm.size() × openblas_get_num_threads() ≤ budget`；超订 fail-fast（不打印 READY）。
bool thread_budget_valid(const adm::CommunicationDomain& comm) {
    long long budget = 0;
    if (!resolve_thread_budget(comm.rank(), budget)) {
        return false;
    }
    const long long ranks = static_cast<long long>(comm.size());
    const int openblas_threads = openblas_get_num_threads();
    const long long total = ranks * static_cast<long long>(openblas_threads);
    if (total > budget) {
        std::fprintf(
            stderr,
            "[rank %d] adm_compute_server: 线程超订（oversubscription）："
            "ranks=%lld × blas_threads=%d = total=%lld > budget=%lld；"
            "请提高 ADM_THREAD_BUDGET 或降低 OPENBLAS_NUM_THREADS / ranks\n",
            comm.rank(), ranks, openblas_threads, total, budget);
        return false;
    }
    return true;
}

int execute_server(int argc, char** argv) {
    std::string socket_path;
    if (!parse_arguments(argc, argv, socket_path)) {
        std::fprintf(stderr, "用法: adm_compute_server --socket-path <路径>\n"
                             "  mpirun -n <P> adm_compute_server --socket-path /tmp/<短名>.sock\n");
        return EXIT_USAGE;
    }
    int status = 0;
    {
        // context 必须在 MPI_Finalize 之前析构（CommunicationDomain 借 world）。
        adm::CpuCalculationContext context;
        const adm::CommunicationDomain& comm = context.comm();
        if (!thread_budget_valid(comm)) {
            return EXIT_USAGE;
        }
        int listen_socket = -1;
        std::int32_t ready = comm.rank() == 0 ? 1 : 0;
        if (comm.rank() == 0) {
            try {
                listen_socket = adm::listen_server_socket(socket_path);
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
        adm::bcast<std::int32_t>(comm, &ready, 1);
        if (ready == 0) {
            adm::close_socket(listen_socket);
            std::remove(socket_path.c_str());
            return EXIT_ABORT;
        }
        try {
            adm::serve_rpc(context, listen_socket, adm::DEFAULT_MAX_FRAME_BYTES);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "[rank %d] adm_compute_server: %s\n", comm.rank(), error.what());
            status = EXIT_ABORT;
        }
        adm::close_socket(listen_socket);
        std::remove(socket_path.c_str());
    }
    return status;
}

} // namespace

int main(int argc, char** argv) {
#ifdef ADM_HAS_MPI
    MPI_Init(&argc, &argv);
#endif
    // 对端已关连接时写 socket 会触发 SIGPIPE（默认动作是杀进程）：忽略之，让写返回 EPIPE，
    // ERROR 帧与 ABORT 广播路径才能走完（kill-client 用例的成败关键）。
    std::signal(SIGPIPE, SIG_IGN);
    const int status = execute_server(argc, argv);
#ifdef ADM_HAS_MPI
    MPI_Finalize();
#endif
    return status;
}
