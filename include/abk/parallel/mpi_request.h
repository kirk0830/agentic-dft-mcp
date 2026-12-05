#pragma once

#ifdef ABK_HAS_MPI
#include <mpi.h>
#endif

namespace abk {

// 非阻塞通信请求的 RAII 资源句柄（仅所有权）。ADR-0011 要求非阻塞以支持通信-计算重叠。
// - owned 且在飞的请求析构时 wait，避免进程退出或 comm 释放时残留未完成请求（悬挂）。
// - mock 构建（ABK_HAS_MPI off）下 isend/irecv 立即"完成"，句柄恒为空。
class MpiRequest {
public:
    MpiRequest() noexcept; // 空请求（已完成）
    ~MpiRequest();

    MpiRequest(const MpiRequest&) = delete;
    MpiRequest& operator=(const MpiRequest&) = delete;
    MpiRequest(MpiRequest&& other) noexcept;
    MpiRequest& operator=(MpiRequest&& other) noexcept;

    bool is_active() const noexcept {
        return active_;
    }

    // 等待完成并把句柄置空；重复调用安全。
    void wait() noexcept;

#ifdef ABK_HAS_MPI
    // 由 comm_ops 的 isend/irecv 包装新请求（外部通常不直接构造）。
    explicit MpiRequest(MPI_Request request) noexcept;
#endif

private:
#ifdef ABK_HAS_MPI
    MPI_Request request_ = MPI_REQUEST_NULL;
#endif
    bool active_ = false;
};

} // namespace abk
