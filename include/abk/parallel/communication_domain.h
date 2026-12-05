#pragma once

#ifdef ABK_HAS_MPI
#include <mpi.h>
#endif

namespace abk {

// T004（docs/design/type-register.md + ADR-0011）：MPI 通讯域的 RAII 资源句柄。
// - owned（split/dup 得来）析构时 MPI_Comm_free；borrowed（world 等外部给的）析构不动。
// - 只缓存 domain-local rank/size，只提供 trivial 查询；域划分数学属 T005，通信操作属 free
//   function（abk/parallel/comm_ops.h），本类型不混入任何领域行为。
// - 非 MPI 构建（ABK_HAS_MPI off）内部 mock 为 serial 单 rank，不依赖 mpi.h、不影子 MPI_Comm。
// - 前置条件（MPI 构建）：构造前必须已 MPI_Init；析构前必须未 MPI_Finalize。
class CommunicationDomain {
public:
    // borrowed：MPI 构建下借 world，mock 构建下为 serial 单 rank。
    CommunicationDomain() noexcept;
    ~CommunicationDomain();

    // 资源句柄：禁止复制（防 double free），移动转移所有权。
    CommunicationDomain(const CommunicationDomain&) = delete;
    CommunicationDomain& operator=(const CommunicationDomain&) = delete;
    CommunicationDomain(CommunicationDomain&& other) noexcept;
    CommunicationDomain& operator=(CommunicationDomain&& other) noexcept;

    int rank() const noexcept {
        return rank_;
    }
    int size() const noexcept {
        return size_;
    }

#ifdef ABK_HAS_MPI
    // 供 comm_ops 与外部 MPI 库（如 FFTW MPI plan）取原生句柄；mock 构建不提供此接口。
    MPI_Comm handle() const noexcept {
        return handle_;
    }
#endif

private:
    friend CommunicationDomain split_comm(const CommunicationDomain& parent, int color,
                                          int key) noexcept;
    friend CommunicationDomain duplicate_comm(const CommunicationDomain& parent) noexcept;

#ifdef ABK_HAS_MPI
    explicit CommunicationDomain(MPI_Comm handle, bool owned) noexcept;
    MPI_Comm handle_ = MPI_COMM_NULL;
#else
    explicit CommunicationDomain(bool owned) noexcept;
#endif
    int rank_ = 0;
    int size_ = 1;
    bool owned_ = false;
};

// 域划分（ADR-0011：setup 期调用，产物 owned）。mock 构建下退化为 serial 单 rank。
CommunicationDomain split_comm(const CommunicationDomain& parent, int color, int key) noexcept;
CommunicationDomain duplicate_comm(const CommunicationDomain& parent) noexcept;

} // namespace abk
