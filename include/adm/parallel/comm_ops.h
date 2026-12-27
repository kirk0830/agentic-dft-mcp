#pragma once

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/parallel/mpi_request.h"

// ADR-0011：通信操作一律 free function，取 const CommunicationDomain&；物理/算法函数 MPI 无关。
// #ifdef ADM_HAS_MPI 分支集中在这些 free function 内：MPI 构建走真通信，mock 构建走
// serial 单 rank 平凡实现（不依赖 mpi.h）。单 rank 时即使 MPI 构建也走平凡实现，避免空通信。
namespace adm {

#ifdef ADM_HAS_MPI
// 标量类型 → MPI 数据类型。未登记类型在编译期报错（不做事后猜测）。
// 注意：int32_t 即 int、size_t 即 unsigned long，同一类型不得重复特化。
template <typename T>
inline MPI_Datatype mpi_type() noexcept {
    static_assert(!std::is_same_v<T, T>, "该标量类型未登记 MPI 数据类型，请在 mpi_type 特化表补登");
    return MPI_DATATYPE_NULL;
}
template <>
inline MPI_Datatype mpi_type<double>() noexcept {
    return MPI_DOUBLE;
}
template <>
inline MPI_Datatype mpi_type<std::complex<double>>() noexcept {
    return MPI_DOUBLE_COMPLEX;
}
template <>
inline MPI_Datatype mpi_type<std::int32_t>() noexcept {
    return MPI_INT32_T;
}
template <>
inline MPI_Datatype mpi_type<std::int64_t>() noexcept {
    return MPI_INT64_T;
}
template <>
inline MPI_Datatype mpi_type<std::size_t>() noexcept {
    return MPI_UNSIGNED_LONG;
}
template <>
inline MPI_Datatype mpi_type<std::uint8_t>() noexcept {
    return MPI_UINT8_T;
}
template <>
inline MPI_Datatype mpi_type<bool>() noexcept {
    return MPI_C_BOOL;
}
#endif

namespace detail {

// MPI 计数是 int：单条消息元素数上限 INT_MAX（超出需由调用方分块）。
inline int checked_count(std::size_t count) noexcept {
    assert(count <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    return static_cast<int>(count);
}

// size_t 计数/位移表 → caller-owned int 缓冲的**就地转换**（ADR-0079 P3，全仓唯一转换实现）：
// 零分配，逐元素经 checked_count 做 ≤INT_MAX 检查（Release assert）。gatherv/scatterv 的计数/
// 位移是 MPI int 语义，调用方持常驻 int 缓冲并在调用前就地转换（禁 per-caller 第二套转换；
// 返回 vector 的旧 to_int 已按机制 G 删除）。
inline void to_int_in_place(std::span<std::int32_t> dst, std::span<const std::size_t> src) {
    assert(dst.size() >= src.size());
    for (std::size_t index = 0; index < src.size(); ++index) {
        dst[index] = static_cast<std::int32_t>(checked_count(src[index]));
    }
}

// size_t 表 → int 镜像（ADR-0079 D1/D2）：≤INT_MAX 的溢出检查（Release assert）在 setup 一次
// 承担，热路径直接消费镜像表（alltoallv 的计数/位移是 int）。全仓唯一转换实现：T005 int 镜像与
// BoxCommunicationPlan int 表共用（禁 per-caller 第二套转换）。
inline std::vector<std::int32_t> to_int_mirror(const std::vector<std::size_t>& values) {
    std::vector<std::int32_t> mirror(values.size(), 0);
    for (std::size_t index = 0; index < values.size(); ++index) {
        mirror[index] = static_cast<std::int32_t>(checked_count(values[index]));
    }
    return mirror;
}

template <typename T>
void copy_elems(const T* src, T* dst, std::size_t count) noexcept {
    for (std::size_t idx = 0; idx < count; ++idx) {
        dst[idx] = src[idx];
    }
}

} // namespace detail

// 广播：root 的 count 个元素广播给域内所有 rank。
template <typename T>
void bcast(const CommunicationDomain& cd, T* data, std::size_t count, int root = 0) {
#ifdef ADM_HAS_MPI
    if (cd.size() == 1 || count == 0) {
        return;
    }
    MPI_Bcast(data, detail::checked_count(count), mpi_type<T>(), root, cd.handle());
#else
    (void)cd;
    (void)data;
    (void)count;
    (void)root;
#endif
}

// 求和归约到 root（其它 rank 的 recv 不被修改）。
template <typename T>
void reduce(const CommunicationDomain& cd, const T* send, T* recv, std::size_t count,
            int root = 0) {
#ifdef ADM_HAS_MPI
    if (cd.size() == 1) {
        if (cd.rank() == root) {
            detail::copy_elems(send, recv, count);
        }
        return;
    }
    MPI_Reduce(send, recv, detail::checked_count(count), mpi_type<T>(), MPI_SUM, root, cd.handle());
#else
    (void)cd;
    (void)root;
    detail::copy_elems(send, recv, count);
#endif
}

// 求和全归约：域内每个 rank 都得到总和（每个 rank 高频小消息的主路径）。
template <typename T>
void allreduce(const CommunicationDomain& cd, const T* send, T* recv, std::size_t count) {
#ifdef ADM_HAS_MPI
    if (cd.size() == 1) {
        detail::copy_elems(send, recv, count);
        return;
    }
    MPI_Allreduce(send, recv, detail::checked_count(count), mpi_type<T>(), MPI_SUM, cd.handle());
#else
    (void)cd;
    detail::copy_elems(send, recv, count);
#endif
}

// 全收集：每 rank 贡献 count 个元素，按 rank 顺序拼到 recv[nrank*count]。
template <typename T>
void allgather(const CommunicationDomain& cd, const T* send, std::size_t count, T* recv) {
#ifdef ADM_HAS_MPI
    const int int_count = detail::checked_count(count);
    if (cd.size() == 1) {
        detail::copy_elems(send, recv, count);
        return;
    }
    MPI_Allgather(send, int_count, mpi_type<T>(), recv, int_count, mpi_type<T>(), cd.handle());
#else
    (void)cd;
    detail::copy_elems(send, recv, count);
#endif
}

// 变长收集到 root：recv_count/recv_start 为 nrank 长的计数与前缀和（如 z-slab 层数）。
// 计数/位移是 **int**（MPI 计数语义；ADR-0079 D2/P3）：≤INT_MAX 的溢出检查由调用方在构造表时
// 经 detail::to_int_in_place（或 setup 期 T005/plan int 镜像）承担，故本原语热路径零分配
// （不再逐调用做 size_t→int 转换 vector）。
template <typename T>
void gatherv(const CommunicationDomain& cd, const T* send, std::size_t count, T* recv,
             const std::int32_t* recv_count, const std::int32_t* recv_start, int root = 0) {
#ifdef ADM_HAS_MPI
    static_assert(std::is_same_v<std::int32_t, int>,
                  "MPI_Gatherv 的计数/位移形参是 const int*；本机 int32_t 须即 int");
    const int nrank = cd.size();
    if (nrank == 1) {
        if (cd.rank() == root) {
            detail::copy_elems(send, recv + recv_start[0], count);
        }
        return;
    }
    MPI_Gatherv(send, detail::checked_count(count), mpi_type<T>(), recv, recv_count, recv_start,
                mpi_type<T>(), root, cd.handle());
#else
    (void)cd;
    (void)root;
    (void)recv_count;
    detail::copy_elems(send, recv + recv_start[0], count);
#endif
}

// 变长散播：gatherv 的镜像，root 按其持有的全量 send 给各 rank 发 send_count[rank] 个元素
// （send_count/send_start 为 nrank 长的段长与前缀和，如 PUSH_FIELD 的逐 rank 连续段）。
// 计数/位移是 **int**（同 gatherv；溢出检查由调用方构造表时承担）。
template <typename T>
void scatterv(const CommunicationDomain& cd, const T* send, const std::int32_t* send_count,
              const std::int32_t* send_start, T* recv, std::size_t count, int root = 0) {
#ifdef ADM_HAS_MPI
    static_assert(std::is_same_v<std::int32_t, int>,
                  "MPI_Scatterv 的计数/位移形参是 const int*；本机 int32_t 须即 int");
    const int nrank = cd.size();
    if (nrank == 1) {
        if (cd.rank() == root) {
            detail::copy_elems(send + send_start[0], recv, count);
        }
        return;
    }
    MPI_Scatterv(send, send_count, send_start, mpi_type<T>(), recv, detail::checked_count(count),
                 mpi_type<T>(), root, cd.handle());
#else
    (void)cd;
    (void)root;
    (void)send_count;
    detail::copy_elems(send + send_start[0], recv, count);
#endif
}

// 变长全互换：FFT 倒↔实转置与 slab↔小盒交换的唯一通信原语。
// 计数/位移是 **int**（MPI 计数语义；ADR-0079 D1/D2）：≤INT_MAX 的溢出检查由 setup 期一次
// 承担（T005 int 镜像 / BoxCommunicationPlan int 表经 detail::checked_count 派生），故热路径
// 不再逐调用做 size_t→int 转换（零项目侧分配）。
template <typename T>
void alltoallv(const CommunicationDomain& cd, const T* send, const std::int32_t* send_count,
               const std::int32_t* send_start, T* recv, const std::int32_t* recv_count,
               const std::int32_t* recv_start) {
#ifdef ADM_HAS_MPI
    static_assert(std::is_same_v<std::int32_t, int>,
                  "MPI_Alltoallv 的计数/位移形参是 const int*；本机 int32_t 须即 int");
    const int nrank = cd.size();
    if (nrank == 1) {
        detail::copy_elems(send + send_start[0], recv + recv_start[0],
                           static_cast<std::size_t>(std::min(send_count[0], recv_count[0])));
        return;
    }
    MPI_Alltoallv(send, send_count, send_start, mpi_type<T>(), recv, recv_count, recv_start,
                  mpi_type<T>(), cd.handle());
#else
    (void)cd;
    detail::copy_elems(send + send_start[0], recv + recv_start[0],
                       static_cast<std::size_t>(std::min(send_count[0], recv_count[0])));
#endif
}

// 全局同步屏障（不做数据传递）。
void barrier(const CommunicationDomain& cd) noexcept;

// 非阻塞发送/接收：返回请求句柄，调用方在需要结果时 wait()（通信-计算重叠）。
// mock/serial 下立即"完成"，句柄为空。
template <typename T>
MpiRequest isend(const CommunicationDomain& cd, const T* data, std::size_t count, int dst,
                 int tag) {
#ifdef ADM_HAS_MPI
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Isend(data, detail::checked_count(count), mpi_type<T>(), dst, tag, cd.handle(), &request);
    return MpiRequest(request);
#else
    (void)cd;
    (void)data;
    (void)count;
    (void)dst;
    (void)tag;
    return MpiRequest();
#endif
}

template <typename T>
MpiRequest irecv(const CommunicationDomain& cd, T* data, std::size_t count, int src, int tag) {
#ifdef ADM_HAS_MPI
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Irecv(data, detail::checked_count(count), mpi_type<T>(), src, tag, cd.handle(), &request);
    return MpiRequest(request);
#else
    (void)cd;
    (void)data;
    (void)count;
    (void)src;
    (void)tag;
    return MpiRequest();
#endif
}

} // namespace adm
