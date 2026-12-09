#pragma once

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "abk/parallel/communication_domain.h"
#include "abk/parallel/mpi_request.h"

// ADR-0011：通信操作一律 free function，取 const CommunicationDomain&；物理/算法函数 MPI 无关。
// #ifdef ABK_HAS_MPI 分支集中在这些 free function 内：MPI 构建走真通信，mock 构建走
// serial 单 rank 平凡实现（不依赖 mpi.h）。单 rank 时即使 MPI 构建也走平凡实现，避免空通信。
namespace abk {

#ifdef ABK_HAS_MPI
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

inline std::vector<int> to_int(const std::size_t* values, int count) {
    std::vector<int> converted(static_cast<std::size_t>(count), 0);
    for (int idx = 0; idx < count; ++idx) {
        converted[static_cast<std::size_t>(idx)] = checked_count(values[idx]);
    }
    return converted;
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
#ifdef ABK_HAS_MPI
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
#ifdef ABK_HAS_MPI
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
#ifdef ABK_HAS_MPI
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
#ifdef ABK_HAS_MPI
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
template <typename T>
void gatherv(const CommunicationDomain& cd, const T* send, std::size_t count, T* recv,
             const std::size_t* recv_count, const std::size_t* recv_start, int root = 0) {
#ifdef ABK_HAS_MPI
    const int nrank = cd.size();
    if (nrank == 1) {
        if (cd.rank() == root) {
            detail::copy_elems(send, recv + recv_start[0], count);
        }
        return;
    }
    const auto counts = detail::to_int(recv_count, nrank);
    const auto starts = detail::to_int(recv_start, nrank);
    MPI_Gatherv(send, detail::checked_count(count), mpi_type<T>(), recv, counts.data(),
                starts.data(), mpi_type<T>(), root, cd.handle());
#else
    (void)cd;
    (void)root;
    (void)recv_count;
    detail::copy_elems(send, recv + recv_start[0], count);
#endif
}

// 变长散播：gatherv 的镜像，root 按其持有的全量 send 给各 rank 发 send_count[rank] 个元素
// （send_count/send_start 为 nrank 长的段长与前缀和，如 PUSH_FIELD 的逐 rank 连续段）。
template <typename T>
void scatterv(const CommunicationDomain& cd, const T* send, const std::size_t* send_count,
              const std::size_t* send_start, T* recv, std::size_t count, int root = 0) {
#ifdef ABK_HAS_MPI
    const int nrank = cd.size();
    if (nrank == 1) {
        if (cd.rank() == root) {
            detail::copy_elems(send + send_start[0], recv, count);
        }
        return;
    }
    const auto counts = detail::to_int(send_count, nrank);
    const auto starts = detail::to_int(send_start, nrank);
    MPI_Scatterv(send, counts.data(), starts.data(), mpi_type<T>(), recv,
                 detail::checked_count(count), mpi_type<T>(), root, cd.handle());
#else
    (void)cd;
    (void)root;
    (void)send_count;
    detail::copy_elems(send + send_start[0], recv, count);
#endif
}

// 变长全互换：FFT 倒↔实转置的唯一通信原语（计数来自 T005 FftGridRankPartition）。
template <typename T>
void alltoallv(const CommunicationDomain& cd, const T* send, const std::size_t* send_count,
               const std::size_t* send_start, T* recv, const std::size_t* recv_count,
               const std::size_t* recv_start) {
#ifdef ABK_HAS_MPI
    const int nrank = cd.size();
    if (nrank == 1) {
        detail::copy_elems(send + send_start[0], recv + recv_start[0],
                           std::min(send_count[0], recv_count[0]));
        return;
    }
    const auto scount = detail::to_int(send_count, nrank);
    const auto sstart = detail::to_int(send_start, nrank);
    const auto rcount = detail::to_int(recv_count, nrank);
    const auto rstart = detail::to_int(recv_start, nrank);
    MPI_Alltoallv(send, scount.data(), sstart.data(), mpi_type<T>(), recv, rcount.data(),
                  rstart.data(), mpi_type<T>(), cd.handle());
#else
    (void)cd;
    detail::copy_elems(send + send_start[0], recv + recv_start[0],
                       std::min(send_count[0], recv_count[0]));
#endif
}

// 全局同步屏障（不做数据传递）。
void barrier(const CommunicationDomain& cd) noexcept;

// 非阻塞发送/接收：返回请求句柄，调用方在需要结果时 wait()（通信-计算重叠）。
// mock/serial 下立即"完成"，句柄为空。
template <typename T>
MpiRequest isend(const CommunicationDomain& cd, const T* data, std::size_t count, int dst,
                 int tag) {
#ifdef ABK_HAS_MPI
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
#ifdef ABK_HAS_MPI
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

} // namespace abk
