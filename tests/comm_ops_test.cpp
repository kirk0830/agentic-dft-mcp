#include <complex>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"

#include "allocation_probe.h"

namespace {

// 期望的 Σ_{rank=0}^{n-1} (rank+1)。
double expected_rank_sum(int nrank) {
    const double rank_count = static_cast<double>(nrank);
    return rank_count * (rank_count + 1.0) / 2.0;
}

TEST(CommOpsTest, AllreduceSumsAcrossRanks) {
    const adm::CommunicationDomain cd;
    const double base = static_cast<double>(cd.rank() + 1);
    const std::vector<double> send = {base, 2.0 * base};
    std::vector<double> recv(send.size(), 0.0);

    adm::allreduce(cd, send.data(), recv.data(), send.size());

    EXPECT_DOUBLE_EQ(recv[0], expected_rank_sum(cd.size()));
    EXPECT_DOUBLE_EQ(recv[1], 2.0 * expected_rank_sum(cd.size()));
}

TEST(CommOpsTest, AllreduceWorksForComplexAndInteger) {
    const adm::CommunicationDomain cd;
    const std::complex<double> send_complex(1.0, static_cast<double>(cd.rank()));
    std::complex<double> recv_complex(0.0, 0.0);
    adm::allreduce(cd, &send_complex, &recv_complex, 1);
    const double nrank = static_cast<double>(cd.size());
    EXPECT_DOUBLE_EQ(recv_complex.real(), nrank);
    EXPECT_DOUBLE_EQ(recv_complex.imag(), expected_rank_sum(cd.size()) - nrank);

    const std::int32_t send_int = cd.rank() + 1;
    std::int32_t recv_int = 0;
    adm::allreduce(cd, &send_int, &recv_int, 1);
    EXPECT_EQ(recv_int, static_cast<std::int32_t>(expected_rank_sum(cd.size())));
}

TEST(CommOpsTest, BcastDistributesRootData) {
    const adm::CommunicationDomain cd;
    std::vector<double> data = {0.0, 0.0, 0.0};
    if (cd.rank() == 0) {
        data = {1.5, -2.5, 3.5};
    }

    adm::bcast(cd, data.data(), data.size(), 0);

    EXPECT_DOUBLE_EQ(data[0], 1.5);
    EXPECT_DOUBLE_EQ(data[1], -2.5);
    EXPECT_DOUBLE_EQ(data[2], 3.5);
}

TEST(CommOpsTest, ReduceSumsToRootOnly) {
    const adm::CommunicationDomain cd;
    const double send = static_cast<double>(cd.rank() + 1);
    double recv = -1.0;

    adm::reduce(cd, &send, &recv, 1, 0);

    if (cd.rank() == 0) {
        EXPECT_DOUBLE_EQ(recv, expected_rank_sum(cd.size()));
    } else {
        EXPECT_DOUBLE_EQ(recv, -1.0); // 非 root 的接收缓冲不得被修改
    }
}

TEST(CommOpsTest, AllgathersOneValuePerRank) {
    const adm::CommunicationDomain cd;
    const std::int32_t send = static_cast<std::int32_t>(cd.rank()) * 10;
    std::vector<std::int32_t> recv(static_cast<std::size_t>(cd.size()), -1);

    adm::allgather(cd, &send, 1, recv.data());

    for (int irank = 0; irank < cd.size(); ++irank) {
        EXPECT_EQ(recv[static_cast<std::size_t>(irank)], irank * 10);
    }
}

TEST(CommOpsTest, GathervCollectsVariableBlocks) {
    const adm::CommunicationDomain cd;
    const int nrank = cd.size();

    // ADR-0079 P3：gatherv 的计数/位移是 int（调用方构造，原语不再做 size_t→int 转换）。
    std::vector<std::int32_t> counts(static_cast<std::size_t>(nrank), 0);
    std::vector<std::int32_t> starts(static_cast<std::size_t>(nrank), 0);
    std::int32_t total = 0;
    for (int irank = 0; irank < nrank; ++irank) {
        counts[static_cast<std::size_t>(irank)] = irank + 1;
        starts[static_cast<std::size_t>(irank)] = total;
        total += counts[static_cast<std::size_t>(irank)];
    }

    const std::size_t local = static_cast<std::size_t>(cd.rank()) + 1;
    std::vector<std::int32_t> send(local, 0);
    for (std::size_t idx = 0; idx < local; ++idx) {
        send[idx] = cd.rank() * 100 + static_cast<std::int32_t>(idx);
    }
    std::vector<std::int32_t> recv(static_cast<std::size_t>(total), -1);

    adm::gatherv(cd, send.data(), send.size(), recv.data(), counts.data(), starts.data(), 0);

    if (cd.rank() == 0) {
        for (int irank = 0; irank < nrank; ++irank) {
            const auto count = static_cast<std::size_t>(counts[static_cast<std::size_t>(irank)]);
            const auto start = static_cast<std::size_t>(starts[static_cast<std::size_t>(irank)]);
            for (std::size_t idx = 0; idx < count; ++idx) {
                EXPECT_EQ(recv[start + idx], irank * 100 + static_cast<std::int32_t>(idx));
            }
        }
    }
}

// ADR-0079 D4/P3 零分配门：gatherv 原语在 MPI 路（nrank>1）与串行早退路均不得有项目侧堆分配
// （计数/位移由调用方 int 表给出，内部不再构造 to_int 转换 vector）。探针范围＝项目侧
// operator new（不含 MPI 实现内部）。
TEST(CommOpsTest, GathervMpiPathAllocatesNothing) {
    const adm::CommunicationDomain cd;
    const int nrank = cd.size();
    std::vector<std::int32_t> counts(static_cast<std::size_t>(nrank), 0);
    std::vector<std::int32_t> starts(static_cast<std::size_t>(nrank), 0);
    std::int32_t total = 0;
    for (int irank = 0; irank < nrank; ++irank) {
        counts[static_cast<std::size_t>(irank)] = irank + 1;
        starts[static_cast<std::size_t>(irank)] = total;
        total += counts[static_cast<std::size_t>(irank)];
    }
    const std::size_t local = static_cast<std::size_t>(cd.rank()) + 1;
    std::vector<std::int32_t> send(local, cd.rank());
    std::vector<std::int32_t> recv(static_cast<std::size_t>(total), -1);

    std::size_t allocations = 0;
    {
        AllocationProbe probe;
        adm::gatherv(cd, send.data(), send.size(), recv.data(), counts.data(), starts.data(), 0);
        allocations = probe.count();
    }
    EXPECT_EQ(allocations, 0U) << "gatherv 计数/位移已 int 化，原语不得再分配（nrank=" << nrank
                               << "）";
}

TEST(CommOpsTest, AlltoallvExchangesPerRankBlocks) {
    const adm::CommunicationDomain cd;
    const int nrank = cd.size();
    const std::size_t width = static_cast<std::size_t>(nrank);

    // 给 rank jrank 发 (jrank+1) 个元素，值 = my_rank*10 + jrank（模拟倒↔实转置分块）。
    // ADR-0079 D2：alltoallv 的计数/位移是 int（由 setup 期镜像表给出，此处测试直接写 int 表）。
    std::vector<std::int32_t> send_count(width, 0);
    std::vector<std::int32_t> send_start(width, 0);
    std::size_t cursor = 0;
    for (int jrank = 0; jrank < nrank; ++jrank) {
        send_count[static_cast<std::size_t>(jrank)] = jrank + 1;
        send_start[static_cast<std::size_t>(jrank)] = static_cast<std::int32_t>(cursor);
        cursor += static_cast<std::size_t>(send_count[static_cast<std::size_t>(jrank)]);
    }
    std::vector<double> send(cursor, 0.0);
    for (int jrank = 0; jrank < nrank; ++jrank) {
        for (std::size_t idx = 0;
             idx < static_cast<std::size_t>(send_count[static_cast<std::size_t>(jrank)]); ++idx) {
            send[static_cast<std::size_t>(send_start[static_cast<std::size_t>(jrank)]) + idx] =
                cd.rank() * 10.0 + jrank;
        }
    }

    // 来自 rank irank 的块长度为 my_rank+1。
    std::vector<std::int32_t> recv_count(width, 0);
    std::vector<std::int32_t> recv_start(width, 0);
    std::size_t received = 0;
    for (int irank = 0; irank < nrank; ++irank) {
        recv_count[static_cast<std::size_t>(irank)] = cd.rank() + 1;
        recv_start[static_cast<std::size_t>(irank)] = static_cast<std::int32_t>(received);
        received += static_cast<std::size_t>(recv_count[static_cast<std::size_t>(irank)]);
    }
    std::vector<double> recv(received, -1.0);

    adm::alltoallv(cd, send.data(), send_count.data(), send_start.data(), recv.data(),
                   recv_count.data(), recv_start.data());

    for (int irank = 0; irank < nrank; ++irank) {
        for (std::size_t idx = 0;
             idx < static_cast<std::size_t>(recv_count[static_cast<std::size_t>(irank)]); ++idx) {
            EXPECT_DOUBLE_EQ(
                recv[static_cast<std::size_t>(recv_start[static_cast<std::size_t>(irank)]) + idx],
                irank * 10.0 + cd.rank());
        }
    }
}

TEST(CommOpsTest, BarrierReturns) {
    const adm::CommunicationDomain cd;
    adm::barrier(cd);
    adm::barrier(cd);
    SUCCEED();
}

TEST(CommOpsTest, IsendIrecvRoundTripBetweenNeighbours) {
    const adm::CommunicationDomain cd;
    if (cd.size() < 2) {
        GTEST_SKIP() << "非阻塞 send/recv 需要 ≥2 rank（mpirun -n 2）";
    }
    const int nrank = cd.size();
    const int me = cd.rank();
    const int next_rank = (me + 1) % nrank;
    const int back_rank = (me + nrank - 1) % nrank;

    const std::vector<double> send = {static_cast<double>(me), 2.0 * me};
    std::vector<double> recv(2, -1.0);

    adm::MpiRequest send_request = adm::isend(cd, send.data(), send.size(), next_rank, 7);
    adm::MpiRequest recv_request = adm::irecv(cd, recv.data(), recv.size(), back_rank, 7);
    EXPECT_TRUE(send_request.is_active());
    EXPECT_TRUE(recv_request.is_active());

    send_request.wait();
    recv_request.wait();
    EXPECT_FALSE(send_request.is_active());
    EXPECT_FALSE(recv_request.is_active());

    EXPECT_DOUBLE_EQ(recv[0], static_cast<double>(back_rank));
    EXPECT_DOUBLE_EQ(recv[1], 2.0 * back_rank);
}

TEST(CommOpsTest, RequestDestructorWaitsForCompletion) {
    const adm::CommunicationDomain cd;
    if (cd.size() < 2) {
        GTEST_SKIP() << "非阻塞 send/recv 需要 ≥2 rank（mpirun -n 2）";
    }
    const int nrank = cd.size();
    const int me = cd.rank();
    const int next_rank = (me + 1) % nrank;
    const int back_rank = (me + nrank - 1) % nrank;

    const std::vector<std::int32_t> send = {me * 3};
    std::vector<std::int32_t> recv = {-1};
    {
        // 不显式 wait：靠 MpiRequest 析构保证在飞请求完成（防悬挂）。
        adm::MpiRequest send_request = adm::isend(cd, send.data(), send.size(), next_rank, 11);
        adm::MpiRequest recv_request = adm::irecv(cd, recv.data(), recv.size(), back_rank, 11);
    }
    EXPECT_EQ(recv[0], back_rank * 3);
}

TEST(CommOpsTest, MockRequestsCompleteImmediately) {
#ifndef ADM_HAS_MPI
    // mock 构建无 MPI：非阻塞原语立即完成、句柄为空，且重复 wait 安全。
    const adm::CommunicationDomain cd;
    std::vector<double> data = {1.0};
    adm::MpiRequest send_request = adm::isend(cd, data.data(), data.size(), 0, 3);
    adm::MpiRequest recv_request = adm::irecv(cd, data.data(), data.size(), 0, 3);
    EXPECT_FALSE(send_request.is_active());
    EXPECT_FALSE(recv_request.is_active());
    send_request.wait();
    send_request.wait();
    SUCCEED();
#else
    GTEST_SKIP() << "MPI 构建下请求由 MPI 管理，不覆盖 mock 分支";
#endif
}

} // namespace
