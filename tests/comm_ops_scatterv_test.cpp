#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"

#include "allocation_probe.h"

namespace {

// 各 dtype 的可辨识样本值：按全局下标编码，使「段内值 == full[start+idx]」可逐元素核对。
template <typename T>
struct sample;

template <>
struct sample<double> {
    static double make(std::size_t idx) {
        return 0.5 * static_cast<double>(idx) + 1.25;
    }
};

template <>
struct sample<std::complex<double>> {
    static std::complex<double> make(std::size_t idx) {
        const double real_part = 0.5 * static_cast<double>(idx) + 1.25;
        const double imaginary_part = -0.25 * static_cast<double>(idx);
        return std::complex<double>(real_part, imaginary_part);
    }
};

template <>
struct sample<std::int32_t> {
    static std::int32_t make(std::size_t idx) {
        return static_cast<std::int32_t>(idx) * 7 - 3;
    }
};

template <>
struct sample<std::int64_t> {
    static std::int64_t make(std::size_t idx) {
        return static_cast<std::int64_t>(idx) * 1000003 - 5;
    }
};

template <>
struct sample<std::uint8_t> {
    static std::uint8_t make(std::size_t idx) {
        return static_cast<std::uint8_t>((idx * 7 + 3) % 251);
    }
};

template <>
struct sample<bool> {
    static bool make(std::size_t idx) {
        return idx % 3 == 1;
    }
};

// 逐 rank 段长与前缀和（scatterv 的 send_count/send_start 口径；ADR-0079 P3：int 表）。
struct SegmentPlan {
    std::vector<std::int32_t> counts;
    std::vector<std::int32_t> starts;
    std::size_t total = 0;
};

std::size_t need_count(const SegmentPlan& plan, int rank) {
    return static_cast<std::size_t>(plan.counts[static_cast<std::size_t>(rank)]);
}

std::size_t need_start(const SegmentPlan& plan, int rank) {
    return static_cast<std::size_t>(plan.starts[static_cast<std::size_t>(rank)]);
}

void finalize_plan(SegmentPlan& plan) {
    std::size_t total = 0;
    for (std::size_t plan_index = 0; plan_index < plan.counts.size(); ++plan_index) {
        plan.starts[plan_index] = static_cast<std::int32_t>(total);
        total += static_cast<std::size_t>(plan.counts[plan_index]);
    }
    plan.total = total;
}

// 不均匀段长：段长 = rank+1，且 rank 1 段长恒为 0（nrank ≥ 2 时即「零计数 rank」）。
SegmentPlan make_uneven_plan(int nrank) {
    SegmentPlan plan;
    plan.counts.resize(static_cast<std::size_t>(nrank), 0);
    plan.starts.resize(static_cast<std::size_t>(nrank), 0);
    for (int irank = 0; irank < nrank; ++irank) {
        const bool empty_rank = (irank == 1);
        plan.counts[static_cast<std::size_t>(irank)] = empty_rank ? 0 : irank + 1;
    }
    finalize_plan(plan);
    return plan;
}

// 零计数散布到多个 rank：偶数 rank 段长 0，奇数 rank 段长 2·(rank+1)。
SegmentPlan make_sparse_plan(int nrank) {
    SegmentPlan plan;
    plan.counts.resize(static_cast<std::size_t>(nrank), 0);
    plan.starts.resize(static_cast<std::size_t>(nrank), 0);
    for (int irank = 0; irank < nrank; ++irank) {
        const bool empty_rank = (irank % 2 == 0);
        plan.counts[static_cast<std::size_t>(irank)] = empty_rank ? 0 : 2 * (irank + 1);
    }
    finalize_plan(plan);
    return plan;
}

constexpr std::size_t TAIL_SLACK = 2;

// scatterv 后逐元素核对：本 rank 收到 full[starts[rank] .. +counts[rank])，且 recv 尾部哨兵不动。
template <typename T>
void verify_segments(const adm::CommunicationDomain& cd, const SegmentPlan& plan, int root = 0) {
    const std::size_t local = need_count(plan, cd.rank());

    std::unique_ptr<T[]> full(new T[plan.total]);
    for (std::size_t idx = 0; idx < plan.total; ++idx) {
        full[idx] = sample<T>::make(idx);
    }

    std::unique_ptr<T[]> tail(new T[TAIL_SLACK]);
    std::unique_ptr<T[]> recv(new T[local + TAIL_SLACK]);
    for (std::size_t islot = 0; islot < TAIL_SLACK; ++islot) {
        tail[islot] = sample<T>::make(plan.total + islot);
        recv[local + islot] = tail[islot];
    }
    for (std::size_t idx = 0; idx < local; ++idx) {
        recv[idx] = sample<T>::make(plan.total + TAIL_SLACK + idx);
    }

    adm::scatterv(cd, full.get(), plan.counts.data(), plan.starts.data(), recv.get(), local, root);

    const std::size_t start = need_start(plan, cd.rank());
    for (std::size_t idx = 0; idx < local; ++idx) {
        EXPECT_EQ(recv[idx], full[start + idx]) << "rank " << cd.rank() << " 段内第 " << idx;
    }
    for (std::size_t islot = 0; islot < TAIL_SLACK; ++islot) {
        EXPECT_EQ(recv[local + islot], tail[islot]) << "rank " << cd.rank() << " 尾部越界写";
    }
}

// scatterv ∘ gatherv 往返：scatter 分段再 gather 重构，重构全量与原始全量逐位相等。
template <typename T>
void verify_roundtrip(const adm::CommunicationDomain& cd, const SegmentPlan& plan) {
    const std::size_t local = need_count(plan, cd.rank());

    std::unique_ptr<T[]> full(new T[plan.total]);
    for (std::size_t idx = 0; idx < plan.total; ++idx) {
        full[idx] = sample<T>::make(idx);
    }

    std::unique_ptr<T[]> recv(new T[local + 1]);
    adm::scatterv(cd, full.get(), plan.counts.data(), plan.starts.data(), recv.get(), local, 0);

    std::unique_ptr<T[]> rebuilt(new T[plan.total + 1]);
    for (std::size_t idx = 0; idx < plan.total + 1; ++idx) {
        rebuilt[idx] = sample<T>::make(plan.total + idx);
    }
    adm::gatherv(cd, recv.get(), local, rebuilt.get(), plan.counts.data(), plan.starts.data(), 0);

    if (cd.rank() == 0) {
        EXPECT_EQ(std::memcmp(rebuilt.get(), full.get(), plan.total * sizeof(T)), 0)
            << "往返重构与原全量非逐位相等（total=" << plan.total << "）";
    }
}

TEST(CommOpsScattervTest, ScattervDeliversUnevenSegments) {
    const adm::CommunicationDomain cd;
    const SegmentPlan plan = make_uneven_plan(cd.size());
    if (cd.size() > 1) {
        EXPECT_EQ(plan.counts[1], 0); // 覆盖「零计数 rank」同时参与集合调用
    }
    verify_segments<double>(cd, plan);
}

TEST(CommOpsScattervTest, ScattervAcceptsZeroCountSegmentsOnSeveralRanks) {
    const adm::CommunicationDomain cd;
    verify_segments<std::int32_t>(cd, make_sparse_plan(cd.size()));
}

TEST(CommOpsScattervTest, ScattervCoversAllDtypes) {
    const adm::CommunicationDomain cd;
    const SegmentPlan plan = make_uneven_plan(cd.size());
    verify_segments<double>(cd, plan);
    verify_segments<std::complex<double>>(cd, plan);
    verify_segments<std::int32_t>(cd, plan);
    verify_segments<std::int64_t>(cd, plan);
    verify_segments<std::uint8_t>(cd, plan);
    verify_segments<bool>(cd, plan);
}

TEST(CommOpsScattervTest, ScattervHonoursNonZeroRoot) {
    const adm::CommunicationDomain cd;
    verify_segments<double>(cd, make_uneven_plan(cd.size()), cd.size() - 1);
}

TEST(CommOpsScattervTest, ScattervGathervRoundTripIsBitwiseIdentity) {
    const adm::CommunicationDomain cd;
    const SegmentPlan plan = make_uneven_plan(cd.size());
    verify_roundtrip<double>(cd, plan);
    verify_roundtrip<std::complex<double>>(cd, plan);
    verify_roundtrip<std::int32_t>(cd, plan);
    verify_roundtrip<std::int64_t>(cd, plan);
    verify_roundtrip<std::uint8_t>(cd, plan);
    verify_roundtrip<bool>(cd, plan);
}

// ADR-0079 D4/P3 零分配门：scatterv/gatherv 在 MPI 路（nrank>1）与串行早退路均不得有项目侧
// 堆分配（计数/位移由调用方 int 表给出，原语内部不再构造 to_int 转换 vector）。
// 探针范围＝项目侧 operator new（不含 MPI 实现内部）。
TEST(CommOpsScattervTest, MpiPathsAllocateNothing) {
    const adm::CommunicationDomain cd;
    const SegmentPlan plan = make_uneven_plan(cd.size());
    const std::size_t local = need_count(plan, cd.rank());

    std::unique_ptr<double[]> full(new double[plan.total]);
    for (std::size_t idx = 0; idx < plan.total; ++idx) {
        full[idx] = sample<double>::make(idx);
    }
    std::unique_ptr<double[]> recv(new double[local + 1]);
    for (std::size_t idx = 0; idx < local + 1; ++idx) {
        recv[idx] = sample<double>::make(plan.total + idx);
    }
    std::unique_ptr<double[]> rebuilt(new double[plan.total + 1]);

    std::size_t scatter_allocations = 0;
    {
        AllocationProbe probe;
        adm::scatterv(cd, full.get(), plan.counts.data(), plan.starts.data(), recv.get(), local, 0);
        scatter_allocations = probe.count();
    }
    std::size_t gather_allocations = 0;
    {
        AllocationProbe probe;
        adm::gatherv(cd, recv.get(), local, rebuilt.get(), plan.counts.data(), plan.starts.data(),
                     0);
        gather_allocations = probe.count();
    }
    EXPECT_EQ(scatter_allocations, 0U)
        << "scatterv 计数/位移已 int 化，原语不得再分配（nrank=" << cd.size() << "）";
    EXPECT_EQ(gather_allocations, 0U)
        << "gatherv 计数/位移已 int 化，原语不得再分配（nrank=" << cd.size() << "）";
}

} // namespace
