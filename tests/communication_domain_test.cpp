#include <gtest/gtest.h>
#include <utility>

#include "adm/parallel/communication_domain.h"

#ifdef ADM_HAS_MPI
#include <mpi.h>
#endif

namespace {

TEST(CommunicationDomainTest, BorrowsWorldAndCachesRankAndSize) {
    const adm::CommunicationDomain cd;
    EXPECT_GE(cd.size(), 1);
    EXPECT_GE(cd.rank(), 0);
    EXPECT_LT(cd.rank(), cd.size());
}

TEST(CommunicationDomainTest, RankAndSizeAreDomainLocal) {
#ifdef ADM_HAS_MPI
    int mpi_rank = -1;
    int mpi_size = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    const adm::CommunicationDomain cd;
    EXPECT_EQ(cd.rank(), mpi_rank);
    EXPECT_EQ(cd.size(), mpi_size);
#else
    // mock：内部 serial 单 rank，不依赖 mpi.h。
    const adm::CommunicationDomain cd;
    EXPECT_EQ(cd.rank(), 0);
    EXPECT_EQ(cd.size(), 1);
#endif
}

TEST(CommunicationDomainTest, SplitProducesOwnedSubdomain) {
    const adm::CommunicationDomain world;
    const int parity = world.rank() % 2;
    // color=rank%2、key=rank：组内局部 rank 恰为全局 rank/2（保序）。
    const adm::CommunicationDomain half = adm::split_comm(world, parity, world.rank());
    EXPECT_EQ(half.rank(), world.rank() / 2);
    EXPECT_EQ(half.size(), (world.size() - parity + 1) / 2);
    EXPECT_LT(half.rank(), half.size());
}

TEST(CommunicationDomainTest, DuplicateKeepsRankAndSize) {
    const adm::CommunicationDomain world;
    const adm::CommunicationDomain copy = adm::duplicate_comm(world);
    EXPECT_EQ(copy.rank(), world.rank());
    EXPECT_EQ(copy.size(), world.size());
}

TEST(CommunicationDomainTest, MoveTransfersOwnership) {
    const adm::CommunicationDomain world;
    const int parity = world.rank() % 2;
    adm::CommunicationDomain child = adm::split_comm(world, parity, world.rank());
    const int child_rank = child.rank();

    adm::CommunicationDomain moved = std::move(child);
    EXPECT_EQ(moved.rank(), child_rank);

    adm::CommunicationDomain assigned = adm::duplicate_comm(world);
    assigned = std::move(moved);
    EXPECT_EQ(assigned.rank(), child_rank);
    EXPECT_EQ(assigned.size(), (world.size() - parity + 1) / 2);
}

TEST(CommunicationDomainTest, RepeatedCreateReleaseIsStable) {
    // owned 句柄在作用域结束即 free；反复建销不应泄漏或崩溃（RAII 冒烟测试）。
    for (int istep = 0; istep < 64; ++istep) {
        const adm::CommunicationDomain cd = adm::duplicate_comm(adm::CommunicationDomain{});
        EXPECT_GE(cd.size(), 1);
    }
}

} // namespace
