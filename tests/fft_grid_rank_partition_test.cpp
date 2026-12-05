#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <numeric>
#include <vector>

#include "abk/parallel/fft_grid_rank_partition.h"

namespace {

std::size_t total(const std::vector<std::size_t>& values) {
    return std::accumulate(values.begin(), values.end(), std::size_t{0});
}

TEST(FftGridRankPartitionTest, SplitsZSlabsContiguously) {
    // nz=5、nrank=2 → 前 1 个 rank 多一层（wave-0/01 §5.1 slab 规则）。
    const std::vector<std::size_t> stick_len = {5, 3, 3, 1, 1};
    const abk::FftGridRankPartition part = abk::build_fft_partition_balanced(stick_len, 5, 2, 0);

    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_EQ(part.nplane_per_rank[0], 3U);
    EXPECT_EQ(part.nplane_per_rank[1], 2U);
    EXPECT_EQ(part.plane_start[0], 0U);
    EXPECT_EQ(part.plane_start[1], 3U);
    EXPECT_EQ(part.nplane_local, 3U);
}

TEST(FftGridRankPartitionTest, BalancedBuilderFillsCountsAndLoad) {
    const std::vector<std::size_t> stick_len = {5, 3, 3, 1, 1};
    const abk::FftGridRankPartition part = abk::build_fft_partition_balanced(stick_len, 4, 2, 0);

    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_EQ(part.ns_total, stick_len.size());
    EXPECT_EQ(total(part.ns_per_rank), part.ns_total);
    EXPECT_EQ(total(part.ng_per_rank), total(stick_len));
    EXPECT_EQ(part.ng_local, part.ng_per_rank[part.irank]);
    EXPECT_EQ(part.ns_local, part.ns_per_rank[part.irank]);

    // 负载感知：两 rank 平面波数差不超过最大 stick 长度（贪心的已知上界）。
    const std::size_t heavier = std::max(part.ng_per_rank[0], part.ng_per_rank[1]);
    const std::size_t lighter = std::min(part.ng_per_rank[0], part.ng_per_rank[1]);
    EXPECT_LE(heavier - lighter, *std::max_element(stick_len.begin(), stick_len.end()));

    // 每根 stick 至少一个平面波，且 owner 落在合法值域。
    for (const std::int32_t owner : part.stick_owner) {
        EXPECT_GE(owner, 0);
        EXPECT_LT(owner, static_cast<std::int32_t>(part.nrank));
    }
}

TEST(FftGridRankPartitionTest, ContiguousBuilderSplitsStickRangesInOrder) {
    const std::vector<std::size_t> stick_len = {5, 3, 3, 1, 1};
    const abk::FftGridRankPartition part = abk::build_fft_partition_contiguous(stick_len, 4, 2, 0);

    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_EQ(part.ns_per_rank[0], 3U); // 只均衡 stick 数：5/2 → 3 + 2
    EXPECT_EQ(part.ns_per_rank[1], 2U);
    const std::vector<std::int32_t> expected = {0, 0, 0, 1, 1};
    EXPECT_EQ(part.stick_owner, expected);
}

TEST(FftGridRankPartitionTest, AlltoallvCountsMatchTransposeFormula) {
    const std::vector<std::size_t> stick_len = {4, 2, 2, 1};
    const std::size_t ngrid_z = 6;
    const std::size_t nrank = 2;
    for (std::size_t irank = 0; irank < nrank; ++irank) {
        const abk::FftGridRankPartition part =
            abk::build_fft_partition_balanced(stick_len, ngrid_z, nrank, irank);
        ASSERT_TRUE(abk::is_fft_partition_valid(part)) << "irank=" << irank;

        // 我发 ns_local × 对方 z 层数；我收对方 stick 数 × 我的 z 层数。
        EXPECT_EQ(total(part.send_count), part.ns_local * ngrid_z);
        EXPECT_EQ(total(part.recv_count), part.ns_total * part.nplane_local);
        EXPECT_EQ(total(part.send_count), part.send_start[nrank - 1] + part.send_count[nrank - 1]);
        EXPECT_EQ(total(part.recv_count), part.recv_start[nrank - 1] + part.recv_count[nrank - 1]);
        for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
            EXPECT_EQ(part.send_count[jrank], part.ns_local * part.nplane_per_rank[jrank]);
            EXPECT_EQ(part.recv_count[jrank], part.ns_per_rank[jrank] * part.nplane_local);
        }
    }
}

TEST(FftGridRankPartitionTest, SingleRankIsPureSerial) {
    const std::vector<std::size_t> stick_len = {3, 2, 2};
    const abk::FftGridRankPartition part = abk::build_fft_partition_balanced(stick_len, 5, 1, 0);

    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_EQ(part.nplane_local, 5U);
    EXPECT_EQ(part.ns_local, 3U);
    EXPECT_EQ(part.ng_local, 7U);
    EXPECT_EQ(part.send_count[0], 15U); // 全部 stick × 全部 z 层
    EXPECT_EQ(part.recv_count[0], 15U);
    EXPECT_EQ(part.send_start[0], 0U);
}

TEST(FftGridRankPartitionTest, HandlesEmptyStickSet) {
    const std::vector<std::size_t> stick_len;
    const abk::FftGridRankPartition part = abk::build_fft_partition_balanced(stick_len, 4, 2, 1);

    EXPECT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_EQ(part.ns_total, 0U);
    EXPECT_EQ(part.nrank, 2U);
    EXPECT_EQ(part.irank, 1U);
    EXPECT_EQ(part.send_count[1], 0U);
    EXPECT_EQ(part.recv_count[1], 0U);
    EXPECT_EQ(part.nplane_local, 2U); // z-slab 与本 rank 是否有 stick 无关
}

TEST(FftGridRankPartitionTest, InheritBuilderKeepsSmoothOwners) {
    const std::vector<std::size_t> smooth_len = {5, 3, 3, 1, 1};
    const abk::FftGridRankPartition smooth = abk::build_fft_partition_balanced(smooth_len, 4, 2, 0);
    ASSERT_TRUE(abk::is_fft_partition_valid(smooth));

    // 密集网格更多 stick：前 5 根继承光滑网格对应 stick，后 2 根是新增（-1）。
    const std::vector<std::size_t> dense_len = {9, 5, 5, 3, 3, 2, 1};
    const std::vector<std::int32_t> parent = {0, 1, 2, 3, 4, -1, -1};
    const abk::FftGridRankPartition dense =
        abk::build_fft_partition_inherit(dense_len, parent, smooth, 4, 2, 0);

    ASSERT_TRUE(abk::is_fft_partition_valid(dense));
    EXPECT_EQ(dense.ns_total, dense_len.size());
    for (std::size_t istick = 0; istick < parent.size(); ++istick) {
        if (parent[istick] >= 0) {
            // 继承保证两套网格映射对齐（光滑 stick 的 owner 不变）。
            EXPECT_EQ(dense.stick_owner[istick],
                      smooth.stick_owner[static_cast<std::size_t>(parent[istick])]);
        }
    }
    EXPECT_EQ(total(dense.ns_per_rank), dense.ns_total);
    EXPECT_EQ(total(dense.ng_per_rank), total(dense_len));
}

TEST(FftGridRankPartitionTest, DetectsInconsistentPartition) {
    const std::vector<std::size_t> stick_len = {5, 3, 3, 1, 1};
    const abk::FftGridRankPartition intact = abk::build_fft_partition_balanced(stick_len, 4, 2, 0);
    ASSERT_TRUE(abk::is_fft_partition_valid(intact));

    { // 本地标量与 per-rank 表矛盾
        abk::FftGridRankPartition bad = intact;
        bad.ns_local += 1;
        EXPECT_FALSE(abk::is_fft_partition_valid(bad));
    }
    { // owner 越界
        abk::FftGridRankPartition bad = intact;
        bad.stick_owner[0] = 7;
        EXPECT_FALSE(abk::is_fft_partition_valid(bad));
    }
    { // 前缀和被破坏
        abk::FftGridRankPartition bad = intact;
        bad.send_start[1] += 1;
        EXPECT_FALSE(abk::is_fft_partition_valid(bad));
    }
    { // 表宽不符
        abk::FftGridRankPartition bad = intact;
        bad.recv_count.pop_back();
        EXPECT_FALSE(abk::is_fft_partition_valid(bad));
    }
    { // irank 视角越界
        abk::FftGridRankPartition bad = intact;
        bad.irank = 5;
        EXPECT_FALSE(abk::is_fft_partition_valid(bad));
    }
}

} // namespace
