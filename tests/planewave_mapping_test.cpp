#include <complex>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "abk/core/buffer.h"
#include "abk/parallel/fft_grid_rank_partition.h"
#include "abk/pw/planewave_parallel_mapping.h"

namespace {

// 造一份结构自洽的 T003：2 个 k、行宽 3、第二个 k 尾部 padding 一行。
abk::PlanewaveParallelMapping make_mapping() {
    abk::PlanewaveParallelMapping map;
    map.nk = 2;
    map.ngmax = 3;
    map.ng_per_k = {3, 2};
    const std::size_t row = map.nk * map.ngmax;
    map.g_miller_index.assign(row * 3, 0);
    map.g_index_glb.assign(row, 0);
    map.g_index_fft.assign(row, 0);
    map.g_index_grid.assign(row, 0);
    for (std::size_t ik = 0; ik < map.nk; ++ik) {
        for (std::size_t ig = 0; ig < map.ng_per_k[ik]; ++ig) {
            const std::size_t at = abk::pw_row_offset(map, ik) + ig;
            map.g_miller_index[at * 3 + 0] = static_cast<std::int32_t>(ig);
            map.g_miller_index[at * 3 + 1] = 0;
            map.g_miller_index[at * 3 + 2] = static_cast<std::int32_t>(ik);
            map.g_index_glb[at] = static_cast<std::int32_t>(at);
            map.g_index_fft[at] = static_cast<std::int32_t>(ig * 4 + ik);
            map.g_index_grid[at] = static_cast<std::int32_t>(at * 2);
        }
    }
    return map;
}

TEST(PlanewaveParallelMappingTest, RowOffsetIsKMajor) {
    const abk::PlanewaveParallelMapping map = make_mapping();
    EXPECT_EQ(abk::pw_row_offset(map, 0), 0U);
    EXPECT_EQ(abk::pw_row_offset(map, 1), 3U);
}

TEST(PlanewaveParallelMappingTest, StoresPerKListsAndMappings) {
    const abk::PlanewaveParallelMapping map = make_mapping();
    ASSERT_TRUE(abk::is_mapping_valid(map));

    EXPECT_EQ(map.ng_per_k[1], 2U);
    const std::size_t at = abk::pw_row_offset(map, 1) + 1;
    EXPECT_EQ(map.g_miller_index[at * 3 + 2], 1); // iz 编码了 ik，仅测试自洽性
    EXPECT_EQ(map.g_index_fft[at], 5);
    EXPECT_EQ(map.g_index_grid[at], 8);
}

TEST(PlanewaveParallelMappingTest, EmptyMappingIsValid) {
    const abk::PlanewaveParallelMapping map;
    EXPECT_TRUE(abk::is_mapping_valid(map));
}

TEST(PlanewaveParallelMappingTest, RejectsInconsistentTables) {
    {
        abk::PlanewaveParallelMapping map = make_mapping();
        map.ng_per_k.pop_back();
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = make_mapping();
        map.ng_per_k[0] = map.ngmax + 1; // 计数超出行宽
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = make_mapping();
        map.g_index_grid.pop_back(); // 表长不符
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = make_mapping();
        map.g_miller_index.pop_back(); // 三元组表长不符
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
}

TEST(PlanewaveParallelMappingTest, FitsPartitionLocalPlanewaves) {
    const abk::PlanewaveParallelMapping map = make_mapping();
    const std::vector<std::size_t> stick_len = {2, 1, 3}; // 本地平面波数 6
    const abk::FftGridRankPartition part = abk::build_fft_partition_balanced(stick_len, 4, 2, 0);
    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_TRUE(abk::mapping_fits_partition(map, part));

    // 划分给本 rank 的平面波数小于行宽 → 映射装不下。
    abk::FftGridRankPartition squeezed = part;
    squeezed.ng_local = map.ngmax - 1;
    squeezed.ng_per_rank[squeezed.irank] = squeezed.ng_local;
    EXPECT_FALSE(abk::mapping_fits_partition(map, squeezed));
}

TEST(PlanewaveParallelMappingTest, EmptySingleKMappingIsValid) {
    abk::PlanewaveParallelMapping map;
    map.nk = 1;
    map.ngmax = 0;
    map.ng_per_k = {0};
    EXPECT_TRUE(abk::is_mapping_valid(map));

    const std::vector<std::size_t> stick_len = {2, 1, 3};
    const abk::FftGridRankPartition part = abk::build_fft_partition_balanced(stick_len, 4, 2, 0);
    ASSERT_TRUE(abk::is_fft_partition_valid(part));
    EXPECT_GT(part.ng_local, 0U);
    EXPECT_TRUE(abk::mapping_fits_partition(map, part));

    const std::size_t nb = 2;
    abk::Buffer<std::complex<double>> empty_coefficients;
    EXPECT_TRUE(abk::buffer_covers_wfc(empty_coefficients, map, nb, 1));
}

TEST(PlanewaveParallelMappingTest, MultiKAllEmptyIsValid) {
    abk::PlanewaveParallelMapping map;
    map.nk = 3;
    map.ngmax = 0;
    map.ng_per_k = {0, 0, 0};
    EXPECT_TRUE(abk::is_mapping_valid(map));
}

TEST(PlanewaveParallelMappingTest, RejectsPollutedEmptyRows) {
    const auto empty_single_k = []() {
        abk::PlanewaveParallelMapping map;
        map.nk = 1;
        map.ngmax = 0;
        map.ng_per_k = {0};
        return map;
    };
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.ng_per_k.clear();
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.ng_per_k.push_back(0);
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.ng_per_k[0] = 1;
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.g_miller_index.assign(3, 0);
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.g_index_glb.assign(1, 0);
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.g_index_fft.assign(1, 0);
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map = empty_single_k();
        map.g_index_grid.assign(1, 0);
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        // nk==0 的严格空映射语义不变：非零行宽或非空计数表仍非法。
        abk::PlanewaveParallelMapping map;
        map.ngmax = 1;
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
    {
        abk::PlanewaveParallelMapping map;
        map.ng_per_k = {0};
        EXPECT_FALSE(abk::is_mapping_valid(map));
    }
}

TEST(PlanewaveParallelMappingTest, BufferCoversCoefficientLayout) {
    const abk::PlanewaveParallelMapping map = make_mapping();
    const std::size_t nb = 2;
    const std::size_t npol = 1;

    abk::Buffer<std::complex<double>> exact(map.nk * nb * npol * map.ngmax);
    EXPECT_TRUE(abk::buffer_covers_wfc(exact, map, nb, npol));

    abk::Buffer<std::complex<double>> narrow_buf(map.nk * nb * npol * map.ngmax - 1);
    EXPECT_FALSE(abk::buffer_covers_wfc(narrow_buf, map, nb, npol));

    // 自旋分量把行宽乘进去（wave-0/01：Nbasis = Ngmax*npol）。
    abk::Buffer<std::complex<double>> polarised(map.nk * nb * 2 * map.ngmax);
    EXPECT_TRUE(abk::buffer_covers_wfc(polarised, map, nb, 2));
    EXPECT_FALSE(abk::buffer_covers_wfc(exact, map, nb, 2));
}

} // namespace
