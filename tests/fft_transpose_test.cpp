#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "adm/core/buffer.h"
#include "adm/fft/fft_transpose.h"
#include "adm/parallel/comm_ops.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

namespace {

using Complex = std::complex<double>;

// --- 合成球：球内棒集合 -------------------------------------------------------------
// 全局棒号 = column_x*ngrid_y + column_y（与 Python 参考 wave-2/22
// 同一约定），只收球内棒、按全局棒号升序。
struct StickColumns {
    std::vector<std::int32_t> columns; // [2*istick] = column_x, [2*istick+1] = column_y
    std::vector<std::size_t> length; // [istick] = 该棒球内 iplane 数（只影响负载均衡）
};

struct Layout {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    StickColumns sticks;
};

StickColumns make_stick_columns(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    StickColumns sticks;
    const auto center_x = static_cast<std::int32_t>(ngrid_x / 2);
    const auto center_y = static_cast<std::int32_t>(ngrid_y / 2);
    for (std::int32_t column_x = 0; column_x < static_cast<std::int32_t>(ngrid_x); ++column_x) {
        for (std::int32_t column_y = 0; column_y < static_cast<std::int32_t>(ngrid_y); ++column_y) {
            const std::int32_t radius =
                std::abs(column_x - center_x) + std::abs(column_y - center_y);
            if (radius > 2) {
                continue; // 球外整列：不参与变换
            }
            sticks.columns.push_back(column_x);
            sticks.columns.push_back(column_y);
            sticks.length.push_back(ngrid_z - static_cast<std::size_t>(radius));
        }
    }
    return sticks;
}

Layout make_layout(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z) {
    Layout layout;
    layout.ngrid_x = ngrid_x;
    layout.ngrid_y = ngrid_y;
    layout.ngrid_z = ngrid_z;
    layout.sticks = make_stick_columns(ngrid_x, ngrid_y, ngrid_z);
    return layout;
}

std::size_t column_offset(const Layout& layout, std::size_t istick) {
    const auto column_x = static_cast<std::size_t>(layout.sticks.columns[istick * 2]);
    const auto column_y = static_cast<std::size_t>(layout.sticks.columns[istick * 2 + 1]);
    return column_y * layout.ngrid_x + column_x;
}

std::size_t plane_size(const Layout& layout) {
    return layout.ngrid_x * layout.ngrid_y;
}

// T005 划分：各 rank 独立算同一份全局表（与 Python 参考的贪心一致）。
adm::FftGridRankPartition make_partition(const Layout& layout, const adm::CommunicationDomain& cd) {
    return adm::build_fft_partition_balanced(layout.sticks.length, layout.ngrid_z,
                                             static_cast<std::size_t>(cd.size()),
                                             static_cast<std::size_t>(cd.rank()));
}

std::size_t total_of(const std::vector<std::size_t>& counts) {
    std::size_t total = 0;
    for (const std::size_t count : counts) {
        total += count;
    }
    return total;
}

std::size_t scratch_count(const adm::FftGridRankPartition& part, std::size_t ngrid_z) {
    // 两方向的发送/接收总长互为交换，取大者即可两个方向复用同一对 scratch。
    return std::max(part.ns_total * part.nplane_local, part.ns_local * ngrid_z);
}

// ADR-0079 D3：布局校验工作区（caller-owned）。测试侧本地临时；生产热路径由 context /
// box_fft 的 per-slot / per-worker 槽持有。
struct ValidateScratch {
    ValidateScratch(const adm::FftGridRankPartition& part, const Layout& layout)
        : taken(layout.ngrid_x * layout.ngrid_y, 0), locals(part.ns_local, 0U),
          counts(part.nrank, 0U) {}
    std::vector<char> taken;
    std::vector<std::size_t> locals;
    std::vector<std::size_t> counts;
};

bool partition_valid(const adm::FftGridRankPartition& part) {
    std::vector<std::size_t> ns_counted(part.nrank, 0U);
    return adm::is_fft_partition_valid(part, ns_counted);
}

bool layout_valid(const adm::PlanewaveParallelMapping& map, const Layout& layout,
                  const adm::FftGridRankPartition& part, std::span<const std::int32_t> columns) {
    ValidateScratch scratch(part, layout);
    return adm::is_transpose_layout_valid(map, part, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                          columns, scratch.taken, scratch.locals, scratch.counts);
}

// 与 rank 无关的全局数据模式：球内列 (column) 的全局平面 iplane 处取 (column*1000 + iplane, 0)。
// 各 rank 只填自己有 z 平面的那一层，故转置后每个 rank 都能独立核对收到的远端数据。
Complex global_value(std::size_t column, std::size_t iplane) {
    return Complex(static_cast<double>(column * 1000 + iplane), 0.0);
}

void fill_slab_pattern(std::span<Complex> slab, const Layout& layout,
                       const adm::FftGridRankPartition& part) {
    const std::size_t npt_plane = plane_size(layout);
    std::fill(slab.begin(), slab.end(), Complex(-777.0, -777.0)); // 球外列的哨兵：必须被丢弃
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        const std::size_t column = column_offset(layout, istick);
        for (std::size_t kplane = 0; kplane < part.nplane_local; ++kplane) {
            slab[column + kplane * npt_plane] =
                global_value(column, part.plane_start[part.irank] + kplane);
        }
    }
}

// 简单确定性伪随机（测试只需可复现，不要求统计性质）。
double pseudo_random(std::size_t seed) {
    std::size_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    state ^= state >> 33;
    state *= 0xff51afd7ed558ccdULL;
    state ^= state >> 33;
    return static_cast<double>(state % 2000001ULL) / 1000000.0 - 1.0;
}

void fill_slab_random(std::span<Complex> slab, std::size_t seed_base) {
    for (std::size_t index = 0; index < slab.size(); ++index) {
        slab[index] =
            Complex(pseudo_random(seed_base + 2 * index), pseudo_random(seed_base + 2 * index + 1));
    }
}

void fill_stick_random(std::span<Complex> stick, std::size_t seed_base) {
    fill_slab_random(stick, seed_base);
}

// 逐元素最大绝对差（"逐位"判据：转置是纯重排，期望恰好 0）。
double worst_difference(std::span<const Complex> lhs, std::span<const Complex> rhs) {
    if (lhs.size() != rhs.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double worst = 0.0;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        worst = std::max(worst, std::abs(lhs[index] - rhs[index]));
    }
    return worst;
}

// 球内列掩码（slab 一个 z 平面内的列偏移集合）。
std::set<std::size_t> inside_columns(const Layout& layout) {
    std::set<std::size_t> inside;
    for (std::size_t istick = 0; istick < layout.sticks.length.size(); ++istick) {
        inside.insert(column_offset(layout, istick));
    }
    return inside;
}

// 空的 T003 映射：转置与 k 无关，校验函数接受空映射（不伪造 k 过滤）。
adm::PlanewaveParallelMapping empty_mapping() {
    return adm::PlanewaveParallelMapping{};
}

// --- 覆盖性：Σnplane = nz，且各 rank 的球内棒是球内棒集合的一个划分（无重无漏） -------
TEST(FftTransposeTest, PartitionCoversGridAndSticks) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));

    std::size_t nplane_sum = 0;
    const std::size_t nplane_one = part.nplane_local;
    adm::allreduce(cd, &nplane_one, &nplane_sum, 1);
    EXPECT_EQ(nplane_sum, layout.ngrid_z) << "Σ nplane 必须等于 nz（z-slab 连续切段无缺口）";

    std::size_t ng_sum = 0;
    const std::size_t ng_one = part.ng_local;
    adm::allreduce(cd, &ng_one, &ng_sum, 1);
    EXPECT_EQ(ng_sum, total_of(layout.sticks.length)) << "Σ ng 必须等于球内平面波总数";

    // 各 rank 的本地棒（(column_x,column_y) 对）收集到 root，核对并集 == 球内棒集合。
    std::vector<std::int32_t> owned;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] == static_cast<std::int32_t>(part.irank)) {
            owned.push_back(layout.sticks.columns[istick * 2]);
            owned.push_back(layout.sticks.columns[istick * 2 + 1]);
        }
    }
    EXPECT_EQ(owned.size(), part.ns_local * adm::STICK_COLUMN_STRIDE);

    const std::size_t nrank = part.nrank;
    std::vector<std::size_t> counts(nrank, 0);
    const std::size_t owned_count = owned.size();
    adm::allgather(cd, &owned_count, 1, counts.data());
    // ADR-0079 P3：gatherv 计数/位移为 int 表（从 allgather 的 size_t 表转出）。
    std::vector<std::int32_t> counts_int(nrank, 0);
    std::vector<std::int32_t> starts_int(nrank, 0);
    std::size_t total_owned = 0;
    for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
        counts_int[jrank] = static_cast<std::int32_t>(counts[jrank]);
        starts_int[jrank] = static_cast<std::int32_t>(total_owned);
        total_owned += counts[jrank];
    }
    std::vector<std::int32_t> gathered(total_of(counts), 0);
    std::int32_t spare = 0;
    const std::int32_t* send_begin = owned.empty() ? &spare : owned.data();
    std::int32_t* recv_begin = gathered.empty() ? &spare : gathered.data();
    adm::gatherv(cd, send_begin, owned.size(), recv_begin, counts_int.data(), starts_int.data(), 0);

    int verdict = 0;
    if (cd.rank() == 0) {
        std::set<std::pair<std::int32_t, std::int32_t>> merged;
        bool well_formed = gathered.size() % adm::STICK_COLUMN_STRIDE == 0;
        for (std::size_t offset = 0; well_formed && offset < gathered.size();
             offset += adm::STICK_COLUMN_STRIDE) {
            const auto column = std::make_pair(gathered[offset], gathered[offset + 1]);
            well_formed = merged.insert(column).second; // 重复列即失败
        }
        std::set<std::pair<std::int32_t, std::int32_t>> expect;
        for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
            expect.insert(
                {layout.sticks.columns[istick * 2], layout.sticks.columns[istick * 2 + 1]});
        }
        verdict = (well_formed && merged == expect) ? 1 : 0;
        EXPECT_TRUE(well_formed) << "同一根棒只能归一个 rank（无重）";
        EXPECT_EQ(merged.size(), expect.size()) << "球内棒必须全部分出去（无漏）";
    }
    adm::bcast(cd, &verdict, 1, 0);
    EXPECT_EQ(verdict, 1) << "各 rank 的球内棒并集必须等于球内棒集合（无重无漏）";
}

// --- 计数方向：两方向互为交换（wave-0/01 §5.2） --------------------------------------
TEST(FftTransposeTest, CountsSwapBetweenDirections) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));

    for (std::size_t jrank = 0; jrank < part.nrank; ++jrank) {
        // stick→slab（T005 原向）：我发我的棒 × 对方平面；我收对方棒 × 我的平面。
        EXPECT_EQ(part.send_count[jrank], part.ns_local * part.nplane_per_rank[jrank]);
        EXPECT_EQ(part.recv_count[jrank], part.ns_per_rank[jrank] * part.nplane_local);
        // slab→stick（换向读同一对表）：我发对方的棒 × 我的平面；我收我的棒 × 对方平面。
        EXPECT_EQ(part.recv_count[jrank], part.ns_per_rank[jrank] * part.nplane_local);
        EXPECT_EQ(part.send_count[jrank], part.ns_local * part.nplane_per_rank[jrank]);
    }
    // 通信量精确是 Σns·nz（只传球内棒），不是网格点数 npt。
    EXPECT_EQ(total_of(part.send_count), part.ns_local * layout.ngrid_z);
    EXPECT_EQ(total_of(part.recv_count), part.ns_total * part.nplane_local);

    const std::size_t scratch = scratch_count(part, layout.ngrid_z);
    EXPECT_GE(scratch, total_of(part.send_count));
    EXPECT_GE(scratch, total_of(part.recv_count));
}

// --- 全局模式：球内数据正确落到（本 rank 的）棒上 + 反向回到 slab 列 ------------------
TEST(FftTransposeTest, GlobalPatternMovesIntoSticksAndBack) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    const adm::PlanewaveParallelMapping map = empty_mapping();

    const std::size_t npt_plane = plane_size(layout);
    adm::Buffer<Complex> slab_buf(part.nplane_local * npt_plane);
    adm::Buffer<Complex> stick_buf(part.ns_local * layout.ngrid_z);
    adm::Buffer<Complex> send_buf(scratch_count(part, layout.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, layout.ngrid_z));
    ValidateScratch scratch(part, layout);

    fill_slab_pattern(std::span<Complex>(slab_buf.data(), slab_buf.size()), layout, part);
    adm::transpose_slab_to_stick(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(stick_buf.data(), stick_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);

    // 本 rank 第 row 根棒（全局升序）必须在其整条 z 上拿到该列的全局模式值。
    std::size_t row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        const std::size_t column = column_offset(layout, istick);
        for (std::size_t iplane = 0; iplane < layout.ngrid_z; ++iplane) {
            EXPECT_EQ(stick_buf.data()[row * layout.ngrid_z + iplane], global_value(column, iplane))
                << "row=" << row << " iplane=" << iplane << " (列偏移 " << column << ")";
        }
        row += 1;
    }
    EXPECT_EQ(row, part.ns_local);

    // 反向：把同一模式灌进棒，转置回 slab 后球内列必须逐一复原、球外列必须恰好为 0。
    adm::transpose_stick_to_slab(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(stick_buf.data(), stick_buf.size()),
                                 std::span<Complex>(slab_buf.data(), slab_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);
    const std::set<std::size_t> inside = inside_columns(layout);
    for (std::size_t kplane = 0; kplane < part.nplane_local; ++kplane) {
        const std::size_t iplane = part.plane_start[part.irank] + kplane;
        for (std::size_t column = 0; column < npt_plane; ++column) {
            const Complex value = slab_buf.data()[column + kplane * npt_plane];
            if (inside.count(column) != 0) {
                EXPECT_EQ(value, global_value(column, iplane))
                    << "iplane=" << iplane << " 列偏移 " << column << " 未复原";
            } else {
                EXPECT_EQ(value, Complex(0.0, 0.0))
                    << "球外列必须回填 0（列偏移 " << column << "）";
            }
        }
    }
}

// --- round-trip：纯重排，必须逐位（差 0） -------------------------------------------
TEST(FftTransposeTest, RoundTripKeepsSlabInsideColumns) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    const adm::PlanewaveParallelMapping map = empty_mapping();

    const std::size_t npt_plane = plane_size(layout);
    const std::size_t npt_local = part.nplane_local * npt_plane;
    adm::Buffer<Complex> slab_buf(npt_local);
    adm::Buffer<Complex> back_buf(npt_local);
    adm::Buffer<Complex> stick_buf(part.ns_local * layout.ngrid_z);
    adm::Buffer<Complex> send_buf(scratch_count(part, layout.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, layout.ngrid_z));
    ValidateScratch scratch(part, layout);

    // 球外列也灌数据：转置必须把它们丢掉（球外系数按基组约定恒 0）。
    fill_slab_random(std::span<Complex>(slab_buf.data(), slab_buf.size()), 17);
    adm::transpose_slab_to_stick(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(stick_buf.data(), stick_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);
    adm::transpose_stick_to_slab(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(stick_buf.data(), stick_buf.size()),
                                 std::span<Complex>(back_buf.data(), back_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);

    const std::set<std::size_t> inside = inside_columns(layout);
    double worst = 0.0;
    std::size_t compared = 0;
    for (std::size_t kplane = 0; kplane < part.nplane_local; ++kplane) {
        for (std::size_t column = 0; column < npt_plane; ++column) {
            const std::size_t position = column + kplane * npt_plane;
            if (inside.count(column) != 0) {
                EXPECT_EQ(back_buf.data()[position], slab_buf.data()[position]);
                worst = std::max(worst,
                                 std::abs(back_buf.data()[position] - slab_buf.data()[position]));
                compared += 1;
            } else {
                EXPECT_EQ(back_buf.data()[position], Complex(0.0, 0.0));
            }
        }
    }
    EXPECT_GT(compared, 0U);
    EXPECT_EQ(worst, 0.0) << "转置是纯重排：球内列 round-trip 最大差必须为 0（实测 " << worst
                          << "）";
}

TEST(FftTransposeTest, RoundTripKeepsStickValues) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    const adm::PlanewaveParallelMapping map = empty_mapping();

    const std::size_t stick_size = part.ns_local * layout.ngrid_z;
    adm::Buffer<Complex> stick_buf(stick_size);
    adm::Buffer<Complex> back_buf(stick_size);
    adm::Buffer<Complex> slab_buf(part.nplane_local * plane_size(layout));
    adm::Buffer<Complex> send_buf(scratch_count(part, layout.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, layout.ngrid_z));
    ValidateScratch scratch(part, layout);

    fill_stick_random(std::span<Complex>(stick_buf.data(), stick_buf.size()), 31);
    adm::transpose_stick_to_slab(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(stick_buf.data(), stick_buf.size()),
                                 std::span<Complex>(slab_buf.data(), slab_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);
    adm::transpose_slab_to_stick(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(back_buf.data(), back_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);

    const double worst =
        worst_difference(std::span<const Complex>(stick_buf.data(), stick_buf.size()),
                         std::span<const Complex>(back_buf.data(), back_buf.size()));
    EXPECT_EQ(worst, 0.0) << "stick→slab→stick round-trip 最大差必须为 0（实测 " << worst << "）";
    for (std::size_t index = 0; index < stick_size; ++index) {
        ASSERT_EQ(back_buf.data()[index], stick_buf.data()[index]) << "index=" << index;
    }
}

// --- 退化守护：零棒 rank 也必须进集合操作（否则死锁） --------------------------------
TEST(FftTransposeTest, ZeroStickRankStaysInCollective) {
    const adm::CommunicationDomain cd;
    if (cd.size() <= 2) {
        GTEST_SKIP() << "至少 3 个 rank 才可能有人一根球内棒都分不到（当前 " << cd.size() << "）";
    }
    // 只有两根球内棒：rank 2 及以上必然 ns_local == 0，仍必须无条件进 alltoallv。
    const Layout layout = make_layout(3, 3, 4);
    Layout sparse;
    sparse.ngrid_x = layout.ngrid_x;
    sparse.ngrid_y = layout.ngrid_y;
    sparse.ngrid_z = layout.ngrid_z;
    sparse.sticks.columns = {0, 2, 1, 1}; // 两根球内棒
    sparse.sticks.length = {2, 3};
    const adm::FftGridRankPartition part = make_partition(sparse, cd);
    ASSERT_TRUE(partition_valid(part));
    ASSERT_LT(part.ns_total, part.nrank) << "本用例要求棒数少于 rank 数";

    const adm::PlanewaveParallelMapping map = empty_mapping();
    const std::size_t npt_plane = plane_size(sparse);
    adm::Buffer<Complex> slab_buf(part.nplane_local * npt_plane);
    adm::Buffer<Complex> stick_buf(part.ns_local * sparse.ngrid_z);
    adm::Buffer<Complex> send_buf(scratch_count(part, sparse.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, sparse.ngrid_z));
    ValidateScratch scratch(part, sparse);

    fill_slab_pattern(std::span<Complex>(slab_buf.data(), slab_buf.size()), sparse, part);
    adm::transpose_slab_to_stick(cd, part, map, sparse.ngrid_x, sparse.ngrid_y, sparse.ngrid_z,
                                 sparse.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(stick_buf.data(), stick_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);
    adm::transpose_stick_to_slab(cd, part, map, sparse.ngrid_x, sparse.ngrid_y, sparse.ngrid_z,
                                 sparse.sticks.columns,
                                 std::span<const Complex>(stick_buf.data(), stick_buf.size()),
                                 std::span<Complex>(slab_buf.data(), slab_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);

    // 零棒 rank 上这两个调用本身就不会有数据可动；能走到这里即证明没有死锁。
    // 有棒的 rank 再核对数据确实往返正确。
    std::size_t row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        row += 1;
    }
    EXPECT_EQ(row, part.ns_local);
    if (part.ns_local > 0) {
        const std::set<std::size_t> inside = inside_columns(sparse);
        for (std::size_t column : inside) {
            for (std::size_t kplane = 0; kplane < part.nplane_local; ++kplane) {
                const std::size_t iplane = part.plane_start[part.irank] + kplane;
                EXPECT_EQ(slab_buf.data()[column + kplane * npt_plane],
                          global_value(column, iplane));
            }
        }
    }
}

// --- P == 1：平凡分支，等价于纯本地重排（无 MPI 调用路径） ---------------------------
TEST(FftTransposeTest, SingleRankIsPureLocalReorder) {
    const adm::CommunicationDomain cd;
    if (cd.size() != 1) {
        GTEST_SKIP() << "只验单 rank（当前 " << cd.size() << "）";
    }
    const Layout layout = make_layout(5, 4, 6);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    const adm::PlanewaveParallelMapping map = empty_mapping();

    const std::size_t npt_plane = plane_size(layout);
    // 单 rank 时 slab 覆盖整个网格、stick 覆盖全部球内棒。
    ASSERT_EQ(part.nplane_local, layout.ngrid_z);
    ASSERT_EQ(part.ns_local, part.ns_total);

    adm::Buffer<Complex> slab_buf(part.nplane_local * npt_plane);
    adm::Buffer<Complex> stick_buf(part.ns_local * layout.ngrid_z);
    adm::Buffer<Complex> send_buf(scratch_count(part, layout.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, layout.ngrid_z));
    ValidateScratch scratch(part, layout);

    fill_slab_random(std::span<Complex>(slab_buf.data(), slab_buf.size()), 53);
    adm::transpose_slab_to_stick(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(stick_buf.data(), stick_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);

    // 期望值：直接按 [local_row][iplane] 手工重排（无任何通信语义）。
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        const std::size_t column = column_offset(layout, istick);
        for (std::size_t iplane = 0; iplane < layout.ngrid_z; ++iplane) {
            ASSERT_EQ(stick_buf.data()[istick * layout.ngrid_z + iplane],
                      slab_buf.data()[column + iplane * npt_plane])
                << "istick=" << istick << " iplane=" << iplane;
        }
    }
}

// --- T003 与转置布局的一致性校验（正反用例） ---------------------------------------
adm::PlanewaveParallelMapping make_mapping(const Layout& layout,
                                           const adm::FftGridRankPartition& part) {
    // 只为校验器构造最小映射：一个 k、每根本地棒取一个球内 G（g_index_fft = 本地棒序*nz+iplane）。
    // 零棒 rank 上没有 k 行可放，按 T003 约定用空映射（nk==0, ngmax==0）。
    adm::PlanewaveParallelMapping map;
    if (part.ns_local == 0) {
        return map;
    }
    map.nk = 1;
    map.ngmax = part.ns_local;
    map.ng_per_k.assign(1, part.ns_local);
    map.g_index_fft.assign(part.ns_local, 0);
    map.g_index_grid.assign(part.ns_local, 0);
    map.g_index_glb.assign(part.ns_local, 0);
    map.g_miller_index.assign(part.ns_local * 3, 0);
    std::size_t row = 0;
    for (std::size_t istick = 0; istick < part.ns_total; ++istick) {
        if (part.stick_owner[istick] != static_cast<std::int32_t>(part.irank)) {
            continue;
        }
        const std::size_t column = column_offset(layout, istick);
        const std::size_t iplane = istick % layout.ngrid_z; // 本 rank 的棒序 → 任一球内平面
        map.g_index_fft[row] = static_cast<std::int32_t>(row * layout.ngrid_z + iplane);
        map.g_index_grid[row] = static_cast<std::int32_t>(column + iplane * plane_size(layout));
        row += 1;
    }
    return map;
}

TEST(FftTransposeTest, ValidatesLayoutConsistency) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);

    EXPECT_TRUE(layout_valid(map, layout, part, layout.sticks.columns));
    // 空映射合法：转置与 k 无关。
    EXPECT_TRUE(layout_valid(adm::PlanewaveParallelMapping{}, layout, part, layout.sticks.columns));

    { // 棒坐标表长度不符
        std::vector<std::int32_t> bad(layout.sticks.columns.begin(),
                                      layout.sticks.columns.end() - 1);
        EXPECT_FALSE(layout_valid(map, layout, part, bad));
    }
    { // 棒坐标越界
        std::vector<std::int32_t> bad = layout.sticks.columns;
        bad[0] = static_cast<std::int32_t>(layout.ngrid_x);
        EXPECT_FALSE(layout_valid(map, layout, part, bad));
    }
    { // 两根棒占同一列（重复）
        std::vector<std::int32_t> bad = layout.sticks.columns;
        bad[2] = bad[0];
        bad[3] = bad[1];
        EXPECT_FALSE(layout_valid(map, layout, part, bad));
    }
    if (layout.sticks.length.size() >= 2) { // 表序被打乱（不再按全局棒号升序）
        std::vector<std::int32_t> bad = layout.sticks.columns;
        std::swap(bad[0], bad[2]);
        std::swap(bad[1], bad[3]);
        EXPECT_FALSE(layout_valid(map, layout, part, bad));
    }
    if (part.ns_local > 0) { // T003 用了 z 最快序（与 slab x 最快混淆）→ 必须被抓到
        adm::PlanewaveParallelMapping bad = map;
        bad.g_index_grid[0] += 1;
        EXPECT_FALSE(layout_valid(bad, layout, part, layout.sticks.columns));
    }
}

// --- ADR-0079 D3 校验工作区契约 + D1 cursor 序号钉死 ---------------------------------
TEST(FftTransposeTest, RejectsShortScratchAndCursorDrift) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ValidateScratch scratch(part, layout);

    // 三张工作区各自不足 ⇒ 校验拒绝（不越界写、不分配）。
    std::vector<char> short_taken(plane_size(layout) - 1U, 0);
    EXPECT_FALSE(adm::is_transpose_layout_valid(map, part, layout.ngrid_x, layout.ngrid_y,
                                                layout.ngrid_z, layout.sticks.columns, short_taken,
                                                scratch.locals, scratch.counts));
    if (part.ns_local > 0) {
        std::vector<std::size_t> short_locals(part.ns_local - std::size_t{1}, std::size_t{0});
        EXPECT_FALSE(adm::is_transpose_layout_valid(map, part, layout.ngrid_x, layout.ngrid_y,
                                                    layout.ngrid_z, layout.sticks.columns,
                                                    scratch.taken, short_locals, scratch.counts));
    }
    std::vector<std::size_t> short_counts(part.nrank - std::size_t{1}, std::size_t{0});
    EXPECT_FALSE(adm::is_transpose_layout_valid(map, part, layout.ngrid_x, layout.ngrid_y,
                                                layout.ngrid_z, layout.sticks.columns,
                                                scratch.taken, scratch.locals, short_counts));

    // T005 per-stick cursor 与本地棒序不一致 ⇒ 校验拒绝（ADR-0079 D1 不变量热路径钉死）。
    if (part.ns_local > 0) {
        adm::FftGridRankPartition drifted = part;
        for (std::size_t istick = 0; istick < drifted.ns_total; ++istick) {
            if (drifted.stick_owner[istick] == static_cast<std::int32_t>(drifted.irank)) {
                drifted.stick_cursor[istick] += 1;
                break;
            }
        }
        EXPECT_FALSE(layout_valid(map, layout, drifted, layout.sticks.columns));
    }
}

// ADR-0079 D3 脏值契约：校验工作区跨调用复用 ⇒ 上一次调用留下的脏内容（含 taken 的 1 标记、
// 非零 counts、垃圾 locals）不得影响判定或转置结果（校验函数自清自写）。
TEST(FftTransposeTest, DirtyScratchDoesNotAffectValidationOrTranspose) {
    const adm::CommunicationDomain cd;
    const Layout layout = make_layout(6, 5, 7);
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    const adm::PlanewaveParallelMapping map = make_mapping(layout, part);
    ValidateScratch scratch(part, layout);
    std::fill(scratch.taken.begin(), scratch.taken.end(), char{1});
    std::fill(scratch.locals.begin(), scratch.locals.end(), std::size_t{0xDEADBEEFULL});
    std::fill(scratch.counts.begin(), scratch.counts.end(), std::size_t{0xDEADBEEFULL});
    EXPECT_TRUE(adm::is_transpose_layout_valid(map, part, layout.ngrid_x, layout.ngrid_y,
                                               layout.ngrid_z, layout.sticks.columns, scratch.taken,
                                               scratch.locals, scratch.counts));

    // 同一脏工作区复用进转置：结果与干净 scratch 的运行逐位一致。
    const adm::PlanewaveParallelMapping empty = empty_mapping();
    const std::size_t stick_size = part.ns_local * layout.ngrid_z;
    adm::Buffer<Complex> slab_buf(part.nplane_local * plane_size(layout));
    adm::Buffer<Complex> clean_stick(stick_size);
    adm::Buffer<Complex> dirty_stick(stick_size);
    adm::Buffer<Complex> send_buf(scratch_count(part, layout.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, layout.ngrid_z));
    fill_slab_random(std::span<Complex>(slab_buf.data(), slab_buf.size()), 71);
    ValidateScratch clean(part, layout);
    adm::transpose_slab_to_stick(cd, part, empty, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(clean_stick.data(), clean_stick.size()),
                                 send_buf, recv_buf, clean.taken, clean.locals, clean.counts);
    std::fill(scratch.taken.begin(), scratch.taken.end(), char{1});
    std::fill(scratch.locals.begin(), scratch.locals.end(), std::size_t{0xDEADBEEFULL});
    std::fill(scratch.counts.begin(), scratch.counts.end(), std::size_t{0xDEADBEEFULL});
    adm::transpose_slab_to_stick(cd, part, empty, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(dirty_stick.data(), dirty_stick.size()),
                                 send_buf, recv_buf, scratch.taken, scratch.locals, scratch.counts);
    for (std::size_t index = 0; index < stick_size; ++index) {
        EXPECT_EQ(dirty_stick.data()[index], clean_stick.data()[index]) << "index " << index;
    }
}

// --- 对 Python wave-2/22 转置逐位对照（golden 冻结历史参考；生成器已按 ADR-0061 隔离）---
struct GoldenRank {
    std::vector<Complex> slab_in;
    std::vector<Complex> stick_out;
    std::vector<Complex> stick_in;
    std::vector<Complex> slab_out;
};

struct Golden {
    std::size_t ngrid_x = 0;
    std::size_t ngrid_y = 0;
    std::size_t ngrid_z = 0;
    std::size_t nrank = 0;
    std::size_t ns_total = 0;
    std::vector<std::size_t> stick_len;
    std::vector<std::int32_t> stick_columns;
    std::vector<std::int32_t> owner;
    std::vector<std::size_t> nplane;
    std::vector<GoldenRank> ranks;
};

bool load_golden(const std::string& path, Golden& golden) {
    std::ifstream file(path);
    if (!file) {
        return false;
    }
    const std::vector<std::string> tokens{std::istream_iterator<std::string>(file),
                                          std::istream_iterator<std::string>()};
    std::size_t cursor = 0;
    auto read_token = [&tokens, &cursor]() { return tokens.at(cursor++); };
    auto read_size = [&read_token]() {
        return static_cast<std::size_t>(std::stoull(read_token()));
    };
    auto read_int = [&read_token]() { return static_cast<std::int32_t>(std::stol(read_token())); };
    auto read_complex = [&read_token](std::size_t count) {
        std::vector<Complex> values(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double real = std::strtod(read_token().c_str(), nullptr);
            const double imaginary = std::strtod(read_token().c_str(), nullptr);
            values[index] = Complex(real, imaginary);
        }
        return values;
    };
    GoldenRank* current = nullptr;
    try {
        while (cursor < tokens.size()) {
            const std::string key = read_token();
            if (key == "version" || key == "case") {
                read_token();
            } else if (key == "ngrid") {
                golden.ngrid_x = read_size();
                golden.ngrid_y = read_size();
                golden.ngrid_z = read_size();
            } else if (key == "nrank") {
                golden.nrank = read_size();
            } else if (key == "ns_total") {
                golden.ns_total = read_size();
            } else if (key == "stick_len") {
                for (std::size_t index = 0; index < golden.ns_total; ++index) {
                    golden.stick_len.push_back(read_size());
                }
            } else if (key == "stick_columns") {
                for (std::size_t index = 0; index < golden.ns_total * adm::STICK_COLUMN_STRIDE;
                     ++index) {
                    golden.stick_columns.push_back(read_int());
                }
            } else if (key == "owner") {
                for (std::size_t index = 0; index < golden.ns_total; ++index) {
                    golden.owner.push_back(read_int());
                }
            } else if (key == "nplane") {
                for (std::size_t index = 0; index < golden.nrank; ++index) {
                    golden.nplane.push_back(read_size());
                }
            } else if (key == "rank") {
                const std::size_t index = read_size();
                golden.ranks.resize(std::max(golden.ranks.size(), index + 1));
                current = &golden.ranks[index];
            } else if (key == "slab_in" || key == "stick_out" || key == "stick_in" ||
                       key == "slab_out") {
                if (current == nullptr) {
                    return false;
                }
                const std::size_t count = read_size();
                std::vector<Complex> values = read_complex(count);
                if (key == "slab_in") {
                    current->slab_in = std::move(values);
                } else if (key == "stick_out") {
                    current->stick_out = std::move(values);
                } else if (key == "stick_in") {
                    current->stick_in = std::move(values);
                } else {
                    current->slab_out = std::move(values);
                }
            } else {
                return false;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    return golden.nrank > 0 && golden.ranks.size() == golden.nrank;
}

std::string golden_path(const char* name, int nrank) {
    return std::string(ADM_TEST_DATA_DIR) + "/fft_transpose/" + name + "_p" +
           std::to_string(nrank) + ".txt";
}

void check_golden_case(const char* name, const adm::CommunicationDomain& cd) {
    Golden golden;
    ASSERT_TRUE(load_golden(golden_path(name, cd.size()), golden))
        << "基准文件缺失：" << golden_path(name, cd.size());
    ASSERT_EQ(golden.nrank, static_cast<std::size_t>(cd.size()));

    const Layout layout = [&golden]() {
        Layout built;
        built.ngrid_x = golden.ngrid_x;
        built.ngrid_y = golden.ngrid_y;
        built.ngrid_z = golden.ngrid_z;
        built.sticks.columns = golden.stick_columns;
        built.sticks.length = golden.stick_len;
        return built;
    }();
    const adm::FftGridRankPartition part = make_partition(layout, cd);
    ASSERT_TRUE(partition_valid(part));
    // 同一划分：C++ 的贪心均衡必须与 Python 参考的 _balanced_owner 逐项一致。
    ASSERT_EQ(part.stick_owner, golden.owner) << "C++ 划分与 Python 参考不一致：" << name;
    ASSERT_EQ(part.nplane_per_rank, golden.nplane) << "z-slab 切段与 Python 参考不一致：" << name;

    const GoldenRank& rank_data = golden.ranks[static_cast<std::size_t>(cd.rank())];
    const std::size_t npt_plane = plane_size(layout);
    ASSERT_EQ(rank_data.slab_in.size(), part.nplane_local * npt_plane);
    ASSERT_EQ(rank_data.slab_out.size(), part.nplane_local * npt_plane);
    ASSERT_EQ(rank_data.stick_in.size(), part.ns_local * layout.ngrid_z);
    ASSERT_EQ(rank_data.stick_out.size(), part.ns_local * layout.ngrid_z);

    const adm::PlanewaveParallelMapping map = empty_mapping();
    adm::Buffer<Complex> slab_buf(rank_data.slab_in.size());
    adm::Buffer<Complex> stick_buf(rank_data.stick_in.size());
    adm::Buffer<Complex> send_buf(scratch_count(part, layout.ngrid_z));
    adm::Buffer<Complex> recv_buf(scratch_count(part, layout.ngrid_z));
    ValidateScratch scratch(part, layout);

    // 正方向：slab → stick。
    std::copy(rank_data.slab_in.begin(), rank_data.slab_in.end(), slab_buf.data());
    adm::transpose_slab_to_stick(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(slab_buf.data(), slab_buf.size()),
                                 std::span<Complex>(stick_buf.data(), stick_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);
    const double forward_difference = worst_difference(
        std::span<const Complex>(stick_buf.data(), stick_buf.size()),
        std::span<const Complex>(rank_data.stick_out.data(), rank_data.stick_out.size()));
    EXPECT_EQ(forward_difference, 0.0)
        << name << " slab→stick 与 Python 参考的最大差须为 0（实测 " << forward_difference << "）";

    // 反方向：stick → slab。
    std::copy(rank_data.stick_in.begin(), rank_data.stick_in.end(), stick_buf.data());
    adm::transpose_stick_to_slab(cd, part, map, layout.ngrid_x, layout.ngrid_y, layout.ngrid_z,
                                 layout.sticks.columns,
                                 std::span<const Complex>(stick_buf.data(), stick_buf.size()),
                                 std::span<Complex>(slab_buf.data(), slab_buf.size()), send_buf,
                                 recv_buf, scratch.taken, scratch.locals, scratch.counts);
    const double backward_difference = worst_difference(
        std::span<const Complex>(slab_buf.data(), slab_buf.size()),
        std::span<const Complex>(rank_data.slab_out.data(), rank_data.slab_out.size()));
    EXPECT_EQ(backward_difference, 0.0)
        << name << " stick→slab 与 Python 参考的最大差须为 0（实测 " << backward_difference << "）";
}

// 基准文件是否存在（所有 rank 共享同一文件系统，故各 rank 结论一致）。
bool golden_exists(const std::string& path) {
    std::ifstream file(path);
    return static_cast<bool>(file);
}

TEST(FftTransposeTest, MatchesPythonReferenceBitwise) {
    const adm::CommunicationDomain cd;
    int checked = 0;
    for (const char* name : {"grid4x3x5", "zero_stick", "si_tiny"}) {
        const std::string path = golden_path(name, cd.size());
        if (!golden_exists(path)) {
            continue; // 该 rank 数没有基准文件（不是每个 case 都生成了全部 rank 数）
        }
        check_golden_case(name, cd);
        checked += 1;
    }
    if (checked == 0) {
        GTEST_SKIP() << "没有 P=" << cd.size() << " 的 Python 基准文件（基准覆盖 P=1/2/4）";
    }
}

} // namespace
