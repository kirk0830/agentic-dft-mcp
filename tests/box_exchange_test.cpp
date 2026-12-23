#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "adm/parallel/box_exchange.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"

#include "allocation_probe.h"

// wave-18/B1 的小盒 ↔ slab 交换（ADR-0058 D4 阶段 B），ADR-0079 D2 的 setup 期 alltoallv
// int 计数/位移表接线：本文件不重复实现交换数学，只钉住
//   ① derive_box_int_tables 的派生表与交换语义同源（正向每 target 段长 = 我持有数、
//      反向责任 rank = 全局点序 % nrank）；
//   ② 未建派生表 ⇒ is_box_plan_valid 拒（setup 前置是硬契约，热路径无 fallback 转换）；
//   ③ 派生表被破坏（位移/表宽）⇒ is_box_plan_valid 拒；
//   ④ 正/反向交换用 int 表后逐点逐位正确（含重叠盒的 `+=` 累加语义）；
//   ⑤ 派生输入自洽性（nrank/irank/越界 owner/两表不等长）以返回值拒绝，不靠 assert 打死进程。
namespace {

using Complex = std::complex<double>;

constexpr std::size_t STICK_COUNT = 4; // nx·ny：密度 slab 的每层点数 = partition.ns_total
constexpr std::size_t PLANE_COUNT = 4; // nz
constexpr std::size_t POINT_COUNT = STICK_COUNT * PLANE_COUNT;

//: 全局点序 p = z·ns_total + q 的 slab (owner, offset)：owner = z 平面的 rank（z-slab 划分），
//: offset = 该平面在 owner 本地 slab 内的线性偏移（z 外层、平面内 x 最快）。
void point_of(const adm::FftGridRankPartition& part, std::size_t point, std::int32_t& owner,
              std::size_t& offset) {
    const std::size_t plane = point / STICK_COUNT;
    const std::size_t in_plane = point % STICK_COUNT;
    for (std::size_t rank = 0; rank < part.nrank; ++rank) {
        if (plane >= part.plane_start[rank] &&
            plane < part.plane_start[rank] + part.nplane_per_rank[rank]) {
            owner = static_cast<std::int32_t>(rank);
            offset = (plane - part.plane_start[rank]) * STICK_COUNT + in_plane;
            return;
        }
    }
    owner = -1;
    offset = 0;
}

adm::FftGridRankPartition density_partition(std::size_t nrank, std::size_t irank) {
    return adm::build_fft_partition_balanced(std::vector<std::size_t>(STICK_COUNT, PLANE_COUNT),
                                             PLANE_COUNT, nrank, irank);
}

//: 全局点表（rank 无关）：每点 (owner, offset)；`duplicate_at` ≥ 0 时追加一个与 0 号点
//: 同 slab 位置的点（模拟重叠盒），用于钉住反向 `+=` 累加语义。
adm::BoxCommunicationPlan make_plan(const adm::FftGridRankPartition& part, int duplicate_at) {
    adm::BoxCommunicationPlan plan;
    for (std::size_t point = 0; point < POINT_COUNT; ++point) {
        std::int32_t owner = -1;
        std::size_t offset = 0;
        point_of(part, point, owner, offset);
        plan.point_owner.push_back(owner);
        plan.point_offset.push_back(offset);
    }
    if (duplicate_at >= 0) {
        plan.point_owner.push_back(plan.point_owner[0]);
        plan.point_offset.push_back(plan.point_offset[0]);
    }
    return plan;
}

Complex slab_value(std::size_t point, double scale) {
    return Complex(scale * (100.0 + static_cast<double>(point)),
                   -scale * (50.0 + static_cast<double>(point)));
}

//: 在本 rank 的 slab 上灌入全局点值（只填本 rank 持平的平面）。
void fill_slab(const adm::FftGridRankPartition& part, std::vector<Complex>& slab, double scale) {
    const std::size_t my_rank = part.irank;
    for (std::size_t plane = part.plane_start[my_rank];
         plane < part.plane_start[my_rank] + part.nplane_per_rank[my_rank]; ++plane) {
        for (std::size_t in_plane = 0; in_plane < STICK_COUNT; ++in_plane) {
            const std::size_t point = plane * STICK_COUNT + in_plane;
            const std::size_t offset = (plane - part.plane_start[my_rank]) * STICK_COUNT + in_plane;
            slab[offset] = slab_value(point, scale);
        }
    }
}

std::vector<std::size_t> box_offsets_of(std::size_t npoint) {
    std::vector<std::size_t> offsets;
    offsets.push_back(0U);
    if (npoint >= 8U) {
        offsets.push_back(8U);
    }
    offsets.push_back(npoint);
    return offsets;
}

TEST(BoxExchangeTest, IntTablesMatchExchangeFormulas) {
    const std::size_t nrank = 3U;
    const std::size_t irank = 1U;
    // owner 序列刻意不均（rank0×3、rank1×3、rank2×3），全局点序 9。
    const std::vector<std::int32_t> owner = {0, 2, 1, 1, 0, 2, 2, 0, 1};
    adm::BoxCommunicationPlan plan;
    plan.point_owner = owner;
    plan.point_offset.assign(owner.size(), 0U);

    ASSERT_TRUE(adm::derive_box_int_tables(plan, nrank, irank));

    // 正向：收[owner] = owner 的持有点数；发[target] = 我持有的点数（每个 target 同长）。
    const std::vector<std::int32_t> expect_recv_count = {3, 3, 3};
    ASSERT_EQ(plan.slab_box_recv_count, expect_recv_count);
    for (std::size_t target = 0; target < nrank; ++target) {
        EXPECT_EQ(plan.slab_box_send_count[target], expect_recv_count[irank]);
    }
    // 反向：责任 rank = 全局点序 % nrank。
    // 我(=rank 1)负责的点 = 1,4,7（1%3=4%3=7%3=1）→ owner 2,0,0 ⇒ 发[owner] = {2, 0, 1}。
    const std::vector<std::int32_t> expect_send_count = {2, 0, 1};
    // 我是 owner 的点 = 2,3,8 ⇒ 各自 sender = 2,0,2 ⇒ 收[sender] = {1, 0, 2}。
    const std::vector<std::int32_t> expect_box_recv = {1, 0, 2};
    EXPECT_EQ(plan.box_slab_send_count, expect_send_count);
    EXPECT_EQ(plan.box_slab_recv_count, expect_box_recv);

    // 位移是计数的前缀和（两方向各两张）。
    const auto prefix_matches = [](const std::vector<std::int32_t>& start,
                                   const std::vector<std::int32_t>& count) {
        std::int32_t acc = 0;
        for (std::size_t rank = 0; rank < start.size(); ++rank) {
            if (start[rank] != acc) {
                return false;
            }
            acc += count[rank];
        }
        return true;
    };
    EXPECT_TRUE(prefix_matches(plan.slab_box_send_start, plan.slab_box_send_count));
    EXPECT_TRUE(prefix_matches(plan.slab_box_recv_start, plan.slab_box_recv_count));
    EXPECT_TRUE(prefix_matches(plan.box_slab_send_start, plan.box_slab_send_count));
    EXPECT_TRUE(prefix_matches(plan.box_slab_recv_start, plan.box_slab_recv_count));
}

TEST(BoxExchangeTest, RejectsInconsistentBuildInputs) {
    adm::BoxCommunicationPlan plan;
    plan.point_owner = {0, 1};
    plan.point_offset = {0U, 0U};
    { // nrank == 0
        adm::BoxCommunicationPlan local = plan;
        EXPECT_FALSE(adm::derive_box_int_tables(local, 0U, 0U));
    }
    { // irank 越界
        adm::BoxCommunicationPlan local = plan;
        EXPECT_FALSE(adm::derive_box_int_tables(local, 2U, 2U));
    }
    { // 两全局表不等长
        adm::BoxCommunicationPlan local = plan;
        local.point_offset.pop_back();
        EXPECT_FALSE(adm::derive_box_int_tables(local, 2U, 0U));
    }
    { // owner 越界（外部/wire 输入路径须据此拒绝，不 assert 打死进程）
        adm::BoxCommunicationPlan local = plan;
        local.point_owner[1] = 2;
        EXPECT_FALSE(adm::derive_box_int_tables(local, 2U, 0U));
        local.point_owner[0] = -1;
        EXPECT_FALSE(adm::derive_box_int_tables(local, 2U, 0U));
    }
}

TEST(BoxExchangeTest, UnbuiltOrCorruptedTablesAreRejected) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    const adm::FftGridRankPartition part = density_partition(nrank, irank);
    const std::vector<std::size_t> offsets = box_offsets_of(POINT_COUNT);

    adm::BoxCommunicationPlan unbuilt_plan = make_plan(part, -1);
    // setup 前置：未调用 derive_box_int_tables ⇒ 表宽不符 ⇒ 拒。
    EXPECT_FALSE(adm::is_box_plan_valid(unbuilt_plan, part, offsets));

    adm::BoxCommunicationPlan plan = unbuilt_plan;
    ASSERT_TRUE(adm::derive_box_int_tables(plan, nrank, irank));
    EXPECT_TRUE(adm::is_box_plan_valid(plan, part, offsets));

    { // 位移与计数前缀和不符
        adm::BoxCommunicationPlan bad = plan;
        bad.slab_box_recv_start[0] += 1;
        EXPECT_FALSE(adm::is_box_plan_valid(bad, part, offsets));
    }
    { // 表宽不符
        adm::BoxCommunicationPlan bad = plan;
        bad.box_slab_send_count.pop_back();
        EXPECT_FALSE(adm::is_box_plan_valid(bad, part, offsets));
    }
    { // 正向发送段长与 owner 视角持有数不符
        adm::BoxCommunicationPlan bad = plan;
        bad.slab_box_send_count[0] += 1;
        EXPECT_FALSE(adm::is_box_plan_valid(bad, part, offsets));
    }
    { // point_owner 越界
        adm::BoxCommunicationPlan bad = plan;
        bad.point_owner[0] = static_cast<std::int32_t>(nrank);
        EXPECT_FALSE(adm::is_box_plan_valid(bad, part, offsets));
    }
}

TEST(BoxExchangeTest, RoundTripAndOverlappingBoxAccumulates) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    const adm::FftGridRankPartition part = density_partition(nrank, irank);
    const std::vector<std::size_t> offsets = box_offsets_of(POINT_COUNT);

    adm::BoxCommunicationPlan plan = make_plan(part, -1);
    ASSERT_TRUE(adm::derive_box_int_tables(plan, nrank, irank));
    ASSERT_TRUE(adm::is_box_plan_valid(plan, part, offsets));

    // 正向：slab → 小盒。每个 rank 必须拿到全部盒的点值（拼接序 = 全局点序）。
    std::vector<Complex> slab(part.nplane_local * STICK_COUNT, Complex(0.0, 0.0));
    fill_slab(part, slab, 1.0);
    std::vector<Complex> box(POINT_COUNT, Complex(-777.0, 777.0));
    // ADR-0079 P3：cursor 为 caller-owned 工作区（测试用栈外小表；语义/初值规则不变）。
    std::vector<std::size_t> cursor(nrank, 0U);
    adm::exchange_slab_to_box(cd, part, plan, slab, box, offsets, cursor);
    for (std::size_t point = 0; point < POINT_COUNT; ++point) {
        const Complex expect = slab_value(point, 1.0);
        EXPECT_EQ(box[point].real(), expect.real()) << "point " << point;
        EXPECT_EQ(box[point].imag(), expect.imag()) << "point " << point;
    }

    // 反向：小盒 → slab（每点恰一个 sender；不重叠 ⇒ 逐位等于盒值）。
    std::vector<Complex> back(part.nplane_local * STICK_COUNT, Complex(0.0, 0.0));
    adm::exchange_box_to_slab(cd, part, plan, box, offsets, back, cursor);
    const std::size_t my_rank = irank;
    for (std::size_t plane = part.plane_start[my_rank];
         plane < part.plane_start[my_rank] + part.nplane_per_rank[my_rank]; ++plane) {
        for (std::size_t in_plane = 0; in_plane < STICK_COUNT; ++in_plane) {
            const std::size_t point = plane * STICK_COUNT + in_plane;
            const std::size_t offset = (plane - part.plane_start[my_rank]) * STICK_COUNT + in_plane;
            const Complex expect = slab_value(point, 1.0);
            EXPECT_EQ(back[offset].real(), expect.real()) << "point " << point;
            EXPECT_EQ(back[offset].imag(), expect.imag()) << "point " << point;
        }
    }

    // 重叠盒：追加一个与 0 号点同 slab 位置的点 ⇒ 反向 `+=` 累加两次（owned 数 +1）。
    const int duplicate_at = static_cast<int>(POINT_COUNT);
    adm::BoxCommunicationPlan overlapping = make_plan(part, duplicate_at);
    const std::vector<std::size_t> overlap_offsets = box_offsets_of(overlapping.point_owner.size());
    ASSERT_TRUE(adm::derive_box_int_tables(overlapping, nrank, irank));
    ASSERT_TRUE(adm::is_box_plan_valid(overlapping, part, overlap_offsets));
    std::vector<Complex> overlap_box(overlapping.point_owner.size(), Complex(1.0, 0.0));
    std::vector<Complex> accumulated(part.nplane_local * STICK_COUNT, Complex(0.0, 0.0));
    adm::exchange_box_to_slab(cd, part, overlapping, overlap_box, overlap_offsets, accumulated,
                              cursor);

    // 0 号点所在 slab 位置（owner 为该点的 rank）必须累加两次；其余点各一次。
    std::int32_t owner0 = -1;
    std::size_t offset0 = 0;
    point_of(part, 0, owner0, offset0);
    if (static_cast<std::size_t>(owner0) == my_rank) {
        EXPECT_EQ(accumulated[offset0], Complex(2.0, 0.0));
    }
    for (std::size_t plane = part.plane_start[my_rank];
         plane < part.plane_start[my_rank] + part.nplane_per_rank[my_rank]; ++plane) {
        for (std::size_t in_plane = 0; in_plane < STICK_COUNT; ++in_plane) {
            const std::size_t point = plane * STICK_COUNT + in_plane;
            const std::size_t offset = (plane - part.plane_start[my_rank]) * STICK_COUNT + in_plane;
            if (point == 0U) {
                continue;
            }
            EXPECT_EQ(accumulated[offset], Complex(1.0, 0.0)) << "point " << point;
        }
    }
}

std::size_t total_counts(const std::vector<std::int32_t>& counts) {
    std::size_t total = 0U;
    for (const std::int32_t count : counts) {
        total += static_cast<std::size_t>(count);
    }
    return total;
}

// ADR-0079 P3 零分配门 + 脏 scratch：cursor 改成 caller-owned span 后，exchange_* 内**唯一**
// 项目侧分配是 payload 向量（owned / send_buf / recv_buf——P3a §2 边界外事实，另议勿动）；
// 若 cursor 退回逐调用 vector，正向会多 1 次、反向会多 2 次分配（本用例钉死差额）。
// 入口按 plan 起点重新初始化 cursor ⇒ 调用方脏值不影响结果（初值/递增规则零改）。
TEST(BoxExchangeTest, CallerOwnedCursorScratchAllocatesNoCursorStorage) {
    const adm::CommunicationDomain cd;
    const std::size_t nrank = static_cast<std::size_t>(cd.size());
    const std::size_t irank = static_cast<std::size_t>(cd.rank());
    const adm::FftGridRankPartition part = density_partition(nrank, irank);
    const std::vector<std::size_t> offsets = box_offsets_of(POINT_COUNT);

    adm::BoxCommunicationPlan plan = make_plan(part, -1);
    ASSERT_TRUE(adm::derive_box_int_tables(plan, nrank, irank));
    ASSERT_TRUE(adm::is_box_plan_valid(plan, part, offsets));
    const std::size_t npoint = plan.point_owner.size();

    std::vector<Complex> slab(part.nplane_local * STICK_COUNT, Complex(0.0, 0.0));
    fill_slab(part, slab, 1.0);
    std::vector<Complex> box(POINT_COUNT, Complex(-777.0, 777.0));
    std::vector<std::size_t> cursor(nrank, 0xDEADBEEFU);
    std::size_t slab_to_box_allocations = 0;
    {
        AllocationProbe probe;
        adm::exchange_slab_to_box(cd, part, plan, slab, box, offsets, cursor);
        slab_to_box_allocations = probe.count();
    }
    const std::size_t owned_total = static_cast<std::size_t>(plan.slab_box_recv_count[irank]);
    const std::size_t expected_slab_to_box = (owned_total > 0U ? 1U : 0U) +
                                             (nrank * owned_total > 0U ? 1U : 0U) +
                                             (npoint > 0U ? 1U : 0U);
    EXPECT_EQ(slab_to_box_allocations, expected_slab_to_box)
        << "exchange_slab_to_box 的项目侧分配应只剩 payload 向量（cursor 不得逐调用分配）";
    for (std::size_t point = 0; point < POINT_COUNT; ++point) {
        const Complex expect = slab_value(point, 1.0);
        EXPECT_EQ(box[point], expect) << "脏 cursor 下 point " << point;
    }

    std::vector<Complex> back(part.nplane_local * STICK_COUNT, Complex(0.0, 0.0));
    std::fill(cursor.begin(), cursor.end(), 0xDEADBEEFU);
    std::size_t box_to_slab_allocations = 0;
    {
        AllocationProbe probe;
        adm::exchange_box_to_slab(cd, part, plan, box, offsets, back, cursor);
        box_to_slab_allocations = probe.count();
    }
    const std::size_t expected_box_to_slab =
        (total_counts(plan.box_slab_send_count) > 0U ? 1U : 0U) +
        (total_counts(plan.box_slab_recv_count) > 0U ? 1U : 0U);
    EXPECT_EQ(box_to_slab_allocations, expected_box_to_slab)
        << "exchange_box_to_slab 的项目侧分配应只剩 payload 向量（两 cursor 阶段复用 span）";
    const std::size_t my_rank = irank;
    for (std::size_t plane = part.plane_start[my_rank];
         plane < part.plane_start[my_rank] + part.nplane_per_rank[my_rank]; ++plane) {
        for (std::size_t in_plane = 0; in_plane < STICK_COUNT; ++in_plane) {
            const std::size_t point = plane * STICK_COUNT + in_plane;
            const std::size_t offset = (plane - part.plane_start[my_rank]) * STICK_COUNT + in_plane;
            EXPECT_EQ(back[offset], slab_value(point, 1.0)) << "脏 cursor 下 point " << point;
        }
    }
}

} // namespace
