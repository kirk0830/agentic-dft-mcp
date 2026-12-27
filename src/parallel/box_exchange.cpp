#include "adm/parallel/box_exchange.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "adm/parallel/comm_ops.h"

namespace adm {
namespace {

using Complex = std::complex<double>;

//: 单 rank 的 density slab 元素数（= nplane · nx·ny；density 划分 ns_total = nx·ny）。
std::size_t slab_length_of(const FftGridRankPartition& slab_part, std::size_t rank) noexcept {
    return slab_part.nplane_per_rank[rank] * slab_part.ns_total;
}

//: int 计数表总量（非负表；≤ size_t 上界由表语义保证）。
std::size_t int_total_of(const std::vector<std::int32_t>& counts) noexcept {
    std::size_t total = 0U;
    for (const std::int32_t count : counts) {
        assert(count >= 0);
        total += static_cast<std::size_t>(count);
    }
    return total;
}

//: int 表的位移前缀自洽（start[j] == Σ_{i<j} count[i]）。
bool int_prefix_matches(const std::vector<std::int32_t>& start,
                        const std::vector<std::int32_t>& count) noexcept {
    if (start.size() != count.size()) {
        return false;
    }
    std::size_t acc = 0U;
    for (std::size_t rank = 0; rank < start.size(); ++rank) {
        if (count[rank] < 0 || start[rank] < 0 || static_cast<std::size_t>(start[rank]) != acc) {
            return false;
        }
        acc += static_cast<std::size_t>(count[rank]);
    }
    return true;
}

} // namespace

bool derive_box_int_tables(BoxCommunicationPlan& plan, std::size_t nrank, std::size_t irank) {
    if (nrank == 0U || irank >= nrank || plan.point_owner.size() != plan.point_offset.size()) {
        return false;
    }
    const std::size_t npoint = plan.point_owner.size();

    // 用 size_t 计数（npoint 量级）再经 detail::to_int_mirror 一次做 ≤INT_MAX 溢出检查：这是
    // 全类型唯一的 to_int 转换（ADR-0079 D2 单一真相源）。
    std::vector<std::size_t> slab_box_recv_count(nrank, 0U);
    std::vector<std::size_t> box_slab_send_count(nrank, 0U);
    std::vector<std::size_t> box_slab_recv_count(nrank, 0U);
    for (std::size_t point = 0; point < npoint; ++point) {
        const std::int32_t owner_value = plan.point_owner[point];
        if (owner_value < 0 || static_cast<std::size_t>(owner_value) >= nrank) {
            return false; // owner 越界：外部输入路径据此拒绝（不 assert 打死进程）
        }
        const auto owner = static_cast<std::size_t>(owner_value);
        slab_box_recv_count[owner] += 1U;
        const std::size_t sender = point % nrank;
        if (sender == irank) {
            box_slab_send_count[owner] += 1U;
        }
        if (owner == irank) {
            box_slab_recv_count[sender] += 1U;
        }
    }

    // 正向发送侧：每个 target 的段长相同（= 本 rank 持有的点数 = slab_box_recv_count[irank]）。
    std::vector<std::size_t> slab_box_send_count(nrank, slab_box_recv_count[irank]);
    std::vector<std::size_t> slab_box_send_start(nrank, 0U);
    for (std::size_t rank = 1U; rank < nrank; ++rank) {
        slab_box_send_start[rank] = slab_box_send_start[rank - 1U] + slab_box_send_count[rank - 1U];
    }
    std::vector<std::size_t> slab_box_recv_start(nrank, 0U);
    for (std::size_t rank = 1U; rank < nrank; ++rank) {
        slab_box_recv_start[rank] = slab_box_recv_start[rank - 1U] + slab_box_recv_count[rank - 1U];
    }
    std::vector<std::size_t> box_slab_send_start(nrank, 0U);
    for (std::size_t rank = 1U; rank < nrank; ++rank) {
        box_slab_send_start[rank] = box_slab_send_start[rank - 1U] + box_slab_send_count[rank - 1U];
    }
    std::vector<std::size_t> box_slab_recv_start(nrank, 0U);
    for (std::size_t rank = 1U; rank < nrank; ++rank) {
        box_slab_recv_start[rank] = box_slab_recv_start[rank - 1U] + box_slab_recv_count[rank - 1U];
    }

    plan.slab_box_send_count = detail::to_int_mirror(slab_box_send_count);
    plan.slab_box_send_start = detail::to_int_mirror(slab_box_send_start);
    plan.slab_box_recv_count = detail::to_int_mirror(slab_box_recv_count);
    plan.slab_box_recv_start = detail::to_int_mirror(slab_box_recv_start);
    plan.box_slab_send_count = detail::to_int_mirror(box_slab_send_count);
    plan.box_slab_send_start = detail::to_int_mirror(box_slab_send_start);
    plan.box_slab_recv_count = detail::to_int_mirror(box_slab_recv_count);
    plan.box_slab_recv_start = detail::to_int_mirror(box_slab_recv_start);
    return true;
}

bool is_box_plan_valid(const BoxCommunicationPlan& plan, const FftGridRankPartition& slab_part,
                       std::span<const std::size_t> box_offsets) noexcept {
    if (plan.point_owner.size() != plan.point_offset.size()) {
        return false;
    }
    if (box_offsets.empty() || box_offsets[0] != 0U) {
        return false;
    }
    for (std::size_t index = 1; index < box_offsets.size(); ++index) {
        if (box_offsets[index] < box_offsets[index - 1]) {
            return false;
        }
    }
    if (box_offsets.back() != plan.point_owner.size()) {
        return false;
    }
    if (slab_part.nplane_per_rank.size() != slab_part.nrank || slab_part.nrank == 0U ||
        slab_part.irank >= slab_part.nrank) {
        return false;
    }
    const std::size_t nrank = slab_part.nrank;
    const std::size_t irank = slab_part.irank;
    // ADR-0079 D2 int 派生表不变量：表宽 = nrank、位移是计数的前缀和（也即 checked_count 后
    // 非负且总量可对上 npoint / 本 rank 点数）。
    if (plan.slab_box_send_count.size() != nrank || plan.slab_box_send_start.size() != nrank ||
        plan.slab_box_recv_count.size() != nrank || plan.slab_box_recv_start.size() != nrank ||
        plan.box_slab_send_count.size() != nrank || plan.box_slab_send_start.size() != nrank ||
        plan.box_slab_recv_count.size() != nrank || plan.box_slab_recv_start.size() != nrank) {
        return false;
    }
    if (!int_prefix_matches(plan.slab_box_send_start, plan.slab_box_send_count) ||
        !int_prefix_matches(plan.slab_box_recv_start, plan.slab_box_recv_count) ||
        !int_prefix_matches(plan.box_slab_send_start, plan.box_slab_send_count) ||
        !int_prefix_matches(plan.box_slab_recv_start, plan.box_slab_recv_count)) {
        return false;
    }
    for (std::size_t rank = 0; rank < nrank; ++rank) {
        if (plan.slab_box_send_count[rank] != plan.slab_box_recv_count[irank]) {
            return false; // 正向发送段长恒为 owner 视角的持有总数
        }
    }

    std::size_t owned_points = 0U;
    std::size_t responsible_points = 0U;
    for (std::size_t point = 0; point < plan.point_owner.size(); ++point) {
        const std::int32_t owner = plan.point_owner[point];
        if (owner < 0 || static_cast<std::size_t>(owner) >= nrank) {
            return false;
        }
        if (plan.point_offset[point] >=
            slab_length_of(slab_part, static_cast<std::size_t>(owner))) {
            return false;
        }
        if (static_cast<std::size_t>(owner) == irank) {
            owned_points += 1U;
        }
        if (point % nrank == irank) {
            responsible_points += 1U;
        }
    }
    // 总量核对：正向接收总量 = npoint；反向接收 = 本 rank 持有数；反向发送 = 本 rank 责任数。
    if (int_total_of(plan.slab_box_recv_count) != plan.point_owner.size() ||
        int_total_of(plan.box_slab_recv_count) != owned_points ||
        int_total_of(plan.box_slab_send_count) != responsible_points) {
        return false;
    }
    return true;
}

void exchange_slab_to_box(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> wfn_slab,
                          std::span<std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets,
                          std::span<std::size_t> scratch_cursor) {
    const std::size_t nrank = static_cast<std::size_t>(comm.size());
    const std::size_t my_rank = static_cast<std::size_t>(comm.rank());
    const std::size_t npoint = plan.point_owner.size();
    assert(slab_part.nrank == nrank && "通讯域大小必须等于划分的 rank 数");
    assert(slab_part.irank == my_rank && "实例视角必须是通讯域里的本 rank");
    assert(is_box_plan_valid(plan, slab_part, box_offsets));
    assert(wfn_slab.size() == slab_length_of(slab_part, my_rank) &&
           "wfn_slab 长须为 nplane_local·ns_total");
    assert(box_buffer.size() >= npoint && "box_buffer 至少容纳全部小盒点");
    assert(scratch_cursor.size() >= nrank && "scratch_cursor 长须 ≥ nrank（caller-owned 工作区）");

    if (npoint == 0U) {
        return;
    }

    // 计数/位移直接取 plan 的 setup 期 int 派生表（ADR-0079 D2：热路径零 size_t→int 转换）。
    const std::size_t owned_total = static_cast<std::size_t>(plan.slab_box_recv_count[my_rank]);

    // 发送段 = 本 rank 持有点的值（全局点序升序）；每个 target 的段内容相同。
    std::vector<Complex> owned;
    owned.reserve(owned_total);
    for (std::size_t point = 0; point < npoint; ++point) {
        if (static_cast<std::size_t>(plan.point_owner[point]) == my_rank) {
            owned.push_back(wfn_slab[plan.point_offset[point]]);
        }
    }
    std::vector<Complex> send_buf(nrank * owned_total);
    for (std::size_t target = 0; target < nrank; ++target) {
        std::copy(owned.begin(), owned.end(),
                  send_buf.begin() + static_cast<std::ptrdiff_t>(plan.slab_box_send_start[target]));
    }
    std::vector<Complex> recv_buf(npoint);
    alltoallv(comm, send_buf.data(), plan.slab_box_send_count.data(),
              plan.slab_box_send_start.data(), recv_buf.data(), plan.slab_box_recv_count.data(),
              plan.slab_box_recv_start.data());

    // 归位：按全局点序消费各 source 的段（与发送侧的升序过滤逐点同序）。
    // ADR-0079 P3：游标用 caller-owned span（初值/递增规则不变；零项目侧分配）。
    for (std::size_t source = 0; source < nrank; ++source) {
        scratch_cursor[source] = static_cast<std::size_t>(plan.slab_box_recv_start[source]);
    }
    for (std::size_t point = 0; point < npoint; ++point) {
        const std::size_t source = static_cast<std::size_t>(plan.point_owner[point]);
        box_buffer[point] = recv_buf[scratch_cursor[source]];
        scratch_cursor[source] += 1U;
    }
}

void exchange_box_to_slab(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets,
                          std::span<std::complex<double>> wfn_slab,
                          std::span<std::size_t> scratch_cursor) {
    const std::size_t nrank = static_cast<std::size_t>(comm.size());
    const std::size_t my_rank = static_cast<std::size_t>(comm.rank());
    const std::size_t npoint = plan.point_owner.size();
    assert(slab_part.nrank == nrank && "通讯域大小必须等于划分的 rank 数");
    assert(slab_part.irank == my_rank && "实例视角必须是通讯域里的本 rank");
    assert(is_box_plan_valid(plan, slab_part, box_offsets));
    assert(box_buffer.size() >= npoint && "box_buffer 至少容纳全部小盒点");
    assert(wfn_slab.size() == slab_length_of(slab_part, my_rank) &&
           "wfn_slab 长须为 nplane_local·ns_total");
    assert(scratch_cursor.size() >= nrank && "scratch_cursor 长须 ≥ nrank（caller-owned 工作区）");

    if (npoint == 0U) {
        return;
    }

    // 反向计数/位移直接取 plan 的 setup 期 int 派生表（本 rank 视角；责任 rank = 点序 % nrank）。
    // ADR-0079 P3：发送装填游标用 caller-owned span（初值/递增规则不变）。
    for (std::size_t owner = 0; owner < nrank; ++owner) {
        scratch_cursor[owner] = static_cast<std::size_t>(plan.box_slab_send_start[owner]);
    }
    std::vector<Complex> send_buf(int_total_of(plan.box_slab_send_count));
    for (std::size_t point = 0; point < npoint; ++point) {
        if (point % nrank != my_rank) {
            continue;
        }
        const std::size_t owner = static_cast<std::size_t>(plan.point_owner[point]);
        send_buf[scratch_cursor[owner]] = box_buffer[point];
        scratch_cursor[owner] += 1U;
    }
    std::vector<Complex> recv_buf(int_total_of(plan.box_slab_recv_count));
    alltoallv(comm, send_buf.data(), plan.box_slab_send_count.data(),
              plan.box_slab_send_start.data(), recv_buf.data(), plan.box_slab_recv_count.data(),
              plan.box_slab_recv_start.data());

    // 接收侧按与发送侧相同的全局点序过滤，逐点累加进本 rank 的 slab（重叠盒共享偏移）。
    // 发送装填阶段已结束 ⇒ 复用同一 caller-owned span，按其 recv 起点重新初始化。
    for (std::size_t sender = 0; sender < nrank; ++sender) {
        scratch_cursor[sender] = static_cast<std::size_t>(plan.box_slab_recv_start[sender]);
    }
    for (std::size_t point = 0; point < npoint; ++point) {
        const std::size_t owner = static_cast<std::size_t>(plan.point_owner[point]);
        if (owner != my_rank) {
            continue;
        }
        const std::size_t sender = point % nrank;
        wfn_slab[plan.point_offset[point]] += recv_buf[scratch_cursor[sender]];
        scratch_cursor[sender] += 1U;
    }
}

} // namespace adm
