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

std::vector<std::size_t> prefix_offsets(const std::vector<std::size_t>& counts) {
    std::vector<std::size_t> starts(counts.size(), 0U);
    for (std::size_t rank = 1; rank < counts.size(); ++rank) {
        starts[rank] = starts[rank - 1] + counts[rank - 1];
    }
    return starts;
}

std::size_t total_of(const std::vector<std::size_t>& counts) noexcept {
    std::size_t total = 0U;
    for (const std::size_t count : counts) {
        total += count;
    }
    return total;
}

} // namespace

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
    if (slab_part.nplane_per_rank.size() != slab_part.nrank) {
        return false;
    }
    for (std::size_t point = 0; point < plan.point_owner.size(); ++point) {
        const std::int32_t owner = plan.point_owner[point];
        if (owner < 0 || static_cast<std::size_t>(owner) >= slab_part.nrank) {
            return false;
        }
        if (plan.point_offset[point] >=
            slab_length_of(slab_part, static_cast<std::size_t>(owner))) {
            return false;
        }
    }
    return true;
}

void exchange_slab_to_box(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> wfn_slab,
                          std::span<std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets) {
    const std::size_t nrank = static_cast<std::size_t>(comm.size());
    const std::size_t my_rank = static_cast<std::size_t>(comm.rank());
    const std::size_t npoint = plan.point_owner.size();
    assert(slab_part.nrank == nrank && "通讯域大小必须等于划分的 rank 数");
    assert(slab_part.irank == my_rank && "实例视角必须是通讯域里的本 rank");
    assert(is_box_plan_valid(plan, slab_part, box_offsets));
    assert(wfn_slab.size() == slab_length_of(slab_part, my_rank) &&
           "wfn_slab 长须为 nplane_local·ns_total");
    assert(box_buffer.size() >= npoint && "box_buffer 至少容纳全部小盒点");

    if (npoint == 0U) {
        return;
    }

    // 逐 rank 计数：recv_count[source] = source 在 slab 里持有的小盒点数；send_count[target]
    // = 本 rank 持有点数（每个 rank 都要全部盒 ⇒ 发给每个 target 的段大小相同）。
    std::vector<std::size_t> recv_count(nrank, 0U);
    for (const std::int32_t owner : plan.point_owner) {
        recv_count[static_cast<std::size_t>(owner)] += 1U;
    }
    const std::size_t owned_total = recv_count[my_rank];
    std::vector<std::size_t> send_count(nrank, owned_total);
    const std::vector<std::size_t> send_start = prefix_offsets(send_count);
    const std::vector<std::size_t> recv_start = prefix_offsets(recv_count);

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
                  send_buf.begin() + static_cast<std::ptrdiff_t>(send_start[target]));
    }
    std::vector<Complex> recv_buf(npoint);
    alltoallv(comm, send_buf.data(), send_count.data(), send_start.data(), recv_buf.data(),
              recv_count.data(), recv_start.data());

    // 归位：按全局点序消费各 source 的段（与发送侧的升序过滤逐点同序）。
    std::vector<std::size_t> cursor(recv_start.begin(), recv_start.end());
    for (std::size_t point = 0; point < npoint; ++point) {
        const std::size_t source = static_cast<std::size_t>(plan.point_owner[point]);
        box_buffer[point] = recv_buf[cursor[source]];
        cursor[source] += 1U;
    }
}

void exchange_box_to_slab(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets,
                          std::span<std::complex<double>> wfn_slab) {
    const std::size_t nrank = static_cast<std::size_t>(comm.size());
    const std::size_t my_rank = static_cast<std::size_t>(comm.rank());
    const std::size_t npoint = plan.point_owner.size();
    assert(slab_part.nrank == nrank && "通讯域大小必须等于划分的 rank 数");
    assert(slab_part.irank == my_rank && "实例视角必须是通讯域里的本 rank");
    assert(is_box_plan_valid(plan, slab_part, box_offsets));
    assert(box_buffer.size() >= npoint && "box_buffer 至少容纳全部小盒点");
    assert(wfn_slab.size() == slab_length_of(slab_part, my_rank) &&
           "wfn_slab 长须为 nplane_local·ns_total");

    if (npoint == 0U) {
        return;
    }

    // 反向计数：责任 rank = 全局点序 % nrank（每点恰一个 sender ⇒ 无 P 份重复累加）。
    //   send_count[owner] = 本 rank 负责回送且 owner 是 owner 的点数；
    //   recv_count[sender] = 本 rank 是 owner 且 sender 负责回送的点数。
    std::vector<std::size_t> send_count(nrank, 0U);
    std::vector<std::size_t> recv_count(nrank, 0U);
    for (std::size_t point = 0; point < npoint; ++point) {
        const std::size_t owner = static_cast<std::size_t>(plan.point_owner[point]);
        const std::size_t sender = point % nrank;
        if (sender == my_rank) {
            send_count[owner] += 1U;
        }
        if (owner == my_rank) {
            recv_count[sender] += 1U;
        }
    }
    const std::vector<std::size_t> send_start = prefix_offsets(send_count);
    const std::vector<std::size_t> recv_start = prefix_offsets(recv_count);

    std::vector<std::size_t> send_cursor(send_start.begin(), send_start.end());
    std::vector<Complex> send_buf(total_of(send_count));
    for (std::size_t point = 0; point < npoint; ++point) {
        if (point % nrank != my_rank) {
            continue;
        }
        const std::size_t owner = static_cast<std::size_t>(plan.point_owner[point]);
        send_buf[send_cursor[owner]] = box_buffer[point];
        send_cursor[owner] += 1U;
    }
    std::vector<Complex> recv_buf(total_of(recv_count));
    alltoallv(comm, send_buf.data(), send_count.data(), send_start.data(), recv_buf.data(),
              recv_count.data(), recv_start.data());

    // 接收侧按与发送侧相同的全局点序过滤，逐点累加进本 rank 的 slab（重叠盒共享偏移）。
    std::vector<std::size_t> recv_cursor(recv_start.begin(), recv_start.end());
    for (std::size_t point = 0; point < npoint; ++point) {
        const std::size_t owner = static_cast<std::size_t>(plan.point_owner[point]);
        if (owner != my_rank) {
            continue;
        }
        const std::size_t sender = point % nrank;
        wfn_slab[plan.point_offset[point]] += recv_buf[recv_cursor[sender]];
        recv_cursor[sender] += 1U;
    }
}

} // namespace adm
