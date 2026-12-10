#include "adm/parallel/fft_grid_rank_partition.h"

#include <algorithm>
#include <cassert>

namespace adm {
namespace {

// z 向连续切段：前 ngrid_z % nrank 个 rank 多一层（wave-0/01 §5.1 的 slab 规则）。
std::vector<std::size_t> zplane_counts(std::size_t ngrid_z, std::size_t nrank) {
    std::vector<std::size_t> counts(nrank, ngrid_z / nrank);
    const std::size_t extra = ngrid_z % nrank;
    for (std::size_t jrank = 0; jrank < extra; ++jrank) {
        counts[jrank] += 1;
    }
    return counts;
}

std::vector<std::size_t> prefix_sums(const std::vector<std::size_t>& counts) {
    std::vector<std::size_t> starts(counts.size(), 0);
    std::size_t acc = 0;
    for (std::size_t jrank = 0; jrank < counts.size(); ++jrank) {
        starts[jrank] = acc;
        acc += counts[jrank];
    }
    return starts;
}

// 贪心挑选：累计平面波数最少者；并列时交棒数最少者（确定性，便于各 rank 独立算出同一结果）。
std::size_t pick_least_loaded(const std::vector<std::size_t>& load,
                              const std::vector<std::size_t>& count) {
    std::size_t best = 0;
    for (std::size_t jrank = 1; jrank < load.size(); ++jrank) {
        const bool lighter = load[jrank] < load[best];
        const bool tie = load[jrank] == load[best] && count[jrank] < count[best];
        if (lighter || tie) {
            best = jrank;
        }
    }
    return best;
}

// 由 stick→owner 表补齐全部派生表（每 rank 计数、z-slab、Alltoallv 计数、本 rank 本地量）。
FftGridRankPartition assemble(const std::vector<std::size_t>& stick_len,
                              const std::vector<std::int32_t>& stick_owner, std::size_t ngrid_z,
                              std::size_t nrank, std::size_t irank) {
    assert(nrank > 0);
    assert(irank < nrank);
    assert(stick_owner.size() == stick_len.size());

    FftGridRankPartition part;
    part.ns_total = stick_len.size();
    part.nrank = nrank;
    part.irank = irank;
    part.stick_owner = stick_owner;

    part.ns_per_rank.assign(nrank, 0);
    part.ng_per_rank.assign(nrank, 0);
    for (std::size_t istick = 0; istick < stick_len.size(); ++istick) {
        const auto owner = static_cast<std::size_t>(stick_owner[istick]);
        assert(owner < nrank);
        part.ns_per_rank[owner] += 1;
        part.ng_per_rank[owner] += stick_len[istick];
    }

    part.nplane_per_rank = zplane_counts(ngrid_z, nrank);
    part.plane_start = prefix_sums(part.nplane_per_rank);

    part.ns_local = part.ns_per_rank[irank];
    part.ng_local = part.ng_per_rank[irank];
    part.nplane_local = part.nplane_per_rank[irank];

    // Alltoallv：我发 ns_local × 对方 z 层数；我收对方 stick 数 × 我的 z 层数。
    part.send_count.assign(nrank, 0);
    part.recv_count.assign(nrank, 0);
    for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
        part.send_count[jrank] = part.ns_local * part.nplane_per_rank[jrank];
        part.recv_count[jrank] = part.ns_per_rank[jrank] * part.nplane_local;
    }
    part.send_start = prefix_sums(part.send_count);
    part.recv_start = prefix_sums(part.recv_count);
    return part;
}

std::vector<std::size_t> descending_sticks(const std::vector<std::size_t>& stick_len) {
    std::vector<std::size_t> order(stick_len.size());
    for (std::size_t istick = 0; istick < stick_len.size(); ++istick) {
        order[istick] = istick;
    }
    // 等长时按 stick 序号（stable_sort），保证确定性。
    std::stable_sort(order.begin(), order.end(), [&stick_len](std::size_t lhs, std::size_t rhs) {
        return stick_len[lhs] > stick_len[rhs];
    });
    return order;
}

bool prefix_matches(const std::vector<std::size_t>& start, const std::vector<std::size_t>& count) {
    std::size_t acc = 0;
    for (std::size_t jrank = 0; jrank < start.size(); ++jrank) {
        if (start[jrank] != acc) {
            return false;
        }
        acc += count[jrank];
    }
    return true;
}

} // namespace

FftGridRankPartition build_fft_partition_balanced(const std::vector<std::size_t>& stick_len,
                                                  std::size_t ngrid_z, std::size_t nrank,
                                                  std::size_t irank) {
    std::vector<std::int32_t> owner(stick_len.size(), 0);
    std::vector<std::size_t> load(nrank, 0);
    std::vector<std::size_t> count(nrank, 0);
    for (const std::size_t istick : descending_sticks(stick_len)) {
        const std::size_t best = pick_least_loaded(load, count);
        owner[istick] = static_cast<std::int32_t>(best);
        load[best] += stick_len[istick];
        count[best] += 1;
    }
    return assemble(stick_len, owner, ngrid_z, nrank, irank);
}

FftGridRankPartition build_fft_partition_contiguous(const std::vector<std::size_t>& stick_len,
                                                    std::size_t ngrid_z, std::size_t nrank,
                                                    std::size_t irank) {
    const std::size_t ns_total = stick_len.size();
    const std::size_t base = ns_total / nrank;
    const std::size_t extra = ns_total % nrank;
    std::vector<std::int32_t> owner(ns_total, 0);
    std::size_t cursor = 0;
    for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
        const std::size_t width = base + (jrank < extra ? 1 : 0);
        for (std::size_t istep = 0; istep < width; ++istep) {
            owner[cursor] = static_cast<std::int32_t>(jrank);
            cursor += 1;
        }
    }
    return assemble(stick_len, owner, ngrid_z, nrank, irank);
}

FftGridRankPartition build_fft_partition_inherit(const std::vector<std::size_t>& stick_len,
                                                 const std::vector<std::int32_t>& parent_stick,
                                                 const FftGridRankPartition& smooth,
                                                 std::size_t ngrid_z, std::size_t nrank,
                                                 std::size_t irank) {
    assert(parent_stick.size() == stick_len.size());
    std::vector<std::int32_t> owner(stick_len.size(), 0);
    std::vector<std::size_t> load(nrank, 0);
    std::vector<std::size_t> count(nrank, 0);
    std::vector<std::size_t> pending;

    for (std::size_t istick = 0; istick < stick_len.size(); ++istick) {
        const std::int32_t parent = parent_stick[istick];
        if (parent >= 0 && static_cast<std::size_t>(parent) < smooth.ns_total) {
            const std::int32_t target = smooth.stick_owner[static_cast<std::size_t>(parent)];
            assert(target >= 0 && static_cast<std::size_t>(target) < nrank);
            owner[istick] = target;
            load[static_cast<std::size_t>(target)] += stick_len[istick];
            count[static_cast<std::size_t>(target)] += 1;
        } else {
            pending.push_back(istick);
        }
    }

    std::stable_sort(
        pending.begin(), pending.end(),
        [&stick_len](std::size_t lhs, std::size_t rhs) { return stick_len[lhs] > stick_len[rhs]; });
    for (const std::size_t istick : pending) {
        const std::size_t best = pick_least_loaded(load, count);
        owner[istick] = static_cast<std::int32_t>(best);
        load[best] += stick_len[istick];
        count[best] += 1;
    }
    return assemble(stick_len, owner, ngrid_z, nrank, irank);
}

bool is_fft_partition_valid(const FftGridRankPartition& part) {
    if (part.nrank == 0 || part.irank >= part.nrank) {
        return false;
    }
    const std::size_t nrank = part.nrank;
    if (part.stick_owner.size() != part.ns_total) {
        return false;
    }
    if (part.ns_per_rank.size() != nrank || part.ng_per_rank.size() != nrank ||
        part.nplane_per_rank.size() != nrank) {
        return false;
    }
    if (part.plane_start.size() != nrank || part.send_count.size() != nrank ||
        part.recv_count.size() != nrank || part.send_start.size() != nrank ||
        part.recv_start.size() != nrank) {
        return false;
    }

    // owner 值域与每 rank stick 计数
    std::vector<std::size_t> ns_counted(nrank, 0);
    for (const std::int32_t owner : part.stick_owner) {
        if (owner < 0 || static_cast<std::size_t>(owner) >= nrank) {
            return false;
        }
        ns_counted[static_cast<std::size_t>(owner)] += 1;
    }
    if (ns_counted != part.ns_per_rank) {
        return false;
    }

    // 每 rank 至少每 stick 一个平面波
    for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
        if (part.ng_per_rank[jrank] < part.ns_per_rank[jrank]) {
            return false;
        }
    }

    // 本 rank 本地量必须与 per-rank 表一致（两处信息冗余，靠本校验防漂移）
    if (part.ns_local != part.ns_per_rank[part.irank] ||
        part.ng_local != part.ng_per_rank[part.irank] ||
        part.nplane_local != part.nplane_per_rank[part.irank]) {
        return false;
    }

    // 前缀和
    if (!prefix_matches(part.plane_start, part.nplane_per_rank) ||
        !prefix_matches(part.send_start, part.send_count) ||
        !prefix_matches(part.recv_start, part.recv_count)) {
        return false;
    }

    // Alltoallv 计数公式（wave-0/01 §5.2）
    for (std::size_t jrank = 0; jrank < nrank; ++jrank) {
        if (part.send_count[jrank] != part.ns_local * part.nplane_per_rank[jrank]) {
            return false;
        }
        if (part.recv_count[jrank] != part.ns_per_rank[jrank] * part.nplane_local) {
            return false;
        }
    }
    return true;
}

} // namespace adm
