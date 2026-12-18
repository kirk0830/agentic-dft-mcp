#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"

// wave-18/B1（ADR-0058 D4 阶段 B）：原子小盒 ↔ 实空间 slab 的跨 rank 数据交换。
// 计划由 Python 构建（`adm.session._mpi.box_comm.build_box_communication_plan`），本文件只
// 消费计划并用 `comm_ops.h` 的 `alltoallv` 搬运（ADR-0011：通信操作一律 free function；
// 禁在 Python 侧通信，禁新建通信原语）。
//
// 布局（与 density 实空间 slab 同口径，见 T005 `partition_density()`）：
//   - 串行（density）实空间缓冲：z 为外层、平面内 x 最快（`plane·nx·ny + iy·nx + ix`）；
//     rank 序拼接的 z-slab 即全局串行缓冲。本 rank slab 长 = `nplane_local · ns_total`
//     （density 划分的 `ns_total = nx·ny`）。
//   - 小盒点是**全局点序**（box 升序 → 盒内格点序）的拼接 buffer；`box_offsets`（长
//     nbox+1）给出每盒起止。
//   - 每个小盒点 p 的两张表：`point_owner[p]` = 该点的 slab owner rank；
//     `point_offset[p]` = 该点在其 owner slab 内的局部偏移。
//
// 交换语义（两端都只经 `alltoallv`）：
//   - `exchange_slab_to_box`（正向）：slab → 小盒，**每个 rank 得到全部盒的值**（拼接序 =
//     全局点序）。每个 slab owner 把自己持有的点复制给所有 rank；P=1 退化为平凡拷贝。
//   - `exchange_box_to_slab`（反向，**累加语义 `+=`**）：小盒 → slab。为避免 P 份重复累加，
//     每个小盒点在反向只由**唯一一个 rank** 负责回送（责任 rank = 全局点序 `p % nrank`）；
//     重叠盒共享同一 slab 偏移 ⇒ 累加自然发生。
namespace adm {

// 小盒通信计划（plain data、**rank 无关**：同一份表在所有 rank 一致 ⇒ 可经一帧下发全 rank）。
struct BoxCommunicationPlan {
    std::vector<std::int32_t> point_owner; // [npoint] 每点的 slab owner rank
    std::vector<std::size_t> point_offset; // [npoint] 每点在 owner slab 内的局部偏移
};

// 计划自洽校验（ADR-0013：一致性靠校验 free function，不靠捆绑）：
// 两表等长、box_offsets 是 0 起的前缀和且末项等于点数、owner 值域、offset 不超出 owner slab。
bool is_box_plan_valid(const BoxCommunicationPlan& plan, const FftGridRankPartition& slab_part,
                       std::span<const std::size_t> box_offsets) noexcept;

// 正向：slab → 小盒（每 rank 取回**全部盒**的拼接值；`box_buffer` 至少 npoint 元素）。
// 前置：`comm.size() == slab_part.nrank`、`comm.rank() == slab_part.irank`、
// `wfn_slab.size() == nplane_local · ns_total`、计划自洽（assert；debug 构建）。
void exchange_slab_to_box(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> wfn_slab,
                          std::span<std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets);

// 反向：小盒 → slab（**累加语义 `+=`**；重叠盒共享偏移自动累加；`wfn_slab` 不预清零）。
// `box_buffer` = 全盒拼接值（每 rank 同一份，至少 npoint 元素）；`wfn_slab` 为输出。
void exchange_box_to_slab(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets,
                          std::span<std::complex<double>> wfn_slab);

} // namespace adm
