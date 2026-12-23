#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"

// wave-18/B1（ADR-0058 D4 阶段 B）：原子小盒 ↔ 实空间 slab 的跨 rank 数据交换。
// 计划表是全局 plain data（C++ 侧由 wire 帧/绑定入口装入：server/field_io.cpp 的
// parse_exchange_plan、bindings/parallel.cpp 的 BoxCommunicationPlan 构造），本文件只消费
// 计划并用 `comm_ops.h` 的 `alltoallv` 搬运（ADR-0011：通信操作一律 free function；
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

// 小盒通信计划（plain data）。
//
// 两张**全局输入表**（rank 无关：同一份表在所有 rank 一致 ⇒ 可经一帧下发全 rank）：
//   point_owner / point_offset。
//
// 追加**setup 一次派生的 alltoallv int 计数/位移表**（ADR-0079 D2，同 T005 int 镜像模式；
// type-register 审问：既有类型字段扩展、非新类型本体——plain 派生表示，由全局两表 + (nrank,
// irank) 经 derive_box_int_tables 一次构建、只读、SCF 不变）。本 rank 视角（send_*/recv_*
// 是"我"的量，沿 T005 irank 视角先例），两条交换方向各一组，MPI 计数是 int ⇒ 热路径零逐调用
// size_t→int 转换。
struct BoxCommunicationPlan {
    std::vector<std::int32_t> point_owner; // [npoint] 每点的 slab owner rank
    std::vector<std::size_t> point_offset; // [npoint] 每点在 owner slab 内的局部偏移

    // 正向 slab→小盒（exchange_slab_to_box）：发 = 每个 target 段长 owned_total（我持有的点数），
    // 收 = 每 owner 的持有点数。
    std::vector<std::int32_t> slab_box_send_count; // [nrank]
    std::vector<std::int32_t> slab_box_send_start; // [nrank] 前缀和
    std::vector<std::int32_t> slab_box_recv_count; // [nrank]
    std::vector<std::int32_t> slab_box_recv_start; // [nrank] 前缀和
    // 反向 小盒→slab（exchange_box_to_slab）：责任 rank = 全局点序 % nrank（每点恰一个 sender）。
    // 发[owner] = 我负责回送且 owner 是 owner 的点数；收[sender] = 我是 owner 且 sender
    // 回送的点数。
    std::vector<std::int32_t> box_slab_send_count; // [nrank]
    std::vector<std::int32_t> box_slab_send_start; // [nrank] 前缀和
    std::vector<std::int32_t> box_slab_recv_count; // [nrank]
    std::vector<std::int32_t> box_slab_recv_start; // [nrank] 前缀和
};

// int 派生表构建（setup 一次；ADR-0079 D2）：nrank = 池内 rank 数、irank = 本 rank 视角。
// 从 point_owner + 责任规则（全局点序 % nrank）派生上表 8 张 int 表；≤INT_MAX 的溢出检查
// （detail::checked_count 的 Release assert）在这里承担。单一真相源：两方向公式只在本函数写一次
// （与交换语义同源，禁第二套映射数学）。调用方在 plan 构建后、exchange_* 之前调用一次。
// 返回 false = 输入不自洽（nrank == 0、irank 越界、两全局表不等长或 point_owner 越界）：
// wire/外部输入路径须以此拒绝坏请求（BAD_REQUEST），不靠 assert 打死进程；此时派生表不可用。
bool derive_box_int_tables(BoxCommunicationPlan& plan, std::size_t nrank, std::size_t irank);

// 计划自洽校验（ADR-0013：一致性靠校验 free function，不靠捆绑）：
// 两表等长、box_offsets 是 0 起的前缀和且末项等于点数、owner 值域、offset 不超出 owner slab，
// 以及 ADR-0079 D2 的 int 派生表不变量（表宽 = nrank、前缀和自洽、总量与 owner 点数一致）。
// 前置：plan 的 int 派生表已由 derive_box_int_tables 建好（未建 ⇒ 表宽不符，返回 false）。
bool is_box_plan_valid(const BoxCommunicationPlan& plan, const FftGridRankPartition& slab_part,
                       std::span<const std::size_t> box_offsets) noexcept;

// 正向：slab → 小盒（每 rank 取回**全部盒**的拼接值；`box_buffer` 至少 npoint 元素）。
// 前置：`comm.size() == slab_part.nrank`、`comm.rank() == slab_part.irank`、
// `wfn_slab.size() == nplane_local · ns_total`、计划自洽（assert；debug 构建）。
// `scratch_cursor`（长 ≥ nrank）是 caller-owned 的归位游标工作区（ADR-0079 P3：热路径零分配；
// 初值/递增规则不变——函数内按 plan.slab_box_recv_start 初始化，调用方不需预清零）。
void exchange_slab_to_box(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> wfn_slab,
                          std::span<std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets,
                          std::span<std::size_t> scratch_cursor);

// 反向：小盒 → slab（**累加语义 `+=`**；重叠盒共享偏移自动累加；`wfn_slab` 不预清零）。
// `box_buffer` = 全盒拼接值（每 rank 同一份，至少 npoint 元素）；`wfn_slab` 为输出。
// `scratch_cursor`（长 ≥ nrank）是 caller-owned 游标工作区：发送装填与接收累加两阶段**串行
// 复用同一 span**（send 阶段的 cursor 在 alltoallv 前已用完；两阶段各自按 plan 起点初始化）。
void exchange_box_to_slab(const CommunicationDomain& comm, const FftGridRankPartition& slab_part,
                          const BoxCommunicationPlan& plan,
                          std::span<const std::complex<double>> box_buffer,
                          std::span<const std::size_t> box_offsets,
                          std::span<std::complex<double>> wfn_slab,
                          std::span<std::size_t> scratch_cursor);

} // namespace adm
