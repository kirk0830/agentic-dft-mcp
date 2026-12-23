#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace adm {

// T005（docs/design/type-register.md）：跨 rank 的 FFT 网格**划分数学**，stick 与 z-slab 合一。
// - 纯数据（零方法）：持连续整数表；不持 comm 句柄（T004）、不含物理量、不管理系数/场内存。
// - 每网格角色（光滑/密集）一实例；实例带 irank 视角：
//   *_local 与 send_*/recv_* 是"我"的量，其余表是池内全局表（各 rank 内容相同）。
// - 与 T001/T002 几何剖分严格区分：本类型是**跨 rank 并行划分**。
// - stick→owner 与 k 无关（wave-0/01 事实 §2.4），故 setup 期定死、SCF 全程不变。
struct FftGridRankPartition {
    std::size_t ns_total = 0; // 全局 stick 数（缩写 ns 已登记）
    std::size_t nrank = 0;    // 池内 rank 数；所有 per-rank 表宽度
    std::size_t irank = 0;    // 本实例视角的池内 rank

    std::vector<std::int32_t> stick_owner;    // [ns_total] stick → owner rank
    std::vector<std::size_t> ns_per_rank;     // [nrank] 每 rank stick 数
    std::vector<std::size_t> ng_per_rank;     // [nrank] 每 rank 平面波数
    std::vector<std::size_t> nplane_per_rank; // [nrank] 每 rank z 层数（z-slab 计数）
    std::vector<std::size_t> plane_start;     // [nrank] z-slab 起点（前缀和）

    // 倒→实 Alltoallv 计数（wave-0/01 §5.2）：我发 ns_local×对方 z 层数，收对方 stick 数×我 z
    // 层数。
    std::vector<std::size_t> send_count; // [nrank]
    std::vector<std::size_t> send_start; // [nrank] 前缀和
    std::vector<std::size_t> recv_count; // [nrank]
    std::vector<std::size_t> recv_start; // [nrank] 前缀和

    // 本 rank 本地量（= 相应 per-rank 表在 irank 处的值，debug 校验核对）。
    std::size_t ns_local = 0;
    std::size_t ng_local = 0;
    std::size_t nplane_local = 0;

    // ADR-0079 D1（type-register T005-a 扩展，用户 2026-12-23 确认）：以下两组是上面 size_t
    // 划分表的**只读派生表**（setup 一次构建、SCF 不变；单一真相源，禁第二套划分数学）。
    //
    // ① alltoallv 四计数/位移的 int 镜像：MPI 计数是 int，≤INT_MAX 的溢出检查
    //    （detail::checked_count 的 Release assert）从逐调用迁到 setup；热路径把本表直接交给
    //    comm_ops::alltoallv（零逐调用 size_t→int 转换/分配）。
    std::vector<std::int32_t> send_count_int; // [nrank]
    std::vector<std::int32_t> send_start_int; // [nrank] 前缀和
    std::vector<std::int32_t> recv_count_int; // [nrank]
    std::vector<std::int32_t> recv_start_int; // [nrank] 前缀和
    // ② per-stick cursor 序号表：stick_cursor[s] = 第 s 根 stick 在其 owner 的**升序 stick 表**
    //    内序号（即该 stick 的 local_row）。两方向语义相同 ⇒ 一份表覆盖双向；热路径读表替代
    //    逐调用递增的 nrank 长游标向量。常驻 O(ns_total)。
    std::vector<std::int32_t> stick_cursor; // [ns_total]
};

// setup 构建（ADR-0013：划分由 setup free function 产出，不与 buffer/索引捆绑）。
// 共同输入：stick_len[s] = 第 s 根 stick 的平面波数；ngrid_z = z 向网格点数；
//           nrank/irank = 池内 rank 数与本 rank（取 CommunicationDomain 的 size()/rank()）。
// 三者都只在 rank 本地算同一份全局表，故各 rank 得到一致结果。

// 负载感知贪心（默认）：stick 按长度降序，逐根交给当前累计平面波数最少的 rank。
FftGridRankPartition build_fft_partition_balanced(const std::vector<std::size_t>& stick_len,
                                                  std::size_t ngrid_z, std::size_t nrank,
                                                  std::size_t irank);

// 连续切段：按 stick 原序均分（只均衡 stick 数，不均衡平面波数）。
FftGridRankPartition build_fft_partition_contiguous(const std::vector<std::size_t>& stick_len,
                                                    std::size_t ngrid_z, std::size_t nrank,
                                                    std::size_t irank);

// 密集网格继承光滑网格映射：parent_stick[s] 给出密集 stick s 对应的光滑 stick 序号
// （-1 = 光滑网格没有的新 stick），继承其 owner 保证两套网格映射对齐；新 stick 按贪心填最空 rank。
FftGridRankPartition build_fft_partition_inherit(const std::vector<std::size_t>& stick_len,
                                                 const std::vector<std::int32_t>& parent_stick,
                                                 const FftGridRankPartition& smooth,
                                                 std::size_t ngrid_z, std::size_t nrank,
                                                 std::size_t irank);

// debug 校验（ADR-0013：一致性靠 setup sizing + 校验 free function，不靠捆绑）：
// 表宽、owner 值域、计数与前缀和、Alltoallv 公式、本地标量是否自洽，以及 ADR-0079 D1
// 派生表的不变量（int 镜像 == size_t 表、cursor 值域落在 owner 的 stick 计数内）。
// ns_counted 是 caller-owned 工作区（长 ≥ part.nrank；本函数清零后用，不分配；ADR-0079 D3）。
// 工作区不足或表不自洽一律返回 false（函数本身不抛）。
bool is_fft_partition_valid(const FftGridRankPartition& part, std::span<std::size_t> ns_counted);

} // namespace adm
