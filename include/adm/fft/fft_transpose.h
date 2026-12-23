#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

// ADR-0013 分层的 fft 层：只放 FFT 工作缓冲的布局约定与重分布原语。
// 本头只有 slab↔stick **转置**（纯重排，无任何 1D 变换）；x/y/z 批量 1D FFT 在其上另行组装。
namespace adm {

// 每根球内 stick 的网格列坐标 (ix, iy) 占两个 int32：stick_columns[istick*2] = ix、
// stick_columns[istick*2+1] = iy（与 T003 g_miller_index 的三元组同一表示惯例）。
inline constexpr std::size_t STICK_COLUMN_STRIDE = 2;

// 两套分布与**单一规范索引序**（ADR-0013；wave-0/01 §5.1/§5.3 的事实，记号沿用该报告）：
//
// - 实空间 z-slab：z 方向连续切（T005 nplane_per_rank/plane_start）。布局 [iz][iy][ix]，
//   **x 最快**：同一 z 平面内 flat = iy*ngrid_x + ix（一根 stick 的列偏移），
//   跨平面每层加 npt_plane = ngrid_x*ngrid_y；本 rank slab 长 npt_loc = nplane_local*npt_plane。
// - 倒空间 z-pencil（stick）：整条 (ix,iy) 棒归一个 rank，布局 [local_row][iz]，
//   flat = local_row*ngrid_z + iz，其中 local_row 是**本 rank 内**按全局 stick 序号升序的棒序
//   （与 T003 g_index_fft = stick*ngrid_z+iz 同一索引序）。
//
// 全局 stick 序号 = ix*ngrid_y + iy（与已逐位验证的 Python 参考 wave-2/22 一致）；本原语只收
// **球内** stick，按全局序号升序排成 0..ns_total-1，其 (ix,iy) 由 stick_columns 给出。
//
// **只传球内 stick**：球内没有任何 iz 的 (ix,iy) 整列不进通信（球外 G 系数按基组约定恒 0），
// 故通信量是 Σns·nz 而不是 npt —— 这是精确丢弃，不是近似。
//
// 球内系数的 scatter/gather（T003 g_index_fft/g_index_grid，每 k 截断）**不在本层**：
// 转置与 k 无关（stick→owner 与 k 无关，wave-0/01 §2.4），k 过滤由 3-pass FFT 组装时做。

// debug 校验（ADR-0013：一致性靠 setup sizing + 校验 free function，不靠捆绑）。
// 核对：T005 划分自洽、T003 映射自洽、stick_columns 尺寸/值域/无重复列/按全局棒号严格升序、
// 以及 T003 与本地 slab 索引序一致——对每个 k 的每条本地系数，
// g_index_grid == 列偏移(该系数所在本地棒) + iz*npt_plane（这正是 x 最快 / z 最快混淆的检测点）。
// 空映射（nk == 0）合法：转置与 k 无关。
//
// 校验工作区（ADR-0079 D3：caller-owned、setup 定尺复用、校验腿零分配）：
//   taken_scratch   每网格列的占用表，长 ≥ ngrid_x·ngrid_y（char，元素只用 0/1）
//   locals_scratch  本 rank 棒序表（全局棒号升序），长 ≥ part.ns_local
//   count_scratch   传给 is_fft_partition_valid 的 owner 计数工作区，长 ≥ part.nrank
// 任一工作区不足、或任一不变量不成立 ⇒ 返回 false（本函数不分配、不抛）。
bool is_transpose_layout_valid(const PlanewaveParallelMapping& map,
                               const FftGridRankPartition& part, std::size_t ngrid_x,
                               std::size_t ngrid_y, std::size_t ngrid_z,
                               std::span<const std::int32_t> stick_columns,
                               std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                               std::span<std::size_t> count_scratch);

// 转置（每方向恰好一次 alltoallv，计数取自 T005，见下方“计数方向”）：
//
//   slab → stick：实空间 z-slab 布局 → 倒空间 z-pencil 布局。
//   stick → slab：逆方向；球外整列**回填 0**（基组约定球外系数恒 0，与串行语义逐位一致）。
//
// 参数（ADR-0009：free function + 独立参数，不聚合）：
//   cd            池内通讯域（T004；size()/rank() 必须等于 T005 的 nrank/irank）
//   part          跨 rank 划分数学（T005），提供计数/前缀和/棒归属
//   map           T003 映射；**仅 debug 期**用于索引序一致性断言，NDEBUG 下零成本
//   ngrid_x/y/z   FFT 网格维度（per-axis，与 T003 g_miller_index 同一网格）
//   stick_columns 球内 stick 的 (ix,iy) 表，长 ns_total*STICK_COLUMN_STRIDE，升序排棒
//   slab / stick  数据指针（本 rank 局部），长度分别须为 nplane_local*npt_plane 与
//                 ns_local*ngrid_z（不符即断言失败）
//   send_buf/recv_buf  调用方**预分配并跨调用复用**的 scratch（ADR-0019：热路径零每次大数组
//                 分配）。两方向的发送/接收总长互为交换，故两个 Buffer 都按
//                 max(ns_total*nplane_local, ns_local*ngrid_z) 预分配即可同时服务两个方向。
//   taken_scratch/locals_scratch/count_scratch  布局校验工作区（同 is_transpose_layout_valid
//                 的三张表；caller-owned、setup 定尺复用）。ADR-0079 已闭合旧「每次调用分
//                 配 nrank 长游标表 + alltoallv 逐调用 size_t→int 转换」的 minor 注记：
//                 游标改读 T005 的 per-stick cursor 序号表，计数直传 T005 的 int 镜像
//                 （见 ADR-0079 D1/D3）——本函数热路径项目侧零分配。
//
// 计数方向（wave-0/01 §5.2；T005 的 send_*/recv_* 是“倒→实”即 stick→slab 方向）：
//   stick → slab：send_count[ip] = ns_local*nplane[ip]、recv_count[ip] = ns[ip]*nplane_local
//                 —— 直接用 part.send_count / part.recv_count。
//   slab → stick：两方向计数互换 —— 传 part.recv_count 作发送计数、part.send_count 作接收计数。
//                 这不是另一套公式，而是同一对表的换向读法。
//
// 块序（各 rank 一致，是正确性的前提）：
//   发给 ip 的块 = 对方的棒升序 × 我的平面升序（slab→stick）／我的棒升序 × 对方平面升序
//   （stick→slab）；从 ip 收到的块同理以“收方视角”排列。自收自发块（ip == 本 rank）也进
//   计数、走同一次 alltoallv（T005 计数本就含对角项），无需另开本地拷贝分支。
//
// 集合语义（wave-2/22 抓修的关键坑）：只要还有数据要动（ns_total>0 且 ngrid_z>0，两个条件各
// rank 相同、全局一致），本函数就**无条件**调用 alltoallv —— 即使本 rank 发送/接收计数全 0
// （一个球内棒都分不到）也必须进集合操作，否则死锁。空网格是各 rank 同时退出的唯一例外。
//
// P == 1：comm_ops 的 nrank==1 平凡分支是纯本地拷贝，**不产生任何 MPI 调用**（与串行逐位相同）。
void transpose_slab_to_stick(const CommunicationDomain& cd, const FftGridRankPartition& part,
                             const PlanewaveParallelMapping& map, std::size_t ngrid_x,
                             std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<const std::int32_t> stick_columns,
                             std::span<const std::complex<double>> slab,
                             std::span<std::complex<double>> stick,
                             Buffer<std::complex<double>>& send_buf,
                             Buffer<std::complex<double>>& recv_buf, std::span<char> taken_scratch,
                             std::span<std::size_t> locals_scratch,
                             std::span<std::size_t> count_scratch);

void transpose_stick_to_slab(const CommunicationDomain& cd, const FftGridRankPartition& part,
                             const PlanewaveParallelMapping& map, std::size_t ngrid_x,
                             std::size_t ngrid_y, std::size_t ngrid_z,
                             std::span<const std::int32_t> stick_columns,
                             std::span<const std::complex<double>> stick,
                             std::span<std::complex<double>> slab,
                             Buffer<std::complex<double>>& send_buf,
                             Buffer<std::complex<double>>& recv_buf, std::span<char> taken_scratch,
                             std::span<std::size_t> locals_scratch,
                             std::span<std::size_t> count_scratch);

} // namespace adm
