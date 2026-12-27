#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <fftw3.h>
#include <span>

#include "adm/core/buffer.h"
#include "adm/parallel/communication_domain.h"
#include "adm/parallel/fft_grid_rank_partition.h"
#include "adm/pw/planewave_parallel_mapping.h"

// ADR-0013 分层的 fft 层：本头在其下层原语（slab↔stick 转置，wave-3/01）之上组装
// **单带 3-pass FFT 内核**（wave-0/01 §5.3 的变换序）。
//
// 变换序与归一化（与 Python 参考逐字一致，ADR-0017：先 Python 验证再下沉）：
//   正向 field_grid → field_g：平面内 (x,y) 批量变换 → 转置（slab→stick）→ z 批量 1D
//                              → 按 T003 g_index_fft 取球内系数并**除以 npt**
//                              （即 field_G = fftn(field_r)/npt）。
//   逆向 field_g → field_grid：镜像 = 球内系数散射 → z 批量 1D 逆 → 转置（stick→slab）
//                              → 平面内 (x,y) 批量变换逆，**不再乘 npt**。
// FFTW 的 FORWARD/BACKWARD 都不含 1/n 归一，故“平面内一次 + z 一次 + /npt”恰等于 fftn/npt，
// “两次逆向”恰等于 npt·ifftn = Σ_G field_G e^{iG·r}（Python 的 npt·ifftn 同一件事）。
// npt = ngrid_x·ngrid_y·ngrid_z（全局，与本 rank 持有多少格点无关）。
//
// 平面内为什么用一次 rank=2 的批量 plan 而不是 x、y 两次 rank=1（这是本层唯一一处偏离
// “每轴一个批量 1D”的地方，理由是排布本身不允许）：
//   FFTW 的批量（stride/dist）只能表达“块起点等差”的一维批。slab 里 x 的块起点步长 nx
//   （idist=nx）、z 的块起点步长 nz（idist=nz）都是等差，可批；而 y 的块起点是
//   iz·nx·ny + ix，同一平面内步长 1、跨平面步长 nx·ny，**不是等差**，任何单一 (istride,
//   idist, howmany) 都无法同时覆盖 ix 与 iz 两个方向（硬套会越界踩内存）。可行方案只有
//   “每平面一个 plan”/“new-array execute 逐平面换指针（依赖对齐不被破坏）”/“平面内 rank=2 批”。
//   选第三种：一个 plan 覆盖全部平面，零对齐假设、plan 数最少、setup 期建一次即可复用；
//   数学上 (x,y) 两次可分离变换与 rank=2 变换同一结果（变换序可交换）。

//
// 单一规范索引序（ADR-0013，与 T003/wave-3/01 同一套，不允许第二种）：
//   实空间 z-slab 布局 [iz][iy][ix]，x 最快，本 rank 长 npt_loc = nplane_local·(nx·ny)；
//   倒空间 stick 布局 [local_row][iz]，iz 最快，本 rank 长 ns_local·nz；
//   field_g 布局 [nk][ngmax]（T003 行主序），本 rank 有效行宽 ng_per_k[ik]。
// 注意 Python 串行 numpy 的 reshape(nx,ny,nz) C 序是 z 最快——那是**另一排列**，本层的
// 对照基准是 Python wave-2/22 的 mpi 参考（同一 slab 序）与 serial 参考换序后的结果，
// 不是直接拿串行展平数组逐位比（docs/design/python-scf-flow.md §3.16）。
//
// 内存生命周期（ADR-0019 第一原则，本层最要紧的一条）：
//   - FFTW plan 创建昂贵 → 由 make_fft_plans 在 **setup 期建一次、跨调用复用**；
//     热路径（fft_grid_to_g / fft_g_to_grid）只做 fftw_execute，**零每次 plan 创建**。
//   - FFT 工作缓冲与转置 send/recv 由调用方**预分配并跨调用复用**（Buffer，T006），
//     热路径**零每次大数组分配**。
//   - plan 与它建在其上的两个工作缓冲**地址绑定**（FFTW 把数组地址烘进 plan）：同一份
//     plans 必须配同一对 slab_work/stick_work。换缓冲须重新 make_fft_plans。
//   - FFTW 线程数由 init_fft_threads 在 setup 期串行配置（全局 planner；plan 创建本身非线程安全），
//     配置后创建的 plan 执行期多线程；MPI 进程隔离使各 rank 各自配置互不干扰。

namespace adm {

// plan 缓存的槽位数：2 个变换段（平面内 (x,y) 的 rank=2 批、z 的 rank=1 批）× 2 个方向 = 4。
// 槽位下标固定为 正向平面内=0、正向 z=1、逆向平面内=2、逆向 z=3。本卡用 Buffer<fftw_plan>（T006）
// 承载句柄，不新建 plan 缓存类型（ADR-0010 门禁：plain 句柄够用则不造类型；
// 见 docs/design/type-register.md 的实现偏离记录）。
inline constexpr std::size_t FFT_PLAN_COUNT = 4;

// setup 期建立 4 个 plan（正向/逆向 × 平面内/z），跨调用复用（ADR-0019）。
//
// 参数（ADR-0009：free function + 独立参数，不聚合）：
//   ngrid_x/y/z    FFT 网格维度（per-axis，与 T003 g_miller_index 同一网格）
//   nplane_local   本 rank 的 z 层数（T005 nplane_local）
//   ns_local       本 rank 的球内 stick 数（T005 ns_local）
//   slab_work      实空间工作缓冲，长 nplane_local·ngrid_x·ngrid_y；**plan 绑定其地址**
//   stick_work     倒空间工作缓冲，长 ns_local·ngrid_z；**plan 绑定其地址**
//   plans          长 FFT_PLAN_COUNT 的句柄槽位（调用方持有并跨调用复用）
//
// howmany 为 0 的方向（如本 rank 一根球内 stick 都没有 → ns_local==0 的 z 方向）存 nullptr，
// 对应方向在变换里被跳过；这使“零棒 rank”不必特判调用点。重复调用会先释放旧 plan 再重建，
// 故同一 Buffer 重建不泄漏（析构前须调 destroy_fft_plans，否则 plan 泄漏到进程结束）。
void make_fft_plans(std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                    std::size_t nplane_local, std::size_t ns_local,
                    Buffer<std::complex<double>>& slab_work,
                    Buffer<std::complex<double>>& stick_work, Buffer<fftw_plan>& plans);

// 释放 4 个槽位里的 plan（fftw_destroy_plan）并置空；可安全重复调用。
void destroy_fft_plans(Buffer<fftw_plan>& plans) noexcept;

// 转置 scratch 最小长度：两向复用，max(ns_total·nplane_local,ns_local·ngrid_z)。
std::size_t fft_transpose_scratch_count(const FftGridRankPartition& part,
                                        std::size_t ngrid_z) noexcept;

// debug 校验（ADR-0013：一致性靠 setup sizing + 校验 free function，不靠捆绑）：
// 内核侧契约 = 转置层布局（is_transpose_layout_valid）+ 单带单 k（nk ∈ {0,1}，nk==0 仅当本
// rank 无本地系数）+ 每 rank 至少一个 z 平面（nrank ≤ nz，与 Python 参考的前置条件一致）。
// 转置层不查 nk/nz≥nrank（它与 k 无关），故这两条由本函数补。
// count_scratch：caller-owned owner 计数工作区（长 ≥ part.nrank；ADR-0079 D3）。
bool is_fft_kernel_valid(const FftGridRankPartition& part, const PlanewaveParallelMapping& map,
                         std::size_t ngrid_x, std::size_t ngrid_y, std::size_t ngrid_z,
                         std::span<std::size_t> count_scratch) noexcept;

// 实空间网格场 → 倒空间系数，field_G = fftn(field_r)/npt（单带单 k）。
//
// 参数（cd/part/map/ngrid/stick_columns 五组与 wave-3/01 转置同义同序，便于调用方对接）：
//   cd             池内通讯域（T004；size()/rank() 必须等于 T005 的 nrank/irank）
//   part           跨 rank 划分数学（T005）：计数、棒归属、本 rank z 层区间
//   map            T003 映射：本 rank 球内系数的 g_index_fft（stick 位置）与计数。
//                  **单带单 k**：nk 必须为 1（map.nk == 0 仅允许出现在本 rank 无任何本地
//                  系数的退化情形，此时 ng_local==0）；批量带 / 多 k 归后续卡。
//   ngrid_x/y/z    FFT 网格维度
//   stick_columns  球内 stick 的 (ix,iy) 表（ns_total·STICK_COLUMN_STRIDE，升序排棒）
//   field_grid     输入实空间场（本 rank slab，长 nplane_local·nx·ny）
//   field_g        输出本 rank 的球内 G 系数（长 ≥ nk·ngmax；球外系数按基组约定恒 0，不输出）
//   slab_work      FFT 工作缓冲（长 nplane_local·nx·ny，**须就是 make_fft_plans 用的那个**）
//   stick_work     倒空间工作缓冲（长 ns_local·nz，**同上**）
//   send_buf/recv_buf  转置 scratch（两方向复用，长 ≥ max(ns_total·nplane_local, ns_local·nz)）
//   plans          make_fft_plans 建好的正向 plan 缓存（只读，故意 const：热路径不可能重建 plan）
//   taken_scratch/locals_scratch/count_scratch  布局校验工作区（caller-owned、setup 定尺复用；
//                  契约同 is_transpose_layout_valid，ADR-0079 D3：热路径零校验分配）
//
// 集合语义：转置内部收发一次 alltoallv，**所有 rank 无条件进**（零棒 rank 也进，否则死锁；
// 集合前提由转置层保证，本层不额外加分支）。空网格（ns_total==0 或 nz==0）是各 rank 同时
// 退出的唯一例外。P == 1 走 memcpy 平凡分支，不产生任何 MPI 调用（与串行逐位相同）。
void fft_grid_to_g(const CommunicationDomain& cd, const FftGridRankPartition& part,
                   const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
                   std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
                   std::span<const std::complex<double>> field_grid,
                   std::span<std::complex<double>> field_g, Buffer<std::complex<double>>& slab_work,
                   Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
                   Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
                   std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                   std::span<std::size_t> count_scratch);

// 倒空间系数 → 实空间网格场，field_r = npt·ifftn(field_G)（单带单 k；fft_grid_to_g 的逆）。
//
// 与正向只差数据方向与 plan 槽位（逆向 2..3）：参数逐项同义。field_g 的球内系数按 T003
// g_index_fft 散射进 stick 缓冲，**球外系数补 0**（基组约定），故输出含全部格点。
// 归一化：三次 FFTW_BACKWARD 无归一即 npt·ifftn，**不再乘 npt**（Python 参考逐字一致）。
void fft_g_to_grid(const CommunicationDomain& cd, const FftGridRankPartition& part,
                   const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
                   std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
                   std::span<const std::complex<double>> field_g,
                   std::span<std::complex<double>> field_grid,
                   Buffer<std::complex<double>>& slab_work,
                   Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
                   Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
                   std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                   std::span<std::size_t> count_scratch);

} // namespace adm
