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

// ADR-0013 分层的 scf 层（实空间物理量）：本头在 fft 层（wave-3/02 单带 3-pass FFT）之上组装
// **实空间电荷密度内核** calc_rho_from_wfc（单 k、逐带循环），对应 Python 参考
// `python/adm/scf/density.py::calc_rho_from_wfc`（ADR-0017：先 Python 验证再下沉）。
//
// 物理定义（与 Python 逐字一致，RULES §5 单位 Hartree/Bohr）：
//   ψ_i(r) = fft_g_to_grid(wfc_i) / √volume        （fft_g_to_grid = npt·ifftn，见 fft_kernel.h）
//   ρ(r)   = Σ_i occ_i · |ψ_i(r)|²                  （occ 含自旋简并；闭壳层单带常取 2）
// 输出 ρ 单位为 Bohr⁻³；归一化 Σ_r ρ·dV = Σ_i occ_i（dV = volume/npt）。
//
// 单一规范索引序（ADR-0013，与 T003/wave-3/01/02 同一套，不允许第二种）：
//   ρ 输出与 ψ slab 都是 [iz][iy][ix]、x 最快、本 rank 长 npt_loc = nplane_local·nx·ny；
//   wfc 系数是 T003 本地系数序 [local ig]（球内、owner=本 rank），
//   与 fft_g_to_grid 的 field_g 逐行同序。
//
// 内存生命周期（ADR-0019 第一原则）：
//   - FFT
//   plan/scratch（slab_work/stick_work/send_buf/recv_buf）由调用方预分配并**跨带、跨调用复用**；
//     逐带循环只做 fftw_execute，**热路径零每次 plan 重建/大数组分配**。
//   - |ψ_i|² 直接在本 rank 的 slab_work 上部累积（ψ 由 fft_g_to_grid 写回
//   slab_work，再原位读平方），
//     额外零缓冲。
//   - ρ 输出由调用方预分配。

namespace adm {

// 由本 rank 的球内波函数系数逐带累积实空间电荷密度 ρ(r)=Σ_i occ_i|ψ_i(r)|²（单 k）。
//
// 参数（cd/part/map/ngrid/stick_columns 五组与 fft_g_to_grid 同义同序，便于调用方对接）：
//   cd             池内通讯域（T004；size()/rank() 必须等于 T005 的 nrank/irank）
//   part           跨 rank 划分数学（T005）
//   map            T003 映射：本 rank 球内系数的 g_index_fft（stick 位置）与计数。**单带单 k**：
//                  map.nk 必须为 0 或 1（与 fft_g_to_grid 同一约束）；nb 由 occupation.size() 给。
//   ngrid_x/y/z    FFT 网格维度
//   stick_columns  球内 stick 的 (ix,iy) 表（ns_total·STICK_COLUMN_STRIDE，升序排棒）
//   wfc_g          本 rank 球内波函数系数，**(nb, ngmax) 行主序**（T003 布局）：
//                  第 ib 带在 [ib*ngmax, ib*ngmax+ng_per_k[0])，行内与 field_g 同序。
//   occupation     各带占据数(nb,)；**nb 即本参数长度**，须各 rank 一致（逐带集合语义）。
//   volume         晶胞体积（Bohr³，>0）；ψ 除 √volume，ρ 因之 Bohr⁻³。
//   rho            输出实空间密度 slab（长 npt_loc = nplane_local·nx·ny，Bohr⁻³，double 实）。
//   slab_work      FFT 工作缓冲（长 nplane_local·nx·ny，**须就是 make_fft_plans 用的那个**）；
//                  逐带被复用为 ψ 输出（原位取 |ψ|²），故非 const。
//   stick_work     倒空间工作缓冲（长 ns_local·nz，同上）
//   send_buf/recv_buf  转置 scratch（长 ≥ max(ns_total·nplane_local, ns_local·nz)）
//   plans          make_fft_plans 建好的 plan 缓存（只读，故意 const）
//   taken_scratch/locals_scratch/count_scratch  布局校验工作区（caller-owned、setup 定尺复用；
//                  契约同 fft_kernel.h，ADR-0079 D3：逐带热路径零校验分配）
//
// 逐带集合语义：每一带都调用一次 fft_g_to_grid（内部一次 alltoallv），**所有 rank 逐带一起进**
// （零本地系数的 rank 也进；nb 各 rank 一致，集合前提成立）。空 nb 时各 rank 同时不进入=安全。
// |ψ_i|² 的占据加权在本地 slab 格点上完成，无额外通信。P == 1 走 FFT 的 memcpy 平凡分支。
void calc_rho_from_wfc(const CommunicationDomain& cd, const FftGridRankPartition& part,
                       const PlanewaveParallelMapping& map, std::size_t ngrid_x,
                       std::size_t ngrid_y, std::size_t ngrid_z,
                       std::span<const std::int32_t> stick_columns,
                       std::span<const std::complex<double>> wfc_g,
                       std::span<const double> occupation, double volume, std::span<double> rho,
                       Buffer<std::complex<double>>& slab_work,
                       Buffer<std::complex<double>>& stick_work,
                       Buffer<std::complex<double>>& send_buf,
                       Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
                       std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
                       std::span<std::size_t> count_scratch);

// 原子赝密度叠加的**倒空间**价电子密度（SCF 初始猜测；核单-κ 形，多物种由驱动层逐物种求和，
// MS-04 已交付），对应 Python 参考
// `python/adm/scf/density.py::calc_rho_from_atomic`：
//
//   ρ(G) = radial_sum(G) · S(G) / Ω，radial_sum(G) = Σ_k rhoatom_k·grid_weights_k·j₀(G·r_k)
//
// 输入：g_norm[npt] |G|（Bohr⁻¹）、structure_factor[npt] S(G)（calc_structure_factor 的负相位
// 输出）、grid_radius/grid_weights[nmesh] UPF 径向网格 r 与积分权重 rab（Bohr）、
// rhoatom[nmesh] UPF 的 4πr²ρ（Bohr⁻¹）、volume Ω（Bohr³，>0）。
// 输出：rho_g[npt] complex128（Bohr⁻³）。G=0 无特殊处理：j₀(0)=1、radial_sum(0)=z_valence、
// S(0)=natom ⇒ ρ(0)=z_valence·natom/Ω 自然涌现。
// scratch：integrand[nmesh]（权重折入的被积函数）与 radial_sum[npt] 全由调用方预分配并跨调用
// 复用，内核零堆分配；径向变换是 calc_radial_bessel_transform(l=0) 的逐 q O(1) 求和（禁物化
// (npt, nmesh) 稠密 j₀ 表）。**无 comm 参数**：各 rank 只算自己的 G 行（含 npt==0 / nmesh==0
// 的退化情形）。逐物种求和与 fft_g_to_grid 属驱动层，不在本核。
//
// 不变量（debug 断言）：g_norm/structure_factor/radial_sum/rho_g 同长；grid_radius/
// grid_weights/rhoatom/integrand 同长；volume > 0。
void calc_rho_from_atomic(std::span<const double> g_norm,
                          std::span<const std::complex<double>> structure_factor,
                          std::span<const double> grid_radius, std::span<const double> grid_weights,
                          std::span<const double> rhoatom, double volume,
                          std::span<double> integrand, std::span<double> radial_sum,
                          std::span<std::complex<double>> rho_g);

// NLCC 芯密度叠加的**倒空间**电荷密度 ρ_core(G)（核单-κ 形，多物种由驱动层求和（MS-04 已交付）；
// 只进 XC，不进 Hartree/电子数），
// 对应 Python 参考 `python/adm/scf/density.py::calc_rho_from_core`。**6b 的薄包装**：
//
//   radial_density = 4π·r²·core_radial   （体密度 ρ_c → PP_RHOATOM 的 4πr²ρ 径向密度）
//   ρ_core(G)      = calc_rho_from_atomic(g_norm, S, grid_radius, grid_weights, radial_density, Ω)
//                  = radial_sum(G)·S(G)/Ω
//
// 输入：g_norm[npt] |G|（Bohr⁻¹）、structure_factor[npt] S(G)（calc_structure_factor 的负相位
// 输出）、grid_radius/grid_weights[nmesh] UPF 径向网格 r 与积分权重 rab（Bohr）、
// core_radial[nmesh] UPF 的 **PP_NLCC 体密度 ρ_c（Bohr⁻³，不含 4πr²；nlcc=None 时调用方不得
// 调用本核）**、volume Ω（Bohr³，> 0）。
// 输出：rho_g[npt] complex128（Bohr⁻³）。**不归一化**：4π∫r²ρ_c dr（有效部分芯电荷 N_eff，Si TM
// 约 1.6976，不是 z_valence）是赝势设计值，缩放会改 XC 泛函的输入密度。G=0 无特殊处理：
// ρ_core(0)=N_eff·natom/Ω 自然涌现。
// 4πr² 预乘在本核（Python 侧只交原始体密度）：radial_density[k]=4π·grid_radius[k]²·core_radial[k]。
// scratch：radial_density[nmesh]、integrand[nmesh]、radial_sum[npt] 全由调用方预分配并跨调用
// 复用，内核零堆分配（委托 calc_rho_from_atomic）。**无 comm 参数**：各 rank 只算自己的 G 行
// （含 npt==0 / nmesh==0 的退化情形）。逐物种求和 / fft_g_to_grid / ρ_core 只进 XC 的注入口径
// 属驱动层，不在本核。
//
// 不变量（debug 断言）：g_norm/structure_factor/radial_sum/rho_g 同长；grid_radius/
// grid_weights/core_radial/radial_density/integrand 同长；volume > 0。
void calc_rho_from_core(std::span<const double> g_norm,
                        std::span<const std::complex<double>> structure_factor,
                        std::span<const double> grid_radius, std::span<const double> grid_weights,
                        std::span<const double> core_radial, double volume,
                        std::span<double> radial_density, std::span<double> integrand,
                        std::span<double> radial_sum, std::span<std::complex<double>> rho_g);

} // namespace adm
