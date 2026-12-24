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

// ADR-0013 分层的 scf 层（GGA 所需的空间导数与代数量）：本头在 fft 层（wave-3/02 单带
// 3-pass FFT）之上组装 **GGA 的梯度/散度/通量**，对应 Python 参考
// `adm.scf.planewave.calc_grid_gradient` / `calc_grid_divergence` 与
// `adm.scf.potential.calc_exc_vxc_gga_libxc` 里的 σ / 通量两行（ADR-0017：先 Python 验证再下沉）。
//
// 为什么单独一个头而不是塞进 potential.h：potential.h 装的是**逐格点 elementwise、无 FFT**
// 的场，而这里的两个谱算子要消费 cd/part/map/stick/plan 一整套 FFT 契约（与 rho.h 同层同
// 依赖）。分层保持「谁需要 FFT 谁在 scf 层带 fft 依赖」，调用方按需组合五个 free function：
//
//   ∇ρ            = calc_rho_gradient             （谱：iG·FFT，三次逆变换）
//   σ             = calc_gga_sigma                （elementwise：∇ρ·∇ρ，无 FFT）
//   exc/vrho/vsigma = adm::calc_exc_vxc_gga       （elementwise：libxc GGA，在 potential.h）
//   通量 A        = calc_gga_flux                 （elementwise：2·vsigma·∇ρ，无 FFT）
//   ∇·A           = calc_field_divergence         （谱：iG·FFT，三次正变换）
//   v_xc          = calc_vxc_gga                  （elementwise：vrho − ∇·A，含真空掩码）
//
// 物理（RULES §5 原子单位 Hartree/Bohr；推导见任务卡 BL-gga-02）：
//   σ(r) = ∇ρ·∇ρ（Bohr⁻⁸，**标量收缩**，不是三分量）；E_xc = ∫ρ·ε_xc(ρ,σ)dr；
//   v_xc = δE_xc/δρ = vrho − ∇·(2·vsigma·∇ρ)。
//
// 离散自洽（FD 硬门成立的原因）：本层的 ∇ 与 ∇· 是**同一个** FFT 算子（iG 乘系数），
// 对平移不变的 FFT 网格，该算子对格点值内积的伴随是它自己的负号（Dᵀ = −D），于是
// ∂E/∂ρ_j 精确等于 vrho_j − [D(2·vsigma·Dρ)]_j —— 即上面那条连续公式在网格上的逐点精确
// 版本。因子 2 来自 σ 的二型性、负号来自分部积分，二者都不是拟合/近似。
//
// 单一规范索引序（ADR-0013，与 T003/wave-3/01/02 同一套）：
//   实空间 [iz][iy][ix]、x 最快，本 rank 长 npt_loc = nplane_local·nx·ny；
//   G 系数 [nk][ngmax]（T003 行主序），本 rank 有效行宽 ng_per_k[ik]；
//   g_cart [nk*ngmax*3] 逐 G 三个笛卡尔分量连续（calc_g_squared_kinetic 的输出）。
//
// 内存生命周期（ADR-0019）：plan 与 FFT 工作缓冲由调用方预分配跨调用复用；本头的 scratch
// （G 域缓冲、复数网格缓冲）同样由调用方预分配，热路径**零堆分配**。每次调用最多 8 次
// 集合 FFT（梯度 1 正 + 3 逆；散度 3 正 + 1 逆），均为单带单 k 语义（map.nk ∈ {0,1}）。

namespace adm {

// 实空间标量场 → 三笛卡尔分量的谱梯度 ∇f = Σ_G iG·f(G)·e^{iG·r}（Bohr⁻¹ 倍场量纲）。
//
// 参数（cd/part/map/ngrid/stick_columns 五组与 fft_grid_to_g 同义同序）：
//   g_cart         本 rank 球内系数的倒格矢 [nk*ngmax*3] double（Bohr⁻¹，
//                  calc_g_squared_kinetic 的输出；padding 项须为 0）。
//   rho_slab       输入实空间场 [npt_loc] double（如密度 ρ，Bohr⁻³）。
//   gradient_x/y/z 输出三分量 [npt_loc] double（调用方预分配复用）。
//   rho_g          scratch [nk*ngmax] complex：正向变换的频谱。**初值不被保留**。
//   component_g    scratch [nk*ngmax] complex：逐分量 iG·rho_g 的工作区（与 rho_g 不可同址）。
//   grid_scratch   scratch [npt_loc] complex：正向输入（实部 = rho_slab）与每次逆变换输出的
//                  暂存（与 rho_slab 不可同址）。**初值不被保留**。
//   taken_scratch/locals_scratch/count_scratch  布局校验工作区（caller-owned、setup 定尺复用；
//                  契约同 fft_kernel.h，ADR-0079 D3：热路径零校验分配）。
//
// 集合语义：内部一次正向 + 三次逆向 FFT，每方向各一次 alltoallv，**所有 rank 无条件进**
// （零本地系数 rank 也进；集合前提由 FFT 层保证）。P == 1 走 memcpy 平凡分支。
//
// 不变量（debug 断言）：各 slab 均长 npt_loc；g_cart 长 3·nk·ngmax；G scratch 覆盖 nk·ngmax；
// grid_scratch 长 npt_loc。
void calc_rho_gradient(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const double> g_cart, std::span<const double> rho_slab, std::span<double> gradient_x,
    std::span<double> gradient_y, std::span<double> gradient_z,
    std::span<std::complex<double>> rho_g, std::span<std::complex<double>> component_g,
    std::span<std::complex<double>> grid_scratch, Buffer<std::complex<double>>& slab_work,
    Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
    Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
    std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
    std::span<std::size_t> count_scratch);

// 实空间矢量场的谱散度 ∇·A = Σ_a ∂_a A_a = Σ_a IFFT(iG_a·A_a(G))。
//
// 与 calc_rho_gradient 是同一个离散算子（同一个 iG 乘子），故对 σ 的二次型求导时
// ∂E/∂ρ 精确给出 vrho − ∇·(2·vsigma·∇ρ)（见头注释「离散自洽」）。
//
// 参数（同 calc_rho_gradient 的五组契约）：
//   field_x/y/z    输入三分量 [npt_loc] double（如通量 A = 2·vsigma·∇ρ）。
//   divergence     输出 [npt_loc] double（调用方预分配复用）。
//   g_field        scratch [nk*ngmax] complex：逐分量正向频谱。**初值不被保留**。
//   g_accum        scratch [nk*ngmax] complex：Σ_a iG_a·A_a(G) 的累加区（与 g_field 不可同址）。
//   grid_scratch   scratch [npt_loc] complex：正向输入与逆变换输出暂存。
//
// 集合语义同上（三次正向 + 一次逆向，所有 rank 无条件进）。
void calc_field_divergence(
    const CommunicationDomain& cd, const FftGridRankPartition& part,
    const PlanewaveParallelMapping& map, std::size_t ngrid_x, std::size_t ngrid_y,
    std::size_t ngrid_z, std::span<const std::int32_t> stick_columns,
    std::span<const double> g_cart, std::span<const double> field_x,
    std::span<const double> field_y, std::span<const double> field_z, std::span<double> divergence,
    std::span<std::complex<double>> g_field, std::span<std::complex<double>> g_accum,
    std::span<std::complex<double>> grid_scratch, Buffer<std::complex<double>>& slab_work,
    Buffer<std::complex<double>>& stick_work, Buffer<std::complex<double>>& send_buf,
    Buffer<std::complex<double>>& recv_buf, const Buffer<fftw_plan>& plans,
    std::span<char> taken_scratch, std::span<std::size_t> locals_scratch,
    std::span<std::size_t> count_scratch);

// σ(r) = ∇ρ·∇ρ（Bohr⁻⁸，标量收缩），实空间逐格点、**无通信无 FFT**。
//
// 参数：gradient_x/y/z 三分量 [npt_loc] double（calc_rho_gradient 的输出）；
//       sigma 输出 [npt_loc] double（调用方预分配复用）。四者同长（debug 断言）。
void calc_gga_sigma(std::span<const double> gradient_x, std::span<const double> gradient_y,
                    std::span<const double> gradient_z, std::span<double> sigma);

// 通量 A = 2·vsigma·∇ρ（逐分量），实空间逐格点、**无通信无 FFT**。
//
// 参数：sigma_derivative [npt_loc] double（∂(ρε)/∂σ，即 libxc 的 vsigma，已按占据掩码归零）；
//       gradient_x/y/z 三分量 [npt_loc]；
//       flux_x/y/z 输出三分量 [npt_loc]（调用方预分配复用）。七者同长（debug 断言）。
void calc_gga_flux(std::span<const double> sigma_derivative, std::span<const double> gradient_x,
                   std::span<const double> gradient_y, std::span<const double> gradient_z,
                   std::span<double> flux_x, std::span<double> flux_y, std::span<double> flux_z);

// v_xc = vrho − ∇·A（GGA 势的组装，含真空掩码），实空间逐格点、**无通信无 FFT**。
//
// 真空判据与 LDA 内核逐字一致（``!(ρ > 1e-14)`` → vxc = 0）：真空点的 ∇·A 可由邻域占据点
// 的通量贡献出非零值，但本仓库的 XC 势约定在真空为 0（与 calc_exc_vxc_pz 同）。
//
// 参数：rho_slab [npt_loc] double（掩码判据用）；rho_derivative_slab [npt_loc]
//       （∂(ρε)/∂ρ，即 libxc 的 vrho，已掩码）；divergence_slab [npt_loc]
//       （∇·(2·vsigma·∇ρ)）；vxc_slab 输出 [npt_loc]。四者同长（debug 断言）。
void calc_vxc_gga(std::span<const double> rho_slab, std::span<const double> rho_derivative_slab,
                  std::span<const double> divergence_slab, std::span<double> vxc_slab);

// ---- 共线自旋极化（nspin = 2）的三个 elementwise 变体（BL-spin-02）-----------------------
//
// 与上面的非极化版本是同一个物理的**通道化**形式：σ 从标量变成对称二阶张量的上三角
// (σ_uu, σ_ud, σ_dd)，通量出现**交叉项**（∂σ_ud/∂∇ρ_up = ∇ρ_down）。三个函数都由调用方
// 与每自旋谱算子（calc_rho_gradient / calc_field_divergence，每通道调一次）组合：
//
//   σ[3np]        = calc_gga_sigma_spin        （elementwise：uu/ud/dd）
//   exc/vrho/vsigma = adm::calc_exc_vxc_gga    （libxc GGA nspin=2，在 potential.h）
//   A_up/A_down   = calc_gga_flux_spin         （elementwise：见表下公式）
//   ∇·A_up/∇·A_down = calc_field_divergence    （谱：每通道独立）
//   v_up/v_down   = calc_vxc_gga_spin          （elementwise：vrho_σ − ∇·A_σ，含总密度掩码）
//
// 交叉通量（f = ρ·ε_xc(ρ_up, ρ_down, σ) 对 ∇ρ_up 的偏导；σ_uu 是 ∇ρ_up 的二次型、
// σ_ud 是 ∇ρ_up/∇ρ_down 的双线性项，故系数是 2 与 1，**不是拟合**）：
//
//   A_up   = 2·vsigma_uu·∇ρ_up +   vsigma_ud·∇ρ_down
//   A_down =   vsigma_ud·∇ρ_up + 2·vsigma_dd·∇ρ_down
//
// 离散自洽与上面非极化版相同（∇ 与 ∇· 同一 iG 算子、Dᵀ = −D），故
// ∂E/∂ρ_σ,j 精确等于 vrho_σ,j − [D(A_σ)]_j —— 这就是 2-channel FD 硬门逐点成立的原因
// （两个通道**各自独立**做中心差分）。系数 2/1 与符号由该 FD 门钉死。

// σ 的上三角三分量（Bohr⁻⁸，**每格点交错** [uu, ud, dd]，与本地 libxc 7.2.1 的 nspin=2
// 排布一致）：σ_uu = ∇ρ_up·∇ρ_up、σ_ud = ∇ρ_up·∇ρ_down、σ_dd = ∇ρ_down·∇ρ_down。
//
// 参数：gradient_up_x/y/z、gradient_down_x/y/z 各 [npt_loc] double（calc_rho_gradient 的
//       每通道输出）；sigma 输出 [3·npt_loc] double（调用方预分配复用）。七者长度须满足
//       sigma.size() == 3·gradient_up_x.size()（debug 断言）。
void calc_gga_sigma_spin(std::span<const double> gradient_up_x,
                         std::span<const double> gradient_up_y,
                         std::span<const double> gradient_up_z,
                         std::span<const double> gradient_down_x,
                         std::span<const double> gradient_down_y,
                         std::span<const double> gradient_down_z, std::span<double> sigma);

// 交叉通量 A_up / A_down（逐分量），实空间逐格点、**无通信无 FFT**（公式见上节）：
//   A_up   = 2·vsigma_uu·∇ρ_up +   vsigma_ud·∇ρ_down
//   A_down =   vsigma_ud·∇ρ_up + 2·vsigma_dd·∇ρ_down
//
// 参数：sigma_derivative [3·npt_loc] double（libxc 的 vsigma，交错 [uu, ud, dd]，已按总密度
//       占据掩码归零）；gradient_up_* / gradient_down_* 各 [npt_loc]；flux_up_* /
//       flux_down_* 输出各 [npt_loc]（调用方预分配复用）。
void calc_gga_flux_spin(
    std::span<const double> sigma_derivative, std::span<const double> gradient_up_x,
    std::span<const double> gradient_up_y, std::span<const double> gradient_up_z,
    std::span<const double> gradient_down_x, std::span<const double> gradient_down_y,
    std::span<const double> gradient_down_z, std::span<double> flux_up_x,
    std::span<double> flux_up_y, std::span<double> flux_up_z, std::span<double> flux_down_x,
    std::span<double> flux_down_y, std::span<double> flux_down_z);

// v_xc^σ = vrho_σ − ∇·A_σ（每自旋独立），含**总密度**真空掩码，实空间逐格点、无通信无 FFT。
//
// 真空判据与非极化版逐字一致但作用在总密度上（``ρ_up + ρ_down > 1e-14``）：该点两个通道的
// vxc 都取 0。数组按格点交错（``[up0, down0, up1, down1, …]``，与 libxc nspin=2 契约同序），
// 故 channel 数是 2（本变体只承载共线极化；nspin=1 用上面的 calc_vxc_gga）。
//
// 参数：rho_slab [2·npt_loc] double（总密度判据）；rho_derivative_slab [2·npt_loc]
//       （libxc 的 vrho，交错）；divergence_slab [2·npt_loc]（∇·A_up / ∇·A_down，交错）；
//       vxc_slab 输出 [2·npt_loc]。四者同长（debug 断言）。
void calc_vxc_gga_spin(std::span<const double> rho_slab,
                       std::span<const double> rho_derivative_slab,
                       std::span<const double> divergence_slab, std::span<double> vxc_slab);

} // namespace adm
