#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <span>

#include "adm/parallel/communication_domain.h"

// ADR-0013 分层的 scf 层：**解析应力**的第一子卡（动能 / Hartree / XC 三项）。
// 对应 Python 有限差分参考 `python/adm/scf/stress.py`（wave-2/16）——本头的三项各自对
// **同一组固定 f_nk / ρ(G) / 系数、只让 G 向量与 Ω 仿射变形**的有限差分逐分项对照
// （tools/gen_stress_golden.py，见 tests/data/stress/README.md）。
//
// 范围（本卡）：只做最简单的三项。局域赝势 / KB 非局域 / Ewald / NLCC 四项属后续子卡，
// 本头**不预留伪接口**；也**不做** GGA / 自旋 / 对称约化 / USPP / 非共线。总装 `calc_stress`
// 要等七项齐备，故本卡不提供部分总装函数（避免把「三项之和」误当完整应力）。
//
// ---------------------------------------------------------------------------------
// 约定固化边界（所有公式的前提，ADR-0020 阶段 1；report §统一约定）
// ---------------------------------------------------------------------------------
// * 晶胞仿射变形 `A → (1+ε)A`，ε 对称；原子分数坐标固定 ⇒ 结构因子应变不变。
// * 拉伸为正：`σ_ij = (1/Ω)·∂E/∂ε_ij`（Hartree/Bohr³）。静水压 `P = −Tr(σ)/3`
//   （ASE/Python stress.py 同一约定）。**本内核绝不出现负号翻转**。
// * `∂Ω/∂ε_ij = δ_ij·Ω`；倒格矢 `G(ε) = (1+ε)^{-T}G` ⇒ **唯一求导原语**
//   `∂|G+k|²/∂ε_ij = −2(G+k)_i(G+k)_j`。所有项只经 `calc_strain_coupling_6` 的
//   `Σ w_G·G_iG_j` 表达，**不再手写第二个 2 的因子**（最易犯的重复 2 倍错）。
// * 能量输入一律 **Hartree**（e2 = 1）；**绝不混 e2 = 2 的 Rydberg**。Hartree 项的 1/G² 与
//   4π 按 e2=1 写死。
// * `1/Ω` 只在本层除一次（每项各自 (1/Ω)，总装不再补除）。
// * ρ(G) 是 `(1/Ω)∫ρ e^{iGr}` 约定下的**参考胞系数**；应变敏感性由下式吸收：
//   `S_e(G) = Ω·ρ(G)` 是应变不变量 ⇒ 应变下 `ρ → ρ/det(1+ε)`（FD 参考同一实现）。
// * Mermin 自由能 `∂F/∂f = μ` ⇒ 解析应力**无额外熵项**：解析用与 FD 同一组 f_nk 即可。
// * 应力**不含原子位移响应**：验证前原子须先弛豫到 F ≈ 0（本内核不读原子位置）。
//
// ---------------------------------------------------------------------------------
// 容器设计六考虑（ADR-0020 阶段 1 裁决）
// ---------------------------------------------------------------------------------
// ① 对象/描述：本层**不建容器类型**——应力是 6 个标量的累加器，用调用方的 `span<double>`
//    （Voigt 序，见下）表达；`StressStatus` 只是返回码枚举（与 DiagonalizeStatus/
//    DavidsonStatus 同类，不是数据对象）。ADR-0009/0013：free-function 累加器，非聚合器。
// ② 输入是**已收敛 SCF 的场**，与 eigensolver 的计算方式无关：psi/f_nk、rho_G/能量标量、
//    g_cart/g_shifted、Ω 都由调用方给（本卡不调 hpsi/FFT/davidson）。
// ③ 输出：调用方预分配的 Voigt 6 标量；每项**覆盖写**（不是累加），总装由调用方逐项相加。
// ④ 并行（归约域）：G 按 T003 分布在各 rank，本地只给部分和 ⇒
//    - 动能：**全局 cd allreduce**（6 分量；各 k 的 driver 逐 k 调用后自行再归约/累加）；
//    - Hartree：**池内 cd allreduce**（ρ(G) 与 G 同池分布）；
//    - XC：实空间 slab 按池分布 ⇒ **池内标量 allreduce**（∫v_xc ρ）。
//    三者都取 `const CommunicationDomain&`，MPI ON/OFF 走同一 free function（comm_ops）。
// ⑤ 内存：热路径**零堆分配**（ADR-0019）——scratch（逐 G 权重）与输出全由调用方预分配并
//    跨调用复用；本层只写 O(ng) 权重 + 6 个标量，**禁 ng×ng**。
// ⑥ 复用：`allreduce`（comm_ops）+ 调用方 span；不引入新容器/新依赖。
//
// Voigt 序（与 Python `STRAIN_COMPONENTS` 及 ASE 同序）：xx, yy, zz, yz, xz, xy。
// 即 `stress_6[0..2]` 为 σ_xx/σ_yy/σ_zz，`stress_6[3..5]` 为 σ_yz/σ_xz/σ_xy
// （对称应变扰动 ε_ij = ε_ji = h/2 的矩阵元导数，**不含工程剪切的 2 倍**）。
//
// 错误处理（ADR-0027 禁则 5）：返回 `StressStatus`，不抛异常、不 abort；出错时输出未定义
// （不用零桩假装成功）。形状校验必须在**任何集合通信之前**完成，且各 rank 的入参形状必须一致
// （不一致是调用方的程序错误，会导致集合通信失配）。

namespace adm {

//: 六个独立应变分量的上三角下标（Voigt 序 xx/yy/zz/yz/xz/xy；与 Python STRAIN_COMPONENTS 同序）。
inline constexpr std::array<std::array<std::size_t, 2>, 6> STRAIN_COMPONENTS = {
    {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}}};

//: 应力内核的返回码（参考 DiagonalizeStatus/GemmStatus；数值稳定、禁字符串分派）。
enum class StressStatus {
    OK = 0,
    //: span 长度不满足本头契约（含 stress_6 不是 6）。
    BAD_SHAPE = 1,
    //: 数值入参非法：体积 ≤ 0/非有限、能量非有限、npt == 0。
    BAD_VALUE = 2,
};

// 应变通量原语（任务卡称 strain_flux_6；`flux` 是未登记 4 字母段，lint 段长 ≤4 启发式会误报，
// 本卡改用 coupling 以免自造缩写登记，编排者可裁决改名/登记）。
//
//   coupling_6 = Σ_G w_G · [Gx², Gy², Gz², GyGz, GxGz, GxGy]
//   返回       = Σ_G w_G
//
// 七项共用：任意项的 `a·δ_ij + Σ_G w_G G_iG_j` 都由本原语给出对角/通量。天然避免手写
// `2·G_lG_m`（对角只加一次、非对角只加一次，正是对称应变扰动的矩阵元导数口径）。
// 动能把 `directions` 换成 q = G+k，Hartree/后续项用 G 本身。
//
// 参数：weights 长 ng；directions 行主序 [ng*3]；coupling_6 长 6（**覆盖写**）。
// 纯本地、无通信、零分配。`ng == 0` 时 coupling_6 全 0、返回 0。
double calc_strain_coupling_6(std::span<const double> weights, std::span<const double> directions,
                              std::span<double> coupling_6);

// 动能项（report ①）：
//   σ^kin_ij = −(1/Ω)·Σ_n f_nk Σ_G kfac_G·|c_nk(G)|²·q_i q_j,   q = G + k
// 无 δ 项（动能对 Ω 无显式依赖）；kfac ≡ 1（硬截断；erf 平滑截断是可选增强，本卡不做）。
// 只累加 `f_nk ≠ 0` 的带（f = 0 的带贡献精确为 0）。
//
// 参数：
//   cd             归约域（**全局**：k/能带可能跨 rank 分布；6 分量 allreduce）。
//   occupation     f_nk，长度 nb；**nb 即本参数长度**（各 rank 一致）。
//   psi            本 rank 球内系数 (nb, ng) 行主序 `[ib*ng + ig]`（无量纲）。
//   g_shifted      本 rank 球内 **G+k**（Bohr⁻¹），行主序 [ng*3]。
//   volume         Ω（Bohr³，> 0）。
//   weights_scratch 调用方预分配，长 ≥ ng（逐带存 f·|c|²，热路径零分配）。
//   stress_6       输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 空本地集（ng == 0，或 nb == 0）是合法退化：仍参与 allreduce（各 rank 一起进），结果为 0。
// 本函数只处理**一个 k 点**；nband 个带的 f_nk 由 occupation 携带。
StressStatus calc_stress_kinetic(const CommunicationDomain& cd, std::span<const double> occupation,
                                 std::span<const std::complex<double>> psi,
                                 std::span<const double> g_shifted, double volume,
                                 std::span<double> weights_scratch, std::span<double> stress_6);

// Hartree 项（report ③）：
//   E_H     = 2πΩ·Σ_{G≠0} |ρ(G)|²/G²
//   σ^har_ij = −δ_ij·(E_H/Ω) + 4π·Σ_{G≠0} |ρ(G)|²·G_iG_j/G⁴
// 一次 ρ(G) 输入（FFT 在调用方），**跳过 G = 0**（判据 `|G|² > 0`，与 calc_vhartree 一致；
// G=0 的 1/G² 发散被背景中性化吸收，不是近似）。
// 迹检验：Tr σ^har = −E_H/Ω ⇒ P_H = +E_H/(3Ω) > 0（电子自斥正压，反向确认符号/单位）。
//
// 参数：
//   cd             归约域（**池内**）；6 分量 allreduce。
//   rho_g          本 rank 球内 ρ(G)（Bohr⁻³），长 ng。
//   g_cart         对应 G（Bohr⁻¹），行主序 [ng*3]（**不是 G+k**）。
//   hartree_energy E_H（Hartree，**e2 = 1**，与 rho_g/Ω 同一胞、同一 G 集合算得）。
//   volume         Ω（Bohr³，> 0）。
//   weights_scratch 调用方预分配，长 ≥ ng（存 4π|ρ|²/G⁴）。
//   stress_6       输出 Voigt 6（Hartree/Bohr³），覆盖写。
StressStatus calc_stress_hartree(const CommunicationDomain& cd,
                                 std::span<const std::complex<double>> rho_g,
                                 std::span<const double> g_cart, double hartree_energy,
                                 double volume, std::span<double> weights_scratch,
                                 std::span<double> stress_6);

// XC（LDA）项（report ④）：
//   σ^xc_ij = +δ_ij·(E_xc − ∫v_xc(r)·ρ_val(r) dr)/Ω
// **纯对角**：非对角分量精确为 0（价密度在非对角应变下无稀释：∂ρ_v/∂ε_ij = −δ_ij·ρ_v）。
// 来源价密度稀释 E_xc(ε) = ∫ε_xc(ρ/D)ρ/D·Ω(ε)/npt 的对角导数；GGA 梯度项不在本卡。
//
// 参数：
//   cd                        归约域（**池内**）：实空间 slab 分在各 rank，
//                             ∫v_xcρ 的标量部分和须 allreduce。
//   exchange_correlation_energy E_xc（Hartree，与下面两块 slab 同一胞）。
//   vxc_slab                  本 rank 的 v_xc(r)（Hartree），长 npt_local。
//   rho_slab                  对应 ρ_val(r)（Bohr⁻³），与 vxc_slab 同长。
//   volume                    Ω（Bohr³，> 0）。
//   npt                       **全局**实空间网格点数（Δr = Ω/npt；不是本 rank 的 slab 长度）。
//   stress_6                  输出 Voigt 6（Hartree/Bohr³），覆盖写。
StressStatus calc_stress_xc(const CommunicationDomain& cd, double exchange_correlation_energy,
                            std::span<const double> vxc_slab, std::span<const double> rho_slab,
                            double volume, std::size_t npt, std::span<double> stress_6);

// GGA（PBE）XC 应力的 vsigma 通量项（σ = ∇ρ·∇ρ 依赖的各向异性贡献）：
//   σ^flux_ij = −(1/Ω)·∫ A_i(r)·(∂_jρ)(r) dr = −(1/npt)·Σ_grid A_i·(∂_jρ)
// 其中 A = 2·vsigma·∇ρ 是 **gga.h::calc_gga_flux 已算好的通量场**（已被 GGA 势 FD 硬门
// 验证），∇ρ 是 calc_rho_gradient 的输出。本函数只做逐格点张量收缩，**无新谱算子、无 FFT**。
//
// 为什么复用 A 而不重新引入 vsigma 标量：vsigma 有「能量密度导数 d(ρε)/dσ」与「每粒子
// dε/dσ」两种语义，差一个因子 2 的陷阱；A 是已验证的通量场，直接消费绕开该歧义（且掩码域
// 与势核逐字一致：真空点的 A 已为 0，本函数无需也不得另设阈值）。FD 硬门钉死相对符号。
//
// 对角项**不含在本函数**：完整 GGA XC 应力 6 矢量 = calc_stress_xc（喂 GGA E_xc +
// **完整** v_xc = vrho − ∇·A + ρ_val，零改）**加** 本函数的通量 6 矢量。∇ρ = 0（均匀气）
// 时本函数逐位输出 0 ⇒ GGA XC 应力逐位退化回 LDA 对角项。
//
// 约定与 calc_stress_xc 同：σ = +(1/Ω)∂E/∂ε（拉伸正）、Hartree/Bohr³、e2 = 1；Voigt 序
// xx/yy/zz/yz/xz/xy。通量张量严格对称（A_i∂_jρ = 2·vsigma·∂_iρ∂_jρ），只按上三角
// i ≤ j 累加一次，镜像对称由 Voigt 表示天然精确（不引入反对称舍入）。
//
// 参数：
//   cd         归约域（**池内**）：实空间 slab 分在各 rank，6 分量部分和须 allreduce
//              （A 与 ∇ρ 同池分布，镜像 calc_stress_xc 的 ∫v_xcρ 标量归约）。
//   flux_x/y/z 本 rank 的 A = 2·vsigma·∇ρ 三分量（gga.h::calc_gga_flux 输出），各长 npt_loc。
//   gradient_x/y/z 对应 ∇ρ 三分量（gga.h::calc_rho_gradient 输出），各长 npt_loc。
//   volume     Ω（Bohr³，> 0）。离散式里 Ω 与 1/npt 的 Ω/npt 测度对消，**只作一致性守卫**
//              （与 calc_stress_xc 同参数位置，防止调用方混用不同胞的场）。
//   npt        **全局**实空间网格点数（不是本 rank 的 slab 长度）；/npt 只在归约后除一次。
//   stress_6   输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 错误处理（ADR-0027 禁则 5）：形状不符 → BAD_SHAPE；Ω ≤ 0/非有限、npt == 0 或任一输入
// 非有限 → BAD_VALUE。校验在**任何写入（含集合通信）之前**完成，出错时 stress_6 不被修改
// （不用零桩假装成功）。空本地 slab（npt_loc == 0）是合法退化：仍参与 allreduce，结果为 0。
StressStatus calc_stress_gga_flux(const CommunicationDomain& cd, std::span<const double> flux_x,
                                  std::span<const double> flux_y, std::span<const double> flux_z,
                                  std::span<const double> gradient_x,
                                  std::span<const double> gradient_y,
                                  std::span<const double> gradient_z, double volume,
                                  std::size_t npt, std::span<double> stress_6);

// 自旋（nspin = 2 共线）XC 应力的 **per-channel 对角项**（BL-stress-gga-02，加法扩展）：
//   σ^xc,spin_ij = +δ_ij·(E_xc_total − Σ_s ∫ v_xc^s(r)·ρ_s(r) dr)/Ω
// E_xc_total = ∫(ρ_up + ρ_down)·ε_xc dr 是**全局标量**（calc_exc_vxc_gga_spin_libxc 的
// exc_grid 按总密度积分；本核不重算）；v_xc^s = vrho_s − ∇·A_s 是**完整** GGA 自旋势（U8
// 自旋版：只喂 vrho 会漏通量散度），ρ_s 是每通道**价**密度（本卡无 NLCC）。真空点由势核按
// **总密度**掩码（ρ_up + ρ_down > 1e-14）置零，故 v_xc^s 与 ρ_s 在该处已为 0。
//
// ζ = 0 退化（核心门）：ρ_up = ρ_down = ρ_total/2 且同一 E_xc_total 时，本函数与 nspin=1 的
// calc_stress_xc 在机器精度内相等（libxc 的 nspin=2 PBE 在 ζ=0 与 nspin=1 逐位退化；
// tests/stress_gga_spin_test.cpp 的 SpinZetaZeroTest 用未改动的 nspin=1 核交叉钉死）。
//
// 参数与 calc_stress_xc 同序，每通道各一对（vxc/rho）slab：
//   cd                        归约域（**池内**）：实空间 slab 分在各 rank，
//                             Σ_s∫v_s ρ_s 的标量部分和须 allreduce。
//   exchange_correlation_energy E_xc_total（Hartree，与下面四块 slab 同一胞）。
//   vxc_up_slab / rho_up_slab  上自旋的 v_xc^up 与 ρ_up，各长 npt_local。
//   vxc_down_slab / rho_down_slab 下自旋的 v_xc^down 与 ρ_down，各长 npt_local。
//   volume                    Ω（Bohr³，> 0）。
//   npt                       **全局**实空间网格点数（Δr = Ω/npt；不是 slab 长度）。
//   stress_6                  输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 错误处理（ADR-0027 禁则 5）：形状不符 → BAD_SHAPE；Ω ≤ 0/非有限、E_xc_total 非有限、
// npt == 0 或任一输入非有限 → BAD_VALUE。校验在**任何写入（含集合通信）之前**完成，出错时
// stress_6 不被修改。空 slab（npt_loc == 0）是合法退化：仍参与 allreduce，结果为纯对角 0。
StressStatus calc_stress_xc_spin(const CommunicationDomain& cd, double exchange_correlation_energy,
                                 std::span<const double> vxc_up_slab,
                                 std::span<const double> rho_up_slab,
                                 std::span<const double> vxc_down_slab,
                                 std::span<const double> rho_down_slab, double volume,
                                 std::size_t npt, std::span<double> stress_6);

// 自旋（nspin = 2 共线）GGA XC 应力的**交叉通道通量项**（BL-stress-gga-02，加法扩展）：
//   σ^flux,spin_ij = −(1/Ω)·∫[A_up,i·(∂_jρ_up) + A_down,i·(∂_jρ_down)] dr
//                  = −(1/npt)·Σ_grid[A_up,i·(∂_jρ_up) + A_down,i·(∂_jρ_down)]
// 其中 A_up/A_down 是 gga.h::calc_gga_flux_spin 的**已 FD 验证**输出（BL-spin-02）：
//   A_up   = 2·vsigma_uu·∇ρ_up +   vsigma_ud·∇ρ_down
//   A_down =   vsigma_ud·∇ρ_up + 2·vsigma_dd·∇ρ_down
// **交叉通道 vsigma_ud 无因子 2**（σ_ud 是 ∇ρ_up/∇ρ_down 的双线性项；该系数已由 A 吸收）。
// 本函数只做逐格点张量收缩，**无新谱算子、无 FFT**；直接消费 A 与每通道谱梯度，**不重新
// 引入 vsigma 标量**（避 U2 的因子 2 语义陷阱，镜像 calc_stress_gga_flux 的裁决）。
//
// 完整自旋 GGA XC 应力 6 矢量 = calc_stress_xc_spin（per-channel 对角）**加** 本函数（通量）。
// ζ = 0 退化：ρ_up = ρ_down ⇒ 本函数与 nspin=1 的 calc_stress_gga_flux（同 ρ_total）在机器
// 精度内相等（交叉通道 vsigma_ud 的链式法则关系由 FD 仲裁，不先验推导凑一致）。
// 真空掩码沿用势核域（A 已在真空点归零，本函数不另设阈值——另设阈值会与 v_xc 掩码不一致
// 而破坏 FD）；∇ρ_s = 0（均匀）⇒ 通量逐位 0 ⇒ 自旋 GGA XC 应力逐位退化回对角项。
//
// 张量严格对称（Σ_{a,b} ∂_iρ_a·C_ab·∂_jρ_b，C 对称），只按上三角 i ≤ j 累加一次，镜像对称
// 由 Voigt 表示天然精确（不对两种乘法顺序做平均）。约定与 calc_stress_gga_flux 同：
// σ = +(1/Ω)∂E/∂ε（拉伸正）、Hartree/Bohr³、e2 = 1；Voigt 序 xx/yy/zz/yz/xz/xy。
//
// 参数：
//   cd         归约域（**池内**）：实空间 slab 分在各 rank，6 分量部分和须 allreduce。
//   flux_up_x/y/z   上自旋 A_up（calc_gga_flux_spin 输出），各长 npt_loc。
//   flux_down_x/y/z 下自旋 A_down，各长 npt_loc。
//   gradient_up_x/y/z   ∇ρ_up（calc_rho_gradient 每通道输出），各长 npt_loc。
//   gradient_down_x/y/z ∇ρ_down，各长 npt_loc。
//   volume     Ω（Bohr³，> 0）；离散式里与 1/npt 的测度对消，**只作一致性守卫**。
//   npt        **全局**实空间网格点数；/npt 只在归约后除一次（防 P 倍归一化）。
//   stress_6   输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 错误处理：形状不符（12 个分量 slab 不同长，或 stress_6 不是 6）→ BAD_SHAPE；Ω ≤ 0/
// 非有限、npt == 0 或任一输入非有限 → BAD_VALUE。校验在**任何写入（含集合通信）之前**完成，
// 出错时 stress_6 不被修改。空 slab 是合法退化：仍参与 allreduce，结果为 0。
StressStatus
calc_stress_flux_spin(const CommunicationDomain& cd, std::span<const double> flux_up_x,
                      std::span<const double> flux_up_y, std::span<const double> flux_up_z,
                      std::span<const double> flux_down_x, std::span<const double> flux_down_y,
                      std::span<const double> flux_down_z, std::span<const double> gradient_up_x,
                      std::span<const double> gradient_up_y, std::span<const double> gradient_up_z,
                      std::span<const double> gradient_down_x,
                      std::span<const double> gradient_down_y,
                      std::span<const double> gradient_down_z, double volume, std::size_t npt,
                      std::span<double> stress_6);

// ---------------------------------------------------------------------------------
// 第二子卡：局域赝势项（report ②），复用上面的累加器/coupling 原语/状态码/约定边界。
// ---------------------------------------------------------------------------------
// 公式（已转我们约定 σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1）：
//
//   σ^loc_ij = −δ_ij·(E_loc/Ω) − 2·Σ_{G≠0} (dṽ/dG²)·Re[ρ*(G)·S(G)]·G_iG_j
//   dṽ/dG² = (1/(2G))·dṽ/dG = type3 球变换导数核 + 库仑解析导数
//          = (4π/Ω)·[ −(1/(2G))·Σ_k integrand_k·r_k·j₁(G·r_k)
//                      + Z·exp(−G²/4)·(G²/4 + 1)/G⁴ ]
//
// 其中 ṽ 是 `calc_vloc` 的**单原子**局域形式因子（含 4π/Ω）：ṽ = (4π/Ω)·F，
// F = I(G) − Z·exp(−G²/4)/G²，I(G) = Σ_k integrand_k·j₀(G·r_k)。**不改 calc_vloc 本身**，
// 导数核只复用它的径向网格与短程化核（short_range(r) = r·V_loc(r) + Z·erf(r)）。
//
// 相对符号（report 的未定项，本卡用退化 FD 钉死，见下）：type3 项**取负**（来自 j₀' = −j₁，
// 即对上式 I(G) 求 d/dG²），库仑回加项**取正**（d/dG²[−Z·e^{−G²/4}/G²] > 0）。二者在
// tests/stress_local_test.cpp 的 `LocalDerivativeFiniteDifferenceTest` 中由独立前向差分
// 直接钉住（单原子大胞 + 真实 UPF 径向势，固定 G 集合只仿射变形），不照抄任何外部实现。
//
// 从能量到公式（推导链，供复核）：E_loc(ε) = 4π·Σ_G ρ₀*(G)/det(1+ε)·S(G)·F(|G(ε)|²)
// （Ω(ε) 与 ṽ 里的 1/Ω 对消；ρ(ε) = ρ₀/det 是 S_e = Ωρ 应变不变量）。对 ε_ij 求导：
// det 导数给 −δ_ij·(4π·Σ ρ*SF/Ω) = −δ_ij·E_loc/Ω；|G(ε)|² 导数给唯一原语 −2G_iG_j，
// 再用 F' = (Ω/4π)·dṽ/dG² 即得上面的 −2 因子（**原语的 2 已被此处的 2 吸收**，不得再乘）。

// 局域形式因子的 G² 导数 dṽ/dG²（Bohr²·Hartree，单原子、**含 4π/Ω**）。
//
// 逐 G 内层对径向网格标量累加（同 calc_vloc）：**禁物化 (ng, nmesh) 稠密 j₁ 表**，
// 额外内存 O(nmesh) + O(ng)；热路径零堆分配（全部 scratch 由调用方预分配）。
//
// G = 0 处导数取 0（**不是**近似：1/G 与 1/G⁴ 在 G=0 无定义，且通量项 G_iG_j = 0 本就不含它；
// G=0 的贡献只经对角 −δ·E_loc/Ω 进入，E_loc 由调用方按含 G=0 的 ⟨ρ, V_loc⟩ 给出）。
//
// 参数（nmesh = grid_radius.size()，ng = g_squared.size()）：
//   g_squared      本 rank 球内 |G|² [ng]（Bohr⁻²，calc_g_squared_kinetic 的输出）。
//   grid_radius    UPF 径向网格 r [nmesh]（Bohr）。
//   grid_weights   积分权重 rab [nmesh]（Bohr）。
//   local_radial   V_loc(r) [nmesh]（Hartree，read_upf 已换算）。
//   volume         Ω（Bohr³，> 0）。
//   valence_charge Z ≥ 0（长程 −Z/r 的系数）。
//   derivative_integrand      scratch [nmesh]：short_range(r)·r²·rab（馈给 l=1 径向变换）。
//   radial_derivative_scratch scratch [ng]：Σ_k derivative_integrand_k·j₁(G·r_k)（无稠密表）。
//   vloc_derivative           输出 [ng]：dṽ/dG²（G=0 处写 0）。**内部先用作 g_norm = √|G|²
//                             工作区**，初值不被保留（同 calc_vloc 的 form_factor 用法）。
//
// 不变量（debug 断言）：grid_radius/grid_weights/local_radial 同长；g_squared/
// radial_derivative_scratch/vloc_derivative 同长；derivative_integrand 与网格同长。
void calc_vloc_derivative(std::span<const double> g_squared, std::span<const double> grid_radius,
                          std::span<const double> grid_weights,
                          std::span<const double> local_radial, double volume,
                          double valence_charge, std::span<double> derivative_integrand,
                          std::span<double> radial_derivative_scratch,
                          std::span<double> vloc_derivative);

// 局域赝势应力项（report ②）：
//   σ^loc_ij = −δ_ij·(E_loc/Ω) − 2·Σ_{G≠0} (dṽ/dG²)·Re[ρ*(G)·S(G)]·G_iG_j
//
// 核单-κ 形（一组径向表、所有传入原子同一 Z，同 calc_vloc）：Σ_it S_it(G) = 总单位权重结构
// 因子 S(G)，故逐原子求和被 S(G) 携带（**不是**电荷权重结构因子）；多物种由驱动层逐物种调用
// 累加（已交付，ADR-0033 决策3：核零改＋驱动层装配，对角项只加一次）。G = 0 精确跳过（导数
// 通量在 G=0 无定义，且 G_iG_j = 0 本无贡献）；其对角贡献已含在调用方给的 E_loc 标量里。
//
// 参数（nmesh = grid_radius.size()，ng = g_cart.size()/3）：
//   cd                 归约域（**池内**：ρ(G) 与 G 同池分布；6 分量 allreduce）。
//   rho_g              本 rank 球内 ρ(G)（Bohr⁻³），[ng]。
//   structure_factor   对应 S(G)（**单位权重**，calc_structure_factor 的输出；不是 S_Z），[ng]。
//   g_cart             G（Bohr⁻¹），行主序 [ng*3]（**不是 G+k**；局域项用 G 本身）。
//   g_squared          对应 |G|² [ng]（Bohr⁻²；与 g_cart 同一批 G）。
//   grid_radius/grid_weights/local_radial  UPF 径向网格与 V_loc(r)（同 calc_vloc），[nmesh]。
//   local_energy       E_loc（Hartree，**含 G=0 的 ⟨ρ(G), V_loc(G)⟩**；本核不重算）。
//   volume             Ω（Bohr³，> 0）。
//   valence_charge     Z ≥ 0。
//   derivative_integrand_scratch  [nmesh]，thermal 路径零分配。
//   radial_derivative_scratch     [ng]（导数核的 l=1 变换输出）。
//   derivative_scratch            [ng]（dṽ/dG²，随后可复用）。
//   weights_scratch               [ng]（−2·dṽ/dG²·Re[ρ*S]）。
//   stress_6                      输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 归约：局部通量部分和 allreduce；−δ·E_loc/Ω 是**全局标量**，在归约结果上加一次（避免 P 倍）。
// 空本地集（ng == 0 或 nmesh == 0）是合法退化：仍参与 allreduce，只剩对角项。
//: 通用形式因子导数入口（ADR-0085 D5）：``vloc_derivative_override`` 非空时直接以它作
//: ``dṽ/dG²`` span（长 ng）跳过内部 ``calc_vloc_derivative`` 径向表求导段（长程形式因子
//: ``dṼ_lr/dG²`` 由调用方预算传入）；其余通量/对角/allreduce 段完全复用。空 span（缺省）⇒
//: 原参数路径数值与求和顺序逐位不变。
StressStatus
calc_stress_local(const CommunicationDomain& cd, std::span<const std::complex<double>> rho_g,
                  std::span<const std::complex<double>> structure_factor,
                  std::span<const double> g_cart, std::span<const double> g_squared,
                  std::span<const double> grid_radius, std::span<const double> grid_weights,
                  std::span<const double> local_radial, double local_energy, double volume,
                  double valence_charge, std::span<double> derivative_integrand_scratch,
                  std::span<double> radial_derivative_scratch, std::span<double> derivative_scratch,
                  std::span<double> weights_scratch, std::span<double> stress_6,
                  std::span<const double> vloc_derivative_override = {});

// ---------------------------------------------------------------------------------
// 第三子卡：NLCC 芯密度项（report ⑦，标实验性），复用上面的累加器/原语/状态码/约定边界。
// ---------------------------------------------------------------------------------
// 物理背景：赝势带 PP_NLCC 时 XC 泛函的输入是 ρ_total = ρ_val + ρ_c（芯密度刚性随原子，
// 只进 XC、不进 Hartree）。总 XC 应力 = 价密度项（stress-01 的 calc_stress_xc，以 ρ_val
// 为输入）+ 本卡的芯密度项；XC 势对密度的响应由前者的 (E_xc − ∫v_xcρ_val)/Ω 对角项吸收，
// 故本卡把 V_xc(G) 当**冻结输入**，不再重算 v_xc/FFT/E_cc/结构因子。
//
// UPF 单位（read_upf / docs/design/upf-parser.md §9）：PP_NLCC 是**体密度** ρ_c(r)
// （Bohr⁻³，不含 4πr²），单原子球变换（type1）为
//
//   ρ_c(G) = (4π/Ω)·Σ_k r_k²·ρ_c(r_k)·rab_k·j₀(|G|·r_k)
//
// 本卡的 ρ_c 径向数据是各 rank 复制的输入（同一赝势），Ω 用当前胞体积；不为它再做归一化
// （有效部分芯电荷 4π∫r²ρ_c dr 是赝势设计值，缩放会改 XC 输入密度）。
//
// 公式（已转本仓库约定 σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1；q = G，G ≠ 0）：
//
//   σ^cc_ij = −δ_ij·(E_cc/Ω) − Σ_{G≠0} Re[V_xc*(G)·S(G)·(dρ_c/dG)]·G_iG_j/|G|
//   dρ_c/dG = −(4π/Ω)·Σ_k r_k³·ρ_c(r_k)·rab_k·j₁(|G|·r_k)
//           = (4π/Ω)·Σ_k r_k·ρ_c(r_k)·[r_k·cos(G·r_k)/G − sin(G·r_k)/G²]·rab_k
//   E_cc    = ∫v_xc(r)·ρ_c(r)dr（Hartree，**含 G=0**，调用方输入，本核不重算）
//
// 推导链（供复核；能量函数与 stress-02 局域项同一约定：固定参考 G 集合、只仿射变形）：
//
//   E_cc(ε) = (4π/det(1+ε))·Σ_G Re[V_xc*(G)·S(G)]·R(|G(ε)|)
//   R(q)    = Σ_k r_k²·ρ_c(r_k)·rab_k·j₀(q·r_k)
//   G(ε)    = (1+ε)^{-T}G，S(G) 应变不变（分数坐标固定），V_xc 冻结。
//
// 单原子形因子 (4π/Ω)∫r²ρ_c j₀ 的 1/Ω 与能量前的 Ω(ε) 对消，只剩芯密度系数的 1/det：
// det 导数给 −δ_ij·E_cc/Ω；|G(ε)|² 的唯一原语 ∂|G|²/∂ε_ij = −2G_iG_j 与
// dR/dG² = −(1/(2|G|))·Σ r³ρ_c rab j₁ 组合给通量项。**通量项相对符号与 report ⑦ 相反**
// （report 的 +ΣRe[...]G_iG_j/|G| 未通过本仓库的独立退化 FD；见下），对角符号与 report 一致。
//
// 符号钉死（不照抄 report/任何外部实现）：tools/gen_stress_nlcc_golden.py 对**固定 G 集合
// 只仿射变形 G(ε)/Ω(ε)** 的能量函数做独立前向 FD（ASE 半入口径 ε_ij = ε_ji = strain/2，
// 除 2·strain·Ω₀），FD 唯一选中上面的负流通量（与翻转符号差 ~6–7 个量级，见
// tests/data/stress_nlcc/README.md）；生成器把翻转符号的解析值也写入数据，
// tests/stress_nlcc_test.cpp 的 NlccSignPinningTest 永久断言 |flipped−fd| > 1e-2 且
// |analytic−fd| < 容差。另有 C++ 内自建小算例的独立能量 FD（NlccDegenerateFiniteDifferenceTest）。
//
// G = 0 处理：dρ_c/dG 在 G=0 本身有限（j₁(0) = 0 ⇒ 值为 0），但通量权重含 1/|G|，
// 故显式把 G=0 的权重置 0（不是近似：G_iG_j = 0，本无通量贡献）。G=0 的贡献只经对角
// −δ·E_cc/Ω 进入（E_cc 由调用方按含 G=0 的 ∫v_xcρ_c 给出）。
//
// 实验性容差：report 建议 NLCC 应力先按 1e-4 Ha/Bohr³ 级验收（NLCC 对 v_xc(ρ+ρ_c) 敏感）；
// 本仓库固定 G 集合 + h=1e-3 的 FD 实测 ~1e-9（见 README），测试取实测而非弱化到 1e-4。
//
// 归约：通量局部部分和跨池 allreduce（ρ_c 径向数据与 S/V_xc 同池分布）；−δ·E_cc/Ω 是
// **全局标量**，在归约结果上加一次（防 P 倍放大，同 calc_stress_hartree/calc_stress_local）。
// 空本地集（ng == 0 或 nmesh == 0）是合法退化：仍参与 allreduce，只剩对角项（nmesh == 0
// 时芯形因子恒 0）。

// 芯密度球变换（type1）：ρ_c(G) = (4π/Ω)·Σ_k r_k²ρ_c(r_k)·rab_k·j₀(|G|·r_k)（**含 4π/Ω**）。
// 这是调用方构造 ρ_core(G)/E_cc 与 XC 输入密度所需的上游量；calc_stress_nlcc 本身只消费
// type0（dρ_c/dG），本函数独立可测并供后续总装复用。
//
// G = 0 是**有限**分量（j₀(0)=1）：ρ_c(0) = (4π/Ω)∫r²ρ_c dr（芯电荷均匀背景），不置零。
// 逐 G 内层对径向网格标量累加（复用 calc_radial_bessel_transform 的 l=0 路径）：
// **禁物化 (ng, nmesh) 稠密 j₀ 表**；热路径零堆分配（scratch 全由调用方预分配）。
//
// 参数（nmesh = grid_radius.size()，ng = g_squared.size()）：
//   g_squared        本 rank 球内 |G|² [ng]（Bohr⁻²）。
//   grid_radius      UPF 径向网格 r [nmesh]（Bohr）。
//   grid_weights     积分权重 rab [nmesh]（Bohr）。
//   core_radial      ρ_c(r) [nmesh]（**体密度** Bohr⁻³，read_upf 原样，不乘 4πr²）。
//   volume           Ω（Bohr³，> 0）。
//   core_integrand   scratch [nmesh]：r_k²·ρ_c(r_k)·rab_k（馈给 l=0 径向变换）。
//   transform_scratch scratch [ng]：Σ_k integrand_k·j₀(|G|r_k)。
//   rho_core_transform 输出 [ng]（Bohr⁻³）。**内部先用作 g_norm = √|G|² 工作区**，
//                    初值不被保留（同 calc_vloc 的 form_factor 用法）。
//
// 不变量（debug 断言）：grid_radius/grid_weights/core_radial/core_integrand 同长；
// g_squared/transform_scratch/rho_core_transform 同长。
void calc_rho_core_transform(std::span<const double> g_squared, std::span<const double> grid_radius,
                             std::span<const double> grid_weights,
                             std::span<const double> core_radial, double volume,
                             std::span<double> core_integrand, std::span<double> transform_scratch,
                             std::span<double> rho_core_transform);

// 芯密度球变换对 |G| 的导数（type0）：
//   dρ_c/dG = −(4π/Ω)·Σ_k r_k³·ρ_c(r_k)·rab_k·j₁(|G|·r_k)
//           = (4π/Ω)·Σ_k r_k·ρ_c(r_k)·[r_k cos(G r_k)/G − sin(G r_k)/G²]·rab_k
// 第二式由 cos(x) = j₀(x) − x·j₁(x) 与 sin(x) = x·j₀(x) 推出，故本核只用 j₁（不改
// bessel.h、不另造三角表）。**G = 0 显式写 0**（j₁(0)=0 本已为 0；显式置零避免 1/|G| 下游
// 出现 0/0，见 calc_stress_nlcc）。
//
// 参数（nmesh = grid_radius.size()，ng = g_squared.size()）：
//   g_squared        本 rank 球内 |G|² [ng]（Bohr⁻²）。
//   grid_radius/grid_weights/core_radial 同上（ρ_c 是体密度）。
//   volume           Ω（Bohr³，> 0）。
//   derivative_integrand scratch [nmesh]：r_k³·ρ_c(r_k)·rab_k（馈给 l=1 径向变换）。
//   radial_derivative_scratch scratch [ng]：Σ_k derivative_integrand_k·j₁(|G|r_k)。
//   rho_core_derivative 输出 [ng]（Bohr⁻²，即 ρ_c(G) 对 |G| 的导数；G=0 写 0）。
//                       **内部先用作 g_norm 工作区**，初值不被保留。
//
// 不变量（debug 断言）：grid_radius/grid_weights/core_radial/derivative_integrand 同长；
// g_squared/radial_derivative_scratch/rho_core_derivative 同长。
void calc_rho_core_derivative(std::span<const double> g_squared,
                              std::span<const double> grid_radius,
                              std::span<const double> grid_weights,
                              std::span<const double> core_radial, double volume,
                              std::span<double> derivative_integrand,
                              std::span<double> radial_derivative_scratch,
                              std::span<double> rho_core_derivative);

// NLCC 芯密度应力项（report ⑦）：
//   σ^cc_ij = −δ_ij·(E_cc/Ω) − Σ_{G≠0} Re[V_xc*(G)·S(G)·(dρ_c/dG)]·G_iG_j/|G|
//
// 通量权重 w_G = −Re[V_xc*(G)·S(G)·dρ_c/dG]/|G|（唯一的 1/|G| 在此吸收；coupling 原语只做
// G_iG_j 的单次计数，**不出现第二个 2**）。S(G) 是**单位权重**离子结构因子（芯随原子，
// 复用 calc_structure_factor；不是电荷权重 S_Z）。
//
// 参数（nmesh = grid_radius.size()，ng = g_cart.size()/3）：
//   cd                 归约域（**池内**：V_xc/S/ρ_c 同池分布；6 分量 allreduce）。
//   vxc_g              本 rank 球内 v_xc(G)（Hartree），[ng] complex（调用方 FFT 提供，冻结）。
//   structure_factor   对应 S(G)（单位权重），[ng] complex。
//   g_cart             G（Bohr⁻¹），行主序 [ng*3]（**不是 G+k**）。
//   g_squared          对应 |G|² [ng]（Bohr⁻²；与 g_cart 同一批 G）。
//   grid_radius/grid_weights/core_radial  UPF 径向网格与 ρ_c(r)（**体密度**），[nmesh]。
//   nlcc_energy        E_cc = ∫v_xc ρ_c dr（Hartree，**含 G=0**；本核不重算）。
//   volume             Ω（Bohr³，> 0）。
//   derivative_integrand_scratch [nmesh]（r³ρ_c rab）。
//   radial_derivative_scratch    [ng]（type0 的 l=1 变换）。
//   core_derivative_scratch      [ng]（dρ_c/dG，随后可复用）。
//   weights_scratch              [ng]（w_G = −Re[V*S dρ_c/dG]/|G|，G=0 置 0）。
//   stress_6                     输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 归约：局部通量部分和 allreduce；−δ·E_cc/Ω 在归约结果上加一次（防 P 倍放大）。
// 零热路径分配；禁 (ng, nmesh) 稠密表（逐 G O(nmesh) 求和）；禁 ng×ng。
// 空本地集（ng == 0 或 nmesh == 0）是合法退化：仍参与 allreduce，只剩（或全零）对角项。
StressStatus calc_stress_nlcc(
    const CommunicationDomain& cd, std::span<const std::complex<double>> vxc_g,
    std::span<const std::complex<double>> structure_factor, std::span<const double> g_cart,
    std::span<const double> g_squared, std::span<const double> grid_radius,
    std::span<const double> grid_weights, std::span<const double> core_radial, double nlcc_energy,
    double volume, std::span<double> derivative_integrand_scratch,
    std::span<double> radial_derivative_scratch, std::span<double> core_derivative_scratch,
    std::span<double> weights_scratch, std::span<double> stress_6);

// ---------------------------------------------------------------------------------
// 第四子卡：Ewald 离子-离子项（report ⑥），复用上面的累加器/原语/状态码/约定边界。
// ---------------------------------------------------------------------------------
// 约定：σ = +(1/Ω)∂E/∂ε（拉伸正）、Hartree、e2 = 1；Ω 为 Bohr³，G 为 Bohr⁻¹，α 为 Bohr⁻²。
// 能量（与 Python `adm.scf.ewald.calc_ewald_energy` 同口径）：
//
//   E_ewald = ½·[Σ_R + Σ_G − Σ_{G=0} − Σ_self]
//   Σ_G     = (4π/Ω)·Σ_{G≠0} |S_Z(G)|²·exp(−G²/4α)/G²,   S_Z(G) = Σ_a Z_a e^{iG·R_a}
//   Σ_R     = Σ_pairs Z_aZ_b·erfc(√α r)/r            （周期镜像 pair 列表，r > 0）
//   Σ_{G=0} = (4π/Ω)·Q²/(4α),   Q = Σ_a Z_a（每晶胞总离子电荷）
//   Σ_self  = 2√(α/π)·Σ_a Z_a²                       （ε 无显式依赖 ⇒ 不进应力）
//
// 本卡**只做应力组装**，三部分（全部经退化算例的独立前向 FD 钉死，不照抄 report/外部实现）：
//
//   σ^rec_ij  = −δ_ij·(E_rec/Ω) + (4π/Ω²)·Σ_{G≠0} |S_Z|²e^{−G²/4α}(G²/4α+1)·G_iG_j/G⁴
//   σ^real_ij = −(1/2Ω)·Σ_pairs Z_aZ_b·r_i r_j·[erfc(√α r)/r³ + 2√(α/π)e^{−αr²}/r²]
//   σ^bg_ij   = +δ_ij·πQ²/(2αΩ²)
//
// 推导（供复核）：G(ε) = (1+ε)^{-T}G、Ω(ε) = det(1+ε)·Ω₀、原子分数坐标固定 ⇒ S_Z 应变不变；
// ∂|G|²/∂ε_ij = −2G_iG_j 是唯一求导原语（coupling 原语单次计数，**不另写第二个 2**）。
//   * rec：E_rec = (2π/Ω)Σ|S_Z|²e^{−G²/4α}/G² 的 1/Ω 因子在应变下是 1/det ⇒ det 导数给
//     −δ_ij·E_rec（再经 σ = (1/Ω)∂E/∂ε 得 −δ_ij·E_rec/Ω）；高斯/库仑核的 G² 导数给
//     ∂E/∂ε 里的 (4π/Ω)|S_Z|²e^{−G²/4α}(G²/4α+1)G_iG_j/G⁴，**进入应力再除一次 Ω ⇒
//     σ 的通量是 (4π/Ω²)·…**（正号）。report ⑥ 写 (4π/Ω)（少一次 1/Ω）；退化算例的独立
//     FD 唯一选中 Ω²，故不照抄。
//   * real：d → (1+ε)d ⇒ ∂r/∂ε_ij = d_i d_j/r；erfc 核 f(r)=erfc(√α r)/r 的
//     f'(r) = −erfc(√α r)/r² − 2√(α/π)e^{−αr²}/r ⇒ **负号**（含能量前的 ½，只除一次 Ω）。
//   * 背景：E_bg = −½·(4π/Ω)Q²/(4α) ∝ 1/Ω ⇒ ∂E_bg/∂ε_ij = +δ_ij·πQ²/(2αΩ)，故
//     σ_bg = **+δ_ij·πQ²/(2αΩ²)**：Ω 幂 = −2、α 单位 Bohr⁻²、系数 π/2（=4π/8）。
//     report ⑥ 只写「∝Q²/(αΩ²)」，未给系数/幂次/单位；本卡用**单原子**（Q=Z）与
//     **两点电荷**（Q 可为 0）的独立前向 FD 钉死（过程与 h/容差实测见
//     tests/data/stress_ewald/README.md）。Q = 0（中性）时该项精确为 0。
//
// 输入取 span（本核**不**重算 Ewald 能量、**不**枚举周期镜像 pair、**不**算 S_Z、**不**搜 α；
// 调用方/golden 镜像 Python `adm.scf.ewald`，未来 C++ Ewald 能量卡共享同一批输入）：
//   charge_structure_factor  S_Z(G) [ng] complex —— **电荷权重**结构因子（不是
//                       calc_structure_factor 的单位权重 S；|S_Z|² 与相因子符号约定无关）。
//   g_cart / g_squared  本 rank 球内 G（行主序 [ng*3]）与 |G|² [ng]（须与 g_cart 一致）。
//   alpha               Ewald 分裂参数 α（Bohr⁻²，> 0）。与能量侧**同一值**：α 按参考胞
//                       选定后视为常数，不随应变重选（否则会多出 ∂α/∂ε 项）。
//   ewald_reciprocal_energy  E_rec = (2π/Ω)Σ_{G≠0}|S_Z|²e^{−G²/4α}/G²（Hartree，**输入标量**）。
//   total_charge        Q = Σ_a Z_a（每晶胞，无量纲；可为 0）。
//   volume              Ω（Bohr³，> 0）。
//   pair_vectors        [npairs*3] 参考胞 pair 矢量 R+τ_a−τ_b（Bohr；调用方按固定分数壳层
//                       枚举周期镜像，rmax 约定见 Python `_RADIUS_FACTOR/√α`）。
//   pair_distances      [npairs] r = |pair_vectors|（须 > 0；r → 0 自能项由调用方排除）。
//   pair_charge_products [npairs] Z_a·Z_b。
//   weights_scratch     调用方预分配，长 ≥ max(ng, npairs)：
//                       先装 rec 通量权重，再复用装 pair 径向核系数。
//
// G = 0 处理：rec 通量 Σ_{G≠0} 显式跳 G=0（G⁴ 分母发散，权重置 0；同 Hartree/NLCC 的掩码
// 写法，`calc_strain_coupling_6` 对 0 权重不再读方向）。G=0 的贡献只经对角 −δ·E_rec/Ω 与
// 背景 +δ·πQ²/(2αΩ²) 进入。
//
// 归约域分层（接口先行裁决）：G 球按 T003 分布在各 rank ⇒ rec 通量是**本地部分和**；
// pair 列表沿 cd 划分（**不复制**，复制会 P 倍重复计数）⇒ pair 和也是本地部分和。
// 二者都是线性项，合并成**一次 cd allreduce**。E_rec/Q/Ω 是全局标量 ⇒ 对角两项
// （−E_rec/Ω 与 πQ²/(2αΩ²)）在归约结果上各加一次（防 P 倍放大，同 stress-01/02/03）。
// cd 必须覆盖 G 球与 pair 列表的**全部所有者**：G 在池内分布时传池内域，pair 列表也只在
// 池内划分（跨池不复制）。
// 空本地集（ng == 0 且 npairs == 0）是合法退化：仍参与 allreduce，只剩对角项。
//
// 零热路径分配（ADR-0019）；逐 G O(1) + 逐 pair O(1)；**禁 ng×ng、禁 (ng,pair) 稠密表**。
StressStatus calc_stress_ewald(const CommunicationDomain& cd,
                               std::span<const std::complex<double>> charge_structure_factor,
                               std::span<const double> g_cart, std::span<const double> g_squared,
                               double alpha, double ewald_reciprocal_energy, double total_charge,
                               double volume, std::span<const double> pair_vectors,
                               std::span<const double> pair_distances,
                               std::span<const double> pair_charge_products,
                               std::span<double> weights_scratch, std::span<double> stress_6);

// ---------------------------------------------------------------------------------
// 第五子卡：Kleinman-Bylander 非局域赝势项（report ⑤），复用上面的累加器/原语/状态码/
// 约定边界与 `adm/scf/kb.h` 的分解（P/G+k、C、径向球坐标变换、实球谐），**不改**它们。
// ---------------------------------------------------------------------------------
// 约定：σ = +(1/Ω)∂E/∂ε（拉伸正）、Hartree、e2 = 1；q = G+k（Bohr⁻¹）；Ω 为 Bohr³。
// 能量（与 `adm.scf.kb.calc_kb_operator` 及 KB 序 P/C 严格同口径）：
//
//   E_k(ε) = (1/Ω(ε))·Σ_n f_nk·Σ_{ab} C_ab·conj(becp_{n,a}(ε))·becp_{n,b}(ε)
//   becp_{n,a}(ε) = Σ_G conj(P[G,a](ε))·c_{n,G}     （c 固定 = 参考胞的平面波系数）
//   P[G,a](ε) = β̃_p(q(ε))·Y_lm 结构·e^{−i q(ε)·R_a(ε)},  q = (G+k) → (1+ε)^{-T}(G+k)
//
// **相位应变不变**（本卡的关键简化，已由退化 FD 复核）：原子分数坐标固定 ⇒ R_a → (1+ε)R_a，
// 故 q(ε)·R_a(ε) = q·R_a 精确不变 ⇒ ∂P/∂ε 只来自 ∂β̃/∂ε，相位无导数。同理结构因子（含
// 单原子 R = 0）不受影响。**不做**「固定笛卡尔坐标、给相位补 −i q_i R_j」的另一套约定。
//
// ∂β̃/∂ε 分解（l 只有 0/1；球谐取值消费通用核 calc_spherical_harmonic）：
//
//   β̃_p(q) = 4π(−i)^l·Y_lm(q̂)·R_p(|q|),   R_p(|q|) = Σ_k (rβ)_{p,k}·r_k·rab_k·j_l(|q|r_k)
//   ∂β̃/∂ε_ij = 4π(−i)^l·[ (∂Y_lm/∂ε_ij)·R_p + Y_lm·R_p'(|q|)·∂|q|/∂ε_ij ]
//   ∂|q|/∂ε_ij = −q_i q_j/|q|                （**唯一求导原语** ∂|q|²/∂ε = −2q_iq_j 的 |q| 形式）
//   l = 0: ∂Y_00/∂ε_ij = 0                      （s 通道**只有径向**导数，锚点见测试）
//   l = 1: ∂Y_1m/∂ε_ij = √(3/4π)·[ −δ_{j,comp}·q_i/|q| + q_comp·q_i q_j/|q|³ ]
//          comp = {−1→y, 0→z, 1→x}（与 kb.h 的映射一致）；无 G+k 取向时整列精确为 0。
//   R_p'(|q|) = Σ_k (rβ)_{p,k}·r_k·rab_k·r_k·j_l'(|q|r_k),  j_0' = −j_1,  j_1' = j_0 − 2j_1/x
//          （**复用 bessel.h 的 j_l**，不另造导数表；j_1' 的两个变换都走
//          calc_radial_bessel_transform）
//
// 组装（推导链）：∂E/∂ε 经 ∂Ω/∂ε_ij = δ_ij·Ω 与 ∂becp/∂ε 两项；由 C 实对称得两个
// conj(dbecp)·becp 项相等，故
//
//   σ^nl_ij = −δ_ij·G_k/Ω² + (2/Ω²)·Σ_n f_nk·Σ_{ab} C_ab·Re[conj(dbecp^{ij}_{n,a})·becp_{n,b}]
//   G_k     = Σ_n f_nk·Σ_{ab} C_ab·conj(becp_{n,a})·becp_{n,b}      （实标量，全局）
//
// 对角项 −δ·G_k/Ω² = −δ·E_k/Ω 是**全局标量**（becp 已是全 G 归约后的输入），在归约结果上
// 加一次（防 P 倍放大，同 stress-01..04）；通量项的 2/Ω² 是上面两项之和的唯一正确系数。
//
// **report ⑤ 的 −ε_nk·⟨β_a|β_b⟩ 项不进入 NCPP 应力**（本卡用退化 FD 钉死，见
// tools/gen_stress_nonlocal_golden.py 与 tests/data/stress_nonlocal/README.md）：
// 该形式是**超软（USPP）增强重叠**的应力项；本仓库的 NCPP 模型能量 E_k(ε) 对固定系数 c 的
// 应变导数**没有**它——把 q_ab 加进去会让解析值偏离独立 FD 数个量级。因此生产公式不含 q_ab；
// `calc_kb_projector_overlap` 只提供钉死该陷阱所需的 q_ab 操作数（bare 球上的 P†P），
// 由 TrapPinning 测试证明其系数必须为 0。report 的 1/Ω 单因子与缺 2 也同样被 FD 否决。
//
// 归约域（接口先行裁决）：G 按 T003 分布 ⇒ 每个应变分量的 dbecp 是**本地部分和**，须
// `cd` allreduce（becp 作为输入已经是 hpsi_kb 归约过的全局量，不重复归约）；dbecp×C×becp 的
// 收缩**非线性**，故必须归约 dbecp 本身（rank 长向量的全 G 和），不能只归约标量。
// cd 必须覆盖 G 球的全部所有者。空本地集（ng == 0）是合法退化：仍参与 allreduce。
//
// 内存（ADR-0019）：dbecp 张量 (nk, nband, 6, rank) **绝不物化**——本核逐应变分量算
// ∂P（(ng,rank) 复用同一 scratch）→ 立即收缩成 6 个标量，只有 (nband, rank) 的 dbecp
// 活到收缩完；**禁 ng×ng**（q_ab 也只有 rank×rank）；热路径零堆分配。

// KB 投影子径向部分及其 |q| 导数：R_p(|q|) 与 R_p'(|q|)（**无量纲径向因子**，不含 4π(−i)^l
// 与球谐；与 kb.h 的径向契约同一约定）。
//
//   R_p(q)  = Σ_k (rβ)_{p,k}·r_k·rab_k·j_{l_p}(q·r_k)          （= kb 的 radial_fourier）
//   R_p'(q) = Σ_k (rβ)_{p,k}·r_k·rab_k·r_k·j_{l_p}'(q·r_k)     （多一个 r 来自 d j_l(qr)/dq）
//   l = 0: R_0'(q) = −Σ_k integrand_k·r_k·j_1(q r_k)
//   l = 1: R_1'(q) = Σ_k integrand_k·r_k·[j_0(q r_k) − 2·j_1(q r_k)/(q r_k)]
//          = T_0(integrand·r) − 2·R_1(q)/q    （T_m = l=m 的径向变换；R_1 即上文输出）
//
// G+k = 0：l = 1 的 R_1'(0) 写成 0（该行投影子整列被遮蔽，见 calc_kb_projector_derivative）；
// l = 0 的 R_0'(0) = 0 是 j_1(0) = 0 的自然结果。逐 q 内层对径向网格标量累加（**禁物化
// (ng, nmesh) 稠密 j 表**）；只用一个 nmesh 长的 integrand scratch（两遍复写）。
//
// 参数：beta_radial (nproj, nmesh) 的 r·β(r)（UPF 原样）、angular_momenta (nproj,)、
// grid_radius/grid_weights (nmesh,)、g_norm (ng,) = |G+k|（调用方按 G 球算好，消去与 kb 的重复
// 归一化）、integrand (nmesh,) scratch、radial_fourier (nproj, ng) 输出、radial_derivative 输出。
// 不变量（debug 断言）：形状与上述一致；l_p ∈ {0, 1}（高 l 需另立卡，与 kb.h 同域）。
void calc_kb_radial_derivative(std::span<const double> beta_radial,
                               std::span<const int> angular_momenta,
                               std::span<const double> grid_radius,
                               std::span<const double> grid_weights, std::span<const double> g_norm,
                               std::span<double> integrand, std::span<double> radial_fourier,
                               std::span<double> radial_derivative);

// KB 投影子 P 对**一个**对称应变分量的导数 ∂P/∂ε_ij（(ng, rank) complex，列序与
// kb.h 的 (l, m, atom, projector) 一致：l 升序、m 从 −l 到 +l）。
//
//   ∂P[G,(l,m,atom,p)]/∂ε_ij
//     = 4π(−i)^l·e^{−i(G+k)·R_atom}·[ (∂Y_lm/∂ε_ij)·R_p(|q|) + Y_lm(q̂)·R_p'(|q|)·(−q_i q_j/|q|) ]
//
// 逐列逐 G O(1)：Y_lm 由 calc_spherical_harmonic 填（复用，不改），∂Y_lm/∂ε 由本层内部的
// 小 helper（l = 0 → 0；l = 1 的上式）就地算，**没有**新的公共球谐导数 API。相位 e^{−i q·R}
// 从 atom_phase scratch 复用（逐原子重算，与 kb 同做法）。
// G+k = 0 的 l ≥ 1 行精确为 0（q(ε) 在该行恒为 0 ⇒ 导数也为 0；l = 0 不受影响）。
//
// 参数：angular_momenta/atom_positions/g_shifted/g_norm/unit_vectors 与 kb 同义（g_norm 与
// unit_vectors 由调用方给出，避免每分量重算；unit_vectors 的 0/0 保护与 kb 一致）；
// radial_fourier/radial_derivative 为 calc_kb_radial_derivative 的输出；strain_row/strain_column
// 是 ε 的**独立**分量下标（0..2，可相等）；harmonic (ng,) 与 atom_phase (ng,) 为 scratch；
// projector_derivative 输出 (ng, rank) complex。
// 不变量（debug 断言）：g_shifted/g_norm/unit_vectors/harmonic/atom_phase 长 ng；radial_* 为
// (nproj, ng)；projector_derivative 为 (ng, rank)，rank 由 angular_momenta 与 natom 推出（同 kb）。
void calc_kb_projector_derivative(std::span<const int> angular_momenta,
                                  std::span<const double> atom_positions,
                                  std::span<const double> g_shifted, std::span<const double> g_norm,
                                  std::span<const double> unit_vectors,
                                  std::span<const double> radial_fourier,
                                  std::span<const double> radial_derivative, std::size_t strain_row,
                                  std::size_t strain_column, std::span<double> harmonic,
                                  std::span<std::complex<double>> atom_phase,
                                  std::span<std::complex<double>> projector_derivative);

// 投影子重叠 q_ab = Σ_{G∈bare 球} conj(P[G,a])·P[G,b]（rank×rank，Hermitian；bare 球 = k = 0
// 的参考 G 球，故与 k 无关、单物种）。**只作钉死 report ⑤ 陷阱的操作数**：NCPP 应力公式不含
// 这一项（见上面的推导与 README 的 FD 差量），生产路径不消费它的输出。
//
// 实现上是给定 bare 投影子矩阵 P 的 P†P（P 由 KB 序投影在 g_shifted = G 时给出），
// 因此与 kb.h 的列序/相位/4π(−i)^l 约定自动一致，不复制任何公式；也便于测试用 P†P 恒等式交叉。
//
// 参数：projectors (ng, rank) complex（bare 球上的 P）、rank、overlap 输出 (rank, rank) complex。
// rank == 0 是合法退化（overlap 为空）。禁止 (ng, ng) 中转：逐 G 只累 rank×rank。
void calc_kb_projector_overlap(std::span<const std::complex<double>> projectors, std::size_t rank,
                               std::span<std::complex<double>> overlap);

// KB 非局域应力项（report ⑤，NCPP 口径）：
//   σ^nl_ij = −δ_ij·G_k/Ω² + (2/Ω²)·Σ_n f_nk·Σ_{ab} C_ab·Re[conj(dbecp^{ij}_{n,a})·becp_{n,b}]
//
// 本函数只处理**一个 k 点**（与 calc_stress_kinetic 同粒度；k 权重由逐 k 的 driver 在累加时乘）。
// becp 是**输入**（hpsi_kb 已算过并做过全 G allreduce，避免重复）；dbecp 由本核新建。
//
// 6 个应变分量各自流式计算 ∂P → 本 rank 的 dbecp 部分和 → 与全局 becp 收缩成本地标量。
// **收缩必须用本地 dbecp 部分和**：通量 Σ_ab C_ab·Re[conj(dbecp_a)·becp_b] 对 dbecp 是线性的，
// 而对 becp（已全局）不是——先把 dbecp allreduce 成全局量再收缩，会让每个 rank 都得到**全量**
// 通量，随后的 6 分量 allreduce 就把结果放大 P 倍（KbReductionTest 的 mpirun-n2/n4 钉住此陷阱）。
// 因此本核只在最后做一次 6 分量 allreduce（每分量 6 个 double，而不是 rank·nband 个复数），
// 不物化 dbecp 全张量、不物化 (nb,rank,6)。
//
// 参数（全部行主序；长度不变量见下）：
//   cd                 归约域（**全局**：G 按 T003 分布；6 分量通量一次 allreduce）。
//   occupation         (nb,) f_nk（f = 0 的带精确跳过）。
//   wfc_bands          (nb, ng) 本 rank 球内波函数系数 c_nk(G)（无量纲；**参考胞固定**）。
//   kb_overlap         (nb, rank) becp_{n,a} = ⟨ψ_n|β_a⟩（**全局**，hpsi_kb 输出；必须已归约）。
//   beta_radial        (nproj, nmesh) UPF 的 r·β(r)；angular_momenta (nproj,) l ∈ {0,1}。
//   channel_coupling   (rank, rank) C = δ_ab·D_ij（Hartree，kb_c 的物种对角块；
//                      跨 m / 跨 l / 跨原子元素为 0）。
//   atom_positions     (natom, 3) Bohr（相位用；分数坐标固定 ⇒ 应变不变）。
//   g_shifted          (ng, 3) 本 rank 球内 G+k（Bohr⁻¹）。
//   grid_radius/grid_weights (nmesh,) UPF 径向网格 r 与 rab。
//   volume             Ω（Bohr³，> 0）。
//   g_norm (ng,)、unit_vectors (ng,3)、integrand (nmesh,)、radial_fourier (nproj,ng)、
//   radial_derivative (nproj,ng)、harmonic (ng,)、atom_phase (ng,)、
//   projector_derivative (ng,rank)、kb_derivative_local (nb,rank)
//                      —— 调用方预分配 scratch；kb_derivative_local 存本 rank 的 dbecp 部分和，
//                      每个分量复用同一块（**禁止**把 6 个分量都存下来）。
//   stress_6           输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 空本地集（ng == 0）或 nb == 0 / rank == 0 都是合法退化：仍参与 allreduce，结果只剩
// （或全无）对角项。体积非正/非有限 → BAD_VALUE；形状不符 → BAD_SHAPE（在任何集合通信之前
// 完成校验，各 rank 形状必须一致）。
StressStatus calc_stress_nonlocal(
    const CommunicationDomain& cd, std::span<const double> occupation,
    std::span<const std::complex<double>> wfc_bands,
    std::span<const std::complex<double>> kb_overlap, std::span<const double> beta_radial,
    std::span<const int> angular_momenta, std::span<const double> channel_coupling,
    std::span<const double> atom_positions, std::span<const double> g_shifted,
    std::span<const double> grid_radius, std::span<const double> grid_weights, double volume,
    std::span<double> g_norm, std::span<double> unit_vectors, std::span<double> integrand,
    std::span<double> radial_fourier, std::span<double> radial_derivative,
    std::span<double> harmonic, std::span<std::complex<double>> atom_phase,
    std::span<std::complex<double>> projector_derivative,
    std::span<std::complex<double>> kb_derivative_local, std::span<double> stress_6);

// ---------------------------------------------------------------------------------
// 第六子卡（收官）：七项总装 —— 总应力 = Σ_k w_k·(动能 + 非局域) + 五个全局项
// ---------------------------------------------------------------------------------
// 公式（本仓库约定 σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1；与 stress-01..05 同一套）：
//
//   σ_total = Σ_k w_k·[σ^kin(k) + σ^nl(k)]
//             + σ^har + σ^xc + σ^loc + σ^cc + σ^ewald
//
// **接口先行裁决（ADR-0020 阶段 2）——thin accumulator（混合式②/③）**：本函数**不**计算
// 七项、**不**持有任何未变的 SCF 场、**不**做 k 点的昂贵循环、**不**做集合通信。它只负责
// 「把调用方 driver 已算好的七项 6 分量按 k 权重加和」这一件最容易出约定/计数错的事：
//   * 逐 k 项（动能 / 非局域）：driver 在 k 循环里对每个 k 调 `calc_stress_kinetic` /
//     `calc_stress_nonlocal`（它们的全局 cd allreduce 是**内核内部完成**的），把得到的
//     `(nk, 6)` 行主序数组交给本函数；**k 权重在求和里乘一次**。
//   * 全局项（Hartree / XC / 局域 / NLCC / Ewald）：各算一次，各交一个 Voigt 6。
// 为什么 k 循环不放进 C++：k 循环天然属于 SCF driver（wave-3/16 的 Python 编排或 C++ SCF
// face），而七项各自的输入契约差异极大（G 球、径向表、pair 列表、becp…），在 C++ 总装层
// 重取全部输入会造出首个「重编排器」，与 ADR-0015/0019 的分层相反。见
// docs/tasks/backlog/BL-stress-analytic-06.md 的接口裁决记录。
//
// ---------------------------------------------------------------------------------
// 异构归约域与「同口径」契约（本层**不做通信**的理由）
// ---------------------------------------------------------------------------------
// 七项的归约域各不相同，但都已在**各自内核内完成**：
//   * 逐 k 项：Global `cd`（各 k 的 G 球按 T003 分布）；内核 allreduce 后 6 分量是**该 k 的
//     全局值**，在每个 rank 上逐位相同；
//   * 全局项：池内 `cd`（Hartree/XC/局域/NLCC）或覆盖 G 球 + pair 所有者的 `cd`（Ewald）；
//   * 每一项的 δ·E/Ω 对角（及 Ewald 背景）都在归约结果上加**一次**（防 P 倍）。
// 因此本层**必须不**再做 allreduce：k 循环在所有 rank 上**复制**执行（每个 k 的 G 球在池内
// 分布），逐 k 全局值在所有 rank 相同，局部加权求和就是全 k 求和；再 allreduce 会放大 P 倍。
// 若 driver 将来把 k 点**跨不相交的 rank 组**分布，则必须由 driver 在调用本函数前把各组
// 的加权贡献合并成一个全局 6 分量（小卡不做该拓扑）。总 FD 验证在 P = 1/2/4 上用同一份
// golden 钉住这一点（tests/data/stress_total/README.md 与 StressTotalReductionTest）。
//
// ---------------------------------------------------------------------------------
// 各分项能量标量的口径（本层**不接收**能量标量）
// ---------------------------------------------------------------------------------
// 每一项的 −δ·E_term/Ω（Ewald 另有 +δ·πQ²/(2αΩ²)）已在该内核里加过**一次**。本层只加
// 6 分量、**绝不**再补对角：`E_H/E_xc/∫v_xcρ/E_loc/E_cc/E_rec/G_k` 的口径（含/不含 G=0、
// Hartree vs Ry、1/Ω 幂）全部由各分项卡定义，本层不重算也不重加。重复计数（尤其中对角）
// 由 StressTotalPinningTest.DuplicateHartreeIsRejectedByTotalFiniteDifference + 总 FD 永久钉死。
//
// ---------------------------------------------------------------------------------
// 约定一致性（本卡核心，总 FD 钉死）
// ---------------------------------------------------------------------------------
// 动能用归一化系数 c（`E_kin = ½Σf|c|²|q|²`，**无显式 1/Ω**），非局域用 bare
// `becp = c†P`（`E_nl = (1/Ω)ΣC|becp|²`，**显式 1/Ω**）。两者逐分项自洽，但「七项求和是否
// 约定一致」无法由逐分项 FD 判定，只能对**总能量**
//
//     E_total(ε) = Σ_k w_k[E_kin,k + E_nl,k] + E_H + E_xc + E_loc + E_cc + E_ewald
//
// 做独立前向 FD：`tools/gen_stress_total_golden.py` 用与前五个生成器**完全相同**的中间量
// （同一 ρ(G)/ρ(r)/v_xc/ψ/f/S(G)/V_loc/ρ_c/Ewald 输入与同一仿射变形约定），对固定参考 G 集合
// 只做 `G(ε) = (1+ε)^{-T}G`、`Ω(ε) = det(1+ε)Ω₀`、`ρ → ρ/det`、`d → (1+ε)d` 的变形。实测
// max|σ_analytic − σ_fd|：三斜一般用例 1.3e-9、立方 2.0e-10、单原子大胞 2.2e-10（h = 1e-4）；
// 而「动能补 1/Ω」「非局域去 1/Ω」两种错约定与总 FD 差 2.1e-2 / 2.8e-1（三斜用例），
// StressTotalPinningTest.ConventionMismatchIsRejectedByTotalFiniteDifference 永久断言
// `|wrong − fd| > 1e-4` 且 `|correct − fd| < 1e-6`。
//
// ---------------------------------------------------------------------------------
// 内存 / 错误处理
// ---------------------------------------------------------------------------------
// 零热路径分配（ADR-0019）：只读 `nk·6` 的输入 + 6 个标量累加器（栈上 std::array）；
// 不需要 scratch，**禁 ng×ng**（本层看不到 ng）。
// 返回 `StressStatus`（ADR-0027 禁则 5）：形状不符 → BAD_SHAPE；Ω ≤ 0/非有限、k 权重非有限或
// 为负、任一贡献非有限 → BAD_VALUE。校验在**任何写入之前**完成，出错时 stress_6 不被修改
// （不用零桩假装成功）。本层无集合通信，故不存在形状失配的通信死锁。
//
// 参数（全部行主序；Voigt 序 xx/yy/zz/yz/xz/xy）：
//   volume                 Ω（Bohr³，> 0）。仅作一致性守卫：七项贡献必须来自同一 Ω；本层
//                         不再除 1/Ω（`1/Ω` 已在各分项各除一次）。
//   k_weights              (nk,) k 点权重（调用方积分权重，逐字使用；非负有限；不强制和为 1）。
//   kinetic_by_k           (nk, 6) 每个 k 的动能应力（`calc_stress_kinetic`
//   输出，**已全局归约**）。 nonlocal_by_k          (nk, 6) 每个 k
//   的非局域应力（`calc_stress_nonlocal` 输出，**已全局归约**）。 hartree_6 /
//   exchange_correlation_6 / local_6 / nlcc_6 / ewald_6
//                          各 6 分量全局项应力（对应分项内核输出，各**只加一次**）。
//   stress_6               输出 Voigt 6（Hartree/Bohr³），**覆盖写**。
//
// 退化：`nk == 0` 合法（只有全局项，等价于 k 求和为空）；所有输入为 0 时输出全 0。
// 四舍五入的求和顺序固定为「先 k 加权和、后按 Voigt 分量加全局项」，C++ 与 numpy 的差只来自
// 最后 6 次的加法顺序（实测 ≤1e-15 相对）。
StressStatus calc_stress_total(double volume, std::span<const double> k_weights,
                               std::span<const double> kinetic_by_k,
                               std::span<const double> nonlocal_by_k,
                               std::span<const double> hartree_6,
                               std::span<const double> exchange_correlation_6,
                               std::span<const double> local_6, std::span<const double> nlcc_6,
                               std::span<const double> ewald_6, std::span<double> stress_6);

} // namespace adm
