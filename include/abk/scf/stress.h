#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <span>

#include "abk/parallel/communication_domain.h"

// ADR-0013 分层的 scf 层：**解析应力**的第一子卡（动能 / Hartree / XC 三项）。
// 对应 Python 有限差分参考 `python/abk/scf/stress.py`（wave-2/16）——本头的三项各自对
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
// （对称应变扰动 ε_ij = ε_ji = h 的矩阵元导数，**不含工程剪切的 2 倍**）。
//
// 错误处理（ADR-0027 禁则 5）：返回 `StressStatus`，不抛异常、不 abort；出错时输出未定义
// （不用零桩假装成功）。形状校验必须在**任何集合通信之前**完成，且各 rank 的入参形状必须一致
// （不一致是调用方的程序错误，会导致集合通信失配）。

namespace abk {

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

} // namespace abk
