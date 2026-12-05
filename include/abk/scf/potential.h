#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "abk/pw/planewave_parallel_mapping.h"

// ADR-0013 分层的 scf 层（SCF 哈密顿量的对角场）：本头装**三个 elementwise 内核**，
// 都不做通信、不做 FFT，只消费本 rank 的索引/系数（T003 本地系数序）或实空间 slab：
//   1. calc_g_squared_kinetic —— 由 Miller 指标 + 倒格基本矢得到 g_cart / |G|² / 动能对角；
//      对应 Python `abk.scf.planewave.enumerate_planewaves` 的 g_cart / g2 / kinetic（Γ 球，无 k
//      偏移）。
//   2. calc_vhartree —— Hartree 势 vh(G) = 4πρ(G)/|G|²，G=0 分量取 0（中性化）；
//      对应 Python `abk.scf.potential.calc_vhartree`（ADR-0017：先 Python 验证再下沉）。
//   3. calc_exc_vxc_pz —— 实空间 LDA（Perdew-Zunger 1981 参数化）交换关联场 ε_xc / v_xc，
//      逐格点，消费实空间 ρ slab（wave-3/03 产出）；对应 Python
//      `abk.scf.potential.calc_exc_vxc_lda_pz`（ADR-0017：先 Python 验证再下沉）。
//
// 为什么在 scf 层：三者的输出都是 SCF 哈密顿量的对角场（动能对角 / 库仑对角 / XC 对角），与
// wave-3/03 的实空间密度同层；局域赝势与 KB 投影子不在此头（后续波次）。
//
// 单位（RULES §5 原子单位）：g_cart = Bohr⁻¹、g_squared = Bohr⁻²、kinetic = Hartree（ħ²/2m=1）、
// vh = Hartree、exc = Hartree/电子、vxc = Hartree。倒格基本矢约定取自 T002：reciprocal_lattice
// 的行是 b_i、a_i·b_j = 2π δ_ij（2π 已吸收进倒格矢量），故 |G|² 直接是笛卡尔模方，不再乘 (2π)²。
//
// 单一规范索引序（ADR-0013）：per-k 行按 [ik * ngmax + ig] 排（k 外、本地 G 连续），与 T003 同
// 一套；某 k 有效长度 ng_per_k[ik] < ngmax 时尾部 padding 由计数标出（本头将其置零，不含物理量）。
// 实空间 slab 是 [iz][iy][ix]、x 最快（同 wave-3/01–03）。
//
// 内存生命周期（ADR-0019）：所有输出由调用方预分配并跨调用复用；本头函数不做堆分配，
// elementwise 逐系数/逐格点、无临时大数组（GPU 后置时天然逐元素并行）。

namespace abk {

// 由本 rank 的 Miller 指标逐系数算倒格矢、模方与动能对角（Γ 球，**无 k 偏移**）。
//
// 逐本地 G（局部系数序 [ik*ngmax + ig]）：
//   g_cart   = M @ reciprocal_lattice      （M = (h,k,l) 整数指标行，Bohr⁻¹）
//   g_squared = g_cart · g_cart            （Bohr⁻²）
//   kinetic   = 0.5 * g_squared            （Hartree）
//
// 参数：
//   map                 T003 映射：本 rank 球内系数的整数指标 g_miller_index[(h,k,l)] 与计数。
//                       nk 可为 0（本 rank 无系数，此时什么也不写）；ng_per_k[ik] 之外的
//                       尾部 padding 被置零（不携带物理量）。
//   reciprocal_lattice  T002 方案里的倒格基本矢，**行主序 3x3**（第 i 行 = b_i，Bohr⁻¹）。
//   g_cart             输出 [nk*ngmax*3] double（Bohr⁻¹），逐 G 三个笛卡尔分量连续存。
//   g_squared          输出 [nk*ngmax] double（Bohr⁻²）。
//   kinetic            输出 [nk*ngmax] double（Hartree）；调用方按 [ik*ngmax+ig] 取用。
//
// 三个输出长度须分别等于 3*nk*ngmax、nk*ngmax、nk*ngmax（不变量，debug 断言）。
// 命名说明：g_squared/kinetic 是物理量，按 type-register 的 T003 边界**不由映射携带**，
// 由本 free function 算（ADR-0009：物理量计算用 calc_<具体量>）。
void calc_g_squared_kinetic(const PlanewaveParallelMapping& map,
                            std::span<const double, 9> reciprocal_lattice, std::span<double> g_cart,
                            std::span<double> g_squared, std::span<double> kinetic);

// Hartree 势的倒空间值（G 空间逐系数、无通信无 FFT）：
//   g_squared > 0 → vh(G) = 4π·ρ(G)/|G|²
//   g_squared <= 0 → vh(G) = 0
//
// 判据与 Python 逐字一致（nonzero = g2 > 0）。G=0 置零即"中性化"：周期体系里电子与补偿正电荷
// 背景的 G=0 库仑项精确抵消，保留它会让 1/G² 发散（精确 0，不是近似）。
//
// 参数：
//   rho_g      本 rank 球内密度倒空间系数 [ng] complex128（Bohr⁻³，wave-3/02/03 产出）。
//   g_squared  对应 |G|² [ng] double（Bohr⁻²，calc_g_squared_kinetic 的输出）。
//   vh_g       输出 [ng] complex128（Hartree），调用方预分配复用。
//
// 三者长度须相等（不变量，debug 断言）。
void calc_vhartree(std::span<const std::complex<double>> rho_g, std::span<const double> g_squared,
                   std::span<std::complex<double>> vh_g);

// LDA（Perdew-Zunger 1981 参数化）的 ε_xc 与 v_xc，实空间逐格点、**无通信无 FFT**。
//
// 逐格点（ρ = rho_slab[i]，Bohr⁻³；单位 Hartree，RULES §5）：
//   ρ > 1e-14（占据）：rs = (3/(4πρ))^{1/3}（Bohr，Wigner-Seitz 半径）
//     交换：ε_x = -(3/4)(3/π)^{1/3} ρ^{1/3}，v_x = (4/3) ε_x
//     相关：rs < 1 → ε_c = A ln rs + B + C rs ln rs + D rs
//                    v_c = A ln rs + (B - A/3) + (2/3)C rs ln rs + ((2D - C)/3) rs
//           rs >= 1 → ε_c = γ/(1 + β1 √rs + β2 rs)
//                    v_c = ε_c (1 + (7/6)β1 √rs + (4/3)β2 rs) / (1 + β1 √rs + β2 rs)
//     exc_slab[i] = ε_x + ε_c，vxc_slab[i] = v_x + v_c
//   ρ <= 1e-14（真空）：exc_slab[i] = vxc_slab[i] = 0（rs → ∞ 无定义，Python 同判据）
//
// PZ 常数（A/B/C/D/β1/β2/γ）是 PZ1981 对 Ceperley-Alder 均匀电子气相关能的拟合值，精确复制
// Python `python/abk/scf/potential.py` 顶部常量；该拟合在 rs = 1 处**只有 ~3e-5 量级的近似
// 连续**（不是 1e-12），这是参数化本身的性质，不在此改动（本内核与 Python 逐字一致）。
//
// v_c 是 v_c = ε_c - (rs/3) dε_c/drs 的等价闭式（与 Python 一致），不是独立拟合。
//
// 调用方职责：E_xc = ∫ρ ε_xc dr（**不是** ∫ρ v_xc dr）——本内核只产场，不做积分。
//
// 参数：
//   rho_slab  本 rank 的实空间密度 slab [npt_loc] double（Bohr⁻³，[iz][iy][ix] x 最快）。
//   exc_slab  输出 [npt_loc] double（Hartree/电子），调用方预分配复用。
//   vxc_slab  输出 [npt_loc] double（Hartree），调用方预分配复用。
//
// 三者长度须相等（不变量，debug 断言）。逐格点本地 elementwise，**无 comm 参数**：各 rank 只算
// 自己的 slab，编译期即保证无通信（P 任意，含 npt_loc == 0 的空 slab）。
void calc_exc_vxc_pz(std::span<const double> rho_slab, std::span<double> exc_slab,
                     std::span<double> vxc_slab);

} // namespace abk
