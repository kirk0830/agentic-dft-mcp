#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "abk/pw/planewave_parallel_mapping.h"

// ADR-0013 分层的 scf 层（G 空间对角场）：本头装**两个 G 空间逐系数 elementwise 内核**，
// 都不做通信、不做 FFT，只消费本 rank 球内的索引/系数（T003 本地系数序）：
//   1. calc_g_squared_kinetic —— 由 Miller 指标 + 倒格基本矢得到 g_cart / |G|² / 动能对角；
//      对应 Python `abk.scf.planewave.enumerate_planewaves` 的 g_cart / g2 / kinetic（Γ 球，无 k
//      偏移）。
//   2. calc_vhartree —— Hartree 势 vh(G) = 4πρ(G)/|G|²，G=0 分量取 0（中性化）；
//      对应 Python `abk.scf.potential.calc_vhartree`（ADR-0017：先 Python 验证再下沉）。
//
// 为什么在 scf 层：二者都是 SCF 哈密顿量的 G 空间对角场（动能对角 + 库仑对角），与 wave-3/03 的
// 实空间密度同层消费 T003 索引；r 空间的 XC/局域势与 KB 投影子不在此头（后续波次）。
//
// 单位（RULES §5 原子单位）：g_cart = Bohr⁻¹、g_squared = Bohr⁻²、kinetic = Hartree（ħ²/2m=1）、
// vh = Hartree。倒格基本矢约定取自 T002：reciprocal_lattice 的行是 b_i、a_i·b_j = 2π δ_ij
// （2π 已吸收进倒格矢量），故 |G|² 直接是笛卡尔模方，不再乘 (2π)²。
//
// 单一规范索引序（ADR-0013）：per-k 行按 [ik * ngmax + ig] 排（k 外、本地 G 连续），与 T003 同
// 一套；某 k 有效长度 ng_per_k[ik] < ngmax 时尾部 padding 由计数标出（本头将其置零，不含物理量）。
//
// 内存生命周期（ADR-0019）：所有输出由调用方预分配并跨调用复用；本头函数不做堆分配，
// elementwise 逐系数、无临时大数组（GPU 后置时天然逐系数并行）。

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

} // namespace abk
