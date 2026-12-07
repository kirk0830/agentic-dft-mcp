#pragma once

#include <complex>
#include <cstddef>
#include <span>

#include "abk/parallel/communication_domain.h"

// ADR-0013 分层的 scf 层：Ewald 离子-离子能（镜像 Python `abk.scf.ewald.calc_ewald_energy`，
// wave-0/10 报告 §3）。Hartree、e² = 1；位置/距离 Bohr，G Bohr⁻¹，Ω Bohr³，α Bohr⁻²。
//
//   E_ewald = ½·[Σ_R + Σ_G − Σ_{G=0} − Σ_self]
//   Σ_G     = (4π/Ω)·Σ_{G≠0} |S_Z(G)|²·exp(−G²/4α)/G²,   S_Z = 电荷权重结构因子
//   Σ_R     = Σ_pairs Z_aZ_b·erfc(√α r)/r
//   Σ_{G=0} = (4π/Ω)·Q²/(4α),   Q = Σ_a Z_a
//   Σ_self  = 2√(α/π)·Σ_a Z_a²
//
// 易错（勿"优化"）：4π/Ω 只乘倒空间项与背景项，**自能项不缩放**；S_Z 是电荷权重（≠ 单位权重
// S）；G=0 不进 Σ_G（1/G² 发散），r=0 不进 Σ_R（自能被 Σ_self 接管）。
//
// 全局耦合（ADR-0033 决策 9）：Ewald 对所有原子一次求和，charges 逐原子给出（可为异号/中性），
// **没有 species 维**、没有逐物种 loop。
//
// 并行（同 `calc_stress_ewald` 的归约分层）：G 球与周期镜像 pair 列表按 `cd.rank()/size()`
// **块切分**（不复制，复制会 P 倍重复计数）。各 rank 只枚举自己的块、只算本地部分和，合并成
// **一次** `allreduce(double)`；Q/Ω/α/ΣZ² 是全局标量（各 rank 从复制的输入本地重算），在
// 归约结果上各用一次（防 P 倍放大）。空本地块（ng == 0 或 npairs == 0）是合法退化。
//
// 线程/内存（ADR-0019）：hot path 只有标量累加，**零堆分配**；枚举把结果写进调用方预分配的
// scratch（容量由上界 helper 给出），跨调用复用。不对 (ng, natom) 相位矩阵或 (ng, npairs)
// 稠密表物化（S_Z 复用 `calc_structure_factor` 逐 G O(natom) 累加）。
//
// 错误处理（ADR-0027 禁则 5）：返回 `EwaldStatus`，不抛异常；形状/数值错误与 α 搜索失败都是
// 显式状态码，**不静默返回坏数**。形状校验在任何集合通信之前完成，且要求各 rank 入参一致
// （不一致是调用方的程序错误，会导致集合通信失配）。

namespace abk {

//: Ewald 内核返回码（与 StressStatus/DavidsonStatus 同类，仅返回码，不是数据对象）。
enum class EwaldStatus {
    OK = 0,
    //: span 长度不满足本头契约，或 scratch 容量不足以容纳本 rank 的枚举块。
    BAD_SHAPE = 1,
    //: 数值入参非法：cell 退化（|det| == 0）/非有限、cutoff ≤ 0、α 非有限、电荷/位置非有限。
    BAD_VALUE = 2,
    //: 自动 α 搜索在 α = 0.10 处仍不满足倒空间截断误差门限（G_max 太小 / 电荷太多）。
    ALPHA_NOT_FOUND = 3,
};

// α 选取规则（镜像 Python `_select_alpha`）：α 从 2.90 起每次 −0.10，直到倒空间截断误差
//   err = 2·Q²·√(2α/π)·erfc(G_max/(2√α)) < 1e-7
// 成立；α 降到 0.10 以下仍不满足 → ALPHA_NOT_FOUND（不静默返回坏数）。
// 入参：charge_total = Q = Σ_a Z_a（每晶胞），g_max = √(2·cutoff_rho_hartree)（Bohr⁻¹）。
// 成功时写 alpha_result（Bohr⁻²，∈ [0.10, 2.90]）。Q = 0 时 err 恒为 0，返回 2.90。
EwaldStatus select_ewald_alpha(double charge_total, double g_max, double& alpha_result);

// G 球枚举容量的上界（整数三元组立方体大小 Π(2·half_width_i + 1)，**含 G = 0**）：
//   half_width_i = ceil(G_max·|a_i|/(2π)),  G_max = √(2·cutoff_rho_hartree)
// 调用方按此上界预分配 g_cart [3·cap] / g_squared [cap] / S_Z [cap]。
// cell 非法（size ≠ 9、退化、cutoff 非正/非有限）返回 0。
std::size_t ewald_g_capacity(std::span<const double> cell, double cutoff_rho_hartree);

// 周期镜像 pair 列表容量的上界（平移立方体大小 × natom²，**留空条目也计入**）：
//   width_i = ceil(r_max·|b_i|/(2π)),  r_max = 4/√α,  b_i = 倒格基矢行
// 实际保留的 pair 数 ≤ 本上界（`r ≤ r_max` 与 `r > 1e-12` 的筛选只减少条目）。
// 调用方按此上界预分配 pair_vectors [3·cap] / pair_distances [cap] / pair_charge_products [cap]。
// cell/α 非法或 natom == 0 返回 0。
std::size_t ewald_pair_capacity(std::span<const double> cell, double alpha, std::size_t natom);

// G 球枚举 + 电荷权重结构因子（本 rank 的块）。
//
// 枚举定义镜像 Python `_calc_reciprocal_sum`：整数三元组按 (i 最慢, k 最快) 顺序遍历立方体，
// g_cart = Σ_d triple_d·b_d（b = 2π·A^{-T} 的**行**，即倒格基矢），保留
//   |G|² ≤ [G_max·(1 + 1e-12)]²
// 的条目（**含 G = 0 行**；浮点容差保球面分量）。全局顺序由该遍历唯一确定，本 rank 只写全局
// 索引块 [ng·rank/size, ng·(rank+1)/size)。
//
// S_Z(G) = Σ_a Z_a·exp(−iG·R_a)（**负相位**，直接用 `calc_structure_factor` 的
// weights = charges；Python 的 e^{+iG·R} 与其复共轭，|S_Z|² 相同）。
//
// 参数：cell [9] 行主序（行是 a_i）；atom_positions [natom*3] 笛卡尔 Bohr；
// charges [natom] 每原子价电荷；g_cart [≥3·local_count]、g_squared [≥local_count]、
// charge_structure_factor [≥local_count] 由调用方预分配（容量见 `ewald_g_capacity`）。
// 输出 local_count = 本 rank 块大小（可能为 0）。
EwaldStatus enumerate_ewald_g(const CommunicationDomain& cd, std::span<const double> cell,
                              std::span<const double> atom_positions,
                              std::span<const double> charges, double cutoff_rho_hartree,
                              std::span<double> g_cart, std::span<double> g_squared,
                              std::span<std::complex<double>> charge_structure_factor,
                              std::size_t& local_count);

// 周期镜像 pair 枚举（本 rank 的块），镜像 Python `_calc_real_sum`：
//   n_i ∈ [−width_i, width_i]（k 最快），translation = Σ_d n_d·a_d，
//   r = |translation + τ_a − τ_b|，保留 1e-12 < r ≤ r_max = 4/√α（**排除 r = 0 自能项**）。
// 全局顺序 = 平移（n3 最快）→ atom_a（慢）→ atom_b（快）的保留条目顺序（与 numpy 布尔掩码
// 展平同序）；本 rank 只写全局索引块 [npairs·rank/size, npairs·(rank+1)/size)。
//
// pair_vectors [≥3·local_count]（R+τ_a−τ_b，Bohr）、pair_distances [≥local_count]（r > 0）、
// pair_charge_products [≥local_count]（Z_a·Z_b）由调用方预分配（容量见 `ewald_pair_capacity`）。
EwaldStatus enumerate_ewald_pairs(const CommunicationDomain& cd, std::span<const double> cell,
                                  std::span<const double> atom_positions,
                                  std::span<const double> charges, double alpha,
                                  std::span<double> pair_vectors, std::span<double> pair_distances,
                                  std::span<double> pair_charge_products, std::size_t& local_count);

// Ewald 离子-离子总能（Hartree）。
//
// alpha 语义：`!(alpha > 0)`（≤ 0 或 NaN）⇒ 自动搜索（`select_ewald_alpha`）；正有限值 ⇒ 显式
// 使用（只用于测试/诊断，须与 G_max 匹配）。能量在 G_max 支撑得住时与 α 无关。
//
// scratch 六个 span 由调用方按 `ewald_g_capacity` / `ewald_pair_capacity` 预分配并跨调用复用；
// 本函数不分配内存。容量不足（本 rank 块大于 span）→ BAD_SHAPE。
//
// 归约：本地 Σ_G（已含 4π/Ω）与本地 Σ_R 相加，一次 allreduce；背景/自能用复制的 Q、ΣZ²、Ω、α
// 在归约结果上各算一次；E = ½·(global − background − self) 写入 energy_result。
EwaldStatus calc_ewald_energy(const CommunicationDomain& cd, std::span<const double> cell,
                              std::span<const double> atom_positions,
                              std::span<const double> charges, double cutoff_rho_hartree,
                              double alpha, std::span<double> g_cart, std::span<double> g_squared,
                              std::span<std::complex<double>> charge_structure_factor,
                              std::span<double> pair_vectors, std::span<double> pair_distances,
                              std::span<double> pair_charge_products, double& energy_result);

// Ewald 离子-离子力（Hartree/Bohr），镜象 Python `abk.scf.forces.calc_force_ewald`。
//
//   F_a = −∂E/∂τ_a = −½·[∂Σ_R/∂τ_a + ∂Σ_G/∂τ_a]
//
// 背景项 Σ_{G=0} 与自能 Σ_self 与几何无关，导数为 0（不参与力）。α 与能量侧同一规则（`alpha`
// 语义同 `calc_ewald_energy`：`!(alpha > 0)` ⇒ 自动搜索），故力与能量的截断误差在有限差分里
// 同步抵消（力 vs 能量中心差分是唯一的相位/符号硬门）。
//
// 实空间（f(r) = erfc(√α r)/r，**两项**）：
//   f'(r) = −erfc(√α r)/r² − (2√α/√π)·e^{−α r²}/r
//   ∂Σ_R/∂τ_a = 2·Σ_R Σ_b Z_aZ_b·[f'(r)/r]·(R + τ_a − τ_b)
// 因子 2 来自同一 pair 以 (a,b) 与 (b,a) 各出现一次（对称等价）；**只 scatter 到 a**。r → 0 的
// 自能项被 r > 1e-12 守卫排除。本函数**自建** (translation,a,b) 流式循环（pair 索引在本函数内
// 生成，不物化 pair 列表或 (natom,natom,3) 稠密表），复用 `pair_widths` 的 r_max = 4/√α 逻辑。
//
// 倒空间（相位约定：**负相位** S_Z'(G) = Σ_a Z_a e^{−iG·τ_a}，即 `calc_structure_factor` 与
// `enumerate_ewald_g` 的输出，= Python 正相位 S_Z 的复共轭；同一约定贯穿本函数，**不混用正/负
// 相位**）：
//   ∂Σ_G/∂τ_a = (4π/Ω)·Σ_{G≠0} 2Re[conj(S_Z')·Z_a·(−iG)·e^{−iG·τ_a}]·e^{−G²/4α}/G²
// G = 0 排除（−iG = 0 且 1/G² 发散）；逐 G 逐原子 O(1) 累加（不物化 (ng,natom) 相位矩阵）。
//
// 全局耦合（ADR-0033 决策 9）：charges 逐原子，**无 species 维、无逐物种 loop**。
//
// 并行：G 球按块切分（`enumerate_ewald_g`），实空间按 translation 立方体块切分（`cd`）；各 rank
// 只算本地部分力，合并成 **一次** `allreduce(double, natom*3)`（力是逐原子矢量）。空本地块合法。
// 因 Σ_a F_a = 0（平移不变），全局和为 0 到收敛精度。
//
// 内存（ADR-0019）：g_cart/g_squared/charge_structure_factor 由调用方按 `ewald_g_capacity`
// 预分配并跨调用复用（容量不足 → BAD_SHAPE）；force_work 是 natom*3 的本地累加 scratch（初值
// 无关，函数内清零）；force_result 是 natom*3 输出（−½·全局力）。四者均须由调用方预分配；热路径
// **零堆分配**。force_work 与 force_result 不得别名。
EwaldStatus calc_force_ewald(const CommunicationDomain& cd, std::span<const double> cell,
                             std::span<const double> atom_positions,
                             std::span<const double> charges, double cutoff_rho_hartree,
                             double alpha, std::span<double> g_cart, std::span<double> g_squared,
                             std::span<std::complex<double>> charge_structure_factor,
                             std::span<double> force_work, std::span<double> force_result);

} // namespace abk
