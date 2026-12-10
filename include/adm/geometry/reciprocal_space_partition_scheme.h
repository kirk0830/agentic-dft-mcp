#pragma once

#include <span>

namespace adm {

// T002（docs/design/type-register.md）：倒空间剖分（截断）**方案**描述符，
// 与 T001 RealSpacePartitionScheme 对偶。
// - 静态、setup 期定死；零领域方法（plain data）。
// - 只携带方案参数：不携带 G 列表（那是 T003）、不携带场、不是跨 rank 分布描述符（T005）。
// - 单位（RULES §5 原子单位）：lattice 行 = a1,a2,a3，Bohr；reciprocal_lattice 行 = b1,b2,b3，
//   1/Bohr，约定 a_i·b_j = 2π δ_ij（物理约定，2π 已吸收进倒格矢量）；
//   cutoff 单位 Hartree，按 |G+k|²/2 ≤ cutoff 判据（ħ²/2m = 1）。
struct ReciprocalSpacePartitionScheme {
    double lattice[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double reciprocal_lattice[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    double cutoff = 0.0;
};

// 截断判据：g_cart 是笛卡尔分量 (G+k)（1/Bohr），返回其动能 |G+k|²/2 是否不超 cutoff。
// 判定本身属方案语义（type-register T002「判据 |k+G|²≤Ecut」），枚举（T003）在 wave-2 消费它。
bool is_inside_cutoff(const ReciprocalSpacePartitionScheme& scheme,
                      const double g_cart[3]) noexcept;

// 晶胞体积 |det|（Bohr³）；lattice 恰 9 项行主序，失败返回 false 且不改 volume。
bool calc_cell_volume(std::span<const double> lattice, double& volume) noexcept;

// 倒格矢 2π·inv(lattice)ᵀ 行主序 9 项（Bohr⁻¹，保留 det 符号）；失败返回 false 且不改输出。
bool calc_reciprocal_lattice(std::span<const double> lattice,
                             std::span<double> reciprocal) noexcept;

} // namespace adm
