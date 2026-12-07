#pragma once

#include <cstddef>
#include <span>

namespace abk {

// 实空间剖分方案 tag（type-register T001：method 可选，今仅 uniform）。
// 未来 atom_centered 只扩 tag + params，不改名、不返工 method 无关的消费者。
enum class RealSpacePartitionMethod { UNIFORM };

// T001（docs/design/type-register.md）：实空间几何剖分**方案**描述符。
// - 静态、setup 期定死、SCF 全程不变；零领域方法（plain data）。
// - 不携带物理场；不是跨 rank 分布描述符（那是 T005 FftGridRankPartition）。
// - 单位：lattice 行 = a1,a2,a3，Bohr（RULES §5 原子单位）。
struct RealSpacePartitionScheme {
    RealSpacePartitionMethod method = RealSpacePartitionMethod::UNIFORM;
    // 每轴网格点数（缩写 ngrid 已登记：grid dimensions per axis）。
    std::size_t ngrid[3] = {0, 0, 0};
    double lattice[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
};

// 实空间格点总数（缩写 npt 已登记）。派生量按 free-function-first 外置（ADR-0009）。
std::size_t npt(const RealSpacePartitionScheme& scheme) noexcept;

// 各轴 padded FFT 尺寸 4·ceil(√(2·cutoff)·|a_i|/2π)+1；失败返回 false 且不改 ngrid。
bool calc_padded_grid_shape(std::span<const double> lattice, double cutoff,
                            std::span<std::size_t> ngrid) noexcept;

} // namespace abk
